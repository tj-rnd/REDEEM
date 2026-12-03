"""Prepare, run and save Cartesian B0 correction for REDEEM Desktop."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from redeem import ImageGeometry, ImageVolume
from redeem.em import (
    CartesianEMEncoding, EMInput, EM_CONVENTION, OffResonanceMap,
    b0_processing_identity, correct_b0_distortion, validate_em_input,
)

from .b0_identity import B0_ADAPTER_IDENTITY, legacy_em_request
from .denoising import _array_hash, _key
from .em_storage import stored_em_result
from .workspace import _file_digest


@dataclass(frozen=True)
class EMSetup:
    field_path: Path
    details_path: Path
    field_sha256: str
    details_sha256: str
    field: OffResonanceMap
    details: dict


@dataclass(frozen=True)
class EMOutput:
    corrected: np.ndarray
    field_hz: np.ndarray
    valid: np.ndarray
    qc: dict
    path: Path
    reused: bool
    adjacent_path: Path | None = None
    adjacent_error: str | None = None

    def arrays(self):
        return {"corrected": self.corrected, "field_hz": self.field_hz, "valid": self.valid}


@dataclass(frozen=True)
class EMState:
    source: object = None
    setup: EMSetup | None = None
    output: EMOutput | None = None


def em_image(source, workspace, denoising):
    if source == 're':
        return workspace.result.non_denoised if workspace and workspace.result else None
    if source == 'de':
        return denoising.pair.output_image if denoising else None
    return source.image if source and isinstance(source.image, ImageVolume) else None


def em_input_identity(source, workspace, de_source):
    if source == 'de':
        source = de_source
    if source == 're':
        return workspace.acquisition_origin or {
            'sha256': workspace.source.metadata['source_sha256'], 'dataset': workspace.dataset,
        }
    if source.acquisition is not None and source.acquisition.acquisition_origin is not None:
        return source.acquisition.acquisition_origin
    return {'sha256': source.sha256, 'series': source.choice.series, 'index': source.choice.index}


def load_setup(field_path, details_path):
    field_path, details_path = Path(field_path).resolve(), Path(details_path).resolve()
    try:
        field_hash = _file_digest(field_path)
        with np.load(field_path, allow_pickle=False) as arrays:
            field = OffResonanceMap(
                values=arrays['offset_hz'], valid_mask=arrays['valid_mask'],
                geometry=ImageGeometry(affine_xyz_to_world_mm=arrays['affine_xyz_to_world_mm'],
                                       world_frame=arrays['world_frame'].item()),
                units='Hz', reference_frame_id=arrays['reference_frame_id'].item(),
                frequency_reference_id=arrays['frequency_reference_id'].item(), source_id=field_hash,
            )
        if _file_digest(field_path) != field_hash:
            raise ValueError('The field map changed while it was being loaded.')
        details_hash = _file_digest(details_path)
        details = json.loads(details_path.read_text(encoding='utf-8'))
        if _file_digest(details_path) != details_hash:
            raise ValueError('The acquisition details changed while they were being loaded.')
        if details['schema'] != 1 or details['convention'] != EM_CONVENTION:
            raise ValueError('Choose canonical Cartesian spin-echo acquisition details (schema 1).')
        binding = details['input']
        if not isinstance(binding, dict) or 'sha256' not in binding:
            raise ValueError('Acquisition details must identify the MRD input by hash and record.')
        ImageGeometry(affine_xyz_to_world_mm=details['affine_xyz_to_world_mm'], world_frame=details['world_frame'])
        for field_name in ('reference_frame_id', 'frequency_reference_id', 'registration_evidence'):
            if not isinstance(details[field_name], str) or not details[field_name].strip():
                raise ValueError(f'Acquisition details require {field_name}.')
        clock = np.asarray(details['effective_readout_times_s'], dtype=float)
        origin = np.asarray(details['fourier_origin_world_mm'], dtype=float)
        if clock.ndim != 1 or len(clock) < 2 or origin.shape != (3,):
            raise ValueError('Provide echo-relative readout times and the three-component Fourier origin.')
        if not np.isfinite(clock).all() or not np.isfinite(origin).all():
            raise ValueError('Readout times and Fourier origin must be finite.')
        if details['intensity_domain'] != 'signal' or details['correction_state'] != 'uncorrected':
            raise ValueError('Acquisition details must describe an uncorrected signal-amplitude image.')
    except (KeyError, AttributeError, TypeError) as error:
        raise ValueError(f'The field map or acquisition details are incomplete ({error}).') from error
    return EMSetup(field_path, details_path, field_hash, details_hash, field, details)


def prepare_input(image, identity, setup, *, mask=None, support_source=None, real_only=False):
    details = setup.details
    if details['input'] != identity:
        raise ValueError('The acquisition details belong to a different MRD file or image record.')
    if image.units.upper() == 'SNR':
        raise ValueError('Choose the RE image or a DE output made with normalization Off.')
    if real_only or image.metadata.get('real_only') or image.representation != 'complex':
        raise ValueError('B0 correction needs the complex image, including phase.')
    geometry = ImageGeometry(affine_xyz_to_world_mm=details['affine_xyz_to_world_mm'],
                             world_frame=details['world_frame'])
    if image.geometry and (image.geometry.world_frame != geometry.world_frame or not np.allclose(
            image.geometry.affine_xyz_to_world_mm, geometry.affine_xyz_to_world_mm, rtol=1e-6, atol=1e-6)):
        raise ValueError('The supplied image geometry conflicts with the existing image geometry.')
    image = ImageVolume(data=image.data, units=image.units, geometry=geometry, metadata=image.metadata)
    basis = geometry.affine_xyz_to_world_mm[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    frame, carrier = details['reference_frame_id'], details['frequency_reference_id']
    encoding = CartesianEMEncoding(
        k_axes_cycles_per_m=tuple(np.fft.fftshift(np.fft.fftfreq(n, d=step * .001))
                                  for n, step in zip(image.data.shape, spacing[::-1])),
        effective_readout_times_s=details['effective_readout_times_s'],
        readout_direction_world=basis[:, 0] / spacing[0],
        fourier_origin_world_mm=details['fourier_origin_world_mm'],
        reference_frame_id=frame, frequency_reference_id=carrier, source_id=setup.details_sha256,
    )
    return EMInput(image=image, field_map=setup.field, encoding=encoding, image_source_id=_key(identity),
                   image_reference_frame_id=frame, image_frequency_reference_id=carrier,
                   registration_evidence=details['registration_evidence'], intensity_domain=details['intensity_domain'],
                   correction_state=details['correction_state'], measured_mask_zy=mask,
                   support_source=(support_source or 'selected_acquisition_mask') if mask is not None else 'not_provided')


def restore_output(path, record, arrays, *, reused=True):
    corrected, field_hz, valid = arrays
    if (corrected.shape != field_hz.shape or corrected.shape != valid.shape or valid.dtype != np.bool_
            or not np.iscomplexobj(corrected) or not valid.any() or not np.isfinite(corrected[valid]).all()
            or not np.isfinite(field_hz[valid]).all() or not np.isnan(corrected[~valid]).all()
            or not np.isnan(field_hz[~valid]).all()):
        raise ValueError('The saved correction arrays and validity mask disagree.')
    return EMOutput(corrected, field_hz, valid, record['qc'], path, reused)


def correct_em(image, identity, setup, cache, *, mask=None, support_source=None, real_only=False,
               automatic_acquisition=None, progress=lambda _: None, remember=lambda _: None,
               _allow_uncached=False):
    bundle = prepare_input(image, identity, setup, mask=mask, support_source=support_source, real_only=real_only)
    validate_em_input(bundle).raise_for_errors()
    request = {'image': _array_hash(image.data), 'units': image.units, 'input': identity,
               'field': setup.field_sha256, 'details': setup.details_sha256,
               'engine': b0_processing_identity(), 'adapter': B0_ADAPTER_IDENTITY,
               'measured_support': _array_hash(mask) if mask is not None else None,
               'support_source': bundle.support_source}

    def calculate():
        result = correct_b0_distortion(bundle, progress=progress)
        qc = {**result.qc, 'request': request}
        return qc, (result.corrected, result.field_hz, result.valid_mask)

    return stored_em_result(
        cache, request, image.data.shape, bundle.image.geometry, ('corrected', 'field_hz', 'valid'),
        calculate, restore_output, automatic_acquisition=automatic_acquisition,
        legacy_request=legacy_em_request(request),
        allow_uncached=_allow_uncached, progress=progress, remember=remember,
    )
