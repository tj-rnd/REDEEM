"""Desktop DE orchestration using CORE processing and QC functions."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from redeem import (
    DenoisingPair, ImageVolume, NoiseMeasurements, background_histograms, background_statistics, calibrate_noise,
    centered_transform, denoise_bm4d, denoise_snraware, denoise_snraware_ssh, normalize_fft_image,
    normalize_image, read_associated_noise_calibration, read_noise_mrd, reconstruct_snr_pocs, residual_qc,
    select_background_roi,
)
from redeem import __version__ as core_version
from redeem.io.calibration import _declaration
from redeem.normalization import fft_reference_noise, normalize_fft_reference_profile
from redeem.resources import configured_resources, configured_store

from .workspace import _file_digest


METHODS = {'bm4d': 'BM4D', 'snraware': 'SNRAware (Tyger)', 'snraware_public': 'SNRAware'}
NORMALIZATION = {
    'auto': 'Automatic',
    'off': 'Off',
    'roi': 'Estimate from image background',
    'readouts': 'Matched noise measurements',
    'noise_reference': 'Noise measurements · FFT reference',
    'noise_profile_reference': 'Noise measurements · FFT profile and scale',
}
MEASURED_NOISE_MODES = ('readouts', 'noise_reference', 'noise_profile_reference')
PROFILE_NOISE_MODES = ('readouts', 'noise_profile_reference')
OBJECTS = ('DE input', 'Denoised')


@dataclass(frozen=True)
class DenoisingSettings:
    method: str = 'bm4d'
    normalization: str = 'off'
    binding_id: str | None = None
    binding_sha256: str | None = None
    threads: int = 4
    include_edge_rolloff: bool = False

    def __post_init__(self):
        if self.method not in METHODS or self.normalization not in NORMALIZATION:
            raise ValueError("Choose a supported denoising and normalization method.")
        if self.method != 'bm4d' and not (self.binding_id and self.binding_sha256):
            raise ValueError("Select a configured SNRAware binding.")
        if self.method == 'bm4d' and (self.binding_id or self.binding_sha256):
            raise ValueError("BM4D runs on this computer.")
        if type(self.threads) is not int or not 1 <= self.threads <= 64:
            raise ValueError("BM4D thread count must be between 1 and 64.")
        if type(self.include_edge_rolloff) is not bool:
            raise ValueError("Choose whether to correct noise edge roll-off.")

    def record(self, *, processing=False):
        """Omit the historically implicit enabled setting and inactive processing preferences."""
        record = asdict(self)
        if self.include_edge_rolloff or (processing and self.normalization not in PROFILE_NOISE_MODES):
            del record['include_edge_rolloff']
        return record


@dataclass(frozen=True)
class DenoisingOutput:
    pair: DenoisingPair
    normalization_qc: dict
    denoising_qc: dict
    provenance: dict
    path: Path
    reused: bool
    adjacent_path: Path | None = None
    adjacent_error: str | None = None


def denoising_bindings():
    catalogue = configured_store().load().catalogue
    return {name: configured_resources(catalogue, name) for name in ('snraware', 'snraware_public')}


def can_use_readouts(workspace):
    return bool(workspace and workspace.result and workspace.settings
                and workspace.settings.method in ('fft', 'pocs'))


def _has_linked_noise(workspace):
    metadata = workspace.source.metadata
    source = metadata.get('source_path')
    return bool(workspace.portable_noise or metadata.get('noise_flagged_readouts', 0)
                or (source and Path(source).with_suffix('.noise.json').is_file()))


def can_use_noise_reference(workspace) -> bool:
    """Check linked native RE eligibility before reading acquisition noise."""
    if (workspace is None or workspace.result is None or workspace.settings is None
            or can_use_readouts(workspace) or not _has_linked_noise(workspace)):
        return False
    image = workspace.result.non_denoised
    return (image.units == 'brightness' and image.representation == 'complex'
            and not image.metadata.get('real_only', False)
            and image.data.shape == workspace.source.data.shape
            and np.array_equal(workspace.result.measured_mask, workspace.source.measured_mask))


def automatic_normalization(workspace):
    """Choose from acquisition metadata without reading the MRD in the settings dialog."""
    if workspace is None or workspace.result is None or not _has_linked_noise(workspace):
        return 'off'
    return 'readouts' if can_use_readouts(workspace) else 'roi'


def resolve_normalization(settings, workspace):
    if settings.normalization == 'auto':
        return replace(settings, normalization=automatic_normalization(workspace))
    return settings


def _measured_noise(workspace):
    if workspace.portable_noise is not None:
        return workspace.portable_noise
    source = workspace.source
    associated = read_associated_noise_calibration(source)
    if associated is not None:
        return associated

    metadata = source.metadata
    source_path = metadata.get('source_path')
    if not source_path or not metadata.get('noise_flagged_readouts', 0):
        raise ValueError("No matched noise measurements were found. "
                         "Choose Estimate from image background or Off in DE Method & params.")
    header = metadata.get('mrd_header')
    if header is not None and _declaration(header) is not None:
        raise ValueError("This acquisition needs the prepared noise file associated with its ISMRMRD file.")

    noise = read_noise_mrd(Path(source_path), dataset=workspace.dataset)
    if noise.source_id != metadata.get('source_sha256'):
        raise ValueError("The acquisition changed. Reopen it before normalization.")
    return NoiseMeasurements(
        readouts=noise.readouts,
        source_id=noise.source_id,
        metadata={**noise.metadata, 'origin': 'supplied_exploratory', 'calibration_selection': 'embedded_mrd',
                  'preprocessing_confirmation': 'Noise flagged in the same MRD dataset. '
                  'The reader checked dwell, channel, length, centre and supported preprocessing flags.'},
    )


def _mrd2_origin(workspace):
    if workspace.source.metadata.get('source_format') == 'MRD2':
        return workspace.acquisition_origin
    return None


def _acquisition_sha256(workspace):
    origin = _mrd2_origin(workspace)
    return origin['sha256'] if origin is not None else workspace.source.metadata['source_sha256']


def noise_reference_readout_profile(workspace, output: DenoisingOutput) -> dict:
    """Load and fit the measured readouts for a completed FFT-reference result."""
    reference = output.normalization_qc.get('acquired_noise_reference')
    identity = output.provenance.get('source', {})
    if workspace is None or not reference or not identity.get('acquisition'):
        raise ValueError("The matched acquisition is unavailable for this FFT reference.")
    source = workspace.source
    if (identity['acquisition'] != _acquisition_sha256(workspace)
            or identity.get('dataset') != workspace.dataset
            or ('support' in identity and identity['support'] != _array_hash(source.measured_mask))):
        raise ValueError("The linked acquisition differs from the saved FFT reference.")

    try:
        noise = _measured_noise(workspace)
        sigma = fft_reference_noise(source, noise)
    except (OSError, ValueError) as error:
        raise ValueError("Could not read the matched noise measurements for this FFT reference.") from error
    saved_sigma = reference.get('sigma_image')
    if (noise.source_id != reference.get('noise_source_id')
            or noise.metadata.get('origin') != reference.get('noise_origin')
            or len(noise.readouts) != reference.get('readouts')
            or float(source.measured_mask.mean()) != reference.get('acquired_fraction')
            or type(saved_sigma) not in (int, float)
            or not np.isclose(sigma, saved_sigma, rtol=1e-12, atol=0)):
        raise ValueError("The available noise measurements differ from the saved FFT reference.")

    try:
        calibration = calibrate_noise(noise)
    except (ValueError, FloatingPointError, ImportError):
        readout_images = centered_transform(noise.readouts, (-1,), inverse=True)
        measured = np.mean(np.abs(readout_images), axis=0)
        if not np.isfinite(measured).all():
            raise ValueError("The measured readout profile contains non-finite values.") from None
        return {'mean': measured.tolist(), 'fitted': None,
                'fit_problem': "The diagnostic fit is unavailable for these measurements."}
    return {'mean': calibration.mean_magnitude.tolist(),
            'fitted': calibration.fit['expected_mean_magnitude'], 'fit_problem': None}


def _array_hash(array):
    digest = hashlib.sha256()
    digest.update(str((array.dtype.str, array.shape)).encode())
    digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def _key(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _publish(folder, record, **arrays):
    """Commit a complete artifact directory in one rename on the same device."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rd-', dir=folder.parent) as temp:
        draft = Path(temp) / 'item'
        draft.mkdir()
        payload = draft / 'data.npz'
        np.savez(payload, **arrays)
        manifest = {**record, 'payload_sha256': _file_digest(payload)}
        (draft / 'record.json').write_text(
            json.dumps({**manifest, 'manifest_sha256': _key(manifest)}, allow_nan=False), encoding='utf-8',
        )
        try:
            draft.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise


def _read(folder, key, fields):
    record = json.loads((folder / 'record.json').read_text(encoding='utf-8'))
    payload = folder / 'data.npz'
    checksum = record.pop('manifest_sha256', None)
    if (record['key'] != key or _key(record) != checksum
            or _file_digest(payload) != record['payload_sha256']):
        raise ValueError("The saved DE data do not match their identity.")
    with np.load(payload, allow_pickle=False) as data:
        arrays = tuple(data[field] for field in fields)
    return record, arrays


@contextmanager
def _claim_run(folder):
    # OS releases this lock after a crash. Keep the small file so concurrent
    # app instances always lock the same inode or Windows file.
    path = folder.parent / (folder.name + '.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt

            stream.seek(0)
        else:
            import fcntl

        try:
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("A matching denoising operation is already running.") from error
        yield


def _roi(image):
    if min(image.data.shape[1:]) < 16:
        return None
    return select_background_roi(image, image.data.shape[0] // 2)


def _normalization_qc(image, roi, mode, profile):
    values = None
    if roi is not None:
        qc = background_histograms(image, roi, pool_volume=True)
        values = dict(qc.values) if qc.status == 'available' else None
    record = {'mode': mode, 'units': image.units, 'background': values, 'profile': profile,
              'real_only': bool(image.metadata.get('real_only'))}
    if mode in ('noise_reference', 'noise_profile_reference'):
        record['acquired_noise_reference'] = dict(image.metadata['normalization'])
    return record


def _prepare(image, workspace, mode, roi, noise, *, include_edge_rolloff=True):
    if mode == 'off':
        return image, None
    if mode == 'roi':
        if roi is None:
            raise ValueError("The image has too few pixels to estimate background noise.")
        if image.metadata.get('real_only'):
            stats = background_statistics(image, roi, pool_volume=True)
            sigma = stats.values.get('real_sd')
            if not sigma:
                raise ValueError("Background ROI needs positive real-component noise SD.")
            return ImageVolume(data=image.data / sigma, units='SNR', geometry=image.geometry,
                               metadata={**image.metadata, 'normalization': {
                                   'method': 'real_background_roi_sd', 'sigma_image': sigma,
                                   'roi': roi.record(), 'pool_volume': True,
                               }}), None
        return normalize_image(image, roi, pool_volume=True), None
    if mode == 'noise_reference':
        sigma = fft_reference_noise(workspace.source, noise)
        record = {
            'method': 'acquired_noise_fft_reference',
            'sigma_image': sigma,
            'readouts': len(noise.readouts),
            'acquired_fraction': float(workspace.source.measured_mask.mean()),
            'noise_source_id': noise.source_id,
            'noise_origin': noise.metadata['origin'],
        }
        return ImageVolume(data=image.data / sigma, units='FFT-reference units', geometry=image.geometry,
                           metadata={**image.metadata, 'normalization': record}), None
    calibration = calibrate_noise(noise, include_edge_rolloff=include_edge_rolloff)
    if mode == 'noise_profile_reference':
        normalized = normalize_fft_reference_profile(workspace.source, image, calibration)
    elif workspace.settings.method == 'fft':
        normalized = normalize_fft_image(workspace.source, workspace.result, calibration)
    else:
        normalized = reconstruct_snr_pocs(
            workspace.source, calibration, max_iterations=workspace.settings.max_iterations,
            tolerance=workspace.settings.tolerance,
        ).non_denoised
    return normalized, {
        'mean': calibration.mean_magnitude.tolist(),
        'fitted': calibration.fit['expected_mean_magnitude'],
        'readouts': len(calibration.raw_readouts),
        'provenance': dict(calibration.provenance),
    }


def _normalization_request(image, workspace, mode, identity, progress, *, include_edge_rolloff=True):
    if mode == 'off':
        return _roi(image), None, None
    if mode == 'readouts' and not can_use_readouts(workspace):
        raise ValueError("Matched noise measurements require a linked FFT or PF + POCS acquisition.")
    if mode in ('noise_reference', 'noise_profile_reference'):
        if not can_use_noise_reference(workspace):
            raise ValueError("An FFT noise reference requires a linked native complex reconstruction with acquisition noise.")
        baseline = workspace.result.non_denoised
        if (image.units != baseline.units or image.representation != baseline.representation
                or image.metadata.get('real_only', False)
                or (image is not baseline and not np.array_equal(image.data, baseline.data))):
            raise ValueError("The denoising input does not match the linked reconstruction.")
    noise = None
    if mode in MEASURED_NOISE_MODES:
        progress("Reading matched noise measurements…")
        noise = _measured_noise(workspace)
        noise_details = {name: value for name, value in noise.metadata.items()
                         if name not in ('source_path', 'association_path', 'source_mtime_ns')}
        if _mrd2_origin(workspace) is not None:
            # The decoder already established the HDF5 wrapper's acquisition
            # and bytes. Check the physical binding before fingerprinting it
            # under the original MRD2 identity. CORE still checks the wrapper
            # binding when applying this calibration.
            if (noise_details.get('matched_acquisition_sha256') != workspace.source.metadata['source_sha256']
                    or noise_details.get('matched_acquisition_dataset') != workspace.dataset):
                raise ValueError("The matched noise does not belong to this MRD2 export.")
            noise_details['matched_acquisition_sha256'] = _acquisition_sha256(workspace)
        identity = {**identity, 'noise_sha256': _array_hash(noise.readouts),
                    'noise_source': noise.source_id, 'noise_metadata': noise_details}
    roi = _roi(image)
    request = {'image': identity, 'normalization': mode, 'roi': roi.record() if roi else None}
    if mode in PROFILE_NOISE_MODES and not include_edge_rolloff:
        request['include_edge_rolloff'] = False
    return roi, noise, _key(request)


def _prepared(image, workspace, mode, roi, noise, key, cache, progress, remember, *, include_edge_rolloff=True):
    if key is None:
        return image, None
    folder = cache / 'norm' / key[:24]
    if folder.is_dir():
        record, (pixels,) = _read(folder, key, ('image',))
        normalized = ImageVolume(data=pixels, units=record['units'], geometry=image.geometry,
                                 metadata={**image.metadata, 'normalization': record['normalization']})
        if normalized.data.shape != image.data.shape:
            raise ValueError("Saved normalization is on a different image grid.")
        return normalized, record['profile']

    progress("Normalizing…")
    normalized, profile = _prepare(image, workspace, mode, roi, noise, include_edge_rolloff=include_edge_rolloff)
    _publish(folder, {'key': key, 'units': normalized.units, 'normalization': dict(normalized.metadata['normalization']),
                      'profile': profile}, image=normalized.data)
    remember(folder)
    return normalized, profile


def _pair_record(output):
    return {
        'units': output.pair.input_image.units,
        'normalization_qc': output.normalization_qc, 'denoising_qc': output.denoising_qc,
        'provenance': output.provenance,
    }


def _restored_output(record, arrays, image, folder, *, reused):
    pair_input, pixels = arrays
    if (pair_input.shape != image.data.shape or pixels.shape != image.data.shape
            or not np.iscomplexobj(pair_input) or not np.iscomplexobj(pixels)):
        raise ValueError("Saved DE arrays are incompatible with the input grid.")
    pair = DenoisingPair(
        input_image=ImageVolume(data=pair_input, units=record['units'], geometry=image.geometry),
        output_image=ImageVolume(data=pixels, units=record['units'], geometry=image.geometry),
    )
    return DenoisingOutput(pair, record['normalization_qc'], record['denoising_qc'],
                           record['provenance'], folder, reused)


def run_denoising(image, settings, cache, *, workspace=None, import_identity=None,
                  automatic_acquisition=None, progress=lambda message: None, remember=lambda path: None):
    """Run or restore the exact input/output pair and its QC, optionally beside the acquisition."""
    settings = resolve_normalization(settings, workspace)
    identity = {'pixels': _array_hash(image.data), 'units': image.units,
                'real_only': bool(image.metadata.get('real_only')), 'core_version': core_version,
                'desktop_workflow': 2}
    mask = None
    if workspace:
        mask = workspace.source.measured_mask
        identity.update(acquisition=_acquisition_sha256(workspace),
                        dataset=workspace.dataset, support=_array_hash(mask), reconstruction=asdict(workspace.settings))
    # A verified MRD2 reconstruction export supplies the same raw identity,
    # settings, grid, and pixels as the live RE output. Keep container identity
    # for other imported images.
    portable_re = bool(
        import_identity and workspace and _mrd2_origin(workspace) is not None and workspace.result
        and workspace.result.non_denoised is image
        and import_identity.get('sha256') == workspace.source.metadata['source_sha256']
    )
    if import_identity and not portable_re:
        identity['mrd_image'] = import_identity
    roi, noise, norm_key = _normalization_request(
        image, workspace, settings.normalization, identity, progress,
        include_edge_rolloff=settings.include_edge_rolloff,
    )
    settings_record = settings.record(processing=True)
    key = _key({'source': identity, 'settings': settings_record, 'norm_key': norm_key})
    folder = cache / 'de' / key[:24]
    if automatic_acquisition is not None:
        from .image_export import read_automatic_image

        saved = read_automatic_image(automatic_acquisition, 'DE', key, fields=('input',))
        if saved is not None:
            path, record, pixels, arrays = saved
            try:
                provenance = record['provenance']
                if (_key(provenance['source']) != _key(identity) or provenance['settings'] != settings_record
                        or record['normalization_qc']['mode'] != settings.normalization
                        or not isinstance(record['denoising_qc'], dict)):
                    raise ValueError("The adjacent DE record differs from the current request.")
                output = _restored_output(record, (arrays['input'], pixels), image, folder, reused=True)
            except (ValueError, KeyError, TypeError):
                pass  # An invalid adjacent result can still be recovered from the private cache.
            else:
                return replace(output, adjacent_path=path)
    with _claim_run(folder):
        if folder.is_dir():
            record, arrays = _read(folder, key, ('input', 'output'))
            output = _restored_output(record, arrays, image, folder, reused=True)
        else:
            prepared, profile = _prepared(
                image, workspace, settings.normalization, roi, noise, norm_key, cache, progress, remember,
                include_edge_rolloff=settings.include_edge_rolloff,
            )
            output = _execute(prepared, settings, folder, key, identity, roi, mask, profile, progress, remember)
        if automatic_acquisition is None:
            return output

        from .image_export import write_automatic_image

        progress("Saving denoised image beside the scan…")
        result = output.pair.output_image
        try:
            path = write_automatic_image(
                automatic_acquisition, 'DE', key, pixels=result.data, units=result.units,
                geometry=result.geometry, metadata=image.metadata, record=_pair_record(output),
                arrays={'input': output.pair.input_image.data},
            )
        except (OSError, ValueError) as error:
            return replace(output, adjacent_error=str(error))
        if path is None:
            return replace(output, adjacent_error="Could not locate the original scan for saving.")
        return replace(output, adjacent_path=path)


def _execute(prepared, settings, folder, key, identity, roi, mask, profile, progress, remember):
    new_tyger_run = None
    if settings.method == 'bm4d':
        if min(prepared.data.shape) < 8:
            raise ValueError("BM4D needs a 3D volume with at least 8 voxels along each axis.")
        if roi is None:
            raise ValueError("BM4D needs a background ROI to estimate noise.")
        qc = background_statistics(prepared, roi, pool_volume=True)
        if qc.status != 'available':
            raise ValueError(qc.reason)
        result = denoise_bm4d(prepared, sigma_real=qc.values['real_sd'], sigma_imag=qc.values['imag_sd'],
                              threads=settings.threads, progress=progress)
    else:
        binding = next((item for item in denoising_bindings()[settings.method]
                        if item.binding['id'] == settings.binding_id), None)
        if binding is None or binding.provenance()['configuration_sha256'] != settings.binding_sha256:
            raise ValueError("The saved SNRAware binding changed or is unavailable. Select it again in Method & params.")
        runtime = binding.runtime()
        if settings.method == 'snraware':
            tyger_run = folder.parent.parent / 'tyger' / key[:24]
            if not tyger_run.exists():
                new_tyger_run = tyger_run
            result = denoise_snraware(prepared, runtime=runtime, run_directory=tyger_run,
                                      allow_unverified_input=True, progress=progress)
        else:
            result = denoise_snraware_ssh(prepared, runtime=runtime, allow_unverified_input=True,
                                          progress=progress)

    progress("Calculating QC…")
    pair = result.denoising_pair
    # Use full residual QC after readout-profile division, which mixes frequencies along x.
    measures = residual_qc(pair, measured_mask=None if settings.normalization in PROFILE_NOISE_MODES else mask)
    qc_input = ImageVolume(data=pair.input_image.data, units=pair.input_image.units,
                           geometry=pair.input_image.geometry, metadata=prepared.metadata)
    output = DenoisingOutput(
        pair, _normalization_qc(qc_input, roi, settings.normalization, profile),
        dict(measures.values), {'source': identity, 'settings': settings.record(processing=True),
                              'normalization': prepared.metadata.get('normalization'),
                              'denoising': dict(result.provenance['denoising'])}, folder, False,
    )
    _publish(folder, {'key': key, **_pair_record(output)}, input=pair.input_image.data, output=pair.output_image.data)
    remember(folder)
    if new_tyger_run:
        remember(new_tyger_run)
    return output

