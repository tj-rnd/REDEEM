"""Read-only validation of the first canonical Cartesian EM input contract."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np

from .contracts import EMInput, EM_CONVENTION, FOURIER_CONVENTION


def _epsilon(array) -> float:
    dtype = np.asarray(array).dtype
    return float(np.finfo(dtype).eps) if dtype.kind == "f" else float(np.finfo(float).eps)


@dataclass(frozen=True)
class EMValidationIssue:
    code: str
    field: str
    message: str


@dataclass(frozen=True)
class EMValidationReport:
    """Contract validity, not proof of registration or successful correction."""
    errors: tuple[EMValidationIssue, ...]
    warnings: tuple[EMValidationIssue, ...]
    summary: Mapping[str, object]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def raise_for_errors(self) -> None:
        if self.errors:
            raise ValueError("; ".join(f"{e.code}: {e.message}" for e in self.errors))


def validate_em_input(bundle: EMInput) -> EMValidationReport:
    """Check units, associations, regular geometry, full-grid k and echo timing.

    No interpolation, extrapolation, FFT, signal correction or file I/O occurs.
    Units/conventions are never guessed or silently converted. Reversed legacy
    trajectories and offsets must first be converted by a documented importer.
    """
    if not isinstance(bundle, EMInput):
        raise TypeError("Expected EMInput")
    errors, warnings = [], []
    def fail(code, field, message):
        errors.append(EMValidationIssue(code, field, message))
    image, field, enc = bundle.image, bundle.field_map, bundle.encoding
    shape = image.data.shape
    if image.representation != "complex":
        fail("complex_image_required", "image", "Supply the complex image with meaningful phase; magnitude alone is unsupported")
    if bundle.intensity_domain != "signal" or image.units.upper() == "SNR":
        fail("signal_domain_required", "intensity_domain", "First EM validation requires signal-amplitude data; explicitly resolve SNR/spatial normalization before import")
    if bundle.correction_state != "uncorrected":
        fail("uncorrected_input_required", "correction_state", "Declare an uncorrected input; repeated or unknown B0 correction state is unsupported")
    if field.units != "Hz":
        fail("field_units_hz_required", "field_map.units", "Convert signed carrier-relative offsets explicitly to Hz before canonical validation")
    if len({bundle.image_reference_frame_id, field.reference_frame_id, enc.reference_frame_id}) != 1:
        fail("reference_frame_mismatch", "reference_frame_id", "Image, map and encoding must be explicitly registered in the same reference frame")
    if len({bundle.image_frequency_reference_id, field.frequency_reference_id, enc.frequency_reference_id}) != 1:
        fail("frequency_reference_mismatch", "frequency_reference_id", "Field offsets and image encoding must share the declared acquisition frequency reference")
    if enc.convention != EM_CONVENTION or enc.fourier_convention != FOURIER_CONVENTION:
        fail("unsupported_convention", "encoding.convention", "Import into the documented canonical spin-echo/centered-unitary convention; no automatic sign search")
    if enc.time_reference != "spin_echo_center":
        fail("unsupported_time_reference", "encoding.time_reference", "The first model requires signed time relative to the spin-echo centre, not ADC/wall-clock time")
    if tuple(len(k) for k in enc.k_axes_cycles_per_m) != shape:
        fail("working_grid_shape_mismatch", "encoding.k_axes_cycles_per_m", "k axes must describe the complete image working grid in (z,y,x) order")
    geometry = image.geometry
    spacing_mm = None
    for name, geo in (("image", geometry), ("field_map", field.geometry)):
        if geo is None:
            fail("geometry_required", name+".geometry", "DC requires an explicit voxel-centre affine and world frame")
            continue
        basis = geo.affine_xyz_to_world_mm[:3,:3]
        if geo.affine_xyz_to_world_mm.dtype.kind == "f" and geo.affine_xyz_to_world_mm.dtype.itemsize < 4:
            fail("geometry_precision", name+".geometry", "Use at least float32 geometry precision")
        spacing = np.linalg.norm(basis, axis=0)
        unit = basis/spacing
        geometry_tolerance = max(1e-8, 8*min(_epsilon(basis),np.finfo(np.float32).eps))
        if not np.allclose(unit.T@unit, np.eye(3), rtol=0, atol=geometry_tolerance):
            fail("nonorthogonal_grid", name+".geometry", "First EM model requires a regular orthogonal voxel grid; oblique rotations/reflections are supported, shear is not")
        if name == "image":
            spacing_mm = spacing
    if geometry is not None:
        if geometry.world_frame != field.geometry.world_frame:
            fail("world_frame_mismatch", "geometry.world_frame", "Convert image/map affines into the same named world coordinate convention before validation")
        basis = geometry.affine_xyz_to_world_mm[:3,:3]
        eps_geo = min(_epsilon(basis),np.finfo(np.float32).eps)
        expected_direction = basis[:,0]/np.linalg.norm(basis[:,0])
        if not np.allclose(enc.readout_direction_world, expected_direction, rtol=0, atol=max(1e-8,8*max(eps_geo,_epsilon(enc.readout_direction_world)))):
            fail("readout_direction_mismatch", "encoding.readout_direction_world", "Readout must be a unit vector along the image x/last-array axis in this model")
        centre_xyz = np.asarray(shape[::-1])//2
        expected_origin = (geometry.affine_xyz_to_world_mm@np.r_[centre_xyz,1])[:3]
        origin_scale = np.max(np.abs(geometry.affine_xyz_to_world_mm[:3,3]))+np.max(np.abs(basis)@centre_xyz)
        origin_tolerance = 1e-7+8*max(eps_geo,_epsilon(enc.fourier_origin_world_mm))*origin_scale
        if not np.allclose(enc.fourier_origin_world_mm, expected_origin, rtol=0, atol=origin_tolerance):
            fail("fourier_origin_mismatch", "encoding.fourier_origin_world_mm", "Origin must be the declared world position of the centred FFT zero-index voxel; resolve FoV phase history in the importer")
        for axis, (n, k, step) in enumerate(zip(shape, enc.k_axes_cycles_per_m, spacing_mm[::-1])):
            if len(k) == n:
                expected = np.fft.fftshift(np.fft.fftfreq(n, d=step*.001))
                if not np.allclose(k, expected, rtol=max(1e-9,4*_epsilon(k),4*eps_geo), atol=1e-8):
                    fail("noncanonical_k_axis", f"encoding.k_axes_cycles_per_m[{axis}]", "Expected centred Fourier frequencies in cycles/m; convert reversals, offsets and unit scaling explicitly")
        # Conservative support-domain exclusion, without field interpolation.
        # Possible bounding overlap is not actual map coverage or registration.
        lower_zy, upper_zy = [], []
        for axis in range(3):
            present = np.flatnonzero(np.any(field.valid_mask, axis=tuple(j for j in range(3) if j != axis)))
            lower_zy.append(present[0]); upper_zy.append(present[-1])
        image_corners = np.asarray(list(product(*[(0,n-1) for n in shape[::-1]])),float)
        map_corners = np.asarray(list(product(*zip(lower_zy[::-1],upper_zy[::-1]))),float)
        image_in_map = (np.linalg.inv(field.geometry.affine_xyz_to_world_mm)@geometry.affine_xyz_to_world_mm@np.c_[image_corners,np.ones(8)].T)[:3].T
        map_in_image = (np.linalg.inv(geometry.affine_xyz_to_world_mm)@field.geometry.affine_xyz_to_world_mm@np.c_[map_corners,np.ones(8)].T)[:3].T
        bound_tolerance = max(1e-7,8*max(shape+field.values.shape)*max(eps_geo,min(_epsilon(field.geometry.affine_xyz_to_world_mm),np.finfo(np.float32).eps)))
        separated = (np.any(image_in_map.max(0)<np.asarray(lower_zy[::-1])-bound_tolerance)
            or np.any(image_in_map.min(0)>np.asarray(upper_zy[::-1])+bound_tolerance)
            or np.any(map_in_image.max(0)<-bound_tolerance)
            or np.any(map_in_image.min(0)>np.asarray(shape[::-1])-1+bound_tolerance))
        if separated:
            fail("field_domain_disjoint", "field_map.geometry", "Valid map-node bounds cannot overlap the image domain; check registration, FoV shift and geometry")
    times = enc.effective_readout_times_s
    dwell = None
    if times.shape != (shape[2],) or shape[2] < 2:
        fail("readout_time_shape_mismatch", "encoding.effective_readout_times_s", "Provide one shared effective time per last-axis sample, with at least two samples")
    else:
        differences = np.diff(times)
        dwell = float(np.mean(differences))
        if dwell <= 0 or not np.allclose(differences, dwell, rtol=max(1e-8,4*_epsilon(times)), atol=1e-14+4*_epsilon(times)*float(np.max(np.abs(times)))):
            fail("nonuniform_effective_readout", "encoding.effective_readout_times_s", "First model requires increasing uniform effective readout times shared by all lines")
        if not np.isclose(times[shape[2]//2], 0., rtol=0, atol=1e-12):
            fail("echo_centre_mismatch", "encoding.effective_readout_times_s", "Effective time must be zero at the centred readout sample; dwell alone cannot establish its phase origin")
    if bundle.measured_mask_zy is None:
        if bundle.support_source != "not_provided":
            fail("support_declaration_mismatch", "support_source", "No measured mask was supplied; do not label the working grid as measured support")
        warnings.append(EMValidationIssue("measured_support_not_provided", "measured_mask_zy", "The full image working grid is not a claim of acquired support; original acquisition support is unavailable"))
    elif bundle.support_source == "not_provided":
        fail("support_declaration_mismatch", "support_source", "Identify the supplied measured-mask source explicitly")
    values = field.values[field.valid_mask]
    summary = {"convention": EM_CONVENTION, "shape_zyx": list(shape), "field_shape_zyx": list(field.values.shape),
        "geometry_units": "mm", "k_units": "cycles/m", "time_units": "s", "field_units": field.units,
        "image_spacing_xyz_mm": spacing_mm.tolist() if spacing_mm is not None else None,
        "effective_dwell_s": dwell, "field_valid_nodes": int(field.valid_mask.sum()),
        "field_node_valid_fraction": float(field.valid_mask.mean()), "field_range_hz": [float(values.min()),float(values.max())],
        "image_source_id": bundle.image_source_id, "field_source_id": field.source_id, "encoding_source_id": enc.source_id,
        "reference_frame_id": bundle.image_reference_frame_id, "frequency_reference_id": bundle.image_frequency_reference_id,
        "registration_evidence": bundle.registration_evidence, "measured_support_source": bundle.support_source,
        "measured_readouts": int(bundle.measured_mask_zy.sum()) if bundle.measured_mask_zy is not None else None,
        "field_domain_check": "conservative valid-node bounds exclusion only; actual interpolated coverage is a later stage",
        "scope": "in-memory contract only; no field interpolation/coverage, signal preparation, CP or physical accuracy assessment"}
    return EMValidationReport(tuple(errors), tuple(warnings), MappingProxyType(summary))
