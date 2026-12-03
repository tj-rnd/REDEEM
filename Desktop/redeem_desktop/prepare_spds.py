"""Prepare a B0 setup from supported MaRGE SPDS and Cartesian acquisitions."""

import json
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import loadmat

from redeem import ImageGeometry, read_mrd
from redeem.em import EM_CONVENTION, OffResonanceMap

from .em_hdf5 import _member
from .image_export import read_portable_acquisition
from .prepare_marge import is_poisson_rare, rare_layout
from .workspace import _file_digest


GAMMA_HZ_PER_T = 42.57747892e6
SCAN_METADATA = ("REDEEM_STIRLLR_source", "REDEEM_MaRGE_source")
SCAN_AXES = ("k_partition", "k_phase", "k_read")
WORLD_FRAME = "encoded_scanner_xyz"


def _scan_grid(path):
    scan = read_mrd(path, support_policy="records")
    source = scan.metadata
    header = source["mrd_header"]
    parameters = header.user_parameters
    records = [p for p in parameters.user_parameter_string
               if p.name in SCAN_METADATA] if parameters else []
    if len(records) != 1 or source.get("source_format") != "MRD1":
        raise ValueError(
            "Choose an ISMRMRD scan converted from a supported MaRGE acquisition. "
            "For this scan, use Package a registered map with its matching NPZ and JSON files."
        )

    dataset = source["source_dataset"]
    try:
        entry = records[0]
        record = json.loads(entry.value)
        sequence = record.get("sequence") if isinstance(record, dict) else None
        supported = (sequence == "STIRLLR" if entry.name == "REDEEM_STIRLLR_source"
                     else rare_layout(sequence) is not None)
        if not supported:
            raise ValueError("The sequence disagrees with the conversion metadata.")
        verified_shift = record.get("verified_fov_shift_mm")
        if is_poisson_rare(sequence) and verified_shift is None:
            raise ValueError("The Poisson scan does not have a verified FoV phase ramp.")
        shift = np.asarray(record["stored_fov_shift_mm"] if verified_shift is None else verified_shift, dtype=float)
        dwell_us = float(record["dwell_us"])
        with h5py.File(path, "r") as file:
            group = _member(file[dataset], "redeem_source", h5py.Group)
            axes = [_member(group, name, h5py.Dataset)[()] for name in SCAN_AXES]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"The scan is missing usable MaRGE acquisition metadata. {error}") from error

    original_input, _ = read_portable_acquisition(path, scan)
    if _file_digest(path) != source["source_sha256"]:
        raise ValueError("The scan changed while it was being read. Choose it again.")
    shape = scan.data.shape
    scanner_axes = record.get("axes_read_phase_slice")
    if (not isinstance(scanner_axes, list) or len(scanner_axes) != 3
            or any(type(axis) is not int for axis in scanner_axes) or sorted(scanner_axes) != [0, 1, 2]):
        raise ValueError("The conversion needs a scanner axis for each of readout, phase and partition.")
    if sequence == "STIRLLR" and scanner_axes != [2, 1, 0]:
        raise ValueError("This SPDS import expects the STIRLLR readout, phase and partition along scanner Z, Y and X.")
    if record.get("shape_zyx") != list(shape) or shift.shape != (3,) or not np.isfinite(shift).all():
        raise ValueError("The scan's stored matrix or FoV shift is inconsistent.")
    imaging = source["mrd_first_imaging_header"]
    if not np.isfinite(dwell_us) or dwell_us <= 0 or float(np.float32(dwell_us)) != imaging._mrd1_sample_time_us:
        raise ValueError("The conversion dwell disagrees with the ISMRMRD imaging readouts.")

    if imaging.center_sample != shape[-1] // 2:
        raise ValueError("The acquisition does not declare a centered spin-echo readout.")

    fov = header.encoding[0].encoded_space.field_of_view_mm
    pitches, excluded = [], {}
    for name, axis, count, extent in zip(
            SCAN_AXES, axes, shape, (fov.z, fov.y, fov.x), strict=True):
        if axis.shape != (count,) or count < 2 or not np.isrealobj(axis) or not np.isfinite(axis).all():
            raise ValueError(f"The scan has an invalid {name} grid.")
        step = float((axis[-1] - axis[0]) / (count - 1))
        if (step == 0 or not np.allclose(np.diff(axis), step, rtol=1e-6)
                or not np.isclose(abs(step) * extent, 1000, rtol=.003)):
            raise ValueError(f"The scan's {name} grid is inconsistent with its Cartesian FoV.")
        # RARE's frame follows the nominal image FoV. Its sampled axes give
        # polarity and can include a small ADC raster offset or spacing difference.
        pitch = (1000 / (count * step) if sequence == "STIRLLR" or verified_shift is not None
                 else np.copysign(extent / count, step))
        pitches.append(pitch)
        # Reversed even grids wrap their first Nyquist voxel in the reference.
        # Mask that voxel plane because it does not follow the regular affine.
        if pitch < 0 and count % 2 == 0:
            excluded[name] = 0

    affine = np.eye(4)
    affine[:3, :3] = 0
    affine[scanner_axes, np.arange(3)] = pitches[::-1]
    center = np.asarray(shape[::-1]) // 2
    affine[:3, 3] = -shift - affine[:3, :3] @ center
    details = {
        "schema": 1, "convention": EM_CONVENTION,
        "input": original_input or {"sha256": source["source_sha256"], "dataset": dataset},
        "affine_xyz_to_world_mm": affine.tolist(), "world_frame": WORLD_FRAME,
        "fourier_origin_world_mm": (affine @ np.r_[center, 1])[:3].tolist(),
        "effective_readout_times_s": ((np.arange(shape[-1]) - imaging.center_sample) * (dwell_us * 1e-6)).tolist(),
        "intensity_domain": "signal", "correction_state": "uncorrected",
        "registration_evidence": (
            f"{sequence} FoV shift and signed Cartesian grid from the ISMRMRD conversion. "
            "Trilinear sampling requires valid contributing nodes. Wrapped FFT boundaries are excluded."
        ),
        "exploratory": {
            "source_scan": {"name": path.name, "sha256": source["source_sha256"],
                            "scanner_export": record.get("source_mat")},
            "imaging_center_hz": header.experimental_conditions.h1resonance_frequency_hz,
            "frequency_adjustment_hz": 0, "frequency_alignment_verified": False,
            "shim_alignment_verified": False, "spatial_alignment_verified": False,
            "dwell_us": dwell_us, "dwell_source": f"{sequence} conversion and centered ISMRMRD readouts",
            "imaging_sequence": sequence,
            "excluded_grid_indices": excluded,
        },
    }
    return shape, affine, details


def _legacy_spds_field(mat, raw, fov):
    """Unpack valid nodes from the legacy SPDS point table."""
    table = np.asarray(mat.get("mapList"))
    if (table.ndim != 2 or table.shape[1] != 4 or len(table) == 0
            or not np.isrealobj(table) or not np.isfinite(table).all()):
        raise ValueError("This SPDS export needs a finite 3D mapList field table.")
    map_shift = np.asarray(mat.get("dfov", [0, 0, 0]))
    if map_shift.shape != (3,) or np.any(map_shift != 0):
        raise ValueError("This SPDS point table needs a centered map FoV.")

    shape_xyz = np.asarray(raw.shape[::-1])
    pitch = 10 * fov / shape_xyz
    center = (shape_xyz - 1) / 2
    node_xyz = 1000 * table[:, :3] / pitch + center
    if (np.any(node_xyz < -1e-7) or np.any(node_xyz > shape_xyz - 1 + 1e-7)
            or not np.allclose(node_xyz, np.rint(node_xyz), rtol=0, atol=1e-7)):
        raise ValueError("The SPDS mapList coordinates disagree with its declared field grid.")

    # The legacy export writes the reversed, transposed array in mapList.
    # Its correction reference negates the table coordinates in scanner space.
    indices = tuple((shape_xyz - 1 - np.rint(node_xyz).astype(int))[:, ::-1].T)
    if not np.allclose(raw[indices], table[:, 3], rtol=1e-10, atol=1e-15):
        raise ValueError("The SPDS mapList values disagree with its saved field array.")
    covered = np.zeros(raw.shape, dtype=bool)
    covered[indices] = True
    if np.count_nonzero(covered) != len(table):
        raise ValueError("The SPDS mapList contains duplicate field coordinates.")
    offsets = np.zeros(raw.shape, dtype=float)
    # Match the legacy RARE conjugate-phase sign convention (B0 field / readout gradient).
    offsets[indices] = GAMMA_HZ_PER_T * table[:, 3]
    grid = [((np.arange(n) - origin) * step)
            for n, origin, step in zip(shape_xyz[::-1], center[::-1], pitch[::-1], strict=True)]
    return grid, offsets, covered


def _centered_spds_field(mat, raw, mask, fov):
    """Decode the stored center-referenced field on the checked table grid."""
    grid, offsets, covered = _legacy_spds_field(mat, raw, fov)
    if mask.shape != raw.shape or not np.array_equal(covered, ~mask.astype(bool)):
        raise ValueError("The SPDS voxel mask disagrees with its saved field table.")

    # This export stores the centered field in ascending table XYZ order.
    # Convert to ascending lab coordinates and the ZYX storage of the raw field.
    shifted = np.asarray(mat.get("B0mapShifted"))
    if shifted.shape != raw.shape[::-1] or shifted.dtype.kind not in "fiu":
        raise ValueError("This SPDS export needs its center-referenced B0mapShifted volume.")
    shifted_hz = GAMMA_HZ_PER_T * shifted[::-1, ::-1, ::-1].transpose(2, 1, 0)[covered]
    if not np.isfinite(shifted_hz).all():
        raise ValueError("The centered SPDS field needs finite values at covered nodes.")
    reference_change = shifted_hz - offsets[covered]
    shift_hz = float(np.median(reference_change))
    if not np.allclose(reference_change, shift_hz, rtol=0, atol=1e-10 * GAMMA_HZ_PER_T):
        raise ValueError("The centered SPDS field does not differ from the saved field by one reference offset.")
    offsets[covered] = shifted_hz
    return grid, offsets, covered, shift_hz


def _spds_field(path, *, expected_sha256=None):
    digest = _file_digest(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Choose the original SPDS MAT used to prepare this setup. The selected file’s SHA-256 differs.")
    names = ["seqName", "b_field", "mask", "fov", "nPoints", "interpOrder", "axesOrientation", "shimming",
             "mapList", "dfov", "larmorFreq", "B0mapShifted"]
    mat = loadmat(path, variable_names=names, squeeze_me=True)
    if _file_digest(path) != digest:
        raise ValueError("The SPDS file changed while it was being read. Choose it again.")
    sequence = mat.get("seqName")
    if not isinstance(sequence, str) or sequence not in ("SPDS", "SPDS_PEPE") or not set(names[:6]) <= mat.keys():
        raise ValueError("Choose a 3D SPDS MAT export with its B0 field, mask and grid metadata.")
    if "axesOrientation" in mat and not np.array_equal(mat["axesOrientation"], [0, 1, 2]):
        raise ValueError("The SPDS axis order differs from the supported scanner-coordinate layout.")

    raw, mask = mat["b_field"], mat["mask"]
    fov, points, order = (np.asarray(mat[key]) for key in ("fov", "nPoints", "interpOrder"))
    if (raw.ndim != 3 or min(raw.shape) < 2 or not np.isrealobj(raw)
            or fov.shape != (3,) or not np.isfinite(fov).all() or np.any(fov <= 0)
            or points.shape != (3,) or not np.isfinite(points).all() or np.any(points < 1)
            or np.any(points != np.rint(points)) or order.shape != () or not np.isfinite(order)
            or order < 1 or order != np.rint(order)
            or not np.array_equal(np.asarray(raw.shape[::-1]), points * order)):
        raise ValueError("The SPDS field dimensions and FoV disagree with its declared 3D grid.")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("The SPDS mask must be binary.")
    reference_shift_hz = None
    if sequence == "SPDS_PEPE":
        grid, offsets, covered, reference_shift_hz = _centered_spds_field(mat, raw, mask, fov)
        layout = "SPDS center-referenced field table (mapList)"
    elif mask.shape == raw.shape:
        # This SPDS layout flips the first and third stored axes and uses
        # signed frequency offsets on endpoint-inclusive scanner coordinates.
        covered = ~mask[::-1, :, ::-1].astype(bool)
        if not covered.any() or not np.isfinite(raw[::-1, :, ::-1][covered]).all():
            raise ValueError("The SPDS field needs finite values at covered nodes.")
        offsets = -GAMMA_HZ_PER_T * np.where(covered, raw[::-1, :, ::-1], 0)
        grid = [np.linspace(-5 * extent, 5 * extent, count)
                for extent, count in zip(fov[::-1], raw.shape, strict=True)]
        layout = "SPDS voxel mask"
    elif mask.shape == (int(np.prod(points)),):
        grid, offsets, covered = _legacy_spds_field(mat, raw, fov)
        layout = "SPDS legacy field table (mapList)"
    else:
        raise ValueError("Choose an SPDS export with a voxel mask or a supported legacy field table.")

    shim = np.asarray(mat.get("shimming", []))
    carrier = np.asarray(mat.get("larmorFreq", np.nan))
    provenance = {"name": path.name, "sha256": digest, "valid_nodes": int(covered.sum()), "layout": layout,
                  "carrier_hz": float(carrier * 1e6) if carrier.ndim == 0 and np.isfinite(carrier) else None,
                  "shimming": shim.tolist() if shim.shape == (3,) and np.isfinite(shim).all() else None}
    if reference_shift_hz is not None:
        provenance.update(field_reference="B0mapShifted", stored_reference_shift_hz=reference_shift_hz)
    return grid, offsets, covered, provenance


def _native_spds_map(grid, offsets, support, field, source_sha256):
    """Preserve the decoded SPDS samples on their scanner-coordinate grid."""
    affine = np.eye(4)
    for axis, nodes in enumerate(reversed(grid)):
        affine[axis, axis] = nodes[1] - nodes[0]
        affine[axis, 3] = nodes[0]
    return OffResonanceMap(
        values=np.where(support, offsets, np.nan), valid_mask=support,
        geometry=ImageGeometry(affine_xyz_to_world_mm=affine, world_frame=field.geometry.world_frame),
        units="Hz", reference_frame_id=field.reference_frame_id,
        frequency_reference_id=field.frequency_reference_id, source_id=source_sha256,
    )


def original_spds_sha256(field, details):
    """Return the source identity when a saved setup used the SPDS field as supplied."""
    exploratory = details.get("exploratory")
    source = exploratory.get("source_spds") if isinstance(exploratory, dict) else None
    digest = source.get("sha256") if isinstance(source, dict) else None
    if (field is not None and isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest)
            and field.frequency_reference_id == f"spds_as_supplied_{digest}"):
        return digest
    return None


def load_native_spds_field(spds_path, field, details):
    """Recover the original SPDS grid for a legacy FoV plot after verifying the source."""
    digest = original_spds_sha256(field, details)
    if digest is None:
        raise ValueError("The saved setup does not identify a matching original SPDS field.")
    grid, offsets, support, _ = _spds_field(Path(spds_path), expected_sha256=digest)
    return _native_spds_map(grid, offsets, support, field, digest)


def prepare_spds_setup(spds_path, scan_path, *, include_native=False):
    """Prepare the scan-grid B0 field and optionally retain its original SPDS grid."""
    shape, affine, details = _scan_grid(Path(scan_path))
    grid, offsets, support, provenance = _spds_field(Path(spds_path))
    # The affine maps image indices in readout/phase/partition order to XYZ.
    # The field grid is indexed in scanner Z/Y/X order.
    indices_xyz = np.moveaxis(np.indices(shape, dtype=float), 0, -1)[..., ::-1]
    positions = (indices_xyz @ affine[:3, :3].T + affine[:3, 3])[..., ::-1]
    values_at = RegularGridInterpolator(grid, offsets, bounds_error=False, fill_value=0)
    support_at = RegularGridInterpolator(grid, support.astype(float), bounds_error=False, fill_value=0)
    valid = support_at(positions) >= 1 - 1e-12
    for axis, name in enumerate(SCAN_AXES):
        if name in details["exploratory"]["excluded_grid_indices"]:
            valid.swapaxes(0, axis)[0] = False
    if not valid.any():
        raise ValueError("The selected SPDS map has no valid field coverage on the scan grid.")

    frame = "spds_stir" if details["exploratory"]["imaging_sequence"] == "STIRLLR" else "spds_marge"
    frame_id = f"{frame}_{details['input']['sha256']}"
    frequency_id = f"spds_as_supplied_{provenance['sha256']}"
    details.update(reference_frame_id=frame_id, frequency_reference_id=frequency_id)
    details["exploratory"]["source_spds"] = provenance
    details["registration_evidence"] += f" Map placement uses the {provenance['layout']} scanner convention."
    field = OffResonanceMap(
        values=np.where(valid, values_at(positions), np.nan), valid_mask=valid,
        geometry=ImageGeometry(affine_xyz_to_world_mm=affine, world_frame=WORLD_FRAME),
        units="Hz", reference_frame_id=frame_id, frequency_reference_id=frequency_id,
        source_id=provenance["sha256"],
    )
    if include_native:
        return field, details, _native_spds_map(grid, offsets, support, field, provenance["sha256"])
    return field, details
