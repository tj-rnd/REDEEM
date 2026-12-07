"""Convert supported MaRGE exports into Cartesian ISMRMRD acquisitions."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import tempfile

import ismrmrd
import numpy as np
from scipy.io import loadmat, whosmat

from redeem import read_mrd, read_noise_mrd, reconstruct_fft

from .workspace import _file_digest


FIELDS = ("seqName nScans nPoints fov dfov axesOrientation mask2D kSpace3Draw kSpace3D "
          "sampledPreDfov sampledCartesian image3D bw_MHz larmorFreq repetitionTime echoSpacing "
          "etl").split()
RARE_LAYOUTS = {"RARE": ("dataFull", "bw"), "RarePyPulseq": ("data_full", "bw_MHz")}
RARE_FIELDS = ("seqName nScans nPoints fov dfov axesOrientation kSpace3D image3D sampledCartesian "
               "sampling_period_us larmorFreq repetitionTime echoSpacing etl data_noise").split()
PYPULSEQ_IMAGING_FIELDS = ("add_rd_points", "n_readouts", "data_decimated",
                           "data_dummy", "data_signal", "sweepOrder")
PYPULSEQ_BATCH_FIELDS = (*PYPULSEQ_IMAGING_FIELDS, "nNoise")
PYPULSEQ_PADDED_NOISE_FIELDS = ("addRdPoints", "n_readouts", "data_decimated",
                                "data_dummy", "data_signal", "sweepOrder")
ACQUISITION_KINDS = ("stir", "rare")


def is_poisson_rare(sequence):
    return isinstance(sequence, str) and re.fullmatch(r"RarePyPulseq_poisson(?:_[0-9]+)?", sequence) is not None


def rare_layout(sequence):
    if not isinstance(sequence, str):
        return None
    return RARE_LAYOUTS.get("RarePyPulseq" if is_poisson_rare(sequence) else sequence)


@dataclass
class Acquisition:
    data: np.ndarray
    measured: np.ndarray
    noise: np.ndarray
    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    image: np.ndarray
    info: dict


def inspect_mat(path):
    fields = {name: dims for name, dims, _ in whosmat(path)}
    if "seqName" in fields:
        sequence = loadmat(path, variable_names=["seqName"], squeeze_me=True).get("seqName")
        if sequence == "STIRLLR" and {"kSpace3Draw", "sampledPreDfov", "sampledCartesian", "mask2D"} <= fields.keys():
            return "stir", f"STIRLLR · {' × '.join(map(str, fields['kSpace3Draw']))} (slice × phase × readout)"
        layout = rare_layout(sequence)
        if layout is not None:
            raw_name, bandwidth_name = layout
            required = {raw_name, bandwidth_name, "kSpace3D", "sampledCartesian", "image3D"}
            if is_poisson_rare(sequence):
                required.update({"mask", *PYPULSEQ_IMAGING_FIELDS})
            if required <= fields.keys():
                return "rare", f"{sequence} · {' × '.join(map(str, fields['kSpace3D']))} (slice × phase × readout)"
    if "mapList" in fields and fields["mapList"][-1] == 4:
        return "spds", f"SPDS map · {fields['mapList'][0]:,} saved points"
    return None, "Choose a supported MaRGE Cartesian acquisition (STIRLLR, RARE, RARE PyPulseq or RARE PyPulseq Poisson) or an SPDS map."

def _near(left, right, label):
    ref = np.max(np.abs(right))
    if not np.allclose(left, right, rtol=2e-10, atol=2e-12 * ref):
        raise ValueError(label)


def _cartesian_axes(table, shape, encoding_fov):
    coords = (table[0, 0, :, 0].real, table[0, :, 0, 1].real, table[:, 0, 0, 2].real)
    grids = (coords[0], coords[1][:, None], coords[2][:, None, None])
    for column, (vector, grid, extent) in enumerate(zip(coords, grids, encoding_fov, strict=True)):
        step = vector[1] - vector[0]
        if (not np.array_equal(table[..., column].real, np.broadcast_to(grid, shape))
                or not np.allclose(np.diff(vector), step, rtol=.003)
                or not np.isclose(abs(step) * extent / 1000, 1, rtol=.003)):
            raise ValueError("The acquired k-space must use a regular separable Cartesian grid.")
    return coords


def _noise_count(value):
    count = np.asarray(value)
    if count.size != 1 or count.dtype.kind not in "iuf":
        return None
    count = count.item()
    return int(count) if np.isfinite(count) and count >= 0 and count == int(count) else None


def _readout_noise_for_mrd(noise, nx):
    if noise.ndim != 2 or noise.shape[1] != nx or not np.iscomplexobj(noise):
        raise ValueError("Noise needs complex readouts of the same length as imaging.")
    with np.errstate(over="ignore", invalid="ignore"):
        stored = noise.astype(np.complex64)
    if not np.isfinite(stored).all():
        raise ValueError("Noise readouts contain nonfinite or out-of-range values.")
    return stored


def _stir_noise(mat, nx):
    noise = np.asarray(mat.get("data_noise", []))
    count = _noise_count(mat.get("nNoise"))
    if not noise.size and ("nNoise" not in mat or count == 0):
        return np.empty((0, nx), dtype=np.complex64), {}
    noise = np.atleast_2d(noise)
    if noise.shape[0] != count or not noise.size:
        raise ValueError("The embedded STIRLLR noise readouts disagree with the saved noise count.")
    return noise, {"noise_source": "MAT data_noise; calibration preprocessing not established"}


def read_stir(path):
    digest = _file_digest(path)
    mat = loadmat(path, variable_names=[*FIELDS, "data_noise", "nNoise"], squeeze_me=True)
    missing = [name for name in FIELDS if name not in mat]
    if missing:
        raise ValueError(f"STIRLLR export is missing {', '.join(missing)}.")
    if mat["seqName"] != "STIRLLR" or mat["nScans"] != 1:
        raise ValueError("Choose a single-repeat, single-volume STIRLLR MAT export.")

    raw, data, image = (mat[name] for name in ("kSpace3Draw", "kSpace3D", "image3D"))
    if raw.ndim != 3 or raw.shape != data.shape or data.shape != image.shape or min(data.shape) < 2:
        raise ValueError("The three Cartesian volumes must have the same 3D shape.")
    if not all(np.iscomplexobj(array) and np.isfinite(array).all() for array in (raw, data, image)):
        raise ValueError("The stored k-space and reference image must contain finite complex values.")
    nz, ny, nx = data.shape
    if not np.array_equal(mat["nPoints"], (nx, ny, nz)):
        raise ValueError("The declared matrix size does not match the saved data.")

    mask = np.asarray(mat["mask2D"])
    if mask.shape != (nz, ny) or not np.isin(mask, (0, 1)).all():
        raise ValueError("The acquisition needs a binary mask over phase and slice encoding.")
    mask = mask.astype(bool)
    if not mask.any() or any(not np.array_equal(np.any(array != 0, axis=-1), mask) for array in (raw, data)):
        raise ValueError("The saved mask and measured k-space lines disagree.")

    axes = np.asarray(mat["axesOrientation"])
    fov, shift = np.asarray(mat["fov"]), np.asarray(mat["dfov"])
    if (axes.shape != (3,) or not np.array_equal(np.sort(axes), (0, 1, 2))
            or fov.shape != (3,) or shift.shape != (3,) or not np.isfinite((fov, shift)).all() or np.any(fov <= 0)):
        raise ValueError("The export needs scanner axis order, a positive FoV and a finite FoV shift.")
    axes = axes.astype(int)
    encoding_fov = (10 * fov[axes]).astype(float)
    pre, post = mat["sampledPreDfov"], mat["sampledCartesian"]
    if pre.shape != (data.size, 4) or post.shape != pre.shape:
        raise ValueError("The saved Cartesian coordinate and signal tables have the wrong shape.")
    if not np.isfinite(pre).all() or not np.isfinite(post).all():
        raise ValueError("The Cartesian coordinate and signal tables must be finite.")
    pre = pre.reshape((*data.shape, 4))
    post = post.reshape((*data.shape, 4))
    if (np.any(post[..., :3].imag) or not np.array_equal(pre[..., :3], post[..., :3])
            or not np.array_equal(pre[..., 3], raw) or not np.array_equal(post[..., 3], data)):
        raise ValueError("The Cartesian tables do not reproduce the recorded k-space arrays.")
    coords = _cartesian_axes(post, data.shape, encoding_fov)
    radians = -2 * np.pi * (post[mask][..., :3].real @ (shift[axes] / 1000))
    _near(raw[mask] * np.exp(1j * radians), data[mask],
          "The stored FoV shift does not reproduce the measured samples. Check the export version.")

    try:
        noise, noise_info = _stir_noise(mat, nx)
        noise = _readout_noise_for_mrd(noise, nx)
    except ValueError as error:
        noise = np.empty((0, nx), dtype=np.complex64)
        noise_info = {"noise_omission_reason": str(error)}
    numeric = {name: float(mat[name]) for name in ("bw_MHz", "larmorFreq", "repetitionTime", "echoSpacing", "etl")}
    if not all(np.isfinite(value) and value > 0 for value in numeric.values()):
        raise ValueError("The acquisition timing, bandwidth and frequency fields must be positive.")
    if _file_digest(path) != digest:
        raise ValueError("The source MAT changed while reading. Choose it again.")
    info = {
        "source_mat": path.name, "source_sha256": digest, "sequence": "STIRLLR",
        "shape_zyx": [nz, ny, nx], "measured_readouts": int(mask.sum()), "possible_readouts": mask.size,
        "fov_read_phase_slice_mm": encoding_fov.tolist(), "axes_read_phase_slice": axes.tolist(),
        "stored_fov_shift_mm": shift.astype(float).tolist(), "dwell_us": 1 / numeric["bw_MHz"],
        "frequency_hz": round(numeric["larmorFreq"] * 1e6), "tr_ms": numeric["repetitionTime"],
        "echo_spacing_ms": numeric["echoSpacing"], "echo_train": int(numeric["etl"]),
        "noise_readouts": len(noise), "noise_source": None, **noise_info,
        "trajectory": "Original storage order and acquired mask; coordinate vectors in cycles/m",
        "em_registration": "Not established",
    }
    return Acquisition(data, mask, noise, coords, image, info)


def _pypulseq_batch_readouts(mat, width, repeats, *, imaging_rows=None):
    sizes = mat["n_readouts"].ravel()
    decimated = mat["data_decimated"].ravel()
    if (width <= 0 or not len(sizes) or sizes.dtype.kind not in "iuf" or not np.isfinite(sizes).all()
            or np.any(sizes <= 0) or np.any(sizes % width) or sizes.sum() * repeats != len(decimated)):
        raise ValueError("The saved RARE readout counts disagree with the ADC batch layout.")
    spans = sizes.astype(np.int64) // width
    dummy, remainder = divmod(mat["data_dummy"].size, len(spans) * repeats * width)
    if remainder:
        raise ValueError("The saved RARE dummy readouts disagree with the batch layout.")
    if imaging_rows is None:
        first_noise = _noise_count(mat["nNoise"])
        if first_noise is None:
            raise ValueError("The saved RARE noise count disagrees with the ADC batch layout.")
    else:
        # In a Poisson export, the explicit mask supplies the imaging rows per
        # repeat. The first prefix accounts for the rows after the dummy
        # readouts and the documented single noise readout in each later batch.
        first_noise = int(spans.sum()) - imaging_rows - dummy * len(spans) - (len(spans) - 1)
    decimated = decimated.reshape(-1, width)
    batches = [[] for _ in range(repeats)]
    recorded_noise, recorded_imaging = [], []
    offset = 0
    for batch, span in enumerate(spans):
        count = first_noise if batch == 0 else 1
        if not 0 <= count <= span - dummy:
            raise ValueError("The saved RARE readout counts disagree with the batch layout.")
        for chunks in batches:
            recorded_noise.append(decimated[offset:offset + count])
            signals = decimated[offset + count + dummy:offset + span]
            chunks.append(signals)
            recorded_imaging.append(signals)
            offset += span
    if not np.array_equal(np.concatenate(recorded_imaging).ravel(), mat["data_signal"].ravel()):
        raise ValueError("The saved RARE imaging windows cannot be matched to the ADC batches.")
    return np.concatenate(recorded_noise), np.stack([np.concatenate(chunks) for chunks in batches]), first_noise


def _pypulseq_noise_crop(mat, raw, noise):
    """Recover the actual imaging crop from the reordered scanner readouts."""
    if not set(PYPULSEQ_BATCH_FIELDS) <= mat.keys():
        return noise, None
    repeats, _, _, nx = raw.shape
    extra = _noise_count(mat["add_rd_points"])
    if extra is None:
        raise ValueError("The saved RARE batch readouts cannot establish the imaging crop.")
    width = nx + 2 * extra
    windows, scans, _ = _pypulseq_batch_readouts(mat, width, repeats)
    if not np.array_equal(windows[:, extra:extra + nx], noise):
        raise ValueError("The saved RARE noise windows cannot be matched to the ADC batches.")
    crop = _pypulseq_imaging_crop(mat, raw, scans, extra)
    return windows[:, crop:crop + nx], crop


def _pypulseq_imaging_crop(mat, raw, scans, extra):
    """Match the entire complex imaging table to one crop of the ADC windows."""
    repeats, partitions, phases, nx = raw.shape
    width = nx + 2 * extra
    sweep = mat["sweepOrder"].ravel()
    if (extra < 0 or not np.array_equal(np.sort(sweep), np.arange(phases))
            or scans.shape != (repeats, partitions * phases, width)):
        raise ValueError("The saved RARE batch readouts cannot establish the imaging crop.")
    reordered = scans.reshape(repeats, partitions, phases, width)[:, :, np.argsort(sweep)]
    # Locate candidate offsets from the strongest saved sample, then check every row.
    i, z, y, x = np.unravel_index(np.abs(raw).argmax(), raw.shape)
    candidates = np.flatnonzero(reordered[i, z, y, x:x + 2 * extra + 1] == raw[i, z, y, x])
    matches = [int(start) for start in candidates
               if np.array_equal(reordered[..., start:start + nx], raw)]
    if len(matches) != 1:
        raise ValueError("The RARE imaging crop could not be identified uniquely from the saved readouts.")
    return matches[0]


def _pypulseq_padded_imaging_crop(mat, raw):
    """Verify legacy ADC imaging and identify its crop independently of noise."""
    repeats, partitions, phases, nx = raw.shape
    extra = _noise_count(mat["addRdPoints"])
    if extra is None:
        raise ValueError("The saved legacy RARE readout padding is invalid.")
    width = nx + 2 * extra
    sizes = mat["n_readouts"].ravel()
    blocks = len(sizes) * repeats
    if (not blocks or sizes.dtype.kind not in "iuf" or not np.isfinite(sizes).all()
            or np.any(sizes <= 0) or np.any(sizes % width) or sizes.sum() != partitions * phases * width):
        raise ValueError("The saved legacy RARE readout counts disagree with the ADC batch layout.")
    dummy, remainder = divmod(mat["data_dummy"].size, blocks * width)
    decimated = mat["data_decimated"].ravel()
    if remainder or decimated.size != (partitions * phases * repeats + blocks * (1 + dummy)) * width:
        raise ValueError("The saved legacy RARE dummy readouts disagree with the batch layout.")

    decimated = decimated.reshape(-1, width)
    batches = [[] for _ in range(repeats)]
    recorded_noise, recorded_dummy, recorded_imaging = [], [], []
    offset = 0
    for size in sizes:
        span = int(size) // width + 1 + dummy
        for chunks in batches:
            recorded_noise.append(decimated[offset])
            recorded_dummy.append(decimated[offset + 1:offset + 1 + dummy])
            signals = decimated[offset + 1 + dummy:offset + span]
            recorded_imaging.append(signals)
            chunks.append(signals)
            offset += span
    windows = np.stack(recorded_noise)
    if (not np.array_equal(np.concatenate(recorded_dummy).ravel(), mat["data_dummy"].ravel())
            or not np.array_equal(np.concatenate(recorded_imaging).ravel(), mat["data_signal"].ravel())):
        raise ValueError("The saved legacy RARE dummy and imaging readouts disagree with the ADC batches.")
    scans = np.stack([np.concatenate(chunks) for chunks in batches])
    return windows, _pypulseq_imaging_crop(mat, raw, scans, extra)


def _poisson_readouts(mat, data, raw, repeats):
    """Verify the explicit mask, reordered scan average, and ADC crop."""
    nz, ny, nx = data.shape
    mask = mat["mask"]
    if mask.shape != (nz, ny) or not np.isin(mask, (0, 1)).all() or not mask.any():
        raise ValueError("The Poisson export needs a nonempty binary phase/partition mask.")
    measured = mask.astype(bool)
    declared_extra = mat["add_rd_points"].item()
    if not np.isfinite(declared_extra) or declared_extra < 0 or declared_extra != int(declared_extra):
        raise ValueError("The Poisson extra readout point count is invalid.")
    extra = int(declared_extra)
    width = nx + 2 * extra
    if raw.shape != (nz, ny, width) or np.any(raw[~measured]) or np.any(data[~measured]):
        raise ValueError("Choose a zero-filled Poisson export with raw and cropped readouts on the saved mask.")
    windows, scans, first_noise = _pypulseq_batch_readouts(mat, width, repeats, imaging_rows=int(measured.sum()))

    # Each partition stores a permutation of its own acquired phase lines, in
    # ascending mask order after sorting. Entire partitions may be absent.
    sweep = mat["sweepOrder"].ravel()
    offsets = np.r_[0, np.cumsum(measured.sum(axis=1))]
    groups = [sweep[start:stop] for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]
    if (scans.shape[1] != offsets[-1] or len(sweep) != offsets[-1]
            or any(not np.array_equal(np.sort(group), np.arange(len(group))) for group in groups)):
        raise ValueError("The saved Poisson sweep order does not match the acquired mask.")
    ordered = np.concatenate([start + np.argsort(group) for start, group in zip(offsets[:-1], groups, strict=True)])
    averaged = scans.mean(axis=0)[ordered]
    if not np.array_equal(averaged, raw[measured]):
        raise ValueError("The Poisson ADC batches do not reproduce the saved average readouts.")

    # The noise export starts at the nominal center crop. Match the offset
    # actually used for imaging so calibration retains the same native samples.
    magnitudes = np.abs(data[measured])
    row, sample = np.unravel_index(magnitudes.argmax(), magnitudes.shape)
    tolerance = 2e-12 * magnitudes[row, sample]
    candidates = np.flatnonzero(np.isclose(np.abs(averaged[row, sample:sample + 2 * extra + 1]),
                                          magnitudes[row, sample], rtol=2e-10, atol=tolerance))
    matches = [int(i) for i in candidates if np.allclose(np.abs(averaged[:, i:i + nx]), magnitudes,
                                                        rtol=2e-10, atol=tolerance)]
    if len(matches) != 1:
        raise ValueError("The Poisson imaging crop could not be identified uniquely from the saved readouts.")
    crop = matches[0]
    return measured, raw[..., crop:crop + nx], windows, first_noise, crop


def _poisson_noise(mat, windows, first_noise, crop, nx):
    extra = (windows.shape[1] - nx) // 2
    if not np.iscomplexobj(windows) or not np.isfinite(windows).all():
        raise ValueError("The embedded Poisson noise readouts must contain finite complex values.")
    if (len(windows) or "nNoise" in mat) and _noise_count(mat.get("nNoise")) != first_noise:
        raise ValueError("The saved Poisson noise count disagrees with the verified ADC batch layout.")
    side_table = mat.get("data_noise")
    if (side_table is not None and (len(windows) or side_table.size)
            and not np.array_equal(windows[:, extra:extra + nx], side_table)):
        raise ValueError("The saved Poisson noise windows cannot be matched to the ADC batches.")
    return windows[:, crop:crop + nx]


def _verify_fov_shift(raw, final, coords, axes, stored_mm):
    """Measure the signed FoV phase ramp when native readouts support it."""
    def operator(shift_mm):
        phase = 0.
        for dim, (axis, k) in enumerate(zip(axes[::-1], coords[::-1], strict=True)):
            shape = [1, 1, 1]
            shape[dim] = raw.shape[dim]
            phase = phase + (k[:raw.shape[dim]] * (shift_mm[axis] * .001)).reshape(shape)
        return np.exp(-2j * np.pi * phase)

    tolerance = 2e-12 * np.max(np.abs(final))
    if np.allclose(raw * operator(stored_mm), final, rtol=2e-10, atol=tolerance):
        return stored_mm.tolist()

    ratio = np.divide(final, raw, out=np.zeros_like(final), where=raw != 0)
    inferred = np.empty(3)
    for dim, (axis, k) in enumerate(zip(axes[::-1], coords[::-1], strict=True)):
        line = np.moveaxis(ratio, dim, 0)
        cross = np.vdot(line[:-1], line[1:])
        if cross == 0:
            return None
        step = (k[-1] - k[0]) / (len(k) - 1)
        inferred[axis] = -1000 * np.angle(cross) / (2 * np.pi * step)
    if np.allclose(raw * operator(inferred), final, rtol=2e-10, atol=tolerance):
        return inferred.tolist()
    return None


def read_rare(path):
    source_digest = _file_digest(path)
    names = [*RARE_FIELDS, *PYPULSEQ_BATCH_FIELDS, *PYPULSEQ_PADDED_NOISE_FIELDS, "mask",
             *(field for layout in RARE_LAYOUTS.values() for field in layout)]
    mat = loadmat(path, variable_names=names, squeeze_me=False)
    sequence = np.asarray(mat.get("seqName", "")).item()
    layout = rare_layout(sequence)
    if layout is None:
        raise ValueError("Choose a RARE, RARE PyPulseq or RARE PyPulseq Poisson acquisition.")
    raw_name, bandwidth_name = layout
    poisson = is_poisson_rare(sequence)
    optional = {"sampling_period_us", "data_noise"}
    required = (set(RARE_FIELDS) - optional) | {raw_name, bandwidth_name}
    if poisson:
        required.update({"mask", *PYPULSEQ_IMAGING_FIELDS})
    missing = required - mat.keys()
    if missing:
        raise ValueError(f"RARE export is missing {', '.join(sorted(missing))}.")

    data, image, raw = (mat[name] for name in ("kSpace3D", "image3D", raw_name))
    if (data.ndim != 3 or min(data.shape) < 2 or image.shape != data.shape
            or not all(np.iscomplexobj(array) and np.isfinite(array).all() for array in (data, image, raw))):
        raise ValueError("RARE conversion needs one finite complex Cartesian k-space and its matching 3D image.")
    nz, ny, nx = data.shape
    if not np.array_equal(mat["nPoints"].ravel(), (nx, ny, nz)):
        raise ValueError("The RARE matrix size disagrees with the saved k-space.")
    scans = mat["nScans"].item()
    if not np.isfinite(scans) or scans < 1 or scans != int(scans):
        raise ValueError("RARE needs a positive number of acquisition repeats.")
    scans = int(scans)
    if poisson:
        measured, unshifted, poisson_windows, first_noise, crop = _poisson_readouts(mat, data, raw, scans)
        measured_data = data
    else:
        if (raw.ndim != 4 or raw.shape[0] != scans
                or raw.shape[-2:] != (ny, nx) or not 0 < raw.shape[1] <= nz):
            raise ValueError("RARE needs cropped, reordered readouts for each measured partition and repeat.")
        acquired_partitions = raw.shape[1]
        measured = np.broadcast_to(np.arange(nz)[:, None] < acquired_partitions, (nz, ny)).copy()
        if np.any(data[~measured]):
            raise ValueError("Use a zero-filled RARE export so the acquired readouts can be identified.")
        # Keep the final acquired samples and check their magnitude against the repeats.
        measured_data = data[:acquired_partitions]
        unshifted = raw.mean(axis=0)
        _near(np.abs(measured_data), np.abs(unshifted),
              "The saved RARE k-space does not match the measured, reordered readouts.")

    axes, fov, shift = (mat[name].ravel() for name in ("axesOrientation", "fov", "dfov"))
    if (not np.array_equal(np.sort(axes), (0, 1, 2)) or fov.shape != (3,) or shift.shape != (3,)
            or not np.isfinite((fov, shift)).all() or np.any(fov <= 0)):
        raise ValueError("RARE needs scanner axis order, a positive FoV and a finite stored FoV shift.")
    axes = axes.astype(int)
    encoding_fov = 10 * fov[axes]
    table = mat["sampledCartesian"]
    if table.shape != (data.size, 4) or not np.isfinite(table).all() or np.any(table[:, :3].imag):
        raise ValueError("RARE needs a finite Cartesian coordinate table matching the working grid.")
    table = table.reshape((*data.shape, 4))
    if not np.array_equal(table[..., 3], data):
        raise ValueError("The Cartesian table does not reproduce the recorded RARE k-space.")
    coords = _cartesian_axes(table, data.shape, encoding_fov)

    bandwidth, carrier, repetition, echo_spacing, etl = (
        float(mat[name].item()) for name in (bandwidth_name, "larmorFreq", "repetitionTime", "echoSpacing", "etl")
    )
    if not all(np.isfinite(value) and value > 0 for value in (bandwidth, carrier, repetition, echo_spacing, etl)):
        raise ValueError("The RARE bandwidth, carrier, and sequence timing must be positive.")
    dwell = 1 / bandwidth
    if "sampling_period_us" in mat:
        native = float(mat["sampling_period_us"].item())
        if not np.isclose(native, dwell, rtol=1e-6, atol=0):
            raise ValueError("The RARE readout interval disagrees with its saved bandwidth.")
        dwell = native

    noise = np.empty((0, nx), dtype=np.complex64)
    noise_info = {}
    # The Poisson export uses a positive phase ramp in dfov convention.
    verified_shift = _verify_fov_shift(unshifted, measured_data, coords, axes, -shift if poisson else shift)
    if poisson and verified_shift is None:
        raise ValueError("The Poisson FoV phase ramp does not reproduce the saved k-space.")

    padded_windows = None
    # Identify the legacy ADC layout independently of the optional side table.
    if (sequence == "RarePyPulseq" and set(PYPULSEQ_PADDED_NOISE_FIELDS) <= mat.keys()
            and not set(PYPULSEQ_BATCH_FIELDS) <= mat.keys()):
        padded_windows, crop = _pypulseq_padded_imaging_crop(mat, raw)

    scale = 1 / np.sqrt(scans)
    try:
        if poisson:
            noise = _poisson_noise(mat, poisson_windows, first_noise, crop, nx)
            noise = noise * np.exp(-2j * np.pi * coords[0] * verified_shift[axes[0]] / 1000) * scale
            if len(noise):
                noise_info.update(imaging_noise_crop_zero_based=crop, noise_amplitude_multiplier=float(scale),
                                  noise_source="ADC batch noise matched to the imaging crop")
        elif "data_noise" in mat and mat["data_noise"].size:
            if sequence != "RarePyPulseq":
                raise ValueError("This RARE export does not establish how to match its noise to imaging.")
            noise = mat["data_noise"]
            if noise.ndim != 2 or not np.iscomplexobj(noise) or not np.isfinite(noise).all():
                raise ValueError("The RARE noise readouts do not match the cropped imaging readout.")
            noise_info["noise_source"] = "Exported cropped noise readouts"
            if padded_windows is not None:
                if not np.array_equal(padded_windows.ravel(), noise.ravel()):
                    raise ValueError("The saved legacy RARE noise windows cannot be matched to the ADC batches.")
                if verified_shift is None:
                    raise ValueError("Cannot match legacy RARE noise to the FoV phase of the saved image.")
                noise = padded_windows[:, crop:crop + nx]
                noise = noise * np.exp(-2j * np.pi * coords[0] * verified_shift[axes[0]] / 1000) * scale
                noise_info.update(imaging_noise_crop_zero_based=crop,
                                  noise_source="ADC batch noise matched to the imaging crop")
            elif noise.shape[-1] != nx:
                raise ValueError("The RARE noise readouts do not match the cropped imaging readout.")
            elif scans > 1:
                noise, crop = _pypulseq_noise_crop(mat, raw, noise)
                radians = 2 * np.pi * (table[:acquired_partitions, ..., :3].real @ (shift[axes] / 1000))
                for sign in (1, -1, 0):
                    if np.allclose(unshifted * np.exp(1j * sign * radians), measured_data,
                                   rtol=2e-10, atol=2e-12 * np.max(np.abs(measured_data))):
                        break
                else:
                    raise ValueError("Cannot match noise to the FoV phase of the averaged RARE image.")
                noise = noise * np.exp(2j * np.pi * sign * coords[0] * shift[axes[0]] / 1000) * scale
                noise_info.update(imaging_noise_crop_zero_based=crop, noise_readout_fov_phase_sign=sign)
            noise_info["noise_amplitude_multiplier"] = float(scale)
        noise = _readout_noise_for_mrd(noise, nx)
    except ValueError as error:
        noise = np.empty((0, nx), dtype=np.complex64)
        noise_info = {"noise_omission_reason": str(error)}
    if _file_digest(path) != source_digest:
        raise ValueError("The source MAT changed while reading. Choose it again.")
    info = {
        "source_mat": path.name, "source_sha256": source_digest, "sequence": sequence,
        "shape_zyx": [nz, ny, nx], "measured_readouts": int(measured.sum()), "possible_readouts": measured.size,
        "fov_read_phase_slice_mm": encoding_fov.tolist(), "axes_read_phase_slice": axes.tolist(),
        "stored_fov_shift_mm": shift.tolist(), "verified_fov_shift_mm": verified_shift, "dwell_us": dwell, "frequency_hz": round(carrier * 1e6),
        "tr_ms": repetition, "echo_spacing_ms": echo_spacing, "echo_train": int(etl),
        "noise_readouts": len(noise), "repeats_combined": int(scans),
        "noise_source": None,
        "trajectory": ("Saved Cartesian grid and explicit Poisson phase/partition mask" if poisson
                       else "Saved Cartesian grid and acquired partition count from reordered readouts"),
        "em_registration": "Not established",
        **noise_info,
    }
    return Acquisition(data, measured, noise, coords, image, info)


def _write(path, acquisition):
    x = ismrmrd.xsd
    nz, ny, nx = acquisition.data.shape
    fov_x, fov_y, fov_z = acquisition.info["fov_read_phase_slice_mm"]
    space = x.encodingSpaceType(
        matrixSize=x.matrixSizeType(x=nx, y=ny, z=nz),
        fieldOfView_mm=x.fieldOfViewMm(x=fov_x, y=fov_y, z=fov_z),
    )
    header = x.ismrmrdHeader(
        experimentalConditions=x.experimentalConditionsType(H1resonanceFrequency_Hz=acquisition.info["frequency_hz"]),
        acquisitionSystemInformation=x.acquisitionSystemInformationType(receiverChannels=1),
        sequenceParameters=x.sequenceParametersType(TR=[acquisition.info["tr_ms"]],
                                                    echo_spacing=[acquisition.info["echo_spacing_ms"]],
                                                    sequence_type=acquisition.info["sequence"]),
        encoding=[x.encodingType(
            encodedSpace=space, reconSpace=space, trajectory=x.trajectoryType.CARTESIAN,
            encodingLimits=x.encodingLimitsType(
                kspace_encoding_step_1=x.limitType(minimum=0, maximum=ny - 1, center=ny // 2),
                kspace_encoding_step_2=x.limitType(minimum=0, maximum=nz - 1, center=nz // 2),
            ), echoTrainLength=acquisition.info["echo_train"],
        )],
        userParameters=x.userParametersType(userParameterString=[
            x.userParameterStringType(
                name="REDEEM_STIRLLR_source" if acquisition.info["sequence"] == "STIRLLR" else "REDEEM_MaRGE_source",
                value=json.dumps(acquisition.info),
            ),
        ]),
    )

    def readout(row, index):
        record = ismrmrd.Acquisition.from_array(row[np.newaxis].astype(np.complex64))
        record.scan_counter = index
        record.sample_time_us = acquisition.info["dwell_us"]
        record.center_sample = nx // 2
        record.setChannelActive(0)
        return record

    with ismrmrd.Dataset(str(path), "dataset", create_if_needed=True) as file:
        file.write_xml_header(x.ToXML(header))
        for index, row in enumerate(acquisition.noise):
            record = readout(row, index)
            record.setFlag(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)
            file.append_acquisition(record)
        for index, (z, y) in enumerate(zip(*np.nonzero(acquisition.measured)), len(acquisition.noise)):
            record = readout(acquisition.data[z, y], index)
            record.idx.kspace_encode_step_1, record.idx.kspace_encode_step_2 = int(y), int(z)
            file.append_acquisition(record)

    # Keep these distinct from an ISMRMRD trajectory; the reader accepts the
    # Cartesian grid and maps line indices without reorienting the acquired data.
    import h5py

    with h5py.File(path, "r+") as file:
        raw = file["dataset"].create_group("redeem_source")
        for name, vector in zip(("k_read", "k_phase", "k_partition"), acquisition.axes, strict=True):
            raw.create_dataset(name, data=vector)


def convert_marge(source: Path, destination: Path, kind: str):
    """Publish a verified acquisition and its conversion receipt in a new folder."""
    if destination.exists():
        raise FileExistsError("Choose a different destination. The conversion folder already exists.")
    reader = {"stir": read_stir, "rare": read_rare}.get(kind)
    if reader is None:
        raise ValueError("Choose a supported MaRGE acquisition.")
    acquisition = reader(source)
    with tempfile.TemporaryDirectory(prefix=".rd-", dir=destination.parent) as temp:
        staging = Path(temp) / "data"
        staging.mkdir()
        scan = staging / "scan.h5"
        _write(scan, acquisition)
        recorded = read_mrd(scan, dataset="dataset")
        if (not np.array_equal(recorded.data, acquisition.data.astype(np.complex64))
                or not np.array_equal(recorded.measured_mask, acquisition.measured)
                or recorded.metadata["noise_flagged_readouts"] != len(acquisition.noise)):
            raise RuntimeError("The ISMRMRD readback differs from the source.")
        if len(acquisition.noise) and not np.array_equal(
                read_noise_mrd(scan, dataset="dataset").readouts, acquisition.noise.astype(np.complex64)):
            raise RuntimeError("The ISMRMRD readback differs from the source.")
        image = reconstruct_fft(recorded).non_denoised.data / np.sqrt(acquisition.data.size)
        error = float(np.linalg.norm(image - acquisition.image) / np.linalg.norm(acquisition.image))
        if not np.isfinite(error) or error >= 1e-6:
            raise ValueError("The converted acquisition does not reproduce the saved complex FFT image.")
        info = {**acquisition.info, "ismrmrd_file": scan.name, "ismrmrd_sha256": _file_digest(scan),
                "complex_fft_relative_l2": error}
        (staging / "conversion.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
        if destination.exists():
            raise FileExistsError("The conversion folder already exists. Choose a different destination.")
        staging.rename(destination)
    return info
