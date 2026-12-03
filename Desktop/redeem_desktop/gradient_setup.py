"""Registered gradient inputs and acquisition declarations for Desktop EM."""

from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np

from redeem import ImageGeometry, read_mrd

from .workspace import _file_digest


GRADIENT_FRAME = "scanner_xyz"
GRADIENT_CONVENTION = "redeem.em.gradient.scanner_xyz.v1"
MODE_NAMES = ("k_partition", "k_phase", "k_read")


@dataclass(frozen=True)
class GradientChannelSetup:
    axis: int
    source_name: str
    source_sha256: str
    values: np.ndarray
    valid: np.ndarray
    index_to_map_mm: np.ndarray
    scanner_to_map_mm: np.ndarray
    units: str
    slope_t_per_m: float
    reference_t: float
    gain: float
    center_xyz_mm: tuple[float, float, float]
    source_provenance: dict | None = None

    @property
    def encoded_mm(self):
        if self.units == "mm":
            return self.values
        return (self.values - self.reference_t) * (1000 / self.slope_t_per_m)


@dataclass(frozen=True)
class GradientSetupData:
    shape_zyx: tuple[int, int, int]
    scanner_axes_zyx: tuple[int, int, int]
    modes_cpm_zyx: tuple[np.ndarray, np.ndarray, np.ndarray]
    shift_xyz_mm: np.ndarray
    channels: tuple[GradientChannelSetup, ...]
    registration_evidence: str
    image_fourier_basis: str


def _affine(value, label):
    return ImageGeometry(affine_xyz_to_world_mm=value, world_frame=label).affine_xyz_to_world_mm


def validate_channel(channel):
    if channel.axis not in (0, 1, 2):
        raise ValueError("Choose scanner X, Y or Z for each gradient profile.")
    if (not isinstance(channel.source_name, str) or not channel.source_name.strip()
            or not isinstance(channel.source_sha256, str) or len(channel.source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in channel.source_sha256)):
        raise ValueError("Record the gradient map source name and its SHA-256.")
    v, support = channel.values, channel.valid
    if (v.ndim != 3 or min(v.shape) < 2 or v.dtype.kind not in "fiu" or support.shape != v.shape
            or support.dtype != np.bool_ or not support.any() or not np.isfinite(v[support]).all()):
        raise ValueError("A gradient profile needs a finite scalar value per supported voxel and a boolean 3D mask.")
    _affine(channel.index_to_map_mm, "gradient_map")
    transform = _affine(channel.scanner_to_map_mm, "scanner_to_map")
    basis = transform[:3, :3]
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-7, rtol=0):
        raise ValueError("The scanner-to-map transform must be an orthogonal transform in millimetres.")
    if channel.units not in ("T", "mm"):
        raise ValueError("Supply a longitudinal scalar field in T or normalized coordinate in mm.")
    if (not np.isfinite([channel.slope_t_per_m, channel.reference_t, channel.gain]).all()
            or channel.slope_t_per_m == 0 or channel.gain == 0):
        raise ValueError("Provide a finite signed normalization slope, field reference and nonzero gain.")
    if len(channel.center_xyz_mm) != 3 or not np.isfinite(channel.center_xyz_mm).all():
        raise ValueError("Provide the three finite scanner XYZ center shifts in millimetres.")
    if not np.isfinite(channel.encoded_mm[support]).all():
        raise ValueError("The signed gradient normalization produces nonfinite coordinates.")


def validate_gradient(details, setup, *, combined=False):
    frames = (GRADIENT_FRAME, "encoded_scanner_xyz") if combined else (GRADIENT_FRAME,)
    if details.get("world_frame") not in frames:
        raise ValueError("Gradient correction requires registered scanner XYZ geometry in mm.")
    if (len(setup.shape_zyx) != 3 or any(type(n) is not int or n < 2 for n in setup.shape_zyx)
            or sorted(setup.scanner_axes_zyx) != [0, 1, 2]):
        raise ValueError("Provide the native partition/phase/readout shape and a scanner XYZ axis permutation.")
    if not isinstance(setup.registration_evidence, str) or not setup.registration_evidence.strip():
        raise ValueError("Describe how the gradient maps and native acquisition were registered.")
    if setup.image_fourier_basis not in ("native_modes", "centered_fft"):
        raise ValueError("Declare the image Fourier basis as native_modes or centered_fft.")
    if not setup.channels or len({c.axis for c in setup.channels}) != len(setup.channels):
        raise ValueError("Enable one or more gradient channels, each with one registered profile.")
    for channel in setup.channels:
        validate_channel(channel)

    affine = _affine(details["affine_xyz_to_world_mm"], GRADIENT_FRAME)
    shift = setup.shift_xyz_mm
    if shift.shape != (3,) or not np.isfinite(shift).all():
        raise ValueError("Provide a finite scanner-to-encoded XYZ shift in millimetres.")
    basis = np.zeros((3, 3))
    for dim, (n, scanner_axis, k) in enumerate(zip(
            setup.shape_zyx, setup.scanner_axes_zyx, setup.modes_cpm_zyx, strict=True)):
        if k.shape != (n,) or not np.isfinite(k).all():
            raise ValueError("Provide one native Fourier mode in cycles/m per sample of each axis.")
        step = (k[-1] - k[0]) / (n - 1)
        if step == 0 or not np.allclose(np.diff(k), step, rtol=1e-7, atol=1e-10):
            raise ValueError("The signed native Fourier modes must form a uniform nonzero grid.")
        basis[scanner_axis, 2 - dim] = 1000 / (n * step)
    center = affine[:3, :3] @ (np.asarray(setup.shape_zyx[::-1]) // 2) + affine[:3, 3]
    if (not np.allclose(affine[:3, :3], basis, rtol=1e-7, atol=1e-7)
            or not np.allclose(center + shift, 0, rtol=0, atol=1e-6)):
        raise ValueError("The scanner affine and Fourier-grid origin disagree with the signed native modes.")


def read_profile(path, axis, gain, center):
    path = Path(path)
    digest = _file_digest(path)
    with np.load(path, allow_pickle=False) as record:
        if int(record["schema"].item()) != 1 or str(record["channel"].item()) != "XYZ"[axis]:
            raise ValueError(f"Choose a schema-1 gradient profile for scanner {'XYZ'[axis]}.")
        channel = GradientChannelSetup(
            axis, path.name, digest, record["profile"], record["valid_mask"],
            record["affine_xyz_to_map_mm"], record["scanner_to_map_mm"], str(record["units"].item()),
            float(record["signed_slope_t_per_m"].item()), float(record["reference_t"].item()),
            float(gain), tuple(float(x) for x in center),
            json.loads(record["source_provenance"].item()) if "source_provenance" in record else None,
        )
    if _file_digest(path) != digest:
        raise ValueError("The gradient profile changed while being read.")
    validate_channel(channel)
    return channel


def prepare_gradient_setup(scan_path, encoding_path, maps):
    """Check a registered declaration and maps against the selected ISMRMRD scan."""
    try:
        return _prepare_gradient_setup(scan_path, encoding_path, maps)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"The gradient acquisition details or profile are incomplete ({error}).") from error



def _embedded_grid(path, acquisition):
    from .em_hdf5 import _member

    metadata = acquisition.metadata
    params = metadata["mrd_header"].user_parameters
    for parameter in params.user_parameter_string if params else ():
        if parameter.name in ("REDEEM_STIRLLR_source", "REDEEM_MaRGE_source"):
            native = json.loads(parameter.value)
            break
    else:
        return None
    with h5py.File(path, "r") as file:
        group = _member(file[metadata["source_dataset"]], "redeem_source", h5py.Group)
        modes = tuple(_member(group, name, h5py.Dataset)[()] for name in MODE_NAMES)
    axes = tuple(reversed(native["axes_read_phase_slice"]))
    verified_shift = (native["stored_fov_shift_mm"] if parameter.name == "REDEEM_STIRLLR_source"
                      else native.get("verified_fov_shift_mm"))
    return axes, None if verified_shift is None else np.asarray(verified_shift, dtype=float), modes


def _embedded_declaration(path, acquisition):
    native = _embedded_grid(path, acquisition)
    if native is None or native[1] is None:
        raise ValueError("This acquisition has no verified embedded Fourier grid. "
                         "In the acquisition step, load the Fourier-grid JSON from your scanner exporter "
                         "or see How to create a grid.")
    axes, shift, modes = native
    shape = acquisition.data.shape
    if sorted(axes) != [0, 1, 2] or any(len(k) < 2 for k in modes):
        raise ValueError("The scan's embedded scanner axes or Fourier grid are incomplete.")
    affine = np.eye(4)
    affine[:3, :3] = 0
    for dim, (axis, k) in enumerate(zip(axes, modes, strict=True)):
        step = (k[-1] - k[0]) / (len(k) - 1)
        if not np.isfinite(step) or step == 0:
            raise ValueError("The scan's embedded Fourier-mode spacing is invalid.")
        affine[axis, 2 - dim] = 1000 / (len(k) * step)
    affine[:3, 3] = -shift - affine[:3, :3] @ (np.asarray(shape[::-1]) // 2)
    return {
        "input": {"sha256": acquisition.metadata["source_sha256"],
                  "dataset": acquisition.metadata["source_dataset"]},
        "affine_xyz_to_world_mm": affine.tolist(), "shape_zyx": shape, "scanner_axes_zyx": axes,
        "scanner_to_encoded_shift_xyz_mm": shift, "modes_cpm_zyx": modes, "image_fourier_basis": "centered_fft",
        "registration_evidence": "Scanner-axis mapping, FoV shift and Fourier modes embedded in the converted scan.",
    }


def _prepare_gradient_setup(scan_path, encoding_path, maps):
    scan_path = Path(scan_path)
    if encoding_path is None:
        acquisition = read_mrd(scan_path, support_policy="records")
        declaration = _embedded_declaration(scan_path, acquisition)
        declaration_digest = None
    else:
        encoding_path = Path(encoding_path)
        declaration_digest = _file_digest(encoding_path)
        declaration = json.loads(encoding_path.read_text(encoding="utf-8"))
        if declaration.get("schema") != 1:
            if {"ismrmrd_file", "ismrmrd_sha256"} <= declaration.keys():
                raise ValueError("This JSON is a MaRGE conversion receipt. Select the matching ISMRMRD acquisition "
                                 "and use its embedded grid when available. For other grids, load the Fourier-grid JSON "
                                 "described in How to create a grid.")
            raise ValueError("Choose gradient acquisition details with schema 1.")
        acquisition = read_mrd(scan_path, dataset=declaration["input"]["dataset"], support_policy="records")
    from .image_export import read_portable_acquisition

    digest = acquisition.metadata["source_sha256"]
    selected_identity = {"sha256": digest, "dataset": acquisition.metadata["source_dataset"]}
    original_identity, _ = read_portable_acquisition(scan_path, acquisition)
    identity = original_identity or selected_identity
    if declaration["input"] not in (selected_identity, identity):
        raise ValueError("The gradient acquisition declaration belongs to a different ISMRMRD scan.")
    channels = tuple(read_profile(path, axis, gain, center) for axis, path, gain, center in maps)
    setup = GradientSetupData(
        tuple(declaration["shape_zyx"]), tuple(declaration["scanner_axes_zyx"]),
        tuple(np.asarray(k, dtype=float) for k in declaration["modes_cpm_zyx"]),
        np.asarray(declaration["scanner_to_encoded_shift_xyz_mm"], dtype=float),
        channels, declaration["registration_evidence"], declaration["image_fourier_basis"],
    )
    details = {
        "schema": 1, "convention": GRADIENT_CONVENTION, "input": identity,
        "affine_xyz_to_world_mm": declaration["affine_xyz_to_world_mm"], "world_frame": GRADIENT_FRAME,
        "intensity_domain": "signal", "correction_state": "uncorrected",
        "gradient_declaration_sha256": declaration_digest,
    }
    validate_gradient(details, setup)
    validate_scan_grid(scan_path, acquisition, setup)
    if encoding_path is not None and _file_digest(encoding_path) != declaration_digest:
        raise ValueError("The gradient acquisition declaration changed while being read.")
    if _file_digest(scan_path) != digest:
        raise ValueError("The acquisition changed during gradient setup preparation.")
    return details, setup


def validate_scan_grid(path, acquisition, setup):
    if acquisition.data.shape != setup.shape_zyx:
        raise ValueError("The acquisition matrix differs from the declared native Cartesian grid.")
    fov = acquisition.metadata["mrd_header"].encoding[0].encoded_space.field_of_view_mm
    for k, extent in zip(setup.modes_cpm_zyx, (fov.z, fov.y, fov.x), strict=True):
        if not np.isclose(abs(k[1] - k[0]) * extent, 1000., rtol=.003):
            raise ValueError("The signed Fourier-mode spacing disagrees with the acquisition's encoded FOV.")
    native = _embedded_grid(path, acquisition)
    if native is not None:
        axes, shift, modes = native
        for name, actual, expected in zip(MODE_NAMES, modes, setup.modes_cpm_zyx, strict=True):
            if not np.array_equal(actual, expected):
                raise ValueError(f"The declared {name} modes differ from the modes embedded in the scan.")
        if axes != setup.scanner_axes_zyx or (shift is not None and not np.allclose(
                shift, setup.shift_xyz_mm, atol=1e-6, rtol=0)):
            raise ValueError("The gradient axis mapping or verified FOV shift disagrees with the acquisition metadata.")
