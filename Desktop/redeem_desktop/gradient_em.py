"""Desktop EM adapter for the CORE native Fourier gradient correction."""

from dataclasses import dataclass
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from redeem import ImageGeometry
from redeem.em import b0_processing_identity

from .b0_identity import GRADIENT_ADAPTER_IDENTITY, legacy_em_request
from .denoising import _array_hash, _read
from .em import correct_em
from .em_storage import stored_em_result
from .gradient_setup import GRADIENT_FRAME, validate_scan_grid
from .workspace import _file_digest


GRADIENT_MASKS = (
    ("prior_invalid", "Prior B0 or input support unavailable"),
    ("map_missing", "Gradient map unavailable (any enabled axis)"),
    ("nonpositive_jacobian", "Nonpositive Jacobian"),
    ("outside_fov", "Outside encoded FOV"),
    ("jacobian_floor", "Small positive Jacobian (weight floored)"),
)
GRADIENT_ARRAYS = ("corrected", "valid", "determinant", *[name for name, _ in GRADIENT_MASKS])
B0_ARRAYS = ("b0_corrected", "field_hz", "b0_valid")
B0_GAP_POLICY = "zero_off_resonance"


@dataclass(frozen=True)
class GradientEMOutput:
    corrected: np.ndarray
    valid: np.ndarray
    determinant: np.ndarray
    masks: dict
    b0_corrected: np.ndarray | None
    field_hz: np.ndarray | None
    b0_valid: np.ndarray | None
    qc: dict
    path: Path
    reused: bool
    adjacent_path: Path | None = None
    adjacent_error: str | None = None

    def arrays(self):
        data = {"corrected": self.corrected, "valid": self.valid, "determinant": self.determinant, **self.masks}
        if self.field_hz is not None:
            data.update(b0_corrected=self.b0_corrected, field_hz=self.field_hz, b0_valid=self.b0_valid)
        return data


def read_gradient_output(path, key, *, combined):
    record, arrays = _read(path, key, GRADIENT_ARRAYS + (B0_ARRAYS if combined else ()))
    return restore_gradient_output(path, record, arrays, combined=combined, reused=True)


def restore_gradient_output(path, record, arrays, *, combined, reused):
    corrected, valid, determinant, *rest = arrays
    masks = dict(zip((name for name, _ in GRADIENT_MASKS), rest[:len(GRADIENT_MASKS)], strict=True))
    invalid = masks["prior_invalid"] | masks["map_missing"] | masks["nonpositive_jacobian"] | masks["outside_fov"]
    if (corrected.ndim != 3 or not np.iscomplexobj(corrected)
            or any(a.shape != corrected.shape for a in arrays)
            or any(a.dtype != np.bool_ for a in (valid, *masks.values()))
            or not np.array_equal(valid, ~invalid) or np.any(masks["jacobian_floor"] & ~valid)
            or not np.isfinite(corrected[valid]).all() or not np.isnan(corrected[~valid]).all()
            or not np.isfinite(determinant[valid]).all() or np.any(determinant[valid] <= 0)):
        raise ValueError("The saved gradient correction and support masks disagree.")
    if combined:
        b0, field, b0_valid = rest[len(GRADIENT_MASKS):]
        if (b0_valid.dtype != np.bool_ or not np.iscomplexobj(b0)
                or not np.isfinite(b0[b0_valid]).all() or not np.isfinite(field[b0_valid]).all()
                or not np.isnan(field[~b0_valid]).all()):
            raise ValueError("The saved B0 stage and support mask disagree.")
        policy = record["qc"]["request"].get("b0_gap_policy")
        if policy == B0_GAP_POLICY:
            if not np.isfinite(b0).all() or masks["prior_invalid"].any():
                raise ValueError("The saved zero-offset B0 stage must be finite across the image.")
        elif policy is not None or not np.isnan(b0[~b0_valid]).all():
            raise ValueError("The saved B0 stage and gap policy disagree.")
    else:
        b0 = field = b0_valid = None
    return GradientEMOutput(corrected, valid, determinant, masks, b0, field, b0_valid, record["qc"], path, reused)


def _carrier_phase(modes):
    # Change basis at the nominal lattice, preserving complex amplitudes and normalization.
    phase = 0.
    for dim, k in enumerate(modes):
        n = len(k)
        native_m = (np.arange(n) - n // 2) / (n * ((k[-1] - k[0]) / (n - 1)))
        shape = [1, 1, 1]
        shape[dim] = n
        phase = phase + (2 * np.pi * k[n // 2] * native_m).reshape(shape)
    return np.exp(1j * phase)



def gradient_channels(settings):
    from redeem.em import GradientChannel, GradientProfile

    return tuple(GradientChannel(
        scanner_axis=c.axis, scale=c.gain, center_mm=c.center_xyz_mm,
        profile=GradientProfile(
            encoded_coordinate_mm=c.encoded_mm, valid_mask=c.valid, grid_affine_mm=c.index_to_map_mm,
            scanner_to_map_mm=c.scanner_to_map_mm, source_id=c.source_sha256,
            provenance={"map": c.source_name, "units": c.units, "signed_slope_t_per_m": float(c.slope_t_per_m),
                        "reference_t": float(c.reference_t), "source_export": c.source_provenance},
        ),
    ) for c in settings.channels)


def correct_gradient_em(image, identity, setup, cache, *, acquisition, acquisition_path, real_only=False,
                        automatic_acquisition=None, progress=lambda _: None, remember=lambda _: None):
    from redeem.em import GradientEncoding, correct_gradient_distortion
    from redeem.em import gradient, gradient_fourier

    if setup.details["input"] != identity:
        raise ValueError("Choose a gradient setup for the selected image's acquisition.")
    if real_only or image.metadata.get("real_only") or image.representation != "complex":
        raise ValueError("Gradient correction needs the uncorrected native complex image, including phase.")
    # ISMRMRD copies can carry the original acquisition along with the exported image.
    if acquisition is None:
        raise ValueError("Gradient correction needs an image linked to its original native Cartesian acquisition.")
    settings = setup.gradient
    validate_scan_grid(acquisition_path, acquisition, settings)
    if image.data.shape != settings.shape_zyx:
        raise ValueError("The image must be on the same native Fourier grid as the correction setup.")
    if image.metadata.get("processing_stage") == "EM":
        raise ValueError("Choose an uncorrected RE or DE image for gradient correction.")
    details = setup.details
    affine = np.asarray(details["affine_xyz_to_world_mm"])
    if image.geometry is not None and (
            image.geometry.world_frame not in (GRADIENT_FRAME, details["world_frame"])
            or not np.allclose(image.geometry.affine_xyz_to_world_mm, affine, atol=1e-6, rtol=1e-7)):
        raise ValueError("The image geometry disagrees with the registered gradient acquisition grid.")
    measured_mask = acquisition.measured_mask
    measured_readouts = int(np.count_nonzero(measured_mask))
    fully_sampled = measured_readouts == measured_mask.size
    support_source = acquisition.metadata.get("support_source")
    sampling = {"fully_sampled": fully_sampled, "measured_readouts": measured_readouts,
                "total_readouts": measured_mask.size, "source": support_source or "selected_acquisition_mask"}
    encoding = GradientEncoding(
        shape_zyx=settings.shape_zyx, modes_cycles_per_m=settings.modes_cpm_zyx,
        scanner_axis_for_native=settings.scanner_axes_zyx, image_to_scanner_mm=affine,
        scanner_to_encoded_shift_mm=settings.shift_xyz_mm, fully_sampled=fully_sampled,
        reconstructed_on_native_grid=not fully_sampled,
    )
    try:
        backend_version = version("finufft")
    except PackageNotFoundError:
        backend_version = None
    request = {"image": _array_hash(image.data), "units": image.units, "input": identity,
               "field": setup.field_sha256, "details": setup.details_sha256, "mode": setup.mode,
               "measured_support": _array_hash(measured_mask), "acquisition_sampling": sampling,
               "algorithm": [_file_digest(Path(m.__file__)) for m in (gradient, gradient_fourier)],
               "adapter": GRADIENT_ADAPTER_IDENTITY, "jacobian_floor": .2,
               "finufft": backend_version, "numpy": np.__version__}
    combined = setup.field is not None
    if combined:
        request["b0_engine"] = b0_processing_identity()
        request["b0_gap_policy"] = B0_GAP_POLICY

    def calculate():
        b0 = None
        if combined:
            b0 = correct_em(image, identity, setup, cache, mask=measured_mask,
                            support_source=support_source, progress=progress, remember=remember,
                            _allow_uncached=automatic_acquisition is not None)

        # A zero off-resonance voxel in conjugate-phase reconstruction is the original
        # complex image voxel. Keep the measured B0 mask separately from this full image.
        source = np.where(b0.valid, b0.corrected, image.data) if b0 else image.data
        channels = gradient_channels(settings)
        phase = _carrier_phase(settings.modes_cpm_zyx) if settings.image_fourier_basis == "centered_fft" else None
        result = correct_gradient_distortion(
            source if phase is None else source * phase, encoding, channels,
            progress=progress, jacobian_floor=request["jacobian_floor"],
        )
        if phase is None:
            corrected = result.corrected
        else:
            corrected = np.where(result.valid_mask, result.corrected * phase.conj(), complex(np.nan, np.nan))
        qc = {"request": request, "method": setup.mode,
              "coverage": float(result.valid_mask.mean()),
              "coverage_by_slice": result.valid_mask.mean(axis=(1, 2)).tolist(),
              "b0": b0.qc if b0 else None, "gradient": dict(result.provenance),
              "registration_evidence": settings.registration_evidence,
              "image_fourier_basis": settings.image_fourier_basis,
              "carrier_basis_conversion": ("modulate input, demodulate corrected on nominal grid" if phase is not None
                                           else "input and output use physical native Fourier modes")}
        arrays = (corrected, result.valid_mask, result.determinant,
                  *(getattr(result, f"{name}_mask") for name, _ in GRADIENT_MASKS))
        if b0:
            arrays += (source, b0.field_hz, b0.valid)
        return qc, arrays

    geometry = ImageGeometry(affine_xyz_to_world_mm=affine, world_frame=details["world_frame"])
    return stored_em_result(
        cache, request, image.data.shape, geometry, GRADIENT_ARRAYS + (B0_ARRAYS if combined else ()),
        calculate, partial(restore_gradient_output, combined=combined),
        automatic_acquisition=automatic_acquisition, legacy_request=legacy_em_request(request),
        progress=progress, remember=remember,
    )
