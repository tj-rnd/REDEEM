"""Centered, unitary transforms and zero-filled Cartesian FFT reconstruction."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..contracts import CartesianKSpace, ImageVolume, ProcessingResult


def centered_transform(
    array: ArrayLike,
    axes: tuple[int, ...] | None = None,
    *,
    inverse: bool = False,
) -> NDArray[np.complex128]:
    """Transform selected axes with their zero-frequency bins at the center.

    Forward: ``fftshift(fftn(ifftshift(a), norm='ortho'))``; inverse uses
    ``ifftn`` with the same shifts and scaling. This is the November reference
    convention. ``axes=None`` means all axes; negative axes are supported.

    Calculation and output use complex128, retaining complex64 input precision
    without an implicit downcast. This adds no SNR normalization, filtering,
    amplitude correction, or spatial reorientation. The input is never modified.
    """
    data = np.asarray(array)
    if data.ndim == 0 or data.size == 0:
        raise ValueError("Transform input must be a nonempty array")
    if data.dtype.kind not in "iufc":
        raise ValueError("Transform input must be real or complex numeric data")
    if (data.dtype.kind == "f" and data.dtype.itemsize > 8) or (
        data.dtype.kind == "c" and data.dtype.itemsize > 16
    ):
        raise ValueError("Extended-precision transforms are not supported")
    if not np.isfinite(data).all():
        raise ValueError("Transform input must contain finite values")
    if type(inverse) is not bool:
        raise TypeError("inverse must be bool")
    if axes is None:
        axes = tuple(range(data.ndim))
    if not isinstance(axes, tuple) or not axes:
        raise ValueError("axes must be a nonempty tuple of distinct axis indices")
    if any(isinstance(axis, (bool, np.bool_)) or not isinstance(axis, Integral) for axis in axes):
        raise ValueError("Axis indices must be integers")
    if any(axis < -data.ndim or axis >= data.ndim for axis in axes):
        raise ValueError("Axis index is out of bounds")
    axes = tuple(int(axis) % data.ndim for axis in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("Transform axes must be distinct")
    transform = np.fft.ifftn if inverse else np.fft.fftn
    shifted = np.fft.ifftshift(data, axes=axes)
    result = np.fft.fftshift(transform(shifted, axes=axes, norm="ortho"), axes=axes)
    result = result.astype(np.complex128, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("Transform output is nonfinite; input amplitude is out of range")
    return result


def _mrd2_lattice(kspace: CartesianKSpace) -> tuple[np.ndarray, np.ndarray] | None:
    metadata = kspace.metadata.get("mrd2_cartesian_lattice")
    if metadata is None:
        return None
    if not isinstance(metadata, Mapping):
        raise ValueError("Invalid MRD2 Cartesian lattice")
    try:
        steps = np.asarray(metadata["step_cycles_per_m_zyx"], dtype=float)
        centers = np.asarray(metadata["center_cycles_per_m_zyx"], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid MRD2 Cartesian lattice") from error
    if (steps.shape != (3,) or centers.shape != (3,) or not np.isfinite(steps).all()
            or not np.isfinite(centers).all() or np.any(steps == 0)):
        raise ValueError("Invalid MRD2 Cartesian lattice")
    return steps, centers


def has_nonstandard_mrd2_lattice(kspace: CartesianKSpace) -> bool:
    """Identify native MRD2 lattices with signed or shifted Fourier modes."""
    return _uses_signed_or_shifted_modes(_mrd2_lattice(kspace))


def _uses_signed_or_shifted_modes(lattice):
    if lattice is None:
        return False
    steps, centers = lattice
    return bool(np.any(steps < 0) or np.any(centers != 0))


def _inverse_mrd2_lattice(data, steps, centers):
    positive = tuple(np.nonzero(steps > 0)[0])
    negative = tuple(np.nonzero(steps < 0)[0])
    image = centered_transform(data, positive, inverse=True) if positive else data
    if negative:
        image = centered_transform(image, negative)
    # For each axis, k_i = step*(i-floor(N/2)) + center. The signed
    # step chooses the transform direction; the constant mode shift adds
    # the exact positive-exponential inverse phase at native voxel positions.
    for axis, (length, step, center) in enumerate(zip(data.shape, steps, centers)):
        if center and length > 1:
            position_m = (np.arange(length) - length // 2) / length / abs(step)
            phase = np.exp(2j * np.pi * (center * position_m))
            broadcast_shape = [1] * data.ndim
            broadcast_shape[axis] = length
            image *= phase.reshape(broadcast_shape)
    return image


def reconstruct_fft(kspace: CartesianKSpace, *, output_units: str = "brightness") -> ProcessingResult:
    """Reconstruct Cartesian ``(z, y, x)`` data using zero-filled unitary FFT.

    The input contract already requires unacquired readouts to be zero. They
    remain zero; no completion, density compensation, or recovery of missing
    information is performed. The original measured mask is retained in the
    result, including acquired zeros. Geometry and source metadata are retained.
    Verified native MRD2 signed lattices use their measured transform sign and
    constant Fourier origin without resampling the acquired array.

    ``output_units`` labels the unitary image amplitudes; it does not rescale
    them. A saved image using NumPy's default inverse scaling differs by
    ``sqrt(z*y*x)``. That comparison conversion is deliberately not applied here.
    """
    if not isinstance(kspace, CartesianKSpace):
        raise TypeError("reconstruct_fft requires CartesianKSpace")
    acquired = int(np.count_nonzero(kspace.measured_mask))
    total = int(kspace.measured_mask.size)
    lattice = _mrd2_lattice(kspace)
    nonstandard = _uses_signed_or_shifted_modes(lattice)
    pixels = (_inverse_mrd2_lattice(kspace.data, *lattice) if nonstandard
              else centered_transform(kspace.data, (0, 1, 2), inverse=True))
    image = ImageVolume(
        data=pixels,
        units=output_units,
        geometry=kspace.geometry,
        metadata=kspace.metadata,
    )
    return ProcessingResult(
        non_denoised=image,
        measured_mask=kspace.measured_mask,
        provenance={
            "reconstruction": {
                "method": "fft",
                "axes_zyx": (0, 1, 2),
                "transform": "mrd2_signed_trajectory_unitary" if nonstandard else "centered_unitary",
                **({"mrd2_cartesian_lattice": kspace.metadata["mrd2_cartesian_lattice"]} if nonstandard else {}),
                "fully_sampled": acquired == total,
                "sampling_treatment": "fully_sampled" if acquired == total else "zero_filled",
                "acquired_readouts": acquired,
                "total_readouts": total,
                "acquired_fraction": acquired / total,
                "support_source": kspace.metadata.get("support_source", "provided_mask"),
                "shape_zyx": kspace.data.shape,
                "input_dtype": str(kspace.data.dtype),
                "output_dtype": str(image.data.dtype),
                "filtering": None,
                "normalization": None,
            }
        },
    )

