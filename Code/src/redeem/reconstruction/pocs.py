"""Phase-constrained partial-Fourier completion along the z encoding axis."""

from numbers import Integral, Real

import numpy as np

from ..contracts import CartesianKSpace, ImageVolume, ProcessingResult
from .fft import centered_transform, has_nonstandard_mrd2_lattice


def complete_pocs(kspace: CartesianKSpace, *, max_iterations: int = 20,
                  tolerance: float = 0.001) -> tuple[np.ndarray, dict]:
    """Return completed k-space and diagnostics, preserving measured samples.

    Implements the transferred ``local-pocs-acquired-mask-v1`` method: fixed
    phase from Hann-tapered symmetric acquired overlap, magnitude projection,
    exact measured-data restoration, and zero outside measured | reflected
    support. Requires partial Fourier along z, with a symmetric central band.
    Selecting this method declares PF intent; support alone cannot prove it.

    complex64 follows the reference precision; complex128 stays complex128.
    No profile correction, Gaussian filtering, or normalization is performed.
    The returned filled array is NOT a new measured acquisition. Retain the
    original measured_mask when using it downstream. Requires the [pocs] extra.
    """
    if not isinstance(kspace, CartesianKSpace):
        raise TypeError("complete_pocs requires CartesianKSpace")
    if has_nonstandard_mrd2_lattice(kspace):
        raise ValueError("PF + POCS requires a centered Cartesian lattice. Use FFT for this MRD2 acquisition.")
    if kspace.data.dtype not in (np.dtype('complex64'), np.dtype('complex128')):
        raise ValueError("POCS supports complex64 or complex128 input")
    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(max_iterations, Integral) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, Real) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    k, mask = kspace.data, kspace.measured_mask
    z, y, x = k.shape
    cz, cy = z // 2, y // 2
    reflected = mask[np.ix_((2 * cz - np.arange(z)) % z, (2 * cy - np.arange(y)) % y)]
    domain, overlap = mask | reflected, mask & reflected
    if np.array_equal(domain, mask):
        raise ValueError("PF + POCS requires asymmetric partial-Fourier support; use FFT for symmetric support")
    if not overlap[cz, cy]:
        raise ValueError("POCS requires a measured central readout for phase estimation")
    sampled = np.flatnonzero(mask.any(axis=1))
    radius = min(cz - int(sampled.min()), int(sampled.max()) - cz)
    # A z band with gaps is not the supported contiguous PF acquisition.
    if (radius < 1 or ((sampled.min() == 0) == (sampled.max() == z - 1))
            or not mask[sampled.min():sampled.max() + 1, cy].all()):
        raise ValueError("POCS requires contiguous z partial Fourier and a symmetric central z band")
    if min(y, x) < 3:
        raise ValueError("POCS phase estimation requires at least three y and x samples")
    try:
        from scipy.fft import fftn, ifftn, fftshift, ifftshift
    except ImportError as error:
        raise ImportError("Install redeem-mri-core[pocs] to use PF + POCS") from error

    def k2i(a):
        return fftshift(ifftn(ifftshift(a), norm='ortho'))

    def i2k(a):
        return fftshift(fftn(ifftshift(a), norm='ortho'))

    wz = np.zeros(z, np.float32)
    wz[cz - radius:cz + radius + 1] = np.hanning(2 * radius + 1)
    window = wz[:, None, None] * np.hanning(y)[None, :, None] * np.hanning(x)[None, None, :]
    window *= overlap[:, :, None]
    phase_image = k2i((k * window).astype(k.dtype))
    del window
    if not np.any(phase_image):
        raise ValueError("POCS phase is undefined: the tapered central measurements contain no signal")
    phase = (phase_image / np.maximum(abs(phase_image), np.finfo(k.real.dtype).tiny)).astype(k.dtype)
    del phase_image
    image = k2i(k)
    changes = []
    for _ in range(max_iterations):
        estimate = i2k((abs(image) * phase).astype(k.dtype))
        estimate[mask] = k[mask]
        estimate[~domain] = 0
        updated = k2i(estimate)
        change = float(np.linalg.norm((updated - image).ravel()) / np.linalg.norm(image.ravel()))
        if not np.isfinite(change) or not np.isfinite(updated).all():
            raise ValueError("POCS produced nonfinite values; check input amplitude")
        changes.append(change)
        image = updated
        if change < tolerance:
            break
    return estimate, {
        "version": "flow-pocs-v1",
        "reference": "local-pocs-acquired-mask-v1",
        "iterations": len(changes), "max_iterations": int(max_iterations),
        "tolerance": float(tolerance), "relative_changes": changes,
        "converged": changes[-1] < tolerance,
        "phase_planes_zero_based": [cz - radius, cz + radius],
        "completion_readouts": int(domain.sum()),
        "acquired_data_error": 0.0,
        "phase_estimation": "Symmetric acquired overlap; Hann across x/y and central z band",
        "domain": "Measured support union centered conjugate reflection; other readouts remain zero",
    }


def reconstruct_pocs(kspace: CartesianKSpace, *, output_units: str = "brightness",
                     max_iterations: int = 20, tolerance: float = 0.001) -> ProcessingResult:
    """Complete z partial Fourier, then return a centered unitary complex image.

    Result measured_mask is the original support, including its recorded or
    inferred provenance; estimated samples never become measured samples.
    Output image is complex128, as in reconstruct_fft. Unit labels do not scale.
    """
    completed, diagnostics = complete_pocs(kspace, max_iterations=max_iterations, tolerance=tolerance)
    image = ImageVolume(data=centered_transform(completed, (0, 1, 2), inverse=True),
                        units=output_units, geometry=kspace.geometry, metadata=kspace.metadata)
    acquired, total = int(kspace.measured_mask.sum()), int(kspace.measured_mask.size)
    return ProcessingResult(non_denoised=image, measured_mask=kspace.measured_mask, provenance={
        "reconstruction": {
            "method": "pocs", "axes_zyx": (0, 1, 2), "transform": "centered_unitary",
            "fully_sampled": False, "sampling_treatment": "partial_fourier_pocs",
            "acquired_readouts": acquired, "total_readouts": total,
            "acquired_fraction": acquired / total,
            "support_source": kspace.metadata.get("support_source", "provided_mask"),
            "shape_zyx": kspace.data.shape, "input_dtype": str(kspace.data.dtype),
            "output_dtype": str(image.data.dtype), "filtering": None, "normalization": None,
            "pocs": diagnostics,
        }
    })
