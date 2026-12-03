"""Separable Cartesian conjugate-phase kernel for B0 correction."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CartesianEncoding:
    """Spatial axes in metres and frequency axes in cycles per metre, in z/y/x order."""

    positions: tuple
    frequencies: tuple

    def __post_init__(self):
        if len(self.positions) != 3 or len(self.frequencies) != 3:
            raise ValueError("Supply three spatial and frequency axes.")
        for positions, frequencies in zip(self.positions, self.frequencies, strict=True):
            if (np.ndim(positions) != 1 or np.ndim(frequencies) != 1
                    or len(positions) != len(frequencies) or not len(positions)):
                raise ValueError("Axes must be nonempty matching 1D arrays.")
            if not np.isfinite(positions).all() or not np.isfinite(frequencies).all():
                raise ValueError("Axes must be finite.")


def cartesian_cp(signal, encoding, displacement_m, *, batch_lines=16):
    """Evaluate the complex conjugate-phase sum divided by the sample count."""
    signal = np.asarray(signal)
    shape = tuple(len(axis) for axis in encoding.positions)
    delta = np.asarray(displacement_m)
    if signal.shape != shape or signal.dtype.kind != "c" or not np.isfinite(signal).all():
        raise ValueError("Signal must be finite complex data on the specified grid.")
    if delta.shape != shape or not np.isfinite(delta).all():
        raise ValueError("Provide finite readout displacement on the output grid.")
    if type(batch_lines) is not int or batch_lines < 1:
        raise ValueError("batch_lines must be a positive integer.")

    slice_positions, phase_positions, readout_positions = encoding.positions
    slice_frequencies, phase_frequencies, readout_frequencies = encoding.frequencies
    slice_phase = np.exp(2j * np.pi * np.outer(slice_positions, slice_frequencies))
    phase_phase = np.exp(2j * np.pi * np.outer(phase_positions, phase_frequencies))
    work = (slice_phase @ signal.reshape(shape[0], -1)).reshape(shape)
    work = np.einsum("pj,sjr->spr", phase_phase, work, optimize=True).reshape(-1, shape[2])
    offsets = delta.reshape(-1, shape[2])
    out = np.empty(work.shape, dtype=np.complex128)
    for start in range(0, len(work), batch_lines):
        stop = min(start + batch_lines, len(work))
        phase = np.exp(2j * np.pi * (readout_positions[None, :, None] + offsets[start:stop, :, None])
                       * readout_frequencies[None, None, :])
        out[start:stop] = np.einsum("li,loi->lo", work[start:stop], phase) / signal.size
    return out.reshape(shape)
