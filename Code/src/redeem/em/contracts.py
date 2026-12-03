"""Immutable, canonical in-memory inputs for B0-only EM validation.

Arrays are (z,y,x); existing ImageGeometry affines map (x,y,z) indices to mm.
No file loading, interpolation, Fourier transform or correction occurs here.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from ..contracts import ImageGeometry, ImageVolume

EM_CONVENTION = "redeem.em.cartesian_spin_echo.v1"
FOURIER_CONVENTION = "centered_unitary_fft_v1"


def _array(value, ndim: int, name: str, *, finite: bool = True) -> NDArray:
    a = np.asarray(value)
    if a.ndim != ndim or not a.size or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a nonempty real numeric {ndim}D array")
    if a.dtype.kind == "f" and a.dtype.itemsize < 4:
        raise ValueError(f"{name} requires at least float32 precision")
    if finite and not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    a = a.copy()
    a.setflags(write=False)
    return a


def _label(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True, eq=False, kw_only=True)
class OffResonanceMap:
    """Prepared signed offset field and explicit validity, with its own geometry.

    Canonical units are Hz: local frequency minus the acquisition carrier under
    the declared forward-model convention. Unsupported nodes may contain NaN;
    valid nodes must be finite. An acquired zero-Hz value remains valid.
    """
    values: NDArray
    valid_mask: NDArray
    geometry: ImageGeometry
    units: str
    reference_frame_id: str
    frequency_reference_id: str
    source_id: str

    def __post_init__(self) -> None:
        values = _array(self.values, 3, "Field values", finite=False)
        valid = np.asarray(self.valid_mask)
        if valid.dtype != np.bool_ or valid.shape != values.shape:
            raise ValueError("Field validity must be boolean and match the field shape")
        if not valid.any() or not np.isfinite(values[valid]).all() or np.isinf(values).any():
            raise ValueError("Field requires finite valid nodes; infinity is unsupported")
        if not isinstance(self.geometry, ImageGeometry):
            raise TypeError("Field geometry must be ImageGeometry")
        for name in ("units", "reference_frame_id", "frequency_reference_id", "source_id"):
            _label(getattr(self, name), name)
        valid = valid.copy()
        valid.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "valid_mask", valid)


@dataclass(frozen=True, eq=False, kw_only=True)
class CartesianEMEncoding:
    """Full working-grid k axes (z,y,x) and effective times for the last axis.

    k axes are cycles/m along the corresponding image-affine unit directions.
    The first model has common, increasing, uniformly sampled signed times in
    seconds, zero at the central readout sample (spin-echo centre). Positions
    in the spatial exponential are relative to fourier_origin_world_mm.
    Axes describe the full working grid, not a claim of measured support.
    """
    k_axes_cycles_per_m: tuple[NDArray, NDArray, NDArray]
    effective_readout_times_s: NDArray
    readout_direction_world: NDArray
    fourier_origin_world_mm: NDArray
    reference_frame_id: str
    frequency_reference_id: str
    source_id: str
    convention: str = EM_CONVENTION
    fourier_convention: str = FOURIER_CONVENTION
    time_reference: str = "spin_echo_center"

    def __post_init__(self) -> None:
        if not isinstance(self.k_axes_cycles_per_m, tuple) or len(self.k_axes_cycles_per_m) != 3:
            raise ValueError("Provide three working-grid k axes in (z,y,x) order")
        axes = tuple(_array(a, 1, "k axis") for a in self.k_axes_cycles_per_m)
        for name in ("reference_frame_id", "frequency_reference_id", "source_id", "convention", "fourier_convention", "time_reference"):
            _label(getattr(self, name), name)
        object.__setattr__(self, "k_axes_cycles_per_m", axes)
        object.__setattr__(self, "effective_readout_times_s", _array(self.effective_readout_times_s, 1, "Effective times"))
        for name in ("readout_direction_world", "fourier_origin_world_mm"):
            a = _array(getattr(self, name), 1, name)
            if a.shape != (3,):
                raise ValueError(f"{name} must contain three components")
            object.__setattr__(self, name, a)


@dataclass(frozen=True, eq=False, kw_only=True)
class EMInput:
    """Image, prepared map and encoding, with explicit source associations.

    The first validator accepts uncorrected complex images in declared signal
    amplitude units. SNR/spatially normalized amplitudes need a later explicit
    signal-domain policy. Provenance is shallow-copied; nested objects must be
    treated as read-only, matching the existing CORE metadata contract.
    """
    image: ImageVolume
    field_map: OffResonanceMap
    encoding: CartesianEMEncoding
    image_source_id: str
    image_reference_frame_id: str
    image_frequency_reference_id: str
    registration_evidence: str
    intensity_domain: str
    correction_state: str
    measured_mask_zy: NDArray | None = None
    support_source: str = "not_provided"
    provenance: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, cls in (("image", ImageVolume), ("field_map", OffResonanceMap), ("encoding", CartesianEMEncoding)):
            if not isinstance(getattr(self, name), cls):
                raise TypeError(f"{name} must be {cls.__name__}")
        for name in ("image_source_id", "image_reference_frame_id", "image_frequency_reference_id", "registration_evidence", "intensity_domain", "correction_state", "support_source"):
            _label(getattr(self, name), name)
        if self.measured_mask_zy is not None:
            mask = np.asarray(self.measured_mask_zy)
            if mask.dtype != np.bool_ or mask.shape != self.image.data.shape[:2]:
                raise ValueError("Measured mask must be boolean with shape (z,y)")
            mask = mask.copy()
            mask.setflags(write=False)
            object.__setattr__(self, "measured_mask_zy", mask)
        if not isinstance(self.provenance, Mapping) or any(not isinstance(k, str) for k in self.provenance):
            raise ValueError("Provenance must be a mapping with string keys")
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))
