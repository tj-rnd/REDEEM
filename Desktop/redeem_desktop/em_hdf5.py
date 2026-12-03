"""Portable HDF5 correction setup files for the desktop EM stage."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import tempfile

import h5py
import numpy as np

from redeem import ImageGeometry
from redeem.em import EM_CONVENTION, OffResonanceMap

from .appearance import HDF5_SETUP_FILTER
from .em import load_setup
from .gradient_setup import GRADIENT_CONVENTION, GradientChannelSetup, GradientSetupData, validate_gradient
from .workspace import _file_digest


FORMAT = "redeem.em.setup"
VERSION = 1
GRADIENT_VERSION = 2


@dataclass(frozen=True)
class HDF5Setup:
    path: Path
    sha256: str
    field: OffResonanceMap | None
    details: dict
    gradient: GradientSetupData | None = None
    native_spds: OffResonanceMap | None = None

    @property
    def mode(self):
        if self.gradient is None:
            return "B0"
        return "B0 then gradient" if self.field is not None else "Gradient"

    @property
    def field_sha256(self):
        return self.sha256

    @property
    def details_sha256(self):
        return self.sha256


def _member(group, name, kind):
    if not isinstance(group.get(name, getlink=True), h5py.HardLink):
        raise ValueError(f"The correction setup needs an embedded {name} entry.")
    value = group[name]
    if not isinstance(value, kind) or (isinstance(value, h5py.Dataset) and (value.is_virtual or value.external)):
        raise ValueError(f"The correction setup has an invalid {name} entry.")
    return value


def _validate_identity(details):
    identity = details["input"]
    if (not isinstance(identity, dict) or not isinstance(identity.get("sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", identity["sha256"])):
        raise ValueError("The setup must identify its acquisition or image by SHA-256.")
    acquisition = set(identity) == {"sha256", "dataset"} and isinstance(identity.get("dataset"), str) and identity["dataset"].strip()
    image = (set(identity) == {"sha256", "series", "index"} and isinstance(identity.get("series"), str)
             and identity["series"].strip() and type(identity.get("index")) is int and identity["index"] >= 0)
    if not (acquisition or image):
        raise ValueError("The setup must identify its ISMRMRD acquisition group or image record.")
    if details["intensity_domain"] != "signal" or details["correction_state"] != "uncorrected":
        raise ValueError("The setup must describe an uncorrected signal-amplitude image.")


def _validate_details(details, field):
    _validate_identity(details)
    if details["schema"] != 1 or details["convention"] != EM_CONVENTION:
        raise ValueError("Choose Cartesian spin-echo acquisition details (schema 1).")
    geometry = ImageGeometry(affine_xyz_to_world_mm=details["affine_xyz_to_world_mm"], world_frame=details["world_frame"])
    if (geometry.world_frame != field.geometry.world_frame
            or details["reference_frame_id"] != field.reference_frame_id
            or details["frequency_reference_id"] != field.frequency_reference_id):
        raise ValueError("The map and scan must share a coordinate frame and frequency reference.")
    if not isinstance(details["registration_evidence"], str) or not details["registration_evidence"].strip():
        raise ValueError("The setup needs a description of how the map was registered to the acquisition.")
    clock = np.asarray(details["effective_readout_times_s"], dtype=float)
    origin = np.asarray(details["fourier_origin_world_mm"], dtype=float)
    if (clock.ndim != 1 or len(clock) < 2 or not np.isfinite(clock).all()
            or origin.shape != (3,) or not np.isfinite(origin).all()):
        raise ValueError("Provide finite echo-relative readout times and a three-component Fourier origin.")


def load_hdf5_setup(path):
    path = Path(path).resolve()
    digest = _file_digest(path)
    try:
        with h5py.File(path, "r") as file:
            version = file.attrs.get("version")
            if file.attrs.get("format") != FORMAT or version not in (VERSION, GRADIENT_VERSION):
                raise ValueError("Choose a REDEEM correction setup HDF5 file.")
            field = _read_b0_field(file, "field", digest) if version == VERSION or "field" in file else None
            gradient = _read_gradient(file) if version == GRADIENT_VERSION else None
            native_spds = (_read_b0_field(file, "native_spds") if "native_spds" in file else None)
            details = json.loads(_member(file, "acquisition_details", h5py.Dataset).asstr()[()])
        _validate_setup(details, field, gradient, native_spds)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("The correction setup contains incomplete or malformed data.") from error
    if _file_digest(path) != digest:
        raise ValueError("The correction setup changed while being loaded.")
    return HDF5Setup(path, digest, field, details, gradient, native_spds)


def _read_b0_field(file, name, source_id=None):
    group = _member(file, name, h5py.Group)
    if group.attrs.get("units") != "Hz":
        raise ValueError("The correction field map must be in Hz.")
    return OffResonanceMap(
        values=_member(group, "offset_hz", h5py.Dataset)[()],
        valid_mask=_member(group, "valid_mask", h5py.Dataset)[()],
        geometry=ImageGeometry(
            affine_xyz_to_world_mm=_member(group, "affine_xyz_to_world_mm", h5py.Dataset)[()],
            world_frame=group.attrs["world_frame"],
        ),
        units="Hz", reference_frame_id=group.attrs["reference_frame_id"],
        frequency_reference_id=group.attrs["frequency_reference_id"],
        source_id=group.attrs["source_id"] if source_id is None else source_id,
    )


def _write_b0_field(file, name, field, *, include_source=False):
    group = file.create_group(name)
    group.attrs["world_frame"] = field.geometry.world_frame
    group.attrs["reference_frame_id"] = field.reference_frame_id
    group.attrs["frequency_reference_id"] = field.frequency_reference_id
    group.attrs["units"] = field.units
    if include_source:
        group.attrs["source_id"] = field.source_id
    group.create_dataset("offset_hz", data=field.values, compression="gzip")
    group.create_dataset("valid_mask", data=field.valid_mask, compression="gzip")
    group.create_dataset("affine_xyz_to_world_mm", data=field.geometry.affine_xyz_to_world_mm)


def _read_gradient(file):
    group = _member(file, "gradient", h5py.Group)
    profiles = _member(group, "channels", h5py.Group)
    if set(profiles) - set("XYZ"):
        raise ValueError("The gradient setup has unknown scanner channels.")
    channels = []
    for name in sorted(profiles):
        item = _member(profiles, name, h5py.Group)
        attrs = item.attrs
        channels.append(GradientChannelSetup(
            "XYZ".index(name), attrs["source_name"], attrs["source_sha256"],
            _member(item, "profile", h5py.Dataset)[()], _member(item, "valid", h5py.Dataset)[()],
            _member(item, "index_to_map_mm", h5py.Dataset)[()],
            _member(item, "scanner_to_map_mm", h5py.Dataset)[()],
            attrs["units"], attrs["slope_t_per_m"], attrs["reference_t"],
            attrs["gain"], tuple(attrs["center_xyz_mm"]), json.loads(attrs.get("source_provenance", "null")),
        ))
    return GradientSetupData(
        tuple(json.loads(group.attrs["shape_zyx"])), tuple(json.loads(group.attrs["scanner_axes_zyx"])),
        tuple(_member(group, name, h5py.Dataset)[()] for name in ("k_partition", "k_phase", "k_read")),
        _member(group, "shift_xyz_mm", h5py.Dataset)[()], tuple(channels), group.attrs["registration_evidence"], group.attrs["image_fourier_basis"],
    )


def _write_gradient(file, gradient):
    group = file.create_group("gradient")
    group.attrs["shape_zyx"] = json.dumps(gradient.shape_zyx)
    group.attrs["scanner_axes_zyx"] = json.dumps(gradient.scanner_axes_zyx)
    group.attrs["registration_evidence"] = gradient.registration_evidence
    group.attrs["image_fourier_basis"] = gradient.image_fourier_basis
    group.create_dataset("shift_xyz_mm", data=gradient.shift_xyz_mm)
    for name, modes in zip(("k_partition", "k_phase", "k_read"), gradient.modes_cpm_zyx, strict=True):
        group.create_dataset(name, data=modes)
    profiles = group.create_group("channels")
    for channel in gradient.channels:
        item = profiles.create_group("XYZ"[channel.axis])
        for attr in ("source_name", "source_sha256", "units", "slope_t_per_m", "reference_t", "gain", "center_xyz_mm"):
            item.attrs[attr] = getattr(channel, attr)
        if channel.source_provenance is not None:
            item.attrs["source_provenance"] = json.dumps(channel.source_provenance, allow_nan=False)
        item.create_dataset("profile", data=channel.values, compression="gzip")
        item.create_dataset("valid", data=channel.valid, compression="gzip")
        item.create_dataset("index_to_map_mm", data=channel.index_to_map_mm)
        item.create_dataset("scanner_to_map_mm", data=channel.scanner_to_map_mm)


def _validate_setup(details, field, gradient, native_spds=None):
    _validate_identity(details)
    if native_spds is not None:
        if (field is None or native_spds.units != "Hz" or min(native_spds.values.shape) < 2
                or native_spds.geometry.world_frame != field.geometry.world_frame
                or native_spds.reference_frame_id != field.reference_frame_id
                or native_spds.frequency_reference_id != field.frequency_reference_id):
            raise ValueError("The original SPDS grid must share the saved B0 map’s scanner frame and frequency reference.")
    if field is not None:
        _validate_details(details, field)
    if gradient is not None:
        if "dataset" not in details["input"] or (field is None and (
                details.get("schema") != 1 or details.get("convention") != GRADIENT_CONVENTION)):
            raise ValueError("A gradient setup needs the registered native acquisition declaration.")
        validate_gradient(details, gradient, combined=field is not None)
    elif field is None:
        raise ValueError("The correction setup needs a B0 field or gradient profiles.")


def combine_setup(b0_path, gradient_details, gradient, *, include_native=False):
    """Attach gradients to an existing B0 setup and optionally return its original SPDS map."""
    b0 = load_hdf5_setup(b0_path)
    if b0.field is None or b0.gradient is not None:
        raise ValueError("Choose an existing B0-only setup for the first correction stage.")
    if b0.details["input"] != gradient_details["input"] or not np.allclose(
            b0.details["affine_xyz_to_world_mm"], gradient_details["affine_xyz_to_world_mm"],
            rtol=0, atol=1e-6):
        raise ValueError("The B0 setup and gradient declaration must describe the same acquisition and image grid.")
    details = {**b0.details, "b0_setup_sha256": b0.sha256,
               "gradient_declaration_sha256": gradient_details["gradient_declaration_sha256"]}
    _validate_setup(details, b0.field, gradient, b0.native_spds)
    combined = b0.field, details, gradient
    return (*combined, b0.native_spds) if include_native else combined


def package_prepared_setup(field_path, details_path, destination):
    """Write one HDF5 from an already prepared map and matching details."""
    source = load_setup(field_path, details_path)
    save_hdf5_setup(source.field, source.details, destination)


def save_hdf5_setup(field, details, destination, *, gradient=None, native_spds=None):
    """Publish correction metadata and optionally the original SPDS map for FoV plots."""
    destination = Path(destination).absolute()
    if destination.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError("Save the correction setup with a .h5 or .hdf5 extension.")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a new filename for the correction setup.")
    _validate_setup(details, field, gradient, native_spds)
    with tempfile.TemporaryDirectory(prefix=".rd-", dir=destination.parent) as folder:
        draft = Path(folder) / "setup.h5"
        with h5py.File(draft, "w") as file:
            file.attrs["format"] = FORMAT
            file.attrs["version"] = GRADIENT_VERSION if gradient is not None else VERSION
            if gradient is not None:
                _write_gradient(file, gradient)
            if field is not None:
                _write_b0_field(file, "field", field)
            if native_spds is not None:
                _write_b0_field(file, "native_spds", native_spds, include_source=True)
            file.create_dataset("acquisition_details", data=json.dumps(details, allow_nan=False),
                                dtype=h5py.string_dtype("utf-8"))
        load_hdf5_setup(draft)
        try:
            if os.name == "nt":
                draft.rename(destination)
            else:
                os.link(draft, destination)
        except FileExistsError as error:
            raise FileExistsError("The destination was created during packaging. Choose a new filename.") from error
