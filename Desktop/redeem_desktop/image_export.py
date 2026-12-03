"""Write standalone ISMRMRD image volumes from Desktop results."""

from dataclasses import asdict, replace
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import h5py
import ismrmrd
import numpy as np

from redeem import NoiseMeasurements, read_associated_noise_calibration, read_mrd
from redeem.io.mrd_source import mrd_format

from .denoising import _array_hash, _key
from .workspace import _file_digest


EXPORT_CONTEXT = "redeem_export"
ACQUISITION_CONTEXT = "redeem_portable_acquisition"
MRD2_STREAM = "mrd2_stream"
MRD2_EXPORT_GROUP = "dataset"
STREAM_CHUNK_BYTES = 1024 * 1024
AUTOMATIC_CONTEXT = "redeem_desktop_result"
EM_QC_CONTEXT = "redeem_em_qc"
AUTOMATIC_STEMS = {"RE": "reconstructed", "DE": "denoised", "EM": "corrected"}


def _grid_signature(scan):
    return {"kspace": _array_hash(scan.data), "mask": _array_hash(scan.measured_mask)}


def scan_signature(scan, group):
    return {**_grid_signature(scan), "xml": _array_hash(np.frombuffer(bytes(group["xml"][0]), dtype=np.uint8))}


def _export_group(acquisition):
    return MRD2_EXPORT_GROUP if acquisition.source.metadata.get("source_format") == "MRD2" else acquisition.dataset


def _stream_binding(group):
    context = _automatic_member(group, ACQUISITION_CONTEXT)
    if not isinstance(context, h5py.Group):
        raise ValueError("The export contains an invalid MRD2 acquisition binding.")
    try:
        manifest = json.loads(context.attrs["manifest"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The export contains an invalid MRD2 acquisition binding.") from exc
    if not isinstance(manifest, dict):
        raise ValueError("The export contains an invalid MRD2 acquisition binding.")
    size = manifest.get("source_size_bytes")
    origin = manifest.get("origin")
    signature = manifest.get("signature")
    if (manifest.get("schema") != 2 or manifest.get("source_format") != "MRD2"
            or type(size) is not int or size < 5
            or not isinstance(origin, dict) or set(origin) != {"sha256", "dataset"}
            or not isinstance(origin["sha256"], str)
            or re.fullmatch(r"[a-f0-9]{64}", origin["sha256"]) is None
            or (origin["dataset"] is not None and (
                not isinstance(origin["dataset"], str) or re.fullmatch(r"set:[0-9]{1,10}", origin["dataset"]) is None))
            or not isinstance(signature, dict) or set(signature) != {"kspace", "mask"}):
        raise ValueError("The export contains an invalid MRD2 acquisition binding.")
    stream = _automatic_member(context, MRD2_STREAM)
    if (not isinstance(stream, h5py.Dataset) or stream.shape != (size,) or stream.dtype != np.uint8
            or stream.chunks != (min(size, STREAM_CHUNK_BYTES),) or stream.compression is not None
            or stream.id.get_storage_size() < size):
        raise ValueError("The export contains invalid MRD2 stream storage.")
    return context, manifest, stream


def _read_stream_bytes(stream, output=None):
    digest = hashlib.sha256()
    for start in range(0, stream.shape[0], STREAM_CHUNK_BYTES):
        payload = stream[start:start + STREAM_CHUNK_BYTES].tobytes()
        digest.update(payload)
        if output is not None:
            output.write(payload)
    return digest.hexdigest()


def _embedded_mrd2_group(file):
    # Many ordinary ISMRMRD files also use /dataset. Avoid interpreting their
    # standard acquisitions or legacy portable acquisition manifests here.
    if not isinstance(file.get(MRD2_EXPORT_GROUP, getlink=True), h5py.HardLink):
        return None
    group = file[MRD2_EXPORT_GROUP]
    if (not isinstance(group, h5py.Group)
            or not isinstance(group.get(ACQUISITION_CONTEXT, getlink=True), h5py.HardLink)):
        return None
    context = group[ACQUISITION_CONTEXT]
    if isinstance(context, h5py.Group):
        source_format = context.attrs.get("source_format")
        if context.get(MRD2_STREAM, getlink=True) is not None or (
                isinstance(source_format, str) and source_format == "MRD2"):
            return group
    return None


def portable_mrd2_groups(path):
    """List the HDF5 group carrying a native stream without reading its payload."""
    with h5py.File(path, "r") as file:
        return [MRD2_EXPORT_GROUP] if _embedded_mrd2_group(file) is not None else []


def read_portable_mrd2_acquisition(path, dataset=None):
    """Restore a checked native MRD2 stream carried by an ISMRMRD image export."""
    path = Path(path).resolve()
    before = path.stat()
    with h5py.File(path, "r") as file:
        group = _embedded_mrd2_group(file)
        if group is None:
            return None

        container_digest = _file_digest(path)
        context, manifest, stream = _stream_binding(group)
        origin = manifest["origin"]
        if dataset not in (None, MRD2_EXPORT_GROUP, origin["dataset"]):
            raise ValueError("Choose the acquisition set stored in this MRD2 export.")
        with TemporaryDirectory(prefix="redeem-mrd2-") as directory:
            native = Path(directory) / "input.mrd"
            with native.open("wb") as target:
                if _read_stream_bytes(stream, target) != origin["sha256"]:
                    raise ValueError("The embedded MRD2 stream differs from its recorded source.")
            scan = read_mrd(native, dataset=origin["dataset"], support_policy="records")
            if scan.metadata.get("source_dataset") != origin["dataset"] or _grid_signature(scan) != manifest["signature"]:
                raise ValueError("The embedded MRD2 acquisition differs from its recorded grid.")
            # File and session operations refer to the checked, durable HDF5
            # copy. Keep the original raw identity separately for binding.
            source = replace(scan, metadata={**scan.metadata, "source_path": str(path),
                                             "source_sha256": container_digest,
                                             "source_size_bytes": before.st_size,
                                             "source_mtime_ns": before.st_mtime_ns})
            if "calibration" in context:
                noise = _read_portable_noise(context, source, origin["dataset"])
            else:
                noise = _read_embedded_noise(scan, source, origin["dataset"])
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("The export changed while its MRD2 acquisition was being opened.")
    return source, origin, noise


def _read_embedded_noise(scan, exported_scan, dataset):
    if not scan.metadata.get("noise_flagged_readouts"):
        return None
    from .denoising import _measured_noise

    try:
        # Keep the identical match/provenance checks used for a native stream.
        native = _measured_noise(SimpleNamespace(source=scan, dataset=dataset, portable_noise=None))
    except (OSError, ValueError):
        # A readable image or acquisition may contain incompatible noise.
        return None
    path_fields = {"source_path", "association_path", "source_mtime_ns"}
    metadata = {k: v for k, v in native.metadata.items() if k not in path_fields}
    metadata.update(matched_acquisition_sha256=exported_scan.metadata["source_sha256"],
                    matched_acquisition_dataset=dataset)
    return replace(native, metadata=metadata)


def _write_mrd2_acquisition(path, draft, scan, dataset):
    size = scan.metadata["source_size_bytes"]
    digest = hashlib.sha256()
    with h5py.File(draft, "w") as file, path.open("rb") as source:
        context = file.create_group(f"{MRD2_EXPORT_GROUP}/{ACQUISITION_CONTEXT}")
        stream = context.create_dataset(MRD2_STREAM, shape=(size,), dtype=np.uint8,
                                        chunks=(min(size, STREAM_CHUNK_BYTES),))
        for start in range(0, size, STREAM_CHUNK_BYTES):
            count = min(STREAM_CHUNK_BYTES, size - start)
            payload = source.read(count)
            if len(payload) != count:
                raise ValueError("The acquisition changed. Reopen it before exporting.")
            digest.update(payload)
            stream[start:start + count] = np.frombuffer(payload, dtype=np.uint8)
        if source.read(1) or digest.hexdigest() != scan.metadata["source_sha256"]:
            raise ValueError("The acquisition changed. Reopen it before exporting.")
        context.attrs["source_format"] = "MRD2"
        context.attrs["manifest"] = json.dumps({
            "schema": 2, "signature": _grid_signature(scan), "source_name": path.name,
            "source_format": "MRD2", "source_size_bytes": size,
            "origin": {"sha256": digest.hexdigest(), "dataset": dataset},
        })


_GEOMETRY_FIELDS = ("field_of_view", "position", "read_dir", "phase_dir", "slice_dir")


def read_portable_acquisition(path, scan):
    """Read the copy's original acquisition binding and included calibration."""
    group_name = scan.metadata["source_dataset"]
    with h5py.File(path, "r") as file:
        group = file[group_name]
        context = group.get(ACQUISITION_CONTEXT)
        if context is None:
            return None, None
        binding = json.loads(context.attrs["manifest"])
        origin = binding["origin"]
        if (binding["schema"] != 1 or origin["dataset"] != group_name
                or scan_signature(scan, group) != binding["signature"]):
            raise ValueError("The acquisition in this export differs from its recorded source.")
        noise = _read_portable_noise(context, scan, group_name) if "calibration" in context else None
        return origin, noise


def _read_portable_noise(context, scan, group_name):
    readouts = _automatic_member(context, "calibration")[()]
    calibration = json.loads(context.attrs["calibration"])
    first = scan.metadata["mrd_first_imaging_header"]
    metadata = calibration["metadata"]
    if (readouts.ndim != 2 or readouts.shape[-1] != scan.data.shape[-1]
            or _array_hash(readouts) != calibration["pixels"]
            or metadata["sample_time_ns"] != first.sample_time_ns
            or metadata.get("native_sample_time_us") != getattr(first, "_mrd1_sample_time_us", None)
            or tuple(metadata["receiver_channel"]) != tuple(first.channel_order)):
        raise ValueError("The exported calibration does not match the imaging readout bandwidth or layout.")
    noise = NoiseMeasurements(
        readouts=readouts, source_id=calibration["source_id"],
        metadata={**metadata, "matched_acquisition_sha256": scan.metadata["source_sha256"],
                  "matched_acquisition_dataset": group_name},
    )
    return noise


def _image_header(shape, geometry, metadata):
    """Use trusted image geometry or the original image/acquisition header."""
    if geometry is not None:
        affine = geometry.affine_xyz_to_world_mm
        basis = affine[:3, :3]
        spacing = np.linalg.norm(basis, axis=0)
        matrix = np.asarray(shape[::-1])
        header = {"field_of_view": tuple(spacing * matrix)}
        frame = geometry.world_frame.upper()
        if frame in ("LPS", "RAS"):
            to_lps = np.diag([-1, -1, 1]) if frame == "RAS" else np.eye(3)
            header["position"] = tuple(to_lps @ (basis @ ((matrix - 1) / 2) + affine[:3, 3]))
            directions = (to_lps @ (basis / spacing)).T
            header.update(zip(_GEOMETRY_FIELDS[2:], map(tuple, directions), strict=True))
        return header

    native = metadata.get("mrd_image_header")
    if native is not None:
        return {name: tuple(native[name]) for name in _GEOMETRY_FIELDS if name in native}

    header = metadata.get("mrd_header")
    first = metadata.get("mrd_first_imaging_header")
    if header is None or first is None:
        return {}
    recon = header.encoding[0].recon_space
    size, fov = recon.matrix_size, recon.field_of_view_mm
    if shape[::-1] != (size.x, size.y, size.z):
        return {}
    fields = {"field_of_view": (fov.x, fov.y, fov.z)}
    params = header.user_parameters
    if params and any(p.name in ("REDEEM_STIRLLR_source", "REDEEM_MaRGE_source")
                      for p in params.user_parameter_string):
        return fields
    directions = np.asarray([first.read_dir, first.phase_dir, first.slice_dir])
    if np.allclose(directions @ directions.T, np.eye(3), rtol=0, atol=1e-4):
        fields["position"] = tuple(first.position)
        fields.update(zip(_GEOMETRY_FIELDS[2:], map(tuple, directions), strict=True))
    return fields


def export_image(path, pixels, *, stage, units, geometry, metadata, acquisition=None, correction=None,
                 automatic_record=None, automatic_arrays=None):
    """Publish a new ISMRMRD image file after an exact pixel readback."""
    path = Path(path).absolute()
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError("Use an .h5 or .hdf5 extension for the ISMRMRD image.")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{path.name} already exists. Choose a new filename for the exported image.")
    if pixels.ndim != 3 or any(not 0 < count <= 65535 for count in pixels.shape):
        raise ValueError("ISMRMRD export needs a nonempty 3D image with at most 65,535 voxels per axis.")

    header = _image_header(pixels.shape, geometry, metadata)
    image_type = ismrmrd.IMTYPE_COMPLEX if np.iscomplexobj(pixels) else ismrmrd.IMTYPE_REAL
    record = ismrmrd.Image.from_array(pixels, image_type=image_type, image_index=1, **header)
    attributes = ismrmrd.Meta(REDEEM_ProcessingStage=stage, REDEEM_ImageUnits=units)
    if geometry is not None:
        attributes["REDEEM_WorldFrame"] = geometry.world_frame
        attributes["REDEEM_AffineXYZToWorldMM"] = json.dumps(geometry.affine_xyz_to_world_mm.tolist())
    record.attribute_string = attributes.serialize()

    with TemporaryDirectory(prefix=".rd-", dir=path.parent) as folder:
        draft = Path(folder) / "image.h5"
        group_name, series = "dataset", "image_0"
        association = None
        native_mrd2 = False
        if acquisition is not None:
            source = acquisition.source
            group_name = _export_group(acquisition)
            native_mrd2 = mrd_format(acquisition.path) == "MRD2"
            if native_mrd2:
                _write_mrd2_acquisition(acquisition.path, draft, source, acquisition.dataset)
            else:
                shutil.copyfile(acquisition.path, draft)
                if _file_digest(draft) != source.metadata["source_sha256"]:
                    raise ValueError("The acquisition changed. Reopen it before exporting.")
            association = acquisition.portable_noise or read_associated_noise_calibration(source)
            with h5py.File(draft, "r+") as file:
                # A further export carries the acquisition, but its automatic
                # result manifest belongs solely to the original output series.
                if AUTOMATIC_CONTEXT in file:
                    del file[AUTOMATIC_CONTEXT]
                group = file[group_name]
                series = next(f"image_{index}" for index in range(len(group) + 1)
                              if f"image_{index}" not in group)
                signature = scan_signature(source, group) if group.get(ACQUISITION_CONTEXT) is None else None
        with ismrmrd.Dataset(str(draft), group_name, mode="a") as dataset:
            dataset.append_image(series, record)
        if acquisition is not None:
            with h5py.File(draft, "r+") as file:
                group = file[group_name]
                context = group[series].create_group(EXPORT_CONTEXT)
                context.attrs["manifest"] = json.dumps({
                    "schema": 1, "stage": stage, "units": units, "pixels": _array_hash(pixels),
                    "reconstruction": asdict(acquisition.settings) if acquisition.settings else None,
                })
                if ACQUISITION_CONTEXT not in group:
                    context = group.create_group(ACQUISITION_CONTEXT)
                    context.attrs["manifest"] = json.dumps({
                        "schema": 1, "signature": signature, "source_name": acquisition.path.name, "origin": {
                            "sha256": source.metadata["source_sha256"], "dataset": group_name,
                        },
                    })
                else:
                    context = group[ACQUISITION_CONTEXT]
                if association is not None and "calibration" not in context:
                    context.create_dataset("calibration", data=association.readouts)
                    context.attrs["calibration"] = json.dumps({
                        "pixels": _array_hash(association.readouts),
                        "source_id": association.source_id,
                        "metadata": {key: value for key, value in association.metadata.items()
                                     if key not in ("source_path", "association_path", "source_mtime_ns")},
                    }, allow_nan=False)
        arrays = automatic_arrays or {}
        if automatic_record is not None:
            manifest = {
                **automatic_record, "schema": 1, "stage": stage, "series": series,
                "pixels": _array_hash(pixels), "arrays": {name: _array_hash(array) for name, array in arrays.items()},
            }
            if stage == "EM":
                manifest["image_attributes"] = _key(record.attribute_string)
            with h5py.File(draft, "r+") as file:
                automatic = file.create_group(AUTOMATIC_CONTEXT)
                automatic.attrs["manifest_hash"] = _key(manifest)
                automatic.create_dataset("manifest", data=json.dumps(manifest, allow_nan=False),
                                         dtype=h5py.string_dtype("utf-8"))
                for name, array in arrays.items():
                    automatic.create_dataset(name, data=array, compression="gzip")
            with h5py.File(draft, "r") as file:
                checked = file[AUTOMATIC_CONTEXT]
                if (_key(json.loads(checked["manifest"][()])) != checked.attrs["manifest_hash"]
                        or any(_array_hash(checked[name][()]) != digest
                               for name, digest in manifest["arrays"].items())):
                    raise ValueError("The automatic result metadata differs on readback.")
        if stage == "EM" and automatic_record is not None:
            # Automatic results keep every diagnostic array in the reuse payload.
            # Expose the masks in the standard EM QC group without duplicating them.
            correction_qc = automatic_record["record"]["qc"]
            masks = {name: values for name, values in arrays.items() if values.dtype == np.bool_}
        elif correction is not None:
            correction_qc = correction.qc
            masks = {"valid": correction.valid, **getattr(correction, "masks", {})}
            b0_valid = getattr(correction, "b0_valid", None)
            if b0_valid is not None:
                masks["b0_valid"] = b0_valid
        else:
            correction_qc = None
        if correction_qc is not None:
            with h5py.File(draft, "r+") as file:
                qc = file[group_name][series].create_group(EM_QC_CONTEXT)
                qc.attrs["schema"] = 1
                qc.attrs["method"] = correction_qc["method"]
                qc.create_dataset("provenance", data=json.dumps(correction_qc, allow_nan=False),
                                  dtype=h5py.string_dtype("utf-8"))
                for name, values in masks.items():
                    if stage == "EM" and automatic_record is not None:
                        qc[name] = file[AUTOMATIC_CONTEXT][name]
                    else:
                        qc.create_dataset(name, data=values, compression="gzip")
            with h5py.File(draft, "r") as file:
                qc = file[group_name][series][EM_QC_CONTEXT]
                if (_key(json.loads(qc["provenance"][()])) != _key(correction_qc)
                        or any(not np.array_equal(qc[name][()], values) for name, values in masks.items())):
                    raise ValueError("The exported distortion correction QC differs on readback.")
        with ismrmrd.Dataset(str(draft), group_name, create_if_needed=False, mode="r") as dataset:
            saved = dataset.read_image(series, 0)
            if (_array_hash(saved.data[0]) != _array_hash(pixels)
                    or saved.attribute_string != record.attribute_string):
                raise ValueError("The ISMRMRD image readback differs from the export.")
        if native_mrd2:
            with h5py.File(draft, "r") as file:
                _, binding, stream = _stream_binding(file[group_name])
                if _read_stream_bytes(stream) != binding["origin"]["sha256"]:
                    raise ValueError("The embedded MRD2 stream readback differs from the original acquisition.")
        # Publish without replacing an existing file, including a racing writer.
        if os.name == "nt":
            draft.rename(path)
        else:
            os.link(draft, path)


def _automatic_acquisition(acquisition):
    """Find the original k-space file for normal or portable-image workflows."""
    if acquisition is None:
        return None
    path = acquisition.path
    if any(parent.suffix.lower() == ".redeem" for parent in path.parents):
        return None
    origin = acquisition.acquisition_origin
    if origin is None:
        return acquisition
    # Image exports carry the exact raw binding. Resolve a nearby original by
    # filename and content, without copying derived image records into a new HDF5.
    name = None
    try:
        with h5py.File(path, "r") as file:
            binding = file[_export_group(acquisition)][ACQUISITION_CONTEXT].attrs["manifest"]
            name = json.loads(binding).get("source_name")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    names = [name, "scan.h5"] if isinstance(name, str) and Path(name).name == name else ["scan.h5"]
    for name in dict.fromkeys(names):
        original = path.with_name(name)
        try:
            if original == path or not original.is_file() or _file_digest(original) != origin["sha256"]:
                continue
            from .workspace import open_acquisition

            raw = open_acquisition(original, origin["dataset"])
            return replace(raw, settings=acquisition.settings,
                           portable_noise=acquisition.portable_noise or raw.portable_noise)
        except (OSError, ValueError):
            continue
    return None


def _automatic_paths(folder, stage):
    stem = AUTOMATIC_STEMS[stage]
    pattern = re.compile(rf"{stem}(?:_[1-9][0-9]*)?\.h5", re.IGNORECASE)
    return sorted((path for path in folder.glob(f"{stem}*.h5") if pattern.fullmatch(path.name)),
                  key=lambda path: (len(path.name), path.name.casefold()))


def _automatic_member(group, name):
    if not isinstance(group.get(name, getlink=True), h5py.HardLink):
        raise ValueError("The saved image references an external value.")
    item = group[name]
    if isinstance(item, h5py.Dataset) and (item.is_virtual or item.external):
        raise ValueError("The saved image references an external dataset.")
    return item


def _check_automatic_em(group, image, automatic, manifest, arrays):
    record = manifest["record"]
    qc = record["qc"]
    if (record["key"] != manifest["key"] or _key(qc["request"]) != manifest["key"]
            or set(arrays) != set(manifest["arrays"])):
        raise ValueError("The saved correction does not match the declared request and diagnostics.")
    exported = json.loads(_automatic_member(image, EXPORT_CONTEXT).attrs["manifest"])
    if (exported["schema"] != 1 or exported["stage"] != "EM" or exported["units"] != qc["request"]["units"]
            or exported["pixels"] != manifest["pixels"]):
        raise ValueError("The saved correction image metadata disagrees with its reuse record.")
    visible_qc = _automatic_member(image, EM_QC_CONTEXT)
    if (visible_qc.attrs["schema"] != 1 or visible_qc.attrs["method"] != qc["method"]
            or _key(json.loads(_automatic_member(visible_qc, "provenance")[()])) != _key(qc)
            or any(_automatic_member(visible_qc, name).id != _automatic_member(automatic, name).id
                   for name, array in arrays.items() if array.dtype == np.bool_)):
        raise ValueError("The saved correction QC disagrees with its reuse record.")
    bound = _automatic_member(group, ACQUISITION_CONTEXT)
    if MRD2_STREAM not in bound:
        for name in ("xml", "data"):
            _automatic_member(group, name)
    if "calibration" in bound:
        _automatic_member(bound, "calibration")


def _read_automatic_image(acquisition, stage, key, fields):
    identity = {"sha256": acquisition.source.metadata["source_sha256"], "dataset": acquisition.dataset}
    group_name = _export_group(acquisition)
    native_mrd2 = acquisition.source.metadata.get("source_format") == "MRD2"
    signature = None
    for path in _automatic_paths(acquisition.path.parent, stage):
        if path.is_symlink():
            continue
        try:
            with h5py.File(path, "r") as file:
                if AUTOMATIC_CONTEXT not in file:
                    continue
                automatic = _automatic_member(file, AUTOMATIC_CONTEXT)
                manifest = json.loads(_automatic_member(automatic, "manifest")[()])
                if (manifest.get("schema") != 1 or manifest.get("stage") != stage
                        or manifest.get("key") != key or manifest.get("acquisition") != identity):
                    continue
                if automatic.attrs["manifest_hash"] != _key(manifest):
                    continue
                series = manifest["series"]
                if not re.fullmatch(r"image_[0-9]+", series):
                    continue
                group = _automatic_member(file, group_name)
                if native_mrd2:
                    context, binding, stream = _stream_binding(group)
                    if signature is None:
                        signature = _grid_signature(acquisition.source)
                    if (binding["origin"] != identity or binding["signature"] != signature
                            or _read_stream_bytes(stream) != identity["sha256"]):
                        continue
                    if "calibration" in context:
                        _read_portable_noise(context, acquisition.source, acquisition.dataset)
                image = _automatic_member(group, series)
                for name in ("data", "header", "attributes"):
                    _automatic_member(image, name)
                arrays = {name: _automatic_member(automatic, name)[()] for name in fields}
                if any(_array_hash(array) != manifest["arrays"].get(name) for name, array in arrays.items()):
                    continue
                if stage == "EM":
                    _check_automatic_em(group, image, automatic, manifest, arrays)
            with ismrmrd.Dataset(str(path), group_name, create_if_needed=False, mode="r") as file:
                saved = file.read_image(series, 0)
            if saved.data.ndim != 4 or saved.data.shape[0] != 1:
                continue
            pixels = saved.data[0]
            if _array_hash(pixels) != manifest["pixels"]:
                continue
            if stage == "EM":
                from .workspace import open_acquisition

                if (_key(saved.attribute_string) != manifest["image_attributes"]
                        or (not native_mrd2 and open_acquisition(path, group_name).acquisition_origin != identity)):
                    continue
            return path, manifest["record"], pixels, arrays
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RuntimeError):
            continue
    return None


def read_automatic_image(acquisition, stage, key, fields=()):
    """Reuse only an intact image from the current identity and processing request."""
    raw = _automatic_acquisition(acquisition)
    if raw is None:
        return None
    try:
        return _read_automatic_image(raw, stage, key, fields)
    except OSError:
        return None


def write_automatic_image(acquisition, stage, key, *, pixels, units, geometry, metadata, record, arrays=None,
                          correction=None):
    """Publish a new adjacent ISMRMRD image and its private reuse metadata."""
    raw = _automatic_acquisition(acquisition)
    if raw is None:
        return None
    identity = {"sha256": raw.source.metadata["source_sha256"], "dataset": raw.dataset}
    manifest = {"key": key, "acquisition": identity, "record": record}
    parent, stem = raw.path.parent, AUTOMATIC_STEMS[stage]
    pixels_hash = _array_hash(pixels)
    number = 1
    while True:
        hit = _read_automatic_image(raw, stage, key, tuple(arrays or ()))
        if (hit is not None and _array_hash(hit[2]) == pixels_hash and _key(hit[1]) == _key(record)
                and all(_array_hash(hit[3][name]) == _array_hash(array) for name, array in (arrays or {}).items())):
            return hit[0]
        while True:
            filename = f"{stem}.h5" if number == 1 else f"{stem}_{number}.h5"
            path = parent / filename
            if not path.exists() and not path.is_symlink():
                break
            number += 1
        try:
            export_image(path, pixels, stage=stage, units=units, geometry=geometry, metadata=metadata,
                         acquisition=raw, automatic_record=manifest, automatic_arrays=arrays, correction=correction)
            return path
        except FileExistsError:
            # Another process chose the same available name while this file was staged.
            number += 1
