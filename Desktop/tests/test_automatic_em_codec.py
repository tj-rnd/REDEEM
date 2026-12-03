"""Corrected ISMRMRD images and their automatic reuse payload."""

import json

import h5py
import ismrmrd
import numpy as np
import pytest

from redeem import ImageGeometry
from redeem_desktop import image_export, workspace
from redeem_desktop.denoising import _array_hash, _key
from redeem_desktop.image_source import image_choices, open_image
from test_desktop import write_mrd1


def correction_data(acquisition, *, masked=True):
    shape = acquisition.source.data.shape
    valid = np.ones(shape, dtype=bool)
    pixels = np.full(shape, 1 + .25j, dtype=np.complex128)
    if masked:
        valid[0, 0, 0] = False
        pixels[0, 0, 0] = complex(np.nan, np.nan)
    pixels[0, 0, 1] = complex(-0., 0.)
    field = np.where(valid, 7.5, np.nan)
    arrays = {"valid": valid, "field_hz": field}
    request = {"units": "brightness", "image": "example", "mode": "B0"}
    key = _key(request)
    record = {"key": key, "qc": {"request": request, "method": "B0 conjugate phase preview"}}
    geometry = ImageGeometry(affine_xyz_to_world_mm=np.diag([10., 10., 10., 1.]), world_frame="LPS")
    return key, pixels, arrays, record, geometry


def save(acquisition, payload):
    key, pixels, arrays, record, geometry = payload
    return image_export.write_automatic_image(
        acquisition, "EM", key, pixels=pixels, units="brightness", geometry=geometry,
        metadata={}, record=record, arrays=arrays,
    )


def test_adjacent_em_preserves_manual_export_and_exact_portable_payload(tmp_path):
    scan = write_mrd1(tmp_path / "scan.h5", noise_readouts=4)
    scan_digest = workspace._file_digest(scan)
    acquisition = workspace.open_mrd1(scan)
    payload = correction_data(acquisition)
    key, pixels, arrays, record, geometry = payload
    existing = tmp_path / "corrected.h5"
    image_export.export_image(
        existing, pixels, stage="EM", units="brightness", geometry=geometry, metadata={},
        acquisition=acquisition,
    )
    existing_digest = workspace._file_digest(existing)
    path = save(acquisition, payload)
    assert path == tmp_path / "corrected_2.h5"
    assert save(acquisition, payload) == path
    assert workspace._file_digest(existing) == existing_digest
    assert workspace._file_digest(scan) == scan_digest

    reused, saved_record, saved_pixels, saved_arrays = image_export.read_automatic_image(
        acquisition, "EM", key, fields=tuple(arrays),
    )
    assert reused == path and saved_record == record
    assert _array_hash(saved_pixels) == _array_hash(pixels)
    for name in arrays:
        assert _array_hash(saved_arrays[name]) == _array_hash(arrays[name])
    assert image_export.read_automatic_image(acquisition, "EM", "wrong key", fields=tuple(arrays)) is None
    assert image_export.read_automatic_image(acquisition, "EM", key, fields=("valid",)) is None

    choice, = image_choices(path)
    with ismrmrd.Dataset(str(path), acquisition.dataset, create_if_needed=False, mode="r") as file:
        reopened = file.read_image("image_0", 0)
    attributes = ismrmrd.Meta.deserialize(reopened.attribute_string)
    assert attributes["REDEEM_ImageUnits"] == "brightness"
    assert attributes["REDEEM_ProcessingStage"] == "EM"
    assert _array_hash(reopened.data[0]) == _array_hash(pixels)
    np.testing.assert_array_equal(json.loads(attributes["REDEEM_AffineXYZToWorldMM"]),
                                  geometry.affine_xyz_to_world_mm)
    embedded = workspace.open_mrd1(path)
    assert embedded.acquisition_origin == {"sha256": scan_digest, "dataset": acquisition.dataset}
    assert embedded.source.metadata["noise_flagged_readouts"] == 4
    np.testing.assert_array_equal(embedded.source.data, acquisition.source.data)
    with h5py.File(path, "r") as file:
        automatic = file[image_export.AUTOMATIC_CONTEXT]
        qc = file[choice.series][image_export.EM_QC_CONTEXT]
        assert qc["valid"].id == automatic["valid"].id
        assert json.loads(qc["provenance"][()]) == record["qc"]


def test_fully_valid_adjacent_em_keeps_corrected_image_identity(tmp_path):
    scan = write_mrd1(tmp_path / "scan.h5")
    acquisition = workspace.open_mrd1(scan)
    payload = correction_data(acquisition, masked=False)
    path = save(acquisition, payload)
    choice, = image_choices(path)
    reopened = open_image(path, choice)
    assert _array_hash(reopened.image.data) == _array_hash(payload[1])
    assert reopened.acquisition.source.metadata["source_sha256"] == workspace._file_digest(path)
    # Preserve the input guard while the portable file still carries the original scan.
    assert reopened.acquisition.acquisition_origin is None


@pytest.mark.parametrize("damage", ["diagnostic", "provenance", "acquisition"])
def test_adjacent_em_ignores_damaged_history_and_keeps_it(tmp_path, damage):
    scan = write_mrd1(tmp_path / "scan.h5")
    acquisition = workspace.open_mrd1(scan)
    payload = correction_data(acquisition)
    first = save(acquisition, payload)
    assert first.name == "corrected.h5"
    with h5py.File(first, "r+") as file:
        if damage == "diagnostic":
            file[image_export.AUTOMATIC_CONTEXT]["field_hz"][0, 0, 1] = 123.
        elif damage == "provenance":
            file["dataset/image_0"][image_export.EM_QC_CONTEXT]["provenance"][()] = "{}"
        else:
            data = file["dataset/data"]
            first_readout = data[0]
            first_readout["data"][0] += 3.
            data[0] = first_readout
    damaged_digest = workspace._file_digest(first)
    key = payload[0]
    assert image_export.read_automatic_image(acquisition, "EM", key, fields=("valid", "field_hz")) is None
    second = save(acquisition, payload)
    assert second.name == "corrected_2.h5"
    assert workspace._file_digest(first) == damaged_digest
    assert image_export.read_automatic_image(acquisition, "EM", key, fields=("valid", "field_hz"))[0] == second
