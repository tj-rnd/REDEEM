"""Exact reuse of DEV-20261201-001 corrections after the CORE B0 migration."""

from dataclasses import replace
from functools import partial

import h5py
import numpy as np
import pytest

from redeem import ImageGeometry
from redeem import em as core_em
from redeem_desktop import em, image_export, workspace
from redeem_desktop.b0_identity import legacy_em_request
from redeem_desktop.denoising import _key, _publish
from redeem_desktop.em_hdf5 import load_hdf5_setup, save_hdf5_setup
from redeem_desktop.gradient_em import correct_gradient_em
from test_fov_boundaries import setups


def _released_request(request):
    """Build the frozen request signed by the Desktop release under test."""
    b0_adapter = "98c90af204e6873d0e5f7729731ac3599260f6a3fc55e0b29df0a36b29b9306d"
    b0_engine = "9f74540181f6ea2fe44537dde6fa9cd1af93ca2a448f87f96a1a3f2022bb5ee4"
    gradient_adapter = "30475cfbb2b2beb7f238fd4ab930186e5e785ff6e8af2bd8c93530601e22938c"
    if "mode" not in request:
        return {**request, "adapter": b0_adapter, "engine": b0_engine}
    legacy = {**request, "adapter": gradient_adapter}
    if legacy["mode"] == "B0 then gradient":
        legacy["b0_engine"] = [b0_adapter, b0_engine]
    return legacy


def _write_released(acquisition, output, setup, **request_changes):
    request = {**_released_request(output.qc["request"]), **request_changes}
    qc = {**output.qc, "request": request}
    key = _key(request)
    source = dict(output.arrays())
    pixels = source.pop("corrected")
    geometry = ImageGeometry(
        affine_xyz_to_world_mm=np.asarray(setup.details["affine_xyz_to_world_mm"]),
        world_frame=setup.details["world_frame"],
    )
    path = image_export.write_automatic_image(
        acquisition, "EM", key, pixels=pixels, units=request["units"],
        geometry=geometry, metadata={}, record={"key": key, "qc": qc}, arrays=source,
    )
    return path, qc


def _b0_run(acquisition, setup):
    return partial(em.correct_em, identity=setup.details["input"], setup=setup,
                   mask=acquisition.source.measured_mask,
                   support_source=acquisition.source.metadata.get("support_source"))


def _gradient_run(acquisition, setup):
    return partial(correct_gradient_em, identity=setup.details["input"], setup=setup,
                   acquisition=acquisition.source, acquisition_path=acquisition.path)


def test_released_adjacent_results_reuse_first_and_numbered_files(tmp_path, monkeypatch):
    acquisition, combined_path, b0_path, _ = setups(tmp_path)
    image = workspace.fft(acquisition, tmp_path / "re").result.non_denoised
    b0 = load_hdf5_setup(b0_path)
    combined = load_hdf5_setup(combined_path)
    gradient = replace(combined, field=None)
    modes = [
        (_b0_run(acquisition, b0), b0),
        (_gradient_run(acquisition, combined), combined),
        (_gradient_run(acquisition, gradient), gradient),
    ]
    baseline_scan_hash = workspace._file_digest(acquisition.path)
    history = []
    for run, setup in modes:
        output = run(image, cache=tmp_path / "fixture-cache")
        original, qc = _write_released(acquisition, output, setup)
        history.append((run, output, original, qc, workspace._file_digest(original)))
        assert legacy_em_request(output.qc["request"]) == qc["request"]

    assert [item[2].name for item in history] == ["corrected.h5", "corrected_2.h5", "corrected_3.h5"]

    def fail_compute(*args, **kwargs):
        pytest.fail("An intact released correction must be reused before computing.")

    monkeypatch.setattr(em, "correct_b0_distortion", fail_compute)
    monkeypatch.setattr(core_em, "correct_gradient_distortion", fail_compute)
    for run, output, original, qc, digest in history:
        cache = tmp_path / "empty-cache"
        result = run(image, cache=cache, automatic_acquisition=acquisition)
        assert result.reused and result.adjacent_path == original and result.qc == qc
        assert workspace._file_digest(original) == digest
        assert not cache.exists()
        for name, array in output.arrays().items():
            np.testing.assert_array_equal(result.arrays()[name], array)
    assert workspace._file_digest(acquisition.path) == baseline_scan_hash


@pytest.mark.parametrize("change", ["pixels", "field", "mask", "support_source", "legacy_digest", "corrupt_diagnostic"])
def test_mismatched_or_damaged_released_requests_are_preserved_and_recomputed(tmp_path, change):
    acquisition, _, b0_path, _ = setups(tmp_path)
    image = workspace.fft(acquisition, tmp_path / "re").result.non_denoised
    setup = load_hdf5_setup(b0_path)
    run = _b0_run(acquisition, setup)
    scan_hash = workspace._file_digest(acquisition.path)
    output = run(image, cache=tmp_path / "fixture-cache")
    changes = {"adapter": "f" * 64} if change == "legacy_digest" else {}
    legacy_path, _ = _write_released(acquisition, output, setup, **changes)
    if change == "pixels":
        image = replace(image, data=image.data * 2)
    elif change == "field":
        path = tmp_path / "changed_B0.h5"
        field = replace(setup.field, values=setup.field.values * 1.01)
        save_hdf5_setup(field, setup.details, path)
        run = _b0_run(acquisition, load_hdf5_setup(path))
    elif change == "mask":
        mask = acquisition.source.measured_mask.copy()
        mask[0, 0] = not mask[0, 0]
        run = partial(run, mask=mask)
    elif change == "support_source":
        run = partial(run, support_source="alternative_source")
    elif change == "corrupt_diagnostic":
        with h5py.File(legacy_path, "r+") as file:
            group = file[image_export.AUTOMATIC_CONTEXT]
            group["field_hz"][0, 0, 0] = 123.
    legacy_hash = workspace._file_digest(legacy_path)
    result = run(image, cache=tmp_path / "empty-cache", automatic_acquisition=acquisition)
    assert not result.reused and result.adjacent_path.name == "corrected_2.h5"
    assert result.qc["request"]["engine"]["id"] == "redeem.b0.cartesian_cp.v1"
    assert workspace._file_digest(legacy_path) == legacy_hash
    assert workspace._file_digest(acquisition.path) == scan_hash


def test_legacy_alias_is_gated_by_adapter_and_verified_core_identity(tmp_path):
    acquisition, combined_path, b0_path, _ = setups(tmp_path)
    image = workspace.fft(acquisition, tmp_path / "re").result.non_denoised
    cache = tmp_path / "fixture-cache"
    b0 = _b0_run(acquisition, load_hdf5_setup(b0_path))(image, cache=cache).qc["request"]
    combined = _gradient_run(acquisition, load_hdf5_setup(combined_path))(image, cache=cache).qc["request"]
    assert legacy_em_request(b0) == _released_request(b0)
    assert legacy_em_request(combined) == _released_request(combined)
    assert legacy_em_request(dict(b0, adapter="future")) is None
    assert legacy_em_request(dict(combined, adapter="future")) is None
    for request, field in ((b0, "engine"), (combined, "b0_engine")):
        engine = request[field]
        implementation = {**engine["implementation_sha256"], "reconstruction/fft.py": "f" * 64}
        for change in ({"id": "future"}, {"numpy": "future"}, {"scipy": "future"},
                       {"implementation_sha256": implementation}):
            assert legacy_em_request({**request, field: {**engine, **change}}) is None
    assert legacy_em_request(dict(combined, b0_gap_policy="strict")) is None
    assert legacy_em_request(dict(combined, mode="unknown")) is None


def test_released_private_result_promotes_under_its_original_request(tmp_path, monkeypatch):
    acquisition, _, b0_path, _ = setups(tmp_path)
    image = workspace.fft(acquisition, tmp_path / "re").result.non_denoised
    run = _b0_run(acquisition, load_hdf5_setup(b0_path))
    output = run(image, cache=tmp_path / "fixture-cache")
    qc = {**output.qc, "request": _released_request(output.qc["request"])}
    key = _key(qc["request"])
    cache = tmp_path / "legacy-cache"
    old = cache / "em" / key[:24]
    _publish(old, {"key": key, "qc": qc}, **output.arrays())

    def fail_compute(*args, **kwargs):
        pytest.fail("A valid released private result can be promoted without computing.")

    monkeypatch.setattr(em, "correct_b0_distortion", fail_compute)
    promoted = run(image, cache=cache, automatic_acquisition=acquisition)
    assert promoted.reused and promoted.path == old and promoted.qc == qc
    assert promoted.adjacent_path == tmp_path / "corrected.h5"
    reopened = run(image, cache=tmp_path / "empty-again", automatic_acquisition=acquisition)
    assert reopened.reused and reopened.adjacent_path == promoted.adjacent_path and reopened.qc == qc
