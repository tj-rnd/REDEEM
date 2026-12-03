"""Adjacent EM runs retain usable storage and scientific results across write failures."""

from dataclasses import replace

import numpy as np

from redeem_desktop import em, em_storage, workspace
from redeem_desktop.em_hdf5 import load_hdf5_setup, save_hdf5_setup
from redeem_desktop.gradient_em import correct_gradient_em
from test_fov_boundaries import setups


def test_private_result_survives_adjacent_failure_and_can_be_promoted(tmp_path, monkeypatch):
    source, _, b0_path, _ = setups(tmp_path)
    image = workspace.fft(source, tmp_path / "re").result.non_denoised
    setup = load_hdf5_setup(b0_path)
    cache = tmp_path / "em-work"
    scan_digest = workspace._file_digest(source.path)
    write = em_storage.write_automatic_image
    remembered = []

    def fail_write(*args, **kwargs):
        raise PermissionError("The scan directory is read-only.")

    monkeypatch.setattr(em_storage, "write_automatic_image", fail_write)
    stored = em.correct_em(image, setup.details["input"], setup, cache,
                           automatic_acquisition=source, remember=remembered.append)
    assert stored.adjacent_path is None
    assert stored.adjacent_error == "The scan directory is read-only."
    assert remembered == [stored.path] and stored.path.is_dir()

    def fail_compute(*args, **kwargs):
        raise AssertionError("Recomputation would discard an intact private cache.")

    monkeypatch.setattr(em_storage, "write_automatic_image", write)
    monkeypatch.setattr(em, "correct_b0_distortion", fail_compute)
    promoted = em.correct_em(image, setup.details["input"], setup, cache,
                             automatic_acquisition=source, remember=remembered.append)
    assert promoted.reused and promoted.adjacent_path == source.path.with_name("corrected.h5")
    assert promoted.adjacent_error is None and remembered == [stored.path]
    np.testing.assert_array_equal(promoted.corrected, stored.corrected)
    assert workspace._file_digest(source.path) == scan_digest


def test_combined_can_save_with_unavailable_working_cache(tmp_path):
    source, combined_path, _, _ = setups(tmp_path)
    image = workspace.fft(source, tmp_path / "re").result.non_denoised
    setup = load_hdf5_setup(combined_path)
    blocked = tmp_path / "unavailable"
    blocked.write_text("A regular file blocks creation of the private cache.", encoding="utf-8")
    outputs = []
    options = dict(acquisition=source.source, acquisition_path=source.path, automatic_acquisition=source,
                   remember=outputs.append)
    fresh = correct_gradient_em(image, setup.details["input"], setup, blocked, **options)
    assert not fresh.reused and fresh.adjacent_path == tmp_path / "corrected.h5"
    assert fresh.adjacent_error is None and outputs == []
    assert fresh.valid.any() and fresh.b0_valid.any()
    assert [path.name for path in tmp_path.glob("corrected*.h5")] == ["corrected.h5"]

    reopened = correct_gradient_em(image, setup.details["input"], setup, blocked, **options)
    assert reopened.reused and reopened.adjacent_path == fresh.adjacent_path and outputs == []
    assert reopened.qc == fresh.qc
    for name, array in fresh.arrays().items():
        np.testing.assert_array_equal(reopened.arrays()[name], array)


def test_all_invalid_gradient_result_stays_available_for_qc(tmp_path):
    source, combined_path, _, _ = setups(tmp_path)
    image = workspace.fft(source, tmp_path / "re").result.non_denoised
    setup = load_hdf5_setup(combined_path)
    channel = replace(setup.gradient.channels[0], gain=-1)
    gradient = replace(setup.gradient, channels=(channel,))
    reversed_path = tmp_path / "reversed.h5"
    save_hdf5_setup(setup.field, setup.details, reversed_path, gradient=gradient)
    reversed_setup = load_hdf5_setup(reversed_path)
    result = correct_gradient_em(
        image, setup.details["input"], reversed_setup, tmp_path / "em-work",
        acquisition=source.source, acquisition_path=source.path, automatic_acquisition=source,
    )
    assert not result.valid.any()
    assert result.masks["nonpositive_jacobian"].all()
    assert result.b0_valid.any()
    assert result.path.is_dir() and result.adjacent_path is None and result.adjacent_error is None
    assert list(tmp_path.glob("corrected*.h5")) == []

