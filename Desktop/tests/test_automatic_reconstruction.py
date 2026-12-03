"""Automatic reconstruction HDF5 reuse and private-cache fallback."""

from dataclasses import replace

import numpy as np
import pytest

from redeem.reconstruction.bart import _write_cfl
from redeem_desktop import image_export, workspace

from test_desktop import never_compute, write_mrd1


def test_reconstruction_reuses_hdf5_without_private_cache(tmp_path, monkeypatch):
    scan = write_mrd1(tmp_path / "scan.h5", noise_readouts=8)
    digest = workspace._file_digest(scan)
    source = workspace.open_mrd1(scan)
    first = workspace.reconstruct(source, tmp_path / "work", save_adjacent=True)
    assert first.origin == "computed" and first.adjacent_path == scan.with_name("reconstructed.h5")
    assert first.adjacent_error is None
    workspace.discard_result(first, tmp_path / "work")
    assert not first.cache_path.exists() and first.adjacent_path.is_file()

    monkeypatch.setattr(workspace, "reconstruct_fft", never_compute)
    empty = tmp_path / "another_private_cache"
    second = workspace.reconstruct(workspace.open_mrd1(scan), empty, save_adjacent=True)
    assert second.origin == "adjacent" and second.adjacent_path == first.adjacent_path
    assert second.cache_path is None and not empty.exists()
    assert second.processing_core_version == first.processing_core_version
    assert second.result.provenance == first.result.provenance
    np.testing.assert_array_equal(second.result.non_denoised.data, first.result.non_denoised.data)
    np.testing.assert_array_equal(second.result.measured_mask, source.source.measured_mask)
    assert workspace._file_digest(scan) == digest


def test_existing_reconstruction_export_is_preserved_and_local_result_is_promoted(tmp_path, monkeypatch):
    scan = write_mrd1(tmp_path / "scan.h5")
    cache = tmp_path / "work"
    source = workspace.open_mrd1(scan)
    first = workspace.fft(source, cache)
    image = first.result.non_denoised
    existing = scan.with_name("reconstructed.h5")
    image_export.export_image(existing, image.data, stage="RE", units=image.units,
                              geometry=image.geometry, metadata=image.metadata, acquisition=first)
    digest = workspace._file_digest(existing)

    monkeypatch.setattr(workspace, "reconstruct_fft", never_compute)
    promoted = workspace.fft(source, cache, save_adjacent=True)
    assert promoted.origin == "disk"
    assert promoted.adjacent_path == scan.with_name("reconstructed_2.h5")
    assert workspace._file_digest(existing) == digest
    assert workspace.fft(source, tmp_path / "empty", save_adjacent=True).origin == "adjacent"


def test_reconstruction_keeps_local_result_when_adjacent_write_fails(tmp_path, monkeypatch):
    scan = write_mrd1(tmp_path / "scan.h5")
    digest = workspace._file_digest(scan)

    def unwritable(*args, **kwargs):
        raise PermissionError("Scan folder is read-only")

    monkeypatch.setattr(image_export, "write_automatic_image", unwritable)
    result = workspace.reconstruct(workspace.open_mrd1(scan), tmp_path / "work", save_adjacent=True)
    assert result.adjacent_path is None and result.adjacent_error == "Scan folder is read-only"
    assert result.result is not None and result.cache_path.is_dir()
    assert workspace._file_digest(scan) == digest



def test_reconstruction_saves_a_new_pocs_file_for_changed_settings(tmp_path, monkeypatch):
    scan = write_mrd1(tmp_path / "scan.h5", partial_fourier=True)
    source = workspace.open_mrd1(scan)
    settings = workspace.ReconstructionSettings(method="pocs", max_iterations=2, tolerance=0.0001)
    first = workspace.configure(source, settings)
    second = workspace.configure(source, replace(settings, max_iterations=4))
    original = workspace.reconstruct(first, tmp_path / "work", save_adjacent=True)
    next_result = workspace.reconstruct(second, tmp_path / "work", save_adjacent=True)
    assert original.adjacent_path == scan.with_name("reconstructed.h5")
    assert next_result.adjacent_path == scan.with_name("reconstructed_2.h5")
    assert next_result.result.provenance["reconstruction"]["pocs"]["max_iterations"] == 4

    monkeypatch.setattr(workspace, "reconstruct_pocs", never_compute)
    for request, expected in ((first, original), (second, next_result)):
        reused = workspace.reconstruct(request, tmp_path / "empty", save_adjacent=True)
        assert reused.origin == "adjacent" and reused.adjacent_path == expected.adjacent_path
        assert reused.result.provenance == expected.result.provenance
        np.testing.assert_array_equal(reused.result.non_denoised.data, expected.result.non_denoised.data)


@pytest.mark.parametrize("method", ["cs_bart", "pics_bart_tv", "pics_bart_tgv"])
def test_bart_adapter_reuses_matching_hdf5_without_creating_runtime(tmp_path, monkeypatch, method):
    shape_xyz = (8, 6, 4)
    scan = write_mrd1(tmp_path / "scan.h5", shape_xyz=shape_xyz)
    source = workspace.open_mrd1(scan)
    work = tmp_path / "bart-stub"
    work.mkdir()
    starts = []

    class LocalStub:
        def workspace(self):
            from contextlib import nullcontext

            return nullcontext(work)

        def file_prefix(self, path):
            return f"{path}/"

        def run(self, args, path):
            if args == ["version"]:
                return {"stdout": "v0.9.00"}
            _write_cfl(path / "image", np.full(shape_xyz, 1 + 2j, np.complex64))
            return {"backend": "stub", "command": args}

    class Binding:
        binding = {"id": "stub"}

        def provenance(self):
            return {"binding_id": "stub", "configuration_sha256": "a" * 64}

        def runtime(self):
            starts.append(True)
            return LocalStub()

    monkeypatch.setattr(workspace, "bart_bindings", lambda: (Binding(),))
    settings = workspace.ReconstructionSettings(method=method, max_iterations=2, regularization=0.01,
                                                binding_id="stub", binding_sha256="a" * 64)
    request = workspace.configure(source, settings)
    first = workspace.reconstruct(request, tmp_path / "work", save_adjacent=True)
    reopened = workspace.reconstruct(request, tmp_path / "empty", save_adjacent=True)
    assert len(starts) == 1
    assert reopened.origin == "adjacent" and reopened.adjacent_path == first.adjacent_path
    assert reopened.result.provenance == first.result.provenance
    assert reopened.result.provenance["reconstruction"]["method"] == method
    np.testing.assert_array_equal(reopened.result.non_denoised.data, first.result.non_denoised.data)


def test_reconstruction_can_save_adjacent_when_private_cache_cannot_open(tmp_path):
    scan = write_mrd1(tmp_path / "scan.h5")
    unavailable = tmp_path / "work"
    unavailable.write_text("ordinary file", encoding="utf-8")
    source = workspace.open_mrd1(scan)
    result = workspace.reconstruct(source, unavailable, save_adjacent=True)
    assert result.origin == "computed" and result.cache_path is None
    assert result.adjacent_path == scan.with_name("reconstructed.h5")
    assert result.adjacent_error is None
    assert unavailable.read_text(encoding="utf-8") == "ordinary file"


def test_reconstruction_does_not_retry_a_runtime_io_error(tmp_path, monkeypatch):
    scan = write_mrd1(tmp_path / "scan.h5")
    calls = []

    def fail(*args, **kwargs):
        calls.append(True)
        raise OSError("Solver I/O failure")

    monkeypatch.setattr(workspace, "reconstruct_fft", fail)
    with pytest.raises(OSError, match="Solver I/O failure"):
        workspace.reconstruct(workspace.open_mrd1(scan), tmp_path / "work", save_adjacent=True)
    assert len(calls) == 1 and not scan.with_name("reconstructed.h5").exists()
