"""Run automatic image routes through their Desktop buttons."""

from dataclasses import replace
from time import monotonic, sleep

import ismrmrd
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from redeem import DenoisingPair, ProcessingResult
from redeem_desktop import app, denoising, em, workspace
from redeem_desktop.em_hdf5 import load_hdf5_setup, package_prepared_setup
from redeem_desktop.image_source import image_choices, open_image
from test_desktop import never_compute, write_mrd1
from test_em_desktop import setup_files


def test_desktop_reopens_both_images_beside_the_scan_with_an_empty_cache(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    scan = write_mrd1(tmp_path / "scan.h5", shape_xyz=(24, 20, 12), noise_readouts=16)
    original_digest = workspace._file_digest(scan)
    panels = []

    def fake_denoise(image, **_):
        paired = DenoisingPair(input_image=image, output_image=replace(image, data=image.data * .7))
        return ProcessingResult(non_denoised=image, denoising_pair=paired,
                                provenance={"denoising": {"method": "bm4d", "synthetic": True}})

    def process(cache):
        panel = app.FrontPanel(cache)
        panels.append(panel)
        panel._restore(workspace.open_mrd1(scan), (workspace.View("K-space"),))
        panel.show()

        def click(button):
            assert button.isEnabled()
            QTest.mouseClick(button, Qt.LeftButton)
            end = monotonic() + 20
            while panel.future is not None and monotonic() < end:
                qt.processEvents()
                sleep(.01)
            assert panel.future is None

        click(panel.run_button)
        assert panel.workspace.adjacent_path == scan.with_name("reconstructed.h5")
        assert "reconstructed.h5" in panel.status.text()
        assert panel.link_de_image()
        panel.de_settings = denoising.DenoisingSettings(normalization="auto")
        panel._refresh()
        click(panel.de_run)
        assert panel.de_output.adjacent_path == scan.with_name("denoised.h5")
        assert "denoised.h5" in panel.status.text()
        return panel

    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))
    monkeypatch.setattr(denoising, "denoise_bm4d", fake_denoise)
    try:
        first = process(tmp_path / "work-first")
        image_file = first.de_output.adjacent_path
        portable = open_image(image_file, image_choices(image_file)[0])
        assert portable.acquisition.acquisition_origin == {
            "sha256": original_digest, "dataset": first.workspace.dataset,
        }
        np.testing.assert_array_equal(portable.image.data, first.de_output.pair.output_image.data)
        first.allow_close = True
        first.close()

        monkeypatch.setattr(workspace, "reconstruct_fft", never_compute)
        monkeypatch.setattr(denoising, "denoise_bm4d", never_compute)
        second = process(tmp_path / "work-empty")
        assert second.workspace.origin == "adjacent" and second.de_output.reused
        assert second.de_output.path.is_relative_to(second.cache)
        assert not second.de_output.path.exists()
        np.testing.assert_array_equal(second.de_output.pair.output_image.data, portable.image.data)
        assert workspace._file_digest(scan) == original_digest
    finally:
        for panel in panels:
            panel.allow_close = True
            panel.close()


def test_desktop_saves_and_reuses_adjacent_em_from_linked_and_portable_inputs(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    scan = write_mrd1(tmp_path / "scan.h5", shape_xyz=(12, 9, 3), noise_readouts=16)
    digest = workspace._file_digest(scan)
    first = app.FrontPanel(tmp_path / "first-cache")
    second = app.FrontPanel(tmp_path / "empty-cache")
    source = workspace.fft(workspace.open_mrd1(scan), first.cache, save_adjacent=True)
    identity = em.em_input_identity("re", source, None)
    shape = source.result.non_denoised.data.shape
    support = np.ones(shape, dtype=bool)
    support[1, :, 0] = False
    files = setup_files(tmp_path, identity, shape, offset_hz=100, valid=support)
    setup_path = tmp_path / "B0_setup.h5"
    package_prepared_setup(*files, setup_path)
    setup = load_hdf5_setup(setup_path)
    destination = tmp_path / "corrected.h5"

    def run(panel):
        panel.show()
        panel._refresh()
        assert panel.em_run.isEnabled()
        QTest.mouseClick(panel.em_run, Qt.LeftButton)
        deadline = monotonic() + 20
        while panel.future is not None and monotonic() < deadline:
            qt.processEvents()
            sleep(.01)
        assert panel.future is None
        assert panel.em.output is not None
        assert panel.em.output.adjacent_path == destination
        assert "corrected.h5" in panel.status.text()
        assert panel.status.toolTip() == str(destination)
        return panel.em.output

    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))
    try:
        first._restore(source, (workspace.View("Image"),))
        assert first.link_em_image("Image")
        first._em_setup_loaded(setup)
        output = run(first)
        assert not output.reused
        assert output.qc["request"]["engine"] == em.b0_processing_identity()
        np.testing.assert_array_equal(output.valid, support)
        saved_digest = workspace._file_digest(destination)
        choice = image_choices(destination)[0]
        group, _, series = choice.series.rpartition("/")
        with ismrmrd.Dataset(str(destination), group, create_if_needed=False, mode="r") as saved:
            np.testing.assert_array_equal(saved.read_image(series, choice.index).data[0], output.corrected)
        restored = workspace.open_mrd1(destination)
        assert restored.acquisition_origin == {"sha256": digest, "dataset": source.dataset}

        # A repeat of the same request preserves the current view instead of
        # turning it into a "Previous" comparison tile.
        monkeypatch.setattr(em, "correct_b0_distortion", never_compute)
        views = first.views
        assert run(first) is output
        assert first.views == views and "Reused" in first.status.text()

        portable = open_image(source.adjacent_path, image_choices(source.adjacent_path)[0])
        second._restore(None, (workspace.View("EM input"),), em=em.EMState(portable, setup))
        again = run(second)
        assert again.reused and not again.path.exists()
        assert "Reused" in second.status.text()
        np.testing.assert_array_equal(again.corrected, output.corrected)
        np.testing.assert_array_equal(again.valid, output.valid)
        np.testing.assert_array_equal(again.field_hz, output.field_hz)
        assert again.qc == output.qc
        assert workspace._file_digest(destination) == saved_digest
        assert workspace._file_digest(scan) == digest
    finally:
        for panel in (first, second):
            panel.allow_close = True
            panel.close()
