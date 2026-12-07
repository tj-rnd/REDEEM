"""Desktop workflow integration using a small real ISMRMRD HDF5 fixture."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
from time import monotonic, sleep

import ismrmrd
from ismrmrd import xsd
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QPushButton

from redeem_desktop import app, workspace


def choose_input_action(menu, name):
    assert menu.isVisible()
    action = next(action for action in menu.actions() if action.text() == name)
    QTest.mouseClick(menu, Qt.LeftButton, pos=menu.actionGeometry(action).center())


def test_about_presents_authors_contact_and_release_license(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "work")
    calls = []
    monkeypatch.setattr(QMessageBox, "about", lambda parent, title, text: calls.append((parent, title, text)))
    try:
        about = panel.findChild(QPushButton, "aboutRedeem")
        assert about is not None
        about.click()
        [(parent, title, text)] = calls
        assert parent is panel and title == "About REDEEM"
        assert "REDEEM was conceived and created by" in text
        assert "Joseba Alonso" in text
        assert "Teresa Guallart-Naval" in text
        assert 'href="mailto:joseba.alonso@i3m.upv.es"' in text
        assert "REDEEM 1.0.1 source is available under the MIT License" in text
    finally:
        panel.allow_close = True
        panel.close()
        qt.processEvents()


@pytest.fixture
def mrd1(tmp_path):
    return write_mrd1(tmp_path / "fixture.h5")


def write_mrd1(path, *, partial_fourier=False, shape_xyz=(16, 12, 8), noise_readouts=0, noise_dwell_us=20):
    x, y, z = shape_xyz
    shape = xsd.matrixSizeType(x=x, y=y, z=z)
    space = xsd.encodingSpaceType(matrixSize=shape, fieldOfView_mm=xsd.fieldOfViewMm(x=160, y=120, z=80))
    header = xsd.ismrmrdHeader(
        experimentalConditions=xsd.experimentalConditionsType(H1resonanceFrequency_Hz=2_000_000),
        encoding=[xsd.encodingType(encodedSpace=space, reconSpace=space,
                                  encodingLimits=xsd.encodingLimitsType(), trajectory=xsd.trajectoryType.CARTESIAN)],
    )
    rng = np.random.default_rng(121)
    with ismrmrd.Dataset(str(path), "dataset", create_if_needed=True) as dataset:
        dataset.write_xml_header(xsd.ToXML(header))
        for _ in range(noise_readouts):
            samples = (rng.normal(size=(1, x)) + 1j * rng.normal(size=(1, x))).astype(np.complex64)
            noise = ismrmrd.Acquisition.from_array(samples)
            noise.setFlag(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)
            noise.center_sample = x // 2
            noise.sample_time_us = noise_dwell_us
            dataset.append_acquisition(noise)
        for z, y in np.ndindex(6 if partial_fourier else shape.z, shape.y):
            samples = (rng.normal(size=(1, shape.x)) + 1j * rng.normal(size=(1, shape.x))).astype(np.complex64)
            readout = ismrmrd.Acquisition.from_array(samples)
            readout.idx.kspace_encode_step_1 = y
            readout.idx.kspace_encode_step_2 = z
            readout.center_sample = shape.x // 2
            readout.sample_time_us = 20
            readout.read_dir = (1.0, 0.0, 0.0)
            readout.phase_dir = (0.0, 1.0, 0.0)
            readout.slice_dir = (0.0, 0.0, 1.0)
            dataset.append_acquisition(readout)
    return path


def never_compute(*args, **kwargs):
    pytest.fail("FFT was called when a saved result should have been reused")


def test_disk_reuse_and_portable_session_survive_original_removal(mrd1, tmp_path, monkeypatch):
    cache = tmp_path / "work"
    source = workspace.open_mrd1(mrd1)
    first = workspace.fft(source, cache)
    assert first.origin == "computed" and first.cache_path.is_dir()
    monkeypatch.setattr(workspace, "reconstruct_fft", never_compute)
    reused = workspace.fft(workspace.open_mrd1(mrd1), cache)
    assert reused.origin == "disk"
    np.testing.assert_array_equal(reused.result.non_denoised.data, first.result.non_denoised.data)

    views = (workspace.View("K-space", 2), workspace.View("Image", 5))
    folder = tmp_path / "saved.redeem"
    workspace.save_session(folder, first, views, False)
    assert sorted(path.name for path in folder.iterdir()) == ["image.npy", "input.h5", "session.json"]
    workspace.discard_result(first, cache)
    assert not first.cache_path.exists()
    mrd1.unlink()
    moved = folder.rename(tmp_path / "moved.redeem")
    restored, restored_views, linked = workspace.load_session(moved)
    assert restored_views == views and not linked
    assert restored.name == "fixture.h5"
    np.testing.assert_array_equal(restored.source.data, first.source.data)
    np.testing.assert_array_equal(restored.result.non_denoised.data, first.result.non_denoised.data)
    np.testing.assert_array_equal(restored.result.measured_mask, first.result.measured_mask)


@pytest.mark.parametrize("old_layout", ["readable", "hashed"])
def test_reconstruction_cache_preserves_old_results_and_ignores_de_records(mrd1, tmp_path, monkeypatch, old_layout):
    cache = tmp_path / "work"
    unrelated_records = []
    for name in ("norm", "de"):
        record = cache / name / "saved" / "record.json"
        record.parent.mkdir(parents=True)
        record.write_text(json.dumps({"key": name}), encoding="utf-8")
        unrelated_records.append((record, record.read_bytes()))

    acquisition = workspace.open_mrd1(mrd1)
    first = workspace.fft(acquisition, cache)
    assert first.origin == "computed" and first.cache_path.parent == cache / "re"

    old_path = cache / first.cache_path.name
    if old_layout == "hashed":
        record = json.loads((first.cache_path / "record.json").read_text(encoding="utf-8"))
        identity = json.loads((first.cache_path / "result_identity.json").read_text(encoding="utf-8"))
        old_path = cache / record["request"]["input"]["data_sha256"][:12] / "fft" / identity["fingerprint"]
        old_path.parent.mkdir(parents=True)
    image = (first.cache_path / "image.npy").read_bytes()
    first.cache_path.rename(old_path)

    monkeypatch.setattr(workspace, "reconstruct_fft", never_compute)
    reused = workspace.fft(acquisition, cache)
    assert reused.origin == "disk"
    assert reused.cache_path.is_relative_to(cache / "re")
    assert (reused.cache_path / "image.npy").read_bytes() == image
    assert not old_path.exists()
    for record, bytes_before in unrelated_records:
        assert record.read_bytes() == bytes_before


def test_session_preserves_existing_destination_and_detects_changed_image(mrd1, tmp_path):
    output = workspace.fft(workspace.open_mrd1(mrd1), tmp_path / "work")
    folder = tmp_path / "saved.redeem"
    views = (workspace.View("K-space", 0), workspace.View("Image", 0))
    workspace.save_session(folder, output, views, True)
    with pytest.raises(FileExistsError):
        workspace.save_session(folder, output, views, True)
    with (folder / "image.npy").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="saved reconstruction image has changed"):
        workspace.load_session(folder)


def test_native_front_panel_file_run_save_load_and_link(mrd1, tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    panel = app.FrontPanel(tmp_path / "work")
    panel.show()
    qt.processEvents()

    def wait():
        end = monotonic() + 10
        while panel.future is not None and monotonic() < end:
            qt.processEvents()
            sleep(0.02)
        assert panel.future is None

    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(mrd1), ""))
    path = tmp_path / "studio.redeem"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(path))
    try:
        settings = []

        def inspect_settings():
            dialog = qt.activeModalWidget()
            settings.append(dialog.method.currentData())
            settings.append(dialog.local.text())
            dialog.reject()

        QTimer.singleShot(0, inspect_settings)
        QTest.mouseClick(panel.method_button, Qt.LeftButton)
        assert settings == ["fft", "This computer"]
        assert panel.input_button.text() == "k-space" and panel.run_button.text() == "RE"
        assert not any(arrow.filled for arrow in (panel.input_arrow, panel.method_arrow, panel.output_arrow))
        assert panel.progress.parent() is panel.run_button
        QTimer.singleShot(0, lambda: qt.activeModalWidget().apply.click())
        QTest.mouseClick(panel.method_button, Qt.LeftButton)
        assert panel.method_arrow.filled and panel.clear_button.isEnabled()
        assert panel.method_button.font().bold() and not panel.input_button.font().bold()
        QTest.mouseClick(panel.clear_button, Qt.LeftButton)
        assert not panel.method_arrow.filled and not panel.method_button.font().bold()
        QTest.mouseClick(panel.input_button, Qt.LeftButton)
        choose_input_action(panel.re_input_menu, "Open acquisition k-space…")
        wait()
        assert panel.workspace.name == mrd1.name
        assert len(panel.tiles) == 1 and panel.viewer_drop.isVisible()
        assert panel.tiles[0].title.text() == "k-space · log magnitude"
        QTest.mouseClick(panel.tiles[0].expand, Qt.LeftButton)
        enlarged = qt.activeModalWidget()
        assert enlarged.windowTitle() == "k-space"
        enlarged.reject()
        assert panel.enlarged_view is None
        assert panel.input_arrow.filled and not panel.method_arrow.filled and not panel.output_arrow.filled
        assert not panel.run_button.isEnabled()
        QTimer.singleShot(0, lambda: qt.activeModalWidget().apply.click())
        QTest.mouseClick(panel.method_button, Qt.LeftButton)
        assert panel.method_arrow.filled and panel.run_button.isEnabled()
        QTest.mouseClick(panel.run_button, Qt.LeftButton)
        wait()
        assert panel.input_arrow.filled and panel.output_arrow.filled
        assert all(port.font().bold() for port in (panel.input_button, panel.method_button, panel.output_button))
        assert [view.object_name for view in panel.views] == ["K-space", "Image"]
        assert len(panel.tiles) == 2 and all(not tile.canvas.raster.isNull() for tile in panel.tiles)
        assert panel.viewer_drop.isVisible()
        panel.tiles[0].slider.setValue(3)
        assert [view.index for view in panel.views] == [3, 3]
        panel.tiles[1].link.setChecked(False)
        panel.tiles[1].slider.setValue(5)
        assert [view.index for view in panel.views] == [3, 5]
        panel.resize(790, 540)
        qt.processEvents()
        assert min(tile.canvas.width() for tile in panel.tiles) > 235
        assert panel.tiles[0].canvas.height() == panel.tiles[1].canvas.height()
        QTest.mouseClick(panel.save_button, Qt.LeftButton)
        wait()
        assert not panel.dirty
        QTest.mouseClick(panel.clear_button, Qt.LeftButton)
        assert panel.workspace is None
        assert not any(arrow.filled for arrow in (panel.input_arrow, panel.method_arrow, panel.output_arrow))
        assert panel.settings is None and not panel.run_button.isEnabled()
        assert not panel.input_button.hasFocus()
        shutil.rmtree(panel.cache)
        monkeypatch.setattr(workspace, "reconstruct_fft", never_compute)
        QTest.mouseClick(panel.load_button, Qt.LeftButton)
        wait()
        assert panel.workspace.origin == "session" and not panel.dirty
        assert panel.input_arrow.filled and panel.method_arrow.filled and panel.output_arrow.filled
        assert [view.index for view in panel.views] == [3, 5]
        assert [tile.link.isChecked() for tile in panel.tiles] == [True, False]
        QTest.mouseClick(panel.run_button, Qt.LeftButton)
        assert panel.future is None and panel.status.text() == "Reused saved FFT"
        result = panel.workspace.result
        assert panel.tiles[0].remove.isVisible()
        QTest.mouseClick(panel.tiles[0].remove, Qt.LeftButton)
        assert [view.object_name for view in panel.views] == ["Image"]
        assert len(panel.tiles) == 1 and panel.viewer_drop.isVisible()
        assert panel.workspace.result is result

        class DropOnFirstTile:
            def __init__(self, _source):
                pass

            def setMimeData(self, mime):
                self.mime = mime

            def exec(self, action):
                tile = panel.tiles[0].canvas
                event = QDropEvent(QPointF(tile.rect().center()), action, self.mime, Qt.LeftButton, Qt.NoModifier)
                tile.dropEvent(event)
                assert event.isAccepted()

        monkeypatch.setattr(app, "QDrag", DropOnFirstTile)
        panel.input_button.start = QPoint(0, 0)
        move = QMouseEvent(QEvent.MouseMove, QPointF(30, 4), QPointF(30, 4),
                           Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        panel.input_button.mouseMoveEvent(move)
        assert [view.object_name for view in panel.views] == ["Image", "K-space"]
        QTest.keyClick(panel.tiles[1].canvas, Qt.Key_Delete)
        assert [view.object_name for view in panel.views] == ["Image"]
        QTest.mouseClick(panel.clear_views_button, Qt.LeftButton)
        assert panel.views == () and panel.workspace.result is not None
        assert not panel.tiles and panel.viewer_drop.isVisible()
    finally:
        panel.allow_close = True
        panel.close()


def test_compact_drop_target_leaves_room_for_four_images(mrd1, tmp_path):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "work")
    panel.resize(1120, 750)
    panel.show()
    try:
        qt.processEvents()
        target = panel.viewer_drop
        assert not panel.tiles and target.isVisible() and target.height() <= 32
        drop_size = target.size()
        acquisition = workspace.fft(workspace.open_mrd1(mrd1), panel.cache)
        panel._restore(acquisition, (workspace.View("K-space", 3), workspace.View("Image", 3)))
        qt.processEvents()
        first_row_height = panel.tiles[0].canvas.height()

        mime = app.QMimeData()
        mime.setData(app.MIME_TYPE, b"Image")
        pos = target.rect().center()
        for count in (3, 4, 5):
            enter = QDragEnterEvent(pos, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
            qt.sendEvent(target, enter)
            assert enter.isAccepted()
            drop = QDropEvent(QPointF(pos), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
            qt.sendEvent(target, drop)
            assert drop.isAccepted()
            qt.processEvents()

            assert len(panel.tiles) == count
            assert target.isVisible() and target.size() == drop_size
            first_row = panel.tiles[:4]
            assert len({tile.y() for tile in first_row}) == 1
            assert min(tile.width() for tile in first_row) >= 250
            if count <= 4:
                assert panel.tiles[0].canvas.height() == first_row_height
            else:
                assert panel.tiles[4].y() > panel.tiles[0].y()

        panel.resize(860, 540)
        qt.processEvents()
        assert len({tile.y() for tile in panel.tiles[:3]}) == 1
        assert panel.tiles[3].y() == panel.tiles[4].y() > panel.tiles[0].y()
        assert min(tile.canvas.height() for tile in panel.tiles) >= 170
        assert panel.viewer_scroll.verticalScrollBar().maximum() > 0
        assert target.isVisible() and target.size() == drop_size

        panel.resize(1120, 750)
        qt.processEvents()
        assert len({tile.y() for tile in panel.tiles[:4]}) == 1
        assert [view.index for view in panel.views] == [3] * 5
        panel.clear_views()
        qt.processEvents()
        assert not panel.tiles and target.isVisible() and target.size() == drop_size
    finally:
        panel.allow_close = True
        panel.close()


def test_workflow_ports_align_at_minimum_and_default_width(tmp_path):
    qt = QApplication.instance() or QApplication([])
    original_style = qt.styleSheet()
    qt.setStyleSheet(app.STYLE)
    panel = app.FrontPanel(tmp_path / "work")
    panel.show()
    try:
        def location(widget):
            return widget.mapTo(panel, QPoint(0, 0))

        def axis(arrow):
            return location(arrow).y() + arrow.height() // 2

        stages = (panel.re_stage, panel.de_stage, panel.em_stage)
        margins = panel.centralWidget().layout().contentsMargins()
        side_margins = margins.left() + margins.right()
        spacing = panel.workflow_rows[0].spacing()
        two_stages = sum(stage.minimumWidth() for stage in stages[:2]) + spacing + side_margins
        three_stages = sum(stage.minimumWidth() for stage in stages) + 2 * spacing + side_margins
        widths = (860, 1120, max(860, two_stages - 1), max(860, two_stages), max(1120, three_stages), 860)
        for width in widths:
            panel.resize(width, 580)
            qt.processEvents()
            assert panel.width() == width
            re, de, em = panel.run_button, panel.de_run, panel.em_run
            assert [block.text() for block in (re, de, em)] == ["RE", "DE", "EM"]
            assert all(block.width() >= 106 and block.height() >= 84 for block in (re, de, em))
            assert not any(widget.text() == "REDEEM" for widget in panel.findChildren(app.QLabel))
            assert re.size() == de.size() == em.size()
            assert (location(re).y() == location(de).y()) == (width >= two_stages)
            if width >= three_stages:
                assert location(re).y() == location(de).y() == location(em).y()
            else:
                assert location(em).y() > location(re).y()

            for stage in stages:
                assert panel.centralWidget().rect().contains(stage.geometry())
            for previous, following in zip(stages, stages[1:]):
                if previous.y() == following.y():
                    assert previous.geometry().right() < following.x()
                else:
                    assert previous.geometry().bottom() < following.y()

            first, second, image, normalization, residual = panel.de_arrows
            relative_axis = lambda arrow, stage: axis(arrow) - location(stage).y()
            assert relative_axis(panel.input_arrow, stages[0]) == relative_axis(first, stages[1]) == relative_axis(image, stages[1])
            assert relative_axis(panel.method_arrow, stages[0]) == relative_axis(second, stages[1]) == relative_axis(residual, stages[1])
            assert relative_axis(panel.output_arrow, stages[0]) == relative_axis(normalization, stages[1])
            assert axis(panel.output_arrow) == location(re).y() + re.height() // 2
            assert axis(normalization) - axis(image) == axis(residual) - axis(normalization)
            for block, inputs, outputs in (
                (re, (panel.input_arrow, panel.method_arrow), (panel.output_arrow,)),
                (de, (first, second), (image, normalization, residual)),
                (em, panel.em_arrows[:2], panel.em_arrows[2:]),
            ):
                left = location(block).x()
                for arrow in inputs:
                    assert location(arrow).x() + arrow.width() == left
                for arrow in outputs:
                    assert location(arrow).x() == left + block.width()
            for terminal, arrow in (
                (panel.input_button, panel.input_arrow), (panel.method_button, panel.method_arrow),
                (panel.output_button, panel.output_arrow), (panel.de_input, first), (panel.de_method, second),
                (panel.de_image, image), (panel.norm_qc_button, normalization), (panel.de_qc_button, residual),
                *zip((panel.em_input, panel.em_setup, panel.em_image, panel.em_qc), panel.em_arrows),
            ):
                assert not terminal.font().bold()
                original_size = terminal.size()
                arrow.set_filled(True)
                qt.processEvents()
                assert terminal.font().bold() and terminal.size() == original_size
                arrow.set_filled(False)
                qt.processEvents()
                assert not terminal.font().bold() and terminal.size() == original_size
                text_axis = location(terminal).y() + terminal.height() // 2
                assert abs(text_axis - axis(arrow)) <= 1
                assert terminal.width() >= terminal.sizeHint().width()
                assert terminal.parentWidget().rect().contains(terminal.geometry())
                if arrow.output:
                    assert location(terminal).x() >= location(arrow).x() + arrow.width() + 3
                else:
                    assert location(arrow).x() >= location(terminal).x() + terminal.width() + 3
    finally:
        panel.allow_close = True
        panel.close()
        qt.setStyleSheet(original_style)


def test_workflow_starts_neutral_and_keeps_keyboard_access(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    original_style = qt.styleSheet()
    qt.setStyleSheet(app.STYLE)
    opened = []

    def pick_file(*args):
        opened.append(True)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", pick_file)
    panel = app.FrontPanel(tmp_path / "work")
    panel.show()
    panel.activateWindow()
    qt.processEvents()
    try:
        assert panel.focusWidget() is panel.centralWidget()
        assert not panel.input_arrow.filled
        QTest.mouseClick(panel.input_button, Qt.LeftButton)
        choose_input_action(panel.re_input_menu, "Open acquisition k-space…")
        assert len(opened) == 1 and not panel.input_button.hasFocus()
        QTest.keyClick(panel.centralWidget(), Qt.Key_Tab)
        assert panel.input_button.hasFocus()
        QTest.keyClick(panel.input_button, Qt.Key_Space)
        assert panel.re_input_menu.isVisible()
        QTest.keyClick(panel.re_input_menu, Qt.Key_Down)
        QTest.keyClick(panel.re_input_menu, Qt.Key_Return)
        assert len(opened) == 2
    finally:
        panel.allow_close = True
        panel.close()
        qt.setStyleSheet(original_style)


def test_keep_working_files_clears_immediately_after_native_prompt(mrd1, tmp_path):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "work")
    result = workspace.fft(workspace.open_mrd1(mrd1), panel.cache)
    panel._restore(result, (workspace.View("K-space"), workspace.View("Image")), dirty=True)
    panel.show()
    qt.processEvents()
    assert panel.run_button.isEnabled()
    assert all(port.filled for port in (panel.input_arrow, panel.method_arrow, panel.output_arrow))

    def keep():
        message = qt.activeModalWidget()
        button = next(button for button in message.buttons() if button.text() == "Keep working files")
        button.click()

    try:
        QTimer.singleShot(0, keep)
        QTest.mouseClick(panel.clear_button, Qt.LeftButton)
        assert panel.workspace is None and panel.future is None
        assert not panel.run_button.isEnabled() and not panel.output_button.isEnabled()
        assert panel.input_button.isEnabled() and panel.method_button.isEnabled()
        assert not any(port.filled for port in (panel.input_arrow, panel.method_arrow, panel.output_arrow))
        assert panel.focusWidget() is panel.centralWidget()
        assert result.cache_path.is_dir()
    finally:
        panel.allow_close = True
        panel.close()


def test_edit_pocs_settings_and_restore_without_recomputation(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "work")
    panel.show()
    qt.processEvents()
    source = workspace.open_mrd1(write_mrd1(tmp_path / "pf.h5", partial_fourier=True))
    monkeypatch.setattr(app, "bart_bindings", lambda: ())
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))

    def apply(method, iterations=20, tolerance=0.001):
        def edit():
            dialog = qt.activeModalWidget()
            dialog.method.setCurrentIndex(dialog.method.findData(method))
            dialog.iterations.setValue(iterations)
            dialog.tolerance.setText(str(tolerance))
            dialog.apply.click()

        QTimer.singleShot(0, edit)
        QTest.mouseClick(panel.method_button, Qt.LeftButton)

    def run():
        QTest.mouseClick(panel.run_button, Qt.LeftButton)
        end = monotonic() + 10
        while panel.future is not None and monotonic() < end:
            qt.processEvents()
            sleep(0.02)
        assert panel.future is None and not warnings

    try:
        panel._activate_input(source)
        apply("fft")
        run()
        assert panel.output_arrow.filled
        apply("pocs", 2, 0.0002)
        assert not panel.output_arrow.filled and panel.workspace.result is None
        assert panel.views[0].object_name == "K-space"
        run()
        result = panel.workspace.result
        settings = workspace.ReconstructionSettings(method="pocs", max_iterations=2, tolerance=0.0002)
        assert panel.workspace.settings == settings
        assert result.provenance["reconstruction"]["method"] == "pocs"
        assert "PF + POCS" in panel.tiles[1].title.text()
        assert len(panel.workspace.working_results) == 2

        different = workspace.configure(panel.workspace, replace(settings, max_iterations=3))
        distinct = workspace.reconstruct(different, panel.cache)
        assert distinct.cache_path != panel.workspace.cache_path and distinct.origin == "computed"
        monkeypatch.setattr(workspace, "reconstruct_pocs", never_compute)
        cached = workspace.reconstruct(workspace.configure(source, settings), panel.cache)
        assert cached.origin == "disk"
        np.testing.assert_array_equal(cached.result.non_denoised.data, result.non_denoised.data)

        saved = tmp_path / "pocs.redeem"
        workspace.save_session(saved, panel.workspace, panel.views, True)
        workspace.discard_result(cached, panel.cache)
        reloaded, views, _ = workspace.load_session(saved)
        assert reloaded.settings == settings and views == panel.views
        np.testing.assert_array_equal(reloaded.result.non_denoised.data, result.non_denoised.data)
    finally:
        panel.allow_close = True
        panel.close()


def test_load_existing_schema_one_fft_session(mrd1, tmp_path):
    first = workspace.fft(workspace.open_mrd1(mrd1), tmp_path / "work")
    views = (workspace.View("K-space", 2), workspace.View("Image", 5))
    folder = tmp_path / "old.redeem"
    workspace.save_session(folder, first, views, False)
    manifest = folder / "session.json"
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["schema"] = 1
    record.pop("settings")
    record["fft"] = record.pop("reconstruction")
    record["fft"]["provenance"].pop("desktop_reconstruction_settings")
    manifest.write_text(json.dumps(record), encoding="utf-8")
    (folder / "image.npy").rename(folder / "fft.npy")
    restored, restored_views, linked = workspace.load_session(folder)
    assert restored.settings == workspace.ReconstructionSettings() and views == restored_views and not linked
    desktop_views = app.load_product_session(folder)[1]
    assert desktop_views == tuple(replace(view, linked=False) for view in views)
    np.testing.assert_array_equal(restored.result.non_denoised.data, first.result.non_denoised.data)


def test_bart_binding_picker_fingerprints_dispatch_without_network(mrd1, tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])

    class Binding:
        binding = {"id": "test-bart"}
        label = "Test machine [test-bart]"
        signature = "a" * 64

        def runtime(self):
            return sentinel

        def provenance(self):
            return {"binding_id": self.binding["id"], "configuration_sha256": self.signature}

    sentinel = object()
    binding = Binding()
    settings = workspace.ReconstructionSettings()
    dialog = app.ReconstructionDialog(None, settings, (binding,))
    dialog.method.setCurrentIndex(dialog.method.findData("pics_bart_tv"))
    dialog.iterations.setValue(12)
    dialog.regularization.setText("0.023")
    dialog.apply.click()
    selected = dialog.settings
    assert (selected.method, selected.binding_id, selected.binding_sha256) == ("pics_bart_tv", "test-bart", binding.signature)
    unavailable = app.ReconstructionDialog(None, selected, ())
    assert not unavailable.apply.isEnabled()
    monkeypatch.setattr(workspace, "bart_bindings", lambda: (binding,))
    calls = []

    def fake_pics(source, **params):
        calls.append(params)
        result = workspace.reconstruct_fft(source)
        provenance = {"reconstruction": {**result.provenance["reconstruction"], "method": "pics_bart_tv"}}
        return replace(result, provenance=provenance)

    monkeypatch.setattr(workspace, "reconstruct_pics", fake_pics)
    source = workspace.configure(workspace.open_mrd1(mrd1), selected)
    first = workspace.reconstruct(source, tmp_path / "work")
    assert calls == [{"runtime": sentinel, "max_iterations": 12, "prior": "tv", "regularization": 0.023}]
    assert first.result.provenance["requested_resource"]["binding_id"] == "test-bart"
    assert workspace.reconstruct(source, tmp_path / "work").origin == "disk"
    binding.signature = "b" * 64
    with pytest.raises(ValueError, match="binding changed"):
        workspace.reconstruct(source, tmp_path / "work")
    assert len(calls) == 1
    dialog.close()
    unavailable.close()



def test_session_keeps_acquisition_without_confirming_a_method(mrd1, tmp_path):
    acquisition = workspace.configure(workspace.open_mrd1(mrd1), None)
    with pytest.raises(ValueError, match="Select a reconstruction method"):
        workspace.reconstruct(acquisition, tmp_path / "work")

    folder = tmp_path / "acquisition.redeem"
    views = (workspace.View("K-space", 2), workspace.View())
    workspace.save_session(folder, acquisition, views, True)
    restored, restored_views, linked = workspace.load_session(folder)

    assert restored.settings is None and restored.result is None
    assert restored_views == views and linked
    assert sorted(path.name for path in folder.iterdir()) == ["input.h5", "session.json"]
