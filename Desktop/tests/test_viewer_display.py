"""Viewer rendering, native controls, and portable display state."""

from dataclasses import replace
import json
from time import monotonic, sleep

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

from redeem import centered_transform
from redeem_desktop import app, workspace
from redeem_desktop.product_session import load_product_session, save_product_session
from redeem_desktop.viewer_controls import OrientationMenu
from redeem_desktop.viewer_display import ViewOrientation, transformed_volume, viewer_limit, viewer_pixels
from test_desktop import write_mrd1


def test_fourier_preview_uses_the_full_grid_and_preserves_the_source():
    shape = (5, 6, 7)
    rng = np.random.default_rng(17)
    values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    values[0, 1, 2] = complex(np.nan, np.nan)
    original = values.copy()
    filled = np.where(np.isfinite(values), values, 0)
    for inverse in (False, True):
        expected = centered_transform(filled, axes=(0, 1, 2), inverse=inverse)
        actual = transformed_volume(values, inverse=inverse)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(values, original)

    measured = np.zeros(shape, dtype=complex)
    measured[1:4] = filled[1:4]
    image = centered_transform(measured, inverse=True)
    restored = transformed_volume(image, inverse=False)
    np.testing.assert_array_equal(restored[[0, 4]], 0)
    np.testing.assert_allclose(restored, measured, atol=1e-12)


def test_components_scale_and_window_are_display_only():
    values = np.array([[-2 + 1j, 0.2 + 0j, 2 - 1j, np.nan + 1j]])
    view = workspace.View("Image")
    images = {mode: viewer_pixels(values, replace(view, component=mode)) for mode in
              ("real", "imaginary", "magnitude", "phase")}
    assert images["real"][0, 0, 0] < images["real"][0, 2, 0]
    assert images["imaginary"][0, 0, 0] > images["imaginary"][0, 2, 0]
    assert images["magnitude"][0, 0, 0] == images["magnitude"][0, 2, 0]
    assert images["phase"][0, 0, 0] > images["phase"][0, 2, 0]
    assert tuple(images["magnitude"][0, -1]) == (63, 81, 94)
    middle = images["magnitude"][0, 1, 0]
    assert viewer_pixels(values, replace(view, scale="log"))[0, 1, 0] > middle
    assert viewer_pixels(values, replace(view, brightness=30))[0, 1, 0] > middle
    assert viewer_pixels(values, replace(view, contrast=-50))[0, 1, 0] > middle


def test_native_image_tiles_use_one_display_limit_for_all_slices(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "cache")
    panel.orientation = ViewOrientation()
    names = ("Image", "DE input", "Denoised", "EM input", "Corrected")
    source = np.array([[[3 + 4j, 30 + 40j]], [[3 + 4j, complex(200, np.nan)]]])
    volumes = {name: source * (i + 1) for i, name in enumerate(names)}
    originals = {name: vol.copy() for name, vol in volumes.items()}
    monkeypatch.setattr(panel, "volume", volumes.get)
    panel.show()
    qt.processEvents()
    try:
        for index, name in enumerate(names):
            assert panel.pin(name)
            tile = panel.tiles[index]
            view = panel.views[index]
            whole_volume = volumes[name]
            finite = np.abs(whole_volume[np.isfinite(whole_volume)])
            assert viewer_limit(whole_volume, view) == np.percentile(finite, 99.5)

            tile.slider.setValue(0)
            first = tile.canvas.raster.pixelColor(0, 0).red()
            tile.slider.setValue(1)
            second = tile.canvas.raster.pixelColor(0, 0).red()
            assert first == second and 0 < first < 64
            assert tile.canvas.raster.pixelColor(1, 0).getRgb()[:3] == (63, 81, 94)

        assert len(panel.display_limits) == len(names)
        for name, volume in volumes.items():
            np.testing.assert_array_equal(volume, originals[name])
        panel.clear_views()
        assert not panel.display_limits
    finally:
        panel.allow_close = True
        panel.close()


def test_volume_window_uses_selected_component_and_fallbacks():
    volume = np.zeros((10, 10, 10), dtype=complex)
    volume[-1, -1, -1] = -5 + 12j
    view = workspace.View("Corrected")
    assert viewer_limit(volume, view) == 13
    assert viewer_limit(volume, replace(view, component="real")) == 5
    assert viewer_limit(volume, replace(view, component="imaginary")) == 12
    assert viewer_limit(volume, replace(view, component="phase")) == np.pi
    assert viewer_limit(np.zeros_like(volume), view) == 1
    assert viewer_limit(np.full_like(volume, np.nan), view) == 1


def test_native_display_menu_is_per_tile_and_restores_with_session(tmp_path):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "cache")
    path = write_mrd1(tmp_path / "acquired.h5")
    source = workspace.fft(workspace.open_mrd1(path), panel.cache)
    panel._restore(source, (workspace.View("K-space", 3), workspace.View("Image", 3), workspace.View("Image", 3)))
    panel.show()
    qt.processEvents()
    try:
        menu = panel.tiles[1].display
        baseline = panel.tiles[2].canvas.raster.copy()
        menu.setFocus()
        QTest.keyClick(menu, Qt.Key_Space)
        assert menu.menu().isVisible()
        try:
            for name, value in (("domain", "kspace"), ("component", "phase"), ("scale", "linear")):
                selector = menu.selectors[name]
                selector.activated.emit(selector.findData(value))
            menu.sliders["brightness"].setValue(25)
            menu.sliders["contrast"].setValue(-35)
        finally:
            menu.menu().hide()
        selected = panel.views[1]
        assert (selected.display_domain, selected.display_component, selected.display_scale) == ("kspace", "phase", "linear")
        assert (selected.brightness, selected.contrast) == (25, -35)
        assert panel.tiles[1].title.text().startswith("k-space")
        assert panel.tiles[2].canvas.raster == baseline and panel.views[2] == workspace.View("Image", 3)
        assert panel.views[0].display_domain == "kspace" and panel.views[0].display_scale == "log"

        menu.selectors["domain"].activated.emit(menu.selectors["domain"].findData("kspace"))
        peer = panel.tiles[2].display.selectors["domain"]
        peer.activated.emit(peer.findData("kspace"))
        deadline = monotonic() + 5
        while panel.display_timer.isActive() and monotonic() < deadline:
            qt.processEvents()
            sleep(.01)
        assert not panel.display_pending and len(panel.display_cache) == 1
        assert not panel.tiles[1].canvas.raster.isNull() and not panel.tiles[2].canvas.raster.isNull()
        assert panel.tiles[1].canvas.raster != panel.tiles[2].canvas.raster

        QTest.mouseClick(panel.tiles[1].expand, Qt.LeftButton)
        _, canvas, display = panel.enlarged_view
        enlarged = canvas.window()
        assert enlarged.isVisible() and enlarged.windowModality() == Qt.ApplicationModal
        try:
            assert canvas.raster == panel.tiles[1].canvas.raster
            display.sliders["brightness"].setValue(40)
            assert canvas.raster == panel.tiles[1].canvas.raster
        finally:
            enlarged.close()
        assert panel.enlarged_view is None and panel.views[1].brightness == 40

        dest = tmp_path / "display.redeem"
        save_product_session(dest, source, panel.views, None, None, None)
        restored = load_product_session(dest)
        assert restored[1] == panel.views
        assert panel.dirty
        reset = menu.menu().findChild(QPushButton)
        reset.click()
        assert panel.views[1] == workspace.View("Image", 3)
        assert panel.views[2].display_domain == "kspace"
        panel.clear_views()
        assert not panel.display_cache
    finally:
        panel.allow_close = True
        panel.close()


def test_orientation_composes_in_screen_coordinates():
    pixels = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    orientation = ViewOrientation()
    box = (1, 0, 3, 2)
    mask = np.zeros((3, 5), dtype=bool)
    mask[0:2, 1:3] = True
    for turns in range(4):
        for mirrored in (False, True):
            current = ViewOrientation(turns, mirrored)
            raster = current.apply(pixels)
            height, width = raster.shape[:2]
            x0, y0, x1, y1 = current.map_box(box, width=5, height=3)
            expected_mask = np.zeros((height, width), dtype=bool)
            expected_mask[y0:y1, x0:x1] = True
            np.testing.assert_array_equal(current.apply(mask), expected_mask)
            assert current.inverse().map_box((x0, y0, x1, y1), width=width, height=height) == box
            np.testing.assert_array_equal(current.rotate(-1).apply(pixels), np.rot90(raster))
            np.testing.assert_array_equal(current.rotate(1).apply(pixels), np.rot90(raster, -1))
            np.testing.assert_array_equal(current.flip_horizontal().apply(pixels), np.fliplr(raster))
            np.testing.assert_array_equal(current.flip_vertical().apply(pixels), np.flipud(raster))
    assert orientation.rotate(1).rotate(-1) == orientation
    assert orientation.flip_horizontal().flip_vertical() == orientation.rotate(2)


def test_native_orientation_menu_syncs_all_tiles_and_session(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "cache")
    source = workspace.fft(workspace.open_mrd1(write_mrd1(tmp_path / "acquired.h5")), panel.cache)
    views = (workspace.View("K-space", 3), workspace.View("Image", 5, linked=False))
    panel._restore(source, views)
    panel.show()
    panel.open_viewer()
    qt.processEvents()

    def raster_pixels(image):
        return np.array([[image.pixel(x, y) for x in range(image.width())] for y in range(image.height())])

    def command(menu, name):
        action = next(action for action in menu.menu().actions() if action.text() == name)
        action.trigger()

    def check_rasters(expected):
        for i, pixels in enumerate(expected):
            image = panel.tiles[i].canvas.raster
            np.testing.assert_array_equal(raster_pixels(image), pixels)
            assert panel.viewer_mirror.tiles[i].canvas.raster == image

    def wait_for_session():
        deadline = monotonic() + 8
        while panel.future is not None and monotonic() < deadline:
            qt.processEvents()
            sleep(.01)
        assert panel.future is None

    try:
        baseline = [raster_pixels(tile.canvas.raster) for tile in panel.tiles]
        image_before = source.result.non_denoised.data.copy()
        command(panel.orientation_menu, "Rotate right 90°")
        rotated = [np.rot90(pixels, -1) for pixels in baseline]
        check_rasters(rotated)
        assert panel.views == views and panel.dirty

        mirror_menu = panel.viewer_window.findChild(OrientationMenu)
        command(mirror_menu, "Flip horizontally")
        flipped = [np.fliplr(pixels) for pixels in rotated]
        check_rasters(flipped)
        assert panel.views == views

        assert panel.pin("Image", add_copy=True)
        duplicate = panel.views[2]
        volume = source.result.non_denoised.data
        plane = volume[duplicate.index]
        expected = panel.orientation.apply(viewer_pixels(plane, duplicate, limit=viewer_limit(volume, duplicate)))
        raster = panel.tiles[2].canvas.raster
        np.testing.assert_array_equal(raster_pixels(raster) & 0xff, expected)
        assert panel.viewer_mirror.tiles[2].canvas.raster == raster
        panel.clear_view(2)

        panel.enlarge(1)
        _, canvas, _ = panel.enlarged_view
        enlarged = canvas.window()
        try:
            menu = enlarged.findChild(OrientationMenu)
            QTest.mouseClick(menu, Qt.LeftButton)
            assert menu.menu().isVisible()
            command(menu, "Flip vertically")
            menu.menu().hide()
            single_tile_raster = raster_pixels(canvas.raster)
        finally:
            enlarged.close()
        flipped = [np.flipud(pixels) for pixels in flipped]
        check_rasters(flipped)
        np.testing.assert_array_equal(single_tile_raster, flipped[1])

        dest = tmp_path / "oriented.redeem"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(dest), ""))
        panel.pick_save()
        wait_for_session()
        assert not panel.dirty and dest.is_dir()
        saved_orientation = panel.orientation
        command(panel.orientation_menu, "Reset orientation")
        check_rasters(baseline)
        panel.dirty = False
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(dest))
        panel.pick_load()
        wait_for_session()
        assert panel.orientation == saved_orientation
        check_rasters(flipped)
        np.testing.assert_array_equal(panel.workspace.result.non_denoised.data, image_before)

        manifest = dest / "session.json"
        record = json.loads(manifest.read_text(encoding="utf-8"))
        del record["orientation"]
        manifest.write_text(json.dumps(record), encoding="utf-8")
        panel.pick_load()
        wait_for_session()
        assert panel.orientation == ViewOrientation()
        check_rasters(baseline)

        record["orientation"] = {"turns": 4, "mirrored": False}
        manifest.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid saved Viewer orientation"):
            load_product_session(dest, include_orientation=True)
    finally:
        panel.allow_close = True
        panel.close()
        qt.processEvents()

def test_viewer_orientation_survives_relaunch_and_saved_session_override(tmp_path, monkeypatch, viewer_preferences):
    qt = QApplication.instance() or QApplication([])
    scan = write_mrd1(tmp_path / "scan.h5")
    other_scan = write_mrd1(tmp_path / "other_scan.h5")
    source = workspace.open_mrd1(scan)
    original = source.source.data.copy()
    scan_before = scan.read_bytes()
    view = (workspace.View("K-space", source.source.data.shape[0] // 2),)
    session = tmp_path / "native.redeem"
    save_product_session(session, source, view, None, None, None, orientation=ViewOrientation())
    native_session = load_product_session(session, include_orientation=True)
    panels = []

    def launch():
        panel = app.FrontPanel(tmp_path / f"cache-{len(panels)}")
        panels.append(panel)
        return panel

    def command(panel, title):
        action = next(action for action in panel.orientation_menu.menu().actions() if action.text() == title)
        action.trigger()

    try:
        first = launch()
        first._activate_input(source)
        assert first.orientation == ViewOrientation()
        command(first, "Rotate right 90°")
        command(first, "Flip horizontally")
        preference = ViewOrientation(3, True)
        assert first.orientation == preference
        settings = QSettings(str(viewer_preferences), QSettings.IniFormat)
        assert json.loads(settings.value("viewer/orientation")) == {"turns": 3, "mirrored": True}
        first.allow_close = True
        first.close()

        reopened = launch()
        assert reopened.orientation == preference
        reopened._activate_input(workspace.open_mrd1(scan))
        assert reopened.orientation == preference
        np.testing.assert_array_equal(reopened.workspace.source.data, original)
        reopened._activate_session(native_session)
        assert reopened.orientation == ViewOrientation()

        # Loading a session with an explicit orientation leaves the personal default intact.
        another_window = launch()
        assert another_window.orientation == preference

        # A saved session that predates orientation settings uses the current default.
        manifest = session / "session.json"
        record = json.loads(manifest.read_text(encoding="utf-8"))
        del record["orientation"]
        manifest.write_text(json.dumps(record), encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(session))
        reopened.dirty = False
        reopened.pick_load()
        deadline = monotonic() + 8
        while reopened.future is not None and monotonic() < deadline:
            qt.processEvents()
            sleep(.01)
        assert reopened.future is None and reopened.orientation == preference

        reopened._activate_input(workspace.open_mrd1(other_scan))
        assert reopened.orientation == preference

        # Reset must also persist from a session whose current orientation is already native.
        reopened._activate_session(native_session)
        assert reopened.orientation == ViewOrientation()
        command(reopened, "Reset orientation")
        reset = launch()
        assert reset.orientation == ViewOrientation()
        reset._activate_input(workspace.open_mrd1(scan))
        assert reset.orientation == ViewOrientation()
        assert scan.read_bytes() == scan_before
    finally:
        for panel in panels:
            panel.allow_close = True
            panel.close()
        qt.processEvents()

