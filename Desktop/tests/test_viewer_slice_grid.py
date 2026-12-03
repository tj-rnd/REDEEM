"""Check the slice grid through the desktop Viewer and native Qt widgets."""

from threading import Event

import numpy as np
from PySide6.QtCore import QRect, QSize, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from redeem_desktop import app, workspace
from redeem_desktop.viewer_canvas import OUTSIDE_FOV_RGB, preview_raster
from redeem_desktop.viewer_display import ViewOrientation
from redeem_desktop.viewer_slice_grid import THUMBNAIL, SliceGridDialog
from test_desktop import write_mrd1


def test_double_click_opens_all_slices_from_main_and_enlarged_viewers(tmp_path):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "work")
    source = workspace.fft(workspace.open_mrd1(write_mrd1(tmp_path / "scan.h5")), panel.cache)
    view = workspace.View("Image", 3, component="imaginary", scale="log", brightness=15, contrast=-25)
    orientation = ViewOrientation(1, True)
    panel._restore(source, (view,), orientation=orientation)
    panel.show()
    qt.processEvents()

    try:
        QTest.mouseDClick(panel.tiles[0].canvas, Qt.LeftButton)
        assert len(panel.slice_grids) == 1
        dialog, = panel.slice_grids
        assert dialog.isVisible() and dialog.parent() is panel
        assert dialog.windowTitle() == "Image \N{MIDDLE DOT} FFT \N{MIDDLE DOT} All slices"
        assert dialog.status.text() == "8 slices"
        model = dialog.slices.model()
        assert model.rowCount() == 8 and dialog.slices.currentIndex().row() == 3
        assert model.data(model.index(3, 0), Qt.FontRole).bold()
        assert [model.data(model.index(i, 0)) for i in range(8)] == [f"Slice {i}" for i in range(1, 9)]
        tile_raster = panel.tiles[0].canvas.raster
        assert dialog.panel_size.value() == THUMBNAIL.width()
        icon = model.data(model.index(3, 0), Qt.DecorationRole).pixmap(THUMBNAIL).toImage()
        thumb_size = tile_raster.size().scaled(THUMBNAIL, Qt.KeepAspectRatio)
        x, y = tile_raster.width() // 3, tile_raster.height() // 3
        thumb_x = (THUMBNAIL.width() - thumb_size.width()) // 2 + int((x + 0.5) * thumb_size.width() / tile_raster.width())
        thumb_y = (THUMBNAIL.height() - thumb_size.height()) // 2 + int((y + 0.5) * thumb_size.height() / tile_raster.height())
        assert icon.pixelColor(thumb_x, thumb_y) == tile_raster.pixelColor(x, y)
        assert panel.views == (view,) and panel.orientation == orientation and not panel.dirty

        dialog.close()
        assert not panel.slice_grids

        panel.open_viewer()
        qt.processEvents()
        QTest.mouseDClick(panel.viewer_mirror.tiles[0].title, Qt.LeftButton)
        mirrored, = panel.slice_grids
        assert mirrored.parent() is panel.viewer_window
        panel.viewer_window.close()
        assert not panel.slice_grids

        panel.enlarge(0)
        _, canvas, _ = panel.enlarged_view
        enlarged = canvas.window()
        try:
            QTest.mouseDClick(canvas, Qt.LeftButton)
            grid, = panel.slice_grids
            assert grid.parent() is enlarged and grid.slices.model().rowCount() == 8
        finally:
            enlarged.close()
        assert not panel.slice_grids
        assert panel.views == (view,) and not panel.dirty
    finally:
        panel.allow_close = True
        panel.close()
        qt.processEvents()


def test_slice_grid_reflows_scrolls_and_preserves_the_oriented_fov_mask():
    qt = QApplication.instance() or QApplication([])
    parent = app.QDialog()
    volume = np.ones((125, 7, 13), dtype=np.complex64)
    highlight = np.zeros(volume.shape, dtype=bool)
    highlight[0, :2, :3] = True
    volume[0, -2:, -3:] = np.nan
    view = workspace.View("Corrected", 0)
    orientation = ViewOrientation(1, True)
    dialog = SliceGridDialog(parent, "Corrected image", len(volume))
    dialog.set_volume(volume, view, orientation, highlight=highlight, limit=2.0)
    dialog.resize(760, 425)
    dialog.show()
    QTest.qWait(80)
    try:
        grid = dialog.slices
        model = grid.model()
        assert model.rowCount() == 125 and model.data(model.index(124, 0)) == "Slice 125"
        current = grid.visualRect(model.index(0, 0))
        initial_top = grid.visualRect(model.index(3, 0)).top()
        assert initial_top == current.top()
        assert not grid.selectionModel().hasSelection()
        center_pixel = QRect(current.center().x(), current.top() + 40, 1, 1)
        painted = grid.viewport().grab(center_pixel).toImage()
        assert painted.pixelColor(0, 0).getRgb()[:3] == (127, 127, 127)
        QTest.keyClick(dialog.panel_size, Qt.Key_End)
        QTest.qWait(80)
        large_side = dialog.panel_size.maximum()
        assert grid.iconSize() == QSize(large_side, large_side)
        assert grid.visualRect(model.index(3, 0)).top() > grid.visualRect(model.index(0, 0)).top()
        assert grid.currentIndex().row() == 0
        assert model.data(model.index(0, 0), Qt.DecorationRole).availableSizes() == [grid.iconSize()]

        QTest.keyClick(dialog.panel_size, Qt.Key_Home)
        QTest.qWait(80)
        small_side = dialog.panel_size.minimum()
        assert grid.iconSize() == QSize(small_side, small_side)
        assert grid.visualRect(model.index(3, 0)).top() == grid.visualRect(model.index(0, 0)).top()
        assert model.data(model.index(0, 0), Qt.DecorationRole).availableSizes() == [grid.iconSize()]
        dialog.panel_size.setValue(THUMBNAIL.width())
        dialog.resize(345, 355)
        QTest.qWait(80)
        assert grid.visualRect(model.index(3, 0)).top() > grid.visualRect(model.index(0, 0)).top()
        grid.scrollTo(model.index(124, 0))
        qt.processEvents()
        assert grid.verticalScrollBar().value() > 0
        assert grid.visualRect(model.index(124, 0)).intersects(grid.viewport().rect())

        raster = preview_raster(volume[0], view, orientation, highlight=highlight[0], limit=2.0)
        icon = model.data(model.index(0, 0), Qt.DecorationRole).pixmap(THUMBNAIL)
        image = icon.toImage()
        pixels = {image.pixelColor(x, y).getRgb()[:3] for y in range(image.height()) for x in range(image.width())}
        assert OUTSIDE_FOV_RGB in pixels and (63, 81, 94) in pixels and (127, 127, 127) in pixels
        assert raster.size().scaled(THUMBNAIL, Qt.KeepAspectRatio).width() < image.width()
        assert "Magenta" in dialog.status.text()
        for row in range(model.rowCount()):
            model.data(model.index(row, 0), Qt.DecorationRole)
        assert model.thumbnail.cache_info().currsize <= 80
    finally:
        dialog.close()
        qt.processEvents()


def test_slice_grid_awaits_the_existing_fourier_preview(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "work")
    source = workspace.open_mrd1(write_mrd1(tmp_path / "scan.h5", shape_xyz=(16, 12, 1)))
    view = workspace.View("K-space", 0, domain="image")
    ready = Event()
    transformed = app.transformed_volume
    transforms = []

    def delayed(volume, *, inverse):
        transforms.append(inverse)
        assert ready.wait(4)
        return transformed(volume, inverse=inverse)

    monkeypatch.setattr(app, "transformed_volume", delayed)
    panel._restore(source, (view,))
    panel.show()
    qt.processEvents()

    try:
        QTest.mouseDClick(panel.tiles[0].canvas, Qt.LeftButton)
        dialog, = panel.slice_grids
        assert dialog.status.text().startswith("Preparing image")
        assert not dialog.slices.isVisible()
        dialog.panel_size.setValue(dialog.panel_size.maximum())
        ready.set()
        for _ in range(40):
            if dialog.slices.isVisible():
                break
            QTest.qWait(30)
        assert dialog.slices.isVisible()
        model = dialog.slices.model()
        assert model.rowCount() == 1 and dialog.status.text() == "1 slice"
        icon = model.data(model.index(0, 0), Qt.DecorationRole)
        assert not icon.isNull()
        assert icon.availableSizes() == [dialog.slices.iconSize()]
        assert dialog.slices.iconSize().width() == dialog.panel_size.maximum()
        assert transforms == [True]
    finally:
        ready.set()
        panel.allow_close = True
        panel.close()
        qt.processEvents()
    assert not panel.slice_grids
