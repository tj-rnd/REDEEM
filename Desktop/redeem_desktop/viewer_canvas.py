"""Shared image canvas for the desktop Viewer and QC windows."""

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .viewer_display import viewer_pixels


OUTSIDE_FOV_RGB = (219, 89, 159)
MIME_TYPE = "application/x-redeem-view"


def preview_raster(plane, view, orientation, *, highlight=None, limit=None):
    """Render a preview slice with the current display settings and FOV mask."""
    color_field = (view.object_name == "Field map" and view.display_domain == "image"
                   and view.display_component == "real")
    pixels = orientation.apply(viewer_pixels(plane, view, color_field=color_field, limit=limit))
    if highlight is not None:
        if pixels.ndim == 2:
            pixels = np.repeat(pixels[..., None], 3, axis=-1)
        pixels[orientation.apply(highlight)] = OUTSIDE_FOV_RGB
    format_ = QImage.Format_Grayscale8 if pixels.ndim == 2 else QImage.Format_RGB888
    height, width = pixels.shape[:2]
    return QImage(pixels.data, width, height, pixels.strides[0], format_).copy()


class Canvas(QWidget):
    def __init__(self, on_drop, clear, *, open_slices=None):
        super().__init__()
        self.raster = QImage()
        self.empty_text = "Drop a workflow object here"
        self.on_drop = on_drop
        self.clear = clear
        self.open_slices = open_slices
        self.roi = None
        if open_slices is not None:
            self.setToolTip("Double-click to show all slices.")
        self.setMinimumHeight(145)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.StrongFocus)

    def display(self, plane, *, logarithmic, signed=False, limit=None):
        if plane is None:
            self.raster = QImage()
        else:
            values = np.abs(plane)
            valid = np.isfinite(values)
            if logarithmic:
                values = np.log1p(values)
            all_valid = bool(valid.all())
            if limit is None:
                finite = values.ravel() if all_valid else values[valid]
                high = float(np.percentile(finite, 99.5)) if finite.size else 1.0
                if high <= 0:
                    high = float(finite.max()) or 1.0
            else:
                high = limit
            height, width = values.shape
            pixels = np.clip(np.where(valid, values, 0) / high, 0, 1)
            if signed:
                positive = np.where(plane > 0, 0, pixels)
                negative = np.where(plane < 0, 0, pixels)
                rgb = np.stack((1 - positive, 1 - pixels, 1 - negative), axis=-1)
            elif not all_valid:
                rgb = np.broadcast_to(pixels[..., None], (*pixels.shape, 3)).copy()
            else:
                gray = np.ascontiguousarray(pixels * 255, dtype=np.uint8)
                self.raster = QImage(gray.data, width, height, gray.strides[0], QImage.Format_Grayscale8).copy()
                self.update()
                return
            rgb[~valid] = (.25, .32, .37)
            colored = np.ascontiguousarray(rgb * 255, dtype=np.uint8)
            self.raster = QImage(colored.data, width, height, colored.strides[0], QImage.Format_RGB888).copy()
        self.update()

    def display_preview(self, plane, view, *, orientation, message="", highlight=None, limit=None):
        self.empty_text = message
        self.raster = QImage() if plane is None else preview_raster(
            plane, view, orientation, highlight=highlight, limit=limit)
        self.update()

    def image_rect(self):
        size = self.raster.size().scaled(self.size(), Qt.KeepAspectRatio)
        target = QRect(0, 0, size.width(), size.height())
        target.moveTo((self.width() - size.width()) // 2, (self.height() - size.height()) // 2)
        return target

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), "#161d21")
        if self.raster.isNull():
            painter.setPen(QColor("#a2b5b8"))
            painter.drawText(self.rect(), Qt.AlignCenter, self.empty_text)
        else:
            target = self.image_rect()
            painter.drawImage(target, self.raster)
            if self.roi:
                x0, y0, x1, y1 = self.roi
                sx, sy = target.width() / self.raster.width(), target.height() / self.raster.height()
                painter.setPen(QPen(QColor("#5cc3ae"), 2))
                painter.drawRect(int(target.left() + x0 * sx), int(target.top() + y0 * sy),
                                 int((x1 - x0) * sx), int((y1 - y0) * sy))
        if self.hasFocus():
            painter.setPen(QColor("#5cc3ae"))
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def mouseDoubleClickEvent(self, event):
        if self.open_slices is not None and event.button() == Qt.LeftButton:
            self.open_slices(self.window())
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat(MIME_TYPE):
            event.acceptProposedAction()

    def dropEvent(self, event):
        item = bytes(event.mimeData().data(MIME_TYPE)).decode("ascii", errors="replace")
        if self.on_drop(item):
            event.acceptProposedAction()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Delete:
            self.clear()
        else:
            super().keyPressEvent(event)
