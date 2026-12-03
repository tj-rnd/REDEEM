"""Scrollable slice overview of a single Desktop Viewer tile."""

from functools import lru_cache
from math import ceil, sqrt

from PySide6.QtCore import QAbstractListModel, QModelIndex, QRect, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QListView, QSlider, QVBoxLayout,
)

from .viewer_canvas import preview_raster


THUMBNAIL = QSize(116, 116)
CELL = QSize(138, 145)


class SliceGridModel(QAbstractListModel):
    """Build thumbnails on demand and keep a bounded cache at thumbnail size."""

    def __init__(self, volume, view, orientation, *, highlight, limit, parent):
        super().__init__(parent)
        self.count = volume.shape[0]
        self.thumbnail_side = parent.iconSize().width()
        self.current_slice = view.index
        self.current_font = parent.font()
        self.current_font.setBold(True)
        self.current_color = QBrush(QColor("#0f766e"))

        @lru_cache(maxsize=80)
        def thumbnail(row, side):
            raster = preview_raster(volume[row], view, orientation, limit=limit,
                                    highlight=None if highlight is None else highlight[row])
            bounds = QSize(side, side)
            tile = QPixmap(bounds)
            tile.fill(QColor("#161d21"))
            size = raster.size().scaled(bounds, Qt.KeepAspectRatio)
            target = QRect((side - size.width()) // 2, (side - size.height()) // 2,
                           size.width(), size.height())
            painter = QPainter(tile)
            painter.drawImage(target, raster)
            painter.end()
            return QIcon(tile)

        self.thumbnail = thumbnail

    def set_thumbnail_side(self, side: int):
        """Refresh icons at the requested logical pixel size."""
        self.thumbnail_side = side
        self.thumbnail.cache_clear()
        self.dataChanged.emit(self.index(0), self.index(self.count - 1), [Qt.DecorationRole])

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self.count

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.DisplayRole:
            return f"Slice {index.row() + 1}"
        if role == Qt.DecorationRole:
            return self.thumbnail(index.row(), self.thumbnail_side)
        if index.row() == self.current_slice:
            if role == Qt.FontRole:
                return self.current_font
            if role == Qt.ForegroundRole:
                return self.current_color
            if role == Qt.ToolTipRole:
                return "Slice shown in the Viewer when this window opened."
        return None


class SliceGridDialog(QDialog):
    """Show every slice of the selected view in a resizable matrix."""

    def __init__(self, parent, title, count):
        super().__init__(parent, Qt.Window | Qt.WindowCloseButtonHint | Qt.WindowMinMaxButtonsHint)
        self.setWindowTitle(f"{title} \N{MIDDLE DOT} All slices")
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setMinimumSize(295, 260)
        columns = min(7, ceil(sqrt(1.3 * count)))
        rows = ceil(count / columns)
        screen = parent.screen().availableGeometry()
        self.resize(min(max(310, columns * CELL.width() + 44), int(screen.width() * 0.9)),
                    min(max(260, rows * CELL.height() + 125), int(screen.height() * 0.9)))

        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        size_controls = QHBoxLayout()
        size_label = QLabel("&Panel size")
        self.panel_size = QSlider(Qt.Horizontal)
        self.panel_size.setAccessibleName("Panel size")
        self.panel_size.setRange(64, 232)
        self.panel_size.setSingleStep(4)
        self.panel_size.setPageStep(24)
        self.panel_size.setValue(THUMBNAIL.width())
        size_label.setBuddy(self.panel_size)
        size_controls.addWidget(size_label)
        size_controls.addWidget(self.panel_size, 1)
        layout.addLayout(size_controls)
        self.slices = QListView()
        self.slices.setAccessibleName("Acquisition slices")
        self.slices.setViewMode(QListView.IconMode)
        self.slices.setMovement(QListView.Static)
        # Native selection tints icons. Mark the source slice in its label instead.
        self.slices.setSelectionMode(QListView.NoSelection)
        self.slices.setResizeMode(QListView.Adjust)
        self.slices.setLayoutMode(QListView.Batched)
        self.slices.setBatchSize(64)
        self.slices.setUniformItemSizes(True)
        self.slices.setGridSize(CELL)
        self.slices.setIconSize(THUMBNAIL)
        self.slices.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.slices.setStyleSheet("""
            QListView {
                background: #ffffff;
                border: 1px solid #dce3e0;
                border-radius: 6px;
            }
        """)
        self.slices.hide()
        layout.addWidget(self.slices, 1)
        self.panel_size.valueChanged.connect(self._set_panel_size)
        layout.addStretch()
        actions = QDialogButtonBox(QDialogButtonBox.Close)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)

    def _set_panel_size(self, side: int):
        size = QSize(side, side)
        self.slices.setIconSize(size)
        self.slices.setGridSize(CELL + (size - THUMBNAIL))
        model = self.slices.model()
        if model is not None:
            model.set_thumbnail_side(side)

    def set_volume(self, volume, view, orientation, *, highlight=None, limit=None):
        model = SliceGridModel(volume, view, orientation, highlight=highlight, limit=limit,
                               parent=self.slices)
        self.slices.setModel(model)
        self.slices.setCurrentIndex(model.index(view.index, 0))
        self.slices.show()
        count = model.rowCount()
        text = "1 slice" if count == 1 else f"{count} slices"
        if highlight is not None:
            text += " \N{MIDDLE DOT} Magenta marks voxels outside the encoded FoV."
        self.status.setText(text)
