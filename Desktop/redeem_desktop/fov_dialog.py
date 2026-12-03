"""Display and export FoV predictions in physical lab coordinates using Qt."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QTransform
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from .fov_boundaries import sample_outline


MODELS = {
    "b0": ("B0 only", "#066344", Qt.DashDotLine),
    "gradient": ("Gradients only", "#216a9f", Qt.SolidLine),
    "combined": ("B0 + gradients", "#b64b28", Qt.DashLine),
}
NOMINAL_FOV = ("Nominal FoV", "#626d77", Qt.DotLine)
B0_BLUE = (67, 147, 195)
B0_RED = (214, 96, 77)
B0_MISSING = (151, 163, 174)
REGIONS = np.array([[255, 255, 255], [216, 232, 244], [247, 224, 197], [235, 237, 239]],
                   dtype=np.uint8)
WIDTH, HEIGHT = 1200, 490
AXES = "XYZ"


def _contours(values, level=0):
    """Join linearly interpolated contour segments in fully supported cells."""
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    shifted = values if level == 0 else values - level
    rows, cols = shifted.shape
    data = np.stack([shifted[y:y+rows-1, x:x+cols-1] for x, y in corners], axis=-1)
    outside = np.signbit(data)
    cells = np.isfinite(data).all(axis=-1) & outside.any(axis=-1) & ~outside.all(axis=-1)
    origins = np.argwhere(cells)[:, ::-1]
    data = data[cells]
    segments = []
    for triangle in ((0, 1, 2), (0, 2, 3)):
        start = np.asarray(triangle)
        end = np.roll(start, -1)
        a, b = data[:, start], data[:, end]
        crossing = np.signbit(a) != np.signbit(b)
        hits, edges = np.where(crossing)
        if not len(hits):
            continue
        from_level = a[hits, edges]
        span = from_level - b[hits, edges]
        fraction = np.divide(from_level, span, out=np.full_like(span, .5), where=span != 0)
        first, last = corners[start[edges]], corners[end[edges]]
        xy = origins[hits] + first + fraction[:, None] * (last - first)
        segments.extend(xy.reshape(-1, 2, 2))
    links = {}
    for start, end in segments:
        a, b = (tuple(x) for x in np.round((start, end), 8))
        if a != b:
            links.setdefault(a, set()).add(b)
            links.setdefault(b, set()).add(a)

    def extend(points):
        while links.get(points[-1]):
            a = points[-1]
            b = min(links[a])
            links[a].remove(b)
            links[b].remove(a)
            points.append(b)

    lines = []
    for node in links:
        while links[node]:
            line = [node]
            extend(line)
            line.reverse()
            extend(line)
            lines.append(line)
    return lines


def _rgb_raster(rgb):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    rows, cols = rgb.shape[:2]
    return QImage(rgb.data, cols, rows, rgb.strides[0], QImage.Format_RGB888).copy()


def _b0_raster(shift_mm, limit_mm):
    covered = np.isfinite(shift_mm)
    fraction = np.clip(np.where(covered, shift_mm, 0) / (limit_mm or 1.), -1., 1.)
    strength = np.abs(fraction)[..., None]
    endpoint = np.where(fraction[..., None] < 0, B0_BLUE, B0_RED)
    rgb = np.rint(255 * (1 - strength) + endpoint * strength)
    rgb[~covered] = B0_MISSING
    return _rgb_raster(rgb)


def _draw_curve(painter, grid, lines, shape, color, style, *, width=2.2, halo=False):
    path = QPainterPath()
    y_scale = grid.height() / (shape[0] - 1)
    x_scale = grid.width() / (shape[1] - 1)
    for line in lines:
        x, y = line[0]
        path.moveTo(grid.left() + x * x_scale, grid.bottom() - y * y_scale)
        for x, y in line[1:]:
            path.lineTo(grid.left() + x * x_scale, grid.bottom() - y * y_scale)
    if halo:
        painter.setPen(QPen(QColor("white"), width + 2.0))
        painter.drawPath(path)
    painter.setPen(QPen(QColor(color), width, style))
    painter.drawPath(path)


class BoundaryCanvas(QWidget):
    slices_selected = Signal(object)
    point_selected = Signal()

    def __init__(self, plot):
        super().__init__()
        self.setMinimumSize(400, 190)
        self.setAccessibleName("Linked lab X, Y and Z FoV cuts")
        self.setToolTip("Gray marks where the comparison is unavailable. The green B0 curve shows the "
                        "predicted FoV edge where the field map supports it.")
        self.only_model = None
        self.show_nominal_fov = False
        self.show_b0_shift = False
        self.outline = None
        self.show_outline = False
        self.slice_numbers_xyz = plot.slice_numbers_xyz
        self.inspected_xyz_mm = self._slice_position(plot, self.slice_numbers_xyz)
        self._drag_axis = None
        self.plot = None
        self.rasters = [None] * 3
        self.b0_rasters = [None] * 3
        self.b0_color_limit_mm = None
        self.curves = [None] * 3
        self.set_plot(plot)

    def set_plot(self, plot):
        scale_changed = (self.plot is None or
                         (plot.b0_source, plot.b0_shift_limit_mm, plot.b0_shift_default_limit_mm) !=
                         (self.plot.b0_source, self.plot.b0_shift_limit_mm, self.plot.b0_shift_default_limit_mm))
        if scale_changed:
            self.b0_color_limit_mm = plot.b0_shift_default_limit_mm
        for index, plane in enumerate(plot.planes):
            changed = self.plot is None or plane is not self.plot.planes[index]
            if changed:
                self.rasters[index] = _rgb_raster(REGIONS[plane.regions[::-1]])
                self.curves[index] = {model: _contours(margin) for model, margin in plane.margins_mm.items()}
            if changed or scale_changed:
                self._paint_b0_raster(index, plane)
        self.plot = plot
        self.update()
        return scale_changed

    def _paint_b0_raster(self, index, plane):
        self.b0_rasters[index] = (_b0_raster(plane.b0_shift_mm[::-1], self.b0_color_limit_mm)
                                  if plane.b0_shift_mm is not None else None)

    def set_b0_color_limit(self, limit_mm):
        if limit_mm != self.b0_color_limit_mm:
            self.b0_color_limit_mm = limit_mm
            for index, plane in enumerate(self.plot.planes):
                self._paint_b0_raster(index, plane)
            self.update()

    def set_b0_shift(self, show):
        self.show_b0_shift = show
        self.setToolTip(
            "Slate shows where the B0 map is unavailable. White means zero shift." if show else
            "Gray marks where the comparison is unavailable. The green B0 curve shows the "
            "predicted FoV edge where the field map supports it."
        )
        self.update()

    @staticmethod
    def _slice_position(plot, slices):
        return tuple(float(axis[index-1]) for axis, index in zip(plot.native_positions_xyz, slices, strict=True))

    def select_slices(self, slices, *, inspected_xyz_mm=None):
        slices = tuple(slices)
        if inspected_xyz_mm is None:
            inspected_xyz_mm = self._slice_position(self.plot, slices)
        point_changed = inspected_xyz_mm != self.inspected_xyz_mm
        slices_changed = slices != self.slice_numbers_xyz
        if point_changed or slices_changed:
            self.inspected_xyz_mm = inspected_xyz_mm
            self.slice_numbers_xyz = slices
            self.update()
            if point_changed:
                self.point_selected.emit()
            if slices_changed:
                self.slices_selected.emit(slices)

    def _area(self, index):
        return QRectF(70 + index * 385, 112, 310, 255)

    def _grid_rect(self, index):
        plane = self.plot.planes[index]
        x_span = plane.x_mm[-1] - plane.x_mm[0]
        y_span = plane.y_mm[-1] - plane.y_mm[0]
        area = self._area(index)
        scale = min(area.width() / x_span, area.height() / y_span)
        width, height = x_span * scale, y_span * scale
        return QRectF(area.center().x() - width/2, area.center().y() - height/2, width, height)

    @staticmethod
    def _data_point(plane, grid, x_mm, y_mm):
        x0, x1 = plane.x_mm[[0, -1]]
        y0, y1 = plane.y_mm[[0, -1]]
        return QPointF(grid.left() + grid.width() * (x_mm - x0) / (x1 - x0),
                       grid.bottom() - grid.height() * (y_mm - y0) / (y1 - y0))

    def _nominal_rect(self, plane, grid):
        bounds = self.plot.nominal_bounds_xyz_mm
        left, right = bounds[plane.x_axis]
        bottom, top = bounds[plane.y_axis]
        return QRectF(self._data_point(plane, grid, left, top),
                      self._data_point(plane, grid, right, bottom))

    def _plot_transform(self):
        scale = min(self.width() / WIDTH, self.height() / HEIGHT)
        transform = QTransform()
        transform.translate((self.width() - scale * WIDTH) / 2, (self.height() - scale * HEIGHT) / 2)
        transform.scale(scale, scale)
        return transform

    def _select_at(self, axis, point):
        grid = self._grid_rect(axis)
        plane = self.plot.planes[axis]
        slices = list(self.slice_numbers_xyz)
        inspected = [0.] * 3
        slices[plane.cut_axis] = plane.slice_number
        inspected[plane.cut_axis] = plane.position_mm
        for in_plane_axis, coordinates, fraction in (
                (plane.x_axis, plane.x_mm, (point.x() - grid.left()) / grid.width()),
                (plane.y_axis, plane.y_mm, (grid.bottom() - point.y()) / grid.height())):
            mm = float(coordinates[0] + np.clip(fraction, 0, 1) * (coordinates[-1] - coordinates[0]))
            inspected[in_plane_axis] = mm
            native = self.plot.native_positions_xyz[in_plane_axis]
            slices[in_plane_axis] = int(np.argmin(np.abs(native - mm))) + 1
        self.select_slices(slices, inspected_xyz_mm=tuple(inspected))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            point = self._plot_transform().inverted()[0].map(event.position())
            for axis in range(3):
                if self._grid_rect(axis).contains(point):
                    self._drag_axis = axis
                    self._select_at(axis, point)
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_axis is not None and event.buttons() & Qt.LeftButton:
            self._select_at(self._drag_axis, self._plot_transform().inverted()[0].map(event.position()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_axis is not None and event.button() == Qt.LeftButton:
            self._select_at(self._drag_axis, self._plot_transform().inverted()[0].map(event.position()))
            self._drag_axis = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def set_outline(self, mask):
        self.outline = ([_contours(values, .5) for values in sample_outline(self.plot, mask)]
                        if mask is not None else None)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setTransform(self._plot_transform())
        self.draw_plot(painter, crosshairs=True)

    def draw_plot(self, painter, *, crosshairs=False):
        painter.fillRect(QRectF(0, 0, WIDTH, HEIGHT), Qt.white)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QColor("#16252a"))
        painter.setFont(QFont("Segoe UI", 19))
        painter.drawText(QRectF(0, 14, WIDTH, 36), Qt.AlignCenter, "Predicted FoV boundaries in lab coordinates")
        painter.setFont(QFont("Segoe UI", 12))
        subtitle = f"Native acquisition · RO {self.plot.readout} · PE1 {self.plot.pe1} · PE2 {self.plot.pe2}"
        if self.plot.b0_source is not None:
            subtitle += f" · B0 map from {self.plot.b0_source}"
        painter.drawText(QRectF(0, 52, WIDTH, 24), Qt.AlignCenter, subtitle)
        for index, plane in enumerate(self.plot.planes):
            self._draw_plane(painter, plane, index, crosshairs)
        self._draw_legend(painter)

    def _draw_plane(self, painter, plane, index, crosshairs):
        x0, x1 = plane.x_mm[[0, -1]]
        y0, y1 = plane.y_mm[[0, -1]]
        area = self._area(index)
        grid = self._grid_rect(index)
        width, height = grid.width(), grid.height()
        painter.save()
        painter.setClipRect(grid)
        rows, cols = plane.regions.shape
        dx, dy = width / (cols - 1), height / (rows - 1)
        raster_rect = grid.adjusted(-dx/2, -dy/2, dx/2, dy/2)
        if self.show_b0_shift:
            painter.drawImage(raster_rect, self.b0_rasters[index])
        elif self.only_model is None:
            painter.drawImage(raster_rect, self.rasters[index])
        if self.show_nominal_fov or self.show_b0_shift:
            _, color, style = NOMINAL_FOV
            if self.show_b0_shift:
                painter.setPen(QPen(QColor("white"), 4.0))
                painter.drawRect(self._nominal_rect(plane, grid))
            painter.setPen(QPen(QColor(color), 2.0, style))
            painter.drawRect(self._nominal_rect(plane, grid))
        for model in self._visible_curves():
            _, color, style = MODELS[model]
            _draw_curve(painter, grid, self.curves[index][model], plane.regions.shape, color, style,
                        width=3.2 if model == "b0" else 2.2,
                        halo=self.show_b0_shift and model == "b0")
        if self.show_outline and self.outline is not None:
            _draw_curve(painter, grid, self.outline[index], plane.regions.shape, "#37414a", Qt.DotLine)
        if crosshairs:
            coordinates = self.plot.native_positions_xyz
            x = coordinates[plane.x_axis][self.slice_numbers_xyz[plane.x_axis] - 1]
            y = coordinates[plane.y_axis][self.slice_numbers_xyz[plane.y_axis] - 1]
            point = self._data_point(plane, grid, x, y)
            x, y = point.x(), point.y()
            painter.setPen(QPen(QColor("#76889a"), 1.2, Qt.DashLine))
            painter.drawLine(QPointF(x, grid.top()), QPointF(x, grid.bottom()))
            painter.drawLine(QPointF(grid.left(), y), QPointF(grid.right(), y))
            selected = self.inspected_xyz_mm
            if abs(selected[plane.cut_axis] - plane.position_mm) < 1e-8:
                marker = self._data_point(plane, grid, selected[plane.x_axis], selected[plane.y_axis])
                painter.setPen(QPen(Qt.white, 1.6))
                painter.setBrush(QColor("#16252a"))
                painter.drawEllipse(marker, 4.2, 4.2)
        painter.restore()
        painter.setPen(QPen(QColor("#34434b"), 1.2))
        painter.drawRect(grid)
        painter.setFont(QFont("Segoe UI", 10))
        painter.drawText(QRectF(area.left()-10, area.top()-29, area.width()+20, 24), Qt.AlignCenter,
                         f"Slice {plane.slice_number} · Lab {AXES[plane.cut_axis]} = {plane.position_mm:+.1f} mm")
        for step in np.linspace(0, 1, 5):
            x = grid.left() + step * width
            y = grid.bottom() - step * height
            painter.drawLine(QPointF(x, grid.bottom()), QPointF(x, grid.bottom()+4))
            painter.drawLine(QPointF(grid.left()-4, y), QPointF(grid.left(), y))
            painter.drawText(QRectF(x-25, grid.bottom()+6, 50, 18), Qt.AlignCenter, f"{x0+step*(x1-x0):.0f}")
            painter.drawText(QRectF(grid.left()-46, y-9, 38, 18), Qt.AlignRight | Qt.AlignVCenter,
                             f"{y0+step*(y1-y0):.0f}")
        painter.drawText(QRectF(grid.left(), grid.bottom()+27, width, 19), Qt.AlignCenter,
                         f"Lab {AXES[plane.x_axis]} (mm)")
        painter.save()
        painter.translate(grid.left()-50, grid.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-height/2, -18, height, 18), Qt.AlignCenter,
                         f"Lab {AXES[plane.y_axis]} (mm)")
        painter.restore()

    def _visible_curves(self):
        models = (self.only_model,) if self.only_model else self.plot.models
        # Draw the B0-only curve over other curves where the models coincide.
        return tuple(model for model in ("gradient", "combined", "b0")
                     if model in models or (self.show_b0_shift and model == "b0"))

    def _draw_legend(self, painter):
        items = [MODELS[model] for model in self._visible_curves()]
        if self.show_nominal_fov or self.show_b0_shift:
            items.append(NOMINAL_FOV)
        if self.show_outline and self.outline is not None:
            items.append(("Registered outline", "#37414a", Qt.DotLine))
        painter.setFont(QFont("Segoe UI", 11))
        for index, (label, color, style) in enumerate(items):
            self._draw_legend_item(painter, 50 + index*222, 432, 222, label, color, style)
        if self.show_b0_shift:
            self._draw_b0_scale(painter)
        elif self.only_model is None:
            cause = "gradients" if self.plot.compared == "gradient" else "B0"
            shades = (f"FoV coverage lost due to {cause}",
                      f"FoV coverage gained due to {cause}", "Comparison unavailable")
            for index, (label, rgb) in enumerate(zip(shades, REGIONS[1:], strict=True)):
                color = QColor(*map(int, rgb))
                self._draw_legend_item(painter, 50 + index*365, 460, 365, label, color)

    @staticmethod
    def _draw_legend_item(painter, x, y, column_width, label, color, style=None):
        if style is None:
            painter.fillRect(QRectF(x, y-6, 28, 12), color)
        else:
            painter.setPen(QPen(QColor(color), 2.4, style))
            painter.drawLine(QPointF(x, y), QPointF(x+28, y))
        painter.setPen(QColor("#16252a"))
        painter.drawText(QRectF(x+35, y-12, column_width-39, 24), Qt.AlignVCenter, label)

    def _draw_b0_scale(self, painter):
        limit = self.b0_color_limit_mm
        bar = QRectF(282, 451, 515, 12)
        gradient = QLinearGradient(bar.topLeft(), bar.topRight())
        if limit:
            gradient.setColorAt(0., QColor(*B0_BLUE))
            gradient.setColorAt(1., QColor(*B0_RED))
        else:
            gradient.setColorAt(0., QColor("white"))
            gradient.setColorAt(1., QColor("white"))
        gradient.setColorAt(.5, QColor("white"))
        painter.fillRect(bar, gradient)
        painter.setPen(QPen(QColor("#626d77"), 1.0))
        painter.drawRect(bar)
        painter.setPen(QColor("#16252a"))
        painter.drawText(QRectF(50, 445, 225, 24), Qt.AlignVCenter,
                         f"B0 shift along lab {self.plot.readout[-1]} (mm)")
        values = [(bar.center().x(), "0")]
        if limit:
            clipped = limit < self.plot.b0_shift_limit_mm
            lower, upper = ("≤ ", "≥ ") if clipped else ("", "")
            values.extend(((bar.left(), f"{lower}−{limit:.3g}"), (bar.right(), f"{upper}+{limit:.3g}")))
        for x, value in values:
            painter.drawText(QRectF(x-45, bar.bottom()+3, 90, 20), Qt.AlignCenter, value)
        painter.fillRect(QRectF(864, 451, 28, 12), QColor(*B0_MISSING))
        painter.drawText(QRectF(900, 445, 250, 24), Qt.AlignVCenter, "B0 map unavailable")

    def save_png(self, path):
        image = QImage(WIDTH*2, HEIGHT*2, QImage.Format_RGB32)
        painter = QPainter(image)
        painter.scale(2, 2)
        self.draw_plot(painter)
        painter.end()
        if not image.save(str(path), "PNG"):
            raise OSError(f"Could not save {path.name}.")


class BoundaryDialog(QDialog):
    def __init__(self, parent, plot, update_slices, *, load_spds=None):
        super().__init__(parent)
        self.setWindowTitle("FoV boundaries")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        screen = parent.screen() if parent is not None else self.screen()
        available = screen.availableGeometry()
        width = min(960, available.width() - 48)
        self.resize(width, min(width * HEIGHT // WIDTH + 194, available.height() - 64))
        self.mask = None
        self.canvas = BoundaryCanvas(plot)
        self.canvas.slices_selected.connect(update_slices)
        layout = QVBoxLayout(self)
        filters = QHBoxLayout()
        filters.addWidget(QLabel("Show"))
        self.curve_filter = QComboBox()
        self.curve_filter.setAccessibleName("FoV boundary curves to display")
        self.curve_filter.setToolTip("The B0 shift overlay always shows the B0 and nominal FoV boundaries.")
        self.curve_filter.addItem("All boundaries")
        for model in plot.models:
            self.curve_filter.addItem(MODELS[model][0], model)
        self.curve_filter.currentIndexChanged.connect(self._filter_curves)
        filters.addWidget(self.curve_filter)
        self.nominal_fov = QCheckBox("Nominal FoV")
        self.nominal_fov.setToolTip("Show the encoded FoV with ideal gradients and zero B0 offset.")
        self.nominal_fov.toggled.connect(self._toggle_nominal_fov)
        filters.addWidget(self.nominal_fov)
        self.b0_shift = QCheckBox("B0 shift (mm)")
        self.b0_shift.setVisible(plot.b0_shift_limit_mm is not None)
        self.b0_shift.setToolTip("Color the shifts along the lab readout axis using one scale for all three cuts.")
        self.b0_shift.toggled.connect(self._toggle_b0_shift)
        filters.addWidget(self.b0_shift)
        filters.addStretch()
        layout.addLayout(filters)
        self.load_spds = QPushButton("Load original SPDS…")
        self.load_spds.setToolTip("Use the original SPDS MAT for this plot.")
        self.load_spds.setVisible(load_spds is not None)
        if load_spds is not None:
            self.load_spds.clicked.connect(load_spds)
        slices = QPushButton("Choose slices…")
        slices.clicked.connect(self._choose_slices)
        self.b0_range_control = QWidget()
        range_row = QHBoxLayout(self.b0_range_control)
        range_row.setContentsMargins(0, 0, 0, 0)
        range_row.addWidget(QLabel("Color range"))
        self.b0_range_slider = QSlider(Qt.Horizontal)
        self.b0_range_slider.setAccessibleName("B0 color range in millimetres")
        self.b0_range_slider.setToolTip("Narrow the shared range to increase contrast in all three cuts.")
        self.b0_range_slider.setRange(0, 1000)
        self.b0_range_slider.setPageStep(100)
        self.b0_range_slider.valueChanged.connect(self._change_b0_range)
        range_row.addWidget(self.b0_range_slider, 1)
        self.b0_range_value = QLabel()
        self.b0_range_value.setMinimumWidth(72)
        range_row.addWidget(self.b0_range_value)
        self.b0_range_auto = QPushButton("Auto")
        self.b0_range_auto.setToolTip("Reset to the automatic range for the current B0 map.")
        self.b0_range_auto.clicked.connect(self._reset_b0_range)
        range_row.addWidget(self.b0_range_auto)
        self._refresh_b0_range_controls()
        layout.addWidget(self.b0_range_control)
        plot_actions = QHBoxLayout()
        instructions = QLabel("Click or drag to inspect a point and move the linked cuts.")
        instructions.setWordWrap(True)
        plot_actions.addWidget(instructions, 1)
        plot_actions.addWidget(self.load_spds)
        plot_actions.addWidget(slices)
        layout.addLayout(plot_actions)
        layout.addWidget(self.canvas, 1)
        point_readout = QVBoxLayout()
        point_readout.setSpacing(3)
        point_header = QHBoxLayout()
        self.point_summary = QLabel()
        self.point_summary.setStyleSheet("font-weight: bold")
        self.point_summary.setAccessibleName("Point coverage diagnosis")
        self.point_coordinates = QLabel()
        self.point_coordinates.setAccessibleName("Selected lab coordinates")
        self.point_coordinates.setAlignment(Qt.AlignRight | Qt.AlignTop)
        self.point_coordinates.setToolTip("The dot marks the inspected point. The crosshairs snap to acquisition slices.")
        point_header.addWidget(self.point_summary, 1)
        point_header.addWidget(self.point_coordinates)
        point_readout.addLayout(point_header)
        self.point_models = QLabel()
        self.point_models.setAccessibleName("Point coverage by model")
        self.point_details = QLabel()
        self.point_details.setAccessibleName("Point field and Jacobian details")
        self.point_details.setToolTip("The estimated B0-only readout slope is separate from the gradient Jacobian.")
        for label in (self.point_summary, self.point_coordinates, self.point_models, self.point_details):
            label.setTextFormat(Qt.PlainText)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        for label in (self.point_summary, self.point_models, self.point_details):
            label.setWordWrap(True)
            label.setFixedHeight(2 * label.fontMetrics().lineSpacing())
            label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        point_readout.addWidget(self.point_models)
        point_readout.addWidget(self.point_details)
        layout.addLayout(point_readout)
        self.canvas.point_selected.connect(self._refresh_point_readout)
        self._refresh_point_readout()
        footer = QHBoxLayout()
        load = QPushButton("Load outline mask…")
        load.clicked.connect(self._load_outline)
        footer.addWidget(load)
        self.overlay = QCheckBox("Show outline")
        self.overlay.setEnabled(False)
        self.overlay.toggled.connect(self._toggle_outline)
        footer.addWidget(self.overlay)
        footer.addStretch()
        save = QPushButton("Save PNG…")
        save.clicked.connect(self._save)
        footer.addWidget(save)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        footer.addWidget(close)
        layout.addLayout(footer)

    def set_plot(self, plot):
        has_b0 = plot.b0_shift_limit_mm is not None
        if not has_b0:
            self.b0_shift.setChecked(False)
        self.b0_shift.setVisible(has_b0)
        if self.canvas.set_plot(plot):
            self._refresh_b0_range_controls()
        if plot.b0_source == "Original SPDS grid":
            self.load_spds.hide()
        if self.mask is not None:
            self.canvas.set_outline(self.mask)
        self._refresh_point_readout()

    def _refresh_point_readout(self):
        plot = self.canvas.plot
        point = plot.inspect_point(self.canvas.inspected_xyz_mm)
        summary = {
            "inside": "Inside the encoded FoV",
            "outside_nominal": "Outside the nominal FoV",
            "b0": "B0 limits coverage",
            "gradient": "Gradients limit coverage",
            "both_independent": "B0 and gradients each limit coverage",
            "both_required": "B0 and gradients together limit coverage",
            "recovered_by_b0": "B0 brings the point back inside the FoV",
            "unknown": "Coverage unknown",
        }
        self.point_summary.setText(summary[point.coverage_limit])
        coords = " · ".join(f"{axis} {value:+.2f}" for axis, value in zip(AXES, point.position_xyz_mm, strict=True))
        self.point_coordinates.setText(f"Lab {coords} mm")

        def status(inside):
            return {True: "Inside", False: "Outside", None: "Unknown"}[inside]

        states = [f"Nominal FoV  {status(point.nominal_inside)}"]
        for model, inside in (("b0", point.b0_inside), ("gradient", point.gradient_inside),
                              ("combined", point.combined_inside)):
            state = status(inside) if model in plot.models else "Not configured"
            states.append(f"{MODELS[model][0]}  {state}")
        self.point_models.setText("  ·  ".join(states))

        details = []
        if point.b0_map_missing:
            details.append("B0 map unavailable")
        elif point.b0_shift_mm is not None:
            details.append(f"B0 shift {point.b0_shift_mm:+.2f} mm along Lab {plot.readout[-1]}")
            slope = point.b0_readout_slope
            if slope is None:
                details.append("B0-only readout slope unavailable")
            else:
                suffix = " (nonpositive)" if slope <= 0 else ""
                details.append(f"Est. B0-only readout slope {slope:.3g}{suffix}")
        if point.gradient_map_missing:
            details.append("Gradient map unavailable")
        elif point.gradient_determinant is not None:
            suffix = " (nonpositive)" if point.gradient_jacobian_nonpositive else ""
            details.append(f"Gradient Jacobian {point.gradient_determinant:.3g}{suffix}")
        clearance_change = point.b0_clearance_change_mm
        if (point.gradient_inside is False and point.combined_inside is False
                and clearance_change is not None and abs(clearance_change) >= .005):
            details.append(f"B0 changes edge clearance by {clearance_change:+.2f} mm")
        self.point_details.setText("  ·  ".join(details))

    def _filter_curves(self):
        self.canvas.only_model = self.curve_filter.currentData()
        self.canvas.update()

    def _toggle_nominal_fov(self, show):
        self.canvas.show_nominal_fov = show
        self.canvas.update()

    def _toggle_b0_shift(self, show):
        self.canvas.set_b0_shift(show)
        with QSignalBlocker(self.nominal_fov):
            self.nominal_fov.setChecked(show or self.canvas.show_nominal_fov)
        self.nominal_fov.setEnabled(not show)
        self._refresh_b0_range_controls()

    def _b0_range_bounds(self):
        plot = self.canvas.plot
        return (plot.b0_shift_default_limit_mm or 0.) / 20, plot.b0_shift_limit_mm or 0.

    def _refresh_b0_range_controls(self):
        minimum, maximum = self._b0_range_bounds()
        if maximum > 0:
            limit = self.canvas.b0_color_limit_mm
            level = round(self.b0_range_slider.maximum() * (limit - minimum) / (maximum - minimum))
            with QSignalBlocker(self.b0_range_slider):
                self.b0_range_slider.setValue(level)
            self.b0_range_value.setText(f"±{limit:.3g} mm")
        self.b0_range_control.setVisible(self.canvas.show_b0_shift and maximum > 0)

    def _change_b0_range(self, level):
        minimum, maximum = self._b0_range_bounds()
        if maximum <= 0:
            return
        steps = self.b0_range_slider.maximum()
        limit = maximum if level == steps else minimum + (maximum - minimum) * level / steps
        self.canvas.set_b0_color_limit(limit)
        self.b0_range_value.setText(f"±{limit:.3g} mm")

    def _reset_b0_range(self):
        self.canvas.set_b0_color_limit(self.canvas.plot.b0_shift_default_limit_mm)
        self._refresh_b0_range_controls()

    def update_slices(self, slices):
        self.canvas.select_slices(slices)

    def _choose_slices(self):
        plot = self.canvas.plot
        chooser = QDialog(self)
        chooser.setWindowTitle("Choose FoV boundary slices")
        layout = QGridLayout(chooser)
        picks = []
        for axis, positions in enumerate(plot.native_positions_xyz):
            layout.addWidget(QLabel(f"Lab {AXES[axis]}"), axis, 0)
            spin = QSpinBox()
            spin.setRange(1, len(positions))
            spin.setValue(self.canvas.slice_numbers_xyz[axis])
            spin.setAccessibleName(f"Lab {AXES[axis]} slice")
            layout.addWidget(spin, axis, 1)
            picks.append(spin)
        actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        actions.accepted.connect(chooser.accept)
        actions.rejected.connect(chooser.reject)
        layout.addWidget(actions, 3, 0, 1, 2)
        if chooser.exec() == QDialog.Accepted:
            self.update_slices(tuple(spin.value() for spin in picks))

    def _load_outline(self):
        name, _ = QFileDialog.getOpenFileName(self, "Open a registered outline mask", "",
                                               "Registered mask (*.npz)")
        if not name:
            return
        plot = self.canvas.plot
        try:
            with np.load(name, allow_pickle=False) as archive:
                mask = archive["mask_zyx"]
                affine = archive["affine_xyz_to_world_mm"]
                frame = archive["world_frame"].item()
            if (mask.dtype != np.bool_ or mask.shape != plot.shape_zyx or affine.shape != (4, 4)
                    or not np.allclose(affine, plot.affine, rtol=0, atol=1e-6) or frame != plot.frame):
                raise ValueError("Choose a boolean outline mask registered to this acquisition grid.")
        except (OSError, KeyError, TypeError, ValueError) as error:
            QMessageBox.warning(self, "Could not load outline mask", str(error))
            return
        self.mask = mask.astype(float)
        self.canvas.set_outline(self.mask)
        self.overlay.setEnabled(True)
        self.overlay.setChecked(True)

    def _toggle_outline(self, show):
        self.canvas.show_outline = show
        self.canvas.update()

    def _save(self):
        name, _ = QFileDialog.getSaveFileName(self, "Save FoV boundary plot", "fov_boundaries.png",
                                               "PNG image (*.png)")
        if name:
            path = Path(name)
            try:
                self.canvas.save_png(path if path.suffix else path.with_suffix(".png"))
            except OSError as error:
                QMessageBox.warning(self, "Could not save plot", str(error))
