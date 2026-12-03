"""Native DE settings and compact QC views."""

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QSlider,
    QSpinBox, QVBoxLayout, QWidget,
)

from .denoising import DenoisingSettings, METHODS, NORMALIZATION


NORMALIZATION_HELP = {
    'auto': 'Chooses normalization for the current input.',
    'off': 'Denoise the image at its current scale.',
    'roi': 'Estimate noise from an automatically chosen low-signal patch at the image edge, pooled across slices.',
    'readouts': 'Use compatible noise readouts carried by the acquisition or the exported reconstruction.',
    'noise_profile_reference': 'Apply the fitted FFT readout profile and measured noise scale to the '
                               'current image on its native grid.',
}


class DenoisingDialog(QDialog):
    ConnectSNRAware = 2

    def __init__(self, parent, settings, bindings, readouts, automatic, *, noise_reference=False):
        super().__init__(parent)
        self.setWindowTitle("Denoising settings")
        self.settings = settings
        self.resize(410, 245 if noise_reference else 200)
        form = QFormLayout(self)
        self.method = QComboBox()
        form.addRow("Method", self.method)
        self.binding = QComboBox()
        form.addRow("Compute", self.binding)
        self.threads = QSpinBox()
        self.threads.setRange(1, 64)
        self.threads.setValue(settings.threads)
        self.threads.setToolTip("BM4D CPU thread count. Component noise SDs come from the background ROI.")
        form.addRow("CPU threads", self.threads)
        self.normalization = QComboBox()
        for name, help_text in NORMALIZATION_HELP.items():
            if name == 'readouts' and not readouts:
                continue
            if name == 'noise_profile_reference' and not noise_reference:
                continue
            title = NORMALIZATION[name]
            if name == 'auto':
                title = f"{title} · {NORMALIZATION[automatic]}"
                if automatic == 'roi':
                    help_text = (
                        "Linked noise measurements were detected. Automatic estimates noise "
                        "from the image background for this reconstruction method."
                    )
            self.normalization.addItem(title, name)
            self.normalization.setItemData(self.normalization.count() - 1, help_text, Qt.ToolTipRole)
        selected_mode = settings.normalization
        if selected_mode == 'noise_reference':
            selected_mode = 'noise_profile_reference' if noise_reference else 'auto'
        selection = self.normalization.findData(selected_mode)
        self.normalization.setCurrentIndex(selection if selection >= 0 else self.normalization.findData('off'))
        form.addRow("Normalization", self.normalization)
        if noise_reference:
            note = QLabel("Acquired noise is available for FFT profile and scale normalization.")
            note.setWordWrap(True)
            note.setObjectName("muted")
            form.addRow(note)
        self.edge_rolloff = QCheckBox("Correct noise edge roll-off")
        self.edge_rolloff.setChecked(settings.include_edge_rolloff)
        self.edge_rolloff.setToolTip(
            "Applies when normalization uses a fitted readout profile. "
            "Turn this on to apply the fitted edge taper. Both choices use all noise readouts."
        )
        form.addRow(self.edge_rolloff)
        self.normalization.currentIndexChanged.connect(self._show_normalization_help)
        self._show_normalization_help()
        buttons = QDialogButtonBox(QDialogButtonBox.Apply | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Apply).clicked.connect(self.apply)
        buttons.rejected.connect(self.reject)
        self.connect_snraware = buttons.addButton("Connect SNRAware…", QDialogButtonBox.ActionRole)
        self.connect_snraware.setObjectName("connectSNRAware")
        self.connect_snraware.setToolTip("Open Compute resources to set up SNRAware.")
        self.connect_snraware.clicked.connect(lambda: self.done(self.ConnectSNRAware))
        form.addRow(buttons)
        self.method.currentIndexChanged.connect(self.show_method)
        self.set_bindings(bindings)

    def set_bindings(self, bindings):
        """Refresh eligible tools while retaining the settings draft."""
        method = self.method.currentData() or self.settings.method
        self.bindings = bindings
        with QSignalBlocker(self.method):
            self.method.clear()
            for name, title in METHODS.items():
                if name == 'bm4d' or bindings.get(name):
                    self.method.addItem(title, name)
            self.method.setCurrentIndex(max(self.method.findData(method), 0))
        self.show_method()
        self.connect_snraware.setVisible(self.method.count() == 1)

    def _show_normalization_help(self):
        self.normalization.setToolTip(self.normalization.currentData(Qt.ToolTipRole))

    def show_method(self):
        method = self.method.currentData()
        local = method == 'bm4d'
        self.binding.clear()
        if local:
            self.binding.addItem("This computer")
        else:
            for binding in self.bindings[method]:
                model = binding.model_name
                self.binding.addItem(f"{model} · {binding.label}" if model else binding.label, binding)
            for index in range(self.binding.count()):
                if self.binding.itemData(index).binding['id'] == self.settings.binding_id:
                    self.binding.setCurrentIndex(index)
                    break
        self.binding.setEnabled(not local)
        self.threads.setEnabled(local)

    def apply(self):
        binding = self.binding.currentData()
        self.settings = DenoisingSettings(
            self.method.currentData(), self.normalization.currentData(),
            binding.binding['id'] if binding else None,
            binding.provenance()['configuration_sha256'] if binding else None,
            self.threads.value() if binding is None else 4,
            include_edge_rolloff=self.edge_rolloff.isChecked(),
        )
        self.accept()


def _number(value):
    return "—" if value is None else f"{value:.3g}"


CORRELATION_SERIES = (
    ('correlation', 'Combined', '#16746c'),
    ('real_correlation', 'Real', '#356ca1'),
    ('imaginary_correlation', 'Imaginary', '#8b538f'),
)


class SlicePlot(QWidget):
    def __init__(self, depth, select_slice):
        super().__init__()
        self.depth = depth
        self.select_slice = select_slice
        self.series = ()
        self.index = 0
        self.setMinimumSize(240, 112)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click a slice to inspect its residual.")

    def set_series(self, series):
        self.series = series
        self.update()

    def set_slice(self, index):
        self.index = index
        self.update()

    def _axes(self):
        return QRectF(self.rect()).adjusted(44, 9, -14, -24)

    def _x(self, axes, index):
        if self.depth == 1:
            return axes.center().x()
        return axes.left() + axes.width() * index / (self.depth - 1)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._axes().contains(event.position()):
            axes = self._axes()
            index = round((event.position().x() - axes.left()) / axes.width() * (self.depth - 1))
            self.select_slice(index)
            event.accept()
        else:
            super().mousePressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        axes = self._axes()
        painter.fillRect(axes, QColor("#eff4f1"))
        painter.setPen(QColor("#566568"))
        painter.drawLine(axes.bottomLeft(), axes.bottomRight())
        painter.drawText(QRectF(axes.left(), axes.bottom() + 4, 28, 18), Qt.AlignLeft, "1")
        if self.depth > 1:
            painter.drawText(QRectF(axes.right() - 28, axes.bottom() + 4, 28, 18),
                             Qt.AlignRight, str(self.depth))
        painter.drawText(QRectF(axes.left(), axes.bottom() + 4, axes.width(), 18), Qt.AlignHCenter, "Slice")

        valid = [value for _, values in self.series for value in values if value is not None]
        if not valid:
            painter.drawText(axes, Qt.AlignCenter, "No defined values")
            return
        low, high = min(0, min(valid)), max(0, max(valid))
        if high == low:
            high = 0.01
        span = high - low
        pad = min(.06 * span, .01)
        low, high = (low - pad if low < 0 else low), high + pad

        def point(index, value):
            return QPointF(self._x(axes, index), axes.bottom() - axes.height() * (value - low) / (high - low))

        for tick in (low, high):
            y = point(0, tick).y()
            painter.drawText(QRectF(0, y - 8, axes.left() - 5, 16),
                             Qt.AlignRight | Qt.AlignVCenter, _number(tick))
        if low < 0 < high:
            y = point(0, 0).y()
            painter.setPen(QPen(QColor("#9ca9a5"), 1, Qt.DotLine))
            painter.drawLine(QPointF(axes.left(), y), QPointF(axes.right(), y))

        x = self._x(axes, self.index)
        painter.setPen(QPen(QColor("#bd6822"), 1.3, Qt.DashLine))
        painter.drawLine(QPointF(x, axes.top()), QPointF(x, axes.bottom()))
        for color, values in self.series:
            painter.setPen(QPen(QColor(color), 1.4))
            painter.setBrush(QColor(color))
            previous = None
            for index, value in enumerate(values):
                if value is None:
                    previous = None
                    continue
                current = point(index, value)
                if previous is not None:
                    painter.drawLine(previous, current)
                painter.drawEllipse(current, 1.7, 1.7)
                previous = current
            value = values[self.index]
            if value is not None:
                painter.setPen(QPen(QColor("#fffdfa"), 1.1))
                painter.drawEllipse(point(self.index, value), 4, 4)


def residual_window(parent, output, canvas_type, index):
    window = QDialog(parent)
    window.setWindowTitle("Denoising QC")
    window.resize(820, 540)
    layout = QVBoxLayout(window)
    panels = QHBoxLayout()
    layout.addLayout(panels, 1)
    left, right = QVBoxLayout(), QVBoxLayout()
    panels.addLayout(left, 1)
    panels.addLayout(right, 1)

    left.addWidget(QLabel(f"Residual magnitude · DE input minus output · {output.pair.input_image.units}"))
    canvas = canvas_type(lambda item: False, lambda: None)
    canvas.setAcceptDrops(False)
    left.addWidget(canvas, 1)

    input_pixels = output.pair.input_image.data
    output_pixels = output.pair.output_image.data
    depth = len(input_pixels)
    slider = QSlider(Qt.Horizontal)
    slider.setAccessibleName("Denoising QC slice")
    slider.setRange(0, depth - 1)
    slider.setValue(min(index, depth - 1))

    right.addWidget(QLabel("Output–residual correlation"))
    correlation = SlicePlot(depth, slider.setValue)
    correlation.setObjectName("correlationPlot")
    right.addWidget(correlation, 1)
    legend = QLabel("&nbsp;&nbsp; ".join(
        f'<span style="color: {color}">● {title}</span>' for _, title, color in CORRELATION_SERIES
    ))
    right.addWidget(legend)
    right.addWidget(QLabel("Moran’s I · magnitude residual"))
    moran = SlicePlot(depth, slider.setValue)
    moran.setObjectName("moranPlot")
    right.addWidget(moran, 1)

    controls = QHBoxLayout()
    layout.addLayout(controls)
    slice_text = QLabel()
    controls.addWidget(slice_text)
    controls.addWidget(slider, 1)
    scope = QComboBox()
    scope.setToolTip("Choose the support used for the plots and metric table.")
    scope.addItem("Full image", 'full')
    if output.denoising_qc['acquired_support'] is not None:
        scope.addItem("Acquired-support metrics", 'acquired_support')
    controls.addWidget(scope)
    scope.setVisible(scope.count() > 1)

    grid = QGridLayout()
    layout.addLayout(grid)
    titles = {
        'correlation': "Output–residual correlation", 'real_correlation': "Real correlation",
        'imaginary_correlation': "Imaginary correlation", 'moran_i': "Moran’s I · magnitude",
    }
    for col, heading in enumerate(("Metric", "Slice", "Mean", "SD", "Valid slices")):
        grid.addWidget(QLabel(heading), 0, col)
    values = {}
    for row, (name, title) in enumerate(titles.items(), 1):
        grid.addWidget(QLabel(title), row, 0)
        values[name] = [QLabel() for _ in range(4)]
        for col, cell in enumerate(values[name], 1):
            grid.addWidget(cell, row, col)

    def update_table(metrics, index):
        for name, row in metrics.items():
            cells = (_number(row['per_slice'][index]), _number(row['mean']), _number(row['sd']),
                     f"{row['valid_slices']}/{row['total_slices']}")
            for widget, value in zip(values[name], cells):
                widget.setText(value)

    def update_slice(index):
        canvas.display(input_pixels[index] - output_pixels[index], logarithmic=False)
        slice_text.setText(f"Slice {index + 1} / {depth}")
        correlation.set_slice(index)
        moran.set_slice(index)
        update_table(output.denoising_qc[scope.currentData()], index)

    def update_scope():
        metrics = output.denoising_qc[scope.currentData()]
        correlation.set_series(tuple((color, metrics[name]['per_slice']) for name, _, color in CORRELATION_SERIES))
        moran.set_series((('#16746c', metrics['moran_i']['per_slice']),))
        update_table(metrics, slider.value())

    slider.valueChanged.connect(update_slice)
    scope.currentIndexChanged.connect(update_scope)
    update_scope()
    update_slice(slider.value())
    return window
