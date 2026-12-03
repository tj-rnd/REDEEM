"""Interactive Normalization QC for a completed desktop DE input."""

import json

from PySide6.QtCore import QIODevice, QPointF, QRectF, QSaveFile, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QHBoxLayout, QLabel, QMenu, QSlider, QToolButton, QVBoxLayout, QWidget,
)

from redeem import BackgroundROI, background_histograms, select_background_roi
from redeem.gui.normalization import canvas_roi

from .denoising import NORMALIZATION
from .denoising_dialog import _number
from .viewer_canvas import Canvas
from .viewer_display import ViewOrientation, viewer_limit
from .workspace import View


QC_VIEW = View("DE input")


class Plot(QWidget):
    def __init__(self, observed, reference, bounds, *, histogram=False):
        super().__init__()
        self.observed = observed
        self.reference = reference
        self.bounds = bounds
        self.histogram = histogram
        self.setMinimumSize(225, 108)

    def set_data(self, observed, reference, bounds):
        self.observed, self.reference, self.bounds = observed, reference, bounds
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect().adjusted(5, 5, -5, -20)
        painter.fillRect(rect, QColor("#eff4f1"))
        if not self.observed:
            return
        painter.setPen(QColor("#687b77"))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        height = max(max(self.observed), max(self.reference or [0]), 1e-12)
        dx = rect.width() / len(self.observed)
        for series, color in ((self.observed, '#18756b'), (self.reference, '#bd6822')):
            if not series:
                continue
            points = QPolygonF()
            for i, value in enumerate(series):
                px = rect.left() + (i + .5) * dx
                py = rect.bottom() - value / height * rect.height()
                if self.histogram and series is self.observed:
                    painter.fillRect(int(px - dx / 2), int(py), max(1, int(dx)),
                                     rect.bottom() - int(py), QColor(color))
                points.append(QPointF(px, py))
            if not self.histogram or series is self.reference:
                painter.setPen(QPen(QColor(color), 1.5))
                painter.drawPolyline(points)
        painter.setPen(QColor("#566568"))
        painter.drawText(rect.left(), self.height() - 3, str(self.bounds[0]))
        last = str(self.bounds[1])
        painter.drawText(rect.right() - painter.fontMetrics().horizontalAdvance(last),
                         self.height() - 3, last)



class RegionCanvas(Canvas):
    def __init__(self, on_draw):
        super().__init__(lambda _: False, lambda: None)
        self.setAcceptDrops(False)
        self.setFocusPolicy(Qt.NoFocus)
        self.on_draw = on_draw
        self.drawing = False
        self.start = self.end = None

    def draw_mode(self, enabled):
        self.drawing = enabled
        self.start = self.end = None
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)
        self.update()

    def mousePressEvent(self, event):
        if (self.drawing and event.button() == Qt.LeftButton
                and self.image_rect().contains(event.position().toPoint())):
            self.start = self.end = event.position()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.end = event.position()
            self.update()
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.start is None or event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        rect = self.image_rect()
        start, end = self.start, event.position()
        self.draw_mode(False)
        box = None
        if start != end:
            try:
                box = canvas_roi((start.x(), start.y()), (end.x(), end.y()),
                                 (rect.x(), rect.y(), rect.width(), rect.height(),
                                  self.raster.width(), self.raster.height()))
            except ValueError:
                pass
        self.on_draw(box)
        event.accept()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.start is not None:
            painter = QPainter(self)
            painter.setClipRect(self.image_rect())
            painter.setPen(QPen(QColor("#5cc3ae"), 2, Qt.DashLine))
            painter.drawRect(QRectF(self.start, self.end).normalized())


class NormalizationQCDialog(QDialog):
    def __init__(self, parent, output, state_path, start_index=None, *,
                 orientation=ViewOrientation(), readout_profile_future=None):
        super().__init__(parent)
        self.setWindowTitle("Normalization QC")
        self.resize(710, 510)
        self.image = output.pair.input_image
        self.image_limit = viewer_limit(self.image.data, QC_VIEW)
        self.qc = output.normalization_qc
        self.fft_reference = (self.qc['mode'] in ('noise_reference', 'noise_profile_reference')
                              and self.image.units == 'FFT-reference units')
        self.state_path = state_path
        source = output.provenance['source']
        if 'acquisition' in source:
            input_id = [source['acquisition'], source['dataset']]
        else:
            input_id = source.get('mrd_image') or source['pixels']
        geometry = self.image.geometry
        self.identity = {'source': input_id, 'shape': list(self.image.data.shape),
                         'geometry': [geometry.world_frame, geometry.affine_xyz_to_world_mm.tolist()]
                         if geometry else None}

        self.regions = {}
        self.cleared = set()
        self.volume_region = None
        background = self.qc['background']
        if background:
            region = self._decode_region(background['roi'])
            self.regions[region.slice_index] = region
        self.can_propose = min(self.image.data.shape[1:]) >= 16
        self.orientation = orientation
        self._image_key = None
        self._histogram_key = None
        self._histogram = None

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"{NORMALIZATION[self.qc['mode']]} · {self.image.units}"))
        columns = QHBoxLayout()
        layout.addLayout(columns, 1)
        left, right = QVBoxLayout(), QVBoxLayout()
        columns.addLayout(left, 1)
        columns.addLayout(right, 1)

        profile = self.qc['profile']
        reference = self.qc.get('acquired_noise_reference')
        if reference:
            details = QLabel(
                f"{reference['readouts']} noise readouts · {reference['acquired_fraction']:.1%} acquired k-space\n"
                f"Applied component noise SD · {_number(reference['sigma_image'])} input brightness units"
            )
            details.setWordWrap(True)
            left.addWidget(details)
        if profile:
            title = ("Noise readout profile · mean magnitude" if reference else
                     f"Noise readout profile · {profile['readouts']} readouts")
            left.addWidget(QLabel(title))
            edge_rolloff = profile.get('provenance', {}).get('include_edge_rolloff', True)
            left.addWidget(QLabel(f"Edge roll-off correction {'enabled' if edge_rolloff else 'disabled'}"))
            plot = Plot(profile['mean'], profile['fitted'], (0, len(profile['mean']) - 1))
            plot.setObjectName("appliedReadoutProfile")
            plot.setMaximumHeight(120)
            left.addWidget(plot)
            left.addWidget(QLabel("Teal  Measured mean     Orange  Profile used"))
        elif reference:
            self._add_reference_readout_profile(left, readout_profile_future)
        else:
            left.addWidget(QLabel("Noise readout profile unavailable"))

        self.canvas = RegionCanvas(self._drawn)
        left.addWidget(self.canvas, 1)
        slices = QHBoxLayout()
        left.addLayout(slices)
        self.slice_label = QLabel()
        slices.addWidget(self.slice_label)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("Normalization QC slice")
        depth = self.image.data.shape[0]
        self.slider.setRange(0, depth - 1)
        self.slider.setValue(start_index if start_index is not None else depth // 2)
        slices.addWidget(self.slider, 1)

        controls = QHBoxLayout()
        left.addLayout(controls)
        self.region_button = QToolButton()
        self.region_button.setText("Background region")
        self.region_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.region_button)
        self.region_button.setMenu(menu)
        self.automatic = menu.addAction("Automatic candidate", self._automatic)
        self.automatic.setEnabled(self.can_propose)
        self.manual = menu.addAction("Draw manually", self._manual)
        self.clear = menu.addAction("Clear region", self._clear)
        menu.addSeparator()
        self.save = menu.addAction("Save background regions", self._save)
        self.restore = menu.addAction("Use saved regions", self._restore)
        controls.addWidget(self.region_button)
        self.all_slices = QCheckBox("All slices")
        self.all_slices.setToolTip("Apply the same rectangle to every slice and pool their statistics.")
        controls.addWidget(self.all_slices)
        controls.addStretch(1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(22)
        left.addWidget(self.note)

        self.histograms = {}
        for component in ('real', 'imaginary', 'magnitude'):
            title = QLabel(component.capitalize())
            plot = Plot([], None, None, histogram=True)
            self.histograms[component] = (title, plot)
            right.addWidget(title)
            right.addWidget(plot, 1)
        self.reference = QLabel()
        self.reference.setWordWrap(True)
        right.addWidget(self.reference)

        self.slider.valueChanged.connect(self._change_slice)
        self.all_slices.toggled.connect(self._set_scope)
        self._render()
        self._restore(initial=True, keep_slice=start_index is not None)

    def _add_reference_readout_profile(self, layout, future):
        status = QLabel("Loading matched noise readouts…" if future is not None
                        else "Link the original acquisition to see the noise readout profile.")
        status.setWordWrap(True)
        status.setTextFormat(Qt.PlainText)
        layout.addWidget(status)
        if future is None:
            return

        plot = Plot([], None, None)
        plot.setObjectName("referenceReadoutProfile")
        plot.setMaximumHeight(120)
        plot.hide()
        layout.addWidget(plot)
        key = QLabel()
        key.setWordWrap(True)
        key.hide()
        layout.addWidget(key)

        timer = QTimer(self)
        timer.setInterval(100)

        def finish():
            if not future.done():
                return
            timer.stop()
            try:
                profile = future.result()
            except (OSError, ValueError) as error:
                status.setText(f"Noise readout profile unavailable. {error}")
                return

            status.setText("Noise readout profile · mean magnitude")
            mean, fitted = profile['mean'], profile['fitted']
            plot.set_data(mean, fitted, (0, len(mean) - 1))
            plot.show()
            key.setText("Teal  Measured mean     Orange  Diagnostic fit (QC only)"
                        if fitted is not None else f"Teal  Measured mean · {profile['fit_problem']}")
            key.show()

        timer.timeout.connect(finish)
        timer.start()
        finish()

    def _decode_region(self, record):
        region = BackgroundROI(record['slice_index'], tuple(record['xyxy']), record['origin'])
        z, y, x = self.image.data.shape
        if region.slice_index >= z or region.xyxy[2] > x or region.xyxy[3] > y:
            raise ValueError("Saved rectangle is outside this image.")
        return region

    def _slice_region(self, index):
        if self.can_propose and index not in self.regions and index not in self.cleared:
            self.regions[index] = select_background_roi(self.image, index)
        return self.regions.get(index)

    def set_orientation(self, orientation):
        if self.orientation != orientation:
            self.orientation = orientation
            self.canvas.draw_mode(False)
            self._render()

    def _change_slice(self):
        self.canvas.draw_mode(False)
        self._render()

    def _set_scope(self, pooled):
        self.canvas.draw_mode(False)
        if pooled and self.volume_region is None:
            self.volume_region = self._slice_region(self.slider.value())
        self._render()

    def _set_region(self, region):
        if self.all_slices.isChecked():
            self.volume_region = region
        else:
            index = self.slider.value()
            if region is None:
                self.regions.pop(index, None)
                self.cleared.add(index)
            else:
                self.regions[index] = region
                self.cleared.discard(index)
        self.canvas.draw_mode(False)
        self._render()

    def _automatic(self):
        self._set_region(select_background_roi(self.image, self.slider.value()))

    def _manual(self):
        self.canvas.draw_mode(True)
        self.note.setText("Drag a rectangle over the background.")

    def _drawn(self, box):
        if box is None:
            self.note.setText("Draw a rectangle over the image.")
        else:
            source_box = self.orientation.inverse().map_box(
                box, width=self.canvas.raster.width(), height=self.canvas.raster.height(),
            )
            self._set_region(BackgroundROI(self.slider.value(), source_box))

    def _clear(self):
        self._set_region(None)

    def _render(self):
        index = self.slider.value()
        pooled = self.all_slices.isChecked()
        region = self.volume_region if pooled else self._slice_region(index)
        self.slice_label.setText(f"Slice {index + 1} / {self.image.data.shape[0]}")
        _, height, width = self.image.data.shape
        self.canvas.roi = self.orientation.map_box(region.xyxy, width=width, height=height) if region else None
        image_key = (index, self.orientation)
        if image_key != self._image_key:
            self.canvas.display_preview(self.image.data[index], QC_VIEW, orientation=self.orientation,
                                        limit=self.image_limit)
            self._image_key = image_key
        else:
            self.canvas.update()

        key = (region, pooled)
        if key != self._histogram_key:
            self._histogram_key = key
            self._histogram = (
                background_histograms(self.image, region, pool_volume=pooled,
                                      include_unit_noise_reference=self.fft_reference and not self.qc['real_only'])
                if region else None
            )
            self._render_histograms()
        if region is None:
            self.note.setText("Choose a background region to see statistics.")
        elif self._histogram.status != 'available':
            self.note.setText(self._histogram.reason)
        else:
            self.note.setText("Automatic candidate" if region.origin == 'automatic_candidate' else "Manually drawn")

    def _render_histograms(self):
        values = self._histogram.values if self._histogram and self._histogram.status == 'available' else {}
        for component, (title, plot) in self.histograms.items():
            data = values.get('histograms', {}).get(component)
            name = component.capitalize()
            if data is None:
                title.setText(name)
                plot.set_data([], None, None)
            else:
                description = (f"{name} · real-only input" if component == 'imaginary' and self.qc['real_only']
                               else f"{name} · mean {_number(data['mean'])} · SD {_number(data['sd'])}")
                title.setText(description)
                reference = None if self.qc['real_only'] else data['expected_unit_noise_counts']
                bounds = (_number(data['edges'][0]), _number(data['edges'][-1]))
                plot.set_data(data['counts'], reference, bounds)
        show_reference = any(plot.reference is not None for _, plot in self.histograms.values())
        legend = ("Orange  Ideal unit noise on the FFT-reference scale" if self.fft_reference
                  else "Orange  Unit-noise reference")
        self.reference.setText(legend if show_reference else "")

    def _save(self):
        record = {
            'schema': 1, 'input': self.identity, 'slice': self.slider.value(),
            'all_slices': self.all_slices.isChecked(), 'cleared': sorted(self.cleared),
            'regions': [roi.record() for roi in self.regions.values()],
            'volume_region': self.volume_region.record() if self.volume_region else None,
        }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            target = QSaveFile(str(self.state_path))
            if not target.open(QIODevice.WriteOnly):
                raise OSError(target.errorString())
            payload = json.dumps(record, indent=2, allow_nan=False).encode('utf-8')
            if target.write(payload) != len(payload):
                target.cancelWriting()
                raise OSError(target.errorString())
            if not target.commit():
                raise OSError(target.errorString())
            self.note.setText("Background regions saved.")
        except OSError as error:
            self.note.setText(f"Could not save background regions. {error}")

    def _restore(self, *, initial=False, keep_slice=False):
        try:
            record = json.loads(self.state_path.read_text(encoding='utf-8'))
            if record['schema'] != 1:
                raise ValueError("Unsupported background-region setup.")
            if record['input'] != self.identity:
                if not initial:
                    self.note.setText("The saved regions belong to a different input.")
                return
            depth = self.image.data.shape[0]
            selected = record['slice']
            pooled = record['all_slices']
            cleared = record['cleared']
            regions = [self._decode_region(value) for value in record['regions']]
            volume = self._decode_region(record['volume_region']) if record['volume_region'] else None
            if (type(pooled) is not bool or type(selected) is not int or not 0 <= selected < depth
                    or any(type(index) is not int or not 0 <= index < depth for index in cleared)
                    or len({region.slice_index for region in regions}) != len(regions)):
                raise ValueError("Invalid background-region setup.")
        except FileNotFoundError:
            if not initial:
                self.note.setText("No background regions saved yet.")
            return
        except (OSError, ValueError, KeyError, TypeError):
            self.note.setText("Could not read the saved background regions.")
            return

        self.regions = {region.slice_index: region for region in regions}
        self.cleared = set(cleared)
        self.volume_region = volume
        self.all_slices.blockSignals(True)
        self.all_slices.setChecked(pooled)
        self.all_slices.blockSignals(False)
        if not keep_slice:
            self.slider.blockSignals(True)
            self.slider.setValue(selected)
            self.slider.blockSignals(False)
        self.canvas.draw_mode(False)
        self._render()
        if not initial:
            self.note.setText("Saved background regions loaded.")
