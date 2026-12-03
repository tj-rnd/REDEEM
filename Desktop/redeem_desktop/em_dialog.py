"""Quality-control panels for B0 and gradient distortion correction."""

import numpy as np
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout,
)

from redeem.em import map_gradient_coordinates

from .gradient_em import B0_GAP_POLICY, gradient_channels
from .workspace import View
from .product_session import SNR_CORRECTION_AMPLITUDE
from .viewer_canvas import Canvas
from .viewer_display import ViewOrientation, viewer_limit


class EMQCDialog(QDialog):
    def __init__(self, parent, original, output, index, *, exploratory=False, orientation=ViewOrientation()):
        super().__init__(parent)
        self.original = original
        self.output = output
        self.orientation = orientation
        self.input_limit = viewer_limit(original.data, View("EM input"))
        self.corrected_limit = viewer_limit(output.corrected, View("Corrected"))
        self.setWindowTitle("Distortion correction QC")
        self.resize(870, 475)
        layout = QVBoxLayout(self)
        dwell = output.qc['validation']['effective_dwell_s']
        spacing = output.qc['validation']['image_spacing_xyz_mm'][0]
        _, height, width = output.corrected.shape
        self.hz_to_mm = dwell * spacing * width
        offsets = np.abs(output.field_hz[output.valid])
        peak_z, peak_y, peak_x = np.unravel_index(np.nanargmax(np.abs(output.field_hz)), output.field_hz.shape)
        self.peak_slice = peak_z
        self.peak_box = (max(0, peak_x - 2), max(0, peak_y - 2),
                         min(width, peak_x + 3), min(height, peak_y + 3))
        peak_hz = output.field_hz[peak_z, peak_y, peak_x]
        peak_mm = abs(peak_hz) * self.hz_to_mm
        coverage = output.qc['coverage']
        p95 = np.percentile(offsets, 95) * self.hz_to_mm
        band_edge = .5 / dwell
        outside = np.count_nonzero(offsets > band_edge)
        method = "Exploratory B0 correction" if exploratory else "B0 correction preview"
        layout.addWidget(QLabel(f"{method} · field coverage {coverage:.1%} · "
                                f"Volume 95th percentile modeled shift {p95:.3g} mm"))
        peak_row = QHBoxLayout()
        layout.addLayout(peak_row)
        peak_row.addWidget(QLabel(f"Maximum modeled shift {peak_mm:.3g} mm · "
                                  f"slice {peak_z + 1} · offset {peak_hz / 1000:.3g} kHz"))
        peak_row.addStretch(1)
        show_peak = QPushButton("Show maximum")
        show_peak.setObjectName("showMaximumShift")
        peak_row.addWidget(show_peak)
        if outside:
            noun = "voxel exceeds" if outside == 1 else "voxels exceed"
            layout.addWidget(QLabel(f"{outside:,} covered {noun} the modeled readout band (±{band_edge / 1000:.3g} kHz)."))
        panels = QHBoxLayout()
        layout.addLayout(panels, 1)
        self.canvases = []
        input_title = "Input image"
        if original.units == SNR_CORRECTION_AMPLITUDE:
            input_title += " · SNR scale retained"
        for title in (input_title, "Corrected image", "Registered B0 map · Hz"):
            column = QVBoxLayout()
            panels.addLayout(column, 1)
            column.addWidget(QLabel(title))
            canvas = Canvas(lambda _: False, lambda: None)
            canvas.setAcceptDrops(False)
            canvas.setFocusPolicy(Qt.NoFocus)
            column.addWidget(canvas, 1)
            self.canvases.append(canvas)

        slices = QHBoxLayout()
        layout.addLayout(slices)
        self.position = QLabel()
        slices.addWidget(self.position)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("Distortion correction QC slice")
        self.slider.setRange(0, len(output.corrected) - 1)
        self.slider.setValue(index)
        show_peak.clicked.connect(lambda: self.slider.setValue(peak_z))
        slices.addWidget(self.slider, 1)
        layout.addWidget(QLabel("Blue  Negative offset    Red  Positive offset    Slate  Outside valid field coverage"))
        self.slider.valueChanged.connect(self._show_slice)
        self._show_slice(self.slider.value())

    @Slot(object)
    def set_orientation(self, orientation):
        if self.orientation != orientation:
            self.orientation = orientation
            self._show_slice(self.slider.value())

    def _show_slice(self, index):
        output = self.output
        _, height, width = output.corrected.shape
        input_canvas, corrected_canvas, field_canvas = self.canvases
        input_canvas.display(self.orientation.apply(self.original.data[index]), logarithmic=False,
                             limit=self.input_limit)
        corrected_canvas.display(self.orientation.apply(output.corrected[index]), logarithmic=False,
                                 limit=self.corrected_limit)
        field_canvas.roi = (
            self.orientation.map_box(self.peak_box, width=width, height=height)
            if index == self.peak_slice else None
        )
        field_canvas.display(self.orientation.apply(output.field_hz[index]), logarithmic=False, signed=True)
        note = (f"Slice {index + 1} / {len(output.corrected)} · "
                f"coverage {output.qc['coverage_by_slice'][index]:.1%}")
        valid = output.valid[index]
        if valid.any():
            slice_p95 = np.percentile(np.abs(output.field_hz[index][valid]), 95) * self.hz_to_mm
            note += f" · 95th percentile shift {slice_p95:.3g} mm"
        self.position.setText(note)


GRADIENT_DIAGNOSTICS = {
    "prior_invalid": ("Input support gaps", "The gradient step needs image samples that are unavailable."),
    "map_missing": ("Gradient map gaps", "At least one enabled gradient map has no valid interpolation cell here."),
    "nonpositive_jacobian": ("Folded or collapsed geometry", "The local volume factor is zero or negative here."),
    "outside_fov": ("Outside encoded FoV", "The mapped coordinate falls outside the acquired Fourier field of view."),
    "jacobian_floor": ("Jacobian floor applied", "These accepted voxels use the minimum intensity weight of {floor:g}."),
}


def sample_gradient_shift(plane_shape, index, affine, channel):
    """Return one coil's signed scanner-axis displacement on a native image slice, in mm."""
    y, x = np.indices(plane_shape, dtype=float)
    indices = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, index)))
    scanner = indices @ affine[:3, :3].T + affine[:3, 3]
    encoded, _, supported = map_gradient_coordinates(scanner, (channel,))
    axis = channel.scanner_axis
    shift = encoded[:, axis] - scanner[:, axis]
    return np.where(supported, shift, np.nan).reshape(plane_shape)


class GradientQCDialog(QDialog):
    def __init__(self, parent, original, output, index, *, setup, orientation=ViewOrientation()):
        super().__init__(parent)
        self.setWindowTitle("Gradient correction QC")
        self.resize(940, 550)
        self.original, self.output, self.orientation = original, output, orientation
        self.input_limit = viewer_limit(original.data, View("EM input"))
        self.corrected_limit = viewer_limit(output.corrected, View("Corrected"))
        self.b0_limit = (viewer_limit(output.b0_corrected, View("Corrected"))
                         if output.b0_corrected is not None else None)
        self.gradient_settings = setup.gradient
        self.affine = np.asarray(setup.details["affine_xyz_to_world_mm"], dtype=float)
        self.profiles = {f"g{'xyz'[channel.axis]}_shift": channel for channel in setup.gradient.channels}
        self.sample_channels = {}
        self.shift_slices = {}
        self.diagnostics = dict(GRADIENT_DIAGNOSTICS)
        self.volume_counts = {key: int(output.masks[key].sum()) for key in self.diagnostics}
        layout = QVBoxLayout(self)
        gradient = output.qc["gradient"]
        self.jacobian_floor = gradient["jacobian_floor"]
        stage = output.qc["method"]
        self.zero_offset = output.qc["request"].get("b0_gap_policy") == B0_GAP_POLICY
        if output.b0_valid is not None:
            stage += f" · B0 map coverage {output.b0_valid.mean():.1%}"
        summary = QLabel(f"{stage} · Final coverage {output.valid.mean():.1%}")
        summary.setWordWrap(True)
        layout.addWidget(summary)
        sampling = output.qc["request"].get("acquisition_sampling")
        if sampling is not None and not sampling["fully_sampled"]:
            measured = sampling["measured_readouts"]
            total = sampling["total_readouts"]
            support = "inferred measured readouts" if sampling["source"].startswith("inferred") else "measured readouts"
            sampling_note = QLabel(f"Undersampled acquisition · {measured:,} / {total:,} {support} "
                                   f"({measured / total:.1%}) · Using the complex reconstruction")
            sampling_note.setWordWrap(True)
            layout.addWidget(sampling_note)
        if output.b0_valid is not None:
            description = ("The B0 step uses zero offset here and keeps the input image values."
                           if self.zero_offset else "The B0 field has no supported values here.")
            self.diagnostics = {"b0_missing": ("B0 map gaps", description), **self.diagnostics}
            self.volume_counts["b0_missing"] = output.b0_valid.size - np.count_nonzero(output.b0_valid)
        if self.zero_offset and not output.b0_valid.all():
            assumption = QLabel("B0 map gaps use zero off-resonance. Gradient correction uses the full image.")
            assumption.setWordWrap(True)
            layout.addWidget(assumption)
        if not output.qc["coverage"]:
            detail = "No voxels passed correction. The counts below show the rejection reasons."
            if output.b0_valid is not None and gradient["prior_invalid_count"]:
                detail = ("The gradient step needs values from the B0-corrected image. Gaps in B0 coverage "
                          "invalidate every gradient evaluation that passed the geometry checks. "
                          "The B0 stage is shown below.")
            message = QLabel(detail)
            message.setWordWrap(True)
            layout.addWidget(message)

        panels = QHBoxLayout()
        self.canvases = []
        headings = []
        for title in ("Input image", "B0 stage", "Corrected image", "Gradient QC view"):
            if title == "B0 stage" and output.b0_corrected is None:
                continue
            box = QVBoxLayout()
            if title == "Gradient QC view":
                self.metric_selector = QComboBox()
                self.metric_selector.setAccessibleName("Correction QC map or diagnostic")
                self.metric_selector.setToolTip("Field maps appear first. Diagnostics follow the separator.")
                self.metric_selector.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                self.metric_selector.setMinimumContentsLength(16)
                if output.field_hz is not None:
                    self.metric_selector.addItem("B0 field (Hz)", "field_hz")
                for key, profile in self.profiles.items():
                    self.metric_selector.addItem(f"G{'xyz'[profile.axis]} shift (mm)", key)
                self.metric_selector.insertSeparator(self.metric_selector.count())
                self.metric_selector.addItem("Jacobian (volume factor)", "determinant")
                for key, (label, _) in self.diagnostics.items():
                    self.metric_selector.addItem(label, key)
                box.addWidget(self.metric_selector)
            else:
                heading = QLabel(title)
                headings.append(heading)
                box.addWidget(heading)
            canvas = Canvas(lambda _: False, lambda: None)
            canvas.setAcceptDrops(False)
            canvas.setFocusPolicy(Qt.NoFocus)
            self.canvases.append(canvas)
            box.addWidget(canvas, 1)
            panels.addLayout(box, 1)
        for heading in headings:
            heading.setFixedHeight(self.metric_selector.sizeHint().height())
        layout.addLayout(panels, 1)
        self.metric_description = QLabel()
        self.metric_status = QLabel()
        for label in (self.metric_description, self.metric_status):
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
            layout.addWidget(label)
        self.metric_selector.currentIndexChanged.connect(self._refresh_metric)
        row = QHBoxLayout()
        self.position = QLabel()
        row.addWidget(self.position)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("Distortion correction QC slice")
        self.slider.setRange(0, output.corrected.shape[0] - 1)
        self.slider.setValue(index)
        self.slider.valueChanged.connect(self._refresh_slice)
        row.addWidget(self.slider, 1)
        self.overlay = QCheckBox("Mark outside FoV on corrected image")
        self.overlay.setToolTip("Highlight pixels outside the encoded FoV in magenta on the corrected image.")
        self.overlay.toggled.connect(self._refresh_slice)
        row.addWidget(self.overlay)
        layout.addLayout(row)
        self._refresh_slice()

    @Slot(object)
    def set_orientation(self, orientation):
        self.orientation = orientation
        self._refresh_slice()

    def _refresh_slice(self):
        index = self.slider.value()
        output = self.output
        self.position.setText(f"Slice {index + 1} / {len(output.corrected)} · "
                              f"final coverage {output.valid[index].mean():.1%}")
        self.canvases[0].display(self.orientation.apply(self.original.data[index]), logarithmic=False,
                                 limit=self.input_limit)
        if output.b0_corrected is not None:
            self.canvases[1].display(self.orientation.apply(output.b0_corrected[index]), logarithmic=False,
                                     limit=self.b0_limit)
        mask = output.masks["outside_fov"][index] if self.overlay.isChecked() else None
        self.canvases[-2].display_preview(output.corrected[index], View("Corrected", index),
                                         orientation=self.orientation, highlight=mask,
                                         limit=self.corrected_limit)
        self._refresh_metric()

    def _refresh_metric(self):
        key = self.metric_selector.currentData()
        index = self.slider.value()
        output = self.output
        if key is None:
            return
        if key in self.diagnostics:
            label, description = self.diagnostics[key]
            mask = ~output.b0_valid[index] if key == "b0_missing" else output.masks[key][index]
            detail = description.format(floor=self.jacobian_floor)
            self.metric_description.setText(f"{label} · {detail}")
            count = np.count_nonzero(mask)
            note = f"{count:,} voxels flagged on this slice" if count else "No voxels flagged on this slice"
            legend = " · Magenta marks flagged voxels." if count else "."
            self.metric_status.setText(f"{note} · {self.volume_counts[key]:,} in the volume{legend}")
            self.canvases[-1].display_preview(self.original.data[index], View("Input image", index),
                                             orientation=self.orientation, highlight=mask if count else None,
                                             limit=self.input_limit)
            return
        if key == "field_hz":
            self.metric_description.setText("B0 field · Measured off-resonance on the scan grid.")
            self._display_signed(output.field_hz[index], center=0, units="Hz")
        elif key == "determinant":
            self.metric_description.setText("Jacobian · Local volume factor from all enabled gradients. "
                                            "A value of 1 means unchanged volume.")
            plane = np.where(output.masks["map_missing"][index], np.nan, output.determinant[index])
            self._display_signed(plane, center=1)
        else:
            profile = self.profiles[key]
            axis = "XYZ"[profile.axis]
            center = ", ".join(f"{v:g}" for v in profile.center_xyz_mm)
            self.metric_description.setText(
                f"G{axis.lower()} shift · Along scanner {axis} · {profile.source_name} · "
                f"gain {profile.gain:g} · scanner center ({center}) mm",
            )
            cached = self.shift_slices.get(key)
            if cached is None or cached[0] != index:
                if not self.sample_channels:
                    self.sample_channels = {channel.scanner_axis: channel
                                            for channel in gradient_channels(self.gradient_settings)}
                channel = self.sample_channels[profile.axis]
                shift = sample_gradient_shift(output.corrected.shape[1:], index, self.affine, channel)
                cached = self.shift_slices[key] = (index, shift)
            self._display_signed(cached[1], center=0, units="mm")

    def _display_signed(self, plane, *, center, units=""):
        canvas = self.canvases[-1]
        delta = plane - center
        finite = np.isfinite(delta)
        if not finite.any():
            canvas.empty_text = "No supported values on this slice"
            canvas.display(None, logarithmic=False)
            self.metric_status.setText("This map has no usable values on the selected slice.")
            return
        limit = float(np.max(np.abs(delta[finite])))
        canvas.display(self.orientation.apply(delta), logarithmic=False, signed=True, limit=limit or 1.)
        if limit:
            scale_title = f"Slice color scale ({units})" if units else "Slice color scale"
            self.metric_status.setText(f"{scale_title} · Blue {center - limit:.3g} · "
                                       f"White {center:g} · Red {center + limit:.3g} · Slate unavailable")
        else:
            value = f"{center:g} {units}" if units else f"{center:g}"
            self.metric_status.setText(f"All supported values are {value} · Slate unavailable")
