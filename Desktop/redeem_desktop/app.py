"""Native Qt front panel for the first end-user REDEEM workflow."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from queue import SimpleQueue
import shutil

from PySide6.QtCore import QMimeData, QPointF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QDrag, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QFileDialog,
    QFrame, QGridLayout, QHBoxLayout, QInputDialog,
    QLabel, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QStyle, QVBoxLayout, QWidget,
)

from redeem import ImageGeometry
from redeem.io.mrd_source import mrd1_datasets, mrd_format
from redeem.reconstruction.fft import has_nonstandard_mrd2_lattice

from .appearance import ACQUISITION_FILTER, HDF5_SETUP_FILTER, ISMRMRD_FILTER, STYLE
from .denoising import (
    METHODS as DE_METHODS, NORMALIZATION, DenoisingSettings, automatic_normalization,
    can_use_noise_reference, can_use_readouts, denoising_bindings, resolve_normalization, run_denoising,
)
from .image_export import export_image
from .image_source import ImageSource, QuantitativeImage, image_choices, open_image
from .em import EMState, correct_em, em_image, em_input_identity
from .em_hdf5 import HDF5Setup, load_hdf5_setup
from .gradient_em import B0_GAP_POLICY, GradientEMOutput, correct_gradient_em
from .product_session import (
    correction_image, correction_units, denoising_image, load_product_session, saved_correction_image,
    save_product_session, volume_for,
)
from .reconstruction_dialog import ReconstructionDialog
from .viewer_canvas import Canvas, MIME_TYPE
from .viewer_controls import DisplayMenu, OrientationMenu, load_viewer_orientation, save_viewer_orientation
from .viewer_slice_grid import SliceGridDialog
from .viewer_display import COMPONENTS, transformed_volume, viewer_limit
from .workspace import (
    ReconstructionSettings, RetainedEMImage, View, Workspace, bart_bindings, configure, discard_result,
    open_acquisition, reconstruct,
)


KSPACE_LABEL = "k-space"
IMAGE_EXPORTS = {"Image": ("RE", "reconstructed.h5"), "Denoised": ("DE", "denoised.h5"),
                 "Corrected": ("EM", "corrected.h5")}
IMAGE_FILTER = "Supported images (*.h5 *.hdf5 *.mrd);;" + ISMRMRD_FILTER + ";;MRD streams (*.mrd)"
VIEWER_TILE_WIDTH = 250
VIEWER_MAX_COLUMNS = 4
VOLUME_WINDOW_VIEWS = {"Image", "DE input", "Denoised", "EM input", "Corrected"}


def _acquisition_choices(path):
    kind = mrd_format(path)
    if kind == "MRD2":
        from redeem.io import mrd2_acquisition_sets

        sets = mrd2_acquisition_sets(path)
        return kind, [(f"Set {index}", f"set:{index}") for index in sets] or [("Acquisition", None)]
    if kind == "MRD1":
        from .image_export import portable_mrd2_groups

        groups = portable_mrd2_groups(path) or mrd1_datasets(path)
        return kind, [(name, name) for name in groups]
    raise ValueError("Choose ISMRMRD HDF5 (.h5 or .hdf5) or an MRD2 binary stream (.mrd).")


def label(text: str, style: str = "") -> QLabel:
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(style)
    return widget


def button(text, action, *, help_text="") -> QPushButton:
    widget = QPushButton(text)
    widget.clicked.connect(lambda checked=False: action())
    widget.setToolTip(help_text)
    return widget


class ObjectButton(QPushButton):
    """A workflow terminal can be clicked or dragged onto a viewer slot."""

    def __init__(self, text, object_name, action, help_text, drop_image=None, accepted_sources=("Image",)):
        super().__init__(text)
        self.object_name = object_name
        self.drag_ready = False
        self.clicked.connect(action)
        self.setToolTip(help_text)
        self.start = None
        self.drop_image = drop_image
        self.accepted_sources = accepted_sources
        self.setAcceptDrops(drop_image is not None)

    def dragEnterEvent(self, event):
        name = bytes(event.mimeData().data(MIME_TYPE)).decode("ascii", errors="replace")
        if self.drop_image and name in self.accepted_sources:
            event.acceptProposedAction()

    def dropEvent(self, event):
        name = bytes(event.mimeData().data(MIME_TYPE)).decode("ascii", errors="replace")
        if self.drop_image and name in self.accepted_sources and self.drop_image(name):
            event.acceptProposedAction()

    def mousePressEvent(self, event):
        self.start = event.position().toPoint() if event.button() == Qt.LeftButton else None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if not self.drag_ready or self.start is None or not (event.buttons() & Qt.LeftButton):
            return
        if (event.position().toPoint() - self.start).manhattanLength() < QApplication.startDragDistance():
            return
        self.start = None
        self.setDown(False)
        mime = QMimeData()
        mime.setData(MIME_TYPE, self.object_name.encode("ascii"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)


class FlowArrow(QWidget):
    """Connection with a hollow or filled circle for the associated port."""

    def __init__(self, *, output=False):
        super().__init__()
        self.output = output
        self.filled = False
        self.label = None
        self.setFixedWidth(18)

    def attach_label(self, label):
        self.label = label
        font = label.font()
        font.setBold(True)
        label.setFont(font)
        label.setMinimumWidth(label.sizeHint().width())
        font.setBold(self.filled)
        label.setFont(font)

    def set_filled(self, filled: bool):
        if self.filled != filled:
            self.filled = filled
            if self.label is not None:
                font = self.label.font()
                font.setBold(filled)
                self.label.setFont(font)
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor("#0f766e" if self.filled else "#83948d")
        painter.setPen(QPen(color, 1.4))
        y = self.height() // 2
        dot = self.width() - 5 if self.output else 5
        start = 0 if self.output else dot + 4
        tip = dot - 5 if self.output else self.width() - 1
        painter.drawLine(start, y, tip, y)
        painter.drawLine(tip - 4, y - 3, tip, y)
        painter.drawLine(tip - 4, y + 3, tip, y)
        if self.filled:
            painter.setBrush(color)
        painter.drawEllipse(QPointF(dot, y), 3.7, 3.7)


class ViewerDropTarget(QLabel):
    def __init__(self, add_view):
        super().__init__("+ Drop a view")
        self.add_view = add_view
        self.setObjectName("viewerDrop")
        self.setAlignment(Qt.AlignCenter)
        self.setFixedSize(134, 28)
        self.setAcceptDrops(True)
        self.setAccessibleName("Add a Viewer tile")
        self.setToolTip("Drop a workflow object here to add a tile or a second view of the same object.")

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat(MIME_TYPE):
            event.acceptProposedAction()

    def dropEvent(self, event):
        name = bytes(event.mimeData().data(MIME_TYPE)).decode("ascii", errors="replace")
        if self.add_view(name, add_copy=True):
            event.acceptProposedAction()


class TileTitle(QLabel):
    def paintEvent(self, event):
        painter = QPainter(self)
        rect = self.contentsRect()
        painter.setPen(self.palette().windowText().color())
        text = self.fontMetrics().elidedText(self.text(), Qt.ElideRight, rect.width())
        painter.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter, text)


class ViewerTile(QFrame):
    def __init__(self, index, drop, clear, slice_changed, link_changed, enlarge, display_changed, open_slices):
        super().__init__()
        self.open_slices = lambda parent: open_slices(index, parent)
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(7, 7, 7, 7)
        layout.setSpacing(5)
        header = QHBoxLayout()
        self.title = TileTitle()
        self.title.setObjectName("section")
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        header.addWidget(self.title, 1)
        self.expand = button("Enlarge", lambda: enlarge(index), help_text="Open a larger view of this tile.")
        header.addWidget(self.expand)
        self.remove = button("×", lambda: clear(index), help_text="Remove this tile from the Viewer.")
        self.remove.setObjectName("removeTile")
        self.remove.setFixedWidth(28)
        self.remove.setFixedHeight(self.expand.sizeHint().height())
        header.addWidget(self.remove)
        layout.addLayout(header)
        self.canvas = Canvas(drop, lambda: clear(index), open_slices=self.open_slices)
        self.canvas.setMinimumHeight(170)
        layout.addWidget(self.canvas, 1)
        controls = QHBoxLayout()
        self.link = QCheckBox("Link")
        self.link.setToolTip("Move with other checked tiles on the same source grid.")
        self.link.toggled.connect(lambda linked: link_changed(index, linked))
        controls.addWidget(self.link)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setToolTip("Choose the displayed slice.")
        self.slider.valueChanged.connect(lambda value: slice_changed(index, value))
        controls.addWidget(self.slider, 1)
        self.count = label("", "muted")
        controls.addWidget(self.count)
        self.display = DisplayMenu(lambda **settings: display_changed(index, **settings))
        controls.addWidget(self.display)
        layout.addLayout(controls)

    def update_view(self, volume, view, *, reconstruction=None, normalization_units=None, input_title=None,
                    correction="B0", overlay=False):
        available = volume is not None
        self.slider.blockSignals(True)
        self.slider.setRange(0, volume.shape[0] - 1 if available else 0)
        self.slider.setValue(view.index if available else 0)
        self.slider.blockSignals(False)
        self.slider.setEnabled(available)
        self.expand.setEnabled(available)
        self.display.setEnabled(available)
        self.display.sync(view)
        self.remove.setVisible(available)
        names = {"K-space": KSPACE_LABEL, "Image": f"Image · {reconstruction}",
                 "DE input": input_title or (f"Denoising input · {normalization_units}" if normalization_units else
                                             "Denoising input"),
                 "Denoised": "Denoised image", "EM input": "Distortion correction input",
                 "Corrected": f"Corrected image · {correction}", "Field map": "Registered B0 map · Hz"}
        title = names[view.object_name] if available else "Empty view"
        if view.retained is not None:
            title = f"Previous · {title}"
        if available and view.object_name == "K-space":
            representation = COMPONENTS[view.display_component].lower()
            if view.display_scale == "log":
                representation = f"log {representation}"
            prefix = KSPACE_LABEL if view.display_domain == "kspace" else "Image preview"
            title = f"{prefix} · {representation}"
        elif available and view.display_domain == "kspace":
            title = f"k-space · {title}"
        self.title.setText(title)
        detail = title
        if view.retained is not None and view.retained.setup_name:
            detail += f"\nSetup: {view.retained.setup_name}"
        if available and view.display_domain != view.native_domain:
            detail += "\nFourier preview. Any invalid samples are treated as zero for this view."
        if overlay:
            detail += "\nMagenta marks voxels outside the encoded FOV."
        self.title.setToolTip(detail if available else "")
        self.remove.setAccessibleName(f"Remove {title} tile")
        self.link.setAccessibleName(f"Link slices for {title}")
        self.link.blockSignals(True)
        self.link.setChecked(available and view.linked)
        self.link.blockSignals(False)
        self.link.setEnabled(available)
        self.count.setText(f"{view.index + 1} / {volume.shape[0]}" if available else "")

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.open_slices(self.window())
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def mirror_raster(self, source):
        self.canvas.raster = source.raster
        self.canvas.empty_text = source.empty_text
        self.canvas.update()


class ViewerGrid(QScrollArea):
    def __init__(self, create_tile):
        super().__init__()
        self.create_tile = create_tile
        self.tiles = []
        self.columns = 1
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        cards = QWidget()
        self.grid = QGridLayout(cards)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(8)
        self.setWidget(cards)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.arrange(len(self.tiles))

    def arrange(self, count):
        layout = self.grid
        scrollbar = self.style().pixelMetric(QStyle.PM_ScrollBarExtent, None, self)
        width = self.width() - scrollbar
        capacity = (width + layout.spacing()) // (VIEWER_TILE_WIDTH + layout.spacing())
        columns = max(1, min(count, capacity, VIEWER_MAX_COLUMNS))
        if count == len(self.tiles) and columns == self.columns:
            return

        previous_rows, previous_columns = layout.rowCount(), layout.columnCount()
        for tile in self.tiles:
            layout.removeWidget(tile)
        while len(self.tiles) > count:
            tile = self.tiles.pop()
            tile.hide()
            tile.deleteLater()
        while len(self.tiles) < count:
            self.tiles.append(self.create_tile(len(self.tiles)))

        self.columns = columns
        rows = (count + columns - 1) // columns
        for row in range(max(previous_rows, rows)):
            layout.setRowStretch(row, int(row < rows))
        for column in range(max(previous_columns, columns)):
            layout.setColumnStretch(column, int(column < columns))
        for index, tile in enumerate(self.tiles):
            layout.addWidget(tile, *divmod(index, columns))
            tile.show()

    def reveal_latest(self):
        tile = self.tiles[-1]
        QTimer.singleShot(0, tile, lambda: self.ensureWidgetVisible(tile, 0, 0))


class FrontPanel(QMainWindow):
    orientation_changed = Signal(object)

    def __init__(self, cache: Path, input_folder: Path | None = None):
        super().__init__()
        self.setWindowTitle("REDEEM")
        self.setMinimumSize(860, 540)
        self.resize(1120, 750)
        self.cache = cache
        self.input_folder = input_folder
        self.workspace: Workspace | None = None
        self.settings: ReconstructionSettings | None = None
        self.de_source = None
        self.de_settings = None
        self.de_output = None
        self.normalization_qc = None
        self.em = EMState()
        self.de_working_results = SimpleQueue()
        self.de_status = SimpleQueue()
        self.views: tuple[View, ...] = ()
        self.orientation = load_viewer_orientation()
        self.viewer_window = None
        self.viewer_mirror = None
        self.slice_grids = set()
        self.resource_window = None
        self.input_guide_window = None
        self.prepare_data_window = None
        self.dirty = False
        self.allow_close = False
        self.future = None
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.display_worker = ThreadPoolExecutor(max_workers=1)
        self.display_cache = {}
        self.display_limits = {}
        self.display_pending = set()
        self.display_timer = QTimer(self)
        self.display_timer.setInterval(70)
        self.display_timer.timeout.connect(self._poll_display)
        self.enlarged_view = None
        self.enlarged_dialog = None
        self.timer = QTimer(self)
        self.timer.setInterval(55)
        self.timer.timeout.connect(self._poll)
        self._build()
        self._refresh()
        self.centralWidget().setFocus(Qt.OtherFocusReason)

    def _build(self):
        root = QWidget()
        root.setFocusPolicy(Qt.ClickFocus)
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 13, 20, 14)
        layout.setSpacing(8)
        layout.addLayout(self._build_workflow())
        self._place_workflow()
        for output in (self.output_button, self.de_image, self.em_image):
            export = QAction("Export image…", output)
            export.triggered.connect(lambda checked=False, name=output.object_name: self.pick_export_image(name))
            output.addAction(export)
            output.setContextMenuPolicy(Qt.ActionsContextMenu)
        viewer = QHBoxLayout()
        viewer.addWidget(label("Viewer", "section"))
        self.data_label = label("", "muted")
        self.data_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        viewer.addWidget(self.data_label, 1)
        self.gradient_overlay = QCheckBox("Out-of-FOV mask")
        self.gradient_overlay.setToolTip("Magenta marks voxels outside the encoded FOV.")
        self.gradient_overlay.toggled.connect(lambda: self._refresh_views())
        self.gradient_overlay.hide()
        viewer.addWidget(self.gradient_overlay)
        self.viewer_drop = ViewerDropTarget(self.pin)
        viewer.addWidget(self.viewer_drop)
        self.orientation_menu = OrientationMenu(self._change_orientation)
        viewer.addWidget(self.orientation_menu)
        self.enlarge_viewer_button = button("Enlarge Viewer", self.open_viewer,
                                            help_text="See all views together in a separate window.")
        viewer.addWidget(self.enlarge_viewer_button)
        getting_started = button("Getting started", self.open_input_guide,
                                 help_text="Learn how to prepare files, set up compute resources and use REDEEM.")
        getting_started.setObjectName("gettingStarted")
        viewer.addWidget(getting_started)
        layout.addLayout(viewer)
        self.viewer_scroll = ViewerGrid(self._new_viewer_tile)
        self.tiles = self.viewer_scroll.tiles
        layout.addWidget(self.viewer_scroll, 1)
        footer = QHBoxLayout()
        footer.addWidget(label("Session", "section"))
        self.save_button = button("Save", self.pick_save, help_text="Save inputs, processed images, QC and current views in a portable session folder.")
        self.load_button = button("Load", self.pick_load, help_text="Reopen a previously saved desktop session.")
        self.clear_views_button = button("Clear views", self.clear_views)
        self.clear_button = button("Clear workspace", lambda: self._confirm(self._clear_workspace))
        for element in (self.save_button, self.load_button, self.clear_views_button, self.clear_button):
            footer.addWidget(element)
        self.status = label("", "muted")
        footer.addStretch(1)
        footer.addWidget(self.status)
        self.resources_button = button("Compute resources…", self.open_resources,
                                       help_text="Manage computers, tools and access checks.")
        footer.addWidget(self.resources_button)
        about = button("About", self.open_about, help_text="See the authors, contact and licensing information.")
        about.setObjectName("aboutRedeem")
        about.setAccessibleName("About REDEEM")
        footer.addWidget(about)
        layout.addLayout(footer)

    def _build_workflow(self):
        self.input_button = ObjectButton(KSPACE_LABEL, "K-space", self.show_re_input,
                                         "Open ISMRMRD HDF5 or MRD2 k-space, or convert a MaRGE MAT acquisition.")
        self.re_input_menu = QMenu(self.input_button)
        self.re_input_menu.addAction("Open acquisition k-space…", self.pick_input)
        self.re_input_menu.addAction("Convert MaRGE MAT…", lambda: self.open_prepare_data("acquisition"))
        self.input_button.setAccessibleName("Acquired k-space")
        self.method_button = button("Method && params", self.show_reconstruction_settings,
                                    help_text="Choose the reconstruction method, parameters and compute binding.")
        self.output_button = ObjectButton("Image", "Image", lambda: self.pin("Image"),
                                          "Show the reconstructed image or drag it to the Viewer, DE or EM.")
        self.output_button.setAccessibleName("Reconstructed image")
        self.run_button = button("RE", self.run_reconstruction,
                                 help_text="Run reconstruction with the selected method or reuse a saved result.")
        self.run_button.setAccessibleName("Run reconstruction")
        self.progress = QProgressBar(self.run_button)
        self.input_arrow = FlowArrow()
        self.method_arrow = FlowArrow()
        self.output_arrow = FlowArrow(output=True)

        diagram = self._stage_layout(
            label("Reconstruction", "stageCaption"), self.run_button, self.progress,
            ((self.input_button, self.input_arrow), (self.method_button, self.method_arrow)),
            ((self.output_button, self.output_arrow),),
        )
        self.re_stage = diagram
        self.de_stage = self._build_denoising()
        self.em_stage = self._build_em()
        self.workflow_stages = (self.re_stage, self.de_stage, self.em_stage)
        self.workflow_rows = tuple(QHBoxLayout() for _ in self.workflow_stages)
        self.workflow_assignment = None
        workflow = QVBoxLayout()
        workflow.setSpacing(5)
        for row in self.workflow_rows:
            row.setSpacing(6)
            workflow.addLayout(row)
        return workflow

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "workflow_rows"):
            self._place_workflow()

    def _place_workflow(self):
        margins = self.centralWidget().layout().contentsMargins()
        available = self.contentsRect().width() - margins.left() - margins.right()
        spacing = self.workflow_rows[0].spacing()
        groups = [[]]
        occupied = 0
        for stage in self.workflow_stages:
            width = stage.minimumWidth()
            if groups[-1] and occupied + spacing + width > available:
                groups.append([])
                occupied = 0
            occupied += width + (spacing if groups[-1] else 0)
            groups[-1].append(stage)

        assignment = tuple(map(len, groups))
        if self.workflow_assignment == assignment:
            return
        self.workflow_assignment = assignment
        for row in self.workflow_rows:
            while row.count():
                row.takeAt(0)
        for row_index, (row, group) in enumerate(zip(self.workflow_rows, groups)):
            if row_index and len(group) == 1:
                row.addStretch(1)
            for stage in group:
                row.addWidget(stage, 0, Qt.AlignTop)
                row.addStretch(1)

    @staticmethod
    def _stage_layout(caption, block, progress, inputs, outputs):
        """Use the same three connector positions in each active workflow stage."""
        stage = QWidget()
        diagram = QGridLayout(stage)
        diagram.setContentsMargins(0, 0, 0, 0)
        diagram.setSpacing(0)

        terminals = (*inputs, *outputs)
        for terminal, arrow in terminals:
            terminal.setProperty("terminal", True)
            terminal.ensurePolished()
            arrow.attach_label(terminal)
            terminal.setCursor(Qt.PointingHandCursor)
            terminal.setFocusPolicy(Qt.TabFocus)

        row_height = max(28, *(terminal.sizeHint().height() for terminal, _ in terminals))
        block.setObjectName("reBlock")
        block.setCursor(Qt.PointingHandCursor)
        block.setFixedSize(106, 3 * row_height)
        progress.setTextVisible(False)
        progress.setFixedHeight(3)
        progress.setAttribute(Qt.WA_TransparentForMouseEvents)
        progress_layout = QVBoxLayout(block)
        progress_layout.setContentsMargins(7, 0, 7, 6)
        progress_layout.addStretch()
        progress_layout.addWidget(progress)

        # Center the caption over the block without expanding the connector columns.
        left = max(terminal.minimumWidth() for terminal, _ in inputs)
        right = max(terminal.minimumWidth() for terminal, _ in outputs)
        caption.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
        caption.setContentsMargins(max(0, left - right), 0, max(0, right - left), 4)
        diagram.addWidget(caption, 0, 0, 1, 7)
        for gap in (1, 5):
            diagram.setColumnMinimumWidth(gap, 3)

        for row, (terminal, arrow) in zip((1, 3), inputs):
            arrow.setFixedHeight(row_height)
            diagram.addWidget(terminal, row, 0, Qt.AlignRight | Qt.AlignVCenter)
            diagram.addWidget(arrow, row, 2)
        diagram.addWidget(block, 1, 3, 3, 1)
        diagram.setRowMinimumHeight(2, row_height)
        output_rows = {1: (2,), 2: (1, 3), 3: (1, 2, 3)}[len(outputs)]
        for row, (terminal, arrow) in zip(output_rows, outputs):
            arrow.setFixedHeight(row_height)
            diagram.addWidget(arrow, row, 4)
            diagram.addWidget(terminal, row, 6, Qt.AlignLeft | Qt.AlignVCenter)
        stage.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        stage.setMinimumSize(diagram.minimumSize())
        return stage

    def _build_denoising(self):
        self.de_input = ObjectButton("Input image", "DE input", self.pick_de_image,
                                     "Choose a workspace image or open an ISMRMRD image. Drag and drop also works.",
                                     self.link_de_image)
        self.de_input_menu = QMenu(self.de_input)
        self.de_method = button("Method && params", self.show_denoising_settings,
                                help_text="Choose denoising and optional normalization.")
        self.de_image = ObjectButton("Denoised image", "Denoised", lambda: self.pin("Denoised"),
                                     "Show or drag the denoised image. Right-click to export.")
        self.norm_qc_button = button("Normalization QC", self.open_normalization_qc)
        self.de_qc_button = button("Denoising QC", self.open_denoising_qc)
        self.de_run = button("DE", self.run_de, help_text="Run or reuse denoising on the selected image.")
        self.de_run.setAccessibleName("Run denoising")
        self.de_progress = QProgressBar(self.de_run)
        self.de_arrows = tuple(FlowArrow(output=i >= 2) for i in range(5))
        inputs = (self.de_input, self.de_method)
        outputs = (self.de_image, self.norm_qc_button, self.de_qc_button)
        return self._stage_layout(
            label("Denoising", "stageCaption"), self.de_run, self.de_progress,
            tuple(zip(inputs, self.de_arrows[:2])), tuple(zip(outputs, self.de_arrows[2:])),
        )

    def _build_em(self):
        self.em_input = ObjectButton("Input image", "EM input", self.pick_em_image, "",
                                     self.link_em_image, ("Image", "Denoised"))
        self.em_input_menu = QMenu(self.em_input)
        self.em_setup = ObjectButton("EM setup", "Field map", self.show_em_setup,
                                     "Open or prepare a correction setup.")
        self.em_setup_menu = QMenu(self.em_setup)
        self.em_setup_menu.addAction("Open saved EM setup…", self._pick_saved_em_setup)
        self.em_setup_menu.addSeparator()
        self.em_setup_menu.addAction("Prepare B0 setup…", lambda: self.open_prepare_data("b0"))
        self.em_setup_menu.addAction("Prepare gradient setup…", lambda: self._prepare_gradient_from_em("gradient"))
        self.em_setup_menu.addAction("Prepare B0 + gradient setup…", lambda: self._prepare_gradient_from_em("combined"))
        self.em_setup_menu.addSeparator()
        self.em_fov_action = self.em_setup_menu.addAction("Plot FoV boundaries…", self.open_fov_boundaries)
        self.em_image = ObjectButton("Corrected image", "Corrected", lambda: self.pin("Corrected"),
                                     "Show or drag the B0-corrected image. Right-click to export.")
        self.em_qc = button("Correction QC", self.open_em_qc,
                            help_text="Inspect the corrected slices, signed field map and valid coverage.")
        self.em_run = button("EM", self.run_em, help_text="Run the selected distortion correction.")
        self.em_run.setAccessibleName("Run B0 correction")
        self.em_progress = QProgressBar(self.em_run)
        self.em_arrows = tuple(FlowArrow(output=i >= 2) for i in range(4))
        return self._stage_layout(
            label("Distortion correction", "stageCaption"), self.em_run, self.em_progress,
            tuple(zip((self.em_input, self.em_setup), self.em_arrows[:2])),
            tuple(zip((self.em_image, self.em_qc), self.em_arrows[2:])),
        )

    def show_reconstruction_settings(self):
        fft_only = self.workspace is not None and has_nonstandard_mrd2_lattice(self.workspace.source)
        try:
            bindings = () if fft_only else bart_bindings()
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Compute bindings", f"Could not load BART bindings.\n{error}")
            bindings = ()
        dialog = ReconstructionDialog(self, self.settings or ReconstructionSettings(), bindings, fft_only=fft_only)
        if dialog.exec() != QDialog.Accepted or dialog.settings == self.settings:
            return
        if self.workspace is not None:
            if self.de_source == "re":
                self._invalidate_de()
                self._remove_views("DE input")
            if self.em.source == "re":
                self._invalidate_em(input_changed=True)
            self.workspace = configure(self.workspace, dialog.settings)
            self._remove_views("Image")
            self.dirty = True
        self.settings = dialog.settings
        self.status.clear()
        self._refresh()

    def _refresh(self):
        active = self.future is not None
        ready = self.workspace is not None
        result = ready and self.workspace.result is not None
        self.input_button.setEnabled(not active)
        self.input_button.drag_ready = ready
        self.input_arrow.set_filled(ready)
        self.input_button.setAccessibleDescription("Acquisition loaded." if ready else "Acquisition needed.")
        self.input_button.setToolTip(
            f"{self.workspace.name}\nClick to change the acquisition, or drag it into the Viewer."
            if ready else "Choose an ISMRMRD HDF5 or MRD2 acquisition."
        )
        self.method_button.setEnabled(not active)
        self.method_arrow.set_filled(self.settings is not None)
        if self.settings is None:
            detail = "Select a method and apply its settings."
        else:
            compute = self.settings.binding_id or "This computer"
            detail = f"{self.settings.label} · {compute}"
        self.method_button.setAccessibleDescription(detail)
        self.method_button.setToolTip(detail)
        self.run_button.setEnabled(ready and self.settings is not None and not active)
        self.output_button.setEnabled(result and not active)
        self.output_button.drag_ready = result
        self.output_arrow.set_filled(result)
        self.output_button.setAccessibleDescription("Image ready." if result else "Image pending reconstruction.")
        self.output_button.setToolTip(
            ("Show or drag the reconstructed image. Right-click to export." if result else "Run RE to generate an image.")
        )
        de_ready = denoising_image(self.workspace, self.de_source) is not None
        self._refresh_de(active, de_ready)
        self._refresh_em(active)
        saveable = ready or any((self.de_source, self.de_settings, self.em.source, self.em.setup))
        self.save_button.setEnabled(saveable and not active)
        self.load_button.setEnabled(not active)
        self.clear_button.setEnabled(not active and (saveable or self.settings is not None))
        self.clear_views_button.setEnabled(bool(self.views) and not active)
        self.data_label.setText(self.workspace.name if ready else "")
        computing = active and self.reconstructing
        self.progress.setVisible(computing or result)
        self.progress.setRange(0, 0 if computing else 1)
        if not computing:
            self.progress.setValue(int(result))
        self._refresh_views()

    def _refresh_de(self, active, ready):
        filled = self.de_output is not None
        self.de_input.setEnabled(not active)
        quantitative = isinstance(self.de_source, ImageSource) and isinstance(self.de_source.image, QuantitativeImage)
        self.de_input.drag_ready = ready or quantitative
        self.de_input.accepted_sources = ("Image", "EM input") if self.em.source not in (None, "de") else ("Image",)
        detail = ("This ADC map is open for viewing." if quantitative else
                  "Drop an RE image or EM's original input, or open an ISMRMRD or MRD image.")
        if self.de_source == "re":
            detail = f"Linked to RE · {detail}"
        elif self.de_source:
            detail = f"{self.de_source.name} · {self.de_source.choice.label}\n{detail}"
        self.de_input.setToolTip(detail)
        self.de_input.setAccessibleDescription(detail)
        self.de_method.setEnabled(not active and not quantitative)
        detail = "Choose denoising and optional normalization."
        if quantitative:
            detail = "This ADC map is open for viewing."
        elif self.de_settings:
            settings = self.de_settings
            detail = f"{DE_METHODS[settings.method]} · {NORMALIZATION[settings.normalization]}"
            if settings.normalization == "auto":
                linked = self._acquisition_for_image("de")
                detail += f" · {NORMALIZATION[automatic_normalization(linked)]}"
            if settings.binding_id:
                detail += f" · {settings.binding_id}"
        self.de_method.setToolTip(detail)
        self.de_method.setAccessibleDescription(detail)
        self.de_run.setEnabled(ready and self.de_settings is not None and not active)
        self.de_image.drag_ready = filled
        self.de_image.setEnabled(filled and not active)
        self.norm_qc_button.setEnabled(filled and not active)
        self.norm_qc_button.setToolTip("Inspect noise readout profile and background histograms." if filled else "Run DE to produce normalization QC.")
        self.de_qc_button.setEnabled(filled and not active)
        self.de_qc_button.setToolTip("Inspect the residual, output–residual correlation and Moran’s I." if filled else "Run DE to produce denoising QC.")
        for arrow, state in zip(self.de_arrows, (ready or quantitative, self.de_settings is not None and not quantitative,
                                                filled, filled, filled)):
            arrow.set_filled(state)
        computing = active and self.denoising
        self.de_progress.setVisible(computing or filled)
        self.de_progress.setRange(0, 0 if computing else 1)
        if not computing:
            self.de_progress.setValue(int(filled))

    def _refresh_views(self):
        # A loaded session or a source change can bring checked tiles together
        # that previously belonged to separate link groups.
        slices = {}
        views = []
        for view in self.views:
            grid = self._view_grid(view)
            if view.linked and grid is not None:
                index = slices.setdefault(grid, view.index)
                if index != view.index:
                    view = replace(view, index=index)
            views.append(view)
        self.views = tuple(views)
        sources = {id(self._tile_volume(view)) for view in self.views}
        for key in tuple(self.display_cache):
            if key[0] not in sources:
                _, future = self.display_cache.pop(key)
                future.cancel()
                self.display_pending.discard(key)
        for key in tuple(self.display_limits):
            if key[0] not in sources:
                del self.display_limits[key]
        self.orientation_menu.setEnabled(bool(self.views))
        self.enlarge_viewer_button.setEnabled(bool(self.views) or self.viewer_window is not None)
        if self.viewer_window is not None:
            self.viewer_window.findChild(OrientationMenu).setEnabled(bool(self.views))
        self.viewer_scroll.arrange(len(self.views))
        if self.viewer_mirror is not None:
            self.viewer_mirror.arrange(len(self.views))
        for index in range(len(self.views)):
            self._refresh_view(index)

    def _new_viewer_tile(self, index):
        return ViewerTile(index, self.pin, self.clear_view, self._change_slice,
                          self._link_changed, self.enlarge, self._change_display,
                          self.open_slice_grid)

    def open_about(self):
        QMessageBox.about(
            self, "About REDEEM",
            "<p>REDEEM was conceived and created by <b>Joseba Alonso</b> and <b>Teresa Guallart-Naval</b>.</p>"
            '<p>For queries, contact <a href="mailto:joseba.alonso@i3m.upv.es">'
            'joseba.alonso@i3m.upv.es</a>.</p>'
            "<p>REDEEM 1.0.1 source is available under the MIT License.</p>",
        )

    def open_input_guide(self):
        if self.input_guide_window is None:
            from .input_guide import InputGuide

            self.input_guide_window = InputGuide(self)
        guide = self.input_guide_window
        if guide.isMinimized():
            guide.showNormal()
        guide.show()
        guide.raise_()
        guide.activateWindow()

    def open_prepare_data(self, context=None):
        from .prepare_data import PrepareData

        if self.prepare_data_window is not None and self.prepare_data_window.context == context:
            window = self.prepare_data_window
        else:
            window = PrepareData(
                suggest_scan=self._prepare_data_scan, context=context,
                use_em_setup=self._use_em_setup if context in ("b0", "gradient") else None,
            )
            window.setAttribute(Qt.WA_DeleteOnClose)
            window.closed.connect(lambda: self._prepare_data_closed(window))
            self.prepare_data_window = window
            if context == "acquisition":
                window.acquisition_saved.connect(
                    lambda path: self._use_prepared(window, path, self._open_acquisition_path))
            if context is not None:
                window.setWindowModality(Qt.ApplicationModal)
        if context != "gradient":
            if window.isMinimized():
                window.showNormal()
            window.show()
            window.raise_()
            window.activateWindow()
        return window

    def _use_prepared(self, window, path, open_path):
        QTimer.singleShot(0, window.close)
        open_path(path)

    def _use_em_setup(self, setup):
        self._em_setup_loaded(setup)
        self._refresh()

    def _prepare_data_scan(self):
        acquisition = self.workspace if self.em.source is None else self._acquisition_for_image(self.em.source)
        return acquisition.path if acquisition is not None else None

    def _prepare_gradient_from_em(self, mode):
        window = self.open_prepare_data("gradient")
        window.setup_saved.connect(self._open_em_setup_path)
        try:
            window.pick_gradient_setup(self._prepare_data_scan(), mode=mode)
        finally:
            window.close()

    def _prepare_data_closed(self, window):
        if self.prepare_data_window is window:
            self.prepare_data_window = None

    def open_resources(self):
        if self.resource_window is None:
            try:
                from .resource_dialog import ResourceManager

                window = ResourceManager(self)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Compute resources", str(error))
                return
            window.setAttribute(Qt.WA_DeleteOnClose)
            window.finished.connect(self._close_resources)
            self.resource_window = window
            window.show()
        else:
            if self.resource_window.isMinimized():
                self.resource_window.setWindowState(self.resource_window.windowState() & ~Qt.WindowMinimized)
            self.resource_window.raise_()
            self.resource_window.activateWindow()
        return self.resource_window

    def _close_resources(self):
        self.resource_window = None

    def open_viewer(self):
        if self.viewer_window is not None:
            if self.viewer_window.isMinimized():
                self.viewer_window.setWindowState(self.viewer_window.windowState() & ~Qt.WindowMinimized)
            self.viewer_window.raise_()
            self.viewer_window.activateWindow()
            return

        window = QDialog(self, Qt.Window | Qt.WindowCloseButtonHint | Qt.WindowMinMaxButtonsHint)
        window.setWindowTitle("REDEEM Viewer")
        window.setAttribute(Qt.WA_DeleteOnClose)
        window.resize(1120, 720)
        layout = QVBoxLayout(window)
        header = QHBoxLayout()
        header.addStretch()
        header.addWidget(ViewerDropTarget(self.pin))
        header.addWidget(OrientationMenu(self._change_orientation))
        layout.addLayout(header)
        self.viewer_mirror = ViewerGrid(self._new_viewer_tile)
        layout.addWidget(self.viewer_mirror, 1)
        self.viewer_window = window
        window.finished.connect(self._close_viewer)
        window.showMaximized()
        self._refresh_views()

    def open_slice_grid(self, index, parent):
        if not 0 <= index < len(self.views):
            return
        view = self.views[index]
        volume = self._tile_volume(view)
        if volume is None:
            return

        dialog = SliceGridDialog(parent, self.tiles[index].title.text(), volume.shape[0])
        orientation = self.orientation
        highlight = self._display_highlight(view)
        timer = QTimer(dialog)
        timer.setInterval(70)

        def load_display():
            rendered, message, pending = self._display_volume(view, volume)
            if pending:
                dialog.status.setText(message)
                if not timer.isActive():
                    timer.start()
                return
            timer.stop()
            if rendered is None:
                dialog.status.setText(message)
            else:
                dialog.set_volume(rendered, view, orientation, highlight=highlight,
                                  limit=self._display_limit(view, rendered))

        timer.timeout.connect(load_display)
        self.slice_grids.add(dialog)
        dialog.finished.connect(timer.stop)
        dialog.finished.connect(lambda _: self.slice_grids.discard(dialog))
        if isinstance(parent, QDialog):
            parent.finished.connect(dialog.close)
        load_display()
        dialog.show()

    def _close_viewer(self):
        self.viewer_window = None
        self.viewer_mirror = None
        self.enlarge_viewer_button.setEnabled(bool(self.views))

    def _refresh_view(self, index):
        view = self.views[index]
        volume = self._tile_volume(view)
        rendered, message, _ = self._display_volume(view, volume)
        plane = rendered[view.index] if rendered is not None else None
        reconstruction = self.settings.label if self.settings is not None else None
        units = self.de_output.pair.input_image.units if self.de_output is not None else None
        normalization_units = units if units in ("SNR", "FFT-reference units") else None
        tile = self.tiles[index]
        outside_fov = self._display_highlight(view)
        mask = outside_fov[view.index] if outside_fov is not None else None
        mode = view.retained.mode if view.retained is not None else self._em_mode()
        input_title = None
        if isinstance(self.de_source, ImageSource) and isinstance(self.de_source.image, QuantitativeImage):
            units = self.de_source.image.units
            input_title = f"ADC map · {'mm²/s' if units == 'mm2/s' else units}"
        settings = dict(reconstruction=reconstruction, normalization_units=normalization_units, input_title=input_title,
                        correction=mode, overlay=mask is not None)
        tile.update_view(volume, view, **settings)
        tile.canvas.display_preview(plane, view, orientation=self.orientation, message=message,
                                    highlight=mask, limit=self._display_limit(view, rendered))
        if self.viewer_mirror is not None:
            mirror = self.viewer_mirror.tiles[index]
            mirror.update_view(volume, view, **settings)
            mirror.mirror_raster(tile.canvas)
        if self.enlarged_view is not None and self.enlarged_view[0] == index:
            _, canvas, display = self.enlarged_view
            canvas.raster = tile.canvas.raster
            canvas.empty_text = message
            canvas.update()
            display.sync(view)

    def _display_highlight(self, view):
        if view.display_domain != "image" or not self.gradient_overlay.isChecked():
            return None
        return (view.retained.outside_fov if view.retained is not None
                else self._em_outside_fov(view.object_name))

    def _display_limit(self, view, volume):
        if volume is None or view.display_domain != "image" or view.object_name not in VOLUME_WINDOW_VIEWS:
            return None
        key = (id(volume), view.display_component)
        if key not in self.display_limits:
            self.display_limits[key] = (volume, viewer_limit(volume, view))
        return self.display_limits[key][1]

    def _display_volume(self, view, volume):
        if volume is None or view.display_domain == view.native_domain:
            return volume, "", False
        inverse = view.display_domain == "image"
        key = (id(volume), inverse)
        if key not in self.display_cache:
            future = self.display_worker.submit(transformed_volume, volume, inverse=inverse)
            self.display_cache[key] = (volume, future)
            self.display_pending.add(key)
            self.display_timer.start()
        _, future = self.display_cache[key]
        if not future.done():
            return None, "Preparing image…" if inverse else "Preparing k-space…", True
        try:
            return future.result(), "", False
        except (ValueError, MemoryError, FloatingPointError):
            return None, "Fourier preview unavailable", False

    def _poll_display(self):
        ready = {key for key in self.display_pending if self.display_cache[key][1].done()}
        self.display_pending.difference_update(ready)
        if not self.display_pending:
            self.display_timer.stop()
        for index, view in enumerate(self.views):
            if view.display_domain != view.native_domain:
                volume = self._tile_volume(view)
                if (id(volume), view.display_domain == "image") in ready:
                    self._refresh_view(index)

    def _has_em_image(self):
        return self.em.output is not None and self.em.output.qc["coverage"] > 0

    def volume(self, name):
        if name == "Corrected" and not self._has_em_image():
            return None
        return volume_for(name, self.workspace, self.de_source, self.de_output, self.em)

    def _tile_volume(self, view):
        return view.retained.pixels if view.retained is not None else self.volume(view.object_name)

    def _submit(self, message, task, done, *, reconstructing=False, denoising=False, correcting=False):
        self.status.setToolTip("")
        self.status.setText(message)
        self.done = done
        self.reconstructing = reconstructing
        self.denoising = denoising
        self.correcting = correcting
        self.future = self.worker.submit(task)
        self._refresh()
        self.timer.start()

    def _poll(self):
        while not self.de_status.empty():
            self.status.setText(self.de_status.get_nowait())
        if not self.future.done():
            return
        self.timer.stop()
        future, self.future = self.future, None
        try:
            self.done(future.result())
        except Exception as error:
            self.status.clear()
            title = ("Distortion correction failed" if self.correcting else
                     "Reconstruction failed" if self.reconstructing else "REDEEM")
            self._refresh()
            QMessageBox.warning(self, title, str(error))
            return
        self._refresh()

    def show_re_input(self):
        self.re_input_menu.popup(self.input_button.mapToGlobal(self.input_button.rect().bottomLeft()))

    def pick_input(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open acquisition k-space", str(self.input_folder or ""),
                                                 ACQUISITION_FILTER)
        if filename:
            self._open_acquisition_path(filename)

    def _open_acquisition_path(self, filename):
        path = Path(filename)
        self._submit("Reading acquisition…", lambda: _acquisition_choices(path),
                     lambda choices: self._choose_dataset(path, *choices))

    def _choose_dataset(self, path, kind, choices):
        dataset = choices[0][1]
        if len(choices) > 1:
            title, label = ("MRD2 acquisition", "Acquisition set") if kind == "MRD2" else (
                "ISMRMRD dataset", "Acquisition group"
            )
            options = [name for name, _ in choices]
            selected, accepted = QInputDialog.getItem(self, title, label, options, editable=False)
            if not accepted:
                self.status.clear()
                return
            dataset = choices[options.index(selected)][1]
        self._submit("Reading acquisition…", lambda: open_acquisition(path, dataset), self._opened)

    def _opened(self, workspace):
        self.status.clear()
        if self.workspace is None and any((self.de_source, self.de_settings, self.em.source, self.em.setup)):
            self.settings = self._reconstruction_settings_for(workspace)
            self.workspace = configure(workspace, self.settings)
            self.input_folder = workspace.path.parent
            self.pin("K-space")
            self.dirty = True
            self._show_acquisition_opened(workspace)
            self._refresh()
        else:
            self._confirm(lambda: self._activate_input(workspace))

    def _show_acquisition_opened(self, workspace):
        reason = None
        header = workspace.source.metadata.get("mrd_header")
        params = getattr(header, "user_parameters", None)
        for parameter in getattr(params, "user_parameter_string", ()) or ():
            if parameter.name in ("REDEEM_STIRLLR_source", "REDEEM_MaRGE_source"):
                try:
                    record = json.loads(parameter.value)
                except (TypeError, ValueError):
                    continue
                if isinstance(record, dict):
                    reason = record.get("noise_omission_reason")
                break
        if isinstance(reason, str) and reason:
            self.status.setText("Acquisition opened without measured noise")
            self.status.setToolTip(reason)
        else:
            self.status.setText("Acquisition opened")
            self.status.setToolTip("")

    def _reconstruction_settings_for(self, workspace):
        if self.settings and self.settings.method != "fft" and has_nonstandard_mrd2_lattice(workspace.source):
            return None
        return self.settings

    def _activate_input(self, workspace):
        self.input_folder = workspace.path.parent
        middle = workspace.source.data.shape[0] // 2
        self._restore(configure(workspace, self._reconstruction_settings_for(workspace)),
                      (View("K-space", middle),), dirty=True)
        self._show_acquisition_opened(workspace)

    def _restore(self, workspace, views, de_source=None, de_settings=None, de_output=None, em=None,
                 orientation=None, *, dirty=False):
        self._close_normalization_qc()
        self.workspace = workspace
        self.de_source, self.de_settings, self.de_output = de_source, de_settings, de_output
        self.em = em or EMState()
        self.de_working_results = SimpleQueue()
        self.settings = workspace.settings if workspace is not None else None
        self.views = views
        if not self._has_em_image():
            # Earlier sessions could include an all-invalid current result tile.
            self.views = tuple(view for view in views
                               if view.object_name != "Corrected" or view.retained is not None)
        self.orientation = load_viewer_orientation() if orientation is None else orientation
        self.dirty = dirty
        self._refresh()
        self.orientation_changed.emit(self.orientation)

    def run_reconstruction(self):
        workspace = self.workspace
        if workspace is None or workspace.settings is None or self.future is not None:
            return
        if workspace.result is not None:
            self.pin("Image")
            self._show_image_result(f"Reused saved {workspace.settings.label}", workspace)
            return
        self._submit("Reconstructing…", lambda: reconstruct(workspace, self.cache, save_adjacent=True),
                     self._reconstructed, reconstructing=True)

    def _reconstructed(self, workspace):
        self.workspace = workspace
        self.pin("Image")
        self.dirty = True
        name = workspace.settings.label
        message = f"Reused saved {name}" if workspace.origin in ("disk", "adjacent") else f"{name} saved"
        self._show_image_result(message, workspace)

    def _show_image_result(self, message, result):
        if result.adjacent_path is not None:
            message += f" · {result.adjacent_path.name}"
        elif result.adjacent_error:
            message += " · Save unavailable" if getattr(result, "cache_path", True) is None else " · Local cache only"
        self.status.setToolTip(str(result.adjacent_path or result.adjacent_error or ""))
        self.status.setText(message)

    def pick_de_image(self):
        def open_file():
            self._pick_image("DE", self._set_de_source)

        menu = self.de_input_menu
        menu.clear()
        choices = [("Image", "Use RE image", "re")]
        if self.em.source not in (None, "re", "de"):
            choices.append(("EM input", "Use image opened in EM", self.em.source))
        for name, label, source in choices:
            if self.volume(name) is not None:
                action = menu.addAction(label)
                action.setCheckable(True)
                action.setChecked(self.de_source == source)
                action.triggered.connect(lambda checked=False, name=name: self.link_de_image(name))
        if not menu.actions():
            open_file()
            return
        menu.addSeparator()
        menu.addAction("Open image file…", open_file)
        menu.popup(self.de_input.mapToGlobal(self.de_input.rect().bottomLeft()))

    def pick_em_image(self):
        def open_file():
            self._pick_image("EM", self._set_em_source)

        menu = self.em_input_menu
        menu.clear()
        for name, label, source in (("Image", "Use RE image", "re"), ("Denoised", "Use DE image", "de")):
            if self.volume(name) is not None:
                action = menu.addAction(label)
                action.setCheckable(True)
                action.setChecked(self.em.source == source)
                action.triggered.connect(lambda checked=False, name=name: self.link_em_image(name))
        if not menu.actions():
            open_file()
            return
        menu.addSeparator()
        menu.addAction("Open image file…", open_file)
        menu.popup(self.em_input.mapToGlobal(self.em_input.rect().bottomLeft()))

    def _pick_image(self, stage, ready):
        title = "Open an image or map" if stage == "DE" else "Open a reconstructed image for EM"
        filename, _ = QFileDialog.getOpenFileName(self, title, str(self.input_folder or ""), IMAGE_FILTER)
        if filename:
            path = Path(filename)
            self._submit("Reading image list…", lambda: image_choices(path),
                         lambda choices: self._choose_image(path, choices, ready))

    def _choose_image(self, path, choices, ready):
        choice = choices[0]
        if len(choices) > 1:
            labels = [item.label for item in choices]
            value, ok = QInputDialog.getItem(self, "Choose image", "Image record", labels, editable=False)
            if not ok:
                self.status.clear()
                return
            choice = choices[labels.index(value)]
        self._submit("Reading image…", lambda: open_image(path, choice), ready)

    def link_de_image(self, name="Image"):
        if self.future is not None or self.volume(name) is None:
            return False
        if name == "Image":
            source = "re"
        elif name == "EM input" and self.em.source not in (None, "de"):
            source = self.em.source
        else:
            return False
        if self.de_source != source:
            self._set_de_source(source)
        return True

    def _set_de_source(self, source):
        self._invalidate_de()
        self.de_source = source
        if source != "re":
            self.input_folder = source.path.parent
        quantitative = isinstance(source, ImageSource) and isinstance(source.image, QuantitativeImage)
        depth = self.volume("DE input").shape[0]
        reference = next((view.index for view in self.views
                          if view.linked and view.object_name in ("K-space", "Image")), None)
        views = []
        for view in self.views:
            if view.object_name == "DE input":
                index = reference if source == "re" and view.linked and reference is not None else view.index
                view = replace(view, index=min(index, depth - 1))
                if quantitative:
                    view = replace(view, domain="image", component="real")
            views.append(view)
        self.views = tuple(views)
        self.pin("Image" if source == "re" else "DE input")
        self.dirty = True
        self.status.clear()
        self._refresh()

    def _acquisition_for_image(self, source):
        if source == "de":
            source = self.de_source
        return self.workspace if source == "re" else source.acquisition if source else None

    def show_denoising_settings(self):
        from .denoising_dialog import DenoisingDialog

        def saved_bindings():
            try:
                return denoising_bindings()
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Compute bindings", f"Could not load SNRAware bindings.\n{error}")
                return {}

        linked = self._acquisition_for_image("de")
        dialog = DenoisingDialog(
            self, self.de_settings or DenoisingSettings(normalization="auto"), saved_bindings(),
            can_use_readouts(linked), automatic_normalization(linked), noise_reference=can_use_noise_reference(linked),
        )
        result = dialog.exec()
        while result == DenoisingDialog.ConnectSNRAware:
            resources = self.open_resources()
            if resources is not None:
                resources.connect_snraware()
                dialog.set_bindings(saved_bindings())
            result = dialog.exec()
        if result == QDialog.Accepted and dialog.settings != self.de_settings:
            self.de_settings = dialog.settings
            self._invalidate_de()
            self.dirty = True
            self.status.clear()
            self._refresh()

    def _invalidate_de(self):
        self._close_normalization_qc()
        if self.em.source == "de":
            self._invalidate_em(input_changed=True)
        self.de_output = None
        self._remove_views("Denoised")

    def run_de(self):
        image = denoising_image(self.workspace, self.de_source)
        settings = self.de_settings
        if self.future is not None or image is None or settings is None:
            return
        if self.de_output is not None and not self.de_output.path.is_relative_to(self.cache):
            self.pin("Denoised")
            self.status.setText("Reused saved denoising")
            return
        acquisition = self._acquisition_for_image("de")
        linked = acquisition if acquisition is not None and acquisition.result is not None else None
        if (settings.method != 'bm4d' and resolve_normalization(settings, linked).normalization == 'off'
                and image.units != 'SNR' and self.de_output is None):
            choice = QMessageBox.question(self, "SNRAware",
                                          "SNRAware expects SNR units. Denoise this image as supplied?",
                                          QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel)
            if choice != QMessageBox.Ok:
                return
        identity = None if self.de_source == "re" else {"sha256": self.de_source.sha256,
                                        "series": self.de_source.choice.series, "record": self.de_source.choice.index}
        self._submit("Preparing denoising…", lambda: run_denoising(
            image, settings, self.cache, workspace=linked, import_identity=identity,
            automatic_acquisition=acquisition, progress=self.de_status.put, remember=self.de_working_results.put,
        ), self._denoised, denoising=True)

    def _denoised(self, output):
        if self.de_output is None or self.de_output.path != output.path:
            self._close_normalization_qc()
            if self.em.source == "de":
                self._invalidate_em(input_changed=True)
        self.de_output = output
        if self.de_source != "re" or output.normalization_qc["mode"] != "off":
            self.pin("DE input")
        self.pin("Denoised")
        self.dirty = True
        self._show_image_result("Reused saved denoising" if output.reused else "Denoising saved", output)

    def open_normalization_qc(self):
        from .denoising import noise_reference_readout_profile
        from .normalization_qc import NormalizationQCDialog

        if self.de_output is None:
            return
        if self.normalization_qc is None:
            names = ("DE input", "Image") if self.de_source == "re" else ("DE input",)
            index = next((view.index for name in names for view in self.views if view.object_name == name), None)
            profile_future = None
            if (self.de_output.normalization_qc['mode'] == 'noise_reference'
                    and (linked := self._acquisition_for_image("de")) is not None):
                profile_future = self.display_worker.submit(noise_reference_readout_profile, linked, self.de_output)
            self.normalization_qc = NormalizationQCDialog(
                self, self.de_output, self.cache / "last_normalization_roi.json", index,
                orientation=self.orientation, readout_profile_future=profile_future,
            )
        self.normalization_qc.show()
        self.normalization_qc.raise_()
        self.normalization_qc.activateWindow()

    def _close_normalization_qc(self):
        if self.normalization_qc is not None:
            self.normalization_qc.close()
            self.normalization_qc.deleteLater()
            self.normalization_qc = None

    def open_denoising_qc(self):
        from .denoising_dialog import residual_window

        if self.de_output:
            index = next((view.index for view in self.views if view.object_name == "Denoised"),
                         self.de_output.pair.output_image.data.shape[0] // 2)
            dialog = residual_window(self, self.de_output, Canvas, index)
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.show()

    def _refresh_em(self, active):
        ready = em_image(self.em.source, self.workspace, self.de_output) is not None
        setup = self.em.setup
        configured = self._em_setup_matches(setup)
        complete = self.em.output is not None
        has_image = self._has_em_image()
        self.em_input.setEnabled(not active)
        self.em_input.drag_ready = ready
        source = self.em.source
        selected = {"re": "Linked to RE", "de": "Linked to DE"}.get(source) if isinstance(source, str) else (
            source.name if source else None)
        help_text = "Click to choose an image, or drop an RE or DE image here."
        self.em_input.setToolTip(f"{selected}\n{help_text}" if selected else help_text)
        self.em_setup.setEnabled(not active)
        self.em_fov_action.setEnabled(configured and not active)
        self.em_setup.drag_ready = complete and self.em.output.field_hz is not None
        self.gradient_overlay.setVisible(
            (has_image and self._em_outside_fov("Corrected") is not None)
            or any(view.retained is not None and view.retained.outside_fov is not None for view in self.views)
        )
        if setup is not None and not configured:
            detail = "Choose the correction setup for the current EM input."
        elif isinstance(setup, HDF5Setup):
            detail = f"{setup.path.name} · {setup.mode}"
            if setup.gradient is not None:
                for channel in setup.gradient.channels:
                    shift = ", ".join(f"{value:g}" for value in channel.center_xyz_mm)
                    detail += f"\n{'XYZ'[channel.axis]} · {channel.source_name} · gain {channel.gain:g} · XYZ ({shift}) mm"
            if setup.details.get("exploratory"):
                detail += "\nExploratory B0 setup"
        elif configured:
            detail = f"{setup.field_path.name} · {setup.details_path.name}"
        else:
            detail = "Open a saved setup or prepare one for the current EM input."
        self.em_setup.setToolTip(detail)
        self.em_run.setAccessibleName(f"Run {self._em_mode()} correction")
        self.em_run.setEnabled(ready and configured and not active)
        self.em_image.drag_ready = has_image
        self.em_image.setEnabled(has_image and not active)
        self.em_qc.setEnabled(complete and not active)
        self.em_qc.setToolTip("No valid corrected voxels. Inspect stage coverage and rejection reasons."
                              if complete and not has_image else
                              "Inspect the corrected slices, signed field map and valid coverage.")
        for arrow, filled in zip(self.em_arrows, (ready, configured, has_image, complete)):
            arrow.set_filled(filled)
        computing = active and self.correcting
        self.em_progress.setVisible(computing or complete)
        self.em_progress.setRange(0, 0 if computing else 1)
        if not computing:
            self.em_progress.setValue(int(complete))

    def link_em_image(self, name):
        source = {"Image": "re", "Denoised": "de"}.get(name)
        if self.future is not None or source is None or self.volume(name) is None:
            return False
        if self.em.source != source:
            self._set_em_source(source)
        return True

    def _set_em_source(self, source):
        if isinstance(source, ImageSource) and isinstance(source.image, QuantitativeImage):
            self.status.clear()
            QMessageBox.information(self, "ADC map", "Open the ADC map through DE → Input image to view its stored values.")
            return
        self._invalidate_em(input_changed=True)
        self.em = replace(self.em, source=source)
        if source == "re":
            self.pin("Image")
        elif source == "de":
            self.pin("Denoised")
        else:
            self.input_folder = source.path.parent
            self.pin("EM input")
        self.dirty = True
        self.status.clear()
        self._refresh()

    def _invalidate_em(self, *, input_changed=False):
        self._retain_em_tiles(input_changed=input_changed)
        self.em = replace(self.em, output=None)

    def _em_outside_fov(self, name):
        if name == "Corrected" and isinstance(self.em.output, GradientEMOutput):
            return self.em.output.masks["outside_fov"]
        return None

    def _retain_em_tiles(self, *, input_changed=False):
        names = ("Corrected", "Field map", "EM input") if input_changed else ("Corrected", "Field map")
        setup = self.em.setup
        setup_name = (setup.path.name if isinstance(setup, HDF5Setup)
                      else setup.details_path.name if setup is not None else "")
        retained = {}
        views = []
        for view in self.views:
            name = view.object_name
            if view.retained is None and name in names:
                if name not in retained:
                    pixels = self.volume(name)
                    if pixels is None:
                        continue
                    retained[name] = RetainedEMImage(
                        pixels, self._view_grid(view), self._em_mode(), setup_name, self._em_outside_fov(name),
                    )
                view = replace(view, retained=retained[name])
            views.append(view)
        self.views = tuple(views)

    def _em_setup_matches(self, setup):
        if setup is None:
            return False
        if em_image(self.em.source, self.workspace, self.de_output) is None:
            return True
        identity = setup.details["input"]
        if identity == em_input_identity(self.em.source, self.workspace, self.de_source):
            return True
        linked = self._acquisition_for_image(self.em.source)
        # Older B0 preparation used the file hash of a portable acquisition copy.
        return (setup.field is not None and getattr(setup, "gradient", None) is None
                and linked is not None and linked.acquisition_origin is not None
                and identity == {"sha256": linked.source.metadata["source_sha256"], "dataset": linked.dataset})

    def _em_mode(self):
        return self.em.setup.mode if isinstance(self.em.setup, HDF5Setup) else "B0"

    def _em_source_path(self):
        source = self.de_source if self.em.source == "de" else self.em.source
        if source is not None and source != "re":
            return source.path
        return self.workspace.path if self.workspace else None

    def show_em_setup(self):
        self.em_setup_menu.popup(self.em_setup.mapToGlobal(self.em_setup.rect().bottomLeft()))

    def _pick_saved_em_setup(self):
        setup = self.em.setup
        source_path = self._em_source_path()
        if isinstance(setup, HDF5Setup) and self._em_setup_matches(setup):
            start = setup.path.parent
        else:
            start = source_path.parent if source_path else self.input_folder
        filename, _ = QFileDialog.getOpenFileName(self, "Open correction setup", str(start or ""), HDF5_SETUP_FILTER)
        if filename:
            self._open_em_setup_path(filename)

    def _open_em_setup_path(self, filename):
        self._submit("Reading distortion correction setup…", lambda: load_hdf5_setup(filename), self._em_setup_loaded)

    def _em_setup_loaded(self, setup):
        if not self._em_setup_matches(setup):
            source = self._em_source_path()
            name = setup.path.name if isinstance(setup, HDF5Setup) else setup.details_path.name
            raise ValueError(
                f"{name} belongs to a different input. "
                f"Choose the correction setup for {source.parent.name}/{source.name}."
            )
        old = self.em.setup
        if old is None or (old.field_sha256, old.details_sha256) != (setup.field_sha256, setup.details_sha256):
            self._invalidate_em()
        self.em = replace(self.em, setup=setup)
        self.dirty = True
        label = ("Exploratory B0" if setup.details.get("exploratory") and self._em_mode() == "B0"
                 else self._em_mode())
        self.status.setText(f"{label} setup loaded")

    def run_em(self):
        source, setup, output = self.em.source, self.em.setup, self.em.output
        image = em_image(source, self.workspace, self.de_output)
        if self.future is not None or image is None or not self._em_setup_matches(setup):
            return
        linked = self._acquisition_for_image(source)
        if (output is not None and output.qc["request"]["units"] == correction_units(image)
                and (self._em_mode() != "B0 then gradient"
                     or output.qc["request"].get("b0_gap_policy") == B0_GAP_POLICY)
                and (linked is None or not output.path.is_relative_to(self.cache)
                     or (output.adjacent_path is not None and output.adjacent_path.is_file()))):
            if not self._has_em_image():
                self._report_empty_em_result()
                return
            self.pin("Corrected")
            label = ("exploratory B0" if setup.details.get("exploratory") and self._em_mode() == "B0"
                     else self._em_mode())
            storage = "cached" if output.adjacent_path is None and output.path.is_relative_to(self.cache) else "saved"
            self._show_image_result(f"Reused {storage} {label} correction", output)
            return
        identity = em_input_identity(source, self.workspace, self.de_source)
        if setup.details["input"] != identity:
            # Use the verified original identity for the correction and session record.
            setup = replace(setup, details={**setup.details, "input": identity})
        acquisition = linked.source if linked else None
        real_only = source == "de" and self.de_output.normalization_qc["real_only"]
        def work():
            common = dict(real_only=real_only, automatic_acquisition=linked,
                          progress=self.de_status.put, remember=self.de_working_results.put)
            prepared = correction_image(image)
            if isinstance(setup, HDF5Setup) and setup.gradient is not None:
                return correct_gradient_em(prepared, identity, setup, self.cache, acquisition=acquisition,
                                           acquisition_path=linked.path if linked else None, **common)
            return correct_em(prepared, identity, setup, self.cache,
                              mask=acquisition.measured_mask if acquisition else None,
                              support_source=acquisition.metadata.get("support_source") if acquisition else None,
                              **common)

        self._submit("Validating distortion correction inputs…", work, self._em_corrected, correcting=True)

    def _em_corrected(self, output):
        if self.em.output is None or self.em.output.path != output.path:
            self._retain_em_tiles()
        self.em = replace(self.em, output=output)
        self.dirty = True
        if not self._has_em_image():
            self._report_empty_em_result()
            return
        self.pin("Corrected")
        label = f"{self._em_mode()} correction"
        if self._em_mode() == "B0" and self.em.setup.details.get("exploratory"):
            label = "Exploratory B0 correction"
        if output.adjacent_path is None and output.adjacent_error is None:
            message = f"Reused cached {label}" if output.reused else f"{label} cached"
        else:
            message = f"Reused saved {label}" if output.reused else f"{label} saved"
        self._show_image_result(message, output)

    def _report_empty_em_result(self):
        self.status.setText("No valid corrected voxels · See Correction QC")
        QTimer.singleShot(0, self, self.open_em_qc)

    def open_fov_boundaries(self):
        from shiboken6 import isValid

        from .fov_boundaries import prepare_fov_prediction
        from .fov_dialog import BoundaryDialog
        from .prepare_spds import load_native_spds_field, original_spds_sha256

        setup = self.em.setup
        if self.future is not None or not self._em_setup_matches(setup):
            return
        image = em_image(self.em.source, self.workspace, self.de_output)
        shape = image.data.shape if image is not None else None
        if (shape is None and self.workspace is not None
                and setup.details["input"] == em_input_identity("re", self.workspace, self.de_source)):
            shape = self.workspace.source.data.shape

        def prepare_plot():
            predict = prepare_fov_prediction(setup, shape)
            return predict, predict()

        def show(initial):
            predict, plot = initial

            def redraw(replacement):
                if isValid(dialog):
                    dialog.set_plot(replacement)
                self.status.clear()

            def submit_selection():
                if self.future is not None:
                    return
                timer.stop()
                previous = dialog.canvas.plot
                slices = dialog.canvas.slice_numbers_xyz
                if slices != previous.slice_numbers_xyz:
                    self._submit("Predicting FoV boundaries…", lambda: predict(slices, previous=previous), redraw)

            def update(_):
                if not timer.isActive():
                    timer.start()

            def load_spds():
                if self.future is not None:
                    QMessageBox.information(dialog, "FoV boundaries", "Wait for the current operation to finish.")
                    return
                timer.stop()
                name, _ = QFileDialog.getOpenFileName(
                    dialog, "Choose the original SPDS map", str(setup.path.parent), "SPDS MAT files (*.mat)",
                )
                if not name:
                    submit_selection()
                    return
                slices = dialog.canvas.slice_numbers_xyz

                def work():
                    native_spds = load_native_spds_field(name, setup.field, setup.details)
                    with_native = replace(setup, native_spds=native_spds)
                    prepared = prepare_fov_prediction(with_native, shape)
                    return with_native, prepared, prepared(slices)

                def loaded(result):
                    nonlocal setup, predict
                    setup, predict, replacement = result
                    redraw(replacement)

                self._submit("Loading original SPDS grid…", work, loaded)
                if slices != dialog.canvas.plot.slice_numbers_xyz:
                    update(slices)

            recoverable = setup.native_spds is None and original_spds_sha256(setup.field, setup.details)
            dialog = BoundaryDialog(self, plot, update, load_spds=load_spds if recoverable else None)
            timer = QTimer(dialog)
            timer.setInterval(30)
            timer.timeout.connect(submit_selection)
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.show()
            self.status.clear()

        self._submit("Predicting FoV boundaries…", prepare_plot, show)

    def open_em_qc(self):
        from .em_dialog import EMQCDialog, GradientQCDialog

        if self.em.output:
            original = saved_correction_image(
                self.em.source, self.workspace, self.de_source, self.de_output, self.em.output.qc["request"]["units"],
            )
            index = next((view.index for view in self.views
                          if view.object_name == "Corrected" and view.retained is None),
                         self.em.output.corrected.shape[0] // 2)
            if isinstance(self.em.output, GradientEMOutput):
                dialog = GradientQCDialog(self, original, self.em.output, index,
                                          setup=self.em.setup, orientation=self.orientation)
            else:
                dialog = EMQCDialog(self, original, self.em.output, index,
                                    exploratory=bool(self.em.setup.details.get("exploratory")),
                                    orientation=self.orientation)
            self.orientation_changed.connect(dialog.set_orientation)
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.show()

    def _view_grid(self, view):
        if view.retained is not None:
            return view.retained.grid
        name = view.object_name
        if name in ("K-space", "Image"):
            source = "re"
        elif name in ("DE input", "Denoised"):
            source = self.de_source
        elif name in ("EM input", "Corrected", "Field map"):
            source = self.de_source if self.em.source == "de" else self.em.source
        else:
            return None
        if source == "re":
            return ("acquisition",)
        if source is not None:
            return ("mrd_image", source.sha256, source.choice.series, source.choice.index)
        return None

    def _same_view_grid(self, first, second):
        grid = self._view_grid(first)
        return grid is not None and grid == self._view_grid(second)

    def pin(self, name, *, add_copy=False):
        volume = self.volume(name)
        if volume is None:
            return False
        if add_copy or all(view.object_name != name or view.retained is not None for view in self.views):
            quantitative = (name == "DE input" and isinstance(self.de_source, ImageSource)
                            and isinstance(self.de_source.image, QuantitativeImage))
            candidate = View(name, component="real") if quantitative else View(name)
            index = next((view.index for view in self.views
                          if view.linked and self._same_view_grid(candidate, view)), len(volume) // 2)
            self.views = (*self.views, replace(candidate, index=index))
            self.dirty = True
            self._refresh_views()
            if add_copy:
                self.viewer_scroll.reveal_latest()
                if self.viewer_mirror is not None:
                    self.viewer_mirror.reveal_latest()
            self.clear_views_button.setEnabled(self.future is None)
        return True

    def _change_slice(self, index, value):
        active = self.views[index]
        views = list(self.views)
        for i, view in enumerate(self.views):
            if i == index or (active.linked and view.linked
                              and self._same_view_grid(active, view)):
                views[i] = replace(view, index=value)
        self._update_tiles(views)

    def _link_changed(self, index, linked):
        current = self.views[index]
        value = current.index
        if linked:
            value = next((peer.index for i, peer in enumerate(self.views)
                          if i != index and peer.linked and self._same_view_grid(current, peer)),
                         value)
        views = list(self.views)
        views[index] = replace(current, index=value, linked=linked)
        self._update_tiles(views)

    def _change_orientation(self, transform):
        orientation = transform(self.orientation)
        save_viewer_orientation(orientation)
        if orientation != self.orientation:
            self.orientation = orientation
            self.dirty = True
            for index in range(len(self.views)):
                self._refresh_view(index)
            if self.normalization_qc is not None:
                self.normalization_qc.set_orientation(orientation)
            self.orientation_changed.emit(orientation)

    def _change_display(self, index, **settings):
        views = list(self.views)
        views[index] = replace(views[index], **settings)
        self._update_tiles(views)

    def _update_tiles(self, views):
        previous = self.views
        self.views = tuple(views)
        if self.views != previous:
            self.dirty = True
        for i, (before, after) in enumerate(zip(previous, self.views)):
            if before != after:
                self._refresh_view(i)

    def _remove_views(self, *names):
        self.views = tuple(view for view in self.views if view.object_name not in names)

    def clear_view(self, index):
        if 0 <= index < len(self.views):
            self.views = self.views[:index] + self.views[index + 1:]
            self.dirty = True
            self._refresh()

    def clear_views(self):
        if self.views:
            self.views = ()
            self.dirty = True
            self._refresh()

    def enlarge(self, index):
        if self.enlarged_dialog is not None:
            return
        view = self.views[index]
        volume = self._tile_volume(view)
        if volume is None:
            return
        parent = self.viewer_window if self.viewer_window and self.viewer_window.isActiveWindow() else self
        dialog = QDialog(parent)
        dialog.setWindowModality(Qt.ApplicationModal)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.finished.connect(self._close_enlarged_view)
        if isinstance(parent, QDialog):
            parent.finished.connect(dialog.close)
        dialog.setWindowTitle(KSPACE_LABEL if view.object_name == "K-space" else view.object_name)
        dialog.resize(QSize(760, 680))
        box = QVBoxLayout(dialog)
        canvas = Canvas(lambda item: False, lambda: None,
                        open_slices=lambda parent: self.open_slice_grid(index, parent))
        canvas.setAcceptDrops(False)
        box.addWidget(canvas, 1)
        controls = QHBoxLayout()
        slider = QSlider(Qt.Horizontal)
        slider.setRange(0, volume.shape[0] - 1)
        slider.setValue(view.index)
        slider.valueChanged.connect(lambda value: self._change_slice(index, value))
        controls.addWidget(slider, 1)
        display = DisplayMenu(lambda **settings: self._change_display(index, **settings))
        controls.addWidget(display)
        controls.addWidget(OrientationMenu(self._change_orientation))
        box.addLayout(controls)
        self.enlarged_dialog = dialog
        self.enlarged_view = index, canvas, display
        self._refresh_view(index)
        dialog.show()

    def _close_enlarged_view(self):
        self.enlarged_view = None
        self.enlarged_dialog = None

    def pick_export_image(self, name):
        pixels = self.volume(name)
        if pixels is None or self.future is not None:
            return
        stage, filename = IMAGE_EXPORTS[name]
        suggested = str(self.input_folder / filename) if self.input_folder is not None else filename
        chosen, _ = QFileDialog.getSaveFileName(
            self, f"Export {stage} image", suggested, ISMRMRD_FILTER, options=QFileDialog.DontConfirmOverwrite
        )
        if not chosen:
            return
        path = Path(chosen)
        if not path.suffix:
            path = path.with_suffix(".h5")

        correction = None
        if stage == "RE":
            acquisition = self.workspace
            image = self.workspace.result.non_denoised
            units, geometry, metadata = image.units, image.geometry, self.workspace.source.metadata
        elif stage == "DE":
            acquisition = self._acquisition_for_image("de")
            image = self.de_output.pair.output_image
            source = denoising_image(self.workspace, self.de_source)
            units, geometry, metadata = image.units, image.geometry, source.metadata
        else:
            acquisition = self._acquisition_for_image(self.em.source)
            details = self.em.setup.details
            units, metadata = self.em.output.qc["request"]["units"], {}
            geometry = ImageGeometry(affine_xyz_to_world_mm=details["affine_xyz_to_world_mm"],
                                     world_frame=details["world_frame"])
            if isinstance(self.em.output, GradientEMOutput):
                correction = self.em.output
        self._submit(
            "Exporting ISMRMRD image…",
            lambda: export_image(path, pixels, stage=stage, units=units, geometry=geometry,
                                 metadata=metadata, acquisition=acquisition, correction=correction),
            lambda _: self.status.setText("Image exported"),
        )

    def pick_save(self, after=None):
        if self.workspace is None and not any((self.de_source, self.de_settings, self.em.source, self.em.setup)):
            return
        chosen, _ = QFileDialog.getSaveFileName(self, "Name the new session folder", "Session.redeem",
                                               "REDEEM session (*.redeem)")
        if not chosen:
            return
        folder = Path(chosen)
        if folder.suffix.lower() != ".redeem":
            folder = folder.with_name(folder.name + ".redeem")
        workspace, views, orientation = self.workspace, self.views, self.orientation

        def done(_):
            self.dirty = self.views != views or self.orientation != orientation
            self.status.setText("Session saved")
            if after is not None and not self.dirty:
                after()

        source, settings, output, em = self.de_source, self.de_settings, self.de_output, self.em
        self._submit("Saving session…",
                     lambda: save_product_session(folder, workspace, views, source, settings, output, em,
                                                  orientation=orientation), done)

    def pick_load(self):
        chosen = QFileDialog.getExistingDirectory(self, "Open a REDEEM session folder")
        if chosen:
            self._submit("Opening session…",
                         lambda: load_product_session(Path(chosen), include_orientation=True,
                                                      default_orientation=None), self._loaded)

    def _loaded(self, data):
        self.status.clear()
        self._confirm(lambda: self._activate_session(data))

    def _activate_session(self, data):
        self._restore(*data)
        self.status.setText("Session restored")

    def _confirm(self, action):
        if not self.dirty:
            action()
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Unsaved session")
        dialog.setText("Keep the working files for this workspace?")
        save = dialog.addButton("Save session", QMessageBox.AcceptRole)
        keep = dialog.addButton("Keep working files", QMessageBox.ActionRole)
        discard = dialog.addButton("Discard working files", QMessageBox.DestructiveRole)
        dialog.addButton(QMessageBox.Cancel)
        dialog.setDefaultButton(keep)
        dialog.exec()
        clicked = dialog.clickedButton()
        if clicked is save:
            self.pick_save(after=action)
        elif clicked is keep:
            action()
        elif clicked is discard:
            try:
                if self.workspace is not None:
                    discard_result(self.workspace, self.cache)
                root = self.cache.resolve()
                while not self.de_working_results.empty():
                    path = self.de_working_results.get_nowait().resolve()
                    if path.parent not in (root / "de", root / "norm", root / "tyger", root / "em") or not path.is_relative_to(root):
                        raise ValueError("A DE result is outside the REDEEM desktop cache.")
                    if path.is_dir():
                        shutil.rmtree(path)
                action()
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "REDEEM", str(error))

    def _clear_workspace(self):
        self._restore(None, ())
        self.centralWidget().setFocus(Qt.OtherFocusReason)
        self.status.clear()

    def closeEvent(self, event):
        if self.allow_close:
            if self.enlarged_dialog is not None:
                self.enlarged_dialog.close()
            for dialog in tuple(self.slice_grids):
                dialog.close()
            if self.viewer_window is not None:
                self.viewer_window.close()
            if self.resource_window is not None:
                self.resource_window.close()
            if self.input_guide_window is not None:
                self.input_guide_window.close()
            self.worker.shutdown(wait=False)
            self.display_timer.stop()
            self.display_worker.shutdown(wait=False, cancel_futures=True)
            event.accept()
            return
        event.ignore()
        if self.future is not None:
            self.status.setText("Wait for the current task")
            return

        def close():
            self.allow_close = True
            QTimer.singleShot(0, self.close)

        self._confirm(close)


def main():
    from .startup import main as start_desktop

    return start_desktop()


def local_cache() -> Path:
    from PySide6.QtCore import QStandardPaths

    return Path(QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation)) / "REDEEM" / "desktop" / "work"
