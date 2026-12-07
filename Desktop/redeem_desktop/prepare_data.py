"""Small standalone Prepare Data window."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
import sys

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from .appearance import HDF5_SETUP_FILTER, ISMRMRD_FILTER, STYLE, set_numeric_locale
from .comsol_dialog import COMSOLImportDialog, MAP_FOLDER_KEY, scanner_map_preferences


class PrepareData(QWidget):
    acquisition_saved = Signal(object)
    setup_saved = Signal(object)
    closed = Signal()

    def __init__(self, *, suggest_scan=lambda: None, context=None, use_em_setup=None):
        super().__init__()
        self.context = context
        self.suggest_scan = suggest_scan
        self.use_em_setup = use_em_setup
        self.converted_scan = None
        self.setWindowTitle("REDEEM Prepare Data")
        self.resize(735, 305)
        self.source = None
        self.kind = None
        self.can_convert = False
        self.format_window = None
        self.job = None
        self.job_dialog = None
        self.messages = SimpleQueue()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._check)

        layout = QVBoxLayout(self)
        acquisition = QGroupBox("1. Prepare k-space for RE")
        acquisition_layout = QVBoxLayout(acquisition)
        acquisition_help = QLabel(
            "Convert the acquisition .mat to ISMRMRD, then open scan.h5 under k-space in REDEEM."
        )
        acquisition_help.setWordWrap(True)
        acquisition_layout.addWidget(acquisition_help)
        source = QHBoxLayout()
        self.name = QLineEdit()
        self.name.setReadOnly(True)
        self.name.setPlaceholderText("Acquisition MAT file")
        self.name.setAccessibleName("Acquisition MAT file")
        source.addWidget(self.name, 1)
        self.choose = QPushButton("Choose acquisition MAT…")
        self.choose.clicked.connect(self.pick_source)
        source.addWidget(self.choose)
        acquisition_layout.addLayout(source)
        self.convert = QPushButton("Convert to ISMRMRD…")
        self.convert.setEnabled(False)
        self.convert.clicked.connect(self.pick_destination)
        acquisition_layout.addWidget(self.convert, 0, Qt.AlignRight)
        layout.addWidget(acquisition)

        correction = QGroupBox("2. Prepare a correction setup for EM")
        correction_layout = QVBoxLayout(correction)
        correction_actions = QGridLayout()
        self.open_saved = None
        row = 0
        if context == "b0" and use_em_setup is not None:
            self.open_saved = QPushButton("Open saved B0 setup…")
            self.open_saved.clicked.connect(self.pick_saved_b0_setup)
            saved_inputs = QLabel("Open the setup for this acquisition, usually B0_setup.h5.")
            saved_inputs.setWordWrap(True)
            correction_actions.addWidget(self.open_saved, row, 0)
            correction_actions.addWidget(saved_inputs, row, 1)
            row += 1

        self.package = QPushButton("Package a registered map…")
        self.package.clicked.connect(lambda: self.pick_em_setup())
        registered_inputs = QLabel("Use a registered B0 map (.npz) and matching acquisition details (.json). "
                                   "The default output is correction.h5.")
        registered_inputs.setWordWrap(True)
        correction_actions.addWidget(self.package, row, 0)
        correction_actions.addWidget(registered_inputs, row, 1)
        format_button = QPushButton("NPZ / JSON format")
        format_button.clicked.connect(self.show_map_format)
        correction_actions.addWidget(format_button, row, 2)
        row += 1

        self.spds = QPushButton("Prepare SPDS setup…")
        self.spds.clicked.connect(lambda: self.pick_spds_setup())
        spds_inputs = QLabel("Use an SPDS map (.mat) and the ISMRMRD scan from MaRGE conversion. "
                            "The default output is B0_setup.h5.")
        spds_inputs.setWordWrap(True)
        correction_actions.addWidget(self.spds, row, 0)
        correction_actions.addWidget(spds_inputs, row, 1)
        row += 1

        self.comsol = QPushButton("Import COMSOL text…")
        self.comsol.clicked.connect(lambda: self.pick_comsol_map())
        correction_actions.addWidget(self.comsol, row, 0)
        comsol_inputs = QLabel("Convert a raw .txt or .dat export and save a reusable scanner map")
        comsol_inputs.setWordWrap(True)
        correction_actions.addWidget(comsol_inputs, row, 1)
        row += 1

        self.gradient = QPushButton("Prepare gradient setup…")
        self.gradient.clicked.connect(lambda: self.pick_gradient_setup())
        correction_actions.addWidget(self.gradient, row, 0)
        gradient_inputs = QLabel("Step through map import or selection, acquisition, gains and offsets")
        gradient_inputs.setWordWrap(True)
        correction_actions.addWidget(gradient_inputs, row, 1)
        gradient_format = QPushButton("Gradient formats")
        gradient_format.clicked.connect(lambda: self.show_map_format(page="GRADIENT_SETUP.md"))
        correction_actions.addWidget(gradient_format, row, 2)
        correction_actions.setColumnStretch(1, 1)
        correction_layout.addLayout(correction_actions)

        correction_help = QLabel("Open saved correction setups (.h5) under EM setup in REDEEM.")
        correction_help.setWordWrap(True)
        correction_layout.addWidget(correction_help)
        layout.addWidget(correction)

        self.info = QLabel()
        self.info.setTextFormat(Qt.PlainText)
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.progress = QProgressBar()
        self.progress.setAccessibleName("Prepare Data progress")
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(5)
        progress_size = self.progress.sizePolicy()
        progress_size.setRetainSizeWhenHidden(True)
        self.progress.setSizePolicy(progress_size)
        self.progress.hide()
        layout.addWidget(self.progress)
        layout.addStretch(1)

        footer = QHBoxLayout()
        footnote = QLabel("Supported MaRGE exports include Cartesian STIRLLR, RARE, RARE PyPulseq and RARE PyPulseq Poisson.")
        footnote.setObjectName("muted")
        footnote.setStyleSheet("font-size: 11px;")
        footnote.setWordWrap(True)
        footer.addWidget(footnote, 1)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)
        footer.addWidget(self.close_button)
        layout.addLayout(footer)

        if context == "acquisition":
            self.setWindowTitle("Convert acquisition to ISMRMRD")
            self.resize(660, 200)
            acquisition.setTitle("MaRGE acquisition")
            acquisition_help.setText("Choose a MaRGE MAT acquisition and click Convert to ISMRMRD to open it in RE.")
            correction.hide()
        elif context == "b0":
            self.setWindowTitle("Prepare B0 setup")
            self.resize(660, 235)
            acquisition.hide()
            correction.setTitle("Choose the B0 setup source")
            correction_help.setText("A matching setup opens in EM automatically.")
            for widget in (self.comsol, comsol_inputs, self.gradient, gradient_inputs, gradient_format, footnote):
                widget.hide()

    def show_map_format(self, *, page="EM_SETUP_FORMAT.md"):
        if self.format_window is not None and self.format_page != page:
            self.format_window.close()
            self.format_window.deleteLater()
            self.format_window = None
        if self.format_window is None:
            from .input_guide import InputGuide

            self.format_window = InputGuide(self, page=page)
            self.format_page = page
        self.format_window.show()
        self.format_window.raise_()
        self.format_window.activateWindow()

    def pick_source(self):
        start = str(self.source.parent) if self.source else ""
        name, _ = QFileDialog.getOpenFileName(self, "Choose the acquisition MAT file", start, "MAT files (*.mat)")
        if not name:
            return
        self.source = Path(name)
        self.kind = None
        self.can_convert = False
        self.name.setText(name)

        def inspect():
            from .prepare_marge import ACQUISITION_KINDS, inspect_mat

            kind, status = inspect_mat(self.source)
            return kind, status, kind in ACQUISITION_KINDS

        self._start("Inspecting export…", inspect, self._inspected)

    def pick_destination(self):
        name = QFileDialog.getExistingDirectory(self, "Choose a parent folder for the conversion")
        if not name:
            return
        target = Path(name) / self.source.stem

        def convert():
            from .prepare_marge import convert_marge

            return convert_marge(self.source, target, self.kind)

        self._start("Converting and checking ISMRMRD readback…", convert, lambda info: self._converted(target, info))

    def pick_saved_b0_setup(self):
        scan = self.suggest_scan()
        folder = str(scan.parent) if scan is not None else ""
        name, _ = QFileDialog.getOpenFileName(self, "Open saved B0 setup", folder, HDF5_SETUP_FILTER)
        if name:
            self._load_b0_setup(Path(name))

    def _load_b0_setup(self, path, *, saved=False):
        def read():
            from .em_hdf5 import load_hdf5_setup

            setup = load_hdf5_setup(path)
            if setup.mode != "B0":
                raise ValueError("Choose a B0-only setup, or use Open saved EM setup for a setup with gradients.")
            return setup

        def apply(setup):
            try:
                self.use_em_setup(setup)
            except ValueError as error:
                if saved:
                    raise ValueError(f"Saved {path.name}. {error}") from error
                raise
            QTimer.singleShot(0, self, self.close)

        self._start("Checking B0 setup against the EM input…", read, apply)

    def pick_spds_setup(self, *, wizard=None):
        parent = wizard or self
        if self.kind == "spds":
            field = self.source
        else:
            start = str(self.source.parent) if self.source else ""
            name, _ = QFileDialog.getOpenFileName(parent, "Choose the SPDS map", start, "SPDS MAT files (*.mat)")
            if not name:
                return
            field = Path(name)
        if wizard is not None:
            scan = wizard.scan.path
        else:
            suggested = self.converted_scan or self.suggest_scan() or field.parent
            name, _ = QFileDialog.getOpenFileName(
                self, "Choose the ISMRMRD scan used for RE", str(suggested), ISMRMRD_FILTER)
            if not name:
                return
            scan = Path(name)

        def prepare():
            from .prepare_spds import prepare_spds_setup

            return prepare_spds_setup(field, scan, include_native=True)

        self._start("Preparing the SPDS map on the scan grid…", prepare,
                    lambda setup: self._save_spds_setup(scan, *setup, wizard=wizard), dialog=wizard)

    def _save_spds_setup(self, scan, field, details, native_spds, *, wizard=None):
        from .em_hdf5 import save_hdf5_setup

        self.progress.hide()
        self.info.setText("Map prepared. Choose where to save the correction setup.")
        destination = self._setup_destination(scan.with_name("B0_setup.h5"), parent=wizard)
        if destination is None:
            self.info.setText("Save cancelled.")
            if wizard is not None:
                wizard.set_work_state("Save cancelled.", busy=False)
            return
        self._start("Saving and checking correction setup…",
                    lambda: save_hdf5_setup(field, details, destination, native_spds=native_spds),
                    lambda _: self._b0_saved(
                        destination, wizard, f"\n{field.valid_mask.mean():.1%} field coverage. Exploratory B0 setup."),
                    dialog=wizard)

    def _setup_destination(self, suggested, *, parent=None):
        owner = parent or self
        base = suggested
        while True:
            number = 2
            while suggested.exists() or suggested.is_symlink():
                suggested = base.with_stem(f"{base.stem}_{number}")
                number += 1
            name, _ = QFileDialog.getSaveFileName(
                owner, "Save a new correction setup", str(suggested), HDF5_SETUP_FILTER,
                options=QFileDialog.Option.DontConfirmOverwrite,
            )
            if not name:
                return None
            path = Path(name)
            if not path.suffix:
                path = path.with_suffix(".h5")
            if not path.exists() and not path.is_symlink():
                return path
            QMessageBox.warning(owner, "Choose a new filename",
                                f"{path.name} already exists. Use a new filename for the EM setup.")
            base = suggested = path

    def pick_em_setup(self, *, wizard=None):
        parent = wizard or self
        field, _ = QFileDialog.getOpenFileName(parent, "Choose a prepared B0 map", "", "Prepared B0 map (*.npz)")
        if not field:
            return
        start = Path(field).parent
        details, _ = QFileDialog.getOpenFileName(parent, "Choose the matching acquisition details",
                                                 str(start), "Acquisition details (*.json)")
        if not details:
            return
        destination = self._setup_destination(start / "correction.h5", parent=parent)
        if destination is None:
            return

        def package():
            from .em_hdf5 import package_prepared_setup

            return package_prepared_setup(field, details, destination)

        self._start("Packaging prepared correction setup…", package,
                    lambda _: self._b0_saved(destination, wizard), dialog=wizard)

    def _b0_saved(self, destination, wizard, note=""):
        if wizard is not None:
            wizard.set_b0(destination)
            return
        if self.open_saved is not None:
            self._load_b0_setup(destination, saved=True)
            return
        self.info.setText(f"Saved {destination}{note}\nOpen it in REDEEM under EM setup.")
        self.setup_saved.emit(destination)

    def pick_comsol_map(self, wizard=None):
        dialog = COMSOLImportDialog(wizard or self, offer_saved=wizard is None)
        if wizard is not None:
            next_axis = next((axis for axis, (_, profile) in enumerate(wizard.map_inputs) if not profile.path), 0)
            dialog.channel.setCurrentIndex(next_axis)
        result = dialog.exec()
        if result == dialog.USE_SAVED_MAPS:
            self.pick_gradient_setup(load_saved_maps=True)
            return
        if result != dialog.DialogCode.Accepted:
            return
        preferences = scanner_map_preferences()
        folder = QFileDialog.getExistingDirectory(
            wizard or self, "Choose or create a folder for this scanner's maps",
            preferences.value(MAP_FOLDER_KEY, "", type=str))
        if not folder:
            return
        source = dialog.source
        settings = dialog.selections()
        coil = "XYZ"[settings["axis"]]
        destination = Path(folder) / f"G{coil.lower()}.npz"

        def saved(record):
            preferences.setValue(MAP_FOLDER_KEY, folder)
            summary = f"Saved {destination}\nReference slope {record['signed_slope_t_per_m'] * 1000:.5g} mT/m."
            self.info.setText(summary)
            if wizard is not None:
                wizard.add_map(settings["axis"], destination)
                wizard.set_work_state(
                    f"Added {destination.name}. Import another coil or click Next.", busy=False)
            else:
                self.info.setText(summary + "\nUse this folder in Prepare gradient setup.")

        def import_map():
            from .comsol_import import import_comsol_profile

            return import_comsol_profile(source, destination, progress=self.messages.put, **settings)

        self._start("Importing COMSOL scanner map…", import_map, saved, dialog=wizard)

    def pick_gradient_setup(self, scan=None, *, load_saved_maps=False, mode=None):
        if self.job is not None:
            return
        from .gradient_dialog import GradientSetupDialog

        dialog = GradientSetupDialog(
            self, scan or self.converted_scan or self.suggest_scan(), ISMRMRD_FILTER,
            mode=mode, offer_saved=self.use_em_setup is not None,
        )
        dialog.open_saved_requested.connect(lambda: self._pick_saved_gradient_setup(dialog))
        dialog.combine_saved_requested.connect(lambda: self._pick_saved_combination(dialog))
        dialog.import_requested.connect(lambda: self.pick_comsol_map(dialog))
        dialog.save_requested.connect(lambda: self._save_gradient_setup(dialog))
        dialog.spds_requested.connect(lambda: self.pick_spds_setup(wizard=dialog))
        dialog.registered_b0_requested.connect(lambda: self.pick_em_setup(wizard=dialog))
        if load_saved_maps:
            QTimer.singleShot(0, dialog, dialog.load_scanner_maps)
        dialog.exec()

    def _pick_saved_gradient_setup(self, dialog):
        title = dialog.open_saved.text().removesuffix("…")
        name, _ = QFileDialog.getOpenFileName(dialog, title, dialog.scan_folder, HDF5_SETUP_FILTER)
        if not name:
            return
        combined = dialog.mode == "combined"
        expected_mode = "B0 then gradient" if combined else "Gradient"
        kind = "B0 + gradient" if combined else "gradient-only"

        def read():
            from .em_hdf5 import load_hdf5_setup

            setup = load_hdf5_setup(name)
            if setup.mode != expected_mode:
                raise ValueError(f"Choose a saved {kind} setup.")
            return setup

        def apply(setup):
            self.use_em_setup(setup)
            dialog.accept()

        self._start("Checking saved setup against the EM input…", read, apply, dialog=dialog)

    def _pick_saved_combination(self, dialog):
        name, _ = QFileDialog.getOpenFileName(
            dialog, "Choose the saved gradient-only setup", dialog.scan_folder, HDF5_SETUP_FILTER,
        )
        if not name:
            return
        gradient_path = Path(name)
        b0, _ = QFileDialog.getOpenFileName(
            dialog, "Choose the saved B0-only setup", str(gradient_path.parent), HDF5_SETUP_FILTER,
        )
        if not b0:
            return

        def combine():
            from .em_hdf5 import combine_setup, load_hdf5_setup

            saved = load_hdf5_setup(gradient_path)
            if saved.mode != "Gradient":
                raise ValueError("Choose a saved gradient-only setup.")
            return combine_setup(b0, saved.details, saved.gradient, include_native=True)

        def save(combined):
            from .em_hdf5 import save_hdf5_setup

            destination = self._setup_destination(gradient_path.with_name("B0_gradient_setup.h5"), parent=dialog)
            if destination is None:
                return
            field, details, gradient, native_spds = combined
            self._start("Saving and checking the combined setup…",
                        lambda: save_hdf5_setup(field, details, destination,
                                                gradient=gradient, native_spds=native_spds),
                        lambda _: self._gradient_setup_saved(destination, dialog), dialog=dialog)

        self._start("Checking the saved B0 and gradient setups…", combine, save, dialog=dialog)

    def _save_gradient_setup(self, dialog):
        scan, encoding, b0, maps = dialog.selections()
        filename = "B0_gradient_setup.h5" if b0 else "Gradient_setup.h5"
        destination = self._setup_destination(scan.with_name(filename), parent=dialog)
        if destination is None:
            return

        def save():
            from .em_hdf5 import combine_setup, save_hdf5_setup
            from .gradient_setup import prepare_gradient_setup

            details, gradient = prepare_gradient_setup(scan, encoding, maps)
            field = native_spds = None
            if b0 is not None:
                field, details, gradient, native_spds = combine_setup(b0, details, gradient, include_native=True)
            save_hdf5_setup(field, details, destination, gradient=gradient, native_spds=native_spds)

        self._start("Checking and saving gradient correction setup…", save,
                    lambda _: self._gradient_setup_saved(destination, dialog), dialog=dialog)

    def _gradient_setup_saved(self, destination, dialog):
        self.info.setText(f"Saved {destination}. Open it in REDEEM under EM setup.")
        dialog.accept()
        self.setup_saved.emit(destination)

    def _inspected(self, summary):
        self.kind, message, self.can_convert = summary
        if self.kind == "spds":
            message += "\nChoose Prepare SPDS setup with the ISMRMRD scan used for RE."
        self.info.setText(message)

    def _converted(self, folder, record):
        self.converted_scan = folder / "scan.h5"
        rows = record["measured_readouts"]
        message = f"Saved scan.h5 and conversion.json in {folder}\n{rows:,} acquired readouts verified."
        if record["noise_readouts"]:
            message += f" {record['noise_readouts']} noise readouts embedded."
        if reason := record.get("noise_omission_reason"):
            message += f"\nNoise measurements omitted. {reason}"
        self.info.setText(message)
        self.acquisition_saved.emit(self.converted_scan)

    def _start(self, status, work, finished, *, dialog=None):
        self.finished = finished
        self.job_dialog = dialog
        self.info.setText(status)
        if dialog is not None:
            dialog.set_work_state(status, busy=True)
        self.choose.setEnabled(False)
        self.package.setEnabled(False)
        if self.open_saved is not None:
            self.open_saved.setEnabled(False)
        self.spds.setEnabled(False)
        self.gradient.setEnabled(False)
        self.comsol.setEnabled(False)
        self.convert.setEnabled(False)
        self.close_button.setEnabled(False)
        self.progress.show()
        self.job = self.worker.submit(work)
        self.timer.start()

    def _check(self):
        while not self.messages.empty():
            message = self.messages.get_nowait()
            self.info.setText(message)
            if self.job_dialog is not None:
                self.job_dialog.set_work_state(message, busy=True)
        if not self.job.done():
            return
        self.timer.stop()
        job, self.job = self.job, None
        dialog, self.job_dialog = self.job_dialog, None
        try:
            result = job.result()
            if dialog is not None:
                dialog.set_work_state("", busy=False)
            self.finished(result)
        except (OSError, ValueError, RuntimeError, NotImplementedError) as error:
            self.info.setText(str(error))
            if dialog is not None:
                dialog.set_work_state(str(error), busy=False)
        finally:
            if self.job is None:
                self.progress.hide()
                self.choose.setEnabled(True)
                self.package.setEnabled(True)
                if self.open_saved is not None:
                    self.open_saved.setEnabled(True)
                self.spds.setEnabled(True)
                self.gradient.setEnabled(True)
                self.comsol.setEnabled(True)
                self.convert.setEnabled(self.can_convert)
                self.close_button.setEnabled(True)

    def closeEvent(self, event):
        if self.job is not None:
            event.ignore()
            return
        self.worker.shutdown(wait=False)
        super().closeEvent(event)
        self.closed.emit()


def main():
    qt = QApplication(sys.argv)
    set_numeric_locale()
    qt.setStyle("Fusion")
    qt.setStyleSheet(STYLE)
    window = PrepareData()
    window.show()
    return qt.exec()


if __name__ == "__main__":
    raise SystemExit(main())
