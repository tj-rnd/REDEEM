"""Guide the operator from gradient map sources to an acquisition-bound setup."""

import json
import os
from pathlib import Path
from urllib.parse import quote

from PySide6.QtCore import QIODevice, QSaveFile, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QInputDialog,
    QGridLayout, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton,
    QStackedWidget, QVBoxLayout, QWidget,
)

from .appearance import HDF5_SETUP_FILTER
from .comsol_dialog import MAP_FOLDER_KEY, scanner_map_preferences


PRESET_FORMAT = "redeem-scanner-gradient-preset"
PRESET_FILTER = "Scanner preset (*.json)"
PRESET_FOLDER_KEY = "scannerMaps/presetFolder"
GRADIENT_SET_GROUP = "scannerMaps/gradientSets"


def save_gradient_set(name, channels):
    """Store a named set of per-axis gains and scanner centers on this computer."""
    preferences = scanner_map_preferences()
    key = quote(name.casefold(), safe="")
    value = json.dumps({"name": name, "channels": channels}, allow_nan=False)
    preferences.setValue(f"{GRADIENT_SET_GROUP}/{key}", value)
    preferences.sync()
    if preferences.status() != preferences.Status.NoError:
        raise OSError("Could not save the gradient set in Desktop preferences.")


class GradientSetupDialog(QDialog):
    open_saved_requested = Signal()
    combine_saved_requested = Signal()
    import_requested = Signal()
    save_requested = Signal()
    spds_requested = Signal()
    registered_b0_requested = Signal()
    STEP_TITLES = ("Load gradient maps", "Choose the acquisition", "Set gains and offsets")

    def __init__(self, parent, scan_path, ismrmrd_filter, *, mode=None, offer_saved=False):
        super().__init__(parent)
        self.mode = mode
        self.setWindowTitle("Prepare B0 + gradient setup" if mode == "combined" else "Prepare gradient setup")
        self.resize(738, 345)
        self.scan_folder = str(scan_path.parent) if scan_path else ""
        self.map_folder = ""
        self.busy = False
        self.work_status = ""
        self.channels = []
        layout = QVBoxLayout(self)
        self.heading = QLabel()
        self.heading.setObjectName("section")
        layout.addWidget(self.heading)
        self.steps = QStackedWidget()
        layout.addWidget(self.steps, 1)
        self._build_maps_page(offer_saved)
        self._build_acquisition_page(scan_path, ismrmrd_filter)
        self._build_settings_page()

        self.save_status = QLabel()
        self.save_status.setObjectName("muted")
        self.save_status.setWordWrap(True)
        layout.addWidget(self.save_status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(5)
        self.progress.hide()
        layout.addWidget(self.progress)

        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.cancel = buttons.button(QDialogButtonBox.Cancel)
        self.back = buttons.addButton("Back", QDialogButtonBox.ActionRole)
        self.next = buttons.addButton("Next", QDialogButtonBox.ActionRole)
        self.save = buttons.addButton("Save EM setup…", QDialogButtonBox.ActionRole)
        self.save.setToolTip("Save this acquisition, maps, gains and offsets to a new HDF5 file.")
        self.back.clicked.connect(lambda: self._go_to(self.steps.currentIndex() - 1))
        self.next.clicked.connect(lambda: self._go_to(self.steps.currentIndex() + 1))
        self.save.clicked.connect(self.save_requested)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._go_to(0)

    def _page(self, hint):
        page = QWidget()
        self.steps.addWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        text = QLabel(hint)
        text.setWordWrap(True)
        layout.addWidget(text)
        return layout

    def _build_maps_page(self, offer_saved):
        hint = ("Open a saved setup or choose the gradient maps for this correction."
                if offer_saved else "Choose a scanner preset or gradient maps for this acquisition.")
        if self.mode == "combined":
            hint += " When using gradient maps directly, choose the B0 setup in Step 3."
        layout = self._page(hint)
        actions = QGridLayout()
        self.load_preset = QPushButton("Load scanner preset…")
        self.load_preset.clicked.connect(self._load_scanner_preset)
        self.scanner_maps = QPushButton("Load scanner folder…")
        self.scanner_maps.clicked.connect(self.load_scanner_maps)
        self.individual = QPushButton("Choose individual maps…")
        self.individual.clicked.connect(self._show_map_rows)
        self.import_comsol = QPushButton("Import COMSOL text…")
        self.import_comsol.clicked.connect(self.import_requested)
        choices = (
            (self.load_preset, "Reuse maps, gains and XYZ offsets from a preset such as scanner-gradient.json."),
            (self.scanner_maps, "Load the available Gx.npz, Gy.npz and Gz.npz files from one scanner folder."),
            (self.individual, "Pick one NPZ file for each scanner channel you want to use."),
            (self.import_comsol, "Convert a .txt or .dat export to Gx.npz, Gy.npz or Gz.npz."),
        )
        if self.mode == "combined":
            combine_saved = QPushButton("Combine saved B0 and gradient setups…")
            combine_saved.clicked.connect(self.combine_saved_requested)
            choices = ((combine_saved, "Use saved setups for the same acquisition, usually Gradient_setup.h5 and B0_setup.h5. "
                        "The default output is B0_gradient_setup.h5."), *choices)
        self.open_saved = None
        if offer_saved:
            kind = "B0 + gradient" if self.mode == "combined" else "gradient"
            self.open_saved = QPushButton(f"Open saved {kind} setup…")
            self.open_saved.clicked.connect(self.open_saved_requested)
            filename = "B0_gradient_setup.h5" if self.mode == "combined" else "Gradient_setup.h5"
            choices = ((self.open_saved, f"Open the setup for this acquisition, usually {filename}."), *choices)
        for row, (button, hint) in enumerate(choices):
            actions.addWidget(button, row, 0)
            label = QLabel(hint)
            label.setWordWrap(True)
            actions.addWidget(label, row, 1)
        actions.setColumnStretch(1, 1)
        layout.addLayout(actions)

        self.map_rows = QWidget()
        grid = QGridLayout(self.map_rows)
        grid.setContentsMargins(0, 6, 0, 0)
        grid.addWidget(QLabel("Use channel"), 0, 0)
        grid.addWidget(QLabel("Registered map"), 0, 1)
        grid.setColumnStretch(1, 1)
        self.map_inputs = []
        for row, name in enumerate("XYZ", 1):
            active = QCheckBox(name)
            active.setAccessibleName(f"Enable scanner {name} gradient")
            active.toggled.connect(self._refresh)
            grid.addWidget(active, row, 0)
            profile = self._file_button(
                f"Scanner {name} profile", "Gradient profile (*.npz)", "Choose map…", map_button=True)
            grid.addWidget(profile, row, 1)
            self.map_inputs.append((active, profile))
        layout.addWidget(self.map_rows)
        self.map_rows.hide()
        layout.addStretch()

    def _build_acquisition_page(self, scan_path, ismrmrd_filter):
        layout = self._page(
            "Select the original ISMRMRD k-space acquisition used in RE, usually scan.h5. "
            "The acquisition may be undersampled. EM uses a complex reconstruction or denoised image "
            "on the native grid and reads the original acquisition to verify the encoding."
        )
        files = QGridLayout()
        self.scan = self._file_button("ISMRMRD k-space acquisition", ismrmrd_filter, "Choose k-space file…", scan_path)
        files.addWidget(QLabel("Original k-space"), 0, 0)
        files.addWidget(self.scan, 0, 1)
        files.setColumnStretch(1, 1)
        layout.addLayout(files)

        grid_label = QLabel("Fourier grid")
        grid_label.setObjectName("section")
        layout.addWidget(grid_label)
        grid_help = QLabel(
            "The grid describes the native spatial frequencies, their signed scanner axes, "
            "and the encoded field-of-view position. EM uses it to map the gradient correction "
            "from scanner coordinates to the image’s native encoding."
        )
        grid_help.setWordWrap(True)
        layout.addWidget(grid_help)
        self.grid_source = QLabel()
        self.grid_source.setWordWrap(True)
        layout.addWidget(self.grid_source)

        actions = QHBoxLayout()
        self.encoding = self._file_button(
            "Fourier-grid JSON", "Fourier-grid JSON (*.json)", "Load Fourier-grid JSON…")
        actions.addWidget(self.encoding)
        self.reset_grid = QPushButton("Use grid from acquisition")
        self.reset_grid.clicked.connect(lambda: self._set_file(self.encoding, None))
        actions.addWidget(self.reset_grid)
        help_button = QPushButton("How to create a grid…")
        help_button.clicked.connect(self._open_grid_guide)
        actions.addWidget(help_button)
        actions.addStretch()
        layout.addLayout(actions)
        layout.addStretch()

    def _open_grid_guide(self):
        from .input_guide import InputGuide

        guide = InputGuide(self, page="GRADIENT_SETUP.md", section="how-to-create-the-fourier-grid")
        guide.setWindowTitle("Fourier grid for gradient correction")
        guide.exec()
        guide.deleteLater()

    def _build_settings_page(self):
        layout = self._page("Adjust the gain and scanner XYZ center for each enabled channel.")
        sets = QHBoxLayout()
        sets.addWidget(QLabel("Gradient set"))
        self.gradient_set = QComboBox()
        self.gradient_set.setAccessibleName("Gradient set")
        self.gradient_set.setToolTip("Apply the saved gains and offsets to the channels included in the set.")
        self.gradient_set.activated.connect(self._apply_gradient_set)
        sets.addWidget(self.gradient_set, 1)
        self.save_gradient_set = QPushButton("Save gradient set…")
        self.save_gradient_set.clicked.connect(self._save_gradient_set)
        sets.addWidget(self.save_gradient_set)
        layout.addLayout(sets)
        self._populate_gradient_sets()
        grid = QGridLayout()
        titles = ("Scanner channel", "Gain", "Center X (mm)", "Center Y (mm)", "Center Z (mm)")
        for column, title in enumerate(titles):
            grid.addWidget(QLabel(title), 0, column)
        self.map_labels = []
        for row, (active, profile) in enumerate(self.map_inputs, 1):
            label = QLabel(active.text())
            grid.addWidget(label, row, 0)
            self.map_labels.append(label)
            gain = QDoubleSpinBox()
            gain.setDecimals(6)
            gain.setRange(-1000, 1000)
            gain.setSingleStep(.01)
            gain.setValue(1)
            gain.setAccessibleName(f"Scanner {active.text()} gain")
            grid.addWidget(gain, row, 1)
            shifts = []
            for column, axis in enumerate("XYZ", 2):
                shift = QDoubleSpinBox()
                shift.setDecimals(4)
                shift.setRange(-10000, 10000)
                shift.setAccessibleName(f"Scanner {active.text()} map center, {axis} in mm")
                grid.addWidget(shift, row, column)
                shifts.append(shift)
            for field in (gain, *shifts):
                field.setEnabled(False)
                active.toggled.connect(field.setEnabled)
                field.valueChanged.connect(lambda _: self.gradient_set.setCurrentIndex(0))
            gain.valueChanged.connect(self._refresh)
            self.channels.append((active, profile, gain, shifts))
        layout.addLayout(grid)

        presets = QHBoxLayout()
        self.load_settings_preset = QPushButton("Load scanner preset…")
        self.load_settings_preset.clicked.connect(self._load_scanner_preset)
        presets.addWidget(self.load_settings_preset)
        self.save_preset = QPushButton("Save scanner preset…")
        self.save_preset.clicked.connect(self._save_scanner_preset)
        presets.addWidget(self.save_preset)
        hint = QLabel("Reuse maps, gains and XYZ offsets with a preset such as scanner-gradient.json.")
        hint.setWordWrap(True)
        presets.addWidget(hint, 1)
        layout.addLayout(presets)

        b0_controls = QWidget()
        b0_layout = QVBoxLayout(b0_controls)
        b0_layout.setContentsMargins(0, 0, 0, 0)
        correction = QHBoxLayout()
        correction.addWidget(QLabel("B0 setup (required)" if self.mode == "combined" else "B0 setup (optional)"))
        self.b0 = self._file_button("Saved B0 setup", HDF5_SETUP_FILTER, "Open saved B0 setup…")
        correction.addWidget(self.b0, 1)
        self.clear_b0 = QPushButton("Clear B0")
        self.clear_b0.clicked.connect(lambda: self.set_b0(None))
        correction.addWidget(self.clear_b0)
        b0_layout.addLayout(correction)
        if self.mode == "combined":
            self.b0_help = QLabel()
            self.b0_help.setWordWrap(True)
            b0_layout.addWidget(self.b0_help)
            self.b0_options = QWidget()
            sources = QGridLayout(self.b0_options)
            sources.setContentsMargins(0, 0, 0, 0)
            package = QPushButton("Package B0 NPZ and JSON…")
            package.clicked.connect(self.registered_b0_requested)
            spds = QPushButton("Prepare B0 from SPDS…")
            spds.clicked.connect(self.spds_requested)
            for row, (action, description) in enumerate((
                (package, "Use a registered B0 map (.npz) and matching acquisition details (.json). "
                 "The default output is correction.h5."),
                (spds, "Use an SPDS map (.mat) and its matching MaRGE acquisition from Step 2. "
                 "The default output is B0_setup.h5."),
            )):
                sources.addWidget(action, row, 0)
                text = QLabel(description)
                text.setWordWrap(True)
                sources.addWidget(text, row, 1)
            sources.setColumnStretch(1, 1)
            b0_layout.addWidget(self.b0_options)
        b0_controls.setVisible(self.mode != "gradient")
        layout.addWidget(b0_controls)
        self.stage = QLabel()
        layout.addWidget(self.stage)
        layout.addStretch()

    def _file_button(self, title, file_filter, placeholder, path=None, *, map_button=False):
        button = QPushButton()
        button.setAccessibleName(title)
        button.placeholder = placeholder
        self._set_file(button, path)

        def choose():
            name, _ = QFileDialog.getOpenFileName(
                self, f"Choose {title}", self.map_folder if map_button else self.scan_folder, file_filter)
            if not name:
                return
            path = Path(name)
            if map_button:
                self.map_folder = str(path.parent)
                axis = next(i for i, (_, profile) in enumerate(self.map_inputs) if profile is button)
                self.add_map(axis, path)
            else:
                self.scan_folder = str(path.parent)
                if button is self.b0:
                    self.set_b0(path)
                else:
                    self._set_file(button, path)

        button.clicked.connect(choose)
        return button

    def _set_file(self, button, path):
        button.path = path
        button.setText(path.name if path else button.placeholder)
        button.setToolTip(str(path) if path else "")
        self._refresh()

    def _show_map_rows(self):
        self.map_rows.show()
        self._refresh()

    def add_map(self, axis, path):
        active, profile = self.map_inputs[axis]
        self._set_file(profile, path)
        active.setChecked(True)
        self._show_map_rows()

    def load_scanner_maps(self):
        preferences = scanner_map_preferences()
        directory = QFileDialog.getExistingDirectory(
            self, "Choose a saved scanner map folder", preferences.value(MAP_FOLDER_KEY, "", type=str))
        if not directory:
            return
        paths = tuple(Path(directory) / f"G{axis.lower()}.npz" for axis in "XYZ")
        if not any(path.is_file() for path in paths):
            QMessageBox.information(self, "Scanner maps", "Choose a folder containing Gx, Gy or Gz NPZ maps.")
            return
        preferences.setValue(MAP_FOLDER_KEY, directory)
        self.map_folder = directory
        for path, (active, profile) in zip(paths, self.map_inputs, strict=True):
            exists = path.is_file()
            self._set_file(profile, path if exists else None)
            active.setChecked(exists)
        self._show_map_rows()

    def _populate_gradient_sets(self, selected=""):
        self.gradient_set.clear()
        self.gradient_set.addItem("Custom")
        preferences = scanner_map_preferences()
        preferences.beginGroup(GRADIENT_SET_GROUP)
        records = []
        for key in preferences.childKeys():
            try:
                data = json.loads(preferences.value(key, "", type=str))
                name, channels = data["name"], data["channels"]
                if isinstance(name, str) and name and isinstance(channels, dict) and channels:
                    records.append((name, channels))
            except (ValueError, TypeError, KeyError):
                continue
        for name, channels in sorted(records, key=lambda row: row[0].casefold()):
            self.gradient_set.addItem(name, channels)
            if name == selected:
                self.gradient_set.setCurrentIndex(self.gradient_set.count() - 1)

    def _apply_gradient_set(self, index):
        channels = self.gradient_set.itemData(index)
        if channels is None:
            return
        values = []
        try:
            for axis, row in channels.items():
                number = ("X", "Y", "Z").index(axis)
                gain, center = row["gain"], row["center_xyz_mm"]
                self._validate_gradient_values(number, gain, center)
                values.append((number, gain, center))
        except (ValueError, TypeError, KeyError):
            self.gradient_set.setCurrentIndex(0)
            self.set_work_state("The saved gradient set contains invalid values.", busy=False)
            return
        for axis, gain, center in values:
            _, _, gain_field, shifts = self.channels[axis]
            gain_field.setValue(gain)
            for box, value in zip(shifts, center, strict=True):
                box.setValue(value)
        self.gradient_set.setCurrentIndex(index)
        self.set_work_state(f"Applied gradient set {self.gradient_set.currentText()}.", busy=False)

    def _save_gradient_set(self):
        suggested = self.gradient_set.currentText() if self.gradient_set.currentIndex() > 0 else ""
        name, accepted = QInputDialog.getText(self, "Save gradient set", "Set name", text=suggested)
        name = name.strip()
        if not accepted or not name:
            return
        channels = {
            "XYZ"[axis]: {"gain": gain, "center_xyz_mm": center}
            for axis, _, gain, center in self.selections()[-1]
        }
        try:
            save_gradient_set(name, channels)
        except OSError as error:
            self.set_work_state(str(error), busy=False)
            return
        self._populate_gradient_sets(name)
        self.set_work_state(f"Saved gradient set {name}.", busy=False)

    def _save_scanner_preset(self):
        maps = self.selections()[-1]
        suggested = maps[0][1].parent / "scanner-gradient.json"
        name, _ = QFileDialog.getSaveFileName(self, "Save scanner preset", str(suggested), PRESET_FILTER)
        if not name:
            return
        path = Path(name)
        try:
            if not path.suffix:
                path = path.with_suffix(".json")
                if path.exists():
                    raise FileExistsError("Select the existing .json file by its full name to replace it.")
            if path.suffix.lower() != ".json":
                raise ValueError("Use a .json filename for the scanner preset.")
            channels = {}
            for axis, profile, gain, center in maps:
                try:
                    reference = Path(os.path.relpath(profile, start=path.parent)).as_posix()
                except ValueError:
                    # Windows cannot express a relative path across drives.
                    reference = str(profile)
                channels["XYZ"[axis]] = {"map": reference, "gain": gain, "center_xyz_mm": center}
            record = {"format": PRESET_FORMAT, "version": 1, "channels": channels}
            payload = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode("utf-8")
            target = QSaveFile(str(path))
            if not target.open(QIODevice.WriteOnly):
                raise OSError(target.errorString())
            if target.write(payload) != len(payload):
                target.cancelWriting()
                raise OSError(target.errorString())
            if not target.commit():
                raise OSError(target.errorString())
        except (OSError, ValueError) as error:
            self.set_work_state(f"Could not save scanner preset. {error}", busy=False)
            return
        scanner_map_preferences().setValue(PRESET_FOLDER_KEY, str(path.parent))
        self.set_work_state(f"Saved scanner preset {path.name}.", busy=False)

    def _load_scanner_preset(self):
        preferences = scanner_map_preferences()
        start = preferences.value(PRESET_FOLDER_KEY, "", type=str)
        if not start:
            start = self.map_folder or preferences.value(MAP_FOLDER_KEY, self.scan_folder, type=str)
        name, _ = QFileDialog.getOpenFileName(self, "Load scanner preset", start, PRESET_FILTER)
        if not name:
            return
        path = Path(name)
        try:
            selected = self._read_scanner_preset(path)
        except (OSError, ValueError) as error:
            self.set_work_state(f"Could not load scanner preset. {error}", busy=False)
            return

        for axis, (active, profile, gain, shifts) in enumerate(self.channels):
            map_path, scale, center = selected.get(axis, (None, 1., (0., 0., 0.)))
            self._set_file(profile, map_path)
            active.setChecked(map_path is not None)
            gain.setValue(scale)
            for box, value in zip(shifts, center, strict=True):
                box.setValue(value)
        preferences.setValue(PRESET_FOLDER_KEY, str(path.parent))
        self.map_folder = str(path.parent)
        self.gradient_set.setCurrentIndex(0)
        self._show_map_rows()
        self.set_work_state(f"Loaded scanner preset {path.name}.", busy=False)

    def _read_scanner_preset(self, path):
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if (not isinstance(record, dict) or record.get("format") != PRESET_FORMAT
                or type(record.get("version")) is not int or record["version"] != 1):
            raise ValueError("Choose a REDEEM scanner gradient preset (version 1).")
        channels = record.get("channels")
        if not isinstance(channels, dict) or not channels or channels.keys() - {"X", "Y", "Z"}:
            raise ValueError("The scanner preset must have at least one channel from X, Y and Z.")
        selected = {}
        for label, row in channels.items():
            axis = "XYZ".index(label)
            if not isinstance(row, dict) or not isinstance(row.get("map"), str):
                raise ValueError(f"Scanner {label} needs an NPZ map in the preset.")
            profile = path.parent / row["map"]
            if profile.suffix.lower() != ".npz" or not profile.is_file():
                raise ValueError(f"Scanner {label} map is missing or is not an NPZ file. Check {profile}.")
            gain, center = row.get("gain"), row.get("center_xyz_mm")
            self._validate_gradient_values(axis, gain, center)
            selected[axis] = (profile, gain, center)
        return selected

    def _validate_gradient_values(self, axis, gain, center):
        _, _, gain_field, offsets = self.channels[axis]
        if (not isinstance(center, list) or len(center) != 3
                or not all(type(value) in (int, float) and field.minimum() <= value <= field.maximum()
                           for field, value in zip((gain_field, *offsets), (gain, *center), strict=True))):
            raise ValueError(f"Scanner {'XYZ'[axis]} has an invalid gain or XYZ offset.")

    def _go_to(self, step):
        self.work_status = ""
        self.steps.setCurrentIndex(step)
        title = self.STEP_TITLES[step]
        if step == 0 and self.open_saved is not None:
            title = "Choose gradient maps or a saved setup"
        self.heading.setText(f"Step {step + 1} of 3 · {title}")
        self._refresh()

    def set_b0(self, path):
        self.work_status = ""
        self._set_file(self.b0, path)

    def set_work_state(self, text, *, busy):
        self.work_status = text
        self.busy = busy
        self.progress.setVisible(busy)
        self.steps.setEnabled(not busy)
        self._refresh()

    def reject(self):
        if not self.busy:
            super().reject()

    def _refresh(self):
        if not hasattr(self, "save"):
            return
        step = self.steps.currentIndex()
        selected = [(profile, gain) for active, profile, gain, _ in self.channels if active.isChecked()]
        maps_ready = bool(selected) and all(profile.path for profile, _ in selected)
        gains_ready = all(gain.value() != 0 for _, gain in selected)
        for label, (active, profile, _, _) in zip(self.map_labels, self.channels, strict=True):
            label.setText(f"{active.text()} · {profile.path.name}" if active.isChecked() and profile.path
                          else f"{active.text()} · Off")
        combined = self.mode == "combined" or self.b0.path is not None
        has_b0 = self.b0.path is not None
        b0_ready = not combined or has_b0
        self.clear_b0.setEnabled(has_b0)
        if self.mode == "combined":
            self.b0_options.setVisible(not has_b0)
            self.b0_help.setText(
                "B0 setup selected. Save EM setup will check it against the selected acquisition."
                if has_b0 else
                "Choose one B0 setup. Open a saved file such as B0_setup.h5 above, "
                "or use one of the options below to create it."
            )
        self.stage.setText("B0 followed by gradient correction" if combined else "Gradient correction only")
        self.back.setEnabled(step > 0 and not self.busy)
        self.cancel.setEnabled(not self.busy)
        self.next.setVisible(step < 2)
        self.save.setVisible(step == 2)
        self.next.setEnabled(not self.busy and (maps_ready if step == 0 else bool(self.scan.path)))
        self.reset_grid.setVisible(self.encoding.path is not None)
        self.grid_source.setText(
            f"Grid source · {self.encoding.path.name}" if self.encoding.path is not None else
            "Grid source · Automatic from the acquisition. For supported MaRGE conversions, "
            "REDEEM reads the verified grid from scan.h5. The companion conversion.json is the conversion receipt. "
            "Load a Fourier-grid JSON when your exporter supplies the grid separately."
        )
        self.save.setEnabled(not self.busy and bool(self.scan.path) and maps_ready and gains_ready and b0_ready)
        self.save_preset.setEnabled(not self.busy and maps_ready)
        self.save_gradient_set.setEnabled(not self.busy and bool(selected))
        tip = ""
        if step == 0 and not maps_ready:
            tip = "To create a setup, enable one or more channels and choose a map for each."
        elif step == 1 and not self.scan.path:
            tip = "Choose the ISMRMRD acquisition containing the original k-space to continue."
        elif step == 2 and not gains_ready:
            tip = "Enter a nonzero gain for each enabled channel."
        self.save_status.setText(self.work_status or tip)

    def selections(self):
        maps = tuple((axis, profile.path, gain.value(), tuple(shift.value() for shift in shifts))
                     for axis, (active, profile, gain, shifts) in enumerate(self.channels) if active.isChecked())
        return self.scan.path, self.encoding.path, self.b0.path, maps
