"""Controls for importing a COMSOL field as a persistent scanner map."""

from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QLabel, QPushButton, QVBoxLayout,
)

MAP_FOLDER_KEY = "scannerMaps/folder"


def scanner_map_preferences():
    return QSettings("REDEEM", "Desktop")


class COMSOLImportDialog(QDialog):
    USE_SAVED_MAPS = 2

    def __init__(self, parent, *, offer_saved=True):
        super().__init__(parent)
        self.setWindowTitle("Import COMSOL text")
        self.source = None
        layout = QVBoxLayout(self)
        hint = QLabel("Choose a COMSOL export (.txt or .dat), confirm the coil and frame, "
                      "then choose where to save the reusable map.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        self.file = QPushButton("Choose COMSOL text…")
        self.file.clicked.connect(self._choose)
        form.addRow("Export", self.file)
        self.channel = QComboBox()
        self.channel.addItems(("X", "Y", "Z"))
        form.addRow("Driven scanner coil", self.channel)
        self.field = QComboBox()
        self.field.addItems(("Bx", "By", "Bz"))
        self.field.setCurrentText("By")
        form.addRow("COMSOL field parallel to B₀", self.field)
        self.directions = []
        for coord in "XYZ":
            direction = QComboBox()
            direction.addItems([sign + axis for axis in "XYZ" for sign in "+-"])
            direction.setCurrentText("+" + coord)
            direction.currentIndexChanged.connect(self._refresh)
            form.addRow(f"Scanner {coord} in COMSOL", direction)
            self.directions.append(direction)
        self.spacing = QDoubleSpinBox()
        self.spacing.setRange(.1, 1000.)
        self.spacing.setValue(2.)
        self.spacing.setSuffix(" mm")
        form.addRow("Grid spacing for scattered samples", self.spacing)
        self.radius = QDoubleSpinBox()
        self.radius.setRange(.1, 1000.)
        self.radius.setValue(40.)
        self.radius.setSuffix(" mm")
        form.addRow("Central reference fit radius", self.radius)
        layout.addLayout(form)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.save = self.buttons.button(QDialogButtonBox.Save)
        self.save.setText("Choose scanner folder…")
        self.use_saved = self.buttons.addButton("Use saved scanner maps…", QDialogButtonBox.ActionRole)
        self.use_saved.clicked.connect(lambda: self.done(self.USE_SAVED_MAPS))
        self.use_saved.setVisible(offer_saved)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._refresh()

    def _choose(self):
        current = str(self.source.parent) if self.source else ""
        name, _ = QFileDialog.getOpenFileName(self, "Choose COMSOL field export", current, "COMSOL text (*.txt *.dat)")
        if name:
            self.source = Path(name)
            self.file.setText(self.source.name)
            self._refresh()

    def _refresh(self):
        if hasattr(self, "save"):
            self.save.setEnabled(self.source is not None and
                                 len({field.currentText()[1] for field in self.directions}) == 3)

    def selections(self):
        return dict(axis=self.channel.currentIndex(), component=self.field.currentText(),
                    scanner_axes_in_comsol=tuple(field.currentText() for field in self.directions),
                    spacing_mm=self.spacing.value(), fit_radius_mm=self.radius.value())
