"""Edit the method, method parameters and configured compute binding."""

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QMessageBox, QSpinBox,
)

from .workspace import BART_PRIORS, METHODS, ReconstructionSettings


class ReconstructionDialog(QDialog):
    def __init__(self, parent, settings, bindings, *, fft_only=False):
        super().__init__(parent)
        self.setWindowTitle("Reconstruction settings")
        self.setMinimumWidth(385)
        self.settings = settings
        self.fft_only = fft_only
        self.bindings = {binding.binding["id"]: binding for binding in bindings}

        self.form = QFormLayout(self)
        self.method = QComboBox()
        for method, name in METHODS.items():
            if not fft_only or method == 'fft':
                self.method.addItem(name, method)
        self.form.addRow("Method", self.method)
        self.local = QLabel("This computer")
        self.form.addRow("Compute", self.local)
        self.binding = QComboBox()
        self.form.addRow("Compute binding", self.binding)
        self.iterations = QSpinBox()
        self.iterations.setRange(1, 1_000_000)
        self.form.addRow("Maximum iterations", self.iterations)
        self.tolerance = QLineEdit()
        self.form.addRow("Tolerance", self.tolerance)
        self.regularization = QLineEdit()
        self.form.addRow("Regularization", self.regularization)

        self.help_text = QLabel()
        self.help_text.setWordWrap(True)
        self.form.addRow(self.help_text)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.apply = buttons.button(QDialogButtonBox.Ok)
        self.apply.setText("Apply")
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        self.form.addRow(buttons)

        self.method.setCurrentIndex(max(0, self.method.findData(settings.method)))
        self.method.currentIndexChanged.connect(self._show_method)
        self.binding.currentIndexChanged.connect(self._update_apply)
        self._show_method()

    def _show_method(self):
        method = self.method.currentData()
        bart = method in BART_PRIORS
        pocs = method == "pocs"
        for row, visible in ((self.local, not bart), (self.binding, bart), (self.iterations, method != "fft"),
                             (self.tolerance, pocs), (self.regularization, bart)):
            self.form.setRowVisible(row, visible)
        current = self.settings if method == self.settings.method else None
        self.iterations.setValue(current.max_iterations if current and current.max_iterations else 100 if bart else 20)
        self.tolerance.setText(str(current.tolerance if current and pocs else 0.001))
        self.regularization.setText(str(current.regularization if current and bart else 0.01))

        if bart:
            self.binding.blockSignals(True)
            self.binding.clear()
            self.binding.addItem("Select a binding…" if self.bindings else "No configured BART binding", None)
            for binding_id, binding in self.bindings.items():
                self.binding.addItem(binding.label, binding_id)
            desired = self.binding.findData(self.settings.binding_id)
            if self.settings.binding_id and desired <= 0:
                self.binding.addItem(f"{self.settings.binding_id} (unavailable)", None)
                desired = self.binding.count() - 1
            if desired <= 0 and len(self.bindings) == 1:
                desired = 1
            self.binding.setCurrentIndex(max(0, desired))
            self.binding.blockSignals(False)
        self.help_text.setText(
            "Requires contiguous partial Fourier along the z encoding axis." if pocs else
            "Add an enabled BART binding in Resource Manager." if bart and not self.bindings else
            "Uses the selected binding when you run RE." if bart else
            "Uses the recorded MRD2 k-space grid. Missing readouts are zero-filled." if self.fft_only else
            "Centered unitary FFT. Missing readouts are zero-filled."
        )
        self._update_apply()

    def _update_apply(self):
        self.apply.setEnabled(self.method.currentData() not in BART_PRIORS or self.binding.currentData() is not None)

    def _apply(self):
        method = self.method.currentData()
        try:
            if method == "pocs":
                settings = ReconstructionSettings(
                    method=method, max_iterations=self.iterations.value(), tolerance=float(self.tolerance.text()),
                )
            elif method in BART_PRIORS:
                binding_id = self.binding.currentData()
                binding = self.bindings[binding_id]
                settings = ReconstructionSettings(
                    method=method, max_iterations=self.iterations.value(),
                    regularization=float(self.regularization.text()), binding_id=binding_id,
                    binding_sha256=binding.provenance()["configuration_sha256"],
                )
            else:
                settings = ReconstructionSettings()
        except (KeyError, ValueError) as error:
            QMessageBox.warning(self, "Reconstruction settings", str(error))
            return
        self.settings = settings
        self.accept()

