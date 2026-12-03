"""Guided SNRAware setup using a site profile and the local resource catalogue."""

import os
from pathlib import Path
import shutil
from subprocess import TimeoutExpired
from threading import Event

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget,
)

from redeem.resources import ProfileConflictError, ProfileValidationError
from redeem.resources.access import run_probe

from .snraware_profile import read_site_profile, save_site_profile, ssh_site_logins


def tyger_sign_in(endpoint, *, cancel):
    """Use the local Tyger CLI interactive browser sign-in. Return status only."""
    executable = shutil.which("tyger.exe" if os.name == "nt" else "tyger")
    if executable is None:
        return "missing"
    return run_probe([executable, "login", endpoint], timeout=300, cancel=cancel).status


class ConnectSnrawareDialog(QDialog):
    FindSSH = 2

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Connect SNRAware")
        self.resize(490, 250)
        self.manager = parent
        self.profile = None
        self.identity = None
        self.future = None
        self.cancel = Event()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._finish)
        self.finished.connect(self._stop)

        box = QVBoxLayout(self)
        self.choose = QPushButton("Import REDEEM site profile…")
        self.choose.setAutoDefault(False)
        self.choose.clicked.connect(self._choose_profile)
        box.addWidget(self.choose)
        self.find_ssh = QPushButton("Find SNRAware on an SSH computer…")
        self.find_ssh.setAutoDefault(False)
        self.find_ssh.clicked.connect(lambda: self.done(self.FindSSH))
        box.addWidget(self.find_ssh)
        self.site = self._label()
        box.addWidget(self.site)

        self.ssh_form = QWidget()
        form = QFormLayout(self.ssh_form)
        self.login = QComboBox()
        self.login.setAccessibleName("SSH sign-in")
        self.login.currentIndexChanged.connect(self._refresh)
        form.addRow("SSH sign-in", self.login)
        self.username = QLineEdit()
        self.username.setAccessibleName("SSH username")
        self.username.textChanged.connect(self._refresh)
        form.addRow("SSH username", self.username)
        self.advanced = QCheckBox("Advanced")
        self.advanced.toggled.connect(self._refresh)
        form.addRow(self.advanced)
        self.key_row = QWidget()
        keys = QHBoxLayout(self.key_row)
        keys.setContentsMargins(0, 0, 0, 0)
        self.key_file = QLineEdit()
        self.key_file.setAccessibleName("SSH key file")
        self.key_file.setPlaceholderText("Blank uses the SSH agent")
        keys.addWidget(self.key_file)
        self.browse_key = QPushButton("Choose…")
        self.browse_key.setAutoDefault(False)
        self.browse_key.clicked.connect(self._choose_key)
        keys.addWidget(self.browse_key)
        form.addRow("SSH key file", self.key_row)
        self.ssh_fields = form
        box.addWidget(self.ssh_form)

        self.status = self._label(
            "A REDEEM site profile is an optional JSON file for an existing SSH computer or Tyger service. "
            "It is created separately from the Microsoft SNRAware installation."
        )
        box.addWidget(self.status)
        self.no_profile = QPushButton("I don’t have a profile")
        self.no_profile.setAutoDefault(False)
        self.no_profile.setCheckable(True)
        self.no_profile.toggled.connect(self._show_no_profile_help)
        box.addWidget(self.no_profile)
        self.no_profile_help = self._label(
            "<p><b>I have an SSH computer.</b> Choose <b>Find SNRAware on an SSH computer</b> above.</p>"
            "<p><b>I have access to a Tyger service.</b> Open <b>Compute resources</b> from the main window. "
            "Add or select the service, then choose <b>Add tool</b>. "
            "Enter the deployment details, save, and choose <b>Check access</b>.</p>"
            "<p><b>I installed SNRAware on this computer.</b> Run it separately using "
            '<a href="https://microsoft.github.io/SNRAware/#get-started">Microsoft’s SNRAware instructions</a>. '
            "REDEEM connects to SNRAware through SSH or Tyger.</p>"
            "<p><b>I need denoising now.</b> Choose <b>BM4D</b> under <b>DE → Method &amp; params</b>. "
            "It runs on this computer and needs no setup.</p>"
        )
        self.no_profile_help.setTextFormat(Qt.RichText)
        self.no_profile_help.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.no_profile_help.setOpenExternalLinks(True)
        box.addWidget(self.no_profile_help)
        box.addStretch()
        actions = QHBoxLayout()
        self.sign_in = QPushButton("Sign in")
        self.check = QPushButton("Save and check access")
        self.close_action = QPushButton("Close")
        for control, callback in (
            (self.sign_in, self._sign_in), (self.check, self._check_access), (self.close_action, self.reject),
        ):
            control.setAutoDefault(False)
            control.clicked.connect(callback)
            actions.addWidget(control)
        box.addLayout(actions)
        self._refresh()

    @staticmethod
    def _label(text=""):
        label = QLabel(text)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        return label

    def _show_no_profile_help(self):
        self._refresh()
        self.adjustSize()

    def _choose_profile(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import a REDEEM site profile", "", "REDEEM site profiles (*.json)")
        if not path:
            return
        store = self.manager.editor.store
        try:
            profile = read_site_profile(Path(path), local_root=store.path.parent, forbidden_roots=store.forbidden_roots)
        except OSError:
            self.status.setText("The site profile could not be opened.")
            return
        except ValueError as error:
            self.status.setText(str(error))
            return

        self.profile = profile
        tyger = profile.kind == "tyger"
        self.site.setText(f"{profile.name}\n{'Tyger' if tyger else 'SSH'} destination: {profile.endpoint}")
        self.login.clear()
        for auth in ssh_site_logins(self.manager.editor, profile):
            method = "SSH agent" if auth["provider"] == "ssh_agent" else "key file"
            self.login.addItem(f"{auth['username']} · {method} [{auth['id']}]", auth["id"])
        self.login.addItem("Use a new SSH sign-in", None)
        self.login.setCurrentIndex(0)
        self.username.clear()
        self.key_file.clear()
        self.advanced.setChecked(False)
        message = ("Select Sign in to open your browser, or check access with your current Tyger session."
                   if tyger else "Check access with a saved sign-in or your username and SSH agent.")
        self.status.setText(message)
        self._refresh()

    def _choose_key(self):
        file, _ = QFileDialog.getOpenFileName(self, "Choose your private SSH key file", self.key_file.text())
        if file:
            self.key_file.setText(file)

    def _refresh(self):
        busy = self.future is not None
        tyger = self.profile is not None and self.profile.kind == "tyger"
        ssh = self.profile is not None and not tyger
        needs_username = ssh and self.login.currentData() is None
        self.site.setVisible(self.profile is not None)
        self.find_ssh.setVisible(self.profile is None)
        self.no_profile.setVisible(self.profile is None)
        self.no_profile_help.setVisible(self.profile is None and self.no_profile.isChecked())
        self.choose.setEnabled(not busy)
        self.ssh_form.setVisible(ssh)
        self.ssh_form.setEnabled(not busy)
        self.ssh_fields.setRowVisible(self.login, self.login.count() > 1)
        self.ssh_fields.setRowVisible(self.username, needs_username)
        self.ssh_fields.setRowVisible(self.advanced, needs_username)
        self.ssh_fields.setRowVisible(self.key_row, needs_username and self.advanced.isChecked())
        self.sign_in.setVisible(tyger)
        self.sign_in.setEnabled(not busy)
        has_ssh_login = ssh and (not needs_username or bool(self.username.text().strip()))
        self.check.setEnabled(not busy and (tyger or has_ssh_login))
        self.close_action.setText("Cancel" if busy else "Close")
        self.close_action.setEnabled(not busy or not self.cancel.is_set())

    def _start(self, task, complete, message, *args):
        self.cancel = Event()
        self.complete = complete
        self.future = self.manager.worker.submit(task, *args, cancel=self.cancel)
        self.status.setText(message)
        self._refresh()
        self.timer.start()

    def _sign_in(self):
        if self.future is None and self.profile is not None and self.profile.kind == "tyger":
            self._start(tyger_sign_in, self._signed_in, "Signing in through your browser…", self.profile.endpoint)

    def _signed_in(self, outcome):
        messages = {
            "missing": "Install the Tyger CLI on this computer, then select Sign in again.",
            "passed": "Tyger sign-in finished. Save and check access to verify this connection.",
            "canceled": "Sign-in canceled.",
            "timeout": "Sign-in timed out. Select Sign in to try again.",
            "failed": "Tyger sign-in failed. Try again or follow your site's Tyger sign-in instructions.",
        }
        self.status.setText(messages.get(outcome, messages["failed"]))

    def _check_access(self):
        if self.future is not None or self.profile is None:
            return
        editor = self.manager.editor
        tyger = self.profile.kind == "tyger"
        auth_id = self.login.currentData()
        credentials = {}
        if not tyger:
            if auth_id:
                credentials = {"auth_id": auth_id}
            else:
                key_file = self.key_file.text().strip() if self.advanced.isChecked() else ""
                credentials = {"username": self.username.text().strip(), "identity_file": key_file or None}
        try:
            self.identity = save_site_profile(editor, self.profile, **credentials)
            operation = "snraware" if tyger else "snraware_public"
            choice = editor.saved_access_choice(self.identity, operation)
        except ProfileConflictError:
            self.status.setText("Compute resources changed in another window. Close this setup, select Reload and try again.")
            return
        except ProfileValidationError as error:
            messages = {
                "auth.username": "Enter a valid username for the SSH computer.",
                "auth.identity_file": "Choose a private key on this computer or leave the field blank to use the SSH agent.",
            }
            self.status.setText(messages.get(error.field, str(error)))
            return
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
            return

        self._start(self.manager.probe, lambda report: self._checked(report, choice), "Checking access…", choice)

    def _checked(self, report, choice):
        self.manager.reports.save(report)
        state = report.state(choice)
        details = " · ".join(f"{check.summary}: {check.status}" for check in report.checks)
        result = f"{state}\n{details}"
        if state == "Access failed":
            if self.profile.kind == "tyger":
                result += "\nSelect Sign in to start a session for this site and check again."
            else:
                result += "\nCheck your username, SSH agent or key, and the site's verified SSH host key."
        self.status.setText(result)

    def _finish(self):
        if not self.future.done():
            return
        self.timer.stop()
        future, self.future = self.future, None
        try:
            self.complete(future.result())
        except (OSError, ValueError, RuntimeError, TimeoutExpired):
            self.status.setText("The connection step could not complete. Try again.")
        self._refresh()

    def reject(self):
        if self.future is not None:
            self.cancel.set()
            self.status.setText("Canceling…")
            self._refresh()
            return
        super().reject()

    def _stop(self, *_):
        self.cancel.set()
        self.timer.stop()
