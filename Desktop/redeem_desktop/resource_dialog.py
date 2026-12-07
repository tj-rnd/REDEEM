"""Desktop compute resources editor using the shared, revisioned profile store."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import re
from threading import Event

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QInputDialog, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)
from shiboken6 import delete, isValid

from redeem.resource_gui.model import ProfileEditor, fields_for, form_values, key, record_from_form, template
from redeem.resources import AccessReportStore, ProfileConflictError, ProfileValidationError, check_access, configured_store
from redeem.resources.validation import compatible_runtimes


COMPUTERS = {
    "local_bart": "BART on this computer", "ssh": "SSH computer", "tyger": "Tyger service",
    "ssh_bart": "SSH computer", "ssh_snraware": "SSH computer",
}
TOOLS = {
    "local_bart": ("BART", "bart_cs"), "ssh_bart": ("BART", "bart_cs"),
    "ssh_snraware": ("SNRAware", "snraware_public"), "tyger": ("SNRAware on Tyger", "snraware"),
}
RUNTIME_LABELS = {
    "runtime.executable": "Executable or launcher", "runtime.source": "Remote source folder",
    "runtime.model": "Remote model file", "runtime.model_name": "Model size",
    "runtime.remote_root": "Remote work folder", "runtime.temporary_root": "Local work folder",
    "runtime.run_root": "Local job records", "runtime.source_commit": "Source commit (40 hex)",
    "runtime.model_sha256": "Model SHA-256 (64 hex)", "runtime.model_path": "Model path inside container",
    "runtime.runtime_python": "Python path inside container",
}
FIELD_HINTS = {
    "runtime.source_commit": "40 lowercase hexadecimal characters",
    "runtime.model_sha256": "64 lowercase hexadecimal characters",
    "runtime.model_path": "/path/to/model inside the container",
    "runtime.runtime_python": "/path/to/python inside the container",
}


def _unused_id(editor, kind, name):
    stem = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:56].rstrip("-") or kind
    if not stem[0].isalpha():
        stem = f"{kind}-{stem}"[:56]
    used = {r["id"] for r in editor.catalogue if r["record_type"] == kind}
    candidate, suffix = stem, 2
    while candidate in used:
        candidate = f"{stem}-{suffix}"
        suffix += 1
    return candidate


def _tool_title(binding):
    runtime = binding["runtime"]
    title = TOOLS[runtime["kind"]][0]
    if runtime["kind"] == "ssh_snraware":
        return f"{title} {runtime['model_name'].capitalize()}"
    if runtime["kind"] == "ssh_bart":
        return f"{title} · GPU" if runtime["gpu_device"] is not None else f"{title} · CPU"
    return title


class _Settings(QDialog):
    def __init__(self, parent, title, save):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(560, 470)
        self.save_record = save
        box = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        self.form = QFormLayout(panel)
        scroll.setWidget(panel)
        box.addWidget(scroll, 1)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setTextFormat(Qt.PlainText)
        box.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.save_button = buttons.button(QDialogButtonBox.Save)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)

    def run(self):
        try:
            return self.exec()
        finally:
            # Release the form and its callbacks while the ResourceManager is still alive.
            if isValid(self):
                delete(self)

    def _save(self):
        try:
            self.save_record()
        except ProfileConflictError:
            self.error.setText("The catalogue changed in another window. Cancel, select Reload and review the latest settings.")
        except ProfileValidationError as error:
            title = RUNTIME_LABELS.get(error.field, error.field.split(".")[-1].replace("_", " ").capitalize())
            self.error.setText(f"Check the {title} field.")
        except (OSError, ValueError) as error:
            self.error.setText(str(error))
        else:
            self.accept()

    def choice(self, title, options):
        field = QComboBox()
        for text, value in options:
            field.addItem(text, value)
        field.setAccessibleName(title)
        self.form.addRow(title, field)
        return field

    def text(self, title, value=""):
        field = QLineEdit(value)
        field.setAccessibleName(title)
        self.form.addRow(title, field)
        return field

    def message(self, value):
        explanation = QLabel(value)
        explanation.setWordWrap(True)
        explanation.setTextFormat(Qt.PlainText)
        self.form.addRow(explanation)
        return explanation


class ResourceManager(QDialog):
    def __init__(self, parent=None, *, store=None, reports=None, probe=check_access):
        super().__init__(parent, Qt.Window | Qt.WindowCloseButtonHint | Qt.WindowMinMaxButtonsHint)
        self.setWindowTitle("Compute resources")
        self.resize(760, 480)
        self.setMinimumSize(580, 340)
        self.editor = ProfileEditor(store if store is not None else configured_store())
        self.reports = reports if reports is not None else AccessReportStore(forbidden_roots=self.editor.store.forbidden_roots)
        self.probe = probe
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.cancel = Event()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._finish_check)
        self.finished.connect(self._shutdown)

        box = QVBoxLayout(self)
        setup = QHBoxLayout()
        self.connect_snr = QPushButton("Connect SNRAware…")
        self.connect_snr.setObjectName("connectSnraware")
        self.connect_snr.clicked.connect(self.connect_snraware)
        setup.addWidget(self.connect_snr)
        setup.addStretch()
        box.addLayout(setup)
        toolbar = QHBoxLayout()
        def action(text, callback):
            control = QPushButton(text)
            control.clicked.connect(callback)
            toolbar.addWidget(control)
            return control
        self.add_resource = action("Add resource…", self._add_resource)
        self.add_tool = action("Add tool…", self._add_tool)
        self.edit = action("Edit…", self._edit)
        self.check = action("Check access", self._check)
        toolbar.addStretch()
        self.reload = action("Reload", self._reload)
        action("Help", self._show_help)
        box.addLayout(toolbar)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(("Resource / tool", "Access"))
        self.tree.setColumnWidth(0, 320)
        self.tree.setUniformRowHeights(True)
        self.tree.currentItemChanged.connect(self._update_actions)
        self.tree.itemDoubleClicked.connect(self._edit)
        box.addWidget(self.tree, 1)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.PlainText)
        box.addWidget(self.detail)
        self._reload()

    def connect_snraware(self):
        if self.editor.snapshot is None or self.future is not None:
            return
        from .snraware_dialog import ConnectSnrawareDialog

        dialog = ConnectSnrawareDialog(self)
        try:
            result = dialog.exec()
            identity = dialog.identity
        finally:
            if isValid(dialog):
                delete(dialog)
        if result == ConnectSnrawareDialog.FindSSH:
            self._choose_ssh_for_snraware()
        elif identity is not None:
            self._fill(identity)

    def _choose_ssh_for_snraware(self):
        resources = [record for record in self.editor.catalogue
                     if record["record_type"] == "resource" and record["enabled"]
                     and "ssh_snraware" in compatible_runtimes(record["backend"])]
        resources.sort(key=lambda record: record["name"].casefold())
        labels = [f"{record['name']} · {record['id']}" for record in resources]
        add = "Add SSH computer…"
        label, ok = QInputDialog.getItem(self, "Find SNRAware", "Where is SNRAware installed?",
                                         [*labels, add], editable=False)
        if ok:
            resource = self._edit_resource(backend="ssh") if label == add else resources[labels.index(label)]
            if resource is not None:
                self._edit_tool(resource, "ssh_snraware")

    def _show_help(self):
        QMessageBox.information(
            self, "Compute resources help",
            "Choose Connect SNRAware to import an optional REDEEM site profile or get help without one. "
            "A profile connects to an existing SSH computer or Tyger service.\n\n"
            "Use Find SNRAware on an SSH computer to select an existing tool or look up an installation. "
            "For manual setup, add a computer or service, then select it and add a tool.\n\n"
            "Use the paths and model details from the installation. An SSH sign-in uses your agent "
            "or a local key file. Tyger uses the existing CLI sign-in.\n\n"
            "Save the tool, select it in the list, and choose Check access. "
            "Choose the saved tool under Method & params in RE or DE."
        )

    def _identity(self):
        item = self.tree.currentItem()
        return item.data(0, Qt.UserRole) if item is not None else None

    def _selected(self):
        identity = self._identity()
        return self.editor.get(tuple(identity)) if identity else None

    def _resource_for(self, selected):
        return self.editor.get(("resource", selected["resource_id"])) if selected["record_type"] == "binding" else selected

    def _reload(self):
        selected = self._identity()
        try:
            self.editor.reload()
        except (OSError, ValueError) as error:
            self._fill(selected)
            self.detail.setText(str(error))
            return
        self._fill(selected)

    def _fill(self, selected=None):
        self.tree.clear()
        local = QTreeWidgetItem(self.tree, ("This computer", "Built in"))
        QTreeWidgetItem(local, ("FFT, PF + POCS and BM4D", "Local"))
        catalogue = self.editor.catalogue
        for resource in sorted((r for r in catalogue if r["record_type"] == "resource"
                                and r["backend"] != "local_python"), key=lambda item: item["name"].casefold()):
            shared = not self.editor.editable(key(resource))
            state = "Shared" if shared else "Enabled" if resource["enabled"] else "Disabled"
            row = QTreeWidgetItem(self.tree, (resource["name"], state))
            row.setData(0, Qt.UserRole, key(resource))
            row.setToolTip(0, COMPUTERS.get(resource["backend"], resource["backend"]))
            if selected and tuple(selected) == key(resource):
                self.tree.setCurrentItem(row)
            for binding in catalogue:
                if binding["record_type"] != "binding" or binding["resource_id"] != resource["id"]:
                    continue
                status, details = self._status(binding)
                child = QTreeWidgetItem(row, (_tool_title(binding), status))
                child.setData(0, Qt.UserRole, key(binding))
                child.setToolTip(0, binding["id"])
                child.setToolTip(1, details)
                if selected and tuple(selected) == key(binding):
                    self.tree.setCurrentItem(child)
        self.tree.expandAll()
        if self.tree.currentItem() is None:
            self.tree.setCurrentItem(local)
        self._update_actions()

    def _status(self, binding):
        status = self.editor.status(binding)
        if status != "Unverified":
            return status, status
        choices = self.editor.access_choices(key(binding))
        choice = next((c for c in choices if c.operation == TOOLS[binding["runtime"]["kind"]][1]), None)
        if choice is None:
            return "Unavailable", "The saved resource does not offer this operation."
        report = self.reports.latest(binding["id"], choice.operation)
        if report is None:
            connection = self.reports.latest_connection(choice)
            if connection is not None and connection.connection_current(choice):
                return connection.connection_state(choice), "Select Check access to inspect this tool."
            return "Access not checked", "Select Check access to test this tool."
        state = report.state(choice)
        if state == "Stale":
            return "Check expired", "Select Check access to refresh."
        checks = " · ".join(f"{item.summary}: {item.status}" for item in report.checks)
        return state, checks

    def _update_actions(self, *_):
        selected = self._selected()
        ready = self.editor.snapshot is not None and self.future is None
        resource = self._resource_for(selected) if selected else None
        self.connect_snr.setEnabled(ready)
        self.add_resource.setEnabled(ready)
        self.add_tool.setEnabled(ready and resource is not None)
        self.edit.setEnabled(ready and selected is not None and self.editor.editable(key(selected)))
        self.reload.setEnabled(self.future is None)
        if self.future is not None:
            self.check.setEnabled(not self.cancel.is_set())
            self.check.setText("Cancel check")
            return
        self.check.setText("Check access")
        binding = selected if selected and selected["record_type"] == "binding" else None
        self.check.setEnabled(ready and binding is not None and bool(self.editor.access_choices(key(binding))))
        if binding:
            self.detail.setText(self.tree.currentItem().toolTip(1))
        elif resource:
            self.detail.setText("Add a tool to use this resource in Reconstruction or Denoising.")
        else:
            self.detail.setText("Local methods are built in. Add a resource for BART or select Connect SNRAware.")

    def _edit(self, *_):
        record = self._selected()
        if self.future is not None or record is None or not self.editor.editable(key(record)):
            return
        if record["record_type"] == "resource":
            self._edit_resource(original=record)
        else:
            self._edit_tool(self._resource_for(record), record["runtime"]["kind"], original=record)

    def _add_resource(self):
        types = ("ssh", "tyger", "local_bart")
        options = [COMPUTERS[item] for item in types]
        title, ok = QInputDialog.getItem(self, "Add resource", "Where will the tool run?", options, editable=False)
        if ok:
            self._edit_resource(backend=types[options.index(title)])

    def _edit_resource(self, *, backend=None, original=None):
        backend = original["backend"] if original else backend
        draft = deepcopy(original) if original else template("resource", backend, self.editor.store.path.parent)

        def commit():
            draft["name"] = name.text().strip()
            if endpoint is not None:
                draft["endpoint"] = endpoint.text().strip()
            if backend.startswith("ssh") and not draft["name"]:
                draft["name"] = draft["endpoint"]
            draft["enabled"] = enabled.isChecked()
            if original is None:
                draft["id"] = _unused_id(self.editor, "resource", draft["name"])
            self._save_records(((draft, key(original) if original else None),))

        dialog = _Settings(self, "Resource settings", commit)
        name = dialog.text("Name", draft["name"] or ("This computer — BART" if backend == "local_bart" else ""))
        name.setPlaceholderText("Leave blank to use the SSH hostname" if backend.startswith("ssh") else "Name shown in REDEEM")
        endpoint = None
        if backend != "local_bart":
            endpoint = dialog.text("Service URL" if backend == "tyger" else "SSH hostname", draft["endpoint"])
            endpoint.setPlaceholderText("https://…" if backend == "tyger" else "Hostname or IP address")
            if original and backend == "tyger" and self.editor.dependencies(key(original)):
                endpoint.setReadOnly(True)
                dialog.message("To use a different Tyger service, add it as a new resource.")
        enabled = QCheckBox("Enable this resource")
        enabled.setChecked(draft["enabled"])
        dialog.form.addRow(enabled)
        accepted = dialog.run() == QDialog.Accepted
        return self._selected() if accepted else None

    def _add_tool(self):
        selected = self._selected()
        if selected is None:
            return
        resource = self._resource_for(selected)
        kinds = compatible_runtimes(resource["backend"])
        kind = kinds[0]
        if len(kinds) > 1:
            options = [TOOLS[item][0] for item in kinds]
            title, ok = QInputDialog.getItem(self, "Add tool", "Which tool is installed?", options, editable=False)
            if not ok:
                return
            kind = kinds[options.index(title)]
        self._edit_tool(resource, kind)

    def _edit_tool(self, resource, kind, *, original=None):
        draft = deepcopy(original) if original else template("binding", kind, self.editor.store.path.parent)
        draft["resource_id"] = resource["id"]
        resource_key = key(resource)

        def commit():
            values = form_values(draft)
            for path, field in fields.items():
                values[path] = field.currentText() if isinstance(field, QComboBox) else field.text()
            values["enabled"] = enabled.isChecked()
            auth = self._tool_auth(resource, kind, login, username, key_file)
            values["auth_id"] = auth["id"] if auth else login.currentData()
            if original is None:
                suffix = values.get("runtime.model_name", "")
                values["id"] = _unused_id(self.editor, "binding", f"{resource['id']}-{kind}-{suffix}")
            binding = record_from_form(draft, values)
            operations = resource["declared_operations"]
            operation = TOOLS[kind][1]
            changes = []
            if operation not in operations:
                if not self.editor.editable(resource_key):
                    raise ValueError("Ask the catalogue owner to enable this tool for the shared resource.")
                changes.append(({**resource, "declared_operations": [*operations, operation]}, resource_key))
            if auth:
                changes.append((auth, None))
            changes.append((binding, key(original) if original else None))
            self._save_records(changes)

        dialog = _Settings(self, f"{TOOLS[kind][0]} on {resource['name']}", commit)
        if kind == "ssh_snraware":
            dialog.message("Choose the model size and sign-in, then find the installation. "
                           "REDEEM fills in the launcher, source revision, model path and checksum.")
            if original is None:
                self._offer_saved_snraware(dialog, resource)
        elif kind == "ssh_bart":
            dialog.message("Choose the SSH sign-in for this computer and find BART, or enter its remote executable path.")
        elif kind == "tyger":
            dialog.message("Use your existing Tyger CLI sign-in. Obtain the container and model details from your deployment.")
        else:
            dialog.message("Use an installed BART executable. Enter a WSL distribution if BART runs in WSL.")
        fields = {}
        advanced = []
        values = form_values(draft)
        for path, label, _ in fields_for(draft):
            if not path.startswith("runtime.") or path == "runtime.kind":
                continue
            title = RUNTIME_LABELS.get(path, label)
            if path == "runtime.model_name":
                field = dialog.choice(title, [(name, name) for name in ("small", "medium", "large")])
                field.setCurrentIndex(field.findData(values[path]))
            else:
                field = dialog.text(title, values[path])
                if path in FIELD_HINTS:
                    field.setPlaceholderText(FIELD_HINTS[path])
            fields[path] = field
            if path in ("runtime.threads", "runtime.timeout_seconds", "runtime.poll_seconds",
                        "runtime.cpu", "runtime.node_pool", "runtime.run_root", "runtime.temporary_root"):
                advanced.append(field)
            elif kind == "ssh_snraware" and path != "runtime.model_name":
                advanced.append(field)
        login, username, key_file = self._login_fields(dialog, resource, kind, original)
        if kind == "ssh_snraware":
            advanced.append(self._add_snraware_discovery(dialog, resource, fields, login, username, key_file))
        elif kind == "ssh_bart":
            default_work = draft["runtime"]["remote_root"] if original is None else None
            advanced.append(self._add_bart_discovery(
                dialog, resource, fields, login, username, key_file, default_work=default_work,
            ))
        if advanced:
            more = QCheckBox("Show advanced settings")
            def set_advanced(visible):
                for field in advanced:
                    dialog.form.setRowVisible(field, visible)
            more.toggled.connect(set_advanced)
            dialog.form.addRow(more)
            set_advanced(False)
        enabled = QCheckBox("Enable this tool")
        enabled.setChecked(draft["enabled"])
        dialog.form.addRow(enabled)
        dialog.run()

    def _offer_saved_snraware(self, dialog, resource):
        choices = []
        for binding in self.editor.catalogue:
            if (binding["record_type"] != "binding" or binding["resource_id"] != resource["id"]
                    or binding["runtime"]["kind"] != "ssh_snraware" or not binding["enabled"]):
                continue
            try:
                self.editor.saved_access_choice(key(binding), "snraware_public")
            except (OSError, ValueError):
                continue
            choices.append(binding)
        if not choices:
            return

        reuse = QPushButton("Use saved SNRAware tool…")
        reuse.setAutoDefault(False)
        dialog.form.addRow(reuse)

        def select():
            names = [f"{_tool_title(binding)} · {binding['id']}" for binding in choices]
            name, ok = QInputDialog.getItem(dialog, "Saved SNRAware tools", "Choose a configured model.",
                                            names, editable=False)
            if ok:
                self._fill(key(choices[names.index(name)]))
                self.detail.setText("This tool is available in DE → Method & params → Compute.")
                dialog.reject()

        reuse.clicked.connect(select)

    def _add_bart_discovery(self, dialog, resource, fields, login, username, key_file, *, default_work):
        from .bart_discovery import discover_ssh_bart

        find = QPushButton("Find installed BART")
        find.setAutoDefault(False)
        dialog.form.addRow(find)
        status = dialog.message("Search the remote PATH and common installation folders.")
        folder = dialog.text("Installation folder (optional)")
        folder.setPlaceholderText("Remote path, for example ~/bart")
        executable = fields["runtime.executable"]
        work = fields["runtime.remote_root"]
        cancel = Event()
        timer = QTimer(dialog)
        timer.setInterval(100)
        future = None
        filled = []

        def update_save():
            dialog.save_button.setEnabled(bool(executable.text().strip()) and not timer.isActive())

        executable.textChanged.connect(update_save)
        update_save()

        def apply(field, value):
            filled.append((field, field.text(), value))
            field.setText(value)

        def clear_detection():
            for field, before, value in filled:
                if field.text() == value:
                    field.setText(before)
            if filled:
                filled.clear()
                status.setText("Search for BART with the selected sign-in.")

        login.currentIndexChanged.connect(clear_detection)
        for widget in (username, key_file, folder):
            widget.textChanged.connect(clear_detection)

        def finish():
            if not future.done():
                return
            timer.stop()
            dialog.form.parentWidget().setEnabled(True)
            update_save()
            try:
                found = future.result()
            except (OSError, ValueError) as error:
                status.setText(str(error))
                return

            choice = found.executables[0]
            if len(found.executables) > 1:
                choice, accepted = QInputDialog.getItem(
                    dialog, "Installed BART executables", "Choose the BART executable.",
                    list(found.executables), editable=False,
                )
                if not accepted:
                    status.setText("Choose a BART executable or enter its installation folder.")
                    return
            apply(executable, choice)
            if found.remote_root and default_work is not None and work.text().strip() in ("", default_work):
                apply(work, found.remote_root)
            message = "Found BART. Review the work folder and GPU before saving."
            if found.gpu_indices:
                indices = ", ".join(map(str, found.gpu_indices))
                message += f" The server reports GPU indices {indices}. Choose your assigned GPU or leave it blank for CPU."
            status.setText(message)

        def start():
            nonlocal future
            clear_detection()
            auth = self._tool_auth(resource, "ssh_bart", login, username, key_file)
            if auth is None:
                auth = self.editor.get(("auth", login.currentData()))
            if not auth.get("username"):
                status.setText("Choose a saved sign-in or enter your SSH username.")
                return
            status.setText("Looking for BART on the SSH computer…")
            dialog.form.parentWidget().setEnabled(False)
            dialog.save_button.setEnabled(False)
            future = self.worker.submit(discover_ssh_bart, resource, auth, folder=folder.text().strip(), cancel=cancel)
            timer.start()

        find.clicked.connect(start)
        timer.timeout.connect(finish)
        dialog.finished.connect(cancel.set)
        dialog.finished.connect(timer.stop)
        return folder

    def _add_snraware_discovery(self, dialog, resource, fields, login, username, key_file):
        from .snraware_discovery import discover_ssh_snraware

        find = QPushButton("Find installed SNRAware")
        find.setAutoDefault(False)
        dialog.form.addRow(find)
        status = dialog.message("Search common installation folders on the selected SSH computer.")
        folder = dialog.text("Installation folder (optional)")
        folder.setPlaceholderText("Remote path, for example ~/SNRAware")
        model_size = fields["runtime.model_name"]
        required = ("executable", "source", "source_commit", "model", "model_sha256")
        details = {}
        cancel = Event()
        timer = QTimer(dialog)
        timer.setInterval(100)
        future = None

        def update_save():
            complete = all(fields[f"runtime.{name}"].text().strip() for name in required)
            dialog.save_button.setEnabled(complete and not timer.isActive())

        for name in required:
            fields[f"runtime.{name}"].textChanged.connect(update_save)
        update_save()

        def clear_detection():
            for name, value in details.items():
                field = fields[f"runtime.{name}"]
                if field.text() == value:
                    field.clear()
            if details:
                details.clear()
                status.setText("Find the installation for the selected model and sign-in.")

        for widget in (model_size, login):
            widget.currentIndexChanged.connect(clear_detection)
        for widget in (username, key_file, folder):
            widget.textChanged.connect(clear_detection)

        def finish():
            if not future.done():
                return
            timer.stop()
            dialog.form.parentWidget().setEnabled(True)
            update_save()
            try:
                found = future.result()
            except (OSError, ValueError) as error:
                status.setText(str(error))
                return
            details.update(found)
            for name, value in found.items():
                fields[f"runtime.{name}"].setText(value)
            status.setText(f"Found the {model_size.currentText()} model.\n{found['model']}\n"
                           "Review the filled fields under Advanced, then save.")

        def start():
            nonlocal future
            clear_detection()
            auth = self._tool_auth(resource, "ssh_snraware", login, username, key_file)
            if auth is None:
                auth = self.editor.get(("auth", login.currentData()))
            if auth is None or not auth.get("username"):
                status.setText("Choose a saved sign-in or enter your SSH username.")
                return
            status.setText("Looking for SNRAware and reading the model checksum…")
            dialog.form.parentWidget().setEnabled(False)
            dialog.save_button.setEnabled(False)
            future = self.worker.submit(discover_ssh_snraware, resource, auth, model_size.currentData(),
                                        folder=folder.text().strip(), cancel=cancel)
            timer.start()

        find.clicked.connect(start)
        timer.timeout.connect(finish)
        dialog.finished.connect(cancel.set)
        dialog.finished.connect(timer.stop)
        return folder

    def _login_fields(self, dialog, resource, kind, original):
        catalogue = self.editor.catalogue
        auth_ids = {r["auth_id"] for r in catalogue
                    if r["record_type"] == "binding" and r["resource_id"] == resource["id"]}
        if kind == "local_bart":
            providers = ("none",)
            new_title = "No sign-in"
        elif kind == "tyger":
            providers = ("tyger_cli_session",)
            new_title = "Use Tyger CLI sign-in"
        else:
            providers = ("ssh_agent", "ssh_key_reference")
            new_title = "Use a new SSH login"
        existing = [r for r in catalogue if r["record_type"] == "auth" and r["provider"] in providers
                    and (r["id"] in auth_ids or kind == "local_bart")
                    and (r.get("enabled", True) or (original and r["id"] == original["auth_id"]))]
        options = [(f"{r['username']} · {r['id']}" if "username" in r else r["id"], r["id"]) for r in existing]
        login = dialog.choice("Sign-in", [*options, (new_title, None)])
        if original:
            login.setCurrentIndex(login.findData(original["auth_id"]))
        if not kind.startswith("ssh"):
            return login, None, None
        username = dialog.text("SSH username")
        key_field = QWidget()
        key_row = QHBoxLayout(key_field)
        key_row.setContentsMargins(0, 0, 0, 0)
        key_file = QLineEdit()
        key_file.setAccessibleName("SSH key file (optional)")
        key_file.setPlaceholderText("Blank uses SSH agent")
        key_row.addWidget(key_file, 1)
        browse = QPushButton("Choose…")

        def choose_key():
            name, _ = QFileDialog.getOpenFileName(dialog, "Choose the private SSH key file", key_file.text())
            if name:
                key_file.setText(name)

        browse.clicked.connect(choose_key)
        key_row.addWidget(browse)
        dialog.form.addRow("SSH key file (optional)", key_field)

        def visibility():
            is_new = login.currentData() is None
            dialog.form.setRowVisible(username, is_new)
            dialog.form.setRowVisible(key_field, is_new)
        login.currentIndexChanged.connect(visibility)
        visibility()
        return login, username, key_file

    def _tool_auth(self, resource, kind, login, username, key_file):
        if login.currentData():
            return None
        provider = ("none" if kind == "local_bart" else "tyger_cli_session" if kind == "tyger" else
                    "ssh_key_reference" if key_file.text().strip() else "ssh_agent")
        record = template("auth", provider, self.editor.store.path.parent)
        record["id"] = _unused_id(self.editor, "auth", f"{resource['id']}-login")
        if kind == "tyger":
            record["server_url"] = resource["endpoint"]
        elif kind.startswith("ssh"):
            record["username"] = username.text().strip()
            if provider == "ssh_key_reference":
                record["identity_file"] = key_file.text().strip()
        return record

    def _save_records(self, changes):
        previous = self.editor.records.copy()
        try:
            for record, original in changes:
                identity = self.editor.apply(record, original_key=original)
            self.editor.save()
        except (OSError, ValueError):
            self.editor.records = previous
            raise
        self._fill(identity)

    def _check(self):
        if self.future is not None:
            self.cancel.set()
            self._update_actions()
            return
        identity = self._identity()
        record = self._selected()
        try:
            operation = TOOLS[record["runtime"]["kind"]][1]
            choice = self.editor.saved_access_choice(tuple(identity), operation)
        except (ValueError, OSError) as error:
            self.detail.setText(str(error))
            return
        self.cancel = Event()
        self.future = self.worker.submit(self.probe, choice, cancel=self.cancel)
        self.detail.setText(f"Checking {_tool_title(record)}…")
        self._update_actions()
        self.timer.start()

    def _finish_check(self):
        if not self.future.done():
            return
        self.timer.stop()
        future, self.future = self.future, None
        error_text = None
        try:
            self.reports.save(future.result())
        except (OSError, ValueError) as error:
            error_text = str(error)
        self._fill(self._identity())
        if error_text:
            self.detail.setText(error_text)

    def _shutdown(self):
        self.cancel.set()
        self.timer.stop()
        self.worker.shutdown(wait=False, cancel_futures=True)
