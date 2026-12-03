"""The guided Compute resources flows run against local profiles and offline probes."""

import json
from pathlib import Path
from time import monotonic, sleep

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QCheckBox, QDialog, QFileDialog, QInputDialog, QLineEdit, QPushButton
from shiboken6 import isValid

from redeem.resource_gui.model import template
from redeem.resources import AccessReportStore, ProfileStore, check_access
from redeem.resources.access import ProbeOutput
from redeem_desktop import resource_dialog, snraware_dialog


def _wait(qt, dialog):
    deadline = monotonic() + 5
    while dialog.future is not None and monotonic() < deadline:
        qt.processEvents()
        sleep(.01)
    assert dialog.future is None


def _profile_file(tmp_path, kind, monkeypatch):
    runtime = {"kind": kind, "model_sha256": "b" * 64}
    if kind == "tyger":
        runtime.update(image="registry.example/snraware:v1", model_path="/models/model.pt",
                       runtime_python="/runtime/python")
        endpoint = "https://tyger.example"
    else:
        runtime.update(executable="/opt/snraware/run", source="/opt/snraware/source", source_commit="a" * 40,
                       model="/opt/snraware/model.pt")
        endpoint = "ssh.example"
    filename = tmp_path / "site.json"
    filename.write_text(json.dumps({"schema_version": 1, "name": "Research site", "endpoint": endpoint,
                                    "runtime": runtime}), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(filename), ""))
    return endpoint


def _manager(tmp_path, probe):
    return resource_dialog.ResourceManager(store=ProfileStore(tmp_path / "catalogue.json"),
                                           reports=AccessReportStore(tmp_path / "reports"), probe=probe)


def test_connect_snraware_offers_guidance_without_a_site_profile(tmp_path):
    qt = QApplication.instance() or QApplication([])
    manager = _manager(tmp_path, lambda *_args, **_kwargs: None)
    dialog = snraware_dialog.ConnectSnrawareDialog(manager)
    try:
        dialog.show()
        qt.processEvents()
        assert dialog.choose.text() == "Import REDEEM site profile…"
        assert not dialog.no_profile.isHidden()
        assert dialog.no_profile_help.isHidden()
        dialog.no_profile.click()
        qt.processEvents()
        assert dialog.no_profile_help.isVisible()
        assert dialog.rect().contains(dialog.no_profile_help.geometry())
        assert dialog.no_profile_help.height() >= dialog.no_profile_help.heightForWidth(dialog.no_profile_help.width())
        for option in ("Add tool", "Check access", "Microsoft’s SNRAware instructions", "BM4D"):
            assert option in dialog.no_profile_help.text()
        assert not dialog.check.isEnabled()
        assert dialog.future is None and not manager.editor.store.path.exists()
        dialog.no_profile.click()
        assert dialog.no_profile_help.isHidden()
    finally:
        dialog.close()
        manager._shutdown()


def test_connect_resource_action_runs_tyger_onboarding_and_saves_check(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    endpoint = _profile_file(tmp_path, "tyger", monkeypatch)
    calls = []

    def login_command(argv, *, timeout, cancel):
        calls.append(("sign in", argv))
        return ProbeOutput("passed", "raw sign-in output")

    def readiness(choice, *, cancel):
        calls.append(("check", choice.operation))
        def runner(argv, **kwargs):
            if argv[1:] == ["login", "status"]:
                return ProbeOutput("passed", f"logged in to {endpoint}")
            return ProbeOutput("passed")
        return check_access(choice, cancel=cancel, runner=runner)

    executable = str(Path("installed") / "tyger.exe")
    monkeypatch.setattr(snraware_dialog.shutil, "which", lambda *_: executable)
    monkeypatch.setattr(snraware_dialog, "run_probe", login_command)
    manager = _manager(tmp_path, readiness)

    class ScriptedDialog(snraware_dialog.ConnectSnrawareDialog):
        def exec(self):
            assert calls == [] and not self.manager.editor.store.path.exists()
            assert not self.check.isEnabled()
            self.no_profile.click()
            self.choose.click()
            assert self.no_profile.isHidden() and self.no_profile_help.isHidden()
            assert self.site.textFormat() == Qt.PlainText
            assert self.site.text() == f"Research site\nTyger destination: {endpoint}"
            assert calls == [] and not self.manager.editor.store.path.exists()
            self.sign_in.click()
            _wait(qt, self)
            assert calls == [("sign in", [executable, "login", endpoint])]
            assert "sign-in finished" in self.status.text()
            assert "raw sign-in output" not in self.status.text()
            assert not self.manager.editor.store.path.exists()
            self.check.click()
            _wait(qt, self)
            assert "Accessible; checks incomplete" in self.status.text()
            return 0

    monkeypatch.setattr(snraware_dialog, "ConnectSnrawareDialog", ScriptedDialog)
    try:
        manager.connect_snr.click()
        selection = manager._selected()
        assert selection["runtime"]["kind"] == "tyger"
        assert calls[-1] == ("check", "snraware")
        assert manager.reports.latest(selection["id"], "snraware").accessible
    finally:
        manager._shutdown()


def test_guided_ssh_reuses_login_for_the_confirmed_host(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    endpoint = _profile_file(tmp_path, "ssh_snraware", monkeypatch)
    checked = []

    def readiness(choice, *, cancel):
        checked.append((choice.resource["endpoint"], choice.auth["id"]))
        return check_access(choice, cancel=cancel, runner=lambda *_args, **_kw: ProbeOutput("failed"))

    manager = _manager(tmp_path, readiness)
    editor = manager.editor
    draft_resource = template("resource", "ssh", tmp_path)
    draft_resource.update(id="site-host", name="Local name for the site", endpoint=endpoint)
    local_login = template("auth", "ssh_agent", tmp_path)
    local_login.update(id="previous-login", username="operator")
    bart = template("binding", "ssh_bart", tmp_path)
    bart.update(id="bart", resource_id="site-host", auth_id="previous-login")
    bart["runtime"]["executable"] = "/opt/bart/bart"
    for record in (draft_resource, local_login, bart):
        editor.apply(record)
    editor.save()

    dialog = snraware_dialog.ConnectSnrawareDialog(manager)
    try:
        dialog.choose.click()
        assert dialog.site.text() == f"Research site\nSSH destination: {endpoint}"
        assert dialog.sign_in.isHidden()
        assert dialog.login.currentData() == "previous-login"
        assert dialog.username.isHidden() and dialog.key_row.isHidden()
        assert checked == []
        dialog.check.click()
        _wait(qt, dialog)
        assert checked == [(endpoint, "previous-login")]
        assert "Access failed" in dialog.status.text()
        assert "verified SSH host key" in dialog.status.text()
        assert editor.get(dialog.identity)["auth_id"] == "previous-login"
        assert len([r for r in editor.catalogue if r["record_type"] == "auth"]) == 1
    finally:
        dialog.close()
        manager._shutdown()


def test_guided_new_ssh_shows_only_username_until_advanced(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    _profile_file(tmp_path, "ssh_snraware", monkeypatch)
    manager = _manager(tmp_path, lambda *_args, **_kwargs: None)
    dialog = snraware_dialog.ConnectSnrawareDialog(manager)
    try:
        dialog.choose.click()
        assert not dialog.check.isEnabled()
        assert dialog.login.isHidden()
        assert not dialog.username.isHidden()
        assert dialog.key_row.isHidden()
        dialog.username.setText("operator")
        assert dialog.check.isEnabled()
        dialog.advanced.setChecked(True)
        assert not dialog.key_row.isHidden()
        assert not manager.editor.store.path.exists()
    finally:
        dialog.close()
        manager._shutdown()


def test_guided_sign_in_can_cancel_without_saving(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    _profile_file(tmp_path, "tyger", monkeypatch)
    manager = _manager(tmp_path, lambda *_args, **_kwargs: None)
    dialog = snraware_dialog.ConnectSnrawareDialog(manager)

    def fake_sign_in(endpoint, *, cancel):
        assert cancel.wait(4)
        return "canceled"

    monkeypatch.setattr(snraware_dialog, "tyger_sign_in", fake_sign_in)
    try:
        dialog.choose.click()
        dialog.sign_in.click()
        assert not dialog.check.isEnabled()
        dialog.close_action.click()
        _wait(qt, dialog)
        assert dialog.status.text() == "Sign-in canceled."
        assert not manager.editor.store.path.exists()
    finally:
        dialog.close()
        manager._shutdown()


def test_guided_tyger_reports_missing_cli_before_connecting(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    _profile_file(tmp_path, "tyger", monkeypatch)
    manager = _manager(tmp_path, lambda *_args, **_kwargs: None)
    dialog = snraware_dialog.ConnectSnrawareDialog(manager)
    monkeypatch.setattr(snraware_dialog.shutil, "which", lambda *_: None)
    try:
        dialog.choose.click()
        dialog.sign_in.click()
        _wait(qt, dialog)
        assert "Install the Tyger CLI" in dialog.status.text()
        assert not manager.editor.store.path.exists()
    finally:
        dialog.close()
        manager._shutdown()


def test_manual_ssh_resource_uses_hostname_to_fill_blank_name(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    manager = _manager(tmp_path, lambda *_args, **_kwargs: None)

    def add_host(form):
        edits = {field.accessibleName(): field for field in form.findChildren(QLineEdit)}
        assert edits["Name"].text() == ""
        edits["SSH hostname"].setText("ssh.example")
        form._save()
        assert not form.error.text()
        return 0

    monkeypatch.setattr(resource_dialog._Settings, "exec", add_host)
    try:
        manager._edit_resource(backend="ssh")
        record = manager._selected()
        assert record["endpoint"] == record["name"] == "ssh.example"
    finally:
        manager._shutdown()


def _ssh_resource_and_login(manager, tmp_path):
    resource = template("resource", "ssh", tmp_path)
    resource.update(id="lab-gpu", name="Lab GPU", endpoint="gpu.example")
    auth = template("auth", "ssh_agent", tmp_path)
    auth.update(id="lab-sign-in", username="operator")
    bart = template("binding", "ssh_bart", tmp_path)
    bart.update(id="bart-existing", resource_id=resource["id"], auth_id=auth["id"])
    bart["runtime"]["executable"] = "/opt/bart/bart"
    for record in (resource, auth, bart):
        manager.editor.apply(record)
    manager.editor.save()
    return manager.editor.get(("resource", resource["id"])), auth


def test_compute_resources_disposes_each_modal_form_after_cancel(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    manager = _manager(tmp_path, lambda *_args, **_kwargs: pytest.fail("unexpected access check"))
    resource, _ = _ssh_resource_and_login(manager, tmp_path)
    before = manager.editor.store.path.read_bytes()
    dialogs = []

    def reject_during_modal(dialog):
        dialogs.append(dialog)
        QTimer.singleShot(0, dialog.reject)
        return QDialog.exec(dialog)

    monkeypatch.setattr(resource_dialog._Settings, "exec", reject_during_modal)
    monkeypatch.setattr(snraware_dialog.ConnectSnrawareDialog, "exec", reject_during_modal)
    actions = (
        lambda: manager._edit_resource(backend="ssh"),
        lambda: manager._edit_tool(resource, "ssh_snraware"),
        manager.connect_snraware,
    )
    try:
        for index, open_dialog in enumerate(actions, 1):
            open_dialog()
            assert len(dialogs) == index
            assert not isValid(dialogs[-1])
        qt.processEvents()
        assert manager.editor.store.path.read_bytes() == before
    finally:
        manager._shutdown()


_DISCOVERED = {
    "executable": "/home/operator/SNRAware/.venv/bin/python",
    "source": "/home/operator/SNRAware",
    "source_commit": "a" * 40,
    "model": "/home/operator/SNRAware/small/snraware_small_model.pts",
    "model_sha256": "b" * 64,
}


def test_connect_can_find_a_remote_installation_and_fill_the_tool(tmp_path, monkeypatch):
    from redeem_desktop import snraware_discovery

    qt = QApplication.instance() or QApplication([])
    calls = []
    manager = _manager(tmp_path, lambda *_args, **_kwargs: calls.append("check"))
    resource, auth = _ssh_resource_and_login(manager, tmp_path)
    before = manager.editor.store.path.read_bytes()

    def find(host, login, name, *, folder, cancel):
        assert not cancel.is_set()
        calls.append((host["id"], login["id"], name, folder))
        return _DISCOVERED.copy()

    class Connect(snraware_dialog.ConnectSnrawareDialog):
        def exec(self):
            self.find_ssh.click()
            return self.result()

    def tool(dialog):
        assert not dialog.save_button.isEnabled()
        fields = {field.accessibleName(): field for field in dialog.findChildren(QLineEdit)}
        launcher = fields["Executable or launcher"]
        assert launcher.text() == "" and not dialog.form.isRowVisible(launcher)
        next(button for button in dialog.findChildren(QPushButton)
             if button.text() == "Find installed SNRAware").click()
        deadline = monotonic() + 5
        while not dialog.save_button.isEnabled() and monotonic() < deadline:
            qt.processEvents()
            sleep(.01)
        assert dialog.save_button.isEnabled()
        assert launcher.text() == _DISCOVERED["executable"]
        assert manager.editor.store.path.read_bytes() == before
        next(check for check in dialog.findChildren(QCheckBox)
             if check.text() == "Show advanced settings").click()
        assert dialog.form.isRowVisible(launcher)
        assert fields["Source commit (40 hex)"].text() == _DISCOVERED["source_commit"]
        dialog._save()
        assert dialog.result() == dialog.Accepted
        return dialog.result()

    monkeypatch.setattr(snraware_discovery, "discover_ssh_snraware", find)
    monkeypatch.setattr(snraware_dialog, "ConnectSnrawareDialog", Connect)
    monkeypatch.setattr(QInputDialog, "getItem", lambda _parent, _title, _label, options, **kwargs: (options[0], True))
    monkeypatch.setattr(resource_dialog._Settings, "exec", tool)
    try:
        manager.connect_snr.click()
        assert calls == [(resource["id"], auth["id"], "small", "")]
        binding = manager._selected()
        assert binding["resource_id"] == resource["id"]
        assert all(binding["runtime"][name] == value for name, value in _DISCOVERED.items())
    finally:
        manager._shutdown()
        qt.processEvents()


def test_add_ssh_tool_can_select_existing_snraware_without_saving_or_connecting(tmp_path, monkeypatch):
    from redeem_desktop import snraware_discovery

    qt = QApplication.instance() or QApplication([])
    manager = _manager(tmp_path, lambda *_args, **_kwargs: pytest.fail("unexpected access check"))
    resource, auth = _ssh_resource_and_login(manager, tmp_path)
    binding = template("binding", "ssh_snraware", tmp_path)
    binding.update(id="existing-small", resource_id=resource["id"], auth_id=auth["id"])
    binding["runtime"].update(_DISCOVERED)
    manager.editor.apply(binding)
    manager.editor.save()
    resource = manager.editor.get(("resource", resource["id"]))
    before = manager.editor.store.path.read_bytes()

    def tool(dialog):
        next(button for button in dialog.findChildren(QPushButton)
             if button.text() == "Use saved SNRAware tool…").click()
        return dialog.result()

    monkeypatch.setattr(snraware_discovery, "discover_ssh_snraware",
                        lambda *_args, **_kwargs: pytest.fail("unexpected discovery"))
    monkeypatch.setattr(QInputDialog, "getItem", lambda _parent, _title, _label, options, **kwargs: (options[0], True))
    monkeypatch.setattr(resource_dialog._Settings, "exec", tool)
    try:
        manager._edit_tool(resource, "ssh_snraware")
        assert manager._selected()["id"] == "existing-small"
        assert "DE" in manager.detail.text()
        assert manager.editor.store.path.read_bytes() == before
    finally:
        manager._shutdown()
        qt.processEvents()
