"""Headless coverage of the SSH BART discovery probe and setup dialog."""

import json
from pathlib import Path
import shlex
import shutil
import signal
import stat
import subprocess
import sys
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QInputDialog, QLineEdit, QPushButton

from redeem.resource_gui.model import template
from redeem.resources import AccessReportStore, ProfileStore
from redeem.resources.access import ProbeOutput
from redeem_desktop import bart_discovery, resource_dialog
from redeem_desktop.bart_discovery import BartDiscovery, _REMOTE_SOURCE, discover_ssh_bart


_FOUND = "/opt/bart/bin/bart"


def _manager(tmp_path):
    return resource_dialog.ResourceManager(store=ProfileStore(tmp_path / "resources.json"),
                                            reports=AccessReportStore(tmp_path / "reports"),
                                            probe=_unexpected)


def _records(tmp_path, *, key=False):
    resource = template("resource", "ssh", tmp_path)
    resource.update(id="host", name="Research computer", endpoint="example.test")
    auth = template("auth", "ssh_key_reference" if key else "ssh_agent", tmp_path)
    auth.update(id="signin", username="operator")
    if key:
        auth["identity_file"] = str(tmp_path / "key-reference")
    return resource, auth


def _unexpected(*args, **kwargs):
    pytest.fail("Discovery must not perform an unrequested action")


def _field(dialog, title, kind=QLineEdit):
    return next(widget for widget in dialog.findChildren(kind) if widget.accessibleName() == title)


def _button(dialog, label):
    return next(b for b in dialog.findChildren(QPushButton) if b.text() == label)


def _wait(qt, completed):
    end = monotonic() + 5
    while not completed() and monotonic() < end:
        qt.processEvents()
        sleep(.01)
    assert completed()


def _add_saved_login(manager, resource, auth, tmp_path):
    binding = template("binding", "ssh_snraware", tmp_path)
    binding.update(id="already-configured-snr", resource_id=resource["id"], auth_id=auth["id"])
    binding["runtime"].update(executable="/opt/snr/python", source="/opt/snr/source", model="/opt/snr/model.pts",
                              source_commit="a" * 40, model_sha256="b" * 64)
    for record in (resource, auth, binding):
        manager.editor.apply(record)
    manager.editor.save()


def test_probe_reuses_selected_key_and_passes_folder_as_data(tmp_path):
    resource, auth = _records(tmp_path, key=True)
    folder = "/data/my tools; $cache and 'quotes'"
    event = Event()
    expected = BartDiscovery((_FOUND,), "/home/operator/.cache/redeem", (0, 1))

    def probe(argv, *, timeout, cancel):
        assert argv[0] == "ssh" and argv[-2] == "operator@example.test"
        for option in ("BatchMode=yes", "StrictHostKeyChecking=yes", "UpdateHostKeys=no", "ClearAllForwardings=yes",
                       "PermitLocalCommand=no", "ControlMaster=no", "ControlPath=none", "IdentitiesOnly=yes"):
            assert option in argv
        assert "-a" in argv and "-x" in argv and "-T" in argv
        assert argv[argv.index("-i") + 1] == auth["identity_file"]
        words = shlex.split(argv[-1])
        assert words[:4] == ["python3", "-B", "-c", _REMOTE_SOURCE]
        assert json.loads(words[4]) == {"folder": folder}
        assert 0 < timeout <= 60 and cancel is event
        return ProbeOutput("passed", json.dumps({
            "executables": [_FOUND], "remote_root": expected.remote_root, "gpu_indices": [0, 1],
        }))

    assert discover_ssh_bart(resource, auth, folder=folder, cancel=event, runner=probe) == expected


@pytest.mark.parametrize("reason", ["disabled host", "disabled sign-in", "canceled", "relative folder"])
def test_probe_rejects_bad_selection_before_ssh(tmp_path, reason):
    resource, auth = _records(tmp_path)
    event = Event()
    folder = ""
    if reason == "disabled host":
        resource["enabled"] = False
    elif reason == "disabled sign-in":
        auth["enabled"] = False
    elif reason == "canceled":
        event.set()
    else:
        folder = "relative; pwd"
    with pytest.raises(ValueError):
        discover_ssh_bart(resource, auth, folder=folder, cancel=event, runner=_unexpected)


@pytest.mark.parametrize("evidence", [
    ProbeOutput("timeout", "unexpected private diagnostics"),
    ProbeOutput("failed", "unexpected private diagnostics"),
    ProbeOutput("passed", "unexpected private diagnostics"),
    ProbeOutput("passed", '{"executables":["./bart"],"remote_root":null,"gpu_indices":[]}'),
    ProbeOutput("passed", '{"executables":["/opt/bart"],"remote_root":null,"gpu_indices":[false]}'),
])
def test_probe_failures_do_not_expose_raw_output_or_accept_invalid_paths(tmp_path, evidence):
    resource, auth = _records(tmp_path)
    with pytest.raises(ValueError) as error:
        discover_ssh_bart(resource, auth, cancel=Event(), runner=lambda *args, **kwargs: evidence)
    assert "unexpected private diagnostics" not in str(error.value)


@pytest.mark.parametrize("route", ["path", "common", "explicit"])
def test_remote_source_checks_installed_bart_with_bounded_probes(tmp_path, monkeypatch, capsys, route):
    home = tmp_path / "home"
    normal = tmp_path / "on-path" / "bart"
    common = home / "flow-tools" / "bart-build" / "bin" / "bart"
    for file in (normal, common):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("Dummy file; use the injected probe only.", encoding="utf-8")
        file.chmod(file.stat().st_mode | stat.S_IXUSR)

    calls = []

    def fake_run(argv, **kwargs):
        args = list(argv)
        calls.append((args, kwargs))
        if args[0] == "nvidia-smi" or Path(args[0]).name.startswith("nvidia-smi"):
            return SimpleNamespace(returncode=0, stdout="0\n2\n", stderr="")
        assert Path(args[0]) in (normal, common)
        assert args[1:] in (["version"], ["pics", "-h"])
        if route == "common" and Path(args[0]) == normal:
            return SimpleNamespace(returncode=1, stdout=None)
        output = "v0.9.00" if args[1:] == ["version"] else "Usage: bart pics [options]"
        return SimpleNamespace(returncode=0, stdout=output, stderr="")

    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(shutil, "which", lambda name: str(normal) if name == "bart" else name if name == "nvidia-smi" else None)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(signal, "alarm", lambda *_: 0, raising=False)
    folder = str(common.parent.parent) if route == "explicit" else ""
    monkeypatch.setattr(sys, "argv", ["probe", json.dumps({"folder": folder})])
    exec(_REMOTE_SOURCE, {"__name__": "__main__"})

    result = json.loads(capsys.readouterr().out)
    expected_path = normal if route == "path" else common
    assert list(map(Path, result["executables"])) == [expected_path]
    assert set(result["gpu_indices"]) == {0, 2}
    assert not (home / ".cache" / "redeem").exists()
    assert {tuple(args[1:]) for args, _ in calls if Path(args[0]) == expected_path} == {("version",), ("pics", "-h")}
    assert all(0 < options["timeout"] <= 60 for _, options in calls)


def test_add_ssh_bart_finds_using_saved_sign_in_and_saves_only_reviewed_fields(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    manager = _manager(tmp_path)
    resource, auth = _records(tmp_path, key=True)
    _add_saved_login(manager, resource, auth, tmp_path)
    before = manager.editor.store.path.read_bytes()
    calls = []

    def discover(host, selected, *, folder, cancel):
        assert not cancel.is_set()
        calls.append((host, selected, folder))
        return BartDiscovery((_FOUND,), "/home/operator/.cache/redeem", (0, 1))

    def tool(dialog):
        signin = _field(dialog, "Sign-in", QComboBox)
        assert signin.currentData() == auth["id"]
        assert not dialog.form.isRowVisible(_field(dialog, "SSH username"))
        executable = _field(dialog, "Executable or launcher")
        assert executable.text() == ""
        _button(dialog, "Find installed BART").click()
        _wait(qt, lambda: executable.text() == _FOUND)
        assert not executable.isReadOnly()
        remote = _field(dialog, "Remote work folder")
        assert remote.text() == "/home/operator/.cache/redeem"
        remote.setText("/approved/work")
        assert manager.editor.store.path.read_bytes() == before
        # The detected executable is editable before saving.
        executable.setText("/approved/bart")
        dialog._save()
        assert dialog.result() == QDialog.DialogCode.Accepted
        return dialog.result()

    monkeypatch.setattr(bart_discovery, "discover_ssh_bart", discover)
    monkeypatch.setattr(resource_dialog._Settings, "exec", tool)
    try:
        manager._fill(("resource", resource["id"]))
        monkeypatch.setattr(QInputDialog, "getItem", lambda _parent, _title, _label, options, **kwargs: ("BART", True))
        manager.add_tool.click()
        result = manager._selected()
        assert calls == [(resource, auth, "")]
        assert result["runtime"]["kind"] == "ssh_bart"
        assert result["runtime"]["executable"] == "/approved/bart"
        assert result["auth_id"] == auth["id"]
        assert result["runtime"]["remote_root"] == "/approved/work"
        assert len([r for r in manager.editor.catalogue if r["record_type"] == "auth"]) == 1
    finally:
        manager._shutdown()
        qt.processEvents()


def test_local_bart_has_no_ssh_discovery_action(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    manager = _manager(tmp_path)
    resource = template("resource", "local_bart", tmp_path)
    resource.update(id="this-pc", name="This computer")
    manager.editor.apply(resource)
    manager.editor.save()

    def tool(dialog):
        assert not any(b.text() == "Find installed BART" for b in dialog.findChildren(QPushButton))
        assert not _field(dialog, "Executable or launcher").isReadOnly()
        return dialog.result()

    monkeypatch.setattr(resource_dialog._Settings, "exec", tool)
    try:
        manager._edit_tool(resource, "local_bart")
    finally:
        manager._shutdown()
        qt.processEvents()


@pytest.mark.parametrize("choose_executable", [True, False], ids=["save-choice", "cancel-chooser"])
def test_find_on_existing_ssh_binding_keeps_manual_settings(tmp_path, monkeypatch, choose_executable):
    qt = QApplication.instance() or QApplication([])
    manager = _manager(tmp_path)
    resource, auth = _records(tmp_path)
    binding = template("binding", "ssh_bart", tmp_path)
    binding.update(id="saved-bart", resource_id=resource["id"], auth_id=auth["id"])
    binding["runtime"].update(executable="/original/bart", remote_root="/data/verified/work",
                              gpu_device=3, threads=6)
    for record in (resource, auth, binding):
        manager.editor.apply(record)
    manager.editor.save()
    before = manager.editor.store.path.read_bytes()
    other = "/other/build/bart"
    offered = []

    def discover(host, selected, *, folder, cancel):
        assert host == resource and selected == auth
        return BartDiscovery((_FOUND, other), "/home/operator/.cache/redeem", (0, 1))

    def choose(_parent, _title, _label, options, *, editable):
        assert not editable
        offered.extend(options)
        return (other, True) if choose_executable else ("", False)

    def tool(dialog):
        executable = _field(dialog, "Executable or launcher")
        assert executable.text() == "/original/bart"
        _button(dialog, "Find installed BART").click()
        _wait(qt, lambda: bool(offered))
        assert offered == [_FOUND, other]
        assert executable.text() == (other if choose_executable else "/original/bart")
        assert _field(dialog, "Remote work folder").text() == "/data/verified/work"
        assert _field(dialog, "GPU index (blank = CPU)").text() == "3"
        assert _field(dialog, "Threads").text() == "6"
        assert manager.editor.store.path.read_bytes() == before
        if choose_executable:
            dialog.save_button.click()
            assert dialog.result() == QDialog.DialogCode.Accepted
        else:
            dialog.reject()
        return dialog.result()

    monkeypatch.setattr(bart_discovery, "discover_ssh_bart", discover)
    monkeypatch.setattr(QInputDialog, "getItem", choose)
    monkeypatch.setattr(resource_dialog._Settings, "exec", tool)
    try:
        manager._edit_tool(resource, "ssh_bart", original=binding)
        if choose_executable:
            saved = manager.editor.get(("binding", binding["id"]))
            assert saved["runtime"] == {**binding["runtime"], "executable": other}
        else:
            assert manager.editor.store.path.read_bytes() == before
    finally:
        manager._shutdown()
        qt.processEvents()
