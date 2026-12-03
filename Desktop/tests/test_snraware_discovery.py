"""Synthetic tests for the explicit SNRAware SSH find action."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys
from threading import Event
import zipfile

import pytest

from redeem.resource_gui.model import template
from redeem.resources.access import ProbeOutput
from redeem_desktop.snraware_discovery import _REMOTE_SOURCE, discover_ssh_snraware


def _records(tmp_path, *, key=False):
    resource = template("resource", "ssh", tmp_path)
    resource.update(id="host", name="Research computer", endpoint="example.test")
    auth = template("auth", "ssh_key_reference" if key else "ssh_agent", tmp_path)
    auth.update(id="signin", username="operator")
    if key:
        auth["identity_file"] = str(tmp_path / "key-reference")
    return resource, auth


def _runtime():
    return dict(executable="/home/operator/SNRAware/.venv/bin/python", source="/home/operator/SNRAware",
                source_commit="a" * 40, model="/home/operator/SNRAware/medium/snraware_medium_model.pts",
                model_sha256="b" * 64)


def test_discovery_uses_strict_ssh_and_sends_folder_as_json_data(tmp_path):
    resource, auth = _records(tmp_path, key=True)
    folder = "/data/my tools; $cache and 'quotes'"
    cancel = Event()

    def probe(command, *, timeout, cancel):
        assert command[0] == "ssh" and command[-2] == "operator@example.test"
        for option in ("BatchMode=yes", "StrictHostKeyChecking=yes", "UpdateHostKeys=no", "ClearAllForwardings=yes"):
            assert option in command
        assert "-a" in command and "-x" in command
        assert command[command.index("-i") + 1] == auth["identity_file"]
        words = shlex.split(command[-1])
        assert words[:4] == ["python3", "-B", "-c", _REMOTE_SOURCE]
        assert json.loads(words[4]) == {"folder": folder, "model": "medium"}
        assert timeout == 55 and not cancel.is_set()
        return ProbeOutput("passed", json.dumps({"runtime": _runtime()}))

    assert discover_ssh_snraware(resource, auth, "medium", folder=folder, cancel=cancel, runner=probe) == _runtime()


@pytest.mark.parametrize(("evidence", "message"), [
    (ProbeOutput("timeout"), "timed out"),
    (ProbeOutput("failed", "private raw output"), "trusted host key"),
    (ProbeOutput("passed", '{"error":"missing"}'), "No compatible installation"),
    (ProbeOutput("passed", '{"error":"ambiguous"}'), "More than one"),
    (ProbeOutput("passed", '{"runtime":{}}'), "incomplete"),
    (ProbeOutput("passed", "unexpected stdout"), "invalid"),
    (ProbeOutput("passed", json.dumps({"runtime": {**_runtime(), "model_sha256": "bad"}})), "invalid"),
])
def test_probe_errors_are_actionable_and_do_not_expose_raw_output(tmp_path, evidence, message):
    resource, auth = _records(tmp_path)
    with pytest.raises(ValueError, match=message) as error:
        discover_ssh_snraware(resource, auth, "medium", cancel=Event(),
                              runner=lambda *args, **kwargs: evidence)
    assert "private raw output" not in str(error.value)


@pytest.mark.parametrize("folder", ["relative", "../up", "/base/../elsewhere", r"C:\remote", "/new\nline"])
def test_invalid_folder_never_starts_ssh(tmp_path, folder):
    resource, auth = _records(tmp_path)

    def unexpected(*args, **kwargs):
        pytest.fail("SSH must not be started")

    with pytest.raises(ValueError, match="absolute Linux folder"):
        discover_ssh_snraware(resource, auth, "small", folder=folder, cancel=Event(), runner=unexpected)


def test_cancel_before_start_never_starts_ssh(tmp_path):
    resource, auth = _records(tmp_path)
    cancel = Event()
    cancel.set()

    def unexpected(*args, **kwargs):
        pytest.fail("SSH must not be started")

    with pytest.raises(ValueError, match="canceled"):
        discover_ssh_snraware(resource, auth, "small", cancel=cancel, runner=unexpected)


def _run(*command, env=None):
    return subprocess.run(command, env=env, check=True, capture_output=True, text=True, timeout=20,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()


def _checkout(source):
    if shutil.which("git") is None:
        pytest.skip("Synthetic installation requires Git")
    inference = source / "src/snraware/projects/mri/denoising/inference.py"
    inference.parent.mkdir(parents=True)
    inference.write_text("raise RuntimeError('discovery must not import inference')\n", encoding="utf-8")
    _run("git", "-C", str(source), "init", "-q")
    _run("git", "-C", str(source), "add", "src")
    _run("git", "-C", str(source), "-c", "user.name=REDEEM test", "-c", "user.email=test@example.test",
         "commit", "-qm", "Synthetic checkout")
    return _run("git", "-C", str(source), "rev-parse", "HEAD")


def _launcher(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("This fixture cannot run as Python.\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _checkpoint(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data", bytes(1024 * 1024))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inspect(home, model, *, folder=""):
    env = {**os.environ, "HOME": str(home), "USERPROFILE": str(home)}
    payload = json.dumps({"folder": folder, "model": model})
    return json.loads(_run(sys.executable, "-B", "-c", _REMOTE_SOURCE, payload, env=env))


def test_remote_source_finds_checkout_and_hashes_only_selected_model(tmp_path):
    root = tmp_path / "SNRAware"
    commit = _checkout(root)
    launcher = _launcher(root / ".venv/bin/python")
    model = root / "medium/snraware_medium_model.pts"
    digest = _checkpoint(model)
    pointer = root / "small/snraware_small_model.pts"
    pointer.parent.mkdir()
    pointer.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    result = _inspect(tmp_path, "medium")
    assert result == {"runtime": {
        "executable": str(launcher), "source": str(root.resolve()), "source_commit": commit,
        "model": str(model.resolve()), "model_sha256": digest,
    }}
    assert _inspect(tmp_path, "small") == {"error": "missing"}


def test_remote_source_finds_managed_layout_and_honors_saved_pins(tmp_path):
    root = tmp_path / "flow-tools/snraware-public-release"
    source = root / "source"
    commit = _checkout(source)
    launcher = _launcher(root / "python.sh")
    models = tmp_path / "models"
    model = models / "large/snraware_large_model.pts"
    digest = _checkpoint(model)
    record = {
        "runtime_root": str(root), "python_launcher": str(launcher), "models_root": str(models),
        "source_commit": commit,
        "model_files": [{"path": "large/snraware_large_model.pts", "sha256": digest}],
    }
    manifest = root / "installation.json"
    manifest.write_text(json.dumps(record), encoding="utf-8")
    assert _inspect(tmp_path, "large") == {"runtime": {
        "executable": str(launcher), "source": str(source.resolve()), "source_commit": commit,
        "model": str(model.resolve()), "model_sha256": digest,
    }}
    record["model_files"][0]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(record), encoding="utf-8")
    assert _inspect(tmp_path, "large") == {"error": "changed"}


def test_remote_source_asks_to_disambiguate_and_accepts_explicit_folder(tmp_path):
    for root in (tmp_path / "SNRAware", tmp_path / "src/SNRAware"):
        _checkout(root)
        _launcher(root / ".venv/bin/python")
        _checkpoint(root / "small/snraware_small_model.pts")
    assert _inspect(tmp_path, "small") == {"error": "ambiguous"}
    result = _inspect(tmp_path, "small", folder="~/src/SNRAware")
    assert result["runtime"]["source"] == str((tmp_path / "src/SNRAware").resolve())

