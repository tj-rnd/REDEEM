"""Read-only discovery of compatible SNRAware installations on one nominated SSH computer."""

import json
from pathlib import Path, PurePosixPath
import shlex
from types import SimpleNamespace

from redeem.resource_gui.model import template
from redeem.resources import validate_profile
from redeem.resources.access import _ssh_options, run_probe


_MODELS = ("small", "medium", "large")
_FIELDS = {"executable", "source", "source_commit", "model", "model_sha256"}
_FAILURES = {
    "missing": "No compatible installation was found in the checked folders. "
               "Enter the SNRAware installation folder or import a REDEEM site profile.",
    "ambiguous": "More than one compatible installation was found. "
                 "Enter the folder of the installation you want to use.",
    "too_many": "The automatic search reached its folder limit. Enter the SNRAware installation folder.",
    "changed": "The installation no longer matches its recorded source commit or model checksum. "
               "Check the installation before connecting.",
}
_REMOTE_SOURCE = r'''
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import zipfile


SOURCE_FILE = Path("src/snraware/projects/mri/denoising/inference.py")
MIN_MODEL_BYTES = 1024 * 1024
MAX_MODEL_BYTES = 1024 * 1024 * 1024


def model_file(path):
    try:
        info = path.stat()
        return (stat.S_ISREG(info.st_mode) and MIN_MODEL_BYTES <= info.st_size <= MAX_MODEL_BYTES
                and zipfile.is_zipfile(path))
    except OSError:
        return False


def source_head(source):
    if not (source / SOURCE_FILE).is_file():
        return None
    try:
        head = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(source), "rev-parse", "--verify", "HEAD"],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=4,
        )
        commit = head.stdout.decode("ascii").strip()
        return commit if head.returncode == 0 and re.fullmatch(r"[a-f0-9]{40}", commit) else None
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return None


def managed_installation(root, relative_model):
    manifest = root / "installation.json"
    try:
        info = manifest.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
            return None
        with manifest.open("rb") as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            return None
        record = json.loads(raw)
        launcher = Path(record["python_launcher"])
        models = Path(record["models_root"])
        pins = [item["sha256"] for item in record["model_files"] if item.get("path") == relative_model]
        commit = record["source_commit"]
        if (Path(record["runtime_root"]).resolve() != root.resolve()
                or not launcher.is_absolute() or not models.is_absolute()
                or len(pins) != 1 or not re.fullmatch(r"[a-f0-9]{64}", pins[0])
                or not re.fullmatch(r"[a-f0-9]{40}", commit)):
            return None
        return launcher, root / "source", models / relative_model, commit, pins[0]
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return None


def checkout_installations(root, relative_model):
    for source in (root, root / "source"):
        if not (source / SOURCE_FILE).is_file():
            continue
        launchers = (root / "python.sh", source / ".venv/bin/python")
        models = (source / relative_model, source / "models" / relative_model,
                  root / relative_model, root / "models" / relative_model,
                  source / Path(relative_model).name, root / Path(relative_model).name)
        for launcher in dict.fromkeys(launchers):
            for model in dict.fromkeys(models):
                yield launcher, source, model, None, None


def sha256(path):
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or not MIN_MODEL_BYTES <= before.st_size <= MAX_MODEL_BYTES:
            return None
        digest = hashlib.sha256()
        remaining = before.st_size
        while remaining:
            block = stream.read(min(remaining, 1024 * 1024))
            if not block:
                return None
            digest.update(block)
            remaining -= len(block)
        after = os.fstat(stream.fileno())
        if stream.read(1) or (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            return None
        return digest.hexdigest()


def inspect(spec):
    home = Path.home()
    if spec["folder"]:
        roots = [Path(spec["folder"]).expanduser()]
    else:
        roots = [home / name for name in ("SNRAware", "snraware", "src/SNRAware", "src/snraware")]
        for base in (home / "flow-tools", home / "redeem-tools"):
            try:
                with os.scandir(base) as entries:
                    for index, entry in enumerate(entries):
                        if index >= 128:
                            return {"error": "too_many"}
                        if entry.name.startswith("snraware-public-") and entry.is_dir():
                            roots.append(Path(entry.path))
                            if len(roots) > 16:
                                return {"error": "too_many"}
            except OSError:
                continue

    model_name = spec["model"]
    relative_model = f"{model_name}/snraware_{model_name}_model.pts"
    matches = {}
    changed = False
    for root in dict.fromkeys(path.resolve() for path in roots):
        managed = managed_installation(root, relative_model)
        candidates = (managed,) if managed else checkout_installations(root, relative_model)
        for launcher, source, model, pinned_commit, pinned_hash in candidates:
            if not launcher.is_file() or not os.access(launcher, os.X_OK) or not model_file(model):
                continue
            commit = source_head(source)
            if not commit:
                continue
            if pinned_commit and commit != pinned_commit:
                changed = True
                continue
            # Keep the executable path as selected. Resolving a venv's Python symlink
            # would lose the virtual environment when REDEEM runs the worker.
            matches[(launcher, source.resolve(), model.resolve())] = commit, pinned_hash
            if len(matches) > 1:
                return {"error": "ambiguous"}
    if not matches:
        return {"error": "changed" if changed else "missing"}
    ((launcher, source, model), (commit, pinned_hash)), = matches.items()
    digest = sha256(model)
    if not digest or (pinned_hash and digest != pinned_hash):
        return {"error": "changed"}
    return {"runtime": {"executable": str(launcher), "source": str(source), "source_commit": commit,
                        "model": str(model), "model_sha256": digest}}


if hasattr(signal, "alarm"):
    signal.alarm(50)
try:
    print(json.dumps(inspect(json.loads(sys.argv[1]))))
except (OSError, ValueError, RuntimeError):
    sys.exit(1)
'''


def _installation_folder(folder: str) -> str:
    if type(folder) is not str:
        raise ValueError("Enter an absolute Linux folder or one starting with ~/.")
    folder = folder.strip()
    if not folder:
        return ""
    if folder == "~":
        folder = "~/"
    path = PurePosixPath(folder)
    if (len(folder) > 1024 or any(ord(char) < 32 or ord(char) == 127 for char in folder)
            or "\\" in folder or ".." in path.parts
            or not (path.is_absolute() or folder.startswith("~/"))):
        raise ValueError("Enter an absolute Linux folder or one starting with ~/.")
    return folder


def discover_ssh_snraware(resource, auth, model_name, *, folder="", cancel, runner=run_probe) -> dict:
    """Return candidate tool fields after an explicit read-only SSH inspection."""
    resource = validate_profile(resource)
    auth = validate_profile(auth)
    if (resource["record_type"] != "resource" or resource["backend"] not in ("ssh", "ssh_bart", "ssh_snraware")
            or not resource["enabled"] or auth["record_type"] != "auth"
            or auth["provider"] not in ("ssh_agent", "ssh_key_reference") or not auth.get("enabled", True)):
        raise ValueError("Choose an enabled SSH computer and sign-in.")
    if model_name not in _MODELS:
        raise ValueError("Choose Small, Medium or Large before finding SNRAware.")
    folder = _installation_folder(folder)
    if cancel.is_set():
        raise ValueError("SNRAware search canceled.")

    target = f"{auth['username']}@{resource['endpoint']}"
    payload = json.dumps({"folder": folder, "model": model_name})
    remote_command = shlex.join(["python3", "-B", "-c", _REMOTE_SOURCE, payload])
    command = ["ssh", "-a", "-x", *_ssh_options(SimpleNamespace(auth=auth)), target, remote_command]
    landed = runner(command, timeout=55, cancel=cancel)
    if landed.status == "canceled" or cancel.is_set():
        raise ValueError("SNRAware search canceled.")
    if landed.status == "timeout":
        raise ValueError("SNRAware search timed out. Check the SSH connection and try the installation folder.")
    if landed.status != "passed":
        raise ValueError("Could not inspect the SSH computer. Check the saved sign-in and trusted host key.")

    try:
        values = json.loads(landed.output)
        if not isinstance(values, dict):
            raise ValueError()
        if set(values) == {"error"} and type(values["error"]) is str and values["error"] in _FAILURES:
            found_error = _FAILURES[values["error"]]
        elif set(values) == {"runtime"} and isinstance(values["runtime"], dict):
            found_error = None
        else:
            raise ValueError()
    except (TypeError, ValueError, RecursionError):
        raise ValueError("The SSH computer returned an invalid SNRAware discovery response.") from None
    if found_error:
        raise ValueError(found_error)

    runtime = values["runtime"]
    if set(runtime) != _FIELDS:
        raise ValueError("The SSH computer returned incomplete SNRAware installation details.")
    draft = template("binding", "ssh_snraware", Path.cwd())
    draft.update(id="discovery", resource_id=resource["id"], auth_id=auth["id"])
    draft["runtime"].update(runtime, model_name=model_name)
    try:
        validate_profile(draft)
    except ValueError:
        raise ValueError("The SSH computer returned invalid SNRAware paths or checksums.") from None
    return runtime

