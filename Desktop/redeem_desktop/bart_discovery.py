"""Read-only discovery of installed BART using the selected SSH sign-in."""

from dataclasses import dataclass
import json
import shlex
from types import SimpleNamespace

from redeem.resources import validate_profile
from redeem.resources.access import _ssh_options, run_probe
from redeem.resources.validation import _posix_path, compatible_runtimes

from .snraware_discovery import _installation_folder


_MAX_EXECUTABLES = 8
_MAX_GPU_INDICES = 64
_FAILURES = {
    "missing": "No working BART installation was found. Enter its installation folder, or set Executable or launcher directly.",
    "too_many": "The automatic search reached its limit. Enter the BART installation folder.",
}
_REMOTE_SOURCE = r'''
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys


def command(args, stdout=subprocess.DEVNULL):
    try:
        completed = subprocess.run(
            args, stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.DEVNULL,
            timeout=3, check=False,
        )
        return completed.returncode, completed.stdout
    except (OSError, subprocess.TimeoutExpired):
        return -1, None


def bart_paths(folder):
    return [folder / "bart", folder / "bin" / "bart"]


def installations(paths):
    found, seen = [], set()
    for path in paths:
        try:
            target = path.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if target in seen or not target.is_file() or not os.access(path, os.X_OK):
            continue
        seen.add(target)
        if len(seen) > 8:
            return None
        if command([str(path), "version"])[0] == 0 and command([str(path), "pics", "-h"])[0] == 0:
            # Keep the invocation path so a launcher or symlink keeps its behavior.
            found.append(str(path))
    return found


def home_paths(home):
    paths = [home / ".local/bin/bart", home / "bin/bart"]
    for name in ("bart", "BART", "src/bart", "src/BART"):
        paths.extend(bart_paths(home / name))
    for base in (home / "flow-tools", home / "redeem-tools", home / "software"):
        try:
            with os.scandir(base) as entries:
                for index, entry in enumerate(entries):
                    if index >= 128:
                        return None
                    name = entry.name.casefold()
                    if (name == "bart" or name.startswith("bart-")) and entry.is_dir():
                        paths.extend(bart_paths(Path(entry.path)))
        except OSError:
            continue
    return paths


def suggested_work_folder(home):
    # BART creates its own per-run directory at execution. Inspect only.
    work = (home / ".cache/redeem").resolve()
    if home not in work.parents:
        return None
    existing = work
    while not existing.exists():
        existing = existing.parent
    if existing.is_dir() and os.access(existing, os.W_OK | os.X_OK):
        return str(work)
    return None


def gpu_indices():
    code, output = command(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE,
    )
    if code != 0:
        return []
    values = output.split()
    if len(values) > 64 or any(not item.isdigit() or len(item) > 4 for item in values):
        return []
    return sorted(set(map(int, values)))


def inspect(spec):
    home = Path.home().resolve()
    if spec["folder"]:
        found = installations(bart_paths(Path(spec["folder"]).expanduser()))
    else:
        on_path = shutil.which("bart")
        found = installations([Path(on_path).absolute()]) if on_path else []
        if not found:
            paths = home_paths(home)
            found = installations(paths) if paths is not None else None
    if found is None:
        return {"error": "too_many"}
    if not found:
        return {"error": "missing"}
    return {"executables": found, "remote_root": suggested_work_folder(home), "gpu_indices": gpu_indices()}


if __name__ == "__main__":
    signal.alarm(48)
    try:
        print(json.dumps(inspect(json.loads(sys.argv[1]))))
    except (OSError, ValueError, RuntimeError):
        sys.exit(1)
'''


@dataclass(frozen=True)
class BartDiscovery:
    executables: tuple[str, ...]
    remote_root: str | None
    gpu_indices: tuple[int, ...]


def _read_result(output):
    values = json.loads(output)
    if type(values) is not dict:
        raise ValueError()
    if set(values) == {"error"} and type(values["error"]) is str and values["error"] in _FAILURES:
        return _FAILURES[values["error"]]
    if set(values) != {"executables", "remote_root", "gpu_indices"}:
        raise ValueError()
    paths, root, gpus = values["executables"], values["remote_root"], values["gpu_indices"]
    if (type(paths) is not list or not 1 <= len(paths) <= _MAX_EXECUTABLES
            or any(type(path) is not str or len(path) > 1024 for path in paths) or len(set(paths)) != len(paths)):
        raise ValueError()
    for path in paths:
        _posix_path(path, "runtime.executable")
    if root is not None:
        _posix_path(root, "runtime.remote_root")
        if len(root) > 1024:
            raise ValueError()
    if (type(gpus) is not list or len(gpus) > _MAX_GPU_INDICES
            or any(type(index) is not int or not 0 <= index <= 9999 for index in gpus)
            or len(set(gpus)) != len(gpus)):
        raise ValueError()
    return BartDiscovery(tuple(paths), root, tuple(gpus))


def discover_ssh_bart(resource, auth, *, folder="", cancel, runner=run_probe) -> BartDiscovery:
    """Find BART without installing software, writing files, or running PICS."""
    resource = validate_profile(resource)
    auth = validate_profile(auth)
    if (resource["record_type"] != "resource" or "ssh_bart" not in compatible_runtimes(resource["backend"])
            or not resource["enabled"] or auth["record_type"] != "auth"
            or auth["provider"] not in ("ssh_agent", "ssh_key_reference") or not auth.get("enabled", True)):
        raise ValueError("Choose an enabled SSH computer and sign-in.")
    folder = _installation_folder(folder)
    if cancel.is_set():
        raise ValueError("BART search canceled.")

    target = f"{auth['username']}@{resource['endpoint']}"
    payload = json.dumps({"folder": folder})
    remote_command = shlex.join(["python3", "-B", "-c", _REMOTE_SOURCE, payload])
    command = ["ssh", "-a", "-x", *_ssh_options(SimpleNamespace(auth=auth)), target, remote_command]
    landed = runner(command, timeout=55, cancel=cancel)
    if landed.status == "canceled" or cancel.is_set():
        raise ValueError("BART search canceled.")
    if landed.status == "timeout":
        raise ValueError("BART search timed out. Check the SSH connection or enter the installation folder.")
    if landed.status != "passed":
        raise ValueError("Could not inspect the SSH computer. Check the saved sign-in and trusted host key.")

    try:
        result = _read_result(landed.output)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("The SSH computer returned an invalid BART discovery response.") from None
    if isinstance(result, str):
        raise ValueError(result)
    return result
