"""Import a portable SNRAware deployment profile into the local catalogue."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import re
from types import MappingProxyType

from redeem.resource_gui.model import ProfileEditor, key, template
from redeem.resources import validate_profile
from redeem.resources.validation import _service_url, compatible_runtimes


_REQUIRED_RUNTIME = {
    "tyger": {"image", "model_sha256", "model_path", "runtime_python"},
    "ssh_snraware": {"executable", "source", "source_commit", "model", "model_sha256"},
}
_OPTIONAL_RUNTIME = {
    "tyger": {"node_pool", "cpu", "timeout_seconds", "poll_seconds"},
    "ssh_snraware": {"model_name", "remote_root", "gpu_device", "timeout_seconds"},
}
_OPERATION = {"tyger": "snraware", "ssh_snraware": "snraware_public"}
_SSH_BACKENDS = {"ssh", "ssh_bart", "ssh_snraware"}
_MAX_PROFILE_BYTES = 1024 * 1024


@dataclass(frozen=True)
class SiteProfile:
    name: str
    endpoint: str
    kind: str
    runtime: Mapping[str, object]


def _unique_fields(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("The site profile contains a duplicate field.")
    return values


def _endpoint(kind, value):
    if kind == "tyger":
        return _service_url(value, "endpoint")
    return value.lower()


def read_site_profile(path: Path, *, local_root: Path, forbidden_roots=()) -> SiteProfile:
    """Read one credential-free v1 deployment JSON and apply local defaults."""
    with Path(path).open("rb") as stream:
        raw = stream.read(_MAX_PROFILE_BYTES + 1)
    if len(raw) > _MAX_PROFILE_BYTES:
        raise ValueError("The site profile is larger than 1 MiB.")
    try:
        payload = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_fields)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("Choose a valid UTF-8 SNRAware site profile JSON.") from None
    if type(payload) is not dict or set(payload) != {"schema_version", "name", "endpoint", "runtime"}:
        raise ValueError("A site profile requires schema_version, name, endpoint and runtime.")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("This SNRAware site profile version is unsupported.")
    runtime = payload["runtime"]
    if type(runtime) is not dict or runtime.get("kind") not in ("tyger", "ssh_snraware"):
        raise ValueError("Choose a site profile for Tyger or SNRAware over SSH.")
    kind = runtime["kind"]
    required = _REQUIRED_RUNTIME[kind]
    fields = set(runtime) - {"kind"}
    if not required <= fields:
        raise ValueError("The site profile is missing deployment fields.")
    if not fields <= required | _OPTIONAL_RUNTIME[kind]:
        raise ValueError("The site profile contains unsupported runtime fields.")
    local_root = Path(local_root)
    resource = template("resource", "tyger" if kind == "tyger" else "ssh", local_root)
    resource.update(id="site", name=payload["name"], endpoint=payload["endpoint"])
    validate_profile(resource, forbidden_roots=forbidden_roots)
    binding = template("binding", kind, local_root)
    binding.update(id="site", resource_id="site", auth_id="site")
    binding["runtime"].update(runtime)
    checked = validate_profile(binding, forbidden_roots=forbidden_roots)
    return SiteProfile(resource["name"], _endpoint(kind, resource["endpoint"]), kind,
                       MappingProxyType(checked["runtime"]))


def _ssh_auth_records(catalogue, profile):
    resource_ids = {r["id"] for r in catalogue
                    if r["record_type"] == "resource" and r["enabled"] and
                    r["backend"] in _SSH_BACKENDS and _endpoint(profile.kind, r["endpoint"]) == profile.endpoint}
    auth_ids = {r["auth_id"] for r in catalogue
                if r["record_type"] == "binding" and r["resource_id"] in resource_ids}
    return tuple(r for r in catalogue
                 if r["record_type"] == "auth" and r["id"] in auth_ids and
                 r["provider"] in ("ssh_agent", "ssh_key_reference"))


def ssh_site_logins(editor: ProfileEditor, profile: SiteProfile) -> tuple[dict, ...]:
    """List saved enabled SSH sign-ins already associated with this endpoint."""
    if profile.kind != "ssh_snraware":
        return ()
    return tuple(r for r in _ssh_auth_records(editor.catalogue, profile) if r.get("enabled", True))


def _auth_for_site(catalogue, profile, local_root, *, username, identity_file, auth_id):
    if profile.kind == "tyger":
        if username is not None or identity_file is not None or auth_id is not None:
            raise ValueError("A Tyger profile uses your own Tyger CLI sign-in.")
        draft = template("auth", "tyger_cli_session", local_root)
        draft["server_url"] = profile.endpoint
        matching = [r for r in catalogue if r["record_type"] == "auth" and
                    r["provider"] == "tyger_cli_session" and _endpoint(profile.kind, r["server_url"]) == profile.endpoint]
    else:
        existing = _ssh_auth_records(catalogue, profile)
        if auth_id is not None:
            if username is not None or identity_file is not None:
                raise ValueError("Choose a saved SSH sign-in or enter new SSH details.")
            selected = next((r for r in existing if r["id"] == auth_id and r.get("enabled", True)), None)
            if selected is None:
                raise ValueError("Choose an enabled saved SSH sign-in for this host.")
            return [selected], None
        if not username or not username.strip():
            raise ValueError("Enter your username on the SSH computer.")
        username = username.strip()
        provider = "ssh_key_reference" if identity_file else "ssh_agent"
        draft = template("auth", provider, local_root)
        draft["username"] = username
        if identity_file:
            draft["identity_file"] = str(identity_file)
        matching = [r for r in existing if r["provider"] == provider and
                    r["username"] == username and r.get("identity_file") == draft.get("identity_file")]
    enabled = [r for r in matching if r.get("enabled", True)]
    if matching and not enabled:
        raise ValueError("The matching sign-in is disabled in Compute resources.")
    return enabled, None if enabled else draft


def _unused_id(editor, kind, label):
    stem = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or kind
    if not stem[0].isalpha():
        stem = f"{kind}-{stem}"
    stem = stem[:56].rstrip("-")
    used = {r["id"] for r in editor.catalogue if r["record_type"] == kind}
    candidate, suffix = stem, 2
    while candidate in used:
        candidate = f"{stem}-{suffix}"
        suffix += 1
    return candidate


def save_site_profile(editor: ProfileEditor, profile: SiteProfile, *, username: str | None = None,
                      identity_file: str | Path | None = None,
                      auth_id: str | None = None) -> tuple[str, str]:
    """Save or reuse the local SNRAware binding without opening a connection."""
    if editor.snapshot is None or editor.store.scope != "local" or editor.dirty:
        raise ValueError("Load a clean local Compute resources catalogue before connecting.")
    catalogue = editor.catalogue
    local_root = editor.store.path.parent
    operation = _OPERATION[profile.kind]
    matches = [r for r in catalogue if r["record_type"] == "resource" and
               profile.kind in compatible_runtimes(r["backend"]) and _endpoint(profile.kind, r["endpoint"]) == profile.endpoint]
    enabled = [r for r in matches if r["enabled"]]
    if matches and not enabled:
        raise ValueError("The matching resource is disabled in Compute resources.")
    ready = [r for r in enabled if operation in r["declared_operations"]]
    resource_ids = {r["id"] for r in ready}
    logins, new_login = _auth_for_site(catalogue, profile, local_root, username=username,
                                      identity_file=identity_file, auth_id=auth_id)
    login_ids = {r["id"] for r in logins}
    runtime = dict(profile.runtime)
    if profile.kind == "tyger":
        runtime.update(executable="tyger", run_root=str(local_root / "test-runs"))

    matches = [r for r in catalogue if r["record_type"] == "binding" and
               r["resource_id"] in resource_ids and r["auth_id"] in login_ids and r["runtime"] == runtime]
    binding = next((r for r in matches if r["enabled"]), None)
    if binding is not None:
        identity = key(binding)
        editor.saved_access_choice(identity, operation)
        return identity
    if matches:
        raise ValueError("The matching SNRAware tool is disabled in Compute resources.")

    changes = []
    if ready:
        resource = ready[0]
    elif enabled:
        existing_resource = next((r for r in enabled if editor.editable(key(r))), None)
        if existing_resource is None:
            raise ValueError("Ask the catalogue owner to enable SNRAware for this resource.")
        resource = {**existing_resource, "declared_operations": [*existing_resource["declared_operations"], operation]}
        changes.append((resource, key(existing_resource)))
    else:
        backend = "tyger" if profile.kind == "tyger" else "ssh"
        resource = template("resource", backend, local_root)
        resource.update(id=_unused_id(editor, "resource", profile.name), name=profile.name,
                        endpoint=profile.endpoint)
        changes.append((resource, None))
    login = new_login if new_login is not None else logins[0]
    if new_login is not None:
        login["id"] = _unused_id(editor, "auth", f"{resource['id']}-login")
        changes.append((login, None))
    binding = template("binding", profile.kind, local_root)
    binding.update(id=_unused_id(editor, "binding", f"{profile.name}-{profile.kind}"),
                   resource_id=resource["id"], auth_id=login["id"], runtime=runtime)
    changes.append((binding, None))

    previous = editor.records.copy()
    try:
        for record, original in changes:
            identity = editor.apply(record, original_key=original)
        editor.save()
    except (OSError, ValueError):
        editor.records = previous
        raise
    return identity
