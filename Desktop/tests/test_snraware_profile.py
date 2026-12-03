import json

import pytest

from redeem.resource_gui.model import ProfileEditor, template
from redeem.resources import ProfileConflictError, ProfileStore, ProfileValidationError, configured_resources
from redeem_desktop.snraware_profile import read_site_profile, save_site_profile, ssh_site_logins


def editor_at(folder, *, external_paths=()):
    editor = ProfileEditor(ProfileStore(folder / "profiles.json", external_paths=external_paths))
    editor.reload()
    return editor


def tyger_document():
    return {
        "schema_version": 1,
        "name": "Example research site",
        "endpoint": "https://TYGER.example.org:443/jobs/",
        "runtime": {
            "kind": "tyger",
            "image": "example.org/snraware:v1",
            "model_sha256": "a" * 64,
            "model_path": "/models/snraware.pt",
            "runtime_python": "/opt/env/bin/python",
        },
    }


def ssh_document(host="gpu.example.org"):
    return {
        "schema_version": 1,
        "name": "Research workstation",
        "endpoint": host,
        "runtime": {
            "kind": "ssh_snraware",
            "executable": "/opt/redeem/run-snraware",
            "source": "/opt/snraware",
            "source_commit": "b" * 40,
            "model": "/opt/models/snraware.pt",
            "model_sha256": "a" * 64,
        },
    }


def read_document(folder, document):
    path = folder / "site.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return read_site_profile(path, local_root=folder)


def test_tyger_site_uses_machine_local_defaults_and_reuses_saved_records(tmp_path):
    profile = read_document(tmp_path, tyger_document())
    assert profile.name == "Example research site"
    assert profile.endpoint == "https://tyger.example.org/jobs"
    assert profile.runtime["executable"] == "tyger"
    assert profile.runtime["run_root"] == str(tmp_path / "test-runs")
    assert profile.runtime["cpu"] == 4

    editor = editor_at(tmp_path)
    binding = save_site_profile(editor, profile)
    record = editor.get(binding)
    assert editor.get(("auth", record["auth_id"]))["server_url"] == profile.endpoint
    assert [choice.binding["id"] for choice in configured_resources(editor.catalogue, "snraware")] == [
        binding[1]
    ]
    content = editor.store.path.read_bytes()
    assert save_site_profile(editor, profile) == binding
    assert editor.store.path.read_bytes() == content


@pytest.mark.parametrize("field,value", [
    ("executable", r"C:\site\login.bat"),
    ("run_root", r"C:\site\jobs"),
    ("username", "different-user"),
    ("identity_file", "/path/to/key"),
])
def test_tyger_site_rejects_portable_authentication_and_local_overrides(tmp_path, field, value):
    document = tyger_document()
    document["runtime"][field] = value
    with pytest.raises(ValueError, match="unsupported runtime fields"):
        read_document(tmp_path, document)


def test_site_rejects_portable_credentials_and_unpinned_model(tmp_path):
    document = tyger_document()
    document["password"] = "value from a separate application"
    with pytest.raises(ValueError, match="requires schema_version"):
        read_document(tmp_path, document)
    document.pop("password")
    document["runtime"]["model_sha256"] = "latest"
    with pytest.raises(ProfileValidationError, match=r"runtime.model_sha256"):
        read_document(tmp_path, document)


def test_site_rejects_duplicate_endpoint_before_preview(tmp_path):
    path = tmp_path / "site.json"
    text = json.dumps(tyger_document()).replace(
        '"endpoint":', '"endpoint": "https://other.example.org", "endpoint":',
    )
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate field"):
        read_site_profile(path, local_root=tmp_path)


def test_ssh_site_reuses_only_enabled_host_specific_auth(tmp_path):
    editor = editor_at(tmp_path)
    profile = read_document(tmp_path, ssh_document("GPU.example.org"))
    binding = save_site_profile(editor, profile, username="scientist")
    record = editor.get(binding)
    logins = ssh_site_logins(editor, profile)
    assert [login["id"] for login in logins] == [record["auth_id"]]
    assert logins[0]["provider"] == "ssh_agent"

    other = read_document(tmp_path, ssh_document("other.example.org"))
    assert not ssh_site_logins(editor, other)
    with pytest.raises(ValueError, match="saved SSH sign-in for this host"):
        save_site_profile(editor, other, auth_id=record["auth_id"])

    document = ssh_document()
    document["runtime"]["model_sha256"] = "c" * 64
    second = read_document(tmp_path, document)
    second_record = editor.get(save_site_profile(editor, second, auth_id=record["auth_id"]))
    assert second_record["resource_id"] == record["resource_id"]
    assert second_record["auth_id"] == record["auth_id"]
    assert second_record["id"] != record["id"]
    assert save_site_profile(editor, profile, username="scientist") == binding

    editor.set_enabled(("auth", record["auth_id"]), False)
    editor.save()
    assert not ssh_site_logins(editor, profile)
    with pytest.raises(ValueError, match="sign-in is disabled"):
        save_site_profile(editor, profile, username="scientist")


def test_ssh_site_keeps_private_key_reference_only_in_local_store(tmp_path):
    editor = editor_at(tmp_path)
    private_key = tmp_path / "site-identity"
    private_key.write_text("test data", encoding="utf-8")
    profile = read_document(tmp_path, ssh_document())
    binding = save_site_profile(editor, profile, username="scientist", identity_file=private_key)
    login = editor.get(("auth", editor.get(binding)["auth_id"]))
    assert login["provider"] == "ssh_key_reference"
    assert login["identity_file"] == str(private_key)
    assert "identity_file" not in profile.runtime
    assert "site-identity" not in (tmp_path / "site.json").read_text(encoding="utf-8")
    assert "test data" not in editor.store.path.read_text(encoding="utf-8")


@pytest.mark.parametrize("kind", ["binding", "resource", "auth"])
def test_site_does_not_restore_a_disabled_record(tmp_path, kind):
    editor = editor_at(tmp_path)
    profile = read_document(tmp_path, tyger_document())
    identity = save_site_profile(editor, profile)
    binding = editor.get(identity)
    if kind != "binding":
        identity = kind, binding[kind + "_id"]
    editor.set_enabled(identity, False)
    editor.save()
    content = editor.store.path.read_bytes()
    with pytest.raises(ValueError, match="disabled in Compute resources"):
        save_site_profile(editor, profile)
    assert editor.store.path.read_bytes() == content


def test_site_reuses_shared_resource_and_keeps_auth_local(tmp_path):
    shared_store = ProfileStore(tmp_path / "shared.json", scope="shared")
    shared = template("resource", "tyger", tmp_path)
    shared.update(id="site-managed", name="Administrator catalogue", endpoint="https://tyger.example.org/jobs")
    shared_store.save([shared], expected_token=shared_store.load().token)
    original_shared = shared_store.path.read_bytes()

    editor = editor_at(tmp_path, external_paths=(shared_store.path,))
    profile = read_document(tmp_path, tyger_document())
    binding = editor.get(save_site_profile(editor, profile))
    assert binding["resource_id"] == "site-managed"
    assert {record["record_type"] for record in editor.records} == {"auth", "binding"}
    assert shared_store.path.read_bytes() == original_shared


def test_site_save_rolls_back_all_drafts_on_concurrent_edit(tmp_path):
    stale = editor_at(tmp_path)
    current = editor_at(tmp_path)
    profile = read_document(tmp_path, tyger_document())
    save_site_profile(current, profile)
    content = current.store.path.read_bytes()

    with pytest.raises(ProfileConflictError):
        save_site_profile(stale, profile)

    assert not stale.dirty
    assert not stale.records
    assert current.store.path.read_bytes() == content
