"""Transport integrity and failure checks without network access."""
import json
from pathlib import Path
import subprocess
import zipfile

import pytest

from redeem import SshBartRuntime, maraca_runtime
from redeem.reconstruction._archive import pack_archive, unpack_archive


def test_archive_preserves_bytes_and_rejects_unexpected_names_and_sizes(tmp_path):
    data = b'complex data\x00' * 30
    (tmp_path/'data.cfl').write_bytes(data)
    pack_archive(tmp_path/'inputs.zip', ['data.cfl'])
    (tmp_path/'data.cfl').unlink()
    unpack_archive(tmp_path/'inputs.zip', ['data.cfl'], 4096)
    assert (tmp_path/'data.cfl').read_bytes() == data
    with pytest.raises(ValueError, match='size'):
        unpack_archive(tmp_path/'inputs.zip', ['data.cfl'], 2)
    with pytest.raises(ValueError, match='contents'):
        unpack_archive(tmp_path/'inputs.zip', ['image.cfl'], 4096)
    with pytest.raises(ValueError, match='simple filenames'):
        unpack_archive(tmp_path/'inputs.zip', ['../outside'], 4096)


def test_archive_rejects_corrupted_payload(tmp_path):
    with zipfile.ZipFile(tmp_path/'outputs.zip', 'w') as archive:
        archive.writestr('image.cfl', b'changed')
        archive.writestr('manifest.json', json.dumps({'image.cfl': 'not-the-content-hash'}))
    with pytest.raises(ValueError, match='SHA-256'):
        unpack_archive(tmp_path/'outputs.zip', ['image.cfl'], 4096)


@pytest.mark.parametrize('fields', [{'host': '-invalid'}, {'remote_root': '/'},
                                  {'remote_root': '/tmp/../home'}, {'gpu_device': -1},
                                  {'gpu_device': True}, {'wsl_distribution': 'Ubuntu'}])
def test_invalid_runtime_settings_are_rejected(fields):
    with pytest.raises(ValueError):
        SshBartRuntime(**{'host': 'user@server', **fields})


def test_config_keeps_credentials_in_ssh_and_rejects_unknown_fields(tmp_path):
    path = tmp_path/'maraca.json'
    path.write_text(json.dumps({'host': 'user@server', 'executable': '/opt/bart', 'gpu_device': 1}))
    runtime = maraca_runtime(path)
    assert runtime.gpu_device == 1 and runtime.executable == '/opt/bart'
    assert 'BatchMode=yes' in runtime._options() and 'StrictHostKeyChecking=yes' in runtime._options()
    path.write_text(json.dumps({'host': 'user@server', 'executable': '/opt/bart', 'password': 'unused'}))
    with pytest.raises(ValueError, match='configuration'):
        maraca_runtime(path)


def test_remote_workspace_cleanup_is_scoped_and_preserves_primary_error(tmp_path, monkeypatch):
    calls = []
    def ssh(self, args):
        calls.append(args)
        if 'os.rmdir(p)' in args[2]:
            raise RuntimeError('cleanup unavailable')
        return {}
    monkeypatch.setattr(SshBartRuntime, '_ssh', ssh)
    runtime = SshBartRuntime(host='user@server', temporary_root=tmp_path, remote_root='/tmp/redeem')
    with pytest.raises(RuntimeError, match='original') as failure:
        with runtime.workspace():
            raise RuntimeError('original failure')
    assert any('cleanup unavailable' in note for note in failure.value.__notes__)
    assert calls[-1][3].startswith('/tmp/redeem/redeem-bart-')
    assert not list(tmp_path.glob('redeem-bart-*'))
    with pytest.raises(ValueError, match='isolated'):
        runtime.file_prefix(Path('/tmp/unrelated'))


@pytest.mark.parametrize('failure', ['authentication', 'timeout', 'missing'])
def test_ssh_errors_are_explicit_and_never_prompt_or_fall_back(tmp_path, monkeypatch, failure):
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        if failure == 'timeout':
            raise subprocess.TimeoutExpired(command, 1)
        if failure == 'missing':
            raise FileNotFoundError('SSH executable missing')
        return subprocess.CompletedProcess(command, 255, '', 'Permission denied (publickey)')
    monkeypatch.setattr(subprocess, 'run', fail)
    runtime = SshBartRuntime(host='user@server', temporary_root=tmp_path)
    with pytest.raises(RuntimeError):
        runtime.run(['version'], tmp_path)
    assert len(calls) == 1 and 'BatchMode=yes' in calls[0]
