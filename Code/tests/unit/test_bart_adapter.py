from pathlib import Path
import subprocess

import numpy as np
import pytest

from redeem import BartRuntime, CartesianKSpace, reconstruct_cs
from redeem.reconstruction import bart
from redeem.reconstruction.bart import _write_cfl, _read_cfl


def test_cfl_storage_uses_xyz_dimension_zero_fastest(tmp_path):
    data = np.arange(24).reshape(2, 3, 4) + 1j
    path = tmp_path / 'array'
    _write_cfl(path, data)
    np.testing.assert_array_equal(np.fromfile(path.with_suffix('.cfl'), np.complex64), data.ravel(order='F'))
    np.testing.assert_array_equal(_read_cfl(path, (2, 3, 4)), data)
    with pytest.raises(ValueError, match='dimensions'):
        _read_cfl(path, (4, 3, 2))
    path.with_suffix('.cfl').write_bytes(b'')
    with pytest.raises(ValueError, match='size'):
        _read_cfl(path, (2, 3, 4))


@pytest.mark.parametrize('failure', ['error', 'missing', 'timeout'])
def test_external_errors_are_reported_and_temporary_workspace_is_removed(tmp_path, monkeypatch, failure):
    runtime = BartRuntime(executable='bart', wsl_distribution=None, temporary_root=tmp_path)
    def fail(*args, **kwargs):
        if failure == 'missing': raise FileNotFoundError('missing executable')
        if failure == 'timeout': raise subprocess.TimeoutExpired('bart', 1)
        return subprocess.CompletedProcess(args[0], 1, '', 'invalid data')
    monkeypatch.setattr(subprocess, 'run', fail)
    with pytest.raises(RuntimeError):
        with runtime.workspace() as directory:
            runtime.run(['version'], Path(directory))
    assert not list(tmp_path.glob('redeem-bart-*'))


def test_temporary_files_cannot_be_in_code_or_configured_onedrive(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='outside'):
        BartRuntime(temporary_root=Path(bart.__file__).resolve().parents[4] / 'tmp')
    monkeypatch.setenv('OneDrive', str(tmp_path))
    with pytest.raises(ValueError, match='outside'):
        BartRuntime(temporary_root=tmp_path / 'cache')


@pytest.mark.parametrize('parameters', [{'regularization': -1}, {'regularization': float('nan')},
                                       {'regularization': True}, {'regularization': 1j},
                                       {'regularization': 'bad'}, {'max_iterations': 0}])
def test_invalid_solver_controls_do_not_launch_bart(parameters):
    source = CartesianKSpace(data=np.ones((4, 6, 8), np.complex64), measured_mask=np.ones((4, 6), bool))
    with pytest.raises(ValueError):
        reconstruct_cs(source, **parameters)
