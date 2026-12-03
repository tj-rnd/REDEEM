"""Authenticated SSH transport for the existing BART reconstruction block."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import time
import zipfile

from . import _archive
from .bart import BartRuntime


_INPUTS = ['data.hdr', 'data.cfl', 'sens.hdr', 'sens.cfl', 'mask.hdr', 'mask.cfl']
_OUTPUTS = ['image.hdr', 'image.cfl']


@dataclass(frozen=True, kw_only=True)
class SshBartRuntime(BartRuntime):
    """Run PICS remotely using existing SSH-key/agent authentication.

    Local staging stays outside OneDrive. Per-run remote directories contain
    only derived CFL files; compressed transfer validates SHA-256 both ways.
    gpu_device selects one CUDA-visible GPU; None selects remote CPU for checks.
    No password/private-key contents are read or stored by REDEEM. No CPU fallback.
    """

    host: str
    identity_file: Path | None = None
    remote_root: str = '/tmp/redeem'
    gpu_device: int | None = 0
    wsl_distribution: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@:-]*', self.host):
            raise ValueError('Invalid SSH host/account')
        root = PurePosixPath(self.remote_root)
        if not root.is_absolute() or str(root) == '/' or '..' in root.parts or any(c in str(root) for c in '\n\r\0'):
            raise ValueError('remote_root must be an absolute dedicated POSIX directory')
        if self.gpu_device is not None and (type(self.gpu_device) is not int or self.gpu_device < 0):
            raise ValueError('gpu_device must be a nonnegative integer or None')
        if self.wsl_distribution is not None:
            raise ValueError('SSH runtime does not use a local WSL distribution')
        object.__setattr__(self, 'remote_root', str(root))
        if self.identity_file is not None:
            object.__setattr__(self, 'identity_file', Path(self.identity_file).expanduser().resolve())

    def _options(self) -> list[str]:
        options = ['-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                   '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']
        if self.identity_file:
            options += ['-o', 'IdentitiesOnly=yes', '-i', str(self.identity_file)]
        return options

    def _process(self, command: list[str]) -> dict:
        started = time.perf_counter()
        try:
            process = subprocess.run(command, capture_output=True, text=True, check=False,
                                     timeout=self.timeout_seconds + 30,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f'Maraca SSH/transfer failed: {error}') from error
        if process.returncode:
            raise RuntimeError(f'SSH/transfer exited with {process.returncode}:\n{process.stderr[-4000:]}\n{process.stdout[-2000:]}')
        return {'command': command, 'stdout': process.stdout, 'stderr': process.stderr,
                'seconds': time.perf_counter() - started}

    def _ssh(self, arguments: list[str]) -> dict:
        return self._process(['ssh', *self._options(), self.host, shlex.join(arguments)])

    def _remote_directory(self, directory: Path) -> str:
        name = directory.name
        if not re.fullmatch(r'redeem-bart-[a-z0-9_]+', name):
            raise ValueError('Remote work requires an isolated REDEEM temporary directory')
        return str(PurePosixPath(self.remote_root) / name)

    @contextmanager
    def workspace(self):
        with super().workspace() as temporary:
            directory = Path(temporary)
            remote = self._remote_directory(directory)
            # Create the run directory exclusively, never reuse another run.
            self._ssh(['python3', '-c', 'import os,sys; os.makedirs(sys.argv[1], mode=0o700, exist_ok=True); os.mkdir(sys.argv[2], mode=0o700)', self.remote_root, remote])
            original_error = None
            try:
                yield temporary
            except BaseException as error:
                original_error = error
                raise
            finally:
                # Delete only this adapter's exact known filenames, never rm -r.
                names = [*_INPUTS, *_OUTPUTS, 'inputs.zip', 'outputs.zip', '_archive.py']
                script = 'import os,sys; p=sys.argv[1]; [(os.unlink(os.path.join(p,n)) if os.path.lexists(os.path.join(p,n)) else None) for n in sys.argv[2:]]; os.rmdir(p)'
                try:
                    self._ssh(['python3', '-c', script, remote, *names])
                except RuntimeError as cleanup_error:
                    if original_error is not None:
                        original_error.add_note(str(cleanup_error))
                    else:
                        raise

    def file_prefix(self, directory: Path) -> str:
        return self._remote_directory(directory) + '/'

    def run(self, arguments: list[str], directory: Path) -> dict:
        if arguments == ['version']:
            return self._ssh([self.executable, 'version'])
        if not arguments or arguments[0] != 'pics':
            raise ValueError('SSH BART runtime currently supports version and PICS only')
        started = time.perf_counter()
        remote = self._remote_directory(directory)
        upload_started = time.perf_counter()
        _archive.pack_archive(directory / 'inputs.zip', _INPUTS)
        input_limit = sum((directory / name).stat().st_size for name in _INPUTS) + 65536
        self._process(['scp', '-B', *self._options(), str(directory / 'inputs.zip'),
                       str(Path(_archive.__file__)), f'{self.host}:{remote}/'])
        self._ssh(['python3', remote + '/_archive.py', 'unpack', remote + '/inputs.zip', json.dumps(_INPUTS), str(input_limit)])
        upload_seconds = time.perf_counter() - upload_started
        options = arguments.copy()
        environment = [f'OMP_NUM_THREADS={self.threads}', 'OPENBLAS_NUM_THREADS=1']
        if self.gpu_device is not None:
            options.insert(1, '-g')
            environment.append(f'CUDA_VISIBLE_DEVICES={self.gpu_device}')
        remote_command = ['env', *environment, 'timeout', '--signal=TERM', '--kill-after=5',
                          str(math.ceil(self.timeout_seconds)), self.executable, *options]
        execution = self._ssh(remote_command)
        compute_seconds = execution['seconds']
        download_started = time.perf_counter()
        self._ssh(['python3', remote + '/_archive.py', 'pack', remote + '/outputs.zip', json.dumps(_OUTPUTS)])
        self._process(['scp', '-B', *self._options(), f'{self.host}:{remote}/outputs.zip', str(directory / 'outputs.zip')])
        output_limit = (directory / 'data.cfl').stat().st_size + 65536
        _archive.unpack_archive(directory / 'outputs.zip', _OUTPUTS, output_limit)
        with zipfile.ZipFile(directory / 'inputs.zip') as archive:
            input_hashes = json.loads(archive.read('manifest.json'))
        with zipfile.ZipFile(directory / 'outputs.zip') as archive:
            output_hashes = json.loads(archive.read('manifest.json'))
        return {**execution, 'backend': 'ssh', 'host': self.host, 'gpu_device': self.gpu_device,
                'remote_directory': remote, 'remote_command': remote_command,
                'upload_seconds': upload_seconds, 'compute_seconds': compute_seconds,
                'download_seconds': time.perf_counter() - download_started,
                'transfer_integrity': 'SHA-256 verified for every CFL/HDR in both directions',
                'input_sha256': input_hashes, 'output_sha256': output_hashes,
                'seconds': time.perf_counter() - started}


def maraca_config_path() -> Path:
    """Return the machine-local configuration path without opening a connection."""
    default_root = Path(os.environ['LOCALAPPDATA']) / 'REDEEM' if os.name == 'nt' else Path.home() / '.config' / 'redeem'
    root = Path(os.environ.get('REDEEM_LOCAL_ROOT', default_root))
    return Path(os.environ.get('REDEEM_MARACA_CONFIG', root / 'maraca.json'))


def maraca_runtime(config_path: Path | None = None) -> SshBartRuntime:
    """Read machine-local JSON configuration; credentials stay in SSH/agent.

    Default: REDEEM_MARACA_CONFIG, or REDEEM_LOCAL_ROOT/maraca.json, or Windows
    LOCALAPPDATA/REDEEM/maraca.json (Linux ~/.config/redeem/maraca.json).
    Missing/invalid configuration is an error, never a local CPU fallback.
    """
    if config_path is None:
        config_path = maraca_config_path()
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    allowed = {'host', 'executable', 'identity_file', 'remote_root', 'gpu_device', 'timeout_seconds', 'threads'}
    if not isinstance(config, dict) or set(config) - allowed or not {'host', 'executable'} <= set(config):
        raise ValueError('Invalid Maraca configuration fields; host and executable are required')
    return SshBartRuntime(**config)
