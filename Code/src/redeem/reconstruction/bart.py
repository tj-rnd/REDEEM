"""External BART PICS adapter: single-coil Cartesian wavelet, TV or TGV."""

from dataclasses import dataclass, field
from numbers import Real
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from ..contracts import CartesianKSpace, ImageVolume, ProcessingResult
from .fft import centered_transform, has_nonstandard_mrd2_lattice


def _temporary_root() -> Path:
    root = os.environ.get('REDEEM_LOCAL_ROOT')
    if root:
        return Path(root) / 'cache' / 'tmp'
    if os.name == 'nt':
        return Path(os.environ['LOCALAPPDATA']) / 'REDEEM' / 'cache' / 'tmp'
    return Path(tempfile.gettempdir()) / 'redeem'


@dataclass(frozen=True, kw_only=True)
class BartRuntime:
    """External command configuration; no install or process on construction.

    Windows defaults to Ubuntu/WSL, other systems to native bart. Override via
    fields or REDEEM_BART_EXECUTABLE / REDEEM_BART_WSL_DISTRIBUTION / REDEEM_LOCAL_ROOT.
    All working files are temporary, outside the source and OneDrive trees.
    """

    executable: str = field(default_factory=lambda: os.environ.get('REDEEM_BART_EXECUTABLE', 'bart'))
    wsl_distribution: str | None = field(default_factory=lambda: os.environ.get('REDEEM_BART_WSL_DISTRIBUTION', 'Ubuntu') if os.name == 'nt' else None)
    temporary_root: Path = field(default_factory=_temporary_root)
    timeout_seconds: float = 600
    threads: int = 2

    def __post_init__(self):
        if not self.executable or self.timeout_seconds <= 0 or not np.isfinite(self.timeout_seconds):
            raise ValueError('BART executable and a finite positive timeout are required')
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError('BART threads must be a positive integer')
        root = Path(self.temporary_root).resolve()
        excluded = [Path(__file__).resolve().parents[4]]
        excluded += [Path(os.environ[key]).resolve() for key in ('OneDrive', 'OneDriveCommercial', 'OneDriveConsumer') if os.environ.get(key)]
        if any(root == path or path in root.parents for path in excluded):
            raise ValueError('BART temporary_root must be outside the REDEEM workspace and OneDrive')
        object.__setattr__(self, 'temporary_root', root)

    def workspace(self):
        """Return a context manager that cleans up this run's temporary files."""
        self.temporary_root.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(prefix='redeem-bart-', dir=self.temporary_root)

    def run(self, arguments: list[str], directory: Path) -> dict:
        """Execute argument vectors without a shell; raise on failure/timeout."""
        command = [self.executable, *arguments]
        if self.wsl_distribution:
            command = ['wsl.exe', '--distribution', self.wsl_distribution, '--cd', '/',
                       '--exec', 'env', f'OMP_NUM_THREADS={self.threads}', *command]
        started = time.perf_counter()
        try:
            process = subprocess.run(command, cwd=self.temporary_root if self.wsl_distribution else directory, capture_output=True, text=True,
                                     timeout=self.timeout_seconds, check=False,
                                     env={**os.environ, 'OMP_NUM_THREADS': str(self.threads)},
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f'Cannot run BART: {error}') from error
        if process.returncode:
            raise RuntimeError(f'BART exited with {process.returncode}:\n{process.stderr[-4000:]}\n{process.stdout[-4000:]}')
        return {'command': command, 'stdout': process.stdout, 'stderr': process.stderr,
                'backend': 'wsl' if self.wsl_distribution else 'local',
                'seconds': time.perf_counter() - started}

    def file_prefix(self, directory: Path) -> str:
        """Translate a Windows working directory using the selected WSL mount."""
        if not self.wsl_distribution:
            return str(directory) + os.sep
        try:
            result = subprocess.run(['wsl.exe', '--distribution', self.wsl_distribution, '--cd', '/',
                                     '--exec', 'wslpath', '-a', '-u', str(directory)],
                                    capture_output=True, text=True, check=True, timeout=self.timeout_seconds,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(f'Cannot map BART temporary directory into WSL: {error}') from error
        return result.stdout.strip().rstrip('/') + '/'


def _write_cfl(path: Path, data: np.ndarray) -> None:
    # BART stores complex64, dimension 0 fastest (Fortran order).
    path.with_suffix('.hdr').write_text('# Dimensions\n' + ' '.join(map(str, data.shape)) + '\n', encoding='ascii')
    path.with_suffix('.cfl').write_bytes(np.asarray(data, dtype=np.complex64).tobytes(order='F'))


def _read_cfl(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    lines = path.with_suffix('.hdr').read_text(encoding='ascii').splitlines()
    dims = tuple(map(int, lines[1].split()))
    if dims[:len(shape)] != shape or any(n != 1 for n in dims[len(shape):]):
        raise ValueError(f'Unexpected BART dimensions: {dims}; expected {shape}')
    if path.with_suffix('.cfl').stat().st_size != int(np.prod(shape)) * 8:
        raise ValueError('Unexpected BART output size')
    data = np.fromfile(path.with_suffix('.cfl'), dtype=np.complex64).reshape(shape, order='F')
    if not np.isfinite(data).all():
        raise ValueError('BART output must be finite')
    return data


def reconstruct_pics(kspace: CartesianKSpace, *, prior: str = 'wavelet', regularization: float = 0.01,
                   max_iterations: int = 100, output_units: str = 'brightness',
                   runtime: BartRuntime | None = None) -> ProcessingResult:
    """Single-coil 3D BART PICS with wavelet, TV or TGV and unity sensitivities.

    wavelet uses unchanged dau2/FISTA defaults; TV/TGV use ADMM, four inner CG
    iterations, rho 0.1 and dynamic adjustment. All use flags 7, joint flags 0.
    Lambda 0.01 is a starting value, not a validated universal TV/TGV penalty.

    Input is measured complex (z,y,x), never POCS-completed data. Explicit mask
    is passed even for acquired zeros. Working files/solver use complex64;
    output is complex128 in the original unitary brightness scale. Lambda is
    relative to the zero-filled image RMS, NOT calibrated noise or SNR units.
    BART's additional automatic scaling and random cycle spinning are disabled.
    Data fidelity is penalized, not an exact acquired-coefficient constraint.
    """
    if not isinstance(kspace, CartesianKSpace):
        raise TypeError('reconstruct_pics requires CartesianKSpace')
    if has_nonstandard_mrd2_lattice(kspace):
        raise ValueError('BART PICS requires a centered Cartesian lattice. Use FFT for this MRD2 acquisition.')
    if prior not in ('wavelet','tv','tgv'):
        raise ValueError('prior must be wavelet, tv or tgv')
    if isinstance(regularization, (bool, np.bool_)) or not isinstance(regularization, Real) or not np.isfinite(regularization) or regularization < 0:
        raise ValueError('regularization must be finite and nonnegative')
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError('max_iterations must be a positive integer')
    if kspace.data.dtype not in (np.dtype('complex64'), np.dtype('complex128')):
        raise ValueError('BART supports complex64/complex128 input with a complex64 solver')
    runtime = runtime or BartRuntime()
    scale = float(np.linalg.norm(kspace.data.astype(np.complex128).ravel()) / np.sqrt(kspace.data.size))
    if not np.isfinite(scale) or (scale == 0 and np.any(kspace.data)):
        raise ValueError('BART amplitude scale is out of range')
    scale = scale or 1.0
    xyz = kspace.data.transpose(2, 1, 0).astype(np.complex128) / scale
    # PICS modulates both data and unity maps before its unshifted FFT.
    # This phase converts REDEEM's fftshift/ifftshift convention into that model,
    # including odd-grid one-voxel shifts and even-grid global phase factors.
    for axis, length in enumerate(xyz.shape):
        center = length // 2
        phase = np.exp(2j * np.pi * ((center * center - 2 * center * np.arange(length)) % length) / length)
        view = [1, 1, 1]
        view[axis] = length
        xyz *= phase.reshape(view)
    shape = xyz.shape
    with runtime.workspace() as temporary:
        directory = Path(temporary)
        version = runtime.run(['version'], directory)['stdout'].strip()
        prefix = runtime.file_prefix(directory)
        _write_cfl(directory / 'data', xyz)
        _write_cfl(directory / 'sens', np.ones(shape, np.complex64))
        _write_cfl(directory / 'mask', np.broadcast_to(kspace.measured_mask.T[None, :, :], shape))
        regularizer={'wavelet':'W','tv':'T','tgv':'G'}[prior]
        solver = ['--fista','--wavelet','dau2'] if prior=='wavelet' else ['--admm','-C','4','-u','0.1','-D']
        penalty=f'{regularizer}:7:0:{float(regularization):.17g}'
        execution = runtime.run(['pics', '-w', '1', '-n', *solver, '-i', str(max_iterations),
                                 '-R', penalty, '-p', prefix + 'mask',
                                 prefix + 'data', prefix + 'sens', prefix + 'image'], directory)
        image_data = _read_cfl(directory / 'image', shape).transpose(2, 1, 0).astype(np.complex128) * scale
    image = ImageVolume(data=image_data, units=output_units, geometry=kspace.geometry, metadata=kspace.metadata)
    # Report measured-data fit without claiming exact restoration or convergence.
    predicted = centered_transform(image.data)
    measured = kspace.measured_mask
    denominator = float(np.linalg.norm(kspace.data[measured].astype(np.complex128).ravel()))
    residual = float(np.linalg.norm((predicted[measured] - kspace.data[measured]).ravel()))
    acquired, total = int(measured.sum()), int(measured.size)
    return ProcessingResult(non_denoised=image, measured_mask=measured, provenance={'reconstruction': {
        'method': {'wavelet':'cs_bart','tv':'pics_bart_tv','tgv':'pics_bart_tgv'}[prior], 'axes_zyx': (0, 1, 2), 'transform': 'centered_unitary',
        'fully_sampled': acquired == total, 'sampling_treatment': 'wavelet_cs' if prior=='wavelet' else 'pics_'+prior,
        'acquired_readouts': acquired, 'total_readouts': total, 'acquired_fraction': acquired / total,
        'support_source': kspace.metadata.get('support_source', 'provided_mask'),
        'shape_zyx': kspace.data.shape, 'input_dtype': str(kspace.data.dtype),
        'solver_dtype': 'complex64', 'output_dtype': str(image.data.dtype),
        'regularization': float(regularization), 'prior':prior, 'bart_regularizer':penalty,
        'spatial_flags_xyz':7, 'joint_flags':0,
        'solver':'FISTA' if prior=='wavelet' else 'ADMM',
        'admm':None if prior=='wavelet' else {'inner_cg_iterations':4,'rho_initial':0.1,'dynamic_rho':True},
        **({'wavelet':'dau2','wavelet_axes_xyz':(0,1,2)} if prior=='wavelet' else {}),
        'penalty_weights':{'lambda':float(regularization),'definition':'BART '+regularizer+' prior; fixed version-defined operators and relative weights'},
        **({'tgv_proximal_weights':[float(regularization),float(regularization)],
            'tgv_operator_convention':'BART v0.9.00: unhalved symmetrized derivative; equivalent alpha=lambda,beta=2*lambda for half-symmetric derivative'}
           if prior=='tgv' and version.lstrip('v').startswith('0.9.00') else {}),
        'max_iterations': max_iterations,
        'bart_centering_adapter': 'Input phase exp(2pi*i*(c^2-2*c*k)/N), each axis, c=floor(N/2)',
        'convergence': 'Not inferred from successful process completion; inspect BART log',
        'amplitude_scale': scale, 'amplitude_scale_definition': 'RMS of zero-filled unitary image',
        'bart_internal_inverse_scale': 1, 'scale_restored': True,
        'measured_relative_l2_residual': residual / denominator if denominator else None,
        'filtering': None, 'normalization': None,
        'bart': {'version': version, **execution},
    }})


def reconstruct_cs(kspace: CartesianKSpace, *, regularization: float = 0.01,
                   max_iterations: int = 100, output_units: str = 'brightness',
                   runtime: BartRuntime | None = None) -> ProcessingResult:
    """Compatible wavelet-PICS entry point; unchanged dau2/FISTA defaults."""
    return reconstruct_pics(kspace,prior='wavelet',regularization=regularization,
        max_iterations=max_iterations,output_units=output_units,runtime=runtime)
