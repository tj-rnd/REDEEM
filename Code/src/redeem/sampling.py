"""Independent mask generation and retrospective whole-readout undersampling."""

import hashlib
from pathlib import Path

import numpy as np

from .contracts import CartesianKSpace
from .reconstruction.bart import BartRuntime, _read_cfl


def cartesian_mask(shape_zy: tuple[int, int], *, pattern: str = 'poisson',
                   acceleration_zy: tuple[float, float] = (2, 2), calibration: int | tuple[int, int] = 8,
                   seed: int = 0, variable_density: bool = True,
                   runtime: BartRuntime | None = None) -> tuple[np.ndarray, dict]:
    """Generate a boolean (z,y) mask and reproducible settings/provenance.

    Patterns: BART 2D Poisson-disc, fixed-count random, or centered regular grid.
    Acceleration is requested separately for z/y; report actual acceleration,
    including the fully sampled centre, rather than claiming the target.
    calibration is a square width or explicit (z,y) widths. Existing integer
    Poisson settings retain their BART-native behavior. Rectangles use BART's
    contained minimum-width square, then retain the entire requested rectangle.
    This changes phase-encode support only; all x samples of a line are kept.
    Poisson distance is on the index grid, not calibrated physical k-space.
    """
    if len(shape_zy) != 2 or any(type(n) is not int or n < 1 for n in shape_zy):
        raise ValueError('shape_zy must contain two positive integers')
    if len(acceleration_zy) != 2 or any(not np.isfinite(a) or a < 1 for a in acceleration_zy):
        raise ValueError('acceleration_zy must contain two finite values >= 1')
    centre = (calibration, calibration) if type(calibration) is int else calibration
    if (not isinstance(centre, tuple) or len(centre) != 2 or
            any(type(c) is not int or not 0 <= c <= n for c, n in zip(centre, shape_zy)) or
            ((centre[0] == 0) != (centre[1] == 0))):
        raise ValueError('calibration must be a square width or (z,y) widths fitting the grid')
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError('seed must be an integer in [0, 2**31-1]')
    if type(variable_density) is not bool:
        raise ValueError('variable_density must be bool')
    z, y = shape_zy
    rz, ry = map(float, acceleration_zy)
    execution = None
    if pattern == 'poisson':
        runtime = runtime or BartRuntime()
        with runtime.workspace() as temporary:
            directory = Path(temporary)
            prefix = runtime.file_prefix(directory)
            version = runtime.run(['version'], directory)['stdout'].strip()
            args = ['poisson', '-Y', str(y), '-Z', str(z), '-y', str(ry), '-z', str(rz),
                    '-C', str(min(centre)), '-s', str(seed)]
            if variable_density:
                args.append('-v')
            execution = runtime.run([*args, prefix + 'pattern'], directory)
            raw = _read_cfl(directory / 'pattern', (1, y, z))[0].T
            if not np.all((raw == 0) | (raw == 1)):
                raise ValueError('BART Poisson mask must be binary')
            mask = raw.real.astype(bool)
            execution['version'] = version
            if type(calibration) is not int and centre[0]:
                z0, y0 = z // 2 - centre[0] // 2, y // 2 - centre[1] // 2
                mask[z0:z0 + centre[0], y0:y0 + centre[1]] = True
    elif pattern in ('random', 'regular'):
        zz, yy = np.indices(shape_zy)
        mask = np.zeros(shape_zy, bool)
        if pattern == 'regular':
            if not rz.is_integer() or not ry.is_integer():
                raise ValueError('Regular-grid accelerations must be integers')
            mask = ((zz - z // 2) % int(rz) == 0) & ((yy - y // 2) % int(ry) == 0)
        if centre[0]:
            z0, y0 = z // 2 - centre[0] // 2, y // 2 - centre[1] // 2
            mask[z0:z0 + centre[0], y0:y0 + centre[1]] = True
        if pattern == 'random':
            count = max(1, int(round(z * y / (rz * ry))), int(mask.sum()))
            available = np.flatnonzero(~mask.ravel())
            chosen = np.random.default_rng(seed).choice(available, count - int(mask.sum()), replace=False)
            mask.ravel()[chosen] = True
    else:
        raise ValueError('pattern must be poisson, random, or regular')
    if not mask.any():
        raise ValueError('Mask is empty; adjust acceleration or calibration')
    mask.setflags(write=False)
    return mask, {
        'pattern': pattern, 'shape_zy': shape_zy, 'acceleration_zy': (rz, ry),
        'calibration': calibration, 'seed': seed,
        'centre_shape_zy': centre, 'centre_fraction': (centre[0] * centre[1]) / (z * y),
        'variable_density': variable_density if pattern == 'poisson' else None,
        'acquired_readouts': int(mask.sum()), 'total_readouts': int(mask.size),
        'acquired_fraction': float(mask.mean()), 'actual_acceleration': mask.size / int(mask.sum()),
        'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(), 'bart': execution,
    }


def undersample(kspace: CartesianKSpace, mask_zy: np.ndarray, *, settings: dict | None = None) -> CartesianKSpace:
    """Return a new zero-filled acquisition with explicitly retained readouts.

    Never alter the source or add absent samples. A retained acquired zero stays
    measured. Settings describe the generated mask; the actual mask is checked
    and hashed independently so caller metadata cannot redefine its support.
    """
    if not isinstance(kspace, CartesianKSpace):
        raise TypeError('undersample requires CartesianKSpace')
    mask = np.asarray(mask_zy)
    if mask.dtype != np.bool_ or mask.shape != kspace.measured_mask.shape or not mask.any():
        raise ValueError('Mask must be nonempty boolean (z,y) matching the source')
    if np.any(mask & ~kspace.measured_mask):
        raise ValueError('Undersampling cannot add unmeasured source readouts')
    return CartesianKSpace(data=np.where(mask[:, :, None], kspace.data, 0), measured_mask=mask,
                           geometry=kspace.geometry, metadata={**kspace.metadata,
        'support_source': 'retrospective_explicit_mask',
        'parent_support_source': kspace.metadata.get('support_source', 'provided_mask'),
        'retrospective_sampling': {**(settings or {}),
            'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(),
            'retained_readouts': int(mask.sum()), 'source_measured_readouts': int(kspace.measured_mask.sum())},
    })
