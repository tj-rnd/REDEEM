"""Declared noise/imaging sampling-bandwidth compatibility; no conversion."""

import numpy as np


class NoiseBandwidthError(ValueError):
    """Missing or incompatible declared noise/imaging sampling bandwidth."""


def _check_noise_dwell(noise, imaging):
    """Require the same explicit dwell; no effective-filter bandwidth inference."""
    noise_ns=noise.sample_time_ns
    image_ns=imaging.sample_time_ns
    native_noise=getattr(noise,'_mrd1_sample_time_us',None)
    native_image=getattr(imaging,'_mrd1_sample_time_us',None)
    if any(value is None or not np.isfinite(value) or value<=0 for value in (noise_ns,image_ns)):
        raise NoiseBandwidthError('Noise bandwidth compatibility is not specified: noise and imaging need explicit matching dwell times (sampling bandwidth). Normalization was not applied.')
    if noise_ns!=image_ns or native_noise!=native_image:
        noise_us=native_noise if native_noise is not None else noise_ns/1000
        image_us=native_image if native_image is not None else image_ns/1000
        raise NoiseBandwidthError(f'Noise/imaging dwell mismatch (noise {noise_us:.17g} us; imaging {image_us:.17g} us). Matching sampling bandwidth is required; bandwidth conversion is not implemented. Normalization was not applied.')

