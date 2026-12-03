"""Readout-profile correction and noise-derived scaling; no Gaussian filtering."""

from dataclasses import dataclass
import hashlib
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np

from ..contracts import CartesianKSpace, ImageVolume, NoiseMeasurements, ProcessingResult
from ..reconstruction.fft import centered_transform, has_nonstandard_mrd2_lattice, reconstruct_fft


def _readonly(array):
    result = np.array(array, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, eq=False)
class NoiseCalibration:
    """Read-only calibration arrays in readout-image coordinates and raw units.

    sigma is the component RMS after profile division, not a background-fitted
    SD. The image component scale is sigma * sqrt(acquired fraction), under
    the stated FFT/noise assumptions. For POCS it is only the historical
    measured-support estimate; nonlinear propagation is not validated. It is
    not a general CS propagation model.
    """
    raw_readouts: np.ndarray
    readout_images: np.ndarray
    mean_magnitude: np.ndarray
    observed_power: np.ndarray
    fitted_power: np.ndarray
    relative_profile: np.ndarray
    sigma: float
    fit: Mapping
    provenance: Mapping

    def __post_init__(self):
        raw = np.asarray(self.raw_readouts)
        n = raw.shape[-1] if raw.ndim == 2 else 0
        if not n or not raw.shape[0] or raw.dtype.kind != 'c':
            raise ValueError('Calibration requires complex (measurement,x) readouts')
        if np.shape(self.readout_images) != raw.shape:
            raise ValueError('Calibration readout-image shape mismatch')
        for name in ('raw_readouts', 'readout_images', 'mean_magnitude', 'observed_power',
                     'fitted_power', 'relative_profile'):
            value = np.asarray(getattr(self, name))
            if not np.isfinite(value).all() or (name not in ('raw_readouts','readout_images') and value.shape != (n,)):
                raise ValueError('Calibration arrays must be finite and shape-compatible')
            object.__setattr__(self, name, _readonly(value))
        if (np.any(self.fitted_power <= 0) or np.any(self.relative_profile <= 0) or
                not np.isfinite(self.sigma) or self.sigma <= 0):
            raise ValueError('Calibration power, relative profile and sigma must be positive')
        object.__setattr__(self, 'fit', MappingProxyType(dict(self.fit)))
        object.__setattr__(self, 'provenance', MappingProxyType(dict(self.provenance)))


def peripheral_noise(kspace: CartesianKSpace, *, fraction: float = .10) -> NoiseMeasurements:
    """Approximate noise with the outermost measured (z,y) readouts by radius.

    Matches the historical brain selection: normalized encoding-index radius,
    upper-quantile selection (including ties), alternating calibration/held-out
    coordinates. Signal contamination is possible; held-out agreement cannot
    prove its absence. Full x readouts are retained; absent lines are excluded.
    """
    if not isinstance(kspace, CartesianKSpace):
        raise TypeError('peripheral_noise requires CartesianKSpace')
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError('Peripheral fraction must be between 0 and 1')
    z, y = kspace.measured_mask.shape
    zz, yy = np.indices((z, y))
    radius = np.sqrt(((zz-z//2)/(z/2))**2 + ((yy-y//2)/(y/2))**2)
    cutoff = float(np.quantile(radius[kspace.measured_mask], 1-fraction))
    outer = np.argwhere(kspace.measured_mask & (radius >= cutoff))
    calibration, heldout = outer[::2], outer[1::2]
    if len(calibration) < 2 or len(heldout) < 1:
        raise ValueError('Too few measured peripheral lines for calibration and held-out checks')
    digest = hashlib.sha256(kspace.data.tobytes()).hexdigest()
    return NoiseMeasurements(readouts=kspace.data[calibration[:,0],calibration[:,1]],
        source_id=digest, metadata={'origin': 'peripheral_proxy', 'compatibility_checked': True,
        'matched_acquisition_sha256': kspace.metadata.get('source_sha256'),
        'source_array_sha256': digest,
        'source_mask_sha256': hashlib.sha256(kspace.measured_mask.tobytes()).hexdigest(),
        'outer_fraction_requested': fraction,
        'radius_cutoff': cutoff, 'selection': 'upper radial quantile including ties; interleaved split',
        'calibration_coordinates_zy': calibration.tolist(), 'heldout_coordinates_zy': heldout.tolist(),
        'warning': 'Approximate noise: peripheral signal/artifacts may bias profile and SNR scale; held-out rows share this risk'})


def snraware_noise(kspace: CartesianKSpace, noise: NoiseMeasurements | None = None) -> NoiseMeasurements:
    """Use supplied calibration; otherwise use the user-authorized peripheral proxy.

    This is a preparation policy, not SNRAware inference. Invalid supplied noise
    is not silently replaced; calibrate_noise will reject unsupported provenance.
    """
    return peripheral_noise(kspace) if noise is None else noise


def _validate_noise_provenance(provenance):
    origin = provenance.get('origin')
    if origin not in ('dedicated_rf_off', 'peripheral_proxy', 'supplied_exploratory') or not provenance.get('compatibility_checked'):
        raise ValueError('Noise requires verified compatibility and dedicated RF-off or proxy provenance')
    if origin == 'supplied_exploratory' and not provenance.get('preprocessing_confirmation'):
        raise ValueError('Supplied calibration requires explicit preprocessing confirmation')
    if origin == 'dedicated_rf_off' and not provenance.get('rf_off_evidence'):
        raise ValueError('Dedicated noise requires RF-off source evidence')



def calibrate_noise(noise: NoiseMeasurements, *, excluded_bins: tuple[int, ...] = (),
                    include_edge_rolloff: bool = True) -> NoiseCalibration:
    """Fit the transferred broad power profile and calculate unfiltered scaling.

    Requires dedicated RF-off evidence, an identified peripheral proxy or explicitly
    supplied exploratory calibration with preprocessing confirmation.
    Excluded bins affect only the fit. With include_edge_rolloff=False, use
    the fitted Lorentzian and floor without the sigmoid taper when calculating the
    correction and component scale. All measured samples remain in the scale
    estimate. No EMI subtraction, demeaning, Gaussian weights or ROI scaling.
    """
    from .profile import fit_profile

    if not isinstance(noise, NoiseMeasurements):
        raise TypeError('calibrate_noise requires NoiseMeasurements')
    if type(include_edge_rolloff) is not bool:
        raise TypeError('include_edge_rolloff must be a bool')
    _validate_noise_provenance(noise.metadata)
    readouts = centered_transform(noise.readouts, (-1,), inverse=True)
    fit = fit_profile(np.abs(readouts), excluded_bins=excluded_bins)
    power = np.asarray(fit['power'])
    provenance = dict(noise.metadata)
    provenance.pop('include_edge_rolloff', None)
    if not include_edge_rolloff:
        position = np.linspace(-1, 1, len(power))
        offset = (position - fit['center_normalized']) / fit['power_hwhm_normalized']
        power = fit['flat_noise_power'] + fit['amplitude_power'] / (1 + offset**2)
        fit.update(power_with_edge_rolloff=fit['power'], power=power.tolist(),
                   expected_mean_magnitude=(np.sqrt(np.pi) / 2 * np.sqrt(power)).tolist(),
                   applied_model='Lorentzian power + floor')
        provenance['include_edge_rolloff'] = False
    amplitude = np.sqrt(power/2)
    q = amplitude / amplitude.mean()
    sigma = float(np.sqrt(np.mean(np.abs(readouts/q)**2)/2))
    return NoiseCalibration(noise.readouts, readouts, np.mean(np.abs(readouts), axis=0),
        np.mean(np.abs(readouts)**2, axis=0), power, q, sigma, fit,
        {**provenance, 'noise_source_id': noise.source_id,
         'noise_array_sha256': hashlib.sha256(noise.readouts.tobytes()).hexdigest(),
         'filtering': None, 'demeaning': False, 'scale_definition': 'sqrt(mean(abs(RO_IFFT(noise)/q)**2)/2)',
         'assumptions': 'matched receiver/preprocessing, zero-mean circular noise, independent encoded readouts; Cartesian unitary FFT with measured-support propagation'})


def fft_reference_noise(kspace: CartesianKSpace, noise: NoiseMeasurements) -> float:
    """Return the raw per-component RMS for a zero-filled unitary Cartesian IFFT.

    The inputs are a native acquisition and matched noise readouts. Pool the
    energy of the real and imaginary components and scale it by the measured
    fraction, assuming independent encoded readouts and circular zero-mean
    noise. The reference uses the uncorrected readout profile and original
    brightness units. It does not estimate residual noise after reconstruction.
    """
    if not isinstance(kspace, CartesianKSpace) or not isinstance(noise, NoiseMeasurements):
        raise TypeError('Expected CartesianKSpace and NoiseMeasurements')
    _validate_noise_provenance(noise.metadata)
    if noise.metadata.get('origin') == 'peripheral_proxy':
        raise ValueError('FFT reference noise requires acquired noise measurements')
    _validate_noise_binding(kspace, noise.readouts.shape[-1], noise.metadata)

    readouts = noise.readouts.astype(np.result_type(noise.readouts.dtype, np.complex128), copy=False)
    peak = max(np.abs(readouts.real).max(), np.abs(readouts.imag).max())
    if not peak:
        raise ValueError('FFT reference noise scale must be positive and finite')
    # Scale the components before squaring to avoid overflow or underflow.
    power = np.mean((readouts.real / peak) ** 2 + (readouts.imag / peak) ** 2)
    sigma = float(peak * np.sqrt(power * kspace.measured_mask.mean() / 2))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('FFT reference noise scale must be positive and finite')
    return sigma


def reconstruct_snr_fft(kspace: CartesianKSpace, calibration: NoiseCalibration) -> ProcessingResult:
    """Correct profile then reconstruct full/zero-filled Cartesian data in SNR units.

    Input arrays/geometry/mask are preserved. Output is complex128; inference
    preparation may explicitly cast later. No Gaussian filtering is available.
    """
    _validate_fft_calibration(kspace, calibration)
    if has_nonstandard_mrd2_lattice(kspace):
        original = reconstruct_fft(kspace)
        image = normalize_fft_image(kspace, original, calibration)
        provenance = dict(original.provenance['reconstruction'])
        return ProcessingResult(non_denoised=image, measured_mask=kspace.measured_mask,
                                provenance={'reconstruction': {**provenance,
                                            'normalization': dict(image.metadata['normalization'])}})
    # RO inverse followed by y/z inverse is equivalent to the full corrected
    # readout FFT -> 3D inverse path, without the redundant pair of x transforms.
    ro = centered_transform(kspace.data, (-1,), inverse=True) / calibration.relative_profile
    acquired_fraction = float(kspace.measured_mask.mean())
    support_gain = float(np.sqrt(acquired_fraction))
    sigma_image = calibration.sigma * support_gain
    image = centered_transform(ro, (0, 1), inverse=True) / sigma_image
    record = {**calibration.provenance, 'sigma_image': sigma_image,
              'sigma_readout': calibration.sigma, 'support_gain': support_gain,
              'profile_fit': dict(calibration.fit), 'method': 'noise_profile_snr_fft',
              'units': 'SNR', 'filtering': None, 'fully_sampled': bool(kspace.measured_mask.all()),
              'sampling_treatment': 'fully_sampled' if acquired_fraction == 1 else 'zero_filled',
              'warning': calibration.provenance.get('warning'),
              'noise_correlation': 'Mask/profile correction can correlate voxels; unit component scale does not imply independent noise'}
    return ProcessingResult(non_denoised=ImageVolume(data=image, units='SNR',
        geometry=kspace.geometry, metadata={**kspace.metadata, 'normalization': record}),
        measured_mask=kspace.measured_mask,
        provenance={'reconstruction': {'method': 'fft', 'transform': 'centered_unitary',
                    'fully_sampled': bool(kspace.measured_mask.all()),
                    'acquired_fraction': acquired_fraction, 'acquired_readouts': int(kspace.measured_mask.sum()),
                    'total_readouts': kspace.measured_mask.size,
                    'sampling_treatment': record['sampling_treatment'],
                    'filtering': None, 'normalization': record}})


def _validate_fft_calibration(kspace, calibration):
    if not isinstance(kspace, CartesianKSpace) or not isinstance(calibration, NoiseCalibration):
        raise TypeError('Expected CartesianKSpace and NoiseCalibration')
    _validate_noise_binding(kspace, len(calibration.relative_profile), calibration.provenance)


def _validate_noise_binding(kspace, readout_length, provenance):
    if kspace.data.shape[-1] != readout_length:
        raise ValueError('Noise and imaging readout lengths differ')
    expected = provenance.get('matched_acquisition_sha256')
    if expected and expected != kspace.metadata.get('source_sha256'):
        raise ValueError('Noise calibration belongs to a different acquisition')
    if ('matched_acquisition_dataset' in provenance and
            provenance['matched_acquisition_dataset'] != kspace.metadata.get('source_dataset')):
        raise ValueError('Noise calibration belongs to a different acquisition dataset')
    if provenance.get('origin') == 'peripheral_proxy':
        if provenance.get('source_array_sha256') != hashlib.sha256(kspace.data.tobytes()).hexdigest():
            raise ValueError('Proxy calibration belongs to different k-space data')
        if provenance.get('source_mask_sha256') != hashlib.sha256(kspace.measured_mask.tobytes()).hexdigest():
            raise ValueError('Proxy calibration belongs to a different measured mask')


def normalize_fft_image(kspace: CartesianKSpace, original: ProcessingResult,
                        calibration: NoiseCalibration) -> ImageVolume:
    """Calibrate an existing plain FFT image, without running another transform.

    Readout profile division commutes with the y/z inverse transforms, so
    IFFT(k)/q equals IFFT of readout-profile-corrected k-space. POCS/CS images
    are rejected; their nonlinear propagation is not established by this identity.
    """
    _validate_fft_calibration(kspace,calibration)
    if (not isinstance(original,ProcessingResult) or
        original.provenance.get('reconstruction',{}).get('method')!='fft' or
        original.provenance.get('reconstruction',{}).get('normalization') or
        original.non_denoised.data.shape!=kspace.data.shape or
        not np.array_equal(original.measured_mask,kspace.measured_mask)):
        raise ValueError('Expected the unnormalized plain FFT result on the same measured grid')
    return _apply_fft_profile(kspace, original.non_denoised, calibration,
                              method='noise_profile_snr_fft', units='SNR', details={})


def normalize_fft_reference_profile(kspace: CartesianKSpace, image: ImageVolume,
                                    calibration: NoiseCalibration) -> ImageVolume:
    """Apply an assumed FFT noise profile to an existing native complex image.

    The caller assumes the measured readout profile applies along the native
    x axis of the supplied brightness image. Each voxel is divided by that
    profile and by the profile-adjusted component RMS times sqrt(measured
    fraction). There is no reconstruction or axis permutation. The output
    uses FFT-reference units. Nonlinear noise propagation is unvalidated.
    """
    _validate_fft_calibration(kspace, calibration)
    provenance = calibration.provenance
    _validate_noise_provenance(provenance)
    if provenance['origin'] == 'peripheral_proxy' or not provenance.get('noise_source_id'):
        raise ValueError('FFT profile reference requires matched acquired noise measurements')
    if not isinstance(image, ImageVolume):
        raise TypeError('Expected ImageVolume')
    if (image.representation != 'complex' or image.units != 'brightness'
            or image.metadata.get('real_only') or image.metadata.get('normalization')
            or image.data.shape != kspace.data.shape):
        raise ValueError('Expected an unnormalized native complex brightness image')

    source_geometry, image_geometry = kspace.geometry, image.geometry
    if source_geometry is not image_geometry and (
            source_geometry is None or image_geometry is None
            or source_geometry.world_frame != image_geometry.world_frame
            or not np.array_equal(source_geometry.affine_xyz_to_world_mm,
                                  image_geometry.affine_xyz_to_world_mm)):
        raise ValueError('Image geometry must match the native acquisition grid')

    details = {
        'readouts': int(calibration.raw_readouts.shape[0]),
        'noise_origin': provenance['origin'],
        'profile_application_assumption': 'FFT readout noise profile and support scaling applied to native image',
        'noise_propagation_validated': False,
    }
    return _apply_fft_profile(kspace, image, calibration, method='acquired_noise_fft_profile_reference',
                              units='FFT-reference units', details=details)


def _apply_fft_profile(kspace, image, calibration, *, method, units, details):
    fraction = float(kspace.measured_mask.mean())
    support_gain = float(np.sqrt(fraction))
    sigma = calibration.sigma * support_gain
    record = {**calibration.provenance, 'method': method,
              'sigma_image': sigma, 'sigma_readout': calibration.sigma, 'support_gain': support_gain,
              'profile_fit': dict(calibration.fit), 'filtering': None, 'demeaning': False,
              'profile_correction': True, 'applied_to_existing_image': True,
              'fully_sampled': bool(kspace.measured_mask.all()), 'acquired_fraction': fraction,
              **details}
    profile = calibration.relative_profile
    lattice = kspace.metadata.get('mrd2_cartesian_lattice')
    if lattice is not None and has_nonstandard_mrd2_lattice(kspace) and lattice['step_cycles_per_m_zyx'][-1] < 0:
        # A negative readout step reverses positions around the centered FFT sample.
        profile = profile[(len(profile) // 2 * 2 - np.arange(len(profile))) % len(profile)]
    return ImageVolume(data=image.data / profile / sigma,
                       units=units, geometry=image.geometry,
                       metadata={**image.metadata, 'normalization': record})


def reconstruct_snr_pocs(kspace: CartesianKSpace, calibration: NoiseCalibration, *,
                         max_iterations: int = 20, tolerance: float = .001) -> ProcessingResult:
    """Reconstruct profile-corrected PF data using matched or explicit supplied calibration.

    Correct the readout-image profile BEFORE POCS, restore absent readouts to
    zero and retain the original measured mask. Divide by the historical
    unfiltered sigma_readout * sqrt(measured fraction) estimate. Unlike plain
    FFT, this scale does not validate nonlinear noise propagation, spatially
    uniform component SD or Rayleigh magnitude statistics. No ROI determines
    calibration. No Gaussian filter is applied. Input arrays remain unchanged.
    """
    from ..reconstruction.pocs import reconstruct_pocs

    _validate_fft_calibration(kspace, calibration)
    if calibration.provenance.get('origin') not in ('dedicated_rf_off','supplied_exploratory'):
        raise ValueError('POCS normalization requires matched dedicated RF-off or explicit supplied calibration')
    if (calibration.provenance.get('origin')=='supplied_exploratory' and
            not calibration.provenance.get('preprocessing_confirmation')):
        raise ValueError('Supplied calibration requires explicit preprocessing confirmation')
    readout_image = centered_transform(kspace.data, (-1,), inverse=True)
    corrected = centered_transform(readout_image / calibration.relative_profile,
                                   (-1,)).astype(kspace.data.dtype)
    corrected[~kspace.measured_mask] = 0
    calibrated_input = CartesianKSpace(data=corrected, measured_mask=kspace.measured_mask,
        geometry=kspace.geometry, metadata=kspace.metadata)
    result = reconstruct_pocs(calibrated_input, max_iterations=max_iterations,
                              tolerance=tolerance)
    fraction = float(kspace.measured_mask.mean())
    sigma = calibration.sigma * float(np.sqrt(fraction))
    record = {**calibration.provenance, 'method':'noise_profile_snr_pocs',
        'sigma_image':sigma, 'sigma_readout':calibration.sigma,
        'support_gain':float(np.sqrt(fraction)), 'acquired_fraction':fraction,
        'profile_fit':dict(calibration.fit), 'profile_correction':True,
        'profile_correction_order':'before_pocs', 'filtering':None, 'demeaning':False,
        'scale_from_roi':False, 'reconstruction_recomputed':True,
        'calibrated_pocs':dict(result.provenance['reconstruction']['pocs']),
        'noise_propagation_validated':False,
        'warning':('Supplied exploratory calibration; POCS with historical measured-support scale; nonlinear noise propagation and Rayleigh magnitude statistics remain unvalidated'
                   if calibration.provenance.get('origin')=='supplied_exploratory' else
                   'RF-off calibrated POCS with historical measured-support scale; nonlinear noise propagation and Rayleigh magnitude statistics remain unvalidated')}
    image = ImageVolume(data=result.non_denoised.data/sigma, units='SNR',
        geometry=kspace.geometry, metadata={**kspace.metadata,'normalization':record})
    return ProcessingResult(non_denoised=image, measured_mask=kspace.measured_mask,
        provenance={'reconstruction':{**result.provenance['reconstruction'],
                                     'normalization':record}})
