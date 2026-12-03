"""Readout QC and opt-in FFT profile scaling for Desktop reference outputs."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from redeem import (
    CartesianKSpace, DenoisingPair, ImageVolume, NoiseMeasurements, ProcessingResult, calibrate_noise,
    centered_transform,
)
from redeem_desktop import denoising
from redeem_desktop.workspace import ReconstructionSettings, Workspace


@pytest.fixture
def linked_acquisition(tmp_path):
    shape = (4, 8, 64)
    measured = np.tile(np.arange(shape[1]) % 2 == 0, (shape[0], 1))
    source = CartesianKSpace(
        data=np.zeros(shape, dtype=np.complex64), measured_mask=measured,
        metadata={'source_sha256': 'study', 'source_dataset': 'dataset'},
    )
    rng = np.random.default_rng(42)
    noise = NoiseMeasurements(
        readouts=rng.normal(size=(24, shape[-1])) + 1j * rng.normal(size=(24, shape[-1])), source_id='noise',
        metadata={'origin': 'dedicated_rf_off', 'compatibility_checked': True,
                  'rf_off_evidence': 'synthetic fixture', 'matched_acquisition_sha256': 'study',
                  'matched_acquisition_dataset': 'dataset'},
    )
    image = ImageVolume(data=rng.normal(size=shape) + 1j * rng.normal(size=shape))
    result = ProcessingResult(
        non_denoised=image, measured_mask=measured, provenance={'reconstruction': {'method': 'cs_bart'}},
    )
    settings = ReconstructionSettings(
        method='cs_bart', max_iterations=30, regularization=.01,
        binding_id='bart-test', binding_sha256='bart-configuration',
    )
    return Workspace(tmp_path / 'scan.h5', 'scan', source, result=result, settings=settings, portable_noise=noise)


@pytest.fixture
def completed_reference(linked_acquisition, tmp_path):
    acquisition = linked_acquisition
    image, _ = denoising._prepare(
        acquisition.result.non_denoised, acquisition, 'noise_reference', None, acquisition.portable_noise,
    )
    qc = denoising._normalization_qc(image, None, 'noise_reference', None)
    # Restored sessions retain the normalization in the QC record.
    restored = ImageVolume(data=image.data, units=image.units)
    return denoising.DenoisingOutput(
        DenoisingPair(input_image=restored, output_image=restored), qc, {},
        {'source': {'acquisition': 'study', 'dataset': 'dataset',
                    'support': denoising._array_hash(acquisition.source.measured_mask)}}, tmp_path, True,
    )


def test_noise_reference_qc_shows_measured_magnitudes_and_standard_fit(
        linked_acquisition, completed_reference):
    calibration = calibrate_noise(linked_acquisition.portable_noise)
    previous = deepcopy(completed_reference.normalization_qc)
    profile = denoising.noise_reference_readout_profile(linked_acquisition, completed_reference)

    np.testing.assert_array_equal(profile['mean'], calibration.mean_magnitude)
    np.testing.assert_array_equal(profile['fitted'], calibration.fit['expected_mean_magnitude'])
    assert profile['fit_problem'] is None
    assert completed_reference.normalization_qc == previous


def test_noise_reference_qc_keeps_measured_trace_if_fit_fails(
        linked_acquisition, completed_reference, monkeypatch):
    def failed_fit(noise):
        raise ValueError('Synthetic fit failure')

    monkeypatch.setattr(denoising, 'calibrate_noise', failed_fit)
    profile = denoising.noise_reference_readout_profile(linked_acquisition, completed_reference)
    readout_images = centered_transform(linked_acquisition.portable_noise.readouts, (-1,), inverse=True)
    np.testing.assert_array_equal(profile['mean'], np.mean(np.abs(readout_images), axis=0))
    assert profile['fitted'] is None and profile['fit_problem']


def test_noise_reference_qc_requires_matching_acquisition_and_recorded_noise(
        linked_acquisition, completed_reference, monkeypatch):
    def unexpected_fit(noise):
        pytest.fail('A mismatched source was fitted')

    monkeypatch.setattr(denoising, 'calibrate_noise', unexpected_fit)
    with pytest.raises(ValueError, match='matched acquisition is unavailable'):
        denoising.noise_reference_readout_profile(None, completed_reference)
    saved_source = completed_reference.provenance['source']
    other_dataset = replace(completed_reference, provenance={'source': {**saved_source, 'dataset': 'other'}})
    with pytest.raises(ValueError, match='linked acquisition differs'):
        denoising.noise_reference_readout_profile(linked_acquisition, other_dataset)
    noise = linked_acquisition.portable_noise
    changed = replace(linked_acquisition, portable_noise=replace(noise, readouts=noise.readouts * 2))
    with pytest.raises(ValueError, match='noise measurements differ'):
        denoising.noise_reference_readout_profile(changed, completed_reference)


def test_fft_profile_and_scale_only_corrects_existing_image_and_separates_rolloff_cache(
        tmp_path, linked_acquisition, monkeypatch):
    def unexpected_reconstruction(*args, **kwargs):
        pytest.fail('An FFT or POCS reconstruction was requested')

    monkeypatch.setattr(denoising, 'normalize_fft_image', unexpected_reconstruction)
    monkeypatch.setattr(denoising, 'reconstruct_snr_pocs', unexpected_reconstruction)
    calls = []

    def fake_denoiser(image, **kwargs):
        calls.append(image)
        return ProcessingResult(
            non_denoised=image,
            denoising_pair=DenoisingPair(input_image=image, output_image=image),
            provenance={'denoising': {'method': 'snraware_public'}},
        )

    binding = SimpleNamespace(binding={'id': 'tool'}, provenance=lambda: {'configuration_sha256': 'pin'},
                              runtime=lambda: None)
    monkeypatch.setattr(denoising, 'denoise_snraware_ssh', fake_denoiser)
    monkeypatch.setattr(denoising, 'denoising_bindings', lambda: {'snraware_public': (binding,)})
    residual_qc = denoising.residual_qc

    def full_support_qc(pair, *, measured_mask):
        assert measured_mask is None
        return residual_qc(pair, measured_mask=measured_mask)

    monkeypatch.setattr(denoising, 'residual_qc', full_support_qc)
    acquisition = linked_acquisition
    image = acquisition.result.non_denoised
    settings = denoising.DenoisingSettings(
        method='snraware_public', normalization='noise_profile_reference',
        binding_id='tool', binding_sha256='pin',
    )
    assert denoising.automatic_normalization(acquisition) == 'roi'
    first = denoising.run_denoising(image, settings, tmp_path, workspace=acquisition)
    repeated = denoising.run_denoising(image, settings, tmp_path, workspace=acquisition)
    rolled_off = replace(settings, include_edge_rolloff=True)
    second = denoising.run_denoising(image, rolled_off, tmp_path, workspace=acquisition)
    assert repeated.reused and len(calls) == 2 and second.path != first.path
    for result, correct_edge in ((first, False), (second, True)):
        expected_fit = calibrate_noise(acquisition.portable_noise, include_edge_rolloff=correct_edge)
        sigma = expected_fit.sigma * np.sqrt(acquisition.source.measured_mask.mean())
        reference = result.normalization_qc['acquired_noise_reference']
        np.testing.assert_allclose(result.pair.input_image.data, image.data / expected_fit.relative_profile / sigma)
        assert reference['sigma_image'] == pytest.approx(sigma)
        assert reference['profile_correction'] and reference['readouts'] == 24
        assert result.pair.input_image.units == 'FFT-reference units'
        assert result.normalization_qc['profile']['fitted'] == expected_fit.fit['expected_mean_magnitude']
    assert first.provenance['settings']['include_edge_rolloff'] is False
    assert 'include_edge_rolloff' not in second.provenance['settings']
