"""Small numerical checks with independent, known Fourier expectations."""

import numpy as np
import pytest

from redeem import CartesianKSpace, ImageGeometry, centered_transform, reconstruct_fft


@pytest.mark.parametrize("shape", [(3, 4, 5), (4, 5, 6), (1, 3, 4)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_round_trip_energy_and_input_preservation(shape, dtype):
    rng = np.random.default_rng(29)
    data = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    before = data.copy()
    spectrum = centered_transform(data)
    recovered = centered_transform(spectrum, inverse=True)
    np.testing.assert_allclose(recovered, data, atol=2e-14, rtol=2e-14)
    np.testing.assert_allclose(np.sum(abs(spectrum)**2), np.sum(abs(data.astype(complex))**2), rtol=2e-14)
    np.testing.assert_array_equal(data, before)


@pytest.mark.parametrize("length", [5, 6])
def test_readout_axis_against_direct_dft_for_odd_and_even_lengths(length):
    # Compare to the Fourier sum itself, not another FFT implementation.
    rng = np.random.default_rng(3)
    data = rng.normal(size=(2, 3, length)) + 1j * rng.normal(size=(2, 3, length))
    indices = np.arange(length) - length // 2
    matrix = np.exp(-2j * np.pi * np.outer(indices, indices) / length) / np.sqrt(length)
    expected = np.einsum("...x,kx->...k", data, matrix)
    np.testing.assert_allclose(centered_transform(data, (-1,)), expected, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(centered_transform(expected, (2,), inverse=True), data, atol=1e-14, rtol=1e-14)


def test_centered_dc_has_known_complex_amplitude():
    shape = (3, 4, 5)
    amplitude = 2 + 3j
    expected_kspace = np.zeros(shape, dtype=complex)
    expected_kspace[tuple(n // 2 for n in shape)] = amplitude * np.sqrt(np.prod(shape))
    np.testing.assert_allclose(centered_transform(np.full(shape, amplitude)), expected_kspace, atol=1e-14)
    result = reconstruct_fft(CartesianKSpace(data=expected_kspace, measured_mask=np.ones(shape[:2], dtype=bool)))
    np.testing.assert_allclose(result.non_denoised.data, amplitude, atol=1e-14)


def test_reconstruction_of_known_off_center_complex_point_and_metadata():
    shape, position, amplitude = (3, 4, 5), (0, 3, 1), 2 - 4j
    # Analytical k-space of one image point fixes sign, axes, and spatial origin.
    frequencies = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    phase = sum(frequency * (point - n // 2) / n for frequency, point, n in zip(frequencies, position, shape))
    spectrum = amplitude * np.exp(-2j * np.pi * phase) / np.sqrt(np.prod(shape))
    expected = np.zeros(shape, dtype=complex)
    expected[position] = amplitude
    geometry = ImageGeometry(affine_xyz_to_world_mm=np.diag([2., 3., 4., 1.]), world_frame="LPS")
    source = CartesianKSpace(data=spectrum, measured_mask=np.ones(shape[:2], dtype=bool), geometry=geometry, metadata={"source_id": "synthetic-point"})
    result = reconstruct_fft(source, output_units="unitary brightness")
    np.testing.assert_allclose(result.non_denoised.data, expected, atol=1e-14)
    np.testing.assert_array_equal(source.data, spectrum)
    assert result.non_denoised.geometry is geometry
    assert result.non_denoised.metadata["source_id"] == "synthetic-point"
    assert result.non_denoised.units == "unitary brightness"
    assert result.denoising_pair is None
    assert result.provenance["reconstruction"]["normalization"] is None


def test_acquired_zero_data_and_partial_support_are_preserved():
    data = np.zeros((2, 3, 4), dtype=np.complex64)
    mask = np.ones((2, 3), dtype=bool)
    result = reconstruct_fft(CartesianKSpace(data=data, measured_mask=mask))
    np.testing.assert_array_equal(result.non_denoised.data, 0)
    assert result.non_denoised.data.dtype == np.complex128
    mask[0, 0] = False
    partial = reconstruct_fft(CartesianKSpace(data=data, measured_mask=mask))
    np.testing.assert_array_equal(partial.non_denoised.data, 0)
    np.testing.assert_array_equal(partial.measured_mask, mask)
    assert partial.provenance['reconstruction']['acquired_fraction'] == 5/6


def test_alternating_phase_encodes_have_known_aliasing_without_amplitude_correction():
    shape = (3, 4, 5)
    point = np.zeros(shape, dtype=complex)
    point[1, 1, 2] = 2 + 3j
    spectrum = centered_transform(point)
    mask = np.ones(shape[:2], dtype=bool)
    mask[:, 1::2] = False
    spectrum[~mask] = 0
    source = CartesianKSpace(data=spectrum, measured_mask=mask)
    result = reconstruct_fft(source)
    expected = (point + np.roll(point, 2, axis=1)) / 2
    np.testing.assert_allclose(result.non_denoised.data, expected, atol=1e-14)
    np.testing.assert_array_equal(result.measured_mask, source.measured_mask)
    assert not result.measured_mask.flags.writeable
    assert result.provenance['reconstruction']['sampling_treatment'] == 'zero_filled'
    assert result.provenance['reconstruction']['acquired_fraction'] == 0.5
    assert result.provenance['reconstruction']['support_source'] == 'provided_mask'
    assert not result.provenance['reconstruction']['fully_sampled']


@pytest.mark.parametrize('pattern', ['partial_fourier', 'elliptical_corners'])
def test_no_missing_coefficients_are_synthesized(pattern):
    rng = np.random.default_rng(3)
    spectrum = rng.normal(size=(5, 6, 7)) + 1j * rng.normal(size=(5, 6, 7))
    mask = np.ones((5, 6), dtype=bool)
    if pattern == 'partial_fourier':
        mask[0] = False
    else:
        mask[0, 0] = mask[-1, -1] = False
    spectrum[~mask] = 0
    result = reconstruct_fft(CartesianKSpace(data=spectrum, measured_mask=mask))
    recovered = centered_transform(result.non_denoised.data)
    np.testing.assert_allclose(recovered[mask], spectrum[mask], atol=1e-14)
    np.testing.assert_allclose(recovered[~mask], 0, atol=1e-14)
    np.testing.assert_array_equal(result.measured_mask, mask)


@pytest.mark.parametrize("axes", [(), (0, 0), (0, -3), (3,), (True,), (1.5,)])
def test_invalid_axes_are_rejected(axes):
    with pytest.raises(ValueError):
        centered_transform(np.ones((2, 3, 4)), axes)


@pytest.mark.parametrize("data", [np.zeros((0, 3)), np.array(1), np.array([np.nan]), np.array([np.inf]), np.array(["signal"])])
def test_invalid_transform_data_are_rejected(data):
    with pytest.raises(ValueError):
        centered_transform(data)

