import numpy as np
import pytest

from redeem import (
    CartesianKSpace,
    DenoisingPair,
    ImageGeometry,
    ImageVolume,
    InputData,
    MethodSettings,
    NoiseMeasurements,
    ProcessingRequest,
    ProcessingResult,
    QCRecord,
)


def image(**kwargs):
    return ImageVolume(data=np.full((2, 3, 4), 37.0, dtype=np.float32), **kwargs)


def kspace():
    return CartesianKSpace(
        data=np.zeros((2, 3, 4), dtype=np.complex64),
        measured_mask=np.ones((2, 3), dtype=bool),
    )


def test_image_preserves_complex_precision_units_and_source():
    data = np.full((2, 3, 4), 123.456789012345 + 0.123456789012345j, dtype=np.complex128)
    snapshot = data.copy()
    volume = ImageVolume(data=data, units='scanner brightness')
    assert volume.data.dtype == np.complex128
    np.testing.assert_array_equal(volume.data, snapshot)
    assert volume.units == 'scanner brightness'
    assert volume.representation == 'complex'
    data[:] = 0
    np.testing.assert_array_equal(volume.data, snapshot)
    with pytest.raises(ValueError, match='read-only'):
        volume.data[0, 0, 0] = 0


def test_magnitude_input_stays_real_and_is_not_normalized():
    volume = image(representation='magnitude')
    assert not np.iscomplexobj(volume.data)
    assert volume.representation == 'magnitude'
    assert volume.geometry is None
    np.testing.assert_array_equal(volume.data, 37)
    assert volume.units == 'brightness'


@pytest.mark.parametrize('data', [
    np.zeros((3, 4)), np.zeros((1, 2, 3, 4)), np.zeros((0, 3, 4)),
    np.full((2, 3, 4), np.nan), np.full((2, 3, 4), np.inf),
    np.full((2, 3, 4), 'signal'), np.zeros((2, 3, 4), dtype=bool),
])
def test_invalid_image_data_are_rejected(data):
    with pytest.raises(ValueError):
        ImageVolume(data=data)


@pytest.mark.parametrize('data,representation', [
    (np.ones((2, 3, 4)), 'complex'),
    (np.ones((2, 3, 4), dtype=complex), 'real'),
    (np.ones((2, 3, 4), dtype=complex), 'magnitude'),
    (-np.ones((2, 3, 4)), 'magnitude'),
    (np.ones((2, 3, 4)), 'unknown'),
])
def test_representation_cannot_invent_phase_or_hide_negative_magnitude(data, representation):
    with pytest.raises(ValueError):
        ImageVolume(data=data, representation=representation)


def test_geometry_records_xyz_world_mapping_independently_of_zyx_data():
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    affine[:3, 3] = [10, 20, 30]
    geometry = ImageGeometry(affine_xyz_to_world_mm=affine, world_frame='LPS')
    volume = image(geometry=geometry)
    np.testing.assert_array_equal(geometry.affine_xyz_to_world_mm @ [1, 2, 3, 1], [12, 26, 42, 1])
    assert volume.data.shape == (2, 3, 4)
    affine[:] = 0
    assert geometry.affine_xyz_to_world_mm[0, 0] == 2


@pytest.mark.parametrize('affine', [np.eye(3), np.zeros((4, 4)), np.full((4, 4), np.nan), np.eye(4, dtype=complex)])
def test_invalid_geometry_is_rejected(affine):
    with pytest.raises(ValueError):
        ImageGeometry(affine_xyz_to_world_mm=affine, world_frame='LPS')


def test_mask_distinguishes_acquired_zero_from_missing_line():
    mask = np.ones((2, 3), dtype=bool)
    mask[0, 0] = False
    data = np.zeros((2, 3, 4), dtype=np.complex128)
    volume = CartesianKSpace(data=data, measured_mask=mask)
    assert volume.measured_mask[1, 1]  # acquired, although its values are all zero
    assert not volume.measured_mask[0, 0]
    assert volume.data.dtype == np.complex128
    mask[:] = False
    assert volume.measured_mask[1, 1]
    assert not volume.measured_mask.flags.writeable


@pytest.mark.parametrize('mask', [np.ones((2, 3), dtype=int), np.ones((3, 2), dtype=bool), np.zeros((2, 3), dtype=bool)])
def test_mask_must_be_explicit_boolean_nonempty_support(mask):
    with pytest.raises(ValueError):
        CartesianKSpace(data=np.zeros((2, 3, 4), dtype=complex), measured_mask=mask)


def test_data_outside_measured_support_are_rejected():
    mask = np.ones((2, 3), dtype=bool)
    mask[0, 0] = False
    with pytest.raises(ValueError, match='Unacquired'):
        CartesianKSpace(data=np.ones((2, 3, 4), dtype=complex), measured_mask=mask)


def test_kspace_requires_complex_data():
    with pytest.raises(ValueError, match='complex'):
        CartesianKSpace(data=np.ones((2, 3, 4)), measured_mask=np.ones((2, 3), dtype=bool))


def test_acquisition_only_implies_fft_reconstruction_without_denoising():
    request = ProcessingRequest(source=InputData(acquisition=kspace()))
    assert request.image_source == 'reconstructed'
    assert request.reconstruct is True
    assert request.reconstruction.method == 'fft'
    assert request.denoising is None
    assert request.normalization is None


def test_image_only_skips_reconstruction_and_does_not_require_noise():
    request = ProcessingRequest(source=InputData(image=image()), denoising=MethodSettings(method='bm4d'))
    assert request.image_source == 'provided'
    assert request.reconstruct is False
    assert request.source.noise is None


def test_path_request_does_not_open_or_infer_file_format(tmp_path):
    path = tmp_path / 'not-yet-present.bin'
    request = ProcessingRequest(source=InputData(acquisition=path))
    assert request.source.acquisition == path
    assert request.reconstruct
    assert not path.exists()


def test_both_sources_require_explicit_selection_even_with_reconstruct_flag():
    with pytest.raises(ValueError, match='explicitly select'):
        ProcessingRequest(source=InputData(acquisition=kspace(), image=image()), reconstruct=True)


@pytest.mark.parametrize('selected,expected', [('provided', False), ('reconstructed', True)])
def test_both_sources_can_be_selected_explicitly(selected, expected):
    request = ProcessingRequest(source=InputData(acquisition=kspace(), image=image()), image_source=selected)
    assert request.reconstruct is expected


@pytest.mark.parametrize('source,options', [
    (InputData(acquisition=kspace()), {'reconstruct': False}),
    (InputData(image=image()), {'reconstruct': True}),
    (InputData(image=image()), {'image_source': 'reconstructed'}),
    (InputData(acquisition=kspace()), {'image_source': 'provided'}),
    (InputData(image=image()), {'image_source': 'unknown'}),
])
def test_conflicting_workflow_inputs_are_rejected(source, options):
    with pytest.raises(ValueError):
        ProcessingRequest(source=source, **options)


def test_empty_input_is_not_a_workflow():
    with pytest.raises(ValueError, match='Supply'):
        InputData()


def test_methods_have_separate_parameter_bundles_without_claiming_implementation():
    parameters = {'regularization': 0.01}
    reconstruction = MethodSettings(method='bart', parameters=parameters)
    denoising = MethodSettings(method='snraware', parameters={'batch_size': 2})
    parameters['regularization'] = 999
    request = ProcessingRequest(source=InputData(acquisition=kspace()), reconstruction=reconstruction, denoising=denoising)
    assert request.reconstruction.parameters == {'regularization': 0.01}
    assert request.denoising.parameters == {'batch_size': 2}


def test_noise_measurements_preserve_raw_complex_data_and_source_identity():
    raw = np.full((5, 4), 3 + 4j, dtype=np.complex64)
    noise = NoiseMeasurements(readouts=raw, source_id='synthetic-rf-off', metadata={'dedicated_rf_off': True})
    raw[:] = 0
    np.testing.assert_array_equal(noise.readouts, 3 + 4j)
    assert noise.source_id == 'synthetic-rf-off'


@pytest.mark.parametrize('raw', [np.zeros((5, 4)), np.zeros((0, 4), dtype=complex), np.zeros((2, 3, 4), dtype=complex)])
def test_invalid_noise_readouts_are_rejected(raw):
    with pytest.raises(ValueError):
        NoiseMeasurements(readouts=raw, source_id='test')


def test_result_distinguishes_brightness_image_and_exact_normalized_pair():
    original = image(units='brightness')
    prepared = image(units='snr_component_sd')
    output = ImageVolume(data=prepared.data * 0.9, units=prepared.units)
    result = ProcessingResult(non_denoised=original, denoising_pair=DenoisingPair(input_image=prepared, output_image=output))
    assert result.non_denoised.units == 'brightness'
    assert result.denoising_pair.input_image.units == 'snr_component_sd'
    assert result.denoising_pair.input_image is prepared


@pytest.mark.parametrize('output', [
    ImageVolume(data=np.ones((1, 3, 4))), image(units='other'),
    image(geometry=ImageGeometry(affine_xyz_to_world_mm=np.eye(4), world_frame='LPS')),
])
def test_denoising_pair_rejects_grid_or_unit_mismatch(output):
    with pytest.raises(ValueError):
        DenoisingPair(input_image=image(), output_image=output)


def test_pair_rejects_different_known_orientations_even_with_equal_shapes():
    first = image(geometry=ImageGeometry(affine_xyz_to_world_mm=np.eye(4), world_frame='LPS'))
    second = image(geometry=ImageGeometry(affine_xyz_to_world_mm=np.eye(4), world_frame='RAS'))
    with pytest.raises(ValueError, match='grid'):
        DenoisingPair(input_image=first, output_image=second)


def test_reconstruction_only_result_and_unavailable_qc_are_explicit():
    result = ProcessingResult(non_denoised=image(), qc={
        'noise_profile': QCRecord(status='unavailable', reason='No calibration supplied'),
        'imaginary_correlation': QCRecord(status='undefined', reason='Zero imaginary variance'),
    })
    assert result.denoising_pair is None
    assert result.qc['noise_profile'].values == {}
    assert result.qc['imaginary_correlation'].status == 'undefined'


@pytest.mark.parametrize('kwargs', [
    {'status': 'unavailable'},
    {'status': 'undefined', 'reason': ' '},
    {'status': 'unavailable', 'reason': 'No data', 'values': {'mean': 0.0}},
    {'status': 'invented'},
])
def test_missing_qc_cannot_be_reported_as_measured_zero(kwargs):
    with pytest.raises(ValueError):
        QCRecord(**kwargs)


def test_result_rejects_inference_pair_from_different_grid():
    small = ImageVolume(data=np.ones((1, 3, 4)))
    with pytest.raises(ValueError, match='same grid'):
        ProcessingResult(non_denoised=image(), denoising_pair=DenoisingPair(input_image=small, output_image=small))


def test_invalid_runtime_types_are_rejected_at_the_public_boundary():
    with pytest.raises(TypeError):
        InputData(acquisition='use pathlib.Path explicitly')
    with pytest.raises(TypeError):
        ProcessingRequest(source=InputData(image=image()), reconstruct='no')
    with pytest.raises(TypeError):
        ProcessingRequest(source=InputData(image=image()), denoising='bm4d')
    with pytest.raises(TypeError):
        ProcessingResult(non_denoised=image(), qc={'noise': {'mean': 0}})


@pytest.mark.parametrize('mask', [np.ones((3, 2), dtype=bool), np.ones((2, 3), dtype=int), np.zeros((2, 3), dtype=bool)])
def test_result_mask_must_describe_valid_measured_support(mask):
    with pytest.raises(ValueError, match='measured mask'):
        ProcessingResult(non_denoised=image(), measured_mask=mask)

