"""ROI geometry, automatic proposal independence and exact pooled statistics."""

import numpy as np
import pytest

from redeem import BackgroundROI, ImageVolume, background_statistics, select_background_roi, background_histograms


def test_manual_current_slice_and_whole_volume_statistics():
    a=np.arange(3*20*24).reshape(3,20,24).astype(complex)*(1+2j)
    image=ImageVolume(data=a,units='SNR')
    roi=BackgroundROI(1,(2,3,8,10))
    values=background_statistics(image,roi).values
    expected=a[1,3:10,2:8]
    assert values['n_voxels']==42 and values['scope']=='current_slice'
    assert values['magnitude_mean']==pytest.approx(abs(expected).mean())
    assert values['magnitude_sd']==pytest.approx(abs(expected).std(ddof=1))
    assert values['real_sd']==pytest.approx(expected.real.std(ddof=1))
    pooled=background_statistics(image,roi,pool_volume=True).values
    assert pooled['n_voxels']==126 and pooled['scope']=='whole_volume'
    assert pooled['magnitude_sd']==pytest.approx(abs(a[:,3:10,2:8]).std(ddof=1))
    assert values['magnitude_reference_mean']==pytest.approx(1.253314137)
    assert values['magnitude_reference_sd']==pytest.approx(.655136378)
    np.testing.assert_array_equal(image.data,a)


def test_automatic_border_candidate_is_scale_invariant_and_not_target_fitted():
    data=np.full((2,64,80),100+100j)
    data[1,:8,:10]=3+4j
    a=ImageVolume(data=data,units='SNR')
    roi=select_background_roi(a,1)
    assert roi==BackgroundROI(1,(0,0,10,8),'automatic_candidate')
    assert select_background_roi(ImageVolume(data=data*7),1).xyxy==roi.xyxy
    values=background_statistics(a,roi).values
    assert values['magnitude_mean']==5 and values['magnitude_sd']==0
    assert 'selection_warning' in values


def test_roi_validation_and_undefined_sample_sd():
    a=ImageVolume(data=np.ones((2,20,24),complex))
    with pytest.raises(ValueError):BackgroundROI(0,(4,4,1,5))
    with pytest.raises(ValueError):background_statistics(a,BackgroundROI(2,(0,0,4,4)))
    with pytest.raises(ValueError):background_statistics(a,BackgroundROI(0,(0,0,25,4)))
    assert background_statistics(a,BackgroundROI(0,(0,0,1,1))).status=='undefined'
    assert not background_statistics(a,BackgroundROI(0,(0,0,4,4))).values['reference_applicable_units']


def test_histogram_api_numeric_output_has_exact_voxels_and_no_gui():
    rng=np.random.default_rng(628)
    image=ImageVolume(data=rng.normal(size=(3,24,24))+1j*rng.normal(size=(3,24,24)),units='SNR')
    roi=BackgroundROI(1,(2,3,12,15))
    result=background_histograms(image,roi,pool_volume=True,bins=32)
    values=image.data[:,3:15,2:12].ravel()
    for name,component in (('real',values.real),('imaginary',values.imag),('magnitude',abs(values))):
        h=result.values['histograms'][name]
        counts,edges=np.histogram(component,bins=32)
        assert h['counts']==counts.tolist() and h['edges']==edges.tolist()
        assert sum(h['counts'])==values.size
        assert len(h['expected_unit_noise_counts'])==32
    with pytest.raises(ValueError):background_histograms(image,roi,bins=1)


def test_fft_reference_histograms_can_include_ideal_unit_noise_comparison():
    rng = np.random.default_rng(625)
    data = rng.normal(size=(2, 20, 24)) + 1j * rng.normal(size=(2, 20, 24))
    image = ImageVolume(data=data, units='FFT-reference units')
    roi = BackgroundROI(1, (1, 2, 10, 12))
    default = background_histograms(image, roi, pool_volume=True, bins=32).values
    comparison = background_histograms(image, roi, pool_volume=True, bins=32,
                                       include_unit_noise_reference=True).values
    snr = background_histograms(ImageVolume(data=data, units='SNR'), roi,
                                pool_volume=True, bins=32).values

    assert comparison['units'] == 'FFT-reference units'
    assert not comparison['reference_applicable_units']
    assert snr['reference_applicable_units']
    for name in ('real', 'imaginary', 'magnitude'):
        actual = comparison['histograms'][name]
        observed = default['histograms'][name]
        assert observed['expected_unit_noise_counts'] is None
        assert actual['expected_unit_noise_counts'] == snr['histograms'][name]['expected_unit_noise_counts']
        assert {**actual, 'expected_unit_noise_counts': None} == observed


def test_unit_noise_comparison_keeps_real_only_guard():
    image = ImageVolume(data=np.arange(20).reshape(1, 4, 5), units='FFT-reference units')
    roi = BackgroundROI(0, (0, 0, 5, 4))
    histograms = background_histograms(image, roi, include_unit_noise_reference=True).values['histograms']
    assert all(hist['expected_unit_noise_counts'] is None for hist in histograms.values())
