import numpy as np
import pytest

from redeem import CartesianKSpace, cartesian_mask, undersample


@pytest.mark.parametrize('pattern', ['random', 'regular'])
def test_mask_settings_center_and_repeatability(pattern):
    mask, info = cartesian_mask((20, 24), pattern=pattern, calibration=4, seed=17)
    again, _ = cartesian_mask((20, 24), pattern=pattern, calibration=4, seed=17)
    np.testing.assert_array_equal(mask, again)
    assert mask[8:12, 10:14].all() and not mask.flags.writeable
    assert info['actual_acceleration'] == mask.size / mask.sum()
    if pattern == 'random':
        assert mask.sum() == 120


def test_undersample_preserves_exact_complex_values_and_acquired_zeros():
    data = np.ones((8, 10, 6), np.complex64) * (2+3j)
    data[4, 5] = 0
    source = CartesianKSpace(data=data, measured_mask=np.ones((8, 10), bool))
    mask, settings = cartesian_mask((8, 10), pattern='regular', calibration=2)
    result = undersample(source, mask, settings=settings)
    np.testing.assert_array_equal(result.data[mask], data[mask])
    np.testing.assert_array_equal(result.data[~mask], 0)
    np.testing.assert_array_equal(source.data, data)
    assert result.measured_mask[4, 5]
    assert result.metadata['retrospective_sampling']['mask_sha256'] == settings['mask_sha256']
    with pytest.raises(ValueError, match='cannot add'):
        undersample(result, np.ones((8, 10), bool))


@pytest.mark.parametrize('settings', [
    {'pattern': 'unknown'}, {'acceleration_zy': (0, 2)}, {'calibration': 30},
    {'seed': -1}, {'pattern': 'regular', 'acceleration_zy': (1.5, 2)},
])
def test_mask_rejects_invalid_settings(settings):
    with pytest.raises(ValueError):
        cartesian_mask((20, 24), **settings)


@pytest.mark.parametrize('pattern', ['random', 'regular'])
def test_rectangular_centre_preserves_normalized_axis_extent(pattern):
    mask, info = cartesian_mask((60, 500), pattern=pattern, calibration=(12, 100), seed=17)
    assert mask[24:36, 200:300].all()
    assert info['centre_shape_zy'] == (12, 100) and info['centre_fraction'] == .04
