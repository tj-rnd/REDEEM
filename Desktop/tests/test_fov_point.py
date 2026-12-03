"""Point inspection uses the same signed predictions and support as FoV cuts."""

from dataclasses import replace

import numpy as np
import pytest

from redeem_desktop.em_hdf5 import load_hdf5_setup
from redeem_desktop.fov_boundaries import prepare_fov_prediction, predict_fov_boundaries

from test_fov_boundaries import setups


@pytest.fixture
def combined_setup(tmp_path):
    _, combined_path, _, _ = setups(tmp_path)
    return load_hdf5_setup(combined_path)


def test_point_attribution_and_recovered_coverage(combined_setup):
    # The encoded RO box is [-80, 80) mm. q_grad = 1.2 * X and the B0 shift is +16 mm.
    inspect = predict_fov_boundaries(combined_setup).inspect_point
    cases = [
        # X, nominal, B0 only, gradients, combined, verdict.
        (1.37, True, True, True, True, "inside"),
        (58.19, True, True, True, False, "both_required"),
        (65., True, False, True, False, "b0"),
        (71., True, False, False, False, "both_independent"),
        (-76., True, True, False, True, "recovered_by_b0"),
        (83., False, False, False, False, "outside_nominal"),
    ]
    for x, nominal, b0, gradient, combined, verdict in cases:
        result = inspect((x, 0., 0.))
        assert result.position_xyz_mm == (x, 0., 0.)
        assert (result.nominal_inside, result.b0_inside, result.gradient_inside,
                result.combined_inside, result.coverage_limit) == (nominal, b0, gradient, combined, verdict)
        assert not result.b0_map_missing and not result.gradient_map_missing
        assert not result.gradient_jacobian_nonpositive
        assert result.b0_shift_mm == pytest.approx(16.)
        assert result.b0_readout_slope == pytest.approx(1.)
        assert result.gradient_determinant == pytest.approx(1.2)

    # A weaker shift in the negative direction further aggravates a gradient loss.
    field = replace(combined_setup.field, values=np.full_like(combined_setup.field.values, -312.5))
    result = predict_fov_boundaries(replace(combined_setup, field=field)).inspect_point((-70., 0., 0.))
    assert result.b0_inside is True and result.gradient_inside is result.combined_inside is False
    assert result.coverage_limit == "gradient"
    assert result.b0_clearance_change_mm == pytest.approx(-5.)


def test_missing_support_remains_distinct_from_nonpositive_gradient_jacobian(combined_setup):
    inspect = predict_fov_boundaries(combined_setup).inspect_point
    missing_b0 = inspect((71., 45., 0.))
    assert missing_b0.b0_map_missing and not missing_b0.gradient_map_missing
    assert missing_b0.b0_inside is missing_b0.combined_inside is None
    assert missing_b0.b0_shift_mm is missing_b0.b0_readout_slope is None
    assert missing_b0.gradient_inside is False
    assert missing_b0.gradient_determinant == pytest.approx(1.2)
    assert missing_b0.coverage_limit == "unknown"

    channel = combined_setup.gradient.channels[0]
    valid = channel.valid.copy()
    valid[8, 8, 8] = False
    updated = replace(combined_setup.gradient, channels=(replace(channel, valid=valid),))
    missing_gradient = predict_fov_boundaries(replace(combined_setup, gradient=updated)).inspect_point((1., 2., 3.))
    assert missing_gradient.gradient_map_missing and not missing_gradient.gradient_jacobian_nonpositive
    assert missing_gradient.gradient_determinant is None
    assert missing_gradient.gradient_inside is missing_gradient.combined_inside is None
    assert missing_gradient.b0_inside is True and not missing_gradient.b0_map_missing
    assert missing_gradient.coverage_limit == "unknown"

    reversed_channel = replace(channel, gain=-channel.gain)
    reversed_gradient = replace(combined_setup.gradient, channels=(reversed_channel,))
    inspect = predict_fov_boundaries(replace(combined_setup, gradient=reversed_gradient)).inspect_point
    fold = inspect((1., 2., 3.))
    assert fold.gradient_jacobian_nonpositive and not fold.gradient_map_missing
    assert fold.gradient_determinant == pytest.approx(-1.2)
    assert fold.b0_inside is True
    assert fold.gradient_inside is fold.combined_inside is None
    assert fold.coverage_limit == "unknown"
    simultaneous = inspect((1., 45., 3.))
    assert simultaneous.b0_map_missing and simultaneous.gradient_jacobian_nonpositive


def test_b0_only_slope_is_an_independent_local_diagnostic(combined_setup):
    # The data give d(B0 shift)/dX = -1.5, hence a B0-only readout slope of -0.5.
    field = combined_setup.field
    axis_mm = np.arange(field.values.shape[-1]) * 20. - 160.
    values = np.broadcast_to(-93.75 * axis_mm, field.values.shape)
    setup = replace(combined_setup, gradient=None, field=replace(field, values=values))
    plot = predict_fov_boundaries(setup, combined_setup.gradient.shape_zyx)
    point = plot.inspect_point((9.37, 0., 0.))
    assert point.b0_readout_slope == pytest.approx(-.5, abs=1e-8)
    assert point.b0_shift_mm == pytest.approx(-1.5 * 9.37)
    assert point.b0_inside is True and point.coverage_limit == "inside"
    assert not point.gradient_jacobian_nonpositive and not point.gradient_map_missing
    assert point.gradient_inside is point.combined_inside is point.gradient_determinant is None
    # The field value exists at the source-map edge. Its two-sided local slope does not.
    edge = plot.inspect_point((160., 0., 0.))
    assert not edge.b0_map_missing
    assert edge.b0_shift_mm == pytest.approx(-240.)
    assert edge.b0_readout_slope is None


def test_exact_point_uses_signed_box_and_handles_unconfigured_models(combined_setup):
    field = replace(combined_setup.field, values=np.zeros_like(combined_setup.field.values))
    affine = np.asarray(combined_setup.details["affine_xyz_to_world_mm"]).copy()
    affine[0, :] *= -1
    setup = replace(combined_setup, gradient=None, field=field,
                    details={**combined_setup.details, "affine_xyz_to_world_mm": affine.tolist()})
    plot = predict_fov_boundaries(setup, combined_setup.gradient.shape_zyx)
    assert plot.readout == "\N{MINUS SIGN}X"
    left = plot.inspect_point((-80., 0., 0.))
    right = plot.inspect_point((80., 0., 0.))
    assert (left.nominal_inside, left.b0_inside, left.coverage_limit) == (False, False, "outside_nominal")
    assert (right.nominal_inside, right.b0_inside, right.coverage_limit) == (True, True, "inside")

    predict = prepare_fov_prediction(replace(combined_setup, field=None))
    first = predict()
    moved = predict((1, 4, 2), previous=first)
    point = moved.inspect_point((71., 0., 0.))
    assert point == first.inspect_point(point.position_xyz_mm)
    assert point.nominal_inside and point.gradient_inside is False and point.coverage_limit == "gradient"
    assert point.b0_inside is point.combined_inside is point.b0_clearance_change_mm is None
    assert not point.b0_map_missing
    for invalid in ((1., 2.), (1., np.inf, 0.), [[1., 2., 3.]]):
        with pytest.raises(ValueError, match="finite lab XYZ position"):
            moved.inspect_point(invalid)


def test_point_comparisons_match_the_plotted_support_and_margin(combined_setup):
    plot = predict_fov_boundaries(combined_setup)
    plane = plot.planes[1]
    for row, column in ((8, 30), (36, 70), (67, 32), (89, 14)):
        point = plot.inspect_point((plane.y_mm[row], plane.position_mm, plane.x_mm[column]))
        for key, status in (("b0", point.b0_inside), ("gradient", point.gradient_inside),
                            ("combined", point.combined_inside)):
            margin = plane.margins_mm[key][row, column]
            expected = None if not np.isfinite(margin) else not np.signbit(margin)
            assert status is expected
