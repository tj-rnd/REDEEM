"""Scientific invariants for the z partial-Fourier completion block."""

import numpy as np
import pytest

from redeem import CartesianKSpace, centered_transform, complete_pocs, reconstruct_fft, reconstruct_pocs

pytest.importorskip("scipy")


def phantom(dtype=np.complex64, reverse=False, corners=False):
    z, y, x = np.indices((24, 20, 18))
    magnitude = (((z - 12) / 6) ** 2 + ((y - 10) / 7) ** 2 + ((x - 9) / 6) ** 2 < 1).astype(float)
    image = magnitude * np.exp(1j * (0.04 * z + 0.03 * y - 0.02 * x))
    full = centered_transform(image).astype(dtype)
    mask = np.zeros(full.shape[:2], bool)
    mask[9 if reverse else 0:None if reverse else 15] = True
    if corners:
        mask[:, :2] = False
        mask[:, -1:] = False
    return CartesianKSpace(data=np.where(mask[:, :, None], full, 0), measured_mask=mask,
                           metadata={"support_source": "synthetic_known_mask"}), image


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("reverse", [False, True])
def test_pocs_preserves_samples_precision_and_recovers_simple_phantom(dtype, reverse):
    source, truth = phantom(dtype, reverse)
    before = source.data.copy()
    completed, diagnostics = complete_pocs(source)
    assert completed.dtype == source.data.dtype
    np.testing.assert_array_equal(completed[source.measured_mask], before[source.measured_mask])
    np.testing.assert_array_equal(source.data, before)
    result = reconstruct_pocs(source)
    np.testing.assert_array_equal(result.measured_mask, source.measured_mask)
    assert not result.measured_mask.flags.writeable
    assert result.non_denoised.metadata["support_source"] == "synthetic_known_mask"
    assert result.non_denoised.data.dtype == np.complex128
    zero = reconstruct_fft(source).non_denoised.data
    # This one known smooth-phase object should improve; not a general guarantee.
    assert np.linalg.norm(result.non_denoised.data - truth) < np.linalg.norm(zero - truth)
    assert 1 <= diagnostics["iterations"] <= 20
    assert np.isfinite(diagnostics["relative_changes"]).all()
    assert diagnostics["converged"] == (diagnostics["relative_changes"][-1] < 0.001)


def test_completion_does_not_fill_unsupported_corners_or_reclassify_measured_zeros():
    source, _ = phantom(corners=True)
    data = source.data.copy()
    data[0, 10] = 0  # genuinely measured zero: explicit mask must win
    source = CartesianKSpace(data=data, measured_mask=source.measured_mask)
    completed, _ = complete_pocs(source, max_iterations=3)
    mask = source.measured_mask
    reflected = mask[np.ix_((-np.arange(24)) % 24, (-np.arange(20)) % 20)]
    assert np.any(~(mask | reflected))
    np.testing.assert_array_equal(completed[~(mask | reflected)], 0)
    np.testing.assert_array_equal(completed[mask], data[mask])


@pytest.mark.parametrize("problem,match", [
    ("symmetric", "asymmetric"), ("center", "central readout"),
    ("gap", "contiguous"), ("thin", "central z band"), ("zero", "undefined"),
])
def test_unsuitable_phase_support_is_rejected(problem, match):
    source, _ = phantom()
    mask = source.measured_mask.copy()
    if problem == "symmetric": mask[:] = True
    elif problem == "center": mask[12, 10] = False
    elif problem == "gap": mask[3] = False
    elif problem == "thin": mask[13:] = False
    data = np.where(mask[:, :, None], source.data, 0)
    if problem == "zero": data[:] = 0
    with pytest.raises(ValueError, match=match):
        complete_pocs(CartesianKSpace(data=data, measured_mask=mask))


@pytest.mark.parametrize("settings", [
    {"max_iterations": 0}, {"max_iterations": True}, {"max_iterations": 1.5},
    {"tolerance": 0}, {"tolerance": np.nan}, {"tolerance": True},
])
def test_invalid_iteration_controls(settings):
    source, _ = phantom()
    with pytest.raises(ValueError):
        complete_pocs(source, **settings)
