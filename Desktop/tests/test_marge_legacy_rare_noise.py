"""Legacy RarePyPulseq ADC batches retain measured noise on the imaging crop."""

import numpy as np
import pytest
from scipy.io import savemat

from redeem import centered_transform, read_noise_mrd
from redeem_desktop.prepare_marge import convert_marge, inspect_mat
from redeem_desktop.workspace import open_mrd1


def legacy_export():
    repeats, nz, ny, nx, acquired_partitions = 3, 5, 5, 8, 3
    extra, crop = 2, 3
    width = nx + 2 * extra
    rng = np.random.default_rng(413)

    def signal(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    sweep = np.array([3, 0, 4, 1, 2])
    scans = signal((repeats, acquired_partitions, ny, width))
    scans[:, 0, 0] = 0  # Acquisition support cannot be inferred from zero lines.
    acquired_order = scans[:, :, sweep].reshape(repeats, -1, width)
    windows, dummy, imaging, batches = [], [], [], []
    spans = (10, 5)
    start = 0
    for span in spans:
        for repeat in range(repeats):
            windows.append(signal((1, width)))
            dummy.append(signal((ny, width)))
            imaging.append(acquired_order[repeat, start:start + span])
            batches.extend((windows[-1], dummy[-1], imaging[-1]))
        start += span

    axes = [2, 0, 1]
    fov_cm = np.array([8., 7., 9.])
    shift_mm = np.array([5., -4., 7.])
    kx, ky, kz = [np.fft.fftshift(np.fft.fftfreq(n, d=fov_cm[axis] / (100 * n)))
                  for n, axis in zip((nx, ny, nz), axes, strict=True)]
    zz, yy, xx = np.meshgrid(kz, ky, kx, indexing="ij")
    dx, dy, dz = shift_mm[axes] / 1000
    cropped = scans[..., crop:crop + nx]
    kspace = np.zeros((nz, ny, nx), dtype=complex)
    kspace[:acquired_partitions] = cropped.mean(axis=0)
    kspace *= np.exp(-2j * np.pi * (xx * dx + yy * dy + zz * dz))

    noise = np.concatenate(windows)
    expected_noise = noise[:, crop:crop + nx] * np.exp(-2j * np.pi * kx * dx) / np.sqrt(repeats)
    return {
        "seqName": "RarePyPulseq", "nScans": repeats, "nPoints": [nx, ny, nz],
        "fov": fov_cm, "dfov": -shift_mm / 1000, "axesOrientation": axes,
        "addRdPoints": extra, "n_readouts": np.array(spans) * width, "sweepOrder": sweep,
        "data_noise": noise.reshape(1, -1), "data_decimated": np.concatenate(batches).ravel(),
        "data_dummy": np.concatenate(dummy).ravel(), "data_signal": np.concatenate(imaging).ravel(),
        "data_full": cropped,
        "kSpace3D": kspace,
        "image3D": centered_transform(kspace, inverse=True) / np.sqrt(kspace.size),
        "sampledCartesian": np.stack((xx, yy, zz, kspace), axis=-1).reshape(-1, 4),
        "bw_MHz": .075, "sampling_period_us": 1 / .075,
        "larmorFreq": 3.5, "repetitionTime": 500., "echoSpacing": 15., "etl": ny,
    }, expected_noise, shift_mm


@pytest.mark.parametrize("col_count", [None, 8], ids=["flat", "native-width"])
def test_legacy_rare_conversion_preserves_native_imaging_and_noise(tmp_path, col_count):
    fields, expected_noise, shift_mm = legacy_export()
    if col_count is not None:
        fields["data_noise"] = fields["data_noise"].reshape(-1, col_count)
    source = tmp_path / "acquisition.mat"
    savemat(source, fields)
    kind, description = inspect_mat(source)
    assert kind == "rare" and "RarePyPulseq" in description
    output = tmp_path / "converted"

    info = convert_marge(source, output, kind)
    assert info["measured_readouts"] == 15 and info["possible_readouts"] == 25
    assert info["noise_readouts"] == 6 and info["repeats_combined"] == 3
    assert info["noise_amplitude_multiplier"] == 1 / np.sqrt(3)
    assert info["imaging_noise_crop_zero_based"] == 3
    assert info["complex_fft_relative_l2"] < 1e-6
    np.testing.assert_allclose(info["verified_fov_shift_mm"], shift_mm, atol=1e-12)

    scan = output / "scan.h5"
    readback = open_mrd1(scan).source
    assert readback.measured_mask[:3].all() and not readback.measured_mask[3:].any()
    assert not readback.data[0, 0].any()
    np.testing.assert_array_equal(readback.data, fields["kSpace3D"].astype(np.complex64))
    np.testing.assert_allclose(read_noise_mrd(scan).readouts, expected_noise.astype(np.complex64), rtol=1e-7)


@pytest.mark.parametrize("damage", ["sample", "nonfinite", "length", "truncate_to_native", "reshape_to_native", "absent"])
def test_legacy_rare_conversion_omits_noise_that_cannot_be_matched(tmp_path, damage):
    fields, _, shift_mm = legacy_export()
    # With a directly verified shift in mm, a modern cropped-noise fallback
    # would accept native-width rows, even though these hold padded legacy samples.
    fields["dfov"] = shift_mm
    nx = fields["nPoints"][0]
    if damage == "sample":
        fields["data_noise"][0, -1] += 1
    elif damage == "nonfinite":
        fields["data_noise"][0, -1] = np.nan + 1j
    elif damage == "length":
        fields["data_noise"] = fields["data_noise"][:, :-1]
    elif damage == "truncate_to_native":
        fields["data_noise"] = fields["data_noise"][:, :nx]
    elif damage == "reshape_to_native":
        fields["data_noise"] = fields["data_noise"].reshape(-1, nx)
        fields["data_noise"][-1, -1] += 1
    else:
        del fields["data_noise"]
    source = tmp_path / "acquisition.mat"
    savemat(source, fields)
    output = tmp_path / "converted"

    info = convert_marge(source, output, "rare")
    assert info["noise_readouts"] == 0
    assert info["noise_source"] is None
    if damage == "absent":
        assert "noise_omission_reason" not in info
    else:
        assert info["noise_omission_reason"]
    assert info["complex_fft_relative_l2"] < 1e-6
    scan = output / "scan.h5"
    readback = open_mrd1(scan).source
    assert readback.measured_mask[:3].all() and not readback.measured_mask[3:].any()
    np.testing.assert_array_equal(readback.data, fields["kSpace3D"].astype(np.complex64))
    with pytest.raises(ValueError, match="Expected noise-flagged and imaging readouts"):
        read_noise_mrd(scan)


@pytest.mark.parametrize("damage", ["n_readouts", "sweepOrder", "data_dummy", "data_signal", "data_full"])
def test_legacy_rare_conversion_rejects_mismatched_imaging_readouts(tmp_path, damage):
    fields, _, _ = legacy_export()
    if damage == "sweepOrder":
        fields[damage][[0, 1]] = fields[damage][[1, 0]]
    elif damage == "data_full":
        fields[damage][:, 2, 4, 7] = 0
    else:
        fields[damage].flat[-1] += 1
    source = tmp_path / "acquisition.mat"
    savemat(source, fields)
    output = tmp_path / "converted"
    with pytest.raises(ValueError, match=r"(?i)RARE"):
        convert_marge(source, output, "rare")
    assert not output.exists()
