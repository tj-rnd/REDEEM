"""Poisson MAT conversion preserves measured samples and matched ADC noise."""

import numpy as np
import pytest
from scipy.io import savemat

from redeem import centered_transform, read_noise_mrd
from redeem_desktop.prepare_marge import convert_marge, inspect_mat
from redeem_desktop.prepare_spds import _scan_grid
from redeem_desktop.workspace import open_mrd1


def poisson_export(sequence="RarePyPulseq_poisson_3"):
    nz, ny, nx = 3, 5, 8
    extra, crop = 2, 3
    repeats, width = 2, nx + 2 * extra
    rng = np.random.default_rng(413)
    mask = np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 1], [0, 1, 1, 0, 1]], dtype=bool)

    def signal(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    scans = signal((repeats, int(mask.sum()), width))
    scans[:, 0] = 0  # An acquired zero is still a measured readout.
    sweep = np.array([1, 0, 2, 0, 1])
    order = np.array([1, 0, 4, 2, 3])
    raw = np.zeros((nz, ny, width), dtype=np.complex128)
    raw[mask] = scans.mean(axis=0)

    batches, noise, dummy, imaging, sizes = [], [], [], [], []
    for group, count in ((slice(0, 3), 2), (slice(3, 5), 1)):
        for scan in scans:
            measured = scan[order[group]]
            noise.append(signal((count, width)))
            dummy.append(signal((1, width)))
            imaging.append(measured)
            batches.extend((noise[-1], dummy[-1], measured))
        sizes.append(width * (count + 1 + len(measured)))
    windows = np.concatenate(noise)
    axes = [2, 1, 0]
    fov_cm = np.array([9., 7., 8.])
    shift_mm = np.array([5., -3., 7.])
    kx, ky, kz = [np.fft.fftshift(np.fft.fftfreq(n, d=fov_cm[axis] / (100 * n)))
                  for n, axis in zip((nx, ny, nz), axes, strict=True)]
    zz, yy, xx = np.meshgrid(kz, ky, kx, indexing="ij")
    dx, dy, dz = shift_mm[axes] / 1000
    kspace = raw[..., crop:crop + nx] * np.exp(2j * np.pi * (xx * dx + yy * dy + zz * dz))
    return {
        "seqName": sequence, "nScans": repeats, "nPoints": [nx, ny, nz],
        "fov": fov_cm, "dfov": shift_mm, "axesOrientation": axes,
        "mask": mask, "sweepOrder": sweep, "n_readouts": sizes,
        "nNoise": 2, "add_rd_points": extra,
        "data_decimated": np.concatenate(batches).ravel(),
        "data_signal": np.concatenate(imaging).ravel(),
        "data_dummy": np.concatenate(dummy).ravel(),
        "data_noise": windows[:, extra:extra + nx], "data_full": raw,
        "kSpace3D": kspace,
        "image3D": centered_transform(kspace, inverse=True) / np.sqrt(kspace.size),
        "sampledCartesian": np.stack((xx, yy, zz, kspace), axis=-1).reshape(-1, 4),
        "bw_MHz": .075, "sampling_period_us": 1 / .075,
        "larmorFreq": 3.5, "repetitionTime": 500., "echoSpacing": 15., "etl": 3,
    }, windows[:, crop:crop + nx] * np.exp(2j * np.pi * kx * dx) / np.sqrt(repeats)


@pytest.mark.parametrize("sequence", ["RarePyPulseq_poisson", "RarePyPulseq_poisson_3"])
def test_poisson_conversion_preserves_mask_noise_and_geometry(tmp_path, sequence):
    fields, expected_noise = poisson_export(sequence)
    source = tmp_path / "acquisition.mat"
    savemat(source, fields)
    kind, description = inspect_mat(source)
    assert kind == "rare" and sequence in description
    output = tmp_path / "converted"
    info = convert_marge(source, output, kind)
    assert info["sequence"] == sequence
    assert info["measured_readouts"] == 5 and info["possible_readouts"] == 15
    assert info["noise_readouts"] == 6 and info["repeats_combined"] == 2
    assert info["noise_amplitude_multiplier"] == 1 / np.sqrt(2)
    assert info["imaging_noise_crop_zero_based"] == 3
    assert info["complex_fft_relative_l2"] < 1e-6
    scan = output / "scan.h5"
    readback = open_mrd1(scan).source
    np.testing.assert_array_equal(readback.measured_mask, fields["mask"])
    assert readback.measured_mask[1, 0] and not readback.data[1, 0].any()
    np.testing.assert_array_equal(readback.data, fields["kSpace3D"].astype(np.complex64))
    np.testing.assert_array_equal(read_noise_mrd(scan).readouts, expected_noise.astype(np.complex64))
    shape, affine, details = _scan_grid(scan)
    assert shape == fields["kSpace3D"].shape
    np.testing.assert_allclose(affine @ np.r_[np.array(shape[::-1]) // 2, 1], np.r_[fields["dfov"], 1])
    assert details["exploratory"]["imaging_sequence"] == sequence
    assert details["exploratory"]["spatial_alignment_verified"] is False


@pytest.mark.parametrize(("damage", "reason"), [
    ("mask", "zero-filled Poisson export"),
    ("sweepOrder", "sweep order does not match"),
    ("data_full", "do not reproduce the saved average readouts"),
])
def test_poisson_conversion_rejects_mismatched_metadata(tmp_path, damage, reason):
    fields, _ = poisson_export()
    if damage == "mask":
        fields["mask"][2, 1] = False
    elif damage == "sweepOrder":
        fields["sweepOrder"][0] = 0
    else:
        fields["data_full"][2, 4, 0] += 1
    source = tmp_path / "acquisition.mat"
    savemat(source, fields)
    output = tmp_path / "converted"
    with pytest.raises(ValueError, match=reason):
        convert_marge(source, output, "rare")
    assert not output.exists()



@pytest.mark.parametrize("damage", ["saved_noise", "adc_noise", "wrong_noise_count", "missing_noise_count"])
def test_poisson_conversion_omits_incompatible_noise_after_imaging_replay(tmp_path, damage):
    fields, _ = poisson_export()
    if damage == "saved_noise":
        fields["data_noise"][0, 0] += 1
    elif damage == "adc_noise":
        fields["data_decimated"][0] = np.nan + 1j
    elif damage == "wrong_noise_count":
        fields["nNoise"] += 1
    else:
        del fields["nNoise"]
    source = tmp_path / "acquisition.mat"
    savemat(source, fields)
    output = tmp_path / "converted"

    kind, _ = inspect_mat(source)
    assert kind == "rare"
    info = convert_marge(source, output, kind)
    assert info["noise_readouts"] == 0
    assert info["noise_source"] is None and info["noise_omission_reason"]
    assert info["complex_fft_relative_l2"] < 1e-6
    scan = output / "scan.h5"
    readback = open_mrd1(scan).source
    np.testing.assert_array_equal(readback.measured_mask, fields["mask"])
    np.testing.assert_array_equal(readback.data, fields["kSpace3D"].astype(np.complex64))
    with pytest.raises(ValueError, match="Expected noise-flagged and imaging readouts"):
        read_noise_mrd(scan)
