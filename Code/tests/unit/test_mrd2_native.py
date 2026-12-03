"""Native MRD2 signed lattices and explicit acquisition sets."""

from dataclasses import replace
import hashlib

import numpy as np
import pytest

mrd = pytest.importorskip("mrd")

from redeem import read_mrd, read_noise_mrd, reconstruct_fft
from redeem.io import mrd2_acquisition_sets
from redeem.normalization import NoiseCalibration, reconstruct_snr_fft
from redeem.reconstruction.bart import reconstruct_pics
from redeem.reconstruction.pocs import complete_pocs
from redeem.reconstruction.fft import has_nonstandard_mrd2_lattice
from redeem.reconstruction.store import ReconstructionStore


SHAPE = (3, 4, 5)
STEPS = (5., -5., -5.)
CENTERS = (2.5, -1.25, 4.75)


def _header():
    head = mrd.Header()
    encoding = mrd.EncodingType(trajectory=mrd.Trajectory.CARTESIAN)
    for space in (encoding.encoded_space, encoding.recon_space):
        for axis, width in zip("zyx", SHAPE):
            setattr(space.matrix_size, axis, width)
            setattr(space.field_of_view_mm, axis, 200.)
    head.encoding = [encoding]
    return head


def _acquisition(z, y, set_index, values, *, flags=None):
    item = mrd.Acquisition()
    item.head.idx.kspace_encode_step_2 = z
    item.head.idx.kspace_encode_step_1 = y
    item.head.idx.set = set_index
    item.head.channel_order = [0]
    item.head.sample_time_ns = 50000
    item.data = np.broadcast_to(np.array(values, dtype=np.complex64), (1, SHAPE[2])).copy()
    if flags is not None:
        item.head.flags = flags
        return item
    modes = [
        CENTERS[2] + STEPS[2]*(np.arange(SHAPE[2]) - SHAPE[2]//2),
        np.full(SHAPE[2], CENTERS[1] + STEPS[1]*(y - SHAPE[1]//2)),
        np.full(SHAPE[2], CENTERS[0] + STEPS[0]*(z - SHAPE[0]//2)),
    ]
    item.trajectory = np.array(modes, np.float32)
    return item


def _write(path, items):
    with mrd.BinaryMrdWriter(str(path)) as writer:
        writer.write_header(_header())
        writer.write_data(mrd.StreamItem.Acquisition(item) for item in items)


def _volume(set_index=None):
    dummy = _acquisition(0, 0, set_index, 200, flags=mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA)
    noise = _acquisition(0, 0, set_index, 31 if set_index == 1 else 12, flags=mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT)
    rows = [_acquisition(z, y, set_index, (z+2j*y)*np.arange(1, SHAPE[2]+1))
            for z in range(SHAPE[0]) for y in range(SHAPE[1]) if (z, y) != (0, 1)]
    return [dummy, noise, *rows]


def test_mrd2_signed_offset_fft_matches_literal_cartesian_sum(tmp_path):
    path = tmp_path / "signed.mrd"
    _write(path, _volume())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source = read_mrd(path)
    assert source.metadata["source_sha256"] == digest
    assert source.metadata["source_dataset"] is None
    assert source.metadata["ignored_dummy_readouts"] == 1
    assert source.metadata["noise_flagged_readouts"] == 1
    assert source.metadata["mrd_first_imaging_header"].center_sample is None
    assert source.metadata["mrd2_cartesian_lattice"] == {
        "step_cycles_per_m_zyx": STEPS, "center_cycles_per_m_zyx": CENTERS,
    }
    assert source.geometry is None
    assert has_nonstandard_mrd2_lattice(source)
    assert source.measured_mask[0, 0] and not source.measured_mask[0, 1]
    assert not np.any(source.data[0, 0])
    assert read_noise_mrd(path).readouts[0, 0] == 12

    native = [np.arange(n) - n//2 for n in SHAPE]
    modes = np.stack(np.meshgrid(*(s * bins + c for s, bins, c in zip(STEPS, native, CENTERS)),
                                 indexing="ij"), axis=-1).reshape(-1, 3)
    positions = np.stack(np.meshgrid(*(bins / (n * abs(s)) for bins, n, s in zip(native, SHAPE, STEPS)),
                                     indexing="ij"), axis=-1).reshape(-1, 3)
    expected = (np.exp(2j*np.pi * (positions @ modes.T)) @ source.data.ravel() /
                np.sqrt(source.data.size)).reshape(SHAPE)
    reconstructed = reconstruct_fft(source)
    np.testing.assert_allclose(reconstructed.non_denoised.data, expected, atol=1e-12)
    assert reconstructed.provenance["reconstruction"]["transform"] == "mrd2_signed_trajectory_unitary"
    np.testing.assert_array_equal(reconstructed.measured_mask, source.measured_mask)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_mrd2_explicit_datasets_separate_identical_arrays_and_matched_noise(tmp_path):
    path = tmp_path / "sets.mrd"
    _write(path, [*_volume(0), *_volume(1)])
    assert mrd2_acquisition_sets(path) == (0, 1)
    with pytest.raises(ValueError, match="Multiple MRD2 acquisition sets"):
        read_mrd(path)
    with pytest.raises(ValueError, match="Multiple MRD2 acquisition sets"):
        read_noise_mrd(path)
    with pytest.raises(ValueError, match="for the selection"):
        read_mrd(path, dataset="set:2")
    with pytest.raises(ValueError, match="set:N"):
        read_mrd(path, dataset="set:01")
    a = read_mrd(path, dataset="set:0")
    b = read_mrd(path, dataset="set:1")
    np.testing.assert_array_equal(a.data, b.data)
    assert a.metadata["source_array"] == a.metadata["source_dataset"] == "set:0"
    assert b.metadata["source_array"] == b.metadata["source_dataset"] == "set:1"
    n = read_noise_mrd(path, dataset="set:1")
    assert n.metadata["matched_acquisition_dataset"] == "set:1"
    np.testing.assert_array_equal(n.readouts, np.full((1, SHAPE[2]), 31))
    store = ReconstructionStore()
    assert store.request_key(a, "fft") != store.request_key(b, "fft")
    altered_lattice = dict(a.metadata["mrd2_cartesian_lattice"], center_cycles_per_m_zyx=(0., 0., 0.))
    shifted = replace(a, metadata={**a.metadata, "mrd2_cartesian_lattice": altered_lattice})
    assert store.request_key(a, "fft") != store.request_key(shifted, "fft")


@pytest.mark.parametrize("problem", ("missing", "drift", "off_axis", "mixed_centers", "explicit_nonmidpoint"))
def test_mrd2_rejects_unproven_or_conflicting_readout_convention(tmp_path, problem):
    path = tmp_path / "invalid.mrd"
    items = _volume()
    imaging = items[-1]
    if problem == "missing":
        imaging.trajectory = np.empty((0, 0), dtype=np.float32)
    elif problem == "drift":
        imaging.trajectory[0] += 0.25
    elif problem == "off_axis":
        imaging.trajectory[1, 2] += 1
    elif problem == "mixed_centers":
        imaging.head.center_sample = SHAPE[2]//2
    else:
        imaging.head.center_sample = SHAPE[2]//2 - 1
    _write(path, items)
    with pytest.raises(ValueError, match="MRD2|Readout center"):
        read_mrd(path)


def test_mrd2_snr_fft_preserves_phase_and_reflects_the_negative_readout_profile(tmp_path):
    path = tmp_path / "noise.mrd"
    items = _volume()
    rng = np.random.default_rng(42)
    noise = [rng.normal(size=SHAPE[2]) + 1j * rng.normal(size=SHAPE[2]) for _ in range(32)]
    flags = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
    items[1:2] = [_acquisition(0, 0, None, row, flags=flags) for row in noise]
    _write(path, items)
    source = read_mrd(path)
    measured = read_noise_mrd(path)
    profile = np.linspace(0.7, 1.3, SHAPE[2])
    power = np.ones(SHAPE[2])
    calibration = NoiseCalibration(
        measured.readouts, measured.readouts, power, power, power, profile, 2.0, {}, measured.metadata,
    )
    brightness = reconstruct_fft(source)
    result = reconstruct_snr_fft(source, calibration)
    reflected_profile = calibration.relative_profile[::-1]  # odd centered readout
    sigma = calibration.sigma * np.sqrt(source.measured_mask.mean())
    np.testing.assert_allclose(result.non_denoised.data,
                               brightness.non_denoised.data / reflected_profile / sigma)
    assert result.provenance["reconstruction"]["transform"] == "mrd2_signed_trajectory_unitary"
    assert result.non_denoised.units == "SNR"
    for complete_or_reconstruct in (complete_pocs, reconstruct_pics):
        with pytest.raises(ValueError, match="Use FFT"):
            complete_or_reconstruct(source)
