"""Native MRD2 is preserved verbatim in portable Desktop image HDF5 exports."""

from dataclasses import replace

import h5py
import mrd
import numpy as np
import pytest

from redeem import DenoisingPair, ProcessingResult
from redeem_desktop import denoising, image_export, image_source, workspace


SHAPE = (8, 16, 16)


def _write_mixed_stream(path, sets=(None,)):
    z, y, x = SHAPE
    header = mrd.Header()
    encoding = mrd.EncodingType()
    encoding.trajectory = mrd.Trajectory.CARTESIAN
    encoding.encoded_space.matrix_size = mrd.MatrixSizeType(x=x, y=y, z=z)
    encoding.recon_space.matrix_size = mrd.MatrixSizeType(x=x, y=y, z=z)
    header.encoding = [encoding]

    rng = np.random.default_rng(42)

    def acquisition(set_number, partition, row, noise=False):
        a = mrd.Acquisition()
        a.head.idx.kspace_encode_step_2 = partition
        a.head.idx.kspace_encode_step_1 = row
        a.head.idx.set = set_number
        a.head.center_sample = x // 2
        a.head.sample_time_ns = 1000
        a.head.channel_order = [0]
        if noise:
            a.head.flags = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
        a.data = (rng.normal(size=(1, x)) + 1j * rng.normal(size=(1, x))).astype(np.complex64)
        if not noise and partition == row == 0:
            a.data.fill(0)
        return mrd.StreamItem.Acquisition(a)

    def items():
        for set_number in sets:
            for _ in range(8):
                yield acquisition(set_number, 0, 0, noise=True)
            for partition, row in np.ndindex(SHAPE[:2]):
                if (partition, row) != (0, 1):
                    yield acquisition(set_number, partition, row)
        yield mrd.StreamItem.ImageComplexFloat(mrd.Image(
            head=mrd.ImageHeader(image_type=mrd.ImageType.COMPLEX),
            data=np.full((1, *SHAPE), 2 + 3j, dtype=np.complex64),
        ))

    with mrd.BinaryMrdWriter(str(path)) as writer:
        writer.write_header(header)
        writer.write_data(items())


def _unexpected(*args, **kwargs):
    pytest.fail("The adjacent result should be reused without processing.")


@pytest.mark.parametrize("normalization", ("off", "readouts"))
def test_native_mrd2_re_and_de_reuse_keeps_exact_stream_and_matched_noise(tmp_path, monkeypatch, normalization):
    native = tmp_path / "source.mrd"
    _write_mixed_stream(native)
    original = native.read_bytes()
    source = workspace.open_acquisition(native)
    original_id = workspace._file_digest(native)
    assert source.source.measured_mask[0, 0] and not source.source.measured_mask[0, 1]
    result = workspace.fft(source, tmp_path / "re", save_adjacent=True)
    artifact = result.adjacent_path
    assert artifact == tmp_path / "reconstructed.h5" and result.adjacent_error is None
    assert image_export.portable_mrd2_groups(artifact) == ["dataset"]

    # Restoring from the saved copy recovers the exact selected grid and its
    # matched noise without keeping the temporary native filename or bytes.
    wrapper = workspace.open_acquisition(artifact, "dataset")
    assert wrapper.source.metadata["source_format"] == "MRD2"
    assert wrapper.source.metadata["source_path"] == str(artifact.resolve())
    assert wrapper.acquisition_origin == {"sha256": original_id, "dataset": None}
    np.testing.assert_array_equal(wrapper.source.data, source.source.data)
    np.testing.assert_array_equal(wrapper.source.measured_mask, source.source.measured_mask)
    np.testing.assert_array_equal(denoising._measured_noise(wrapper).readouts,
                                  denoising._measured_noise(source).readouts)
    assert denoising._measured_noise(wrapper).metadata["matched_acquisition_sha256"] == workspace._file_digest(artifact)

    with monkeypatch.context() as reuse:
        reuse.setattr(workspace, "reconstruct_fft", _unexpected)
        reused = workspace.fft(source, tmp_path / "empty", save_adjacent=True)
        assert reused.origin == "adjacent" and reused.adjacent_path == artifact

    def denoise(image, **kwargs):
        pair = DenoisingPair(input_image=image, output_image=replace(image, data=image.data * 0.75))
        return ProcessingResult(non_denoised=image, denoising_pair=pair, provenance={"denoising": {}})

    monkeypatch.setattr(denoising, "denoise_bm4d", denoise)
    image = result.result.non_denoised
    settings = denoising.DenoisingSettings(normalization=normalization)
    processed = denoising.run_denoising(image, settings, tmp_path / "de", workspace=result,
                                       automatic_acquisition=result)
    assert processed.adjacent_path == tmp_path / "denoised.h5" and processed.adjacent_error is None
    monkeypatch.setattr(denoising, "denoise_bm4d", _unexpected)
    retrieved = denoising.run_denoising(image, settings, tmp_path / "empty_de", workspace=result,
                                       automatic_acquisition=result)
    assert retrieved.reused and retrieved.adjacent_path == processed.adjacent_path
    np.testing.assert_array_equal(retrieved.pair.output_image.data, processed.pair.output_image.data)
    choice, = image_source.image_choices(artifact)
    imported = image_source.open_image(artifact, choice)
    import_identity = {"sha256": imported.sha256, "series": choice.series, "record": choice.index}
    cross_open = denoising.run_denoising(
        imported.image, settings, tmp_path / "empty_portable_de", workspace=imported.acquisition,
        import_identity=import_identity, automatic_acquisition=imported.acquisition,
    )
    assert cross_open.reused and cross_open.adjacent_path == processed.adjacent_path
    np.testing.assert_array_equal(cross_open.pair.output_image.data, processed.pair.output_image.data)
    assert denoising._key(cross_open.normalization_qc) == denoising._key(processed.normalization_qc)
    for saved in (artifact, retrieved.adjacent_path):
        with h5py.File(saved, "r") as file:
            context = file["dataset"][image_export.ACQUISITION_CONTEXT]
            assert context[image_export.MRD2_STREAM][:].tobytes() == original
    assert native.read_bytes() == original


def test_portable_mrd2_rejects_modified_stream_and_retains_the_original(tmp_path):
    native = tmp_path / "source.mrd"
    _write_mixed_stream(native)
    source = workspace.open_acquisition(native)
    expected = workspace._file_digest(native)
    image = workspace.fft(source, tmp_path / "work").result.non_denoised
    saved = image_export.write_automatic_image(
        source, "RE", "fixture", pixels=image.data, units=image.units, geometry=image.geometry,
        metadata=image.metadata, record={"test": True},
    )
    assert image_export.read_automatic_image(source, "RE", "fixture")[0] == saved
    with h5py.File(saved, "r+") as file:
        stream = file["dataset"][image_export.ACQUISITION_CONTEXT][image_export.MRD2_STREAM]
        stream[-1] = int(stream[-1]) ^ 1
    assert image_export.read_automatic_image(source, "RE", "fixture") is None
    with pytest.raises(ValueError, match="embedded MRD2 stream differs"):
        workspace.open_acquisition(saved)
    assert workspace._file_digest(native) == expected


def test_portable_mrd2_uses_the_exported_logical_set_without_needing_the_original(tmp_path):
    native = tmp_path / "source.mrd"
    _write_mixed_stream(native, sets=(0, 1))
    first = workspace.open_acquisition(native, "set:0")
    selected = workspace.open_acquisition(native, "set:1")
    assert not np.array_equal(first.source.data, selected.source.data)
    expected_noise = denoising._measured_noise(selected).readouts
    assert not np.array_equal(denoising._measured_noise(first).readouts, expected_noise)
    fft = workspace.fft(selected, tmp_path / "work", save_adjacent=True)
    artifact = fft.adjacent_path
    assert artifact is not None and fft.adjacent_error is None
    original = native.rename(tmp_path / "archived.mrd")

    wrapper = workspace.open_acquisition(artifact, "set:1")
    assert wrapper.dataset == "set:1"
    np.testing.assert_array_equal(wrapper.source.data, selected.source.data)
    np.testing.assert_array_equal(denoising._measured_noise(wrapper).readouts, expected_noise)
    with pytest.raises(ValueError, match="Choose the acquisition set stored"):
        workspace.open_acquisition(artifact, "set:0")
    image = fft.result.non_denoised
    explicit = tmp_path / "portable.h5"
    image_export.export_image(explicit, image.data, stage="RE", units=image.units, geometry=image.geometry,
                              metadata=image.metadata, acquisition=wrapper)
    with h5py.File(explicit, "r") as file:
        context = file["dataset"][image_export.ACQUISITION_CONTEXT]
        assert context[image_export.MRD2_STREAM][:].tobytes() == original.read_bytes()
    reexported = workspace.open_acquisition(explicit)
    assert reexported.acquisition_origin == wrapper.acquisition_origin
    np.testing.assert_array_equal(denoising._measured_noise(reexported).readouts, expected_noise)
