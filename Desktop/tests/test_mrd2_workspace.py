import json

import mrd
import numpy as np

from PySide6.QtWidgets import QApplication

from redeem_desktop import app, workspace
from redeem_desktop.image_source import QuantitativeImage
from redeem_desktop.product_session import load_product_session, save_product_session


SHAPE = (3, 4, 5)
VIEWS = (workspace.View("K-space", 1), workspace.View("Image", 2))


def _write_acquisition(path, sets, *, adc=None):
    encoding = mrd.EncodingType()
    encoding.trajectory = mrd.Trajectory.CARTESIAN
    encoding.encoded_space.matrix_size = mrd.MatrixSizeType(x=5, y=4, z=3)
    encoding.recon_space.matrix_size = mrd.MatrixSizeType(x=5, y=4, z=3)
    header = mrd.Header()
    header.encoding = [encoding]

    with mrd.BinaryMrdWriter(str(path)) as writer:
        writer.write_header(header)
        records = [_record(z, y, set_number) for set_number in sets
                   for z, y in np.ndindex(SHAPE[:2])]
        if adc is not None:
            records.extend([
                mrd.StreamItem.ImageComplexFloat(mrd.Image(
                    head=mrd.ImageHeader(image_type=mrd.ImageType.COMPLEX),
                    data=np.ones((1, *SHAPE), dtype=np.complex64),
                )),
                mrd.StreamItem.ImageFloat(mrd.Image(
                    head=mrd.ImageHeader(image_type=mrd.ImageType.REAL),
                    data=adc[None],
                    meta={
                        "qa.snraware.product.v1": [mrd.ImageMetaValue.String("adc")],
                        "qa.snraware.units": [mrd.ImageMetaValue.String("mm2/s")],
                    },
                )),
            ])
        writer.write_data(records)


def _record(z, y, set_number):
    acquisition = mrd.Acquisition()
    acquisition.head.idx.kspace_encode_step_2 = z
    acquisition.head.idx.kspace_encode_step_1 = y
    if set_number is not None:
        acquisition.head.idx.set = set_number
    acquisition.head.center_sample = 2
    acquisition.head.sample_time_ns = 1000
    acquisition.data = np.full((1, SHAPE[2]), z + y * 1j, dtype=np.complex64)
    return mrd.StreamItem.Acquisition(acquisition)


def test_native_mrd2_reconstruction_session_is_portable(tmp_path, monkeypatch):
    raw = tmp_path / "scan.bin"  # workspace routing uses content magic
    session = tmp_path / "redeem-session"
    _write_acquisition(raw, (None,))
    original = raw.read_bytes()

    scan = workspace.open_acquisition(raw)
    assert scan.dataset is None
    assert scan.source.metadata["support_policy"] == "records"
    assert scan.source.measured_mask.all()
    np.testing.assert_array_equal(scan.source.data[0, 0], 0)
    reconstructed = workspace.fft(scan, tmp_path / "cache")
    workspace.save_session(session, reconstructed, VIEWS, True)
    manifest = json.loads((session / "session.json").read_text(encoding="utf-8"))
    assert manifest["source_format"] == "MRD2"
    assert manifest["dataset"] is None
    assert (session / "input.mrd").read_bytes() == original == raw.read_bytes()
    raw.rename(tmp_path / "moved.bin")

    def unexpected_fft(*args, **kwargs):
        raise AssertionError("Session restore should use the saved complex pixels.")

    monkeypatch.setattr(workspace, "reconstruct_fft", unexpected_fft)
    reopened, views, linked = workspace.load_session(session)
    assert (reopened.name, reopened.dataset, reopened.origin) == (raw.name, None, "session")
    assert views == VIEWS and linked
    np.testing.assert_array_equal(reopened.source.data, scan.source.data)
    np.testing.assert_array_equal(reopened.source.measured_mask, scan.source.measured_mask)
    np.testing.assert_array_equal(reopened.result.non_denoised.data, reconstructed.result.non_denoised.data)


def test_native_mrd2_set_is_part_of_cache_and_session_identity(tmp_path):
    raw = tmp_path / "adc.mrd"
    _write_acquisition(raw, (0, 1))
    first = workspace.open_acquisition(raw, "set:0")
    selected = workspace.open_acquisition(raw, "set:1")
    assert (first.dataset, selected.dataset) == ("set:0", "set:1")
    np.testing.assert_array_equal(first.source.data, selected.source.data)

    one = workspace.fft(first, tmp_path / "cache")
    two = workspace.fft(selected, tmp_path / "cache")
    assert one.cache_path != two.cache_path
    assert workspace.fft(selected, tmp_path / "cache").cache_path == two.cache_path

    session = tmp_path / "redeem-session"
    workspace.save_session(session, two, VIEWS, True)
    reopened, _, _ = workspace.load_session(session)
    assert reopened.dataset == "set:1"
    np.testing.assert_array_equal(reopened.result.non_denoised.data, two.result.non_denoised.data)


def test_mrd2_session_can_restore_the_export_wrapper_without_the_original(tmp_path):
    raw = tmp_path / "adc.mrd"
    session = tmp_path / "redeem-session"
    _write_acquisition(raw, (0, 1))
    scan = workspace.open_acquisition(raw, "set:1")
    cache = tmp_path / "cache"
    reconstructed = workspace.fft(scan, cache, save_adjacent=True)
    assert reconstructed.adjacent_error is None
    assert reconstructed.adjacent_path == tmp_path / "reconstructed.h5"

    wrapped = workspace.open_acquisition(reconstructed.adjacent_path)
    assert wrapped.dataset == "set:1"
    assert wrapped.acquisition_origin["sha256"] == scan.source.metadata["source_sha256"]
    np.testing.assert_array_equal(wrapped.source.data, scan.source.data)
    rerun = workspace.fft(wrapped, cache)
    assert rerun.cache_path == reconstructed.cache_path
    workspace.save_session(session, rerun, VIEWS, True)
    manifest = json.loads((session / "session.json").read_text(encoding="utf-8"))
    assert manifest["source_format"] == "MRD2"
    assert manifest["input_format"] == "MRD1"
    assert (session / "input.h5").read_bytes() == reconstructed.adjacent_path.read_bytes()
    raw.rename(tmp_path / "moved.mrd")
    reconstructed.adjacent_path.rename(tmp_path / "moved.h5")

    reopened, views, linked = workspace.load_session(session)
    assert reopened.dataset == "set:1"
    assert reopened.acquisition_origin == wrapped.acquisition_origin
    assert views == VIEWS and linked
    np.testing.assert_array_equal(reopened.source.data, scan.source.data)
    np.testing.assert_array_equal(reopened.result.non_denoised.data, reconstructed.result.non_denoised.data)


def test_desktop_selects_a_native_set_and_opens_the_stored_adc_map(tmp_path, monkeypatch):
    raw = tmp_path / "adc.mrd"
    values = np.full(SHAPE, 0.00072, dtype=np.float32)
    values[0, 0] = np.nan
    _write_acquisition(raw, (0, 1), adc=values)
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "work")
    assert qt is QApplication.instance()

    def submit(message, task, done):
        done(task())

    def item(parent, title, caption, names, **kwargs):
        if title == "MRD2 acquisition":
            assert names == ["Set 0", "Set 1"]
            return "Set 1", True
        return next(name for name in names if name.startswith("ADC map")), True

    monkeypatch.setattr(panel, "_submit", submit)
    monkeypatch.setattr(app.QInputDialog, "getItem", item)
    monkeypatch.setattr(app.QFileDialog, "getOpenFileName", lambda *args: (str(raw), ""))
    panel._open_acquisition_path(str(raw))
    assert panel.workspace.dataset == "set:1"

    panel._pick_image("DE", panel._set_de_source)
    assert isinstance(panel.de_source.image, QuantitativeImage)
    assert panel.de_source.image.units == "mm2/s"
    assert not panel.de_run.isEnabled()
    np.testing.assert_array_equal(panel.volume("DE input"), values)
    view = next(item for item in panel.views if item.object_name == "DE input")
    assert view.component == "real"

    session = tmp_path / "whole-workspace"
    save_product_session(session, panel.workspace, panel.views, panel.de_source, None, None)
    raw.rename(tmp_path / "moved.mrd")
    saved_workspace, saved_views, saved_source, _, _ = load_product_session(session)
    assert saved_workspace.dataset == "set:1"
    assert isinstance(saved_source.image, QuantitativeImage)
    assert saved_source.choice.label == panel.de_source.choice.label
    assert saved_source.image.units == "mm2/s"
    np.testing.assert_array_equal(saved_source.image.data, values)
    assert view in saved_views
