"""Verified STIRLLR MAT export and native Prepare Data workflow."""

import json
from pathlib import Path
from time import monotonic, sleep

import h5py
import numpy as np
import pytest
from scipy.io import loadmat, savemat
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QGroupBox, QLabel, QMessageBox

from redeem import centered_transform, read_noise_mrd
from redeem_desktop import app, prepare_data
from redeem_desktop.em_hdf5 import load_hdf5_setup, save_hdf5_setup
from redeem_desktop.fov_dialog import BoundaryDialog
from redeem_desktop.prepare_spds import GAMMA_HZ_PER_T, _spds_field, load_native_spds_field, prepare_spds_setup
from redeem_desktop.prepare_marge import convert_marge, inspect_mat
from redeem_desktop.image_export import export_image
from redeem_desktop.image_source import image_choices, open_image
from redeem_desktop.product_session import load_product_session, save_product_session
from redeem_desktop.workspace import _file_digest, fft, open_mrd1


def save_source(path, *, wrong_shift=False, fully_sampled=False):
    nz, ny, nx = 5, 6, 8
    rng = np.random.default_rng(41)
    mask = rng.random((nz, ny)) > .4
    if fully_sampled:
        mask[:] = True
    raw = mask[..., None] * (rng.normal(size=(nz, ny, nx)) + 1j * rng.normal(size=(nz, ny, nx)))
    u = np.fft.fftshift(np.fft.fftfreq(nx, d=.024 / nx))
    v = -np.fft.fftshift(np.fft.fftfreq(ny, d=.06 / ny)) - 1 / .06
    w = np.fft.fftshift(np.fft.fftfreq(nz, d=.05 / nz))
    ww, vv, uu = np.meshgrid(w, v, u, indexing="ij")
    data = raw * np.exp(-2j * np.pi * ww * .02)
    savemat(path, {
        "seqName": "STIRLLR", "nScans": 1, "nPoints": [nx, ny, nz], "fov": [5, 6, 2.4],
        "dfov": [10 if wrong_shift else 20, 0, 0], "axesOrientation": [2, 1, 0], "mask2D": mask,
        "kSpace3Draw": raw, "kSpace3D": data,
        "sampledPreDfov": np.stack((uu, vv, ww, raw), axis=-1).reshape(-1, 4),
        "sampledCartesian": np.stack((uu, vv, ww, data), axis=-1).reshape(-1, 4),
        "image3D": centered_transform(data, inverse=True) / np.sqrt(raw.size),
        "bw_MHz": .075, "larmorFreq": 3.5, "repetitionTime": 1000., "echoSpacing": 15., "etl": 10,
        "data_noise": rng.normal(size=(3, nx)) + 1j * rng.normal(size=(3, nx)), "nNoise": 3,
    })
    return data, mask


def save_spds(path):
    shape = (9, 8, 7)
    z, y, x = np.meshgrid(*(np.linspace(-50, 50, size)
                             for size in shape), indexing="ij")
    field_hz = x + 2 * y + 3 * z
    savemat(path, {"seqName": "SPDS", "mapList": np.zeros((4, 4)),
                   "b_field": -field_hz[::-1, :, ::-1] / GAMMA_HZ_PER_T,
                   "mask": np.zeros(shape, dtype=bool), "fov": [10] * 3,
                   "nPoints": shape[::-1], "interpOrder": 1})


def wait_for(qt, panel):
    end = monotonic() + 8
    while panel.job is not None and monotonic() < end:
        qt.processEvents()
        sleep(.01)
    assert panel.job is None


def test_re_and_em_preparation_from_input_ports(tmp_path, monkeypatch):
    from test_desktop import choose_input_action

    mat = tmp_path / "acquisition.mat"
    save_source(mat)
    field = tmp_path / "field.mat"
    save_spds(field)
    scan = tmp_path / mat.stem / "scan.h5"
    setup = scan.with_name("B0_setup.h5")
    exported = scan.with_name("reconstructed.h5")
    wrong_setup = scan.with_name("wrong_B0.h5")
    reopened_setup = scan.with_name("saved_B0.h5")
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "cache")
    panel.show()
    qt.processEvents()

    def await_main():
        end = monotonic() + 8
        while panel.future is not None and monotonic() < end:
            qt.processEvents()
            sleep(.01)
        assert panel.future is None
        qt.processEvents()

    files = iter((mat, field, exported, wrong_setup, reopened_setup))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(next(files)), ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(setup), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))
    try:
        QTest.mouseClick(panel.input_button, Qt.LeftButton)
        choose_input_action(panel.re_input_menu, "Convert MaRGE MAT…")
        window = panel.prepare_data_window
        assert window.choose.isVisible() and not window.spds.isVisible()
        window.choose.click()
        wait_for(qt, window)
        window.convert.click()
        wait_for(qt, window)
        await_main()
        assert panel.workspace.path == scan
        assert panel.input_arrow.filled

        acquisition = fft(open_mrd1(scan), panel.cache)
        image = acquisition.result.non_denoised
        export_image(exported, image.data, stage="RE", units=image.units,
                     geometry=image.geometry, metadata=image.metadata, acquisition=acquisition)
        panel._set_em_source(open_image(exported, image_choices(exported)[0]))
        assert not panel.em_arrows[1].filled

        QTest.mouseClick(panel.em_setup, Qt.LeftButton)
        choose_input_action(panel.em_setup_menu, "Prepare B0 setup…")
        window = panel.prepare_data_window
        assert window.spds.isVisible() and not window.choose.isVisible()
        choices = window.spds.parent().layout().itemAt(0).layout()
        assert [choices.itemAtPosition(row, 0).widget() for row in range(3)] == [
            window.open_saved, window.package, window.spds,
        ]
        window.spds.click()
        wait_for(qt, window)
        await_main()
        compatible = panel.em.setup
        assert compatible.path == setup and compatible.mode == "B0"
        assert compatible.details["input"]["sha256"] == _file_digest(scan)
        assert compatible.details["input"]["sha256"] != _file_digest(exported)
        assert panel.em_arrows[1].filled and panel.em_run.isEnabled()

        save_hdf5_setup(compatible.field, {**compatible.details, "input": {
            **compatible.details["input"], "sha256": "a" * 64,
        }}, wrong_setup)
        save_hdf5_setup(compatible.field, {**compatible.details, "input": {
            **compatible.details["input"], "sha256": _file_digest(exported),
        }}, reopened_setup)
        QTest.mouseClick(panel.em_setup, Qt.LeftButton)
        choose_input_action(panel.em_setup_menu, "Prepare B0 setup…")
        window = panel.prepare_data_window
        window.open_saved.click()
        wait_for(qt, window)
        assert window.isVisible() and "belongs to a different input" in window.info.text()
        assert panel.em.setup is compatible and panel.em_arrows[1].filled

        window.open_saved.click()
        wait_for(qt, window)
        await_main()
        assert panel.em.setup.path == reopened_setup
        assert panel.em_arrows[1].filled and panel.em_run.isEnabled()

        panel.em_run.click()
        await_main()
        assert panel.em.output.qc["request"]["input"] == compatible.details["input"]
        session = tmp_path / "legacy_setup.redeem"
        save_product_session(session, panel.workspace, panel.views, None, None, None, panel.em)
        restored = load_product_session(session)[-1]
        np.testing.assert_array_equal(restored.output.corrected, panel.em.output.corrected)
    finally:
        panel.allow_close = True
        panel.close()


def test_prepare_data_converts_and_inspects_an_spds_map(tmp_path, monkeypatch):
    source = tmp_path / "next1.mat"
    data, mask = save_source(source)
    field = tmp_path / "spds.mat"
    save_spds(field)
    assert inspect_mat(source)[0] == "stir"
    assert inspect_mat(field)[0] == "spds"
    qt = QApplication.instance() or QApplication([])
    panel = prepare_data.PrepareData()
    panel.show()
    qt.processEvents()
    acquisition, correction = panel.findChildren(QGroupBox)
    assert acquisition.title() == "1. Prepare k-space for RE"
    assert correction.title() == "2. Prepare a correction setup for EM"
    assert panel.choose.parent() is acquisition and panel.convert.parent() is acquisition
    assert panel.spds.parent() is correction and panel.package.parent() is correction
    assert "scan.h5 under k-space" in acquisition.findChild(QLabel).text()
    choices = correction.layout().itemAt(0).layout()
    assert choices.itemAtPosition(0, 0).widget() is panel.package
    assert "map (.npz) and matching acquisition details (.json)" in choices.itemAtPosition(0, 1).widget().text()
    assert choices.itemAtPosition(1, 0).widget() is panel.spds
    assert "SPDS map (.mat) and the ISMRMRD scan from MaRGE conversion" in choices.itemAtPosition(1, 1).widget().text()
    assert "Open saved correction setups (.h5) under EM setup" in correction.layout().itemAt(1).widget().text()
    assert panel.package.text().startswith("Package a registered map")
    format_button = choices.itemAtPosition(0, 2).widget()
    assert format_button.text() == "NPZ / JSON format"
    QTest.mouseClick(format_button, Qt.LeftButton)
    guide = panel.format_window
    assert guide.isVisible() and guide.browser.source().fileName() == "EM_SETUP_FORMAT.md"
    for entry in ("offset_hz", "valid_mask", "effective_readout_times_s"):
        assert entry in guide.browser.toPlainText()
    guide.close()
    values = iter((source, field, tmp_path / source.stem / "scan.h5"))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(next(values)), ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    try:
        assert not panel.progress.isVisible() and panel.close_button.isEnabled()
        QTest.mouseClick(panel.choose, Qt.LeftButton)
        wait_for(qt, panel)
        assert panel.convert.isEnabled()
        QTest.mouseClick(panel.convert, Qt.LeftButton)
        assert panel.progress.isVisible() and not panel.close_button.isEnabled()
        wait_for(qt, panel)
        assert not panel.progress.isVisible() and panel.close_button.isEnabled()
        output = tmp_path / source.stem / "scan.h5"
        assert output.is_file(), panel.info.text()
        acquisition = open_mrd1(output)
        np.testing.assert_array_equal(acquisition.source.data, data.astype(np.complex64))
        np.testing.assert_array_equal(acquisition.source.measured_mask, mask)
        receipt = json.loads(output.with_name("conversion.json").read_text(encoding="utf-8"))
        assert receipt["complex_fft_relative_l2"] < 1e-6 and receipt["noise_readouts"] == 3
        assert panel.converted_scan == output

        QTest.mouseClick(panel.choose, Qt.LeftButton)
        wait_for(qt, panel)
        assert not panel.convert.isEnabled() and "Prepare SPDS setup" in panel.info.text()
        setup_path = output.with_name("B0_setup.h5")

        save_requests = []

        def choose_destination(parent, title, suggested, file_filter, **kwargs):
            save_requests.append(Path(suggested))
            assert not setup_path.exists()
            return str(setup_path.with_suffix("")), ""

        monkeypatch.setattr(QFileDialog, "getSaveFileName", choose_destination)
        QTest.mouseClick(panel.spds, Qt.LeftButton)
        assert panel.progress.isVisible()
        assert panel.progress.minimum() == panel.progress.maximum() == 0
        assert not save_requests
        wait_for(qt, panel)
        assert save_requests == [setup_path]
        assert not panel.progress.isVisible() and panel.close_button.isEnabled()
        assert f"Saved {setup_path}" in panel.info.text()
        assert "Exploratory B0 setup" in panel.info.text()
        setup = load_hdf5_setup(setup_path)
        assert setup.details["input"] == {"sha256": _file_digest(output), "dataset": "dataset"}
        assert setup.details["exploratory"]["source_spds"]["sha256"] == _file_digest(field)
        assert setup.details["exploratory"]["excluded_grid_indices"] == {"k_phase": 0}
        clock = np.asarray(setup.details["effective_readout_times_s"])
        assert clock[4] == 0
        np.testing.assert_allclose(np.diff(clock), 1e-6 / .075)
        z, y, x = np.meshgrid(np.arange(5) * 10 - 40, 30 - np.arange(6) * 10,
                              np.arange(8) * 3 - 12, indexing="ij")
        assert not setup.field.valid_mask[:, 0, :].any()
        assert setup.field.valid_mask[:, 1:, :].all()
        np.testing.assert_allclose(setup.field.values[:, 1:, :], (z + 2 * y + 3 * x)[:, 1:, :],
                                   atol=1e-12)
        assert setup.field.valid_mask[4, 3, 4]
        assert setup.field.values[4, 3, 4] == pytest.approx(0, abs=1e-12)
        np.testing.assert_allclose(setup.field.geometry.affine_xyz_to_world_mm,
                                   [[0, 0, 10, -40], [0, -10, 0, 30], [3, 0, 0, -12], [0, 0, 0, 1]])
        np.testing.assert_allclose(setup.details["fourier_origin_world_mm"], [-20, 0, 0], atol=1e-12)
        QTest.mouseClick(panel.close_button, Qt.LeftButton)
        assert not panel.isVisible()
    finally:
        panel.close()


@pytest.mark.parametrize(("wrong_input", "message"), [
    ("map", "Choose a 3D SPDS MAT export"),
    ("scan", "use Package a registered map"),
])
def test_spds_rejects_wrong_inputs_before_offering_save(tmp_path, monkeypatch, wrong_input, message):
    source = tmp_path / "acquisition.mat"
    save_source(source)
    field = tmp_path / "field.mat"
    save_spds(field)
    target = tmp_path / "converted"
    convert_marge(source, target, "stir")
    scan = target / "scan.h5"
    if wrong_input == "scan":
        with h5py.File(scan, "r+") as file:
            xml = file["dataset/xml"]
            header = xml[0]
            assert b"REDEEM_STIRLLR_source" in header
            xml[0] = header.replace(b"REDEEM_STIRLLR_source", b"unknown_scan_source")

    selections = iter((source if wrong_input == "map" else field, scan))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(next(selections)), ""))
    save_requests = []

    def unexpected_save(*args, **kwargs):
        save_requests.append(args)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", unexpected_save)
    qt = QApplication.instance() or QApplication([])
    panel = prepare_data.PrepareData()
    panel.show()
    try:
        QTest.mouseClick(panel.spds, Qt.LeftButton)
        wait_for(qt, panel)
        assert not save_requests
        assert message in panel.info.text()
        assert not (target / "B0_setup.h5").exists()
        assert not panel.progress.isVisible() and panel.close_button.isEnabled()
    finally:
        panel.close()



@pytest.mark.parametrize("damage", ["absent", "wrong_count", "nonfinite", "wrong_width", "overflow"])
def test_stir_conversion_keeps_imaging_without_compatible_noise(tmp_path, damage):
    source = tmp_path / "acquisition.mat"
    data, mask = save_source(source)
    fields = {name: value for name, value in loadmat(source).items() if not name.startswith("__")}
    if damage == "absent":
        del fields["nNoise"]
        del fields["data_noise"]
    elif damage == "wrong_count":
        fields["nNoise"] = 4
    elif damage == "nonfinite":
        fields["data_noise"][0, 0] = np.nan + 1j
    elif damage == "wrong_width":
        fields["data_noise"] = fields["data_noise"][:, :-1]
    else:
        fields["data_noise"][0, 0] = 1e40 + 1j
    savemat(source, fields)
    output = tmp_path / "converted"

    info = convert_marge(source, output, "stir")
    assert info["noise_readouts"] == 0
    assert info["noise_source"] is None
    if damage == "absent":
        assert "noise_omission_reason" not in info
    else:
        assert info["noise_omission_reason"]
        receipt = json.loads((output / "conversion.json").read_text(encoding="utf-8"))
        assert receipt["noise_omission_reason"] == info["noise_omission_reason"]
    assert info["complex_fft_relative_l2"] < 1e-6
    scan = output / "scan.h5"
    readback = open_mrd1(scan).source
    np.testing.assert_array_equal(readback.measured_mask, mask)
    np.testing.assert_array_equal(readback.data, data.astype(np.complex64))
    with pytest.raises(ValueError, match="Expected noise-flagged and imaging readouts"):
        read_noise_mrd(scan)



def test_prepare_data_opens_scan_and_surfaces_noise_omission(tmp_path, monkeypatch):
    source = tmp_path / "acquisition.mat"
    save_source(source)
    fields = {name: value for name, value in loadmat(source).items() if not name.startswith("__")}
    fields["data_noise"] = fields["data_noise"][:, :-1]
    savemat(source, fields)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(source), ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "cache")
    panel.show()
    try:
        window = panel.open_prepare_data("acquisition")
        window.choose.click()
        wait_for(qt, window)
        assert window.convert.isEnabled()
        window.convert.click()
        wait_for(qt, window)
        end = monotonic() + 8
        while panel.future is not None and monotonic() < end:
            qt.processEvents()
            sleep(.01)
        assert panel.future is None
        qt.processEvents()

        scan = tmp_path / source.stem / "scan.h5"
        assert panel.workspace.path == scan
        assert panel.prepare_data_window is None
        assert "opened without measured noise" in panel.status.text().lower()
        reason = json.loads(scan.with_name("conversion.json").read_text(encoding="utf-8"))["noise_omission_reason"]
        params = panel.workspace.source.metadata["mrd_header"].user_parameters
        header = next(json.loads(p.value) for p in params.user_parameter_string if p.name == "REDEEM_STIRLLR_source")
        assert header["noise_omission_reason"] == reason
        assert reason in panel.status.toolTip()
    finally:
        panel.allow_close = True
        panel.close()


def test_wrong_fov_shift_fails_without_publishing_an_output(tmp_path):
    source = tmp_path / "wrong.mat"
    save_source(source, wrong_shift=True)
    target = tmp_path / "converted"
    with pytest.raises(ValueError, match="stored FoV shift"):
        convert_marge(source, target, "stir")
    assert not target.exists()


def test_spds_setup_rejects_missing_support_without_saving(tmp_path):
    source = tmp_path / "source.mat"
    save_source(source)
    target = tmp_path / "scan"
    convert_marge(source, target, "stir")
    field = tmp_path / "small-map.mat"
    scan = target / "scan.h5"
    # A centered 3D grid includes the origin. Use a mask with only one valid
    # node so that no image voxel has valid trilinear support.
    savemat(field, {"seqName": "SPDS", "fov": [10, 10, 10], "nPoints": [2, 2, 2],
                    "interpOrder": 1, "b_field": np.zeros((2, 2, 2)),
                    "mask": np.arange(8).reshape(2, 2, 2) != 0})
    with pytest.raises(ValueError, match="no valid field coverage"):
        prepare_spds_setup(field, scan)


def save_rare(path, sequence, raw_field, bandwidth_field, scans, *,
              shift=(20, 0, 0), scanner_axes=(2, 1, 0), fully_sampled=False, stored_shift=None):
    nz, ny, nx = 6, 6, 8
    acquired_partitions = nz if fully_sampled else 4
    rng = np.random.default_rng(18)
    measured = rng.normal(size=(scans, acquired_partitions, ny, nx)) + 1j * rng.normal(
        size=(scans, acquired_partitions, ny, nx))
    measured[:, 0, 0] = 0
    kspace = np.zeros((nz, ny, nx), dtype=np.complex128)
    kspace[:acquired_partitions] = measured.mean(axis=0)
    grid = np.fft.fftshift(np.fft.fftfreq(6, d=.06 / 6))
    readout = np.fft.fftshift(np.fft.fftfreq(nx, d=.024 / nx))
    zz, yy, xx = np.meshgrid(grid, grid, readout, indexing="ij")
    fov_cm = np.empty(3)
    fov_cm[list(scanner_axes)] = (2.4, 6, 6)
    shift_read, shift_phase, shift_partition = np.asarray(shift)[list(scanner_axes)] * .001
    kspace *= np.exp(-2j * np.pi * (xx * shift_read + yy * shift_phase + zz * shift_partition))
    savemat(path, {
        "seqName": sequence, "nScans": scans, "nPoints": [nx, ny, nz],
        "fov": fov_cm, "dfov": shift if stored_shift is None else stored_shift, "axesOrientation": scanner_axes,
        raw_field: measured, bandwidth_field: .075, "sampling_period_us": 1 / .075,
        "kSpace3D": kspace, "image3D": centered_transform(kspace, inverse=True) / np.sqrt(kspace.size),
        "sampledCartesian": np.stack((xx, yy, zz, kspace), axis=-1).reshape(-1, 4),
        "larmorFreq": 3.5, "repetitionTime": 500., "echoSpacing": 15., "etl": 3,
        "data_noise": rng.normal(size=(3, nx)) + 1j * rng.normal(size=(3, nx)),
    })
    return kspace, acquired_partitions


@pytest.mark.parametrize(("sequence", "raw_field", "bandwidth_field", "scans", "noise_count"), [
    ("RARE", "dataFull", "bw", 1, 0),
    ("RarePyPulseq", "data_full", "bw_MHz", 1, 3),
    ("RarePyPulseq", "data_full", "bw_MHz", 2, 3),
])
def test_rare_conversion_preserves_partial_fourier_and_acquired_zeros(
        tmp_path, sequence, raw_field, bandwidth_field, scans, noise_count):
    path = tmp_path / "acquisition.mat"
    kspace, acquired_partitions = save_rare(path, sequence, raw_field, bandwidth_field, scans)
    kind, _ = inspect_mat(path)
    assert kind == "rare"
    output = tmp_path / "converted"
    info = convert_marge(path, output, kind)
    assert info["noise_readouts"] == noise_count
    if noise_count:
        expected = loadmat(path, variable_names=["data_noise"])["data_noise"] / np.sqrt(scans)
        saved = read_noise_mrd(output / "scan.h5", dataset="dataset")
        np.testing.assert_array_equal(saved.readouts, expected.astype(np.complex64))
    assert info["complex_fft_relative_l2"] < 1e-6
    readback = open_mrd1(output / "scan.h5").source
    assert readback.measured_mask[:acquired_partitions].all()
    assert not readback.measured_mask[acquired_partitions:].any()
    assert readback.measured_mask[0, 0] and not readback.data[0, 0].any()
    np.testing.assert_array_equal(readback.data, kspace.astype(np.complex64))


@pytest.mark.parametrize("centered", [False, True], ids=("raw-table", "centered-table"))
def test_prepare_data_saves_spds_point_table_for_existing_rare_scan(tmp_path, monkeypatch, centered):
    source = tmp_path / "rare.mat"
    save_rare(source, "RarePyPulseq", "data_full", "bw_MHz", 1, shift=(2, -3, 4), scanner_axes=(1, 2, 0))
    output = tmp_path / "converted"
    convert_marge(source, output, "rare")
    scan = output / "scan.h5"

    # Legacy SPDS exports list only valid image-space points. Their separate
    # flat mask describes the native k-space sampling before zero padding.
    field = tmp_path / "spds.mat"
    axis_m = (np.arange(10) - 4.5) * .010
    x, y, z = np.meshgrid(axis_m, axis_m, axis_m, indexing="ij")
    valid = x >= 0
    field_hz = 1000 + 100 * (x + 2 * y + 3 * z)
    tesla = field_hz / GAMMA_HZ_PER_T
    raw_mask = ~valid[::-1, ::-1, ::-1].T
    shift_hz = 125. if centered else 0.
    record = {
        "seqName": "SPDS_PEPE" if centered else "SPDS",
        "nPoints": [5] * 3, "interpOrder": 2, "fov": [10] * 3,
        "dfov": [0] * 3, "mask": raw_mask if centered else np.ones(125, dtype=bool), "larmorFreq": 3.501,
        "b_field": np.where(valid, tesla, 0)[::-1, ::-1, ::-1].T,
        "mapList": np.column_stack((x[valid], y[valid], z[valid], tesla[valid])),
    }
    if centered:
        record["B0mapShifted"] = np.where(valid, (field_hz + shift_hz) / GAMMA_HZ_PER_T, 0)
    savemat(field, record)
    selected = iter((field, scan))
    destination = output / "B0_setup.h5"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(next(selected)), ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(destination), ""))
    qt = QApplication.instance() or QApplication([])
    panel = prepare_data.PrepareData()
    panel.show()
    try:
        QTest.mouseClick(panel.spds, Qt.LeftButton)
        wait_for(qt, panel)
        assert f"Saved {destination}" in panel.info.text()
        reopened = load_hdf5_setup(destination)
    finally:
        panel.close()

    assert reopened.details["input"] == {"sha256": _file_digest(scan), "dataset": "dataset"}
    provenance = reopened.details["exploratory"]["source_spds"]
    if centered:
        assert provenance["layout"] == "SPDS center-referenced field table (mapList)"
        assert provenance["field_reference"] == "B0mapShifted"
        assert provenance["stored_reference_shift_hz"] == pytest.approx(shift_hz)
    else:
        assert provenance["layout"] == "SPDS legacy field table (mapList)"
    assert provenance["carrier_hz"] == pytest.approx(3.501e6)
    assert reopened.details["exploratory"]["frequency_adjustment_hz"] == 0
    np.testing.assert_allclose(reopened.field.geometry.affine_xyz_to_world_mm,
                               [[0, 0, 10, -32], [3, 0, 0, -9], [0, 10, 0, -34], [0, 0, 0, 1]])

    # Readout, phase and partition are scanner Y, Z and X respectively.
    # Table coordinates are negated by the legacy SPDS convention.
    world_x, world_z, world_y = np.meshgrid(
        np.arange(6) * 10 - 32, np.arange(6) * 10 - 34, np.arange(8) * 3 - 9, indexing="ij"
    )
    covered = world_x <= -5
    np.testing.assert_array_equal(reopened.field.valid_mask, covered)
    expected = 1000 + shift_hz - .1 * (world_x + 2 * world_y + 3 * world_z)
    np.testing.assert_allclose(reopened.field.values[covered], expected[covered], atol=1e-10)
    assert np.isnan(reopened.field.values[~covered]).all()

    # The original SPDS geometry and support survive packaging alongside the aligned field.
    native = reopened.native_spds
    assert native is not None
    np.testing.assert_array_equal(native.geometry.affine_xyz_to_world_mm,
                                  [[10, 0, 0, -45], [0, 10, 0, -45], [0, 0, 10, -45], [0, 0, 0, 1]])
    scanner_mm = 1000 * axis_m
    native_z, native_y, native_x = np.meshgrid(scanner_mm, scanner_mm, scanner_mm, indexing="ij")
    native_valid = native_x <= -5
    # The native affine increases in scanner XYZ, whereas the table is negated.
    native_expected = 1000 + shift_hz - .1 * (native_x + 2 * native_y + 3 * native_z)
    np.testing.assert_array_equal(native.valid_mask, native_valid)
    np.testing.assert_allclose(native.values[native_valid], native_expected[native_valid], atol=1e-10)
    assert np.isnan(native.values[~native_valid]).all()
    if centered:
        restored = load_native_spds_field(field, reopened.field, reopened.details)
        np.testing.assert_array_equal(restored.values, native.values)

        broken = tmp_path / "inconsistent.mat"
        savemat(broken, {**record, "mask": ~raw_mask})
        with pytest.raises(ValueError, match="voxel mask disagrees"):
            _spds_field(broken)
        shifted = record["B0mapShifted"].copy()
        shifted[6, 2, 1] += 1e-6
        savemat(broken, {**record, "B0mapShifted": shifted})
        with pytest.raises(ValueError, match="one reference offset"):
            _spds_field(broken)
        savemat(broken, {name: data for name, data in record.items() if name != "B0mapShifted"})
        with pytest.raises(ValueError, match="center-referenced B0mapShifted"):
            _spds_field(broken)

    old_setup_path = output / "legacy_B0_setup.h5"
    save_hdf5_setup(reopened.field, reopened.details, old_setup_path)
    old_setup = load_hdf5_setup(old_setup_path)
    assert old_setup.native_spds is None
    renamed = tmp_path / "renamed.mat"
    renamed.write_bytes(field.read_bytes())
    recovered = load_native_spds_field(renamed, old_setup.field, old_setup.details)
    np.testing.assert_array_equal(recovered.valid_mask, native.valid_mask)
    np.testing.assert_array_equal(recovered.values, native.values)
    changed = loadmat(field)
    changed["larmorFreq"] = 3.5
    savemat(renamed, changed)
    with pytest.raises(ValueError, match="SHA-256 differs"):
        load_native_spds_field(renamed, old_setup.field, old_setup.details)

    # An older setup can use the original map in the plot without changing its EM source.
    main = app.FrontPanel(tmp_path / "cache")
    main._restore(fft(open_mrd1(scan), main.cache), ())
    main.link_em_image("Image")
    main._em_setup_loaded(old_setup)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(field), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))

    def wait_until(condition):
        end = monotonic() + 8
        while not condition() and monotonic() < end:
            qt.processEvents()
            sleep(.01)
        assert condition()

    try:
        main.show()
        main.open_fov_boundaries()
        wait_until(lambda: main.future is None)
        dialog = main.findChild(BoundaryDialog)
        assert dialog.canvas.plot.b0_source == "Saved setup grid"
        assert dialog.load_spds.isVisible()
        dialog.b0_shift.setChecked(True)
        dialog.b0_range_slider.setValue(dialog.b0_range_slider.maximum())
        assert dialog.canvas.b0_color_limit_mm == pytest.approx(dialog.canvas.plot.b0_shift_limit_mm)
        QTest.mouseClick(dialog.load_spds, Qt.LeftButton)
        wait_until(lambda: main.future is None)
        assert dialog.canvas.plot.b0_source == "Original SPDS grid"
        assert dialog.load_spds.isHidden()
        assert dialog.b0_shift.isChecked()
        assert dialog.canvas.b0_color_limit_mm == pytest.approx(dialog.canvas.plot.b0_shift_default_limit_mm)
        assert dialog.canvas.b0_color_limit_mm < dialog.canvas.plot.b0_shift_limit_mm
        assert dialog.mask is None and not dialog.overlay.isChecked()

        dialog.update_slices((1, 1, 1))
        wait_until(lambda: dialog.canvas.plot.slice_numbers_xyz == (1, 1, 1))
        assert dialog.canvas.plot.b0_source == "Original SPDS grid"
        assert all(plane.slice_number == 1 for plane in dialog.canvas.plot.planes)
        assert main.em.setup is old_setup and _file_digest(old_setup_path) == old_setup.sha256
        dialog.close()
    finally:
        main.allow_close = True
        main.close()
