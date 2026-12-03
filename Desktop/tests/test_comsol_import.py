"""COMSOL text import and portable scanner-map workflow."""

import json

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from redeem_desktop import gradient_dialog, prepare_data
from redeem_desktop.comsol_dialog import COMSOLImportDialog
from redeem_desktop.comsol_import import import_comsol_profile
from redeem_desktop.em_hdf5 import load_hdf5_setup, save_hdf5_setup
from redeem_desktop.gradient_setup import prepare_gradient_setup, read_profile
from test_gradient_desktop import fixture_files
from test_prepare_data import wait_for


@pytest.fixture(autouse=True)
def isolated_gradient_sets(tmp_path, monkeypatch):
    preferences = tmp_path / "settings.ini"
    monkeypatch.setattr(gradient_dialog, "scanner_map_preferences",
                        lambda: QSettings(str(preferences), QSettings.IniFormat))


def export_field(path, *, scatter=False):
    z, y, x = np.meshgrid(*([[-.01, 0, .01]] * 3), indexing="ij")
    if scatter:
        x[0, 0, 0] += .0002
    field_mt = 2 * z + .05
    with path.open("w", encoding="utf-8") as stream:
        stream.write("% Model: scanner.mph\n% Length unit: m\n"
                     "% x y z mf.Bx (mT) mf.By (mT) mf.Bz (mT) mf.normB (mT)\n")
        np.savetxt(stream, np.column_stack((x.ravel(), y.ravel(), z.ravel(), x.ravel(),
                                          field_mt.ravel(), z.ravel(), abs(field_mt).ravel())))


def test_comsol_scattered_volume_and_signed_reference(tmp_path):
    path, dest = tmp_path / "field.txt", tmp_path / "Gx.npz"
    export_field(path, scatter=True)
    settings = dict(axis=0, component="By", scanner_axes_in_comsol=("-Z", "+Y", "+X"),
                    spacing_mm=5, fit_radius_mm=40)
    record = import_comsol_profile(path, dest, **settings)
    profile = read_profile(dest, 0, 1, (0, 0, 0))
    assert record["interpolation"].startswith("Linear tetrahedral")
    assert not profile.valid.all() and profile.valid.any()
    assert profile.slope_t_per_m == pytest.approx(-.002)
    assert profile.reference_t == pytest.approx(.00005)
    assert profile.source_provenance == record
    grid_z = np.indices(profile.values.shape)[0] * 5 - 10
    np.testing.assert_allclose(profile.encoded_mm[profile.valid], -grid_z[profile.valid], atol=1e-12)
    with pytest.raises(FileExistsError):
        import_comsol_profile(path, dest, **settings)


def test_import_once_load_scanner_folder_and_set_gain_in_em(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    source, encoding, _, _, _ = fixture_files(tmp_path)
    text = tmp_path / "coil.txt"
    export_field(text)
    folder = tmp_path / "scanner"
    folder.mkdir()
    panel = prepare_data.PrepareData()
    prefs = {}

    class Preferences:
        def value(self, key, default, **kwargs):
            return prefs.get(key, default)

        def setValue(self, key, value):
            prefs[key] = value

    monkeypatch.setattr(prepare_data, "scanner_map_preferences", Preferences)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(folder))

    def select(dialog):
        dialog.source = text
        for field, direction in zip(dialog.directions, ("-Z", "+Y", "+X"), strict=True):
            field.setCurrentText(direction)
        return 1

    original_exec = COMSOLImportDialog.exec
    monkeypatch.setattr(COMSOLImportDialog, "exec", select)
    try:
        panel.show()
        QTest.mouseClick(panel.comsol, Qt.LeftButton)
        wait_for(qt, panel)
        map_path = folder / "Gx.npz"
        assert map_path.is_file(), panel.info.text()

        loaded = []

        def choose_saved():
            current = qt.activeModalWidget()
            QTest.mouseClick(current.use_saved, Qt.LeftButton)

        def choose_saved_folder(current, *_):
            def record_and_close():
                loaded.extend(current.selections()[-1])
                current.reject()

            QTimer.singleShot(0, current, record_and_close)
            return str(folder)

        with monkeypatch.context() as local:
            local.setattr(COMSOLImportDialog, "exec", original_exec)
            local.setattr(QFileDialog, "getExistingDirectory", choose_saved_folder)
            QTimer.singleShot(0, choose_saved)
            panel.pick_comsol_map()
        assert loaded == [(0, map_path, 1., (0., 0., 0.))]

        dialog = gradient_dialog.GradientSetupDialog(panel, None, prepare_data.ISMRMRD_FILTER)
        QTest.mouseClick(dialog.scanner_maps, Qt.LeftButton)
        x, profile, gain, offsets = dialog.channels[0]
        assert x.isChecked() and profile.path == map_path
        dialog.next.click()
        assert not dialog.next.isEnabled() and "Choose the ISMRMRD acquisition" in dialog.save_status.text()
        dialog._set_file(dialog.scan, source.path)
        dialog.next.click()
        assert dialog.save.isEnabled() and not dialog.save_status.text()
        gain.setValue(0)
        assert not dialog.save.isEnabled() and "nonzero gain" in dialog.save_status.text()
        assert not any(active.isChecked() for active, *_ in dialog.channels[1:])
        gain.setValue(1.21)
        offsets[2].setValue(-4)
        _, _, _, maps = dialog.selections()
        initial = map_path.read_bytes()
        details, setup = prepare_gradient_setup(source.path, encoding, maps)
        setup_path = tmp_path / "setup.h5"
        save_hdf5_setup(None, details, setup_path, gradient=setup)
        channel = load_hdf5_setup(setup_path).gradient.channels[0]
        assert channel.gain == 1.21 and channel.center_xyz_mm == (0, 0, -4)
        assert channel.source_provenance["model"] == "scanner.mph"
        assert map_path.read_bytes() == initial
    finally:
        panel.close()


def test_scanner_preset_saves_and_restores_maps_and_settings_for_another_scan(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    source, _, _, first_identity, _ = fixture_files(tmp_path)
    scanner = tmp_path / "scanner"
    scanner.mkdir()
    x_map, z_map = scanner / "Gx.npz", scanner / "Gz.npz"
    second = tmp_path / "second"
    second.mkdir()
    next_scan, grid, x_profile, next_identity, _ = fixture_files(second, shape_xyz=(5, 5, 3))
    x_map.write_bytes(x_profile.read_bytes())
    with np.load(x_profile, allow_pickle=False) as profile:
        np.savez(z_map, **{**dict(profile), "channel": "Z"})
    preset = scanner / "calibrated.json"
    b0 = tmp_path / "selected-B0.h5"
    save_args = []

    def choose_save(*args):
        save_args.append(args)
        return str(preset), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose_save)
    original = gradient_dialog.GradientSetupDialog(None, source.path, prepare_data.ISMRMRD_FILTER)
    original.add_map(0, x_map)
    original.add_map(2, z_map)
    original.next.click()
    original.next.click()
    original.channels[0][2].setValue(1.2)
    for field, offset in zip(original.channels[0][3], (10, -5.25, 5), strict=True):
        field.setValue(offset)
    original.channels[2][2].setValue(-.97)
    original.show()

    reopened = gradient_dialog.GradientSetupDialog(
        None, next_scan.path, prepare_data.ISMRMRD_FILTER, mode="combined", offer_saved=True,
    )
    try:
        QTest.mouseClick(original.save_preset, Qt.LeftButton)
        assert "Saved scanner preset" in original.save_status.text()
        assert save_args[0][2] == str(scanner / "scanner-gradient.json")
        record = json.loads(preset.read_text(encoding="utf-8"))
        assert record["channels"] == {
            "X": {"map": "Gx.npz", "gain": 1.2, "center_xyz_mm": [10, -5.25, 5]},
            "Z": {"map": "Gz.npz", "gain": -.97, "center_xyz_mm": [0, 0, 0]},
        }

        moved = scanner.rename(tmp_path / "moved scanner")
        preset = moved / preset.name
        choices = iter((preset, preset))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(next(choices)), ""))
        reopened.show()
        QTest.mouseClick(reopened.load_preset, Qt.LeftButton)
        assert reopened.steps.currentIndex() == 0 and reopened.next.isEnabled()
        assert reopened.channels[1][0].isChecked() is False
        reopened.next.click()
        reopened._set_file(reopened.encoding, grid)
        reopened.next.click()
        reopened.set_b0(b0)
        restored = reopened.selections()
        assert restored == (next_scan.path, grid, b0, (
            (0, moved / "Gx.npz", 1.2, (10, -5.25, 5)),
            (2, moved / "Gz.npz", -.97, (0, 0, 0)),
        ))
        reopened.channels[0][2].setValue(.8)
        QTest.mouseClick(reopened.load_settings_preset, Qt.LeftButton)
        assert reopened.selections() == restored

        details, gradient = prepare_gradient_setup(next_scan.path, grid, restored[-1])
        assert details["input"] == next_identity and details["input"] != first_identity
        assert gradient.channels[0].center_xyz_mm == (10, -5.25, 5)
        assert gradient.channels[1].gain == -.97

        missing = moved / "missing-map.json"
        record["channels"]["Z"]["map"] = "missing.npz"
        missing.write_text(json.dumps(record), encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(missing), ""))
        QTest.mouseClick(reopened.load_settings_preset, Qt.LeftButton)
        assert "Scanner Z map is missing" in reopened.save_status.text()
        assert reopened.selections() == restored
    finally:
        original.close()
        reopened.close()
        qt.processEvents()


def test_named_gradient_sets_change_gains_without_switching_maps(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    source, encoding, profile, _, _ = fixture_files(tmp_path)
    first = {"X": {"gain": .88, "center_xyz_mm": [0, 0, 0]}}
    second = {"X": {"gain": 1.20, "center_xyz_mm": [10, 5, 5]}}
    gradient_dialog.save_gradient_set("Scanner A", first)
    gradient_dialog.save_gradient_set("Scanner B", second)
    dialog = gradient_dialog.GradientSetupDialog(None, source.path, prepare_data.ISMRMRD_FILTER)
    reopened = None
    try:
        dialog.add_map(0, profile)
        dialog.next.click()
        dialog._set_file(dialog.encoding, encoding)
        dialog.next.click()
        selected = dialog.gradient_set
        selected.activated.emit(selected.findText("Scanner A"))
        assert dialog.selections()[-1] == ((0, profile, .88, (0, 0, 0)),)
        selected.activated.emit(selected.findText("Scanner B"))
        assert dialog.selections()[-1] == ((0, profile, 1.20, (10, 5, 5)),)

        dialog.channels[0][2].setValue(1.3)
        assert selected.currentText() == "Custom"
        monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("Scanner B tuned", True))
        dialog.save_gradient_set.click()
        assert selected.currentText() == "Scanner B tuned"
        reopened = gradient_dialog.GradientSetupDialog(None, source.path, prepare_data.ISMRMRD_FILTER)
        reopened.add_map(0, profile)
        option = reopened.gradient_set.findText("Scanner B tuned")
        assert option > 0
        reopened.gradient_set.activated.emit(option)
        assert reopened.selections()[-1] == ((0, profile, 1.3, (10, 5, 5)),)

        details, channels = prepare_gradient_setup(source.path, encoding, dialog.selections()[-1])
        output = tmp_path / "calibrated.h5"
        save_hdf5_setup(None, details, output, gradient=channels)
        channel = load_hdf5_setup(output).gradient.channels[0]
        assert (channel.gain, channel.center_xyz_mm) == (1.3, (10, 5, 5))
    finally:
        dialog.close()
        if reopened is not None:
            reopened.close()
        qt.processEvents()


def test_comsol_import_and_retry_save_inside_gradient_wizard(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    source, encoding, _, _, _ = fixture_files(tmp_path)
    fixture = tmp_path / "coil.dat"
    export_field(fixture)
    folder = tmp_path / "scanner"
    folder.mkdir()
    existing, destination = tmp_path / "existing.h5", tmp_path / "setup.h5"
    existing.touch()
    destinations = iter(("", str(existing), str(destination)))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(folder))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (next(destinations), ""))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))

    class Preferences:
        def value(self, key, default, **kwargs):
            return default

        def setValue(self, key, value):
            pass

    monkeypatch.setattr(prepare_data, "scanner_map_preferences", Preferences)

    def choose_text(dialog):
        dialog.source = fixture
        for field, direction in zip(dialog.directions, ("-Z", "+Y", "+X"), strict=True):
            field.setCurrentText(direction)
        return 1

    monkeypatch.setattr(COMSOLImportDialog, "exec", choose_text)
    panel = prepare_data.PrepareData(suggest_scan=lambda: source.path)

    def prepare(dialog):
        assert not dialog.next.isEnabled()
        dialog.import_comsol.click()
        assert dialog.busy and not dialog.cancel.isEnabled()
        wait_for(qt, panel)
        assert dialog.channels[0][1].path == folder / "Gx.npz"
        assert dialog.next.isEnabled() and "Added Gx.npz" in dialog.save_status.text()

        dialog.next.click()
        dialog._set_file(dialog.encoding, encoding)
        dialog.next.click()
        assert dialog.save.isEnabled()
        dialog.save.click()
        assert panel.job is None and dialog.steps.currentIndex() == 2

        dialog.save.click()
        wait_for(qt, panel)
        assert warnings == ["existing.h5 already exists. Use a new filename for the EM setup."]
        assert dialog.result() == dialog.DialogCode.Accepted
        return dialog.result()

    monkeypatch.setattr(gradient_dialog.GradientSetupDialog, "exec", prepare)
    try:
        panel.pick_gradient_setup()
        setup = load_hdf5_setup(destination)
        assert setup.gradient.channels[0].source_provenance["source_name"] == fixture.name
        assert existing.read_bytes() == b""
    finally:
        panel.close()
