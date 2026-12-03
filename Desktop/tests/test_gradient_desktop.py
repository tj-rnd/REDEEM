"""Desktop setup, execution, persistence and export on synthetic ISMRMRD."""
from dataclasses import replace
import json
from time import monotonic, sleep

import h5py
import ismrmrd
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox

from redeem.em import EM_CONVENTION, OffResonanceMap
from redeem import ImageGeometry, centered_transform
from redeem_desktop import app, workspace
from redeem_desktop.em import correct_em, em_input_identity
from redeem_desktop.em_dialog import GradientQCDialog, sample_gradient_shift
from redeem_desktop.em_hdf5 import combine_setup, load_hdf5_setup, save_hdf5_setup
from redeem_desktop.gradient_dialog import GradientSetupDialog
from redeem_desktop.gradient_em import B0_GAP_POLICY, correct_gradient_em, gradient_channels
from redeem_desktop.gradient_setup import prepare_gradient_setup
from redeem_desktop.image_export import export_image
from redeem_desktop.input_guide import InputGuide
from redeem_desktop.prepare_marge import convert_marge
from redeem_desktop.product_session import load_product_session, save_product_session
from redeem_desktop.viewer_canvas import OUTSIDE_FOV_RGB
from redeem_desktop.viewer_display import ViewOrientation
from test_desktop import choose_input_action, write_mrd1
from test_prepare_data import save_rare, save_source


def fixture_files(tmp_path, shape_xyz=(4, 5, 3), *, partial_fourier=False):
    source = workspace.open_mrd1(write_mrd1(
        tmp_path / "scan.h5", shape_xyz=shape_xyz, partial_fourier=partial_fourier,
    ))
    identity = em_input_identity("re", source, None)
    shape = source.source.data.shape
    axes = (2, 1, 0)
    modes = [(np.arange(count) - count // 2) * 1000 / extent + carrier
             for count, extent, carrier in zip(shape, (80, 120, 160), (7, -11, 23))]
    affine = np.diag([*(extent / n for extent, n in zip((160, 120, 80), shape_xyz)), 1])
    affine[:3, 3] = -affine[:3, :3] @ (np.asarray(shape[::-1]) // 2)
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps({
        "schema": 1, "input": identity, "image_fourier_basis": "centered_fft", "shape_zyx": shape, "scanner_axes_zyx": axes,
        "affine_xyz_to_world_mm": affine.tolist(), "scanner_to_encoded_shift_xyz_mm": [0, 0, 0],
        "modes_cpm_zyx": [k.tolist() for k in modes],
        "registration_evidence": "Synthetic registered scanner grid.",
    }), encoding="utf-8")
    map_path = tmp_path / "X.npz"
    profile_affine = np.diag([20., 20., 20., 1.])
    profile_affine[:3, 3] = [-160, -160, -160]
    x = np.indices((17, 17, 17))[2] * 20 - 160
    np.savez(map_path, schema=1, channel="X", profile=x.astype(float),
             valid_mask=np.ones(x.shape, bool), affine_xyz_to_map_mm=profile_affine,
             scanner_to_map_mm=np.eye(4), units="mm", signed_slope_t_per_m=.001, reference_t=0.)
    return source, grid, map_path, identity, affine


def test_desktop_gradient_setup_run_qc_export_and_restore_undersampled(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    source, grid, profile, identity, affine = fixture_files(
        tmp_path, shape_xyz=(4, 5, 8), partial_fourier=True,
    )
    measured = source.source.measured_mask.copy()
    assert measured.sum() == 30 and measured.size == 40
    np.testing.assert_array_equal(measured, source.source.metadata["recorded_mask"])
    scan_sha = workspace._file_digest(source.path)
    sampling = {"fully_sampled": False, "measured_readouts": 30, "total_readouts": 40,
                "source": "inferred_exact_nonzero_readouts"}
    panel = app.FrontPanel(tmp_path / "cache")
    path = tmp_path / "gradient.h5"
    session = tmp_path / "gradient.redeem"
    export = tmp_path / "manual-corrected.h5"
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))

    def wait(owner, pending):
        end = monotonic() + 25
        while getattr(owner, pending) is not None and monotonic() < end:
            qt.processEvents()
            sleep(.015)
        assert getattr(owner, pending) is None

    def configure(dialog):
        assert dialog.scan.path == source.path
        assert not dialog.next.isEnabled()
        dialog.individual.click()
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(profile), ""))
        x, selection, gain, shifts = dialog.channels[0]
        selection.click()
        assert x.isChecked() and selection.path == profile
        dialog.next.click()
        assert dialog.steps.currentIndex() == 1
        assert "Automatic from the acquisition" in dialog.grid_source.text()
        assert dialog.reset_grid.isHidden()

        def read_grid_guide(guide):
            assert guide.browser.source().fragment() == "how-to-create-the-fourier-grid"
            assert "Worked JSON example" in guide.browser.toPlainText()
            assert guide.browser.textCursor().block().text() == "How to create the Fourier grid"

        monkeypatch.setattr(InputGuide, "exec", read_grid_guide)
        dialog._open_grid_guide()
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(grid), ""))
        dialog.encoding.click()
        assert dialog.encoding.path == grid and grid.name in dialog.grid_source.text()
        assert not dialog.reset_grid.isHidden()
        dialog.reset_grid.click()
        assert dialog.encoding.path is None and dialog.reset_grid.isHidden()
        dialog.encoding.click()
        dialog.next.click()
        assert dialog.steps.currentIndex() == 2
        gain.setValue(1.1)
        shifts[1].setValue(5)
        assert all(not gain.isEnabled() for _, _, gain, _ in dialog.channels[1:])
        dialog.save.click()
        wait(dialog.parent(), "job")
        return dialog.result()

    def reopen(dialog):
        actions = dialog.steps.widget(0).layout().itemAt(1).layout()
        assert actions.itemAtPosition(0, 0).widget() is dialog.open_saved
        assert dialog.open_saved.text() == "Open saved gradient setup…"
        assert "Gradient_setup.h5" in actions.itemAtPosition(0, 1).widget().text()
        assert not dialog.next.isEnabled()
        current = panel.em.setup
        destinations = iter(("", str(mismatched), str(path)))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (next(destinations), ""))

        dialog.open_saved.click()
        assert dialog.parent().job is None and dialog.result() == dialog.DialogCode.Rejected
        dialog.open_saved.click()
        wait(dialog.parent(), "job")
        assert "belongs to a different input" in dialog.save_status.text()
        assert dialog.result() == dialog.DialogCode.Rejected and panel.em.setup is current

        dialog.open_saved.click()
        wait(dialog.parent(), "job")
        assert dialog.result() == dialog.DialogCode.Accepted and panel.em.setup is not current
        assert not any(profile.path for _, profile in dialog.map_inputs)
        return dialog.result()

    try:
        monkeypatch.setattr(GradientSetupDialog, "exec", configure)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kw: (str(path), ""))
        settings = workspace.ReconstructionSettings(method="pocs", max_iterations=4, tolerance=.0002)
        panel._restore(workspace.configure(source, settings), ())
        panel.show()
        QTest.mouseClick(panel.run_button, Qt.LeftButton)
        wait(panel, "future")
        acquisition = panel.workspace
        image = acquisition.result.non_denoised
        assert acquisition.result.provenance["reconstruction"]["method"] == "pocs"
        assert image.data.shape == source.source.data.shape and np.iscomplexobj(image.data)
        assert np.any(image.data.imag)
        assert np.isfinite(image.data).all()
        panel.link_em_image("Image")
        QTest.mouseClick(panel.em_setup, Qt.LeftButton)
        choose_input_action(panel.em_setup_menu, "Prepare gradient setup…")
        wait(panel, "future")
        assert path.is_file() and panel.em.setup.path == path
        mismatched = tmp_path / "other-scan.hdf5"
        details = {**panel.em.setup.details, "input": {**panel.em.setup.details["input"], "sha256": "1" * 64}}
        save_hdf5_setup(None, details, mismatched, gradient=panel.em.setup.gradient)
        monkeypatch.setattr(GradientSetupDialog, "exec", reopen)
        QTest.mouseClick(panel.em_setup, Qt.LeftButton)
        choose_input_action(panel.em_setup_menu, "Prepare gradient setup…")
        assert panel.em.setup.path == path
        assert panel.em_run.isEnabled() and "X.npz" in panel.em_setup.toolTip()
        QTest.mouseClick(panel.em_run, Qt.LeftButton)
        wait(panel, "future")
        result = panel.em.output
        assert result.field_hz is None and result.qc["method"] == "Gradient"
        recorded_sampling = result.qc["request"]["acquisition_sampling"]
        assert {key: recorded_sampling[key] for key in sampling} == sampling
        assert result.qc["gradient"]["fully_sampled_declared"] is False
        assert result.qc["gradient"]["reconstructed_on_native_grid_declared"] is True
        np.testing.assert_array_equal(acquisition.source.measured_mask, measured)
        assert result.masks["outside_fov"][:, :, 0].all()
        assert not result.masks["outside_fov"][:, :, 1:].any()
        assert np.isnan(result.corrected[~result.valid]).all()
        assert panel.volume("Field map") is None
        assert panel.gradient_overlay.isVisible()
        panel.gradient_overlay.setChecked(True)
        tile = next(tile for tile in panel.tiles if tile.title.text().startswith("Corrected image"))
        assert tile.canvas.raster.pixelColor(0, 0).getRgb()[:3] == OUTSIDE_FOV_RGB
        QTest.mouseClick(panel.em_qc, Qt.LeftButton)
        qc = panel.findChild(GradientQCDialog)
        assert qc.isVisible() and qc.metric_selector.currentData() == "gx_shift"
        qc_text = " ".join(label.text() for label in qc.findChildren(QLabel))
        assert "Undersampled acquisition" in qc_text and "30 / 40 inferred measured readouts" in qc_text
        assert "complex reconstruction" in qc_text
        for unavailable in ("field_hz", "b0_missing", "gy_shift", "gz_shift"):
            assert qc.metric_selector.findData(unavailable) == -1
        qc.metric_selector.setCurrentIndex(qc.metric_selector.findData("outside_fov"))
        assert "outside" in qc.metric_description.text().lower()
        outside = result.masks["outside_fov"]
        assert f"{outside[qc.slider.value()].sum():,} voxels flagged on this slice" in qc.metric_status.text()
        assert f"{outside.sum():,} in the volume" in qc.metric_status.text()
        assert qc.canvases[-1].raster.pixelColor(0, 0).getRgb()[:3] == OUTSIDE_FOV_RGB
        qc.overlay.setChecked(True)
        qc.close()

        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kw: (str(export), ""))
        panel.pick_export_image("Corrected")
        wait(panel, "future")
        with h5py.File(export, "r") as file:
            record = file["dataset/image_0/redeem_em_qc"]
            np.testing.assert_array_equal(record["outside_fov"][()], result.masks["outside_fov"])
            np.testing.assert_array_equal(record["valid"][()], result.valid)
            assert json.loads(record["provenance"][()])["request"]["acquisition_sampling"] == recorded_sampling
        np.testing.assert_array_equal(workspace.open_mrd1(export).source.measured_mask, measured)
        with ismrmrd.Dataset(str(export), "dataset", create_if_needed=False, mode="r") as file:
            saved = file.read_image("image_0", 0).data[0]
        np.testing.assert_array_equal(saved, result.corrected)
        save_product_session(session, acquisition, panel.views, None, None, None, panel.em)
        saved_session = load_product_session(session)
        np.testing.assert_array_equal(saved_session[0].source.measured_mask, measured)
        restored = saved_session[-1]
        assert restored.output.qc["request"]["acquisition_sampling"] == recorded_sampling
        assert restored.setup.gradient.channels[0].center_xyz_mm == (0, 5, 0)
        np.testing.assert_array_equal(restored.output.corrected, result.corrected)
        np.testing.assert_array_equal(restored.output.valid, result.valid)

        before = panel.views
        QTest.mouseClick(panel.em_run, Qt.LeftButton)
        assert panel.views == before and panel.em.output is result

        previous_index = next(i for i, view in enumerate(panel.views) if view.object_name == "Corrected")
        panel._link_changed(previous_index, False)
        panel._change_slice(previous_index, 2)
        panel._change_display(previous_index, brightness=14)
        assert panel.pin("Corrected", add_copy=True)
        copy_index = len(panel.views) - 1

        second_setup = tmp_path / "gradient-second.h5"
        details, second_gradient = prepare_gradient_setup(source.path, grid, [(0, profile, 1, (0, 0, 0))])
        save_hdf5_setup(None, details, second_setup, gradient=second_gradient)
        panel._use_em_setup(load_hdf5_setup(second_setup))
        previous = panel.views[previous_index]
        assert panel.em.output is None and not panel.em_image.isEnabled()
        assert previous.retained is panel.views[copy_index].retained
        assert (previous.index, previous.linked, previous.brightness) == (2, False, 14)
        assert panel._tile_volume(previous) is result.corrected
        assert panel.tiles[previous_index].title.text().startswith("Previous")
        assert path.name in panel.tiles[previous_index].title.toolTip()
        assert panel.tiles[previous_index].canvas.raster.pixelColor(0, 0).getRgb()[:3] == OUTSIDE_FOV_RGB

        QTest.mouseClick(panel.em_run, Qt.LeftButton)
        wait(panel, "future")
        assert len(panel.views) == len(before) + 2
        assert panel.views[previous_index] == previous and panel.views[-1].retained is None
        assert panel.volume("Corrected") is panel.em.output.corrected
        assert panel.em.output.valid.all()
        np.testing.assert_allclose(panel.em.output.corrected, image.data, rtol=1e-12, atol=1e-12)
        adapter_input = {"acquisition": source.source, "acquisition_path": source.path}
        assert correct_gradient_em(image, identity, panel.em.setup, panel.cache, **adapter_input).reused
        with pytest.raises(ValueError, match="native Fourier grid"):
            correct_gradient_em(replace(image, data=image.data[..., :-1]), identity, panel.em.setup,
                                panel.cache, **adapter_input)
        shifted = affine.copy()
        shifted[0, 3] += 1
        wrong_geometry = ImageGeometry(affine_xyz_to_world_mm=shifted, world_frame="scanner_xyz")
        with pytest.raises(ValueError, match="geometry disagrees"):
            correct_gradient_em(replace(image, geometry=wrong_geometry), identity, panel.em.setup,
                                panel.cache, **adapter_input)
        with pytest.raises(ValueError, match="including phase"):
            correct_gradient_em(image, identity, panel.em.setup, panel.cache, real_only=True, **adapter_input)
        incomplete = image.data.copy()
        incomplete[0, 0, 0] = complex(np.nan, np.nan)
        with pytest.raises(ValueError, match="finite"):
            correct_gradient_em(replace(image, data=incomplete), identity, panel.em.setup,
                                panel.cache, **adapter_input)
        assert workspace._file_digest(source.path) == scan_sha

        comparison = tmp_path / "comparison.redeem"
        save_product_session(comparison, acquisition, panel.views, None, None, None, panel.em)
        assert len(list((comparison / "retained-em-views").iterdir())) == 1
        panel._restore(*load_product_session(comparison))
        snapshot = panel.views[previous_index].retained
        assert snapshot is panel.views[copy_index].retained
        np.testing.assert_array_equal(snapshot.pixels, result.corrected)
        np.testing.assert_array_equal(snapshot.outside_fov, result.masks["outside_fov"])
        assert panel.views[previous_index].brightness == 14
        assert panel.em.setup.sha256 == load_hdf5_setup(second_setup).sha256

        panel.clear_views()
        assert panel.views == () and panel.em.output is not None
        QTest.mouseClick(panel.em_run, Qt.LeftButton)
        assert [view.object_name for view in panel.views] == ["Corrected"]
        assert panel.views[0].retained is None
    finally:
        panel.dirty = False
        panel.close()


def test_combined_setup_prepares_b0_inside_wizard(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QPushButton
    from test_prepare_data import save_spds

    qt = QApplication.instance() or QApplication([])
    _, _, profile, _, _ = fixture_files(tmp_path)
    mat = tmp_path / "acquisition.mat"
    save_source(mat, fully_sampled=True)
    scan = tmp_path / "converted"
    convert_marge(mat, scan, "stir")
    acquisition = scan / "scan.h5"
    field = tmp_path / "field.mat"
    save_spds(field)
    b0 = tmp_path / "B0.h5"
    combined = tmp_path / "combined.h5"
    destinations = iter((b0, combined))
    panel = app.FrontPanel(tmp_path / "cache")

    def wait(owner, pending):
        end = monotonic() + 12
        while getattr(owner, pending) is not None and monotonic() < end:
            qt.processEvents()
            sleep(.01)
        assert getattr(owner, pending) is None

    def configure(dialog):
        assert dialog.scan.path == acquisition
        dialog.add_map(0, profile)
        dialog.next.click()
        dialog.next.click()
        assert not dialog.save.isEnabled()
        assert dialog.stage.text() == "B0 followed by gradient correction"
        assert "Choose one B0 setup" in dialog.b0_help.text()
        assert "B0_setup.h5" in dialog.b0_help.text()
        assert not dialog.b0_options.isHidden()
        assert not dialog.clear_b0.isEnabled()
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(field), ""))
        spds = next(button for button in dialog.findChildren(QPushButton)
                    if button.text() == "Prepare B0 from SPDS…")
        spds.click()
        wait(dialog.parent(), "job")
        assert dialog.b0.path == b0, dialog.save_status.text()
        assert dialog.save.isEnabled() and panel.em.setup is None
        assert dialog.b0_options.isHidden() and "B0 setup selected" in dialog.b0_help.text()

        dialog.clear_b0.click()
        assert not dialog.save.isEnabled() and not dialog.b0_options.isHidden()
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(b0), ""))
        dialog.b0.click()
        assert dialog.b0.path == b0 and dialog.save.isEnabled() and dialog.b0_options.isHidden()
        dialog.save.click()
        wait(dialog.parent(), "job")
        assert dialog.result() == dialog.DialogCode.Accepted, dialog.save_status.text()
        return dialog.result()

    def reopen(dialog):
        actions = dialog.steps.widget(0).layout().itemAt(1).layout()
        assert actions.itemAtPosition(0, 0).widget() is dialog.open_saved
        assert dialog.open_saved.text() == "Open saved B0 + gradient setup…"
        current = panel.em.setup
        files = iter((b0, combined))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(next(files)), ""))

        dialog.open_saved.click()
        wait(dialog.parent(), "job")
        assert "Choose a saved B0 + gradient setup." in dialog.save_status.text()
        assert dialog.result() == dialog.DialogCode.Rejected and panel.em.setup is current

        dialog.open_saved.click()
        wait(dialog.parent(), "job")
        assert dialog.result() == dialog.DialogCode.Accepted and panel.em.setup is not current
        assert panel.em.setup.path == combined
        return dialog.result()

    try:
        monkeypatch.setattr(GradientSetupDialog, "exec", configure)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(next(destinations)), ""))
        monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))
        panel._restore(workspace.open_mrd1(acquisition), ())
        panel.show()
        QTest.mouseClick(panel.em_setup, Qt.LeftButton)
        choose_input_action(panel.em_setup_menu, "Prepare B0 + gradient setup…")
        wait(panel, "future")
        assert panel.em.setup.path == combined
        assert panel.em.setup.mode == "B0 then gradient"
        monkeypatch.setattr(GradientSetupDialog, "exec", reopen)
        QTest.mouseClick(panel.em_setup, Qt.LeftButton)
        choose_input_action(panel.em_setup_menu, "Prepare B0 + gradient setup…")
    finally:
        panel.allow_close = True
        panel.close()


def test_combined_wizard_uses_existing_b0_and_gradient_hdf5(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    source, grid, profile, identity, affine = fixture_files(tmp_path)
    settings = [(0, profile, 1.25, (-3, 4, 0))]
    details, gradient = prepare_gradient_setup(source.path, grid, settings)
    gradient_file = tmp_path / "gradient_setup.h5"
    save_hdf5_setup(None, details, gradient_file, gradient=gradient)
    b0 = tmp_path / "b0_setup.h5"
    mismatched = tmp_path / "other_b0.h5"
    field = OffResonanceMap(
        values=np.ones(source.source.data.shape), valid_mask=np.ones(source.source.data.shape, bool),
        geometry=ImageGeometry(affine_xyz_to_world_mm=affine, world_frame="scanner_xyz"),
        units="Hz", reference_frame_id="test", frequency_reference_id="test", source_id="synthetic",
    )
    b0_details = {**details, "convention": EM_CONVENTION, "reference_frame_id": "test",
                  "frequency_reference_id": "test", "registration_evidence": "Synthetic registered B0 map.",
                  "effective_readout_times_s": [-.0002, -.0001, 0., .0001],
                  "fourier_origin_world_mm": [0., 0., 0.]}
    save_hdf5_setup(field, b0_details, b0)
    save_hdf5_setup(field, {**b0_details, "input": {**identity, "sha256": "1" * 64}}, mismatched)
    original = {path: workspace._file_digest(path) for path in (source.path, gradient_file, b0)}
    profile.unlink()
    grid.unlink()

    panel = app.FrontPanel(tmp_path / "cache")
    combined = tmp_path / "B0_gradient_setup.h5"
    open_titles = []
    save_requests = []
    files = iter((gradient_file, "", gradient_file, mismatched, gradient_file, b0))

    def wait(owner, pending):
        end = monotonic() + 12
        while getattr(owner, pending) is not None and monotonic() < end:
            qt.processEvents()
            sleep(.01)
        assert getattr(owner, pending) is None

    def open_file(parent, title, folder, filt):
        open_titles.append(title)
        return str(next(files)), ""

    def save_file(parent, title, suggested, filt, **kwargs):
        save_requests.append(suggested)
        return str(combined), ""

    def setup_wizard(dialog):
        assert dialog.heading.text() == "Step 1 of 3 · Choose gradient maps or a saved setup"
        layout = dialog.steps.widget(0).layout()
        assert "When using gradient maps directly, choose the B0 setup in Step 3." in layout.itemAt(0).widget().text()
        actions = layout.itemAt(1).layout()
        assert actions.itemAtPosition(0, 0).widget() is dialog.open_saved
        action = actions.itemAtPosition(1, 0).widget()
        assert action.text() == "Combine saved B0 and gradient setups…"
        assert "B0_gradient_setup.h5" in actions.itemAtPosition(0, 1).widget().text()
        combination_hint = actions.itemAtPosition(1, 1).widget().text()
        assert "Gradient_setup.h5" in combination_hint and "B0_setup.h5" in combination_hint
        assert "B0_gradient_setup.h5" in combination_hint
        assert dialog.steps.currentIndex() == 0 and not dialog.next.isEnabled()

        action.click()
        assert dialog.parent().job is None and not save_requests
        action.click()
        wait(dialog.parent(), "job")
        assert "same acquisition and image grid" in dialog.save_status.text()
        assert dialog.result() == dialog.DialogCode.Rejected and not save_requests
        action.click()
        wait(dialog.parent(), "job")
        assert dialog.result() == dialog.DialogCode.Accepted, dialog.save_status.text()
        return dialog.result()

    monkeypatch.setattr(GradientSetupDialog, "exec", setup_wizard)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", open_file)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", save_file)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))
    try:
        panel._restore(workspace.fft(source, panel.cache), ())
        assert panel.link_em_image("Image")
        panel.show()
        QTest.mouseClick(panel.em_setup, Qt.LeftButton)
        choose_input_action(panel.em_setup_menu, "Prepare B0 + gradient setup…")
        wait(panel, "future")
        assert open_titles == ["Choose the saved gradient-only setup", "Choose the saved B0-only setup"] * 3
        assert save_requests == [str(combined)]
        setup = panel.em.setup
        assert setup.path == combined and setup.mode == "B0 then gradient"
        assert setup.details["input"] == identity
        channel, = setup.gradient.channels
        assert (channel.gain, channel.center_xyz_mm) == (1.25, (-3, 4, 0))
        np.testing.assert_array_equal(channel.values, gradient.channels[0].values)
        np.testing.assert_array_equal(setup.field.values, field.values)
        assert {path: workspace._file_digest(path) for path in original} == original
    finally:
        panel.allow_close = True
        panel.close()


def test_combined_b0_gaps_recompute_legacy_session_and_preserve_views_at_zero_coverage(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    source, grid, profile, _, affine = fixture_files(tmp_path, shape_xyz=(4, 5, 8), partial_fourier=True)
    with np.load(profile, allow_pickle=False) as archive:
        offset_profile = dict(archive)
    offset_profile["profile"] = offset_profile["profile"] + 3.5
    shifted = tmp_path / "shifted.npz"
    np.savez(shifted, **offset_profile)
    cross_axis = tmp_path / "Y.npz"
    z, y, _ = np.indices(offset_profile["profile"].shape) * 20 - 160
    np.savez(cross_axis, **{**offset_profile, "channel": "Y", "profile": y + 2.5 + .05 * z})
    channels = [(0, shifted, 1, (0, 0, 0)), (1, cross_axis, .85, (0, 4, 6))]
    details, gradient = prepare_gradient_setup(source.path, grid, channels)
    support = np.ones(gradient.shape_zyx, bool)
    support[..., 0] = False
    field = OffResonanceMap(
        values=np.full(support.shape, 1000.), valid_mask=support,
        geometry=ImageGeometry(affine_xyz_to_world_mm=affine, world_frame="scanner_xyz"),
        units="Hz", reference_frame_id="test", frequency_reference_id="test", source_id="synthetic",
    )
    details.update(convention=EM_CONVENTION, reference_frame_id="test", frequency_reference_id="test",
                   registration_evidence="Synthetic field with a gap across all readout lines.",
                   effective_readout_times_s=[-.0002, -.0001, 0., .0001],
                   fourier_origin_world_mm=[0., 0., 0.])
    setup = tmp_path / "combined.h5"
    save_hdf5_setup(field, details, setup, gradient=gradient)
    panel = app.FrontPanel(tmp_path / "cache")
    acquisition = workspace.fft(source, panel.cache)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))

    def run_em():
        QTest.mouseClick(panel.em_run, Qt.LeftButton)
        end = monotonic() + 15
        while panel.future is not None and monotonic() < end:
            qt.processEvents()
            sleep(.015)
        assert panel.future is None
        return panel.em.output

    try:
        panel._restore(acquisition, (workspace.View("Image"),))
        panel.link_em_image("Image")
        panel._em_setup_loaded(load_hdf5_setup(setup))
        panel._refresh()
        panel.show()
        output = run_em()
        assert output.qc["request"]["b0_gap_policy"] == B0_GAP_POLICY
        assert output.qc["request"]["acquisition_sampling"]["measured_readouts"] == 30
        assert output.qc["b0"]["validation"]["measured_readouts"] == 30
        assert output.qc["b0"]["validation"]["measured_support_source"] == source.source.metadata["support_source"]
        assert output.valid.all() and not output.masks["prior_invalid"].any()
        np.testing.assert_array_equal(output.b0_valid, support)
        assert np.isnan(output.field_hz[~support]).all()
        image = acquisition.result.non_denoised
        np.testing.assert_array_equal(output.b0_corrected[~support], image.data[~support])

        b0_path = tmp_path / "b0.h5"
        save_hdf5_setup(field, details, b0_path)
        b0_setup = load_hdf5_setup(b0_path)
        b0 = correct_em(image, em_input_identity("re", acquisition, None), b0_setup, panel.cache,
                        mask=source.source.measured_mask, support_source=source.source.metadata["support_source"])
        assert np.isnan(b0.corrected[~support]).all()
        assert np.max(np.abs(b0.corrected[support] - image.data[support])) > 1e-8
        np.testing.assert_allclose(output.b0_corrected[support], b0.corrected[support], atol=1e-12)

        grad_path = tmp_path / "gradient.h5"
        grad_details, _ = prepare_gradient_setup(source.path, grid, channels)
        save_hdf5_setup(None, grad_details, grad_path, gradient=gradient)
        staged = replace(image, data=np.where(support, b0.corrected, image.data))
        expected = correct_gradient_em(staged, em_input_identity("re", acquisition, None),
                                       load_hdf5_setup(grad_path), panel.cache,
                                       acquisition=source.source, acquisition_path=source.path)
        # Independent FFT/B0 evaluations can differ by floating-point roundoff.
        np.testing.assert_allclose(output.corrected, expected.corrected, rtol=1e-12, atol=1e-12)

        index = output.corrected.shape[0] - 1
        corrected_view = next(i for i, view in enumerate(panel.views) if view.object_name == "Corrected")
        panel._change_slice(corrected_view, index)
        panel.open_em_qc()
        qc = panel.findChild(GradientQCDialog)
        assert qc.isVisible() and qc.slider.value() == index
        assert qc.metric_selector.currentData() == "field_hz"
        assert "Hz" in qc.metric_selector.currentText()
        assert qc.metric_selector.findData("b0_missing") >= 0
        assert qc.metric_selector.findData("gz_shift") == -1
        assert any("B0 map gaps use zero off-resonance" in label.text() for label in qc.findChildren(QLabel))

        gx, gy = gradient_channels(panel.em.setup.gradient)
        plane_shape = output.corrected.shape[1:]
        x_shift = sample_gradient_shift(plane_shape, index, affine, gx)
        y_shift = sample_gradient_shift(plane_shape, index, affine, gy)
        y_mm = (affine[1, 1] * np.arange(plane_shape[0]) + affine[1, 3])[:, None]
        z_mm = affine[2, 2] * index + affine[2, 3]
        expected_y = 4 + .85 * (y_mm - 4 + 2.5 + .05 * (z_mm - 6)) - y_mm
        np.testing.assert_allclose(x_shift, np.full(plane_shape, 3.5), atol=1e-11)
        np.testing.assert_allclose(y_shift, np.broadcast_to(expected_y, plane_shape), atol=1e-11)

        def diagnostic_pixels():
            raster = qc.canvases[-1].raster
            return np.array([[raster.pixel(x, y) for x in range(raster.width())] for y in range(raster.height())])

        qc.metric_selector.setCurrentIndex(qc.metric_selector.findData("gx_shift"))
        assert "mm" in qc.metric_selector.currentText()
        gx_raster = diagnostic_pixels()
        qc.metric_selector.setCurrentIndex(qc.metric_selector.findData("gy_shift"))
        assert "mm" in qc.metric_selector.currentText()
        gy_raster = diagnostic_pixels()
        assert gx_raster.shape == gy_raster.shape == plane_shape
        assert not np.array_equal(gx_raster, gy_raster)
        qc.slider.setValue(0)
        assert not np.array_equal(diagnostic_pixels(), gy_raster)
        qc.slider.setValue(index)
        orientation = ViewOrientation(1, True)
        panel._change_orientation(lambda _: orientation)
        assert qc.orientation == orientation and qc.slider.value() == index
        np.testing.assert_array_equal(diagnostic_pixels(), orientation.apply(gy_raster))

        qc.metric_selector.setCurrentIndex(qc.metric_selector.findData("outside_fov"))
        assert "No voxels flagged on this slice" in qc.metric_status.text()
        qc.close()

        exported = tmp_path / "combined-image.h5"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(exported), ""))
        panel.pick_export_image("Corrected")
        end = monotonic() + 15
        while panel.future is not None and monotonic() < end:
            qt.processEvents()
            sleep(.015)
        assert panel.future is None
        with h5py.File(exported, "r") as file:
            record = file["dataset/image_0/redeem_em_qc"]
            np.testing.assert_array_equal(record["b0_valid"][()], support)
            assert json.loads(record["provenance"][()])["request"]["b0_gap_policy"] == B0_GAP_POLICY

        old_request = {name: value for name, value in output.qc["request"].items() if name != "b0_gap_policy"}
        legacy = replace(
            output, corrected=np.full(support.shape, complex(np.nan, np.nan)),
            valid=np.zeros_like(support), b0_corrected=b0.corrected,
            qc={**output.qc, "request": old_request, "coverage": 0,
                "coverage_by_slice": [0.] * len(support),
                "gradient": {**output.qc["gradient"], "prior_invalid_count": support.size}},
            masks={**output.masks, "prior_invalid": np.ones_like(support)},
        )
        session = tmp_path / "old.redeem"
        save_product_session(session, acquisition, (workspace.View("Corrected"),), None, None, None,
                             replace(panel.em, output=legacy))
        panel._restore(*load_product_session(session))
        assert not panel.views and panel.em_qc.isEnabled()
        assert not panel.em_image.isEnabled()
        refreshed = run_em()
        assert refreshed.reused and panel.em_image.isEnabled()
        np.testing.assert_array_equal(refreshed.corrected, output.corrected)
        assert panel.pin("Field map")

        far = tmp_path / "far.npz"
        np.savez(far, **{**offset_profile, "profile": offset_profile["profile"] + 200})
        _, gradient_far = prepare_gradient_setup(source.path, grid, [(0, far, 1, (0, 0, 0))])
        zero_path = tmp_path / "outside.h5"
        save_hdf5_setup(field, details, zero_path, gradient=gradient_far)
        panel._use_em_setup(load_hdf5_setup(zero_path))
        zero = run_em()
        assert not zero.valid.any() and zero.masks["outside_fov"].all()
        assert not zero.masks["prior_invalid"].any()
        assert not panel.em_image.isEnabled() and panel.em_qc.isEnabled()
        assert "No valid corrected voxels" in panel.status.text()
        qt.processEvents()
        assert [view.object_name for view in panel.views] == ["Corrected", "Field map"]
        assert panel.views[0].retained.pixels is refreshed.corrected
        assert panel.views[1].retained.pixels is refreshed.field_hz

        after_failure = tmp_path / "after-failure.redeem"
        save_product_session(after_failure, acquisition, panel.views, None, None, None, panel.em)
        panel._restore(*load_product_session(after_failure))
        assert [view.object_name for view in panel.views] == ["Corrected", "Field map"]
        assert not panel.em_image.isEnabled()
        np.testing.assert_array_equal(panel.views[0].retained.pixels, refreshed.corrected)
        np.testing.assert_array_equal(panel.views[1].retained.pixels, refreshed.field_hz)
        np.testing.assert_array_equal(panel.em.output.b0_corrected, zero.b0_corrected)
    finally:
        panel.allow_close = True
        panel.close()


def test_gradient_cache_stage_and_acquisition_checks(tmp_path):
    source, grid, profile, identity, affine = fixture_files(tmp_path)
    acquisition = workspace.fft(source, tmp_path / "cache")
    image = acquisition.result.non_denoised
    path = tmp_path / "gradient.h5"
    details, gradient = prepare_gradient_setup(source.path, grid, [(0, profile, 1, (0, 0, 0))])
    save_hdf5_setup(None, details, path, gradient=gradient)
    setup = load_hdf5_setup(path)
    inputs = dict(acquisition=source.source, acquisition_path=source.path)
    root = tmp_path / "cache"
    result = correct_gradient_em(image, identity, setup, root, **inputs)
    assert result.valid.all()
    np.testing.assert_allclose(result.corrected, image.data, atol=1e-12)
    assert correct_gradient_em(image, identity, setup, root, **inputs).reused

    def alternate(filename, *, gain=1, center=(0, 0, 0), profile_path=profile):
        detail, grad = prepare_gradient_setup(source.path, grid, [(0, profile_path, gain, center)])
        new = tmp_path / filename
        save_hdf5_setup(None, detail, new, gradient=grad)
        return load_hdf5_setup(new)

    changed_map = tmp_path / "different.npz"
    with np.load(profile) as record:
        data = dict(record)
    np.savez(changed_map, **{**data, "profile": data["profile"] + 1})
    for different in (alternate("gain.h5", gain=1.01), alternate("shift.h5", center=(0, 4, 0)),
                      alternate("map.h5", profile_path=changed_map)):
        assert not correct_gradient_em(image, identity, different, root, **inputs).reused
    assert not correct_gradient_em(replace(image, data=image.data * 2), identity, setup, root, **inputs).reused

    shape = gradient.shape_zyx
    field = OffResonanceMap(values=np.zeros(shape), valid_mask=np.ones(shape, bool),
                             geometry=ImageGeometry(affine_xyz_to_world_mm=affine, world_frame="scanner_xyz"),
                             units="Hz", reference_frame_id="test", frequency_reference_id="test", source_id="synthetic")
    b0_path, combined_path = tmp_path / "B0.h5", tmp_path / "B0_gradient.h5"
    b0_details = {**details, "convention": EM_CONVENTION, "reference_frame_id": "test",
                  "frequency_reference_id": "test", "registration_evidence": "Synthetic zero field",
                  "effective_readout_times_s": [-.0002, -.0001, 0., .0001],
                  "fourier_origin_world_mm": [0., 0., 0.]}
    save_hdf5_setup(field, b0_details, b0_path)
    combined_field, combined_details, gradient = combine_setup(b0_path, details, gradient)
    save_hdf5_setup(combined_field, combined_details, combined_path, gradient=gradient)
    combined = load_hdf5_setup(combined_path)
    corrected = correct_gradient_em(image, identity, combined, root, **inputs)
    assert not corrected.reused and corrected.path != result.path
    assert corrected.qc["method"] == "B0 then gradient"
    assert corrected.b0_valid.all() and corrected.valid.all()
    np.testing.assert_allclose(corrected.corrected, image.data, atol=2e-12)
    assert correct_gradient_em(image, identity, combined, root, **inputs).reused

    wrong_scan = write_mrd1(tmp_path / "different.h5", shape_xyz=(4, 4, 3))
    with pytest.raises(ValueError, match="different ISMRMRD"):
        prepare_gradient_setup(wrong_scan, grid, [(0, profile, 1, (0, 0, 0))])


def test_desktop_finufft_preserves_carrier_and_centered_fft_basis(tmp_path):
    pytest.importorskip("finufft")
    source, grid, profile, identity, affine = fixture_files(tmp_path, shape_xyz=(18, 14, 10))
    cache = tmp_path / "work"
    image = workspace.fft(source, cache).result.non_denoised
    gain = 1.03
    details, gradient = prepare_gradient_setup(source.path, grid, [(0, profile, gain, (0, 0, 0))])
    path = tmp_path / "gradient.h5"
    save_hdf5_setup(None, details, path, gradient=gradient)
    result = correct_gradient_em(image, identity, load_hdf5_setup(path), cache, acquisition=source.source,
                                 acquisition_path=source.path)
    assert result.qc["gradient"]["fourier"]["backend"] == "finufft"
    read = gradient.modes_cpm_zyx[-1]
    native_m = (np.arange(len(read)) - len(read) // 2) * affine[0, 0] / 1000
    coefficients = centered_transform(image.data, (-1,))
    actual_phase = np.exp(2j * np.pi * np.outer(gain * native_m, read))
    carrier_at_output = np.exp(-2j * np.pi * read[len(read) // 2] * native_m)
    literal = (np.einsum("ij,zyj->zyi", actual_phase, coefficients)
               * gain * carrier_at_output / np.sqrt(len(read)))
    np.testing.assert_allclose(result.corrected[result.valid], literal[result.valid], atol=1e-10, rtol=1e-10)


def test_gradient_prepare_reads_embedded_signed_modes_and_shift(tmp_path):
    _, _, profile, _, _ = fixture_files(tmp_path)
    scanned = tmp_path / "input.mat"
    save_source(scanned, fully_sampled=True)
    target = tmp_path / "converted"
    convert_marge(scanned, target, "stir")
    converted = target / "scan.h5"
    maps = [(0, profile, 1, (0, 0, 0))]
    with pytest.raises(ValueError, match="MaRGE conversion receipt"):
        prepare_gradient_setup(converted, target / "conversion.json", maps)
    details, gradient = prepare_gradient_setup(converted, None, maps)
    assert gradient.image_fourier_basis == "centered_fft"
    assert gradient.scanner_axes_zyx == (0, 1, 2)
    assert gradient.shift_xyz_mm.tolist() == [20, 0, 0]
    assert np.diff(gradient.modes_cpm_zyx[1]).max() < 0
    assert details["gradient_declaration_sha256"] is None

    acquisition = workspace.fft(workspace.open_mrd1(converted), tmp_path / "cache")
    image = acquisition.result.non_denoised
    portable = tmp_path / "reconstructed.h5"
    export_image(portable, image.data, stage="RE", units=image.units, geometry=image.geometry,
                 metadata=image.metadata, acquisition=acquisition)
    portable_details, portable_grid = prepare_gradient_setup(portable, None, maps)
    assert portable_details["input"] == details["input"]
    np.testing.assert_array_equal(portable_grid.shift_xyz_mm, gradient.shift_xyz_mm)


def test_rare_gradient_uses_verified_phase_ramp_instead_of_stored_shift(tmp_path):
    _, _, profile, _, _ = fixture_files(tmp_path)
    scanned = tmp_path / "input.mat"
    save_rare(scanned, "RarePyPulseq", "data_full", "bw_MHz", 1,
              shift=(2, -3, 4), stored_shift=(0, 0, 0), scanner_axes=(1, 2, 0))
    target = tmp_path / "converted"
    convert_marge(scanned, target, "rare")
    declaration = json.loads((target / "conversion.json").read_text())
    assert declaration["stored_fov_shift_mm"] == [0, 0, 0]
    scan = target / "scan.h5"
    details, gradient = prepare_gradient_setup(scan, None, [(0, profile, 1, (0, 0, 0))])
    assert gradient.scanner_axes_zyx == (0, 2, 1)
    np.testing.assert_allclose(gradient.shift_xyz_mm, [2, -3, 4], atol=1e-12)

    cache = tmp_path / "cache"
    acquisition = workspace.fft(workspace.open_mrd1(scan), cache)
    readouts = acquisition.source
    assert readouts.measured_mask[0, 0] and not readouts.data[0, 0].any()
    setup = tmp_path / "gradient.h5"
    save_hdf5_setup(None, details, setup, gradient=gradient)
    image = acquisition.result.non_denoised
    result = correct_gradient_em(image, details["input"], load_hdf5_setup(setup), cache,
                                 acquisition=readouts, acquisition_path=scan)
    assert result.qc["request"]["acquisition_sampling"] == {
        "fully_sampled": False, "measured_readouts": 24, "total_readouts": 36,
        "source": "mrd_acquisition_records",
    }
    assert result.valid.all()
    np.testing.assert_allclose(result.corrected, image.data, rtol=1e-12, atol=1e-12)
