"""FoV predictions use registered maps and native signed Cartesian geometry."""

from dataclasses import replace
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRect, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox, QSpinBox

from redeem import ImageGeometry
from redeem.em import EM_CONVENTION, OffResonanceMap
from redeem_desktop import app, fov_boundaries, workspace
from redeem_desktop.em_hdf5 import combine_setup, load_hdf5_setup, save_hdf5_setup
from redeem_desktop.fov_boundaries import _box, predict_fov_boundaries
from redeem_desktop.fov_dialog import BoundaryCanvas, BoundaryDialog, _contours
from redeem_desktop.gradient_setup import prepare_gradient_setup
from test_desktop import choose_input_action
from test_gradient_desktop import fixture_files


def setups(tmp_path):
    source, grid, profile, _, affine = fixture_files(tmp_path)
    details, gradient = prepare_gradient_setup(source.path, grid, [(0, profile, 1.2, (0, 0, 0))])
    b0_details = {
        **details, "convention": EM_CONVENTION, "reference_frame_id": "test",
        "frequency_reference_id": "test", "registration_evidence": "Synthetic constant field.",
        "effective_readout_times_s": [-.0002, -.0001, 0., .0001],
        "fourier_origin_world_mm": [0., 0., 0.],
    }
    # Cover the readout edges but remove support above scanner Y = 40 mm.
    field_affine = np.diag([20., 20., 20., 1.])
    field_affine[:3, 3] = -160
    valid = np.ones((17, 17, 17), dtype=bool)
    valid[:, 11:] = False
    values = np.full(valid.shape, 1000.)
    values[0, 0, 0] = -2500.  # Supported peak beyond the plotted cuts.
    values[~valid] = 1e9
    field = OffResonanceMap(
        values=values, valid_mask=valid,
        geometry=ImageGeometry(affine_xyz_to_world_mm=field_affine, world_frame=details["world_frame"]),
        units="Hz", reference_frame_id="test", frequency_reference_id="test", source_id="synthetic",
    )
    b0_path = tmp_path / "B0.h5"
    save_hdf5_setup(field, b0_details, b0_path)
    field, combined_details, gradient = combine_setup(b0_path, details, gradient)
    path = tmp_path / "combined.h5"
    save_hdf5_setup(field, combined_details, path, gradient=gradient)
    return source, path, b0_path, affine


def test_signed_box_and_physical_boundary_curves(tmp_path):
    _, path, b0_path, _ = setups(tmp_path)
    setup = load_hdf5_setup(path)
    plot = predict_fov_boundaries(setup)
    assert plot.models == ("b0", "gradient", "combined")
    assert (plot.readout, plot.pe1, plot.pe2) == ("+X", "+Y", "+Z")
    np.testing.assert_allclose(plot.nominal_bounds_xyz_mm, [[-80, 80], [-60, 60], [-40, 40]])
    assert [plane.cut_axis for plane in plot.planes] == [0, 1, 2]
    assert [plane.slice_number for plane in plot.planes] == [3, 3, 2]
    assert plot.b0_shift_limit_mm == pytest.approx(40)
    assert plot.b0_shift_default_limit_mm == pytest.approx(16)
    for cut in plot.planes:
        assert cut.b0_shift_mm.shape == cut.regions.shape
        supported = np.isfinite(cut.margins_mm["b0"])
        np.testing.assert_array_equal(np.isfinite(cut.b0_shift_mm), supported)
        np.testing.assert_allclose(cut.b0_shift_mm[supported], 16., atol=1e-12)
    plane = plot.planes[1]  # Y center; the horizontal coordinate is scanner Z.
    assert plane.position_mm == 0 and plane.y_axis == 0
    at_z = np.argmin(abs(plane.x_mm))
    x = plane.y_mm
    for model, q in (("gradient", 1.2*x), ("b0", x+16), ("combined", 1.2*x+16)):
        expected = np.minimum(80 - abs(q), 40)
        np.testing.assert_allclose(plane.margins_mm[model][:, at_z], expected, atol=1e-12)
        assert _contours(plane.margins_mm[model])
    assert set(np.unique(plane.regions)) >= {0, 1, 2}
    z_plane = plot.planes[2]
    assert tuple(z_plane.margins_mm) == plot.models
    missing = np.isnan(z_plane.margins_mm["b0"])
    assert missing.any() and (~missing).any()
    assert (z_plane.regions[missing] == 3).all()
    assert np.isnan(z_plane.margins_mm["combined"][missing]).all()
    moved = predict_fov_boundaries(setup, slice_numbers_xyz=(1, 3, 3), previous=plot)
    assert moved.slice_numbers_xyz == (1, 3, 3)
    assert moved.planes[1] is plane
    assert moved.b0_shift_limit_mm == plot.b0_shift_limit_mm
    assert moved.b0_shift_default_limit_mm == plot.b0_shift_default_limit_mm
    np.testing.assert_allclose([p.position_mm for p in moved.planes], [-80, 0, 80/3])
    gradient_only = predict_fov_boundaries(replace(setup, field=None))
    assert gradient_only.b0_shift_limit_mm is None
    assert gradient_only.b0_shift_default_limit_mm is None
    assert all(cut.b0_shift_mm is None for cut in gradient_only.planes)
    query = np.array([[-80, 0, 0], [80, 0, 0]])
    margin, inside = _box(query, np.array([160, 120, 80]), np.array([-1, 1, 1]), np.ones(2, bool))
    np.testing.assert_array_equal(margin, [0, 0])
    np.testing.assert_array_equal(inside, [False, True])

    b0 = load_hdf5_setup(b0_path)
    b0.details["affine_xyz_to_world_mm"][0][0] *= -1
    b0.details["affine_xyz_to_world_mm"][0][3] *= -1
    readout_reversed = predict_fov_boundaries(b0, plot.shape_zyx)
    assert readout_reversed.readout == "−X"
    assert readout_reversed.models == ("b0",)
    assert readout_reversed.b0_shift_limit_mm == pytest.approx(plot.b0_shift_limit_mm)
    assert readout_reversed.b0_shift_default_limit_mm == pytest.approx(plot.b0_shift_default_limit_mm)
    for cut in readout_reversed.planes:
        values = cut.b0_shift_mm[np.isfinite(cut.b0_shift_mm)]
        np.testing.assert_allclose(values, -16., atol=1e-12)
    np.testing.assert_allclose(readout_reversed.nominal_bounds_xyz_mm, plot.nominal_bounds_xyz_mm)
    reversed_plane = readout_reversed.planes[1]
    np.testing.assert_allclose(reversed_plane.margins_mm["b0"][:, at_z],
                               np.minimum(80 - abs(reversed_plane.y_mm - 16), 40), atol=1e-12)

    origin = np.array([7., -11., 4.])
    for axis, shift in enumerate(origin):
        b0.details["affine_xyz_to_world_mm"][axis][3] += shift
    b0.details["fourier_origin_world_mm"] = origin.tolist()
    shifted = predict_fov_boundaries(b0, plot.shape_zyx)
    np.testing.assert_allclose(shifted.nominal_bounds_xyz_mm, plot.nominal_bounds_xyz_mm + origin[:, None])
    zero_field = replace(b0.field, values=np.zeros_like(b0.field.values))
    zero = predict_fov_boundaries(replace(b0, field=zero_field), plot.shape_zyx)
    assert zero.b0_shift_limit_mm == zero.b0_shift_default_limit_mm == 0
    np.testing.assert_array_equal(zero.planes[1].b0_shift_mm, 0)
    sparse_values = np.zeros_like(zero_field.values)
    sparse_values[0, 0, 0] = -2500.
    sparse_field = replace(zero_field, values=sparse_values)
    sparse = predict_fov_boundaries(replace(b0, field=sparse_field), plot.shape_zyx)
    assert sparse.b0_shift_limit_mm == sparse.b0_shift_default_limit_mm == pytest.approx(40)


def test_plot_shows_signed_native_encoding_directions(tmp_path):
    qt = QApplication.instance() or QApplication([])
    _, path, b0_path, affine = setups(tmp_path)
    combined = load_hdf5_setup(path)
    b0_only = load_hdf5_setup(b0_path)
    # Map native readout, phase and partition onto lab −Z, +X and −Y.
    orientation = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    rotated_affine = affine.copy()
    rotated_affine[:3] = orientation @ affine[:3]
    gradient = replace(
        combined.gradient, scanner_axes_zyx=(1, 0, 2),
        modes_cpm_zyx=tuple(sign * modes for sign, modes in zip(
            (-1, 1, -1), combined.gradient.modes_cpm_zyx, strict=True)),
    )
    combined = replace(
        combined, gradient=gradient,
        details={**combined.details, "affine_xyz_to_world_mm": rotated_affine.tolist()},
    )
    b0_only = replace(
        b0_only, details={**b0_only.details, "affine_xyz_to_world_mm": rotated_affine.tolist()},
    )

    for setup in (combined, replace(combined, field=None), b0_only):
        plot = predict_fov_boundaries(setup, gradient.shape_zyx)
        assert (plot.readout, plot.pe1, plot.pe2) == ("−Z", "+X", "−Y")
        canvas = BoundaryCanvas(plot)
        try:
            painter = Mock()
            canvas.draw_plot(painter)
            subtitle = "Native acquisition · RO −Z · PE1 +X · PE2 −Y"
            if setup.field is not None:
                subtitle += " · B0 map from Saved setup grid"
            assert subtitle in [call.args[-1] for call in painter.drawText.call_args_list]
        finally:
            canvas.close()
            qt.processEvents()


def test_original_spds_recovers_boundary_beyond_saved_setup_grid(tmp_path):
    source, grid, profile, _, affine = fixture_files(tmp_path)
    details, gradient = prepare_gradient_setup(source.path, grid, [(0, profile, 1.2, (0, 0, 0))])
    digest = "1" * 64
    details.update(
        convention=EM_CONVENTION, reference_frame_id="test",
        frequency_reference_id=f"spds_as_supplied_{digest}",
        registration_evidence="Synthetic constant field.",
        effective_readout_times_s=[-.0002, -.0001, 0., .0001],
        fourier_origin_world_mm=[0., 0., 0.],
        exploratory={"source_spds": {"name": "spds.mat", "sha256": digest}},
    )

    def field_at(affine, coverage):
        return OffResonanceMap(
            values=np.where(coverage, 1000., np.nan), valid_mask=coverage,
            geometry=ImageGeometry(affine_xyz_to_world_mm=affine, world_frame=details["world_frame"]),
            units="Hz", reference_frame_id=details["reference_frame_id"],
            frequency_reference_id=details["frequency_reference_id"], source_id=digest,
        )

    aligned = field_at(affine, np.ones(gradient.shape_zyx, dtype=bool))
    native_affine = np.diag([20., 20., 20., 1.])
    native_affine[:3, 3] = -120
    support = np.ones((13, 13, 13), dtype=bool)
    support[7, 6, 7] = False  # Scanner X=20, Y=0, Z=20 mm.
    native = field_at(native_affine, support)
    old_path, b0_path, combined_path = (tmp_path / filename for filename in
                                        ("old.h5", "B0_setup.h5", "B0_gradient_setup.h5"))
    save_hdf5_setup(aligned, details, old_path)
    save_hdf5_setup(aligned, details, b0_path, native_spds=native)
    old_setup, b0_setup = load_hdf5_setup(old_path), load_hdf5_setup(b0_path)
    assert old_setup.native_spds is None
    np.testing.assert_array_equal(b0_setup.field.values, old_setup.field.values)
    np.testing.assert_array_equal(b0_setup.native_spds.valid_mask, support)
    np.testing.assert_array_equal(b0_setup.native_spds.geometry.affine_xyz_to_world_mm, native_affine)

    old_plot = predict_fov_boundaries(old_setup, gradient.shape_zyx)
    b0_plot = predict_fov_boundaries(b0_setup, gradient.shape_zyx)
    field, combined_details, gradient, native = combine_setup(
        b0_path, details, gradient, include_native=True,
    )
    save_hdf5_setup(field, combined_details, combined_path, gradient=gradient, native_spds=native)
    combined_plot = predict_fov_boundaries(load_hdf5_setup(combined_path))
    assert old_plot.b0_source == "Saved setup grid"
    assert b0_plot.b0_source == combined_plot.b0_source == "Original SPDS grid"

    saved_plane, b0_plane, combined_plane = (plot.planes[1] for plot in (old_plot, b0_plot, combined_plot))
    assert b0_plane.position_mm == 0 and (b0_plane.y_axis, b0_plane.x_axis) == (0, 2)
    at_zero_z = np.argmin(abs(b0_plane.x_mm))
    on_left_edge = np.argmin(abs(b0_plane.y_mm + 96))
    assert b0_plane.y_mm[on_left_edge] < affine[0, 3]
    assert np.isnan(saved_plane.margins_mm["b0"][on_left_edge, at_zero_z])
    assert tuple(saved_plane.margins_mm) == tuple(b0_plane.margins_mm) == ("b0",)
    assert saved_plane.regions[on_left_edge, at_zero_z] == 3
    assert np.isnan(saved_plane.b0_shift_mm[on_left_edge, at_zero_z])
    assert b0_plane.b0_shift_mm[on_left_edge, at_zero_z] == pytest.approx(16.)
    assert b0_plane.margins_mm["b0"][on_left_edge, at_zero_z] == pytest.approx(0, abs=1e-12)
    assert b0_plane.margins_mm["b0"][on_left_edge - 1, at_zero_z] < 0
    assert b0_plane.margins_mm["b0"][on_left_edge + 1, at_zero_z] > 0

    np.testing.assert_allclose(combined_plane.margins_mm["b0"], b0_plane.margins_mm["b0"])
    np.testing.assert_allclose(combined_plane.margins_mm["combined"][:, at_zero_z],
                               np.minimum(80 - abs(1.2 * combined_plane.y_mm + 16), 40),
                               atol=1e-12)
    at_gap = np.argmin(abs(combined_plane.y_mm - 20)), np.argmin(abs(combined_plane.x_mm - 20))
    assert np.isfinite(saved_plane.margins_mm["b0"][at_gap])
    assert np.isnan(combined_plane.margins_mm["b0"][at_gap])
    assert np.isnan(combined_plane.b0_shift_mm[at_gap])
    assert np.isnan(combined_plane.margins_mm["combined"][at_gap])
    assert np.isfinite(combined_plane.margins_mm["gradient"][at_gap])
    assert combined_plane.regions[at_gap] == 3


def test_coverage_legend_names_loss_and_gain_for_each_comparison(tmp_path):
    qt = QApplication.instance() or QApplication([])
    _, path, b0_path, _ = setups(tmp_path)
    setup = load_hdf5_setup(path)
    combined = predict_fov_boundaries(setup)
    b0_only = predict_fov_boundaries(load_hdf5_setup(b0_path), combined.shape_zyx)
    gradient_only = predict_fov_boundaries(replace(setup, field=None))
    canvas = BoundaryCanvas(combined)
    try:
        for plot, effect in ((combined, "B0"), (b0_only, "B0"), (gradient_only, "gradients")):
            canvas.set_plot(plot)
            painter = Mock()
            canvas._draw_legend(painter)
            labels = [call.args[-1] for call in painter.drawText.call_args_list]
            assert labels[-3:] == [
                f"FoV coverage lost due to {effect}",
                f"FoV coverage gained due to {effect}",
                "Comparison unavailable",
            ]
    finally:
        canvas.close()
        qt.processEvents()


def test_plot_from_em_setup_can_export_without_anatomy(tmp_path, monkeypatch):
    source, setup_path, _, _ = setups(tmp_path)
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "cache")
    panel._restore(workspace.fft(source, panel.cache), ())
    panel.link_em_image("Image")
    panel._em_setup_loaded(load_hdf5_setup(setup_path))
    panel._refresh()
    png = tmp_path / "boundaries.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(png), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))

    entered, release = Event(), Event()
    requested = []

    prepare_prediction = fov_boundaries.prepare_fov_prediction

    def prepare(setup, shape=None):
        predict = prepare_prediction(setup, shape)

        def track(slices=None, *, previous=None):
            if slices is not None:
                requested.append(slices)
            if slices == (2, 3, 1):
                entered.set()
                assert release.wait(8)
            return predict(slices, previous=previous)

        return track

    monkeypatch.setattr(fov_boundaries, "prepare_fov_prediction", prepare)

    def wait_until(condition):
        end = monotonic() + 15
        while not condition() and monotonic() < end:
            qt.processEvents()
            sleep(.015)
        assert condition()

    try:
        panel.show()
        QTest.mouseClick(panel.em_setup, Qt.LeftButton)
        choose_input_action(panel.em_setup_menu, "Plot FoV boundaries…")
        wait_until(lambda: panel.future is None)
        dialog = panel.findChild(BoundaryDialog)
        assert dialog.isVisible() and dialog.mask is None and not dialog.overlay.isChecked()
        assert dialog.windowFlags() & Qt.WindowMaximizeButtonHint
        available = dialog.screen().availableGeometry()
        assert dialog.height() <= min(780, available.height() - 64)
        max_width = min(960, available.width() - 48)
        assert dialog.width() <= max_width
        dialog.load_spds.show()
        qt.processEvents()
        assert dialog.width() <= max_width
        dialog.load_spds.hide()
        qt.processEvents()
        assert dialog.canvas._visible_curves()[-1] == "b0"
        dialog.curve_filter.setCurrentIndex(dialog.curve_filter.findData("b0"))
        assert dialog.canvas._visible_curves() == ("b0",)
        assert dialog.nominal_fov.text() == "Nominal FoV" and not dialog.nominal_fov.isChecked()
        assert not dialog.canvas.show_nominal_fov
        assert dialog.b0_shift.isVisible() and not dialog.b0_shift.isChecked()
        assert not dialog.canvas.show_b0_shift and not dialog.b0_range_control.isVisible()
        assert panel.em.output is None
        canvas = dialog.canvas
        assert canvas.accessibleName() == "Linked lab X, Y and Z FoV cuts"
        assert canvas.plot.slice_numbers_xyz == canvas.slice_numbers_xyz == (3, 3, 2)
        y_cut = canvas.plot.planes[1]
        grid = canvas._grid_rect(1)
        transform = canvas._plot_transform()

        def cursor(scanner_x, scanner_z):
            x0, x1 = y_cut.x_mm[[0, -1]]
            y0, y1 = y_cut.y_mm[[0, -1]]
            return transform.map(QPointF(
                grid.left() + grid.width() * (scanner_z - x0) / (x1 - x0),
                grid.bottom() - grid.height() * (scanner_x - y0) / (y1 - y0),
            )).toPoint()

        QTest.mousePress(canvas, Qt.LeftButton, pos=cursor(-40, -80/3))
        wait_until(entered.is_set)
        assert canvas.slice_numbers_xyz == (2, 3, 1)
        QTest.mouseMove(canvas, cursor(0, 80/3))
        assert canvas.slice_numbers_xyz == (3, 3, 3)
        QTest.mouseMove(canvas, cursor(40, 80/3))
        QTest.mouseRelease(canvas, Qt.LeftButton, pos=cursor(40, 80/3))
        assert canvas.slice_numbers_xyz == (4, 3, 3)
        assert canvas.plot.slice_numbers_xyz == (3, 3, 2)
        release.set()
        wait_until(lambda: canvas.plot.slice_numbers_xyz == (4, 3, 3))
        assert requested == [(2, 3, 1), (4, 3, 3)]
        assert canvas.plot.planes[1] is y_cut

        dialog._save()
        assert png.read_bytes()[:8] == bytes((137, 80, 78, 71, 13, 10, 26, 10))
        base_png = QImage(str(png))
        nominal = canvas._nominal_rect(y_cut, grid)
        edge = QRect(round(2 * nominal.center().x()) - 12, round(2 * nominal.bottom()) - 4, 25, 9)
        dialog.nominal_fov.setChecked(True)
        assert canvas.show_nominal_fov and canvas._visible_curves() == ("b0",)
        dialog._save()
        assert QImage(str(png)).copy(edge) != base_png.copy(edge)
        dialog.nominal_fov.setChecked(False)
        assert not canvas.show_nominal_fov
        dialog._save()
        assert QImage(str(png)) == base_png

        dialog.curve_filter.setCurrentIndex(dialog.curve_filter.findData("gradient"))
        dialog.b0_shift.setChecked(True)
        assert canvas.show_b0_shift and canvas._visible_curves() == ("gradient", "b0")
        assert dialog.nominal_fov.isChecked() and not dialog.nominal_fov.isEnabled()
        assert dialog.b0_range_slider.isVisible() and dialog.b0_range_auto.isVisible()
        assert canvas.b0_color_limit_mm == pytest.approx(16.)
        dialog._save()
        shift_png = QImage(str(png))

        def sampled_pixel(image, cut_index, x_mm, y_mm):
            cut = canvas.plot.planes[cut_index]
            point = canvas._data_point(cut, canvas._grid_rect(cut_index), x_mm, y_mm)
            return image.pixelColor((2 * point).toPoint())

        def color_scale_labels():
            painter = Mock()
            canvas._draw_b0_scale(painter)
            return {call.args[-1] for call in painter.drawText.call_args_list}

        assert {"≤ −16", "0", "≥ +16"} <= color_scale_labels()
        # The same positive displacement has one color across all three cuts.
        fill = [sampled_pixel(shift_png, cut, -15, -20) for cut in range(3)]
        assert fill[0] == fill[1] == fill[2]
        assert fill[0].getRgb()[:3] == (214, 96, 77)
        gap = sampled_pixel(shift_png, 0, -15, 50)
        assert gap.getRgb()[:3] == (151, 163, 174)
        assert sampled_pixel(base_png, 1, -15, -20) != fill[1]
        b0_edge = sampled_pixel(shift_png, 1, 0, -96)
        assert b0_edge.green() > b0_edge.red()
        assert sampled_pixel(shift_png, 1, 0, -80) != fill[1]

        slider = dialog.b0_range_slider
        slider.setValue(slider.minimum())
        assert canvas.b0_color_limit_mm == pytest.approx(.8)
        slider.setValue(slider.maximum())
        assert canvas.b0_color_limit_mm == pytest.approx(40.)
        assert {"−40", "0", "+40"} <= color_scale_labels()
        dialog._save()
        manual_png = QImage(str(png))
        manual_fill = [sampled_pixel(manual_png, cut, -15, -20) for cut in range(3)]
        assert manual_fill[0] == manual_fill[1] == manual_fill[2]
        assert manual_fill[0].green() > fill[0].green()
        assert sampled_pixel(manual_png, 1, 0, -96) == b0_edge

        def choose_first_slices(chooser):
            spins = chooser.findChildren(QSpinBox)
            assert [spin.accessibleName() for spin in spins] == ["Lab X slice", "Lab Y slice", "Lab Z slice"]
            assert [spin.maximum() for spin in spins] == [4, 5, 3]
            assert [spin.value() for spin in spins] == [4, 3, 3]
            for spin in spins:
                spin.setValue(1)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QDialog, "exec", choose_first_slices)
        dialog._choose_slices()
        wait_until(lambda: canvas.plot.slice_numbers_xyz == (1, 1, 1))
        assert canvas.show_b0_shift and canvas.b0_color_limit_mm == pytest.approx(40.)
        dialog.b0_shift.setChecked(False)
        assert not canvas.show_b0_shift and not dialog.b0_range_control.isVisible()
        assert dialog.nominal_fov.isEnabled() and not dialog.nominal_fov.isChecked()
        dialog.nominal_fov.setChecked(True)
        dialog.b0_shift.setChecked(True)
        assert canvas.b0_color_limit_mm == pytest.approx(40.)
        dialog.b0_range_auto.click()
        assert canvas.b0_color_limit_mm == pytest.approx(16.)
        dialog.b0_shift.setChecked(False)
        assert dialog.nominal_fov.isChecked() and canvas.show_nominal_fov
        dialog.nominal_fov.setChecked(False)
        plot = dialog.canvas.plot
        outline = tmp_path / "outline.npz"
        mask = np.zeros(plot.shape_zyx, bool)
        mask[:, 1:-1, 1:-1] = True
        np.savez(outline, mask_zyx=mask, affine_xyz_to_world_mm=plot.affine, world_frame=plot.frame)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(outline), ""))
        dialog._load_outline()
        assert dialog.overlay.isChecked() and any(dialog.canvas.outline)
        dialog.overlay.setChecked(False)
        assert not dialog.canvas.show_outline
        gradient_only = predict_fov_boundaries(replace(panel.em.setup, field=None))
        fallback = BoundaryDialog(panel, gradient_only, lambda _: None)
        assert fallback.b0_shift.isHidden()
        fallback.close()
        dialog.close()
    finally:
        release.set()
        panel.allow_close = True
        panel.close()



def test_fov_window_inspects_exact_click_and_keeps_linked_slices(tmp_path):
    _, setup_path, _, _ = setups(tmp_path)
    setup = load_hdf5_setup(setup_path)
    plot = predict_fov_boundaries(setup)
    qt = QApplication.instance() or QApplication([])
    linked_requests = []
    dialog = BoundaryDialog(None, plot, linked_requests.append)
    dialog.show()
    qt.processEvents()
    try:
        canvas = dialog.canvas

        def click(axis, horizontal_mm, vertical_mm):
            point = canvas._data_point(canvas.plot.planes[axis], canvas._grid_rect(axis),
                                       horizontal_mm, vertical_mm)
            screen_point = canvas._plot_transform().map(point).toPoint()
            QTest.mouseClick(canvas, Qt.LeftButton, pos=screen_point)
            qt.processEvents()

        assert dialog.point_summary.text() == "Inside the encoded FoV"
        transform = canvas._plot_transform()
        click(1, 7.1, 57.5)
        exact = canvas.inspected_xyz_mm
        assert exact == pytest.approx((57.5, 0., 7.1), abs=1.5)
        assert canvas.slice_numbers_xyz == (4, 3, 2)
        assert linked_requests == [(4, 3, 2)]
        assert canvas._plot_transform() == transform
        assert dialog.point_summary.text() == "B0 and gradients together limit coverage"
        assert "B0 + gradients  Outside" in dialog.point_models.text()
        assert "B0 only  Inside" in dialog.point_models.text()
        assert "Gradients only  Inside" in dialog.point_models.text()
        assert "B0 shift +16.00 mm along Lab X" in dialog.point_details.text()

        click(1, 7.1, 60.5)
        assert canvas.inspected_xyz_mm[0] > exact[0]
        assert linked_requests == [(4, 3, 2)]
        point_label = dialog.point_coordinates.text()
        dialog.b0_shift.setChecked(True)
        assert dialog.point_coordinates.text() == point_label
        assert canvas.inspected_xyz_mm != canvas._slice_position(plot, (4, 3, 2))
        dialog.update_slices((4, 3, 2))
        assert canvas.inspected_xyz_mm == (40., 0., 0.)
        assert dialog.point_summary.text() == "Inside the encoded FoV"

        dialog.update_slices((4, 3, 3))
        assert canvas.plot.planes[2].slice_number == 2
        click(2, 55., 10.)
        assert canvas.slice_numbers_xyz[2] == 2
        exact = canvas.inspected_xyz_mm
        assert exact == pytest.approx((10., 55., 0.), abs=1.5)
        assert dialog.point_summary.text() == "Coverage unknown"
        assert "B0 only  Unknown" in dialog.point_models.text()
        assert "Gradients only  Inside" in dialog.point_models.text()
        assert "B0 map unavailable" in dialog.point_details.text()

        gradient_only = predict_fov_boundaries(replace(setup, field=None))
        dialog.set_plot(gradient_only)
        assert canvas.inspected_xyz_mm == exact
        assert "B0 only  Not configured" in dialog.point_models.text()
        assert "B0 + gradients  Not configured" in dialog.point_models.text()
        assert "B0 map unavailable" not in dialog.point_details.text()
    finally:
        dialog.close()
