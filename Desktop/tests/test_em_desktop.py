"""Desktop EM uses explicit preparation, stored support, and the reviewed numerical study."""
import json
from pathlib import Path
from time import monotonic, sleep

import ismrmrd
import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox, QPushButton, QSlider

from redeem import DenoisingPair, ImageVolume
from redeem.em import EM_CONVENTION
from redeem_desktop import app, denoising, em, workspace
from redeem_desktop.em_dialog import EMQCDialog
from redeem_desktop.em_hdf5 import HDF5_SETUP_FILTER, load_hdf5_setup, package_prepared_setup
from redeem_desktop.image_source import image_choices, open_image
from redeem_desktop.product_session import (
    SNR_CORRECTION_AMPLITUDE, load_product_session, save_product_session,
)

from redeem_desktop.viewer_display import ViewOrientation

from test_denoising_desktop import write_image
from test_desktop import choose_input_action, write_mrd1


def setup_files(folder, source, shape, *, offset_hz=0, valid=None, field_affine=None):
    affine = np.diag([2., 3., 4., 1.])
    field = folder / 'map.npz'
    np.savez_compressed(field, offset_hz=np.full(shape, offset_hz, dtype=float),
                        valid_mask=np.ones(shape, dtype=bool) if valid is None else valid,
                        affine_xyz_to_world_mm=affine if field_affine is None else field_affine,
                        world_frame='scanner_xyz', reference_frame_id='phantom frame', frequency_reference_id='carrier')
    details = folder / 'acq.json'
    detail = {
        'schema': 1, 'convention': EM_CONVENTION, 'input': source,
        'affine_xyz_to_world_mm': affine.tolist(), 'world_frame': 'scanner_xyz',
        'reference_frame_id': 'phantom frame', 'frequency_reference_id': 'carrier',
        'registration_evidence': 'Synthetic test on declared scanner grid',
        'effective_readout_times_s': ((np.arange(shape[-1]) - shape[-1] // 2) * 1e-4).tolist(),
        'fourier_origin_world_mm': (affine @ np.r_[np.asarray(shape[::-1]) // 2, 1])[:3].tolist(),
        'intensity_domain': 'signal', 'correction_state': 'uncorrected',
    }
    details.write_text(json.dumps(detail), encoding='utf-8')
    return field, details


def test_em_known_shift_preserves_validity_and_reuses(tmp_path):
    shape = (3, 9, 12)
    pixels = np.random.default_rng(14).normal(size=shape) + 1j * np.arange(12)
    path = write_image(tmp_path / 'image.h5', pixels)
    source = open_image(path, image_choices(path)[0])
    identity = em.em_input_identity(source, None, None)
    valid = np.ones(shape, dtype=bool)
    valid[1, :, 0] = False
    setup = em.load_setup(*setup_files(tmp_path, identity, shape, offset_hz=1/(shape[-1]*1e-4), valid=valid))
    result = em.correct_em(source.image, identity, setup, tmp_path / 'work')
    np.testing.assert_allclose(result.corrected[valid], np.roll(pixels, -1, axis=-1)[valid], atol=1e-12)
    assert result.qc['max_displacement_mm'] == pytest.approx(2)
    assert result.qc['coverage'] == pytest.approx(valid.mean())
    assert np.isnan(result.corrected[~valid]).all()
    assert em.correct_em(source.image, identity, setup, tmp_path / 'work').reused
    with pytest.raises(ValueError, match='different MRD'):
        em.prepare_input(source.image, {**identity, 'index': 1}, setup)
    with pytest.raises(ValueError, match='normalization Off'):
        em.prepare_input(ImageVolume(data=pixels, units='SNR'), identity, setup)

    views = (workspace.View('EM input', 0), workspace.View('Corrected', 1, linked=False))
    session = tmp_path / 'phantom.redeem'
    save_product_session(session, None, views, None, None, None, em.EMState(source, setup, result))
    path.unlink()
    restored = load_product_session(session)
    assert restored[1] == views and restored[-1].source.name == 'image.h5'
    np.testing.assert_array_equal(restored[-1].output.corrected, result.corrected)
    assert restored[-1].output.qc == result.qc


def test_em_interpolation_keeps_missing_planes(tmp_path):
    shape = (3, 9, 12)
    identity = {'sha256': 'source', 'dataset': 'dataset'}
    pixels = np.arange(np.prod(shape)).reshape(shape).astype(np.complex128)
    valid = np.ones(shape, dtype=bool)
    valid[1] = False
    affine = np.diag([2.1, 3.1, 4., 1.])
    setup = em.load_setup(*setup_files(tmp_path, identity, shape, valid=valid, field_affine=affine))
    result = em.correct_em(ImageVolume(data=pixels), identity, setup, tmp_path / 'work')
    np.testing.assert_array_equal(result.valid, valid)
    np.testing.assert_allclose(result.corrected[valid], pixels[valid], atol=1e-12)


def test_native_em_flow_and_viewer_drop_target(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    original_style = qt.styleSheet()
    qt.setStyleSheet(app.STYLE)
    panel = app.FrontPanel(tmp_path / 'work')
    panel.show()
    qt.processEvents()
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: pytest.fail(args[-1]))

    def wait():
        end = monotonic() + 20
        while panel.future is not None and monotonic() < end:
            qt.processEvents()
            sleep(.02)
        assert panel.future is None

    def drop(target, name):
        mime = QMimeData()
        mime.setData(app.MIME_TYPE, name.encode('ascii'))
        pos = target.rect().center()
        enter = QDragEnterEvent(pos, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        qt.sendEvent(target, enter)
        assert enter.isAccepted()
        event = QDropEvent(QPointF(pos), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        qt.sendEvent(target, event)
        assert event.isAccepted()

    def input_choices():
        QTest.mouseClick(panel.em_input, Qt.LeftButton)
        menu = panel.em_input_menu
        assert menu.isVisible()
        return {action.text(): action for action in menu.actions() if not action.isSeparator()}

    def select_input(label):
        action = input_choices()[label]
        menu = panel.em_input_menu
        QTest.mouseClick(menu, Qt.LeftButton, pos=menu.actionGeometry(action).center())
        assert not menu.isVisible()

    try:
        empty_picker = []
        with monkeypatch.context() as local:
            def cancel(*args):
                empty_picker.append(args[1])
                return '', ''

            local.setattr(QFileDialog, 'getOpenFileName', cancel)
            QTest.mouseClick(panel.em_input, Qt.LeftButton)
        assert empty_picker == ['Open a reconstructed image for EM']
        assert not panel.em_input_menu.isVisible() and panel.em.source is None

        acquisition = workspace.fft(workspace.open_mrd1(write_mrd1(tmp_path / 'raw.h5')), panel.cache)
        panel._restore(acquisition, (workspace.View('K-space'), workspace.View('Image')))
        choices = input_choices()
        assert list(choices) == ['Use RE image', 'Open image file…']
        assert not choices['Use RE image'].isChecked()
        QTest.keyClick(panel.em_input_menu, Qt.Key_Escape)
        assert not panel.em_input_menu.isVisible() and panel.em.source is None
        assert len(panel.tiles) == 2 and panel.viewer_drop.isVisible()
        drop(panel.viewer_drop, 'Image')
        assert [view.object_name for view in panel.views] == ['K-space', 'Image', 'Image']
        assert len(panel.tiles) == 3 and panel.viewer_drop.isVisible()

        drop(panel.em_input, 'Image')
        assert panel.em.source == 're'
        image = acquisition.result.non_denoised
        drop(panel.de_input, 'EM input')
        assert panel.de_source == 're'
        scale = np.linspace(.05, .15, image.data.shape[-1])
        pair = DenoisingPair(input_image=ImageVolume(data=image.data / scale, units='SNR'),
                             output_image=ImageVolume(data=(.8 + .1j) * image.data / scale, units='SNR'))
        denoised = denoising.DenoisingOutput(
            pair, {'mode': 'roi', 'real_only': False}, {}, {}, tmp_path, False,
        )
        panel._denoised(denoised)
        panel._refresh()
        drop(panel.em_input, 'Denoised')
        assert panel.em.source == 'de'
        choices = input_choices()
        assert list(choices) == ['Use RE image', 'Use DE image', 'Open image file…']
        assert choices['Use DE image'].isChecked() and not choices['Use RE image'].isChecked()
        QTest.mouseClick(panel.em_input_menu, Qt.LeftButton,
                         pos=panel.em_input_menu.actionGeometry(choices['Use RE image']).center())
        assert panel.em.source == 're'
        select_input('Use DE image')
        assert panel.em.source == 'de' and panel.de_output is denoised
        assert 'EM input' not in panel.de_input.accepted_sources
        assert not panel.link_de_image('EM input')
        linked_identity = em.em_input_identity(panel.em.source, acquisition, panel.de_source)
        field, details = setup_files(tmp_path, linked_identity, image.data.shape)
        linked_setup_path = tmp_path / 'linked.h5'
        package_prepared_setup(field, details, linked_setup_path)
        linked_setup = load_hdf5_setup(linked_setup_path)
        messages, picker_titles = [], []
        with monkeypatch.context() as local:
            local.setattr(QMessageBox, 'warning', lambda *args: messages.append(args[-1]))

            def choose_image(*args):
                picker_titles.append(args[1])
                return str(selected), ''

            local.setattr(QFileDialog, 'getOpenFileName', choose_image)
            for selected in (linked_setup_path, acquisition.path):
                select_input('Open image file…')
                wait()
        assert picker_titles == ['Open a reconstructed image for EM'] * 2
        assert messages[0] == 'linked.h5 is a B0 correction setup. Open it under EM setup.'
        assert 'raw.h5 contains acquisition k-space' in messages[1]
        assert panel.em.source == 'de'

        panel._em_setup_loaded(linked_setup)
        panel.run_em()
        wait()
        np.testing.assert_allclose(panel.em.output.corrected, pair.output_image.data, atol=1e-12)
        request = panel.em.output.qc['request']
        assert request['image'] == denoising._array_hash(pair.output_image.data)
        assert request['units'] == SNR_CORRECTION_AMPLITUDE
        assert panel.de_output is denoised and denoised.pair.output_image.units == 'SNR'
        QTest.mouseClick(panel.em_qc, Qt.LeftButton)
        dialog = next(child for child in panel.findChildren(app.QDialog) if child.isVisible())
        assert any('SNR scale retained' in label.text() for label in dialog.findChildren(QLabel))
        dialog.close()

        field, details = setup_files(tmp_path, {**linked_identity, 'sha256': 'b' * 64}, image.data.shape)
        wrong_setup_path = tmp_path / 'previous.h5'
        package_prepared_setup(field, details, wrong_setup_path)
        corrected = panel.em.output
        select_input('Use DE image')
        assert panel.em.setup is linked_setup and panel.em.output is corrected
        messages = []
        with monkeypatch.context() as local:
            local.setattr(QMessageBox, 'warning', lambda *args: messages.append(args[-1]))
            local.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(wrong_setup_path), ''))
            QTest.mouseClick(panel.em_setup, Qt.LeftButton)
            choose_input_action(panel.em_setup_menu, "Open saved EM setup…")
            wait()
        assert len(messages) == 1 and 'previous.h5 belongs to a different input' in messages[0]
        assert 'raw.h5' in messages[0]
        assert panel.em.setup is linked_setup and panel.em.output is corrected and panel.em_run.isEnabled()

        shape = (3, 8, 12)
        pixels = (np.arange(np.prod(shape)).reshape(shape) + 1j).astype(np.complex128)
        folder = tmp_path / 'external'
        folder.mkdir()
        path = write_image(folder / 'image.h5', pixels)
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(path), ''))
        select_input('Open image file…')
        wait()
        assert panel.em.source.path == path
        assert not panel.em_run.isEnabled() and not panel.em_arrows[1].filled
        identity = em.em_input_identity(panel.em.source, None, None)
        field, details = setup_files(tmp_path, identity, shape)
        setup_path = tmp_path / 'correction.h5'
        package_prepared_setup(field, details, setup_path)

        def choose_setup(*args):
            assert args[-1] == HDF5_SETUP_FILTER
            assert Path(args[-2]) == folder
            return str(setup_path), ''

        monkeypatch.setattr(QFileDialog, 'getOpenFileName', choose_setup)
        QTest.mouseClick(panel.em_setup, Qt.LeftButton)
        choose_input_action(panel.em_setup_menu, "Open saved EM setup…")
        wait()
        assert panel.em.setup.path == setup_path and panel.em_run.isEnabled()
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(path), ''))
        QTest.mouseClick(panel.em_run, Qt.LeftButton)
        wait()
        assert all(arrow.filled for arrow in panel.em_arrows)
        assert panel.views[-1].object_name == 'Corrected' and panel.viewer_drop.isVisible()
        np.testing.assert_allclose(panel.em.output.corrected, pixels, atol=1e-12)
        corrected = panel.em.output
        QTest.mouseClick(panel.de_input, Qt.LeftButton)
        choose_input_action(panel.de_input_menu, "Open image file…")
        wait()
        assert panel.de_source is not panel.em.source and panel.de_source.sha256 == panel.em.source.sha256
        indices = {view.object_name: i for i, view in enumerate(panel.views)}
        corrected_tile = panel.tiles[indices['Corrected']]
        de_tile = panel.tiles[indices['DE input']]
        corrected_tile.slider.setValue(2)
        assert de_tile.slider.value() == panel.tiles[indices['EM input']].slider.value() == 2
        de_tile.link.setChecked(False)
        corrected_tile.slider.setValue(0)
        assert de_tile.slider.value() == 2
        de_tile.link.setChecked(True)
        assert de_tile.slider.value() == 0
        drop(panel.de_input, 'EM input')
        assert panel.de_source is panel.em.source and panel.em.output is corrected
        session = tmp_path / 'shared-image.redeem'
        save_product_session(session, panel.workspace, panel.views, panel.de_source, None, None, panel.em)
        assert {file.name for file in (session / 'em').iterdir()} == {'setup.h5', 'result'}
        setup_path.unlink()
        restored = load_product_session(session)
        assert restored[-1].setup.path == session / 'em' / 'setup.h5'
        assert restored[2] is restored[-1].source
        assert not (session / 'em' / 'source.h5').exists()
        np.testing.assert_array_equal(restored[-1].output.corrected, corrected.corrected)
        panel._change_orientation(lambda orientation: orientation.rotate(1))
        QTest.mouseClick(panel.em_qc, Qt.LeftButton)
        qt.processEvents()
        dialog = next(child for child in panel.findChildren(EMQCDialog) if child.isVisible())
        assert dialog.windowTitle() == 'Distortion correction QC' and not dialog.grab().isNull()
        assert dialog.orientation == ViewOrientation(1)
        assert all((canvas.raster.height(), canvas.raster.width()) == (shape[2], shape[1])
                   for canvas in dialog.canvases)
        selected_slice = dialog.slider.value()
        flip = next(action for action in panel.orientation_menu.menu().actions()
                    if action.text() == 'Flip horizontally')
        flip.trigger()
        assert dialog.orientation == panel.orientation == ViewOrientation(3, True)
        assert dialog.slider.value() == selected_slice
        dialog.close()
    finally:
        panel.allow_close = True
        panel.close()
        qt.setStyleSheet(original_style)


def test_hdf5_setup_preserves_input_binding_and_rejects_mismatched_frames(tmp_path):
    identity = {'sha256': 'a' * 64, 'dataset': 'dataset'}
    shape = (3, 8, 12)
    field, details = setup_files(tmp_path, identity, shape, offset_hz=25)
    destination = tmp_path / 'setup.h5'
    package_prepared_setup(field, details, destination)
    setup = load_hdf5_setup(destination)
    assert setup.details['input'] == identity and setup.field.geometry.world_frame == 'scanner_xyz'
    np.testing.assert_allclose(setup.field.values, 25)
    with pytest.raises(ValueError, match='different MRD'):
        em.prepare_input(ImageVolume(data=np.ones(shape, dtype=np.complex128)),
                         {**identity, 'dataset': 'other'}, setup)
    info = json.loads(details.read_text(encoding='utf-8'))
    info['frequency_reference_id'] = 'different carrier'
    details.write_text(json.dumps(info), encoding='utf-8')
    rejected = tmp_path / 'rejected.h5'
    with pytest.raises(ValueError, match='share a coordinate frame and frequency reference'):
        package_prepared_setup(field, details, rejected)
    assert not rejected.exists()


def test_em_qc_separates_peak_shift_from_slice_statistics(tmp_path):
    qt = QApplication.instance() or QApplication([])
    shape = (3, 4, 6)
    pixels = np.arange(np.prod(shape)).reshape(shape).astype(np.complex128)
    field = np.full(shape, 20.)
    field[2, 0, 4] = -600.
    valid = np.ones(shape, dtype=bool)
    qc = {'coverage': 1., 'coverage_by_slice': [1.] * 3,
          'validation': {'effective_dwell_s': .001, 'image_spacing_xyz_mm': [10., 2., 3.]}}
    result = em.EMOutput(pixels[:, :, ::-1], field, valid, qc, tmp_path, False)
    window = EMQCDialog(None, ImageVolume(data=pixels), result, 0)
    window.show()
    qt.processEvents()
    try:
        labels = ' '.join(label.text() for label in window.findChildren(QLabel))
        assert 'Volume 95th percentile modeled shift 1.2 mm' in labels
        assert 'Maximum modeled shift 36 mm · slice 3 · offset -0.6 kHz' in labels
        assert '1 covered voxel exceeds the modeled readout band' in labels
        assert 'Slice 1 / 3 · coverage 100.0% · 95th percentile shift 1.2 mm' in labels
        expected_gray = int(255 * 23 / np.percentile(np.abs(pixels), 99.5))
        assert window.canvases[0].raster.pixelColor(5, 3).red() == expected_gray
        assert window.canvases[1].raster.pixelColor(0, 3).red() == expected_gray
        slider = window.findChild(QSlider)
        window.set_orientation(ViewOrientation(1))
        QTest.mouseClick(window.findChild(QPushButton, 'showMaximumShift'), Qt.LeftButton)
        assert slider.value() == 2
        assert window.canvases[-1].roi == (1, 2, 4, 6)

        def raster_pixels(canvas):
            image = canvas.raster
            return np.array([[image.pixel(x, y) for x in range(image.width())] for y in range(image.height())])

        rotated = [raster_pixels(canvas) for canvas in window.canvases]
        window.set_orientation(window.orientation.flip_vertical())
        assert window.canvases[-1].roi == (1, 0, 4, 4)
        for canvas, raster in zip(window.canvases, rotated):
            np.testing.assert_array_equal(raster_pixels(canvas), np.flipud(raster))
        window.set_orientation(ViewOrientation())
        for canvas, raster in zip(window.canvases, rotated):
            np.testing.assert_array_equal(raster_pixels(canvas), np.rot90(raster))
        assert slider.value() == 2 and window.canvases[-1].roi == (2, 0, 6, 3)
        slider.setValue(1)
        assert window.canvases[-1].roi is None
    finally:
        window.close()


def test_native_export_writes_each_output_as_new_ismrmrd_image(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / 'work')
    panel.show()
    ports = (panel.output_button, panel.de_image, panel.em_image)
    assert all(not port.isEnabled() for port in ports)

    scan = write_mrd1(tmp_path / 'scan.h5', noise_readouts=6)
    scan_hash = workspace._file_digest(scan)
    acquisition = workspace.fft(workspace.open_mrd1(scan), panel.cache)
    panel._restore(acquisition, (workspace.View('Image'),))
    re_image = acquisition.result.non_denoised
    # Distinct complex arrays and scaling ensure each port exports its own output.
    de_pixels = (re_image.data * (.5 + .1j)).astype(np.complex64)
    de_image = ImageVolume(data=de_pixels, units='SNR')
    panel.de_source = 're'
    panel._denoised(denoising.DenoisingOutput(
        DenoisingPair(input_image=ImageVolume(data=2 * re_image.data, units='SNR'), output_image=de_image),
        {'mode': 'roi', 'real_only': False}, {}, {}, tmp_path, False,
    ))
    identity = em.em_input_identity('re', acquisition, panel.de_source)
    valid = np.ones(re_image.data.shape, dtype=bool)
    valid[:, :, 0] = False
    field, detail = setup_files(tmp_path, identity, re_image.data.shape, valid=valid)
    em_setup = em.load_setup(field, detail)
    corrected = em.correct_em(re_image, identity, em_setup, panel.cache)
    panel.em = em.EMState('re', em_setup, corrected)
    panel._refresh()
    saved_outputs = [re_image.data, de_pixels, corrected.corrected]
    before_view = panel.views
    before_dirty = panel.dirty
    messages, dialogs = [], []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: messages.append(args[-1]))

    def pick_export(*args, **kwargs):
        dialogs.append((args[1], Path(args[2]).name, args[3]))
        return str(chosen), ''

    def wait_for_export():
        deadline = monotonic() + 12
        while panel.future is not None and monotonic() < deadline:
            qt.processEvents()
            sleep(.01)
        assert panel.future is None

    monkeypatch.setattr(QFileDialog, 'getSaveFileName', pick_export)
    try:
        for port, stage, filename, pixels, units in zip(
                ports, ('RE', 'DE', 'EM'), ('reconstructed', 'denoised', 'corrected'),
                saved_outputs, (re_image.units, 'SNR', re_image.units), strict=True):
            assert port.isEnabled() and port.contextMenuPolicy() == Qt.ActionsContextMenu
            action, = port.actions()
            assert action.text() == 'Export image…'
            chosen = tmp_path / filename
            action.trigger()
            wait_for_export()
            assert not messages
            assert dialogs[-1] == (f'Export {stage} image', f'{filename}.h5', app.ISMRMRD_FILTER)
            path = chosen.with_suffix('.h5')
            choice, = image_choices(path)
            assert choice.series == 'dataset/image_0' and choice.shape == pixels.shape
            included = workspace.open_mrd1(path)
            np.testing.assert_array_equal(included.source.data, acquisition.source.data)
            assert included.source.metadata['noise_flagged_readouts'] == 6
            if stage == 'RE':
                reopened = open_image(path, choice)
                assert denoising.automatic_normalization(reopened.acquisition) == 'readouts'
                assert em.em_input_identity(reopened, None, None) == identity
                matched = denoising._measured_noise(reopened.acquisition)
                normalized, profile = denoising._prepare(
                    reopened.image, reopened.acquisition, 'readouts', None, matched)
                assert normalized.units == 'SNR' and profile['readouts'] == 6
            elif stage == 'DE':
                reopened = open_image(path, choice)
                assert reopened.image.units == 'SNR'
                assert denoising.automatic_normalization(reopened.acquisition) == 'off'
            with ismrmrd.Dataset(str(path), 'dataset', create_if_needed=False, mode='r') as dataset:
                record = dataset.read_image('image_0', 0)
                assert record.data.dtype == pixels.dtype
                np.testing.assert_array_equal(record.data[0], pixels)
                meta = ismrmrd.Meta.deserialize(record.attribute_string)
                assert meta['REDEEM_ProcessingStage'] == stage
                assert meta['REDEEM_ImageUnits'] == units
                if stage == 'EM':
                    assert json.loads(meta['REDEEM_AffineXYZToWorldMM']) == em_setup.details['affine_xyz_to_world_mm']
                    np.testing.assert_array_equal(np.isfinite(record.data[0]), valid)

        chosen = scan
        panel.output_button.actions()[0].trigger()
        wait_for_export()
        assert len(messages) == 1 and 'scan.h5 already exists' in messages[0]
        assert workspace._file_digest(scan) == scan_hash
        assert panel.views == before_view and panel.dirty == before_dirty
        assert panel.workspace is acquisition and panel.em.output is corrected
    finally:
        panel.allow_close = True
        panel.close()
