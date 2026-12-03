"""Standalone DE processing, saved sessions and native interaction."""

from dataclasses import asdict, replace
import json
from time import monotonic, sleep
from types import SimpleNamespace

import ismrmrd
import mrd
import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QLabel, QMessageBox, QSlider

from redeem import DenoisingPair, ImageVolume, ProcessingResult, centered_transform, normalize_fft_image, read_noise_mrd
from redeem_desktop import app, denoising, image_export, workspace
from redeem_desktop.denoising_dialog import DenoisingDialog, SlicePlot, residual_window
from redeem_desktop.image_source import image_choices, open_image
from redeem_desktop.normalization_qc import NormalizationQCDialog
from redeem_desktop.product_session import load_product_session, save_product_session
from redeem_desktop.viewer_display import ViewOrientation

from test_desktop import choose_input_action, write_mrd1


@pytest.fixture
def pixels():
    rng = np.random.default_rng(1)
    image = (rng.normal(size=(12, 20, 24)) + 1j * rng.normal(size=(12, 20, 24))).astype(np.complex64)
    image[:, 8:13, 8:15] += 4
    return image


def write_image(path, pixels):
    if path.suffix == '.mrd':
        head = mrd.ImageHeader(image_type=mrd.ImageType.COMPLEX)
        item = mrd.StreamItem.ImageComplexFloat(mrd.Image(head=head, data=pixels[None]))
        with mrd.BinaryMrdWriter(str(path)) as writer:
            writer.write_header(mrd.Header())
            writer.write_data([item])
    else:
        with ismrmrd.Dataset(str(path)) as data:
            data.append_image('images', ismrmrd.Image.from_array(pixels))
    return path


@pytest.mark.parametrize('ext', ['.h5', '.mrd'])
def test_open_mrd_image(tmp_path, pixels, ext):
    path = write_image(tmp_path / ('image' + ext), pixels)
    choice, = image_choices(path)
    source = open_image(path, choice)
    assert source.image.units == 'brightness'
    np.testing.assert_array_equal(source.image.data, pixels)


def test_raw_only_mrd_and_real_image(tmp_path, pixels):
    with pytest.raises(ValueError, match='raw.h5 contains acquisition k-space.*drag RE'):
        image_choices(write_mrd1(tmp_path / 'raw.h5'))
    path = write_image(tmp_path / 'image.h5', np.abs(pixels))
    source = open_image(path, image_choices(path)[0])
    assert source.image.metadata['real_only']
    assert not source.image.data.imag.any()


def test_bm4d_normalization_reuse_and_de_only_session(tmp_path, pixels, monkeypatch):
    path = write_image(tmp_path / 'image.mrd', pixels)
    image = open_image(path, image_choices(path)[0])
    settings = denoising.DenoisingSettings(normalization='roi', threads=2)
    first = denoising.run_denoising(image.image, settings, tmp_path / 'cache')
    assert first.pair.input_image.units == 'SNR'
    assert first.normalization_qc['background']['histograms']['magnitude']['mean'] > 0
    assert first.denoising_qc['full']['moran_i']['valid_slices'] == len(pixels)
    assert not np.array_equal(first.pair.input_image.data, first.pair.output_image.data)
    views = (workspace.View('DE input', 4), workspace.View('Denoised', 7, linked=False))
    session = tmp_path / 'example.redeem'
    save_product_session(session, None, views, image, settings, first)

    def no_compute(*args, **kwargs):
        pytest.fail('A completed DE operation was repeated.')

    monkeypatch.setattr(denoising, 'denoise_bm4d', no_compute)
    monkeypatch.setattr(denoising, 'normalize_image', no_compute)
    reused = denoising.run_denoising(image.image, settings, tmp_path / 'cache')
    assert reused.reused
    np.testing.assert_array_equal(reused.pair.output_image.data, first.pair.output_image.data)
    path.unlink()
    restored = load_product_session(session)
    re, restored_views, restored_input, restored_settings, result = restored
    assert re is None and restored_views == views
    assert restored_input.name == 'image.mrd'
    assert restored_input.image.metadata == image.image.metadata
    assert restored_settings == settings
    assert result.normalization_qc == first.normalization_qc
    assert result.denoising_qc == first.denoising_qc
    np.testing.assert_array_equal(result.pair.input_image.data, first.pair.input_image.data)
    np.testing.assert_array_equal(result.pair.output_image.data, first.pair.output_image.data)

    # Schema 3 had one link switch for both slots.
    manifest = session / 'session.json'
    record = json.loads(manifest.read_text(encoding='utf-8'))
    record.update(schema=3, linked=False)
    for view in record['views']:
        del view['linked']
    manifest.write_text(json.dumps(record), encoding='utf-8')
    older_views = load_product_session(session)[1]
    assert [view.index for view in older_views] == [4, 7]
    assert not any(view.linked for view in older_views)


def test_automatic_normalization_applies_embedded_readouts_and_keeps_manual_choice(tmp_path):
    path = write_mrd1(tmp_path / 'noise.h5', shape_xyz=(24, 20, 12), noise_readouts=16)
    acquisition = workspace.fft(workspace.open_mrd1(path), tmp_path / 'cache')
    image = acquisition.result.non_denoised
    settings = denoising.DenoisingSettings(normalization='auto', threads=2, include_edge_rolloff=True)
    result = denoising.run_denoising(image, settings, tmp_path / 'cache', workspace=acquisition)
    assert result.normalization_qc['mode'] == 'readouts'
    assert result.normalization_qc['profile']['readouts'] == 16
    noise = result.normalization_qc['profile']['provenance']
    assert noise['calibration_selection'] == 'embedded_mrd' and noise['rf_off_evidence'] is None

    measurements = read_noise_mrd(path, dataset=acquisition.dataset, rf_off_evidence='Synthetic RF-off fixture')
    reference = normalize_fft_image(acquisition.source, acquisition.result, denoising.calibrate_noise(measurements))
    np.testing.assert_array_equal(reference.data, result.pair.input_image.data)

    explicit = replace(settings, normalization='readouts')
    reused = denoising.run_denoising(image, explicit, tmp_path / 'cache', workspace=acquisition)
    assert reused.reused and reused.path == result.path
    off = replace(settings, normalization='off')
    assert denoising.resolve_normalization(off, acquisition) is off
    bart = replace(acquisition, settings=workspace.ReconstructionSettings(
        method='cs_bart', max_iterations=30, regularization=.01, binding_id='test', binding_sha256='test',
    ))
    assert denoising.automatic_normalization(bart) == 'roi'

    views = (workspace.View('DE input', 3), workspace.View('Denoised', 3))
    path = tmp_path / 'automatic.redeem'
    save_product_session(path, acquisition, views, 're', settings, result)
    record = json.loads((path / 'session.json').read_text(encoding='utf-8'))
    assert 'include_edge_rolloff' not in record['de_settings']
    assert 'include_edge_rolloff' not in result.provenance['settings']
    _, restored_views, _, restored_settings, restored_result = load_product_session(path)
    assert restored_views == views and restored_settings == settings
    assert restored_result.normalization_qc['mode'] == 'readouts'
    np.testing.assert_array_equal(restored_result.pair.input_image.data, result.pair.input_image.data)


@pytest.fixture
def bart_with_embedded_noise(tmp_path, pixels):
    scan = write_mrd1(tmp_path / 'bart.h5', shape_xyz=pixels.shape[::-1],
                      partial_fourier=True, noise_readouts=16)
    acquisition = workspace.open_mrd1(scan)
    settings = workspace.ReconstructionSettings(
        method='cs_bart', max_iterations=30, regularization=.01,
        binding_id='bart-test', binding_sha256='bart-configuration',
    )
    image = ImageVolume(data=pixels.astype(np.complex128), geometry=acquisition.source.geometry)
    result = ProcessingResult(
        non_denoised=image, measured_mask=acquisition.source.measured_mask,
        provenance={'reconstruction': {'method': settings.method},
                    'desktop_reconstruction_settings': asdict(settings)},
    )
    return replace(acquisition, settings=settings, result=result)


def test_bart_fft_noise_reference_scales_exact_native_pixels_without_reconstruction(
        tmp_path, bart_with_embedded_noise, monkeypatch):
    acquisition = bart_with_embedded_noise
    image = acquisition.result.non_denoised
    noise = denoising._measured_noise(acquisition)
    acquired_fraction = float(acquisition.source.measured_mask.mean())
    sigma = float(np.sqrt(acquired_fraction * np.mean(abs(noise.readouts.astype(np.complex128)) ** 2) / 2))
    assert 0 < acquired_fraction < 1

    def unexpected_execution(*args, **kwargs):
        pytest.fail('A reconstruction or profile correction was requested.')

    for name in ('calibrate_noise', 'normalize_fft_image', 'reconstruct_snr_pocs'):
        monkeypatch.setattr(denoising, name, unexpected_execution)
    monkeypatch.setattr(workspace, 'reconstruct_pics', unexpected_execution)

    class Binding:
        binding = {'id': 'snr-test'}

        def provenance(self):
            return {'configuration_sha256': 'snr-configuration'}

        def runtime(self):
            return None

    calls = []

    def fake_snraware(input_image, *, allow_unverified_input, **kwargs):
        assert allow_unverified_input
        calls.append(input_image)
        return ProcessingResult(
            non_denoised=input_image,
            denoising_pair=DenoisingPair(input_image=input_image, output_image=input_image),
            provenance={'denoising': {'method': 'snraware_public'}},
        )

    monkeypatch.setattr(denoising, 'denoising_bindings', lambda: {'snraware_public': (Binding(),)})
    monkeypatch.setattr(denoising, 'denoise_snraware_ssh', fake_snraware)
    settings = denoising.DenoisingSettings(
        method='snraware_public', normalization='noise_reference',
        binding_id='snr-test', binding_sha256='snr-configuration',
    )
    assert denoising.can_use_noise_reference(acquisition)
    assert denoising.automatic_normalization(acquisition) == 'roi'
    cache = tmp_path / 'reference-cache'
    first = denoising.run_denoising(image, settings, cache, workspace=acquisition)
    prepared = first.pair.input_image
    assert prepared.units == 'FFT-reference units'
    assert prepared.geometry is image.geometry
    np.testing.assert_allclose(prepared.data, image.data / sigma, rtol=1e-13)
    reference = first.normalization_qc['acquired_noise_reference']
    assert reference == first.provenance['normalization']
    assert first.normalization_qc['profile'] is None
    assert reference['method'] == 'acquired_noise_fft_reference'
    assert reference['sigma_image'] == pytest.approx(sigma)
    assert reference['readouts'] == 16
    assert reference['acquired_fraction'] == acquired_fraction
    assert reference['noise_source_id'] == noise.source_id
    assert reference['noise_origin'] == noise.metadata['origin']

    reused = denoising.run_denoising(
        image, replace(settings, include_edge_rolloff=True), cache, workspace=acquisition,
    )
    assert reused.reused and reused.path == first.path and len(calls) == 1
    assert reused.normalization_qc == first.normalization_qc

    changed_noise = replace(acquisition, portable_noise=replace(noise, readouts=2 * noise.readouts))
    shifted = denoising.run_denoising(image, settings, cache, workspace=changed_noise)
    assert not shifted.reused and shifted.path != first.path and len(calls) == 2
    np.testing.assert_allclose(shifted.pair.input_image.data, prepared.data / 2, rtol=1e-13)

    session = tmp_path / 'bart-reference.redeem'
    save_product_session(session, acquisition, (workspace.View('DE input', 3),), 're', settings, first)
    restored_acquisition, _, _, restored_settings, restored = load_product_session(session)
    assert restored_acquisition.settings.method == 'cs_bart'
    assert restored_settings == settings
    assert restored.normalization_qc == first.normalization_qc
    np.testing.assert_array_equal(restored.pair.input_image.data, prepared.data)


def test_fft_noise_reference_accepts_future_native_reconstruction(bart_with_embedded_noise):
    # Simulate a later RE method without teaching the current settings registry about it.
    future = replace(bart_with_embedded_noise, settings=SimpleNamespace(method='future_reconstruction'))
    assert denoising.can_use_noise_reference(future)
    assert denoising.automatic_normalization(future) == 'roi'


def test_bart_fft_noise_reference_rejects_unlinked_pixels_and_mismatched_readouts(
        tmp_path, bart_with_embedded_noise):
    acquisition = bart_with_embedded_noise
    image = acquisition.result.non_denoised
    settings = denoising.DenoisingSettings(normalization='noise_reference')
    cache = tmp_path / 'invalid-reference-cache'

    assert not denoising.can_use_noise_reference(None)
    assert not denoising.can_use_noise_reference(replace(acquisition, result=None))
    assert not denoising.can_use_noise_reference(replace(acquisition, settings=workspace.ReconstructionSettings()))
    with pytest.raises(ValueError, match='linked native complex reconstruction with acquisition noise'):
        denoising.run_denoising(image, settings, cache)
    different_image = replace(image, data=image.data * 2)
    with pytest.raises(ValueError, match='does not match the linked reconstruction'):
        denoising.run_denoising(different_image, settings, cache, workspace=acquisition)
    noise = denoising._measured_noise(acquisition)
    incompatible = replace(acquisition, portable_noise=replace(noise, readouts=noise.readouts[:, :-1]))
    with pytest.raises(ValueError, match='readout lengths differ'):
        denoising.run_denoising(image, settings, cache, workspace=incompatible)


@pytest.mark.parametrize('method', ['fft', 'pocs'])
def test_noise_edge_rolloff_option_has_separate_adjacent_results_and_portable_settings(tmp_path, monkeypatch, method):
    scan = write_mrd1(tmp_path / 'scan.h5', partial_fourier=method == 'pocs',
                      shape_xyz=(24, 20, 8), noise_readouts=16)
    original = scan.read_bytes()
    cache = tmp_path / 'cache'
    acquisition = workspace.open_mrd1(scan)
    if method == 'pocs':
        settings = workspace.ReconstructionSettings(method='pocs', max_iterations=2, tolerance=.0002)
        acquisition = workspace.configure(acquisition, settings)
    acquisition = workspace.reconstruct(acquisition, cache)
    measured = denoising._measured_noise(acquisition)
    grid = np.linspace(-1, 1, 24)
    rng = np.random.default_rng(42)
    taper = 1 / (1 + np.exp((abs(grid) - .85) / .04))
    readout_images = (rng.normal(size=(64, 24)) + 1j * rng.normal(size=(64, 24))) * np.sqrt(taper)
    acquisition = replace(acquisition, portable_noise=replace(
        measured, readouts=centered_transform(readout_images, (-1,)),
    ))
    image = acquisition.result.non_denoised
    without_rolloff = denoising.DenoisingSettings(normalization='auto')
    assert without_rolloff.include_edge_rolloff is False
    with_rolloff = replace(without_rolloff, include_edge_rolloff=True)

    def test_backend(prepared, **kwargs):
        pair = DenoisingPair(input_image=prepared, output_image=prepared)
        return ProcessingResult(non_denoised=prepared, denoising_pair=pair, provenance={'denoising': {}})

    monkeypatch.setattr(denoising, 'denoise_bm4d', test_backend)
    outputs = [denoising.run_denoising(image, settings, cache, workspace=acquisition,
                                      automatic_acquisition=acquisition)
               for settings in (without_rolloff, with_rolloff)]
    omitted, included = outputs
    assert omitted.adjacent_path.name == 'denoised.h5'
    assert included.adjacent_path.name == 'denoised_2.h5'
    assert not included.reused and not omitted.reused
    assert omitted.provenance['settings']['include_edge_rolloff'] is False
    assert omitted.normalization_qc['profile']['provenance']['include_edge_rolloff'] is False
    assert omitted.normalization_qc['profile']['mean'] == included.normalization_qc['profile']['mean']
    assert omitted.provenance['normalization']['method'] == f'noise_profile_snr_{method}'
    assert omitted.pair.input_image.units == 'SNR'
    assert not np.array_equal(included.pair.input_image.data, omitted.pair.input_image.data)

    views = (workspace.View('DE input', 3), workspace.View('Denoised', 3))
    session = tmp_path / 'edge-rolloff.redeem'
    save_product_session(session, acquisition, views, 're', without_rolloff, omitted)
    _, _, _, restored_settings, restored_result = load_product_session(session)
    assert restored_settings == without_rolloff
    assert denoising._key(restored_result.normalization_qc) == denoising._key(omitted.normalization_qc)
    np.testing.assert_array_equal(restored_result.pair.input_image.data, omitted.pair.input_image.data)

    def no_compute(*args, **kwargs):
        pytest.fail('A matching adjacent DE result was recomputed.')

    monkeypatch.setattr(denoising, 'calibrate_noise', no_compute)
    monkeypatch.setattr(denoising, 'denoise_bm4d', no_compute)
    empty = tmp_path / 'empty'
    for settings, expected in zip((without_rolloff, with_rolloff), outputs):
        restored = denoising.run_denoising(image, settings, empty, workspace=acquisition,
                                           automatic_acquisition=acquisition)
        assert restored.reused and restored.adjacent_path == expected.adjacent_path
        np.testing.assert_array_equal(restored.pair.input_image.data, expected.pair.input_image.data)
    assert not empty.exists()
    assert scan.read_bytes() == original


def test_noise_edge_rolloff_defaults_off_and_can_be_changed_with_background_normalization():
    qt = QApplication.instance() or QApplication([])
    settings = denoising.DenoisingSettings(normalization='auto')
    dialog = DenoisingDialog(None, settings, {}, False, 'roi')
    assert dialog.edge_rolloff.isEnabled() and not dialog.edge_rolloff.isChecked()
    dialog.edge_rolloff.click()
    assert dialog.edge_rolloff.isChecked()
    dialog.edge_rolloff.click()
    assert not dialog.edge_rolloff.isChecked()
    dialog.apply()
    assert dialog.settings.normalization == 'auto'
    assert dialog.settings.include_edge_rolloff is False
    dialog.close()
    qt.processEvents()


def test_adjacent_de_hdf5_promotes_and_reuses_the_exact_normalized_pair(tmp_path, monkeypatch):
    scan = write_mrd1(tmp_path / 'scan.h5', shape_xyz=(24, 20, 12), noise_readouts=16)
    original = scan.read_bytes()
    local = tmp_path / 'local'
    acquisition = workspace.fft(workspace.open_mrd1(scan), local)
    image = acquisition.result.non_denoised
    settings = denoising.DenoisingSettings(normalization='auto', threads=2)
    cached = denoising.run_denoising(image, settings, local, workspace=acquisition)

    def no_compute(*args, **kwargs):
        pytest.fail('The saved normalized DE pair was recomputed.')

    monkeypatch.setattr(denoising, '_prepare', no_compute)
    monkeypatch.setattr(denoising, 'denoise_bm4d', no_compute)

    def cannot_save(*args, **kwargs):
        raise PermissionError('Read-only scan folder')

    with monkeypatch.context() as failing:
        failing.setattr(image_export, 'write_automatic_image', cannot_save)
        fallback = denoising.run_denoising(
            image, settings, local, workspace=acquisition, automatic_acquisition=acquisition,
        )
    assert fallback.reused and fallback.adjacent_path is None
    assert fallback.adjacent_error == 'Read-only scan folder'

    promoted = denoising.run_denoising(
        image, settings, local, workspace=acquisition, automatic_acquisition=acquisition,
    )
    assert promoted.reused and promoted.adjacent_error is None
    saved = promoted.adjacent_path
    assert saved.parent == scan.parent and saved.suffix == '.h5'
    exported = open_image(saved, image_choices(saved)[0])
    np.testing.assert_array_equal(exported.image.data, cached.pair.output_image.data)
    assert exported.image.units == cached.pair.output_image.units

    fresh_cache = tmp_path / 'fresh'
    reused = denoising.run_denoising(
        image, settings, fresh_cache, workspace=acquisition, automatic_acquisition=acquisition,
    )
    assert reused.reused and reused.adjacent_path == saved
    assert reused.normalization_qc == promoted.normalization_qc
    assert reused.denoising_qc == promoted.denoising_qc
    assert reused.provenance == promoted.provenance
    np.testing.assert_array_equal(reused.pair.input_image.data, cached.pair.input_image.data)
    np.testing.assert_array_equal(reused.pair.output_image.data, cached.pair.output_image.data)
    assert not fresh_cache.exists()

    adjacent_reader = image_export.read_automatic_image
    local_reader = denoising._read
    local_reads = []

    def read_local(folder, *args):
        local_reads.append(folder)
        return local_reader(folder, *args)

    def wrong_settings(path, record, pixels, arrays):
        provenance = record['provenance']
        return path, {**record, 'provenance': {
            **provenance, 'settings': {**provenance['settings'], 'threads': 8},
        }}, pixels, arrays

    def wrong_array(path, record, pixels, arrays):
        return path, record, pixels, {'input': arrays['input'][1:]}

    monkeypatch.setattr(denoising, '_read', read_local)
    for damaged in (wrong_settings, wrong_array):
        monkeypatch.setattr(image_export, 'read_automatic_image',
                            lambda *args, **kwargs: damaged(*adjacent_reader(*args, **kwargs)))
        fallback = denoising.run_denoising(
            image, settings, local, workspace=acquisition, automatic_acquisition=acquisition,
        )
        assert fallback.reused and fallback.adjacent_path == saved
        np.testing.assert_array_equal(fallback.pair.output_image.data, cached.pair.output_image.data)
    assert local_reads == [cached.path, cached.path]
    assert scan.read_bytes() == original


def test_automatic_normalization_reports_incompatible_embedded_bandwidth(tmp_path):
    path = write_mrd1(tmp_path / 'wrong-dwell.h5', noise_readouts=4, noise_dwell_us=19.5)
    acquisition = workspace.fft(workspace.open_mrd1(path), tmp_path / 'cache')
    settings = denoising.DenoisingSettings(normalization='auto')
    with pytest.raises(ValueError, match='dwell mismatch'):
        denoising.run_denoising(acquisition.result.non_denoised, settings, tmp_path / 'cache', workspace=acquisition)
    assert not (tmp_path / 'cache' / 'de').exists()


@pytest.mark.parametrize(('method', 'adapter'), [
    ('snraware', 'denoise_snraware'), ('snraware_public', 'denoise_snraware_ssh'),
])
def test_registered_snraware_dispatch_and_cached_qc(method, adapter, tmp_path, pixels, monkeypatch):
    runtime = object()

    class Binding:
        binding = {'id': 'model-id'}

        def provenance(self):
            return {'configuration_sha256': 'configuration'}

        def runtime(self):
            return runtime

    calls = []

    def fake(image, **options):
        calls.append(options)
        assert options['runtime'] is runtime and options['allow_unverified_input']
        pair = DenoisingPair(input_image=image, output_image=ImageVolume(data=image.data * .7, units=image.units))
        return ProcessingResult(non_denoised=image, denoising_pair=pair,
                                provenance={'denoising': {'method': 'snraware', 'test': True}})

    monkeypatch.setattr(denoising, 'denoising_bindings', lambda: {method: (Binding(),)})
    monkeypatch.setattr(denoising, adapter, fake)
    image = ImageVolume(data=pixels)
    settings = denoising.DenoisingSettings(method=method, binding_id='model-id', binding_sha256='configuration')
    first = denoising.run_denoising(image, settings, tmp_path)
    second = denoising.run_denoising(image, settings, tmp_path)
    assert len(calls) == 1 and first.normalization_qc['mode'] == 'off' and second.reused
    assert first.denoising_qc['full'] == second.denoising_qc['full']


@pytest.mark.parametrize('input_mode', ['linked', 'file'])
def test_native_de_file_drop_compute_qc_and_session(tmp_path, pixels, monkeypatch, input_mode):
    qt = QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    source = write_image(tmp_path / 'volume.h5', pixels)
    acquire = write_mrd1(tmp_path / 'raw.h5', shape_xyz=(24, 20, 12), noise_readouts=16)
    re = workspace.fft(workspace.open_mrd1(acquire), tmp_path / 'work')
    original_style = qt.styleSheet()
    qt.setStyleSheet(app.STYLE)
    panel = app.FrontPanel(tmp_path / 'work')
    panel.resize(860, 580)
    panel._restore(re, (workspace.View('K-space'), workspace.View('Image')))
    panel.show()
    qt.processEvents()
    monkeypatch.setattr(app, 'denoising_bindings', lambda: {})
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: pytest.fail(args[-1]))

    def wait():
        end = monotonic() + 30
        while panel.future is not None and monotonic() < end:
            qt.processEvents()
            sleep(.02)
        assert panel.future is None

    try:
        mime = QMimeData()
        mime.setData(app.MIME_TYPE, b'Image')
        enter = QDragEnterEvent(QPoint(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        qt.sendEvent(panel.de_input, enter)
        assert enter.isAccepted()
        drop = QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        qt.sendEvent(panel.de_input, drop)
        assert drop.isAccepted() and panel.de_source == 're' and panel.de_arrows[0].filled

        assert [view.object_name for view in panel.views] == ['K-space', 'Image']
        if input_mode == 'file':
            monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(source), ''))
            QTest.mouseClick(panel.de_input, Qt.LeftButton)
            choose_input_action(panel.de_input_menu, "Open image file…")
            wait()
            assert panel.de_source.path == source
            assert [view.object_name for view in panel.views] == ['K-space', 'Image', 'DE input']

        def apply(mode):
            state = []

            def choose():
                dialog = QApplication.activeModalWidget()
                combo = dialog.normalization
                state.append((combo.currentData(), combo.currentText()))
                combo.setCurrentIndex(combo.findData(mode))
                state.append((combo.currentText(), combo.toolTip()))
                dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Apply).click()

            QTimer.singleShot(25, choose)
            QTest.mouseClick(panel.de_method, Qt.LeftButton)
            return state

        choice = apply('off')
        default = 'Matched noise measurements' if input_mode == 'linked' else 'Off'
        assert choice[0] == ('auto', f'Automatic · {default}')
        choice = apply('roi')
        assert choice[0] == ('off', 'Off')
        assert choice[1][0] == 'Estimate from image background' and 'low-signal patch' in choice[1][1]
        assert panel.de_run.isEnabled()
        QTest.mouseClick(panel.de_run, Qt.LeftButton)
        wait()
        assert all(arrow.filled for arrow in panel.de_arrows)
        for terminal in (panel.de_method, panel.de_image, panel.norm_qc_button, panel.de_qc_button):
            assert terminal.width() >= terminal.sizeHint().width()
        assert [view.object_name for view in panel.views] == ['K-space', 'Image', 'DE input', 'Denoised']
        assert len(panel.tiles) == 4 and panel.height() == 580
        assert panel.viewer_drop.isVisible()
        panel.resize(860, 540)
        qt.processEvents()
        assert panel.size() == app.QSize(860, 540)
        for tile in panel.tiles:
            assert tile.canvas.geometry().bottom() < tile.slider.geometry().top()
            assert tile.canvas.geometry().bottom() < tile.link.geometry().top()
        assert panel.de_output.pair.input_image.units == 'SNR'
        assert panel.tiles[2].title.text() == 'Denoising input · SNR'

        panel.tiles[0].slider.setValue(3)
        expected_de = 3 if input_mode == 'linked' else len(pixels) // 2
        assert [view.index for view in panel.views] == [3, 3, expected_de, expected_de]
        panel.tiles[2].link.setChecked(False)
        panel.tiles[2].slider.setValue(7)
        panel.tiles[3].slider.setValue(5)
        expected_re = 5 if input_mode == 'linked' else 3
        assert [view.index for view in panel.views] == [expected_re, expected_re, 7, 5]
        panel.tiles[2].link.setChecked(True)
        assert panel.views[2].index == 5
        panel.tiles[2].link.setChecked(False)
        panel.tiles[2].slider.setValue(7)
        saved_views = panel.views
        initial_orientation = ViewOrientation(1, True)
        panel._change_orientation(lambda _: initial_orientation)
        QTest.mouseClick(panel.norm_qc_button, Qt.LeftButton)
        QTest.mouseClick(panel.de_qc_button, Qt.LeftButton)
        qt.processEvents()
        qc_windows = {dialog.windowTitle(): dialog for dialog in panel.findChildren(QDialog) if dialog.isVisible()}
        assert {'Normalization QC', 'Denoising QC'} <= qc_windows.keys()
        assert all(not dialog.grab().isNull() for dialog in qc_windows.values())
        qc = qc_windows['Normalization QC']
        assert qc is panel.normalization_qc and qc.slider.value() == panel.views[2].index
        assert qc.orientation == initial_orientation and qc.canvas.raster == panel.tiles[2].canvas.raster
        histogram = qc._histogram
        panel._change_orientation(ViewOrientation.flip_vertical)
        assert qc.orientation == panel.orientation and qc.orientation != initial_orientation
        assert qc.canvas.raster == panel.tiles[2].canvas.raster and qc._histogram is histogram
        qc.slider.setValue(2)
        qc.close()
        panel.open_normalization_qc()
        assert panel.normalization_qc is qc and qc.slider.value() == 2
        for dialog in qc_windows.values():
            dialog.close()

        session = tmp_path / 'native.redeem'
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(session), ''))
        QTest.mouseClick(panel.save_button, Qt.LeftButton)
        wait()
        result = panel.de_output
        QTest.mouseClick(panel.clear_button, Qt.LeftButton)
        assert panel.de_output is None and not any(arrow.filled for arrow in panel.de_arrows)
        monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *args: str(session))
        QTest.mouseClick(panel.load_button, Qt.LeftButton)
        wait()
        assert panel.de_output.reused
        assert panel.views == saved_views
        assert [tile.link.isChecked() for tile in panel.tiles] == [True, True, False, True]
        np.testing.assert_array_equal(panel.de_output.pair.output_image.data, result.pair.output_image.data)
        assert panel.norm_qc_button.isEnabled() and panel.de_qc_button.isEnabled()
    finally:
        panel.allow_close = True
        panel.close()



def test_normalization_qc_draw_pool_clear_and_restore_regions(tmp_path):
    qt = QApplication.instance() or QApplication([])
    z, y, x = np.indices((4, 48, 64))
    pixels = (z * 2 + (x + y) / 30 + 1j * (x - y) / 30).astype(np.complex64)
    image = ImageVolume(data=pixels, units='SNR')
    pair = DenoisingPair(input_image=image, output_image=image)
    qc = {'mode': 'readouts', 'units': 'SNR', 'real_only': False, 'background': None,
          'profile': {'readouts': 16, 'mean': [1.] * 64, 'fitted': [1.] * 64}}
    output = denoising.DenoisingOutput(pair, qc, {}, {'source': {'pixels': 'fixture'}}, tmp_path, False)
    latest = tmp_path / 'last-roi.json'
    window = NormalizationQCDialog(None, output, latest, start_index=1)
    window.show()
    qt.processEvents()
    try:
        assert window.slider.value() == 1 and not window.all_slices.isChecked()
        assert window.regions[1].origin == 'automatic_candidate'

        def draw(x0, y0, x1, y1):
            window.manual.trigger()
            rect = window.canvas.image_rect()

            def point(x, y):
                return QPoint(rect.x() + round(rect.width() * x), rect.y() + round(rect.height() * y))

            QTest.mousePress(window.canvas, Qt.LeftButton, pos=point(x0, y0))
            QTest.mouseMove(window.canvas, pos=point(x1, y1))
            QTest.mouseRelease(window.canvas, Qt.LeftButton, pos=point(x1, y1))
            return window.regions[window.slider.value()]

        first = draw(.1, .1, .3, .25)
        assert first.origin == 'manual' and window.canvas.roi == first.xyxy
        x0, y0, x1, y1 = first.xyxy
        region = pixels[:, y0:y1, x0:x1]
        values = window._histogram.values
        assert values['n_voxels'] == region[1].size
        assert values['real_mean'] == pytest.approx(region[1].real.mean())

        window.slider.setValue(2)
        second = draw(.55, .6, .8, .85)
        assert second.xyxy != first.xyxy
        window.slider.setValue(1)
        assert window.canvas.roi == first.xyxy

        window.all_slices.setChecked(True)
        pooled = window._histogram
        assert pooled.values['n_voxels'] == region.size
        assert pooled.values['real_mean'] == pytest.approx(region.real.mean())
        window.slider.setValue(3)
        assert window.canvas.roi == first.xyxy and window._histogram is pooled
        window.save.trigger()

        window.clear.trigger()
        assert window.canvas.roi is None and not window.histograms['real'][1].observed
        window.restore.trigger()
        assert window.slider.value() == 3 and window.canvas.roi == first.xyxy
        window.all_slices.setChecked(False)
        window.slider.setValue(2)
        assert window.canvas.roi == second.xyxy
        window.clear.trigger()
        window.slider.setValue(1)
        window.slider.setValue(2)
        assert window.canvas.roi is None
        window.automatic.trigger()
        assert window.regions[2].origin == 'automatic_candidate'

        restored = NormalizationQCDialog(None, output, latest)
        try:
            assert restored.all_slices.isChecked() and restored.slider.value() == 3
            assert restored.canvas.roi == first.xyxy and restored.regions[2] == second
            assert qc['background'] is None
        finally:
            restored.close()
    finally:
        window.close()


def test_fft_reference_qc_shows_unit_noise_curves_and_readout_fit(tmp_path):
    from concurrent.futures import Future

    from redeem_desktop.normalization_qc import Plot

    qt = QApplication.instance() or QApplication([])
    _, y, x = np.indices((4, 24, 28))
    pixels = (2 * x / 27 - 1 + 1j * (2 * y / 23 - 1)).astype(np.complex64)
    image = ImageVolume(data=pixels, units='FFT-reference units')
    pair = DenoisingPair(input_image=image, output_image=image)
    qc = {'mode': 'noise_reference', 'units': image.units, 'profile': None, 'background': None, 'real_only': False,
          'acquired_noise_reference': {'readouts': 76, 'acquired_fraction': 0.5, 'sigma_image': 0.0519}}
    output = denoising.DenoisingOutput(pair, qc, {}, {'source': {'pixels': 'fixture'}}, tmp_path, False)
    future = Future()
    window = NormalizationQCDialog(None, output, tmp_path / 'roi.json', readout_profile_future=future)
    window.show()
    qt.processEvents()
    try:
        assert window.reference.text() == 'Orange  Ideal unit noise on the FFT-reference scale'
        assert all(plot.reference and len(plot.reference) == len(plot.observed)
                   for _, plot in window.histograms.values())
        plot = window.findChild(Plot, 'referenceReadoutProfile')
        assert plot.isHidden()
        mean, fit = [1., 2., 3., 1.], [1.1, 2., 2.8, 1.]
        future.set_result({'mean': mean, 'fitted': fit, 'fit_problem': None})
        for _ in range(10):
            if plot.isVisible():
                break
            QTest.qWait(30)
        assert plot.isVisible() and plot.observed == mean and plot.reference == fit
        assert plot.bounds == (0, len(mean) - 1)
        assert window.image.units == 'FFT-reference units' and qc['profile'] is None
        np.testing.assert_array_equal(window.image.data, pixels)
        window.clear.trigger()
        assert window.reference.text() == '' and plot.isVisible()
    finally:
        window.close()
        qt.processEvents()


def test_fft_profile_qc_shows_saved_applied_fit_without_a_live_source(tmp_path):
    from PySide6.QtWidgets import QLabel

    from redeem_desktop.normalization_qc import Plot

    qt = QApplication.instance() or QApplication([])
    _, y, x = np.indices((4, 24, 28))
    pixels = (2 * x / 27 - 1 + 1j * (2 * y / 23 - 1)).astype(np.complex64)
    image = ImageVolume(data=pixels, units='FFT-reference units')
    pair = DenoisingPair(input_image=image, output_image=image)
    mean, fit = [1., 2., 3., 1.], [1.1, 2., 2.8, 1.]
    qc = {'mode': 'noise_profile_reference', 'units': image.units, 'background': None, 'real_only': False,
          'acquired_noise_reference': {'readouts': 76, 'acquired_fraction': .5, 'sigma_image': .0514},
          'profile': {'readouts': 76, 'mean': mean, 'fitted': fit, 'provenance': {'include_edge_rolloff': False}}}
    output = denoising.DenoisingOutput(pair, qc, {}, {'source': {'pixels': 'fixture'}}, tmp_path, False)
    window = NormalizationQCDialog(None, output, tmp_path / 'roi.json')
    window.show()
    qt.processEvents()
    try:
        plot = window.findChild(Plot, 'appliedReadoutProfile')
        assert plot.isVisible() and plot.observed == mean and plot.reference == fit
        assert window.reference.text() == 'Orange  Ideal unit noise on the FFT-reference scale'
        assert all(chart.reference for _, chart in window.histograms.values())
        labels = [label.text() for label in window.findChildren(QLabel)]
        assert "Edge roll-off correction disabled" in labels
        assert any("76 noise readouts" in label for label in labels)
        assert any("Orange  Profile used" in label for label in labels)
    finally:
        window.close()
        qt.processEvents()


def test_normalization_qc_draw_maps_rotated_screen_region_to_source_voxels(tmp_path):
    qt = QApplication.instance() or QApplication([])
    z, y, x = np.indices((3, 48, 64))
    pixels = (z * 2 + (x + y) / 30 + 1j * (x - y) / 30).astype(np.complex64)
    image = ImageVolume(data=pixels, units="SNR")
    pair = DenoisingPair(input_image=image, output_image=image)
    qc = {"mode": "readouts", "units": "SNR", "real_only": False, "background": None, "profile": None}
    output = denoising.DenoisingOutput(pair, qc, {}, {"source": {"pixels": "fixture"}}, tmp_path, False)
    window = NormalizationQCDialog(None, output, tmp_path / "roi.json", start_index=1,
                                   orientation=ViewOrientation(1, True))
    window.show()
    qt.processEvents()
    try:
        raster = window.canvas.raster
        assert (raster.width(), raster.height()) == (48, 64)
        rect = window.canvas.image_rect()

        def point(x, y):
            return QPoint(rect.x() + round(rect.width() * x / raster.width()),
                          rect.y() + round(rect.height() * y / raster.height()))

        window.manual.trigger()
        QTest.mousePress(window.canvas, Qt.LeftButton, pos=point(28.4, 47.4))
        QTest.mouseRelease(window.canvas, Qt.LeftButton, pos=point(36.6, 57.6))
        assert window.canvas.roi == (28, 47, 37, 58)
        assert window.regions[1].xyxy == (6, 11, 17, 20)
        values = window._histogram.values
        assert values["real_mean"] == pytest.approx(pixels[1, 11:20, 6:17].real.mean())

        window.save.trigger()
        record = json.loads(window.state_path.read_text(encoding="utf-8"))
        assert next(region["xyxy"] for region in record["regions"] if region["slice_index"] == 1) == [6, 11, 17, 20]
        window.set_orientation(ViewOrientation())
        assert window.canvas.roi == (6, 11, 17, 20) and window._histogram.values is values
    finally:
        window.close()


def test_denoising_qc_plots_use_saved_slice_values_and_metric_support(tmp_path, pixels):
    qt = QApplication.instance() or QApplication([])
    original = ImageVolume(data=pixels[:5], units='SNR')
    filtered = ImageVolume(data=pixels[:5] * .7, units='SNR')
    pair = DenoisingPair(input_image=original, output_image=filtered)

    def series(values):
        valid = [value for value in values if value is not None]
        return {'per_slice': values, 'mean': float(np.mean(valid)) if valid else None,
                'sd': float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
                'valid_slices': len(valid), 'total_slices': len(values)}

    full = {
        'correlation': series([.05, .06, None, .08, .09]),
        'real_correlation': series([.01, .02, .03, .04, .05]),
        'imaginary_correlation': series([.09, .10, None, .12, .13]),
        'moran_i': series([-.012, .014, .03, -.023, .007]),
    }
    support = {**full, 'correlation': series([.12, .13, None, .17, .18]), 'moran_i': series([None] * 5)}
    result = denoising.DenoisingOutput(pair, {}, {'full': full, 'acquired_support': support}, {}, tmp_path, False)
    window = residual_window(None, result, app.Canvas, 1)
    window.show()
    qt.processEvents()
    try:
        correlation = window.findChild(SlicePlot, 'correlationPlot')
        moran = window.findChild(SlicePlot, 'moranPlot')
        slider = window.findChild(QSlider)
        assert [values for _, values in correlation.series] == [
            full[name]['per_slice'] for name in ('correlation', 'real_correlation', 'imaginary_correlation')
        ]
        assert moran.series[0][1] == full['moran_i']['per_slice']
        assert slider.value() == correlation.index == moran.index == 1

        axes = moran._axes()
        position = QPoint(round(axes.left() + axes.width() * .75), round(axes.center().y()))
        QTest.mouseClick(moran, Qt.LeftButton, pos=position)
        assert slider.value() == correlation.index == moran.index == 3
        labels = [label.text() for label in window.findChildren(QLabel)]
        assert 'Slice 4 / 5' in labels and '-0.023' in labels

        scope = window.findChild(QComboBox)
        scope.setCurrentIndex(scope.findData('acquired_support'))
        assert correlation.series[0][1] == support['correlation']['per_slice']
        assert moran.series[0][1] == [None] * 5
        assert slider.value() == correlation.index == moran.index == 3
        slider.setValue(2)
        assert correlation.index == moran.index == 2
        assert not window.grab().isNull()
    finally:
        window.close()


def test_de_cache_lock_releases_and_manifest_changes_are_detected(tmp_path):
    destination = tmp_path / 'artifact'
    with denoising._claim_run(destination):
        with pytest.raises(ValueError, match='already running'):
            with denoising._claim_run(destination):
                pytest.fail('Acquired a busy result lock.')
    with denoising._claim_run(destination):
        denoising._publish(destination, {'key': 'example'}, image=np.arange(5))
        record = destination / 'record.json'
        record.write_text(record.read_text().replace('example', 'changed'))
        with pytest.raises(ValueError, match='do not match'):
            denoising._read(destination, 'changed', ('image',))
