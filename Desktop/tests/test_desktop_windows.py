"""The desktop Viewer mirror and native resource management through Qt."""

from time import monotonic, sleep

from PySide6.QtCore import QCoreApplication, QEvent, QLocale, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QInputDialog, QLineEdit, QPushButton

from redeem.resources import AccessReportStore, ProfileStore, check_access
from redeem.resources.access import ProbeOutput
from redeem_desktop import app, workspace
from redeem_desktop.appearance import ISMRMRD_FILTER, set_numeric_locale
from redeem_desktop.comsol_dialog import COMSOLImportDialog
from redeem_desktop.denoising import denoising_bindings
from redeem_desktop.gradient_dialog import GradientSetupDialog
from redeem_desktop.resource_dialog import ResourceManager
from test_desktop import write_mrd1


def wait_for(qt, finished):
    deadline = monotonic() + 5
    while not finished() and monotonic() < deadline:
        qt.processEvents()
        sleep(.01)
    assert finished()


def test_numeric_controls_use_decimal_points_with_a_comma_system_locale():
    qt = QApplication.instance() or QApplication([])
    original_locale = QLocale()
    dialogs = []
    try:
        QLocale.setDefault(QLocale("es_ES"))
        assert QLocale().decimalPoint() == ","
        set_numeric_locale()
        gradient = GradientSetupDialog(None, None, ISMRMRD_FILTER)
        comsol = COMSOLImportDialog(None)
        dialogs.extend((gradient, comsol))
        gain, shifts = gradient.channels[0][2:]
        for field in (gain, *shifts, comsol.spacing, comsol.radius):
            field.setValue(1.25)
            assert "." in field.cleanText() and "," not in field.cleanText()
        gain.lineEdit().setText("1.234")
        gain.interpretText()
        assert gain.value() == 1.234
        shifts[0].lineEdit().setText("-2.5")
        shifts[0].interpretText()
        assert shifts[0].value() == -2.5
        qt.processEvents()
    finally:
        for dialog in dialogs:
            dialog.close()
        QLocale.setDefault(original_locale)


def test_enlarge_viewer_mirrors_both_directions_and_refreshes_tiles(tmp_path):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "cache")
    path = write_mrd1(tmp_path / "input.h5")
    source = workspace.fft(workspace.open_mrd1(path), panel.cache)
    panel._restore(source, (workspace.View("K-space", 3), workspace.View("Image", 3)))
    panel.show()
    qt.processEvents()
    try:
        QTest.mouseClick(panel.enlarge_viewer_button, Qt.LeftButton)
        qt.processEvents()
        window = panel.viewer_window
        assert window.isVisible() and window.isMaximized() and not window.isModal()
        mirror = panel.viewer_mirror
        assert len(mirror.tiles) == len(panel.tiles) == 2
        assert panel.tiles[1].canvas.raster == mirror.tiles[1].canvas.raster
        mirror.tiles[0].slider.setValue(5)
        assert [tile.slider.value() for tile in (*panel.tiles, *mirror.tiles)] == [5, 5, 5, 5]
        mirror.tiles[1].link.setChecked(False)
        panel.tiles[1].slider.setValue(2)
        assert [tile.slider.value() for tile in (*panel.tiles, *mirror.tiles)] == [5, 2, 5, 2]
        assert not panel.tiles[1].link.isChecked() and not mirror.tiles[1].link.isChecked()

        selector = mirror.tiles[1].display.selectors["domain"]
        selector.activated.emit(selector.findData("kspace"))
        panel.tiles[1].display.sliders["brightness"].setValue(44)
        wait_for(qt, lambda: not panel.display_pending)
        assert panel.views[1].display_domain == "kspace"
        assert mirror.tiles[1].display.sliders["brightness"].value() == 44
        assert mirror.tiles[1].canvas.raster == panel.tiles[1].canvas.raster
        assert not mirror.tiles[1].canvas.raster.isNull()

        assert panel.pin("Image", add_copy=True)
        assert len(mirror.tiles) == len(panel.tiles) == 3
        QTest.mouseClick(mirror.tiles[1].remove, Qt.LeftButton)
        assert len(mirror.tiles) == len(panel.tiles) == 2
        panel.open_viewer()
        assert panel.viewer_window is window
        window.close()
        qt.processEvents()
        assert panel.viewer_window is None and len(panel.tiles) == 2
        panel.open_viewer()
        assert panel.viewer_window is not window and len(panel.viewer_mirror.tiles) == 2
        panel.clear_views()
        assert not panel.viewer_mirror.tiles and not panel.tiles
    finally:
        panel.allow_close = True
        panel.close()


def test_resource_manager_adds_tools_to_one_machine_and_checks_saved_access(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    profile = tmp_path / "profiles.json"
    monkeypatch.setenv("REDEEM_RESOURCE_PROFILES", str(profile))
    monkeypatch.setenv("REDEEM_RESOURCE_CATALOGUES", "[]")
    store = ProfileStore(profile)
    reports = AccessReportStore(tmp_path / "reports")
    checked = []

    def probe(choice, *, cancel):
        checked.append(choice.operation)
        return check_access(choice, cancel=cancel, runner=lambda *args, **kwargs: ProbeOutput("failed"))

    dialog = ResourceManager(store=store, reports=reports, probe=probe)
    dialog.show()
    try:
        assert not profile.exists()
        assert dialog.tree.topLevelItem(0).text(0) == "This computer"

        pick = {"Add resource": "SSH computer", "Add tool": "BART"}
        monkeypatch.setattr(QInputDialog, "getItem", lambda parent, title, *args, **kwargs: (pick[title], True))

        def fill(button, values, *, configure=lambda _: None):
            failures = []

            def save():
                form = QApplication.activeModalWidget()
                try:
                    edits = {field.accessibleName(): field for field in form.findChildren(QLineEdit)}
                    for title, value in values.items():
                        edits[title].setText(value)
                    configure(form)
                    form.findChild(QDialogButtonBox).button(QDialogButtonBox.Save).click()
                    assert not form.isVisible(), form.error.text()
                except Exception as error:
                    failures.append(error)
                    form.reject()

            QTimer.singleShot(25, save)
            QTest.mouseClick(button, Qt.LeftButton)
            if failures:
                raise failures[0]

        fill(dialog.add_resource, {"Name": "Test workstation", "SSH hostname": "workstation.example"})
        fill(dialog.add_tool, {"Executable or launcher": "/usr/bin/bart", "SSH username": "operator"})
        assert len(workspace.bart_bindings()) == 1
        assert dialog.tree.currentItem().text(0) == "BART · GPU"
        assert checked == []

        pick["Add tool"] = "SNRAware"
        fill(dialog.add_tool, {
            "Executable or launcher": "/opt/snraware/run",
            "Remote source folder": "/opt/snraware/source",
            "Source commit (40 hex)": "a" * 40,
            "Remote model file": "/opt/snraware/models/small.pt",
            "Model SHA-256 (64 hex)": "b" * 64,
        })
        records = store.load().records
        assert len([record for record in records if record["record_type"] == "resource"]) == 1
        assert len([record for record in records if record["record_type"] == "auth"]) == 1
        assert len(denoising_bindings()["snraware_public"]) == 1
        assert dialog.tree.currentItem().parent().childCount() == 2

        QTest.mouseClick(dialog.check, Qt.LeftButton)
        wait_for(qt, lambda: dialog.future is None)
        assert checked == ["snraware_public"]
        assert reports.latest(dialog._selected()["id"], "snraware_public") is not None

        pick["Add resource"] = "Tyger service"
        fill(dialog.add_resource, {"Name": "Test Tyger", "Service URL": "https://tyger.example"})
        fill(dialog.add_tool, {
            "Container image / digest": "registry.example/snraware:release",
            "Model SHA-256 (64 hex)": "c" * 64,
            "Model path inside container": "/models/private.pt",
            "Python path inside container": "/opt/venv/bin/python",
        })
        assert len(denoising_bindings()["snraware"]) == 1
        assert checked == ["snraware_public"]
    finally:
        dialog.close()
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_getting_started_opens_offline_from_an_empty_workspace(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "cache")
    panel.resize(panel.minimumSize())
    panel.show()
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    try:
        launch = panel.findChild(QPushButton, "gettingStarted")
        assert launch.text() == "Getting started" and launch.isVisible() and launch.isEnabled()
        assert launch.geometry().left() > panel.enlarge_viewer_button.geometry().right()
        assert launch.geometry().bottom() < panel.viewer_scroll.geometry().top()
        assert panel.centralWidget().rect().contains(launch.geometry())
        QTest.mouseClick(launch, Qt.LeftButton)
        qt.processEvents()
        guide = panel.input_guide_window
        browser = guide.browser
        entry = browser.source()
        assert guide.windowTitle() == "Getting started with REDEEM"
        assert guide.isVisible() and not guide.isModal() and browser.isReadOnly()
        assert entry.isLocalFile() and entry.fileName() == "INPUTS.md"
        assert browser.toPlainText().startswith("Open MRI data in REDEEM")
        assert "MRD2 stream (.mrd)" in browser.toPlainText()
        assert "If your data comes from MaRGE, click k-space" in browser.toPlainText()
        assert "Technical input requirements" in browser.toPlainText()
        assert "Compute resources" in browser.toPlainText()
        assert "Prepare an EM setup" in browser.toPlainText()
        assert panel.input_folder is None and not opened

        back = next(button for button in guide.findChild(QDialogButtonBox).buttons() if button.text() == "Back")
        browser.anchorClicked.emit(QUrl("RESOURCES.md"))
        assert browser.source().fileName() == "RESOURCES.md"
        assert "Check access" in browser.toPlainText()
        QTest.mouseClick(back, Qt.LeftButton)
        assert browser.source() == entry
        browser.anchorClicked.emit(QUrl("EM.md"))
        assert "Prepare SPDS setup" in browser.toPlainText()
        assert "B0_setup.h5" in browser.toPlainText()
        browser.anchorClicked.emit(QUrl("EM_SETUP_FORMAT.md"))
        assert browser.toPlainText().startswith("Registered B0 map and acquisition details")
        assert "effective_readout_times_s" in browser.toPlainText()
        QTest.mouseClick(back, Qt.LeftButton)
        QTest.mouseClick(back, Qt.LeftButton)
        assert browser.source() == entry and not opened

        browser.anchorClicked.emit(QUrl("INPUT_FORMATS.md"))
        technical = browser.source()
        assert technical.fileName() == "INPUT_FORMATS.md"
        assert "B0 distortion correction" in browser.toPlainText()
        assert "picker starts beside the linked source" in browser.toPlainText()
        assert "<table" in browser.toHtml()

        browser.anchorClicked.emit(QUrl("EM_SETUP_FORMAT.md#acquisition-details-json"))
        assert browser.source().fileName() == "EM_SETUP_FORMAT.md"
        assert browser.textCursor().block().text() == "Acquisition details (.json)"
        QTest.mouseClick(back, Qt.LeftButton)
        assert browser.source() == technical
        QTest.mouseClick(back, Qt.LeftButton)
        assert browser.source() == entry

        url = "https://ismrmrd.readthedocs.io/en/stable/overview.html"
        browser.anchorClicked.emit(QUrl(url))
        assert opened == [url] and browser.source() == entry

        browser.anchorClicked.emit(QUrl("README.md#authors-contact-and-licensing"))
        assert browser.textCursor().block().text() == "Authors, contact and licensing"
        assert "REDEEM was conceived and created by Joseba Alonso and Teresa Guallart-Naval." in browser.toPlainText()
        email = "mailto:joseba.alonso@i3m.upv.es"
        browser.anchorClicked.emit(QUrl(email))
        assert opened == [url, email] and browser.source().fileName() == "README.md"
        QTest.mouseClick(back, Qt.LeftButton)
        assert browser.source() == entry
        guide.close()
        QTest.mouseClick(launch, Qt.LeftButton)
        assert panel.input_guide_window is guide and guide.isVisible()
        assert panel.workspace is None and not panel.dirty
    finally:
        if panel.prepare_data_window:
            panel.prepare_data_window.close()
        panel.allow_close = True
        panel.close()
        qt.processEvents()
