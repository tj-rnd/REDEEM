"""DE directs connection setup to Compute resources without applying its draft."""

from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication

from redeem_desktop import app
from redeem_desktop.denoising import DenoisingSettings
from redeem_desktop.denoising_dialog import DenoisingDialog


def test_automatic_background_tooltip_explains_linked_noise():
    qt = QApplication.instance() or QApplication([])
    dialog = DenoisingDialog(None, DenoisingSettings(normalization="auto"), {}, False, "roi")
    try:
        assert dialog.normalization.currentText() == "Automatic · Estimate from image background"
        tooltip = dialog.normalization.toolTip()
        assert "Linked noise measurements were detected." in tooltip
        assert "estimates noise from the image background for this reconstruction method" in tooltip
        dialog.normalization.setCurrentIndex(dialog.normalization.findData("roi"))
        assert "Linked noise measurements were detected." not in dialog.normalization.toolTip()
    finally:
        dialog.close()
        qt.processEvents()


def test_bart_can_select_fft_profile_and_scale_only():
    qt = QApplication.instance() or QApplication([])
    dialog = DenoisingDialog(None, DenoisingSettings(normalization="auto"), {}, False, "roi",
                            noise_reference=True)
    try:
        assert dialog.normalization.currentText() == "Automatic · Estimate from image background"
        assert dialog.normalization.findData("readouts") == -1
        assert dialog.normalization.findData("noise_reference") == -1
        profile_index = dialog.normalization.findData("noise_profile_reference")
        assert profile_index != -1
        dialog.normalization.setCurrentIndex(profile_index)
        assert dialog.normalization.currentText() == "Noise measurements · FFT profile and scale"
        assert "fitted FFT readout profile" in dialog.normalization.toolTip()
        dialog.edge_rolloff.setChecked(True)
        dialog.apply()
        assert dialog.settings.normalization == "noise_profile_reference" and dialog.settings.include_edge_rolloff
    finally:
        dialog.close()
        qt.processEvents()


@pytest.mark.parametrize(("profile_available", "draft_mode"), (
    (True, "noise_profile_reference"),
    (False, "auto"),
))
def test_editing_saved_scalar_normalization_offers_a_replacement(profile_available, draft_mode):
    qt = QApplication.instance() or QApplication([])
    legacy = DenoisingSettings(normalization="noise_reference")
    dialog = DenoisingDialog(None, legacy, {}, False, "off", noise_reference=profile_available)
    try:
        assert dialog.normalization.findData("noise_reference") == -1
        assert dialog.normalization.currentData() == draft_mode
        assert dialog.settings == legacy
        dialog.reject()
        assert dialog.settings == legacy
    finally:
        dialog.close()
        qt.processEvents()


@pytest.mark.parametrize("profile_saved", (True, False))
def test_de_returns_to_its_draft_after_connection_setup(tmp_path, monkeypatch, profile_saved):
    qt = QApplication.instance() or QApplication([])
    panel = app.FrontPanel(tmp_path / "work")
    original = DenoisingSettings(normalization="off", threads=6, include_edge_rolloff=False)
    panel.de_settings = original

    candidate = SimpleNamespace(
        model_name="small",
        label="Research workstation",
        binding={"id": "site-snraware"},
        provenance=lambda: {"configuration_sha256": "a" * 64},
    )
    settings_dialogs = []
    opened = []

    def connect_snraware():
        assert settings_dialogs[0].result() == DenoisingDialog.ConnectSNRAware
        assert panel.de_settings == original
        opened.append("connect")

    def open_resources():
        opened.append("open")
        return SimpleNamespace(connect_snraware=connect_snraware)

    def bindings():
        configured = profile_saved and "connect" in opened
        return {"snraware": (), "snraware_public": (candidate,) if configured else ()}

    def show_settings(dialog):
        if not settings_dialogs:
            settings_dialogs.append(dialog)
            assert not dialog.connect_snraware.isHidden()
            assert dialog.normalization.currentData() == "off"
            assert dialog.edge_rolloff.isEnabled()
            assert not dialog.edge_rolloff.isChecked()
            dialog.normalization.setCurrentIndex(dialog.normalization.findData("roi"))
            dialog.threads.setValue(8)
            dialog.edge_rolloff.setChecked(True)
            dialog.connect_snraware.click()
        else:
            assert settings_dialogs == [dialog]
            assert opened == ["open", "connect"]
            assert panel.de_settings == original
            assert not panel.dirty
            assert dialog.method.currentData() == "bm4d"
            assert dialog.normalization.currentData() == "roi"
            assert dialog.threads.value() == 8
            assert dialog.edge_rolloff.isChecked()
            assert dialog.connect_snraware.isHidden() == profile_saved
            if profile_saved:
                dialog.method.setCurrentIndex(dialog.method.findData("snraware_public"))
                assert dialog.binding.currentData() is candidate
                dialog.apply()
            else:
                assert dialog.method.findData("snraware_public") == -1
                dialog.reject()
        return dialog.result()

    monkeypatch.setattr(app, "denoising_bindings", bindings)
    monkeypatch.setattr(panel, "open_resources", open_resources)
    monkeypatch.setattr(DenoisingDialog, "exec", show_settings)

    try:
        panel.show_denoising_settings()
        assert opened == ["open", "connect"]
        if profile_saved:
            assert panel.de_settings == DenoisingSettings(
                "snraware_public", "roi", "site-snraware", "a" * 64, include_edge_rolloff=True,
            )
            assert panel.dirty
        else:
            assert panel.de_settings == original
            assert not panel.dirty
        assert panel.future is None
        assert panel.de_output is None
    finally:
        panel.allow_close = True
        panel.close()
        qt.processEvents()
