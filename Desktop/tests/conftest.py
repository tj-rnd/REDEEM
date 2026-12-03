"""Isolate Desktop viewer preferences from the user's settings."""

import pytest
from PySide6.QtCore import QSettings

from redeem_desktop import viewer_controls


@pytest.fixture(autouse=True)
def viewer_preferences(tmp_path, monkeypatch):
    path = tmp_path / "viewer.ini"
    monkeypatch.setattr(viewer_controls, "QSettings", lambda *args: QSettings(str(path), QSettings.IniFormat))
    return path
