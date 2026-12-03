"""Compact display menu shared by Viewer tiles and their enlarged views."""

from dataclasses import asdict
import json

from PySide6.QtCore import QSettings, QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QMenu, QPushButton, QSlider, QWidget, QWidgetAction,
)

from .viewer_display import COMPONENTS, DOMAINS, SCALES, ViewOrientation


ORIENTATION_SETTING = "viewer/orientation"


def load_viewer_orientation():
    """Read the user's default orientation for a new workspace."""
    settings = QSettings("REDEEM", "Desktop")
    try:
        return ViewOrientation(**json.loads(settings.value(ORIENTATION_SETTING, "{}")))
    except (TypeError, ValueError):
        return ViewOrientation()


def save_viewer_orientation(orientation):
    """Remember an explicit Viewer rotation, flip or reset."""
    settings = QSettings("REDEEM", "Desktop")
    settings.setValue(ORIENTATION_SETTING, json.dumps(asdict(orientation)))
    settings.sync()


# In Qt 6.10, QPushButton menu buttons use QMenu.popup without a nested event loop.
class OrientationMenu(QPushButton):
    def __init__(self, change):
        super().__init__("Rotate / flip")
        self.setAutoDefault(False)
        self.setToolTip("Change the display orientation of all Viewer tiles and remember it for new workspaces.")
        menu = QMenu(self)
        for title, transform in (
            ("Rotate left 90°", lambda orientation: orientation.rotate(-1)),
            ("Rotate right 90°", lambda orientation: orientation.rotate(1)),
            ("Flip horizontally", ViewOrientation.flip_horizontal),
            ("Flip vertically", ViewOrientation.flip_vertical),
        ):
            menu.addAction(title, lambda checked=False, transform=transform: change(transform))
        menu.addSeparator()
        menu.addAction("Reset orientation", lambda: change(lambda _: ViewOrientation()))
        self.setMenu(menu)


class DisplayMenu(QPushButton):
    def __init__(self, change):
        super().__init__("Display")
        self.setAutoDefault(False)
        popup = QMenu(self)
        form = QWidget(popup)
        form.setMinimumWidth(248)
        layout = QFormLayout(form)
        self.selectors = {}
        for name, options in (("domain", DOMAINS), ("component", COMPONENTS), ("scale", SCALES)):
            selector = QComboBox()
            for value, title in options.items():
                selector.addItem(title, value)
            selector.activated.connect(
                lambda i, name=name, selector=selector: change(**{name: selector.itemData(i)})
            )
            self.selectors[name] = selector
            self._add_row(layout, name.title(), selector)

        self.sliders = {}
        for name in ("brightness", "contrast"):
            slider = QSlider(Qt.Horizontal)
            slider.setRange(-100, 100)
            slider.valueChanged.connect(lambda value, name=name: change(**{name: value}))
            self.sliders[name] = slider
            self._add_row(layout, name.title(), slider)

        reset = QPushButton("Reset display")
        reset.clicked.connect(lambda: change(domain=None, component=None, scale=None, brightness=0, contrast=0))
        layout.addRow(reset)
        action = QWidgetAction(popup)
        action.setDefaultWidget(form)
        popup.addAction(action)
        self.setMenu(popup)

    @staticmethod
    def _add_row(layout, title, widget):
        widget.setAccessibleName(title)
        layout.addRow(title, widget)

    def sync(self, view):
        for name, selector in self.selectors.items():
            value = getattr(view, f"display_{name}")
            selector.setCurrentIndex(selector.findData(value))
        for name, slider in self.sliders.items():
            with QSignalBlocker(slider):
                slider.setValue(getattr(view, name))
        self.setToolTip(
            f"Display · {DOMAINS[view.display_domain]} · {COMPONENTS[view.display_component]} · {SCALES[view.display_scale]}"
        )
