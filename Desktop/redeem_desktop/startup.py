"""Show launch feedback before loading the Desktop workflow."""

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox

from .appearance import STYLE, set_numeric_locale


def main():
    app = QApplication(sys.argv)
    set_numeric_locale()
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    starting = QLabel("Starting REDEEM…", None, Qt.SplashScreen)
    starting.setAccessibleName("REDEEM startup")
    starting.setAlignment(Qt.AlignCenter)
    starting.setStyleSheet("background: #f7f6f2; border: 1px solid #cbd6d2;")
    starting.resize(265, 76)
    starting.show()
    app.processEvents()

    try:
        from .app import FrontPanel, local_cache

        panel = FrontPanel(local_cache())
        panel.show()
    except Exception as error:
        starting.hide()
        QMessageBox.critical(None, "REDEEM startup", f"REDEEM could not start.\n\n{error}")
        return 1
    starting.close()
    return app.exec()
