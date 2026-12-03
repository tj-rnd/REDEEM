"""Read the shared input guide inside the desktop application."""

from pathlib import Path
import re

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QTextCursor, QTextDocument
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout,
)


class InputGuide(QDialog):
    def __init__(self, parent, *, page="INPUTS.md", section=""):
        super().__init__(parent)
        self.setWindowTitle("Getting started with REDEEM" if page == "INPUTS.md" else "REDEEM input reference")
        self.resize(680, 390)
        self.setMinimumSize(460, 320)
        layout = QVBoxLayout(self)
        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(self._open_link)
        self.browser.sourceChanged.connect(self._show_heading)
        layout.addWidget(self.browser, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        back = buttons.addButton("Back", QDialogButtonBox.ActionRole)
        back.setEnabled(False)
        back.clicked.connect(self.browser.backward)
        self.browser.backwardAvailable.connect(back.setEnabled)
        buttons.rejected.connect(self.close)

        layout.addWidget(buttons)

        guide = Path(__file__).resolve().parents[1] / page
        if guide.is_file():
            source = QUrl.fromLocalFile(str(guide))
            if section:
                source.setFragment(section)
            self.browser.setSource(source, QTextDocument.MarkdownResource)
        else:
            self.browser.setPlainText(f"The guide page {page} is missing from this installation.")

    def _open_link(self, link):
        target = self.browser.source().resolved(link)
        if target.isLocalFile() and Path(target.toLocalFile()).suffix.lower() == ".md":
            self.browser.setSource(target, QTextDocument.MarkdownResource)
        elif target.isLocalFile() or target.scheme() in ("http", "https", "mailto"):
            QDesktopServices.openUrl(target)

    def _show_heading(self, source):
        heading = source.fragment()
        if not heading:
            return
        block = self.browser.document().begin()
        while block.isValid():
            if block.blockFormat().headingLevel():
                slug = re.sub(r"[^\w\s-]", "", block.text().lower()).strip().replace(" ", "-")
                if slug == heading:
                    self.browser.setTextCursor(QTextCursor(block))
                    self.browser.ensureCursorVisible()
                    return
            block = block.next()
