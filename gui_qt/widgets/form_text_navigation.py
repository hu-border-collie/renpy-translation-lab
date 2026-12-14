"""Keyboard navigation for multiline fields embedded in scrollable forms."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QTimer
from PySide6.QtWidgets import QPlainTextEdit, QScrollArea, QTextEdit, QWidget


class FormTextNavigation(QObject):
    """Keep a focused form editor or its insertion point visible in the outer page."""

    def __init__(self, editor: QTextEdit | QPlainTextEdit) -> None:
        super().__init__(editor)
        editor.setTabChangesFocus(True)
        editor.installEventFilter(self)
        self._page: QScrollArea | None = None
        # Let Qt finish scrolling the text and handling the focus change first.
        self._reveal_timer = QTimer(self)
        self._reveal_timer.setSingleShot(True)
        self._reveal_timer.timeout.connect(self._reveal_in_page)
        editor.cursorPositionChanged.connect(self._reveal_timer.start)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.parent():
            if event.type() == QEvent.Type.FocusIn:
                page = watched.parent()
                while page is not None and not isinstance(page, QScrollArea):
                    page = page.parent()
                if page is not None:
                    self._page = page
                    page.viewport().installEventFilter(self)
                    self._reveal_timer.start()
            elif event.type() == QEvent.Type.FocusOut and self._page is not None:
                self._page.viewport().removeEventFilter(self)
                self._page = None
        elif event.type() == QEvent.Type.Resize:
            self._reveal_timer.start()
        return False

    def _reveal_in_page(self) -> None:
        page = self._page
        editor = self.parent()
        if page is None or not isinstance(editor, (QTextEdit, QPlainTextEdit)):
            return
        if not editor.hasFocus() or not editor.isVisible():
            return

        editor.ensureCursorVisible()
        # ensureWidgetVisible(QTextEdit) can target just the input method cursor.
        # Show the entire field when it fits, otherwise follow the insertion point.
        viewport = page.viewport()
        target: QWidget = editor
        rect = editor.rect()
        if rect.height() > viewport.height():
            target, rect = editor.viewport(), editor.cursorRect()
        top = target.mapTo(viewport, rect.topLeft()).y()
        space = viewport.height() - rect.height()
        padding = min(8, space // 2)
        bar = page.verticalScrollBar()
        if top < padding:
            bar.setValue(bar.value() + top - padding)
        elif top + padding > space:
            bar.setValue(bar.value() + top + padding - space)
