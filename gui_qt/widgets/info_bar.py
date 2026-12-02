"""Fluent 2 styled InfoBar widget for inline page and writeback feedback."""
from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOption,
    QVBoxLayout,
    QWidget,
)

from gui_qt.user_copy import INFO_BAR_COPY

INFO_BAR_GLYPHS: dict[str, str] = {
    "info": "i",
    "success": "✓",
    "warning": "!",
    "danger": "×",
}


def normalize_info_bar_tone(tone: str | None) -> str:
    """Normalize a banner tone string onto ``info|success|warning|danger``."""
    cleaned = str(tone or "").strip().lower()
    if cleaned == "error":
        return "danger"
    if cleaned in INFO_BAR_GLYPHS:
        return cleaned
    return "info"


def _repolish(widget: QWidget) -> None:
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)


class GlyphBadgeLabel(QLabel):
    """QLabel badge that draws a vector checkmark when displaying ``✓``.

    Avoids missing-glyph tofu boxes on environments whose UI font lacks U+2713
    while preserving ``label.text() == "✓"`` and QSS pill background/color.
    """

    def paintEvent(self, event) -> None:  # noqa: N802 — Qt override
        if self.text() != "✓":
            super().paintEvent(event)
            return
        painter = QPainter(self)
        opt = QStyleOption()
        opt.initFrom(self)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, opt, painter, self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fg_color = self.palette().color(self.foregroundRole())
        pen = QPen(
            fg_color,
            1.8,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        painter.drawPolyline(
            [
                QPointF(cx - 3.6, cy + 0.2),
                QPointF(cx - 1.0, cy + 2.8),
                QPointF(cx + 3.8, cy - 2.6),
            ]
        )
        painter.end()


class InfoBar(QFrame):
    """Compact Fluent 2 InfoBar with severity icon, title, body, and actions."""

    action_clicked = Signal()
    closed = Signal()

    def __init__(
        self,
        message: str = "",
        *,
        title: str = "",
        tone: str = "info",
        action_text: str = "",
        closable: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("infoBar", True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(10)

        self.icon_label = GlyphBadgeLabel("")
        self.icon_label.setObjectName("info_bar_icon")
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon_label.setFixedSize(18, 18)
        root.addWidget(self.icon_label, 0, Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self.title_label = QLabel("")
        self.title_label.setObjectName("info_bar_title")
        self.title_label.setWordWrap(True)
        self.title_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        text_col.addWidget(self.title_label)

        self.body_label = QLabel("")
        self.body_label.setObjectName("info_bar_body")
        self.body_label.setWordWrap(True)
        self.body_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        self.body_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        text_col.addWidget(self.body_label)
        root.addLayout(text_col, 1)

        self.action_button = QPushButton("")
        self.action_button.setObjectName("info_bar_action_btn")
        self.action_button.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )
        self.action_button.clicked.connect(self.action_clicked.emit)
        root.addWidget(self.action_button, 0, Qt.AlignmentFlag.AlignVCenter)

        self.close_button = QPushButton("×")
        self.close_button.setObjectName("info_bar_close_btn")
        self.close_button.setFixedSize(24, 24)
        self.close_button.setAccessibleName(INFO_BAR_COPY["close_accessible_name"])
        self.close_button.setToolTip(INFO_BAR_COPY["close_tooltip"])
        self.close_button.clicked.connect(self._on_close_clicked)
        root.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignTop)

        self.set_closable(closable)
        self.set_content(
            message,
            title=title,
            tone=tone,
            action_text=action_text,
        )

    def tone(self) -> str:
        """Return the normalized InfoBar severity tone."""
        return normalize_info_bar_tone(str(self.property("tone") or "info"))

    def set_tone(self, tone: str) -> None:
        """Update the severity tone and refresh QSS styling."""
        normalized = normalize_info_bar_tone(tone)
        self.setProperty("tone", normalized)
        self.icon_label.setText(INFO_BAR_GLYPHS[normalized])
        self.icon_label.setProperty("tone", normalized)
        _repolish(self)
        _repolish(self.icon_label)

    def title(self) -> str:
        """Return the InfoBar heading text."""
        return self.title_label.text()

    def setTitle(self, title: str) -> None:  # noqa: N802 — Qt naming parity
        """Set the InfoBar heading text and hide the label when empty."""
        cleaned = str(title or "").strip()
        self.title_label.setText(cleaned)
        self.title_label.setVisible(bool(cleaned))

    def text(self) -> str:
        """Return body text (or combined title and body) for QLabel parity."""
        title_text = self.title_label.text().strip()
        body_text = self.body_label.text().strip()
        if title_text and body_text:
            return f"{title_text}\n{body_text}"
        return body_text or title_text

    def setText(self, text: str) -> None:  # noqa: N802 — Qt naming parity
        """Set the InfoBar body text."""
        cleaned = str(text or "").strip()
        self.body_label.setText(cleaned)
        self.body_label.setVisible(bool(cleaned))
        self.updateGeometry()

    def wordWrap(self) -> bool:  # noqa: N802 — Qt naming parity
        """Return whether the InfoBar body wraps across lines."""
        return self.body_label.wordWrap()

    def setWordWrap(self, enabled: bool) -> None:  # noqa: N802 — Qt naming parity
        """Enable or disable wrapping on both title and body labels."""
        self.title_label.setWordWrap(bool(enabled))
        self.body_label.setWordWrap(bool(enabled))
        self.updateGeometry()

    def set_action(self, text: str, *, enabled: bool = True) -> None:
        """Show or hide the optional action button."""
        cleaned = str(text or "").strip()
        self.action_button.setText(cleaned)
        self.action_button.setEnabled(bool(enabled) and bool(cleaned))
        self.action_button.setVisible(bool(cleaned))
        self.updateGeometry()

    def set_closable(self, closable: bool) -> None:
        """Show or hide the dismiss button."""
        self.close_button.setVisible(bool(closable))
        self.updateGeometry()

    def set_content(
        self,
        message: str,
        *,
        title: str = "",
        tone: str | None = None,
        action_text: str | None = None,
        action_enabled: bool = True,
    ) -> None:
        """Update title, message, severity tone, and action button together."""
        if tone is not None:
            self.set_tone(tone)
        self.setTitle(title)
        self.setText(message)
        if action_text is not None:
            self.set_action(action_text, enabled=action_enabled)
        self.updateGeometry()

    def _on_close_clicked(self) -> None:
        self.setVisible(False)
        self.closed.emit()
