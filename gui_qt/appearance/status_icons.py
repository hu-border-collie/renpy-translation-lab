"""Theme-aware vector marks for status labels and compact feedback icons."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QLabel, QStyle, QWidget

STATUS_ICONS: dict[str, str] = {
    "ready":   "✔",
    "done":    "✔",
    "safe":    "✔",
    "applied": "✔",
    "idle":    "●",
    "running": "🔄",
    "warning": "⚠",
    "stale":   "⚠",
    "waiting": "🕐",
    "warn":    "⚠",
    "blocked": "✖",
    "failed":  "✖",
    "block":   "✖",
    "unknown": "?",
}


# ── pure helper (works without PySide6) ─────────────────────────────
def format_status_text(status: str, text: str) -> str:
    """Return *text* prefixed with the status icon if one exists.

    The icon and text are separated by two spaces so that the glyph is
    visually distinct from the label.  If *status* has no registered icon
    the original *text* is returned unchanged.

    This function is intentionally free of any Qt imports so that it can
    be used in non-GUI contexts (CLI helpers, tests, etc.).
    """
    icon = STATUS_ICONS.get(status)
    if icon is None:
        return text
    return f"{icon}  {text}"


def paint_status_mark(painter: QPainter, glyph: str, rect: QRectF, color: QColor) -> None:
    """Draw the symbol in logical pixels without looking up a font glyph."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(rect.topLeft())
    painter.scale(rect.width() / 16, rect.height() / 16)
    painter.setPen(QPen(
        color, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin,
    ))

    def stroke(*points: tuple[float, float]) -> None:
        painter.drawPolyline([QPointF(x, y) for x, y in points])

    if glyph in ("✓", "✔"):
        stroke((2.5, 8), (6, 11.5), (13.5, 4))
    elif glyph in ("×", "✖"):
        stroke((4, 4), (12, 12))
        stroke((4, 12), (12, 4))
    elif glyph == "●":
        painter.setBrush(color)
        painter.drawEllipse(QPointF(8, 8), 3, 3)
    elif glyph == "🕐":
        painter.drawEllipse(QPointF(8, 8), 6, 6)
        stroke((8, 4.5), (8, 8), (10.5, 9.5))
    elif glyph == "🔄":
        painter.drawArc(QRectF(2, 2, 12, 12), 30 * 16, 285 * 16)
        stroke((9.5, 5), (13.5, 5), (13.5, 1))
    elif glyph == "i":
        painter.drawPoint(8, 3)
        stroke((8, 7), (8, 13))
    elif glyph in ("!", "⚠"):
        stroke((8, 3), (8, 9))
        painter.drawPoint(8, 13)
    elif glyph == "?":
        painter.drawArc(QRectF(5, 2, 6, 6), 180 * 16, -270 * 16)
        stroke((8, 8), (8, 9.5))
        painter.drawPoint(8, 13)
    painter.restore()


class StatusBadge(QLabel):
    """Keep the heading as plain text for accessibility and session snapshots."""

    def __init__(self, object_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(object_name)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setIndent(0)

    def set_status(self, status: str, text: str) -> None:
        """Update the heading, vector mark and QSS status together."""
        self.setText(text)
        self.setProperty("status", status)
        self.style().unpolish(self)
        self.style().polish(self)
        self.setContentsMargins(18 if status in STATUS_ICONS else 0, 0, 0, 0)
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        glyph = STATUS_ICONS.get(self.property("status"))
        if not glyph:
            return
        content = self.contentsRect()
        width = min(content.width(), self.fontMetrics().horizontalAdvance(self.text()))
        text_rect = QStyle.alignedRect(
            self.layoutDirection(), self.alignment(), QSize(width, content.height()), content,
        )
        rect = QRectF(text_rect.left() - 18, content.center().y() - 6.5, 14, 14)
        with QPainter(self) as painter:
            paint_status_mark(painter, glyph, rect, self.palette().color(self.foregroundRole()))
