"""Fluent 2 flyout toast notification widget.

Provides compact success/warning/error flyout cards that slide in from the
bottom edge of a parent widget, cast a soft elevation shadow, and fade out
automatically.
"""

from __future__ import annotations

import re
from enum import Enum, auto
from weakref import WeakKeyDictionary

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    QRectF,
    QTimer,
    Qt,
)
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QWidget,
)

from gui_qt.appearance.motion import system_animations_enabled
from gui_qt.appearance.theme import (
    current_effective_theme,
    current_theme_tokens,
    qcolor_from_token,
)
from gui_qt.appearance.theme_helpers import THEME_DARK
from gui_qt.widgets.info_bar import GlyphBadgeLabel


class ToastStyle(Enum):
    """Notification severity styles."""

    SUCCESS = auto()
    WARNING = auto()
    ERROR = auto()


# ---------------------------------------------------------------------------
# Style tokens & glyph mappings
# ---------------------------------------------------------------------------

_ICON_TOKEN_KEYS: dict[ToastStyle, str] = {
    ToastStyle.SUCCESS: "toast_success_bg",
    ToastStyle.WARNING: "toast_warning_bg",
    ToastStyle.ERROR: "toast_error_bg",
}

_STYLE_PROPERTY_NAMES: dict[ToastStyle, str] = {
    ToastStyle.SUCCESS: "success",
    ToastStyle.WARNING: "warning",
    ToastStyle.ERROR: "error",
}

_ICON_TEXT: dict[ToastStyle, str] = {
    ToastStyle.SUCCESS: "✓",
    ToastStyle.WARNING: "!",
    ToastStyle.ERROR: "×",
}

# Strip caller-supplied status glyphs so we never show icon + message glyph twice.
_LEADING_STATUS_GLYPHS = re.compile(
    r"^\s*(?:(?:✓|✔|✕|✖|❌|⚠️?|✘)\s*)+",
)

_SLIDE_OFFSET_PX = 16
_FADE_DURATION_MS = 280
_SLIDE_DURATION_MS = 220
_CORNER_RADIUS = 8
_SHADOW_BLUR_RADIUS = 20
_SHADOW_OFFSET_Y = 4
_STACK_GAP_PX = 8
_ACTIVE_TOASTS: WeakKeyDictionary[QWidget, list[ToastNotification]] = WeakKeyDictionary()


class _ToastCard(QFrame):
    """Antialiased Fluent 2 card surface with 8px radius and 1px hairline border."""

    def __init__(self, owner: ToastNotification) -> None:
        super().__init__(owner)
        self._owner = owner
        self.setObjectName("toast_card")

    def paintEvent(self, event) -> None:  # noqa: N802 — Qt override
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, _CORNER_RADIUS, _CORNER_RADIUS)
        painter.fillPath(path, self._owner._bg_color)
        painter.strokePath(path, QPen(self._owner._border_color, 1))
        painter.end()


class ToastNotification(QWidget):
    """Fluent 2 floating flyout toast positioned at parent bottom center."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def show_toast(
        cls,
        parent: QWidget,
        message: str,
        style: ToastStyle = ToastStyle.SUCCESS,
        duration_ms: int = 2500,
    ) -> ToastNotification:
        """Create and show a floating flyout toast notification."""
        toast = cls(parent, message, style, duration_ms)
        toast.show()
        toast._start_animations()
        return toast

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def __init__(
        self,
        parent: QWidget,
        message: str,
        style: ToastStyle = ToastStyle.SUCCESS,
        duration_ms: int = 2500,
    ) -> None:
        super().__init__(parent)
        self._style = style
        self._duration_ms = duration_ms
        self._is_dark = False
        self._bg_color = QColor()
        self._border_color = QColor()
        self._icon_color = QColor()
        self._fg_color = QColor()
        self._semantic_fg_color = QColor()
        self._shadow_color = QColor()

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._dismissing = False
        self._slide_anim: QPropertyAnimation | None = None
        self._fade_anim: QPropertyAnimation | None = None
        self._dismiss_timer: QTimer | None = None

        self._card = _ToastCard(self)
        self._shadow_effect = QGraphicsDropShadowEffect(self._card)
        self._shadow_effect.setBlurRadius(_SHADOW_BLUR_RADIUS)
        self._shadow_effect.setOffset(0, _SHADOW_OFFSET_Y)
        self._card.setGraphicsEffect(self._shadow_effect)

        self._setup_ui(message)
        self.refresh_theme()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_message(message: str) -> str:
        text = (message or "").strip()
        text = _LEADING_STATUS_GLYPHS.sub("", text).strip()
        return text

    def _setup_ui(self, message: str) -> None:
        """Build the outer shadow-padded container and inner flyout card."""
        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 8, 12, 16)
        outer.setSpacing(0)
        outer.addWidget(self._card)

        layout = QHBoxLayout(self._card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)

        self._icon_label = GlyphBadgeLabel(_ICON_TEXT[self._style])
        self._icon_label.setObjectName("toast_icon")
        self._icon_label.setProperty("toastStyle", _STYLE_PROPERTY_NAMES[self._style])
        self._icon_label.setFixedSize(20, 20)
        self._icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._icon_label, 0, Qt.AlignmentFlag.AlignVCenter)

        self._msg_label = QLabel(self._normalize_message(message))
        self._msg_label.setObjectName("toast_message")
        self._msg_label.setWordWrap(True)
        self._msg_label.setMaximumWidth(340)
        self._msg_label.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Minimum,
        )
        layout.addWidget(self._msg_label, 1)

        self.adjustSize()
        width = min(max(self.sizeHint().width(), 184), 444)
        self.setFixedWidth(width)
        self.adjustSize()

    # ------------------------------------------------------------------
    # Theme refresh
    # ------------------------------------------------------------------

    def refresh_theme(self) -> None:
        """Refresh card fill, hairline border, tinted icon, and elevation shadow."""
        self._is_dark = current_effective_theme(self) == THEME_DARK
        tokens = current_theme_tokens(self)
        self._bg_color = QColor(tokens["toast_surface_bg"])
        self._border_color = QColor(tokens["toast_border"])
        self._icon_color = QColor(tokens[_ICON_TOKEN_KEYS[self._style]])
        self._fg_color = QColor(tokens["toast_fg"])
        self._semantic_fg_color = QColor(tokens["fg_on_semantic"])
        self._shadow_color = qcolor_from_token(tokens["toast_shadow"])

        self._shadow_effect.setColor(self._shadow_color)

        msg_palette = self._msg_label.palette()
        msg_palette.setColor(QPalette.ColorRole.WindowText, self._fg_color)
        self._msg_label.setPalette(msg_palette)

        self._card.update()
        self.update()

    # ------------------------------------------------------------------
    # Positioning & animations
    # ------------------------------------------------------------------

    def _position_at_bottom_center(self) -> QPoint:
        """Position the flyout above the bottom center, stacked above active siblings."""
        parent = self.parentWidget()
        if parent is None:
            return QPoint(0, 0)

        parent_rect = parent.rect()
        x = parent_rect.center().x() - self.width() // 2
        offset_y = 0
        for sibling in _ACTIVE_TOASTS.get(parent, ()):
            if sibling is self:
                break
            offset_y += sibling.height() + _STACK_GAP_PX
        y = parent_rect.bottom() - self.height() - 24 - offset_y
        return parent.mapToGlobal(QPoint(x, y))

    @classmethod
    def _register_toast(cls, toast: ToastNotification) -> None:
        parent = toast.parentWidget()
        if parent is None:
            return
        stack = _ACTIVE_TOASTS.setdefault(parent, [])
        if toast not in stack:
            stack.append(toast)

    @classmethod
    def _unregister_toast(cls, toast: ToastNotification) -> None:
        parent = toast.parentWidget()
        if parent is None:
            return
        stack = _ACTIVE_TOASTS.get(parent)
        if not stack:
            return
        try:
            stack.remove(toast)
        except ValueError:
            return
        if not stack:
            _ACTIVE_TOASTS.pop(parent, None)
            return
        for remaining in list(stack):
            try:
                # An in-flight entrance would otherwise restore the old stack position.
                if remaining._slide_anim is not None:
                    remaining._slide_anim.stop()
                remaining.move(remaining._position_at_bottom_center())
            except RuntimeError:
                continue

    def _start_animations(self) -> None:
        """Start slide-up entrance and schedule auto-dismiss fade-out."""
        self._register_toast(self)
        final_pos = self._position_at_bottom_center()
        self.setWindowOpacity(1.0)

        if system_animations_enabled():
            start_pos = QPoint(final_pos.x(), final_pos.y() + _SLIDE_OFFSET_PX)
            self.move(start_pos)

            self._slide_anim = QPropertyAnimation(self, b"pos", self)
            self._slide_anim.setStartValue(start_pos)
            self._slide_anim.setEndValue(final_pos)
            self._slide_anim.setDuration(_SLIDE_DURATION_MS)
            self._slide_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._slide_anim.start()
        else:
            self._slide_anim = None
            self.move(final_pos)

        self._dismiss_timer = QTimer(self)
        self._dismiss_timer.setSingleShot(True)
        self._dismiss_timer.setInterval(self._duration_ms)
        self._dismiss_timer.timeout.connect(self._start_fade_out)
        self._dismiss_timer.start()

    def enterEvent(self, event) -> None:  # noqa: N802
        if self._dismiss_timer is not None and self._dismiss_timer.isActive():
            self._dismiss_timer.stop()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if not self._dismissing and self._dismiss_timer is not None:
            self._dismiss_timer.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._start_fade_out()
            event.accept()
            return
        super().mousePressEvent(event)

    def _start_fade_out(self) -> None:
        """Fade window opacity out cleanly without displacing card drop shadow."""
        if self._dismissing:
            return
        self._dismissing = True
        if self._dismiss_timer is not None:
            self._dismiss_timer.stop()
        if not system_animations_enabled():
            self._fade_anim = None
            self._on_fade_finished()
            return
        self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_anim.setStartValue(1.0)
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.setDuration(_FADE_DURATION_MS)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.InQuad)
        self._fade_anim.finished.connect(self._on_fade_finished)
        self._fade_anim.start()

    def _on_fade_finished(self) -> None:
        """Close and delete once fade-out completes."""
        self._unregister_toast(self)
        self.close()
        self.deleteLater()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._unregister_toast(self)
        super().closeEvent(event)
