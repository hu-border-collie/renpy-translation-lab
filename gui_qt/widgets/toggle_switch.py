"""Fluent 2 animated ToggleSwitch widget subclassing QCheckBox.

Subclassing ``QCheckBox`` preserves compatibility with existing signal wiring,
``isinstance(..., QCheckBox)`` checks, ``SettingFieldLabel`` click forwarding,
and schema value readers while rendering a WinUI 3 pill switch.
"""
from __future__ import annotations

from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
)
from PySide6.QtGui import QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QSizePolicy, QWidget

from gui_qt.appearance.motion import system_animations_enabled
from gui_qt.appearance.theme import (
    current_theme_tokens,
    is_high_contrast_theme_active,
    qcolor_from_token,
)

_TRACK_WIDTH = 40
_TRACK_HEIGHT = 20
_TRACK_RADIUS = 10.0
_THUMB_DIAMETER = 12.0
_THUMB_HOVER_DIAMETER = 14.0
_THUMB_PRESSED_WIDTH = 16.0
_LABEL_GAP = 10
_FOCUS_PADDING = 2
_ANIM_DURATION_MS = 120


class ToggleSwitch(QCheckBox):
    """WinUI 3 / Fluent 2 pill toggle switch backed by ``QCheckBox`` semantics."""

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        show_state_label: bool = True,
    ) -> None:
        super().__init__(text, parent)
        self._show_state_label = bool(show_state_label)
        self._thumb_pos = 1.0 if self.isChecked() else 0.0
        self._hovered = False
        self._pressed = False
        self._anim: QPropertyAnimation | None = None
        self.setObjectName("toggle_switch")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.toggled.connect(self._on_toggled)

    def _get_thumb_position(self) -> float:
        return self._thumb_pos

    def _set_thumb_position(self, value: float) -> None:
        clamped = max(0.0, min(1.0, float(value)))
        if clamped != self._thumb_pos:
            self._thumb_pos = clamped
            self.update()

    thumbPosition = Property(float, _get_thumb_position, _set_thumb_position)

    def show_state_label(self) -> bool:
        """Return whether ``开`` / ``关`` is shown when label text is empty."""
        return self._show_state_label

    def _display_label(self) -> str:
        text = self.text()
        if text:
            return text
        if self._show_state_label:
            return "开" if self.isChecked() else "关"
        return ""

    def setChecked(self, checked: bool) -> None:  # noqa: N802
        """Settings reloads use QSignalBlocker, so toggled may never arrive."""
        super().setChecked(checked)
        if self.signalsBlocked():
            if self._anim is not None:
                self._anim.stop()
                self._anim = None
            self._set_thumb_position(float(self.isChecked()))

    def _on_toggled(self, checked: bool) -> None:
        target = 1.0 if checked else 0.0
        if self._anim is not None:
            self._anim.stop()
            self._anim = None
        if not self.isVisible() or not system_animations_enabled():
            self._set_thumb_position(target)
            return
        anim = QPropertyAnimation(self, b"thumbPosition", self)
        anim.setStartValue(self._thumb_pos)
        anim.setEndValue(target)
        anim.setDuration(_ANIM_DURATION_MS)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.finished.connect(self._clear_anim)
        self._anim = anim
        anim.start(QPropertyAnimation.DeletionPolicy.DeleteWhenStopped)

    def _clear_anim(self) -> None:
        self._anim = None

    def sizeHint(self) -> QSize:  # noqa: N802
        metrics = QFontMetrics(self.font())
        height = max(_TRACK_HEIGHT, metrics.height()) + _FOCUS_PADDING * 2 + 4
        width = _FOCUS_PADDING * 2 + _TRACK_WIDTH
        label = self.text()
        if label:
            width += _LABEL_GAP + metrics.horizontalAdvance(label) + 4
        elif self._show_state_label:
            state_w = max(
                metrics.horizontalAdvance("开"),
                metrics.horizontalAdvance("关"),
            )
            width += _LABEL_GAP + state_w + 4
        return QSize(width, height)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    def hitButton(self, pos: QPoint) -> bool:  # noqa: N802
        return self.rect().contains(pos)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self._pressed = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._pressed:
            self._pressed = False
            self.update()
        super().mouseReleaseEvent(event)

    def nextCheckState(self) -> None:  # noqa: N802
        self.setChecked(not self.isChecked())

    def paintEvent(self, event) -> None:  # noqa: N802
        if is_high_contrast_theme_active():
            super().paintEvent(event)
            return
        del event
        tokens = current_theme_tokens(self)
        enabled = self.isEnabled()
        checked = self.isChecked()

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect()
        track_x = float(_FOCUS_PADDING)
        track_y = (rect.height() - _TRACK_HEIGHT) / 2.0
        track_rect = QRectF(track_x, track_y, float(_TRACK_WIDTH), float(_TRACK_HEIGHT))

        if self.hasFocus() and enabled:
            focus_rect = track_rect.adjusted(
                -_FOCUS_PADDING + 0.5,
                -_FOCUS_PADDING + 0.5,
                _FOCUS_PADDING - 0.5,
                _FOCUS_PADDING - 0.5,
            )
            focus_pen = QPen(qcolor_from_token(tokens["focus_stroke_outer"]), 2.0)
            painter.setPen(focus_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(focus_rect, _TRACK_RADIUS + 2.0, _TRACK_RADIUS + 2.0)

        if checked:
            if not enabled:
                fill_color = qcolor_from_token(tokens["border_default"])
            elif self._hovered or self._pressed:
                fill_color = qcolor_from_token(tokens["accent_primary_hover"])
            else:
                fill_color = qcolor_from_token(tokens["accent_primary"])
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fill_color)
            painter.drawRoundedRect(track_rect, _TRACK_RADIUS, _TRACK_RADIUS)
            thumb_color = qcolor_from_token(
                tokens["fg_on_accent"] if enabled else tokens["fg_disabled"]
            )
        else:
            if not enabled:
                border_color = qcolor_from_token(tokens["border_default"])
                thumb_color = qcolor_from_token(tokens["fg_disabled"])
            elif self._hovered or self._pressed:
                border_color = qcolor_from_token(tokens["border_hover"])
                thumb_color = qcolor_from_token(tokens["fg_primary"])
            else:
                border_color = qcolor_from_token(tokens["border_input_bottom"])
                thumb_color = qcolor_from_token(tokens["fg_secondary"])
            painter.setPen(QPen(border_color, 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(
                track_rect.adjusted(0.5, 0.5, -0.5, -0.5),
                _TRACK_RADIUS - 0.5,
                _TRACK_RADIUS - 0.5,
            )

        if self._pressed and enabled:
            thumb_w = _THUMB_PRESSED_WIDTH
            thumb_h = _THUMB_DIAMETER
        elif self._hovered and enabled:
            thumb_w = _THUMB_HOVER_DIAMETER
            thumb_h = _THUMB_HOVER_DIAMETER
        else:
            thumb_w = _THUMB_DIAMETER
            thumb_h = _THUMB_DIAMETER

        inset = (_TRACK_HEIGHT - thumb_h) / 2.0
        travel = _TRACK_WIDTH - thumb_w - inset * 2.0
        thumb_x = track_x + inset + max(0.0, travel) * self._thumb_pos
        thumb_y = track_y + inset
        thumb_rect = QRectF(thumb_x, thumb_y, thumb_w, thumb_h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(thumb_color)
        painter.drawRoundedRect(thumb_rect, thumb_h / 2.0, thumb_h / 2.0)

        label = self._display_label()
        if label:
            painter.setFont(self.font())
            painter.setPen(
                qcolor_from_token(tokens["fg_primary"] if enabled else tokens["fg_disabled"])
            )
            label_x = int(track_x + _TRACK_WIDTH + _LABEL_GAP)
            label_rect = rect.adjusted(label_x, 0, -2, 0)
            painter.drawText(
                label_rect,
                Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignVCenter
                | Qt.TextFlag.TextSingleLine,
                label,
            )
        painter.end()
