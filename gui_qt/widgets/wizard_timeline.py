"""Custom QWidget representing a step-by-step progress timeline for the GUI.

Features:
- Dynamic step lists.
- Dynamically detected dark/light mode color scheme.
- Antialiased drawing of connecting tracks, node circles, checkmarks, and labels.
- Smooth pulsing glow animation for active steps.
"""
from __future__ import annotations

import math
from PySide6.QtCore import Qt, QTimer, QPoint, QPointF, QRect
from PySide6.QtGui import QHideEvent, QPainter, QColor, QPen, QBrush, QFont, QShowEvent
from PySide6.QtWidgets import QWidget

from gui_qt.appearance.font_helpers import UI_FONT_SIZE_BODY_PX, UI_FONT_SIZE_HINT_PX
from gui_qt.appearance.motion import system_animations_enabled
from gui_qt.appearance.theme import current_effective_theme, current_theme_tokens
from gui_qt.appearance.theme_helpers import THEME_DARK


def resolve_timeline_step_state(
    step_index: int,
    current_index: int,
    workflow_status: str,
) -> str:
    """Map a step index to a visual state for the workflow timeline."""
    if workflow_status == "done":
        return "success"
    if current_index == -1:
        return "pending"
    if step_index < current_index:
        return "success"
    if step_index == current_index:
        if workflow_status == "failed":
            return "failed"
        if workflow_status == "ready":
            return "ready"
        if workflow_status == "waiting":
            return "waiting"
        if workflow_status in {"warning", "stale"}:
            return "warning"
        return "running"
    return "pending"


class WizardTimeline(QWidget):
    """A horizontal progress timeline widget showing step nodes."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.steps: list[tuple[str, str]] = []  # list of (key, label)
        self.current_step_key: str | None = None
        self.status: str = "idle"  # idle, running, ready, done, failed, waiting, stale

        # Pulse animation state
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._on_anim_tick)
        self._anim_tick_count = 0

        self.setMinimumHeight(68)
        self.setMaximumHeight(80)

    def set_steps(self, steps: list[tuple[str, str]]) -> None:
        """Set the workflow steps. e.g. [('build', '准备'), ('submit', '提交')]"""
        self.steps = list(steps)
        self.update()

    def set_current_step(self, step_key: str | None, status: str = "running") -> None:
        """Set the currently active step key and its status."""
        self.current_step_key = step_key
        self.status = status
        self._sync_animation_timer()
        self.update()

    def _should_animate(self) -> bool:
        return (
            self.isVisible()
            and self.status in {"running", "waiting"}
            and system_animations_enabled()
        )

    def _sync_animation_timer(self) -> None:
        """Keep the pulse timer running only while the timeline is visible and active."""
        if self._should_animate():
            if not self._anim_timer.isActive():
                self._anim_timer.start(50)  # 20 FPS
        else:
            self._anim_timer.stop()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._sync_animation_timer()

    def hideEvent(self, event: QHideEvent) -> None:
        self._anim_timer.stop()
        super().hideEvent(event)

    def _on_anim_tick(self) -> None:
        self._anim_tick_count += 1
        self.update()

    def is_dark_mode(self) -> bool:
        """Return whether the widget currently resolves to the dark theme."""
        return current_effective_theme(self) == THEME_DARK

    def paintEvent(self, event) -> None:
        if not self.steps:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        width = self.width()
        n = len(self.steps)

        # Layout dimensions
        y_center = 22
        radius = 11
        spacing = width / n

        # Find current step index
        current_idx = -1
        if self.current_step_key is not None:
            for idx, (key, _) in enumerate(self.steps):
                if key == self.current_step_key:
                    current_idx = idx
                    break

        # Theme-based color palettes from design tokens
        is_dark = self.is_dark_mode()
        tokens = current_theme_tokens(self)
        glow_alpha = 75 if is_dark else 60

        color_pending_bg = QColor(tokens["timeline_pending_bg"])
        color_pending_border = QColor(tokens["timeline_pending_border"])
        color_pending_text = QColor(tokens["timeline_pending_fg"])

        color_active = QColor(tokens["timeline_active"])
        color_active_glow = QColor(tokens["timeline_active"])
        color_active_glow.setAlpha(glow_alpha)
        color_active_text = QColor(tokens["timeline_active_fg"])

        color_success = QColor(tokens["timeline_success"])
        color_success_text = QColor(tokens["timeline_success_fg"])

        color_failed = QColor(tokens["timeline_failed"])
        color_failed_text = QColor(tokens["timeline_failed_fg"])

        color_waiting = QColor(tokens["timeline_waiting"])
        color_waiting_glow = QColor(tokens["timeline_waiting"])
        color_waiting_glow.setAlpha(glow_alpha)
        color_waiting_text = QColor(tokens["timeline_waiting_fg"])
        color_on_accent = QColor(tokens["fg_on_accent"])

        def get_step_state(idx: int) -> str:
            return resolve_timeline_step_state(idx, current_idx, self.status)

        # 1. Draw connecting tracks (lines between steps)
        for i in range(n - 1):
            x1 = int(spacing * (i + 0.5))
            x2 = int(spacing * (i + 1.5))
            state_from = get_step_state(i)
            state_to = get_step_state(i + 1)

            # Determine track color
            if state_from == "success":
                if state_to == "running":
                    track_color = color_active
                elif state_to in {"waiting", "warning"}:
                    track_color = color_waiting
                elif state_to == "failed":
                    track_color = color_failed
                else:
                    track_color = color_success
            elif state_from == "running":
                track_color = color_active
            elif state_from in {"waiting", "warning"}:
                track_color = color_waiting
            elif state_from == "ready":
                track_color = color_success
            elif state_from == "failed":
                track_color = color_failed
            else:
                track_color = color_pending_border

            pen = QPen(
                track_color,
                2,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
            painter.setPen(pen)
            painter.drawLine(x1 + radius + 1, y_center, x2 - radius - 1, y_center)

        # 2. Draw nodes and text
        # Preserve the configured Fluent UI font family while using explicit px sizes.
        font_index = QFont(self.font())
        font_index.setPixelSize(UI_FONT_SIZE_HINT_PX)
        font_index.setWeight(QFont.Weight.DemiBold)

        font_label = QFont(self.font())
        font_label.setPixelSize(UI_FONT_SIZE_BODY_PX)
        font_label_bold = QFont(font_label)
        font_label_bold.setWeight(QFont.Weight.DemiBold)

        for i, (_, label) in enumerate(self.steps):
            x = int(spacing * (i + 0.5))
            state = get_step_state(i)

            # Choose colors based on state
            if state in {"success", "ready"}:
                bg_color = color_success
                border_color = color_success
                text_color = color_success_text
                num_color = color_on_accent
            elif state == "running":
                bg_color = color_active
                border_color = color_active
                text_color = color_active_text
                num_color = color_on_accent
            elif state in {"waiting", "warning"}:
                bg_color = color_waiting
                border_color = color_waiting
                text_color = color_waiting_text
                num_color = color_on_accent
            elif state == "failed":
                bg_color = color_failed
                border_color = color_failed
                text_color = color_failed_text
                num_color = color_on_accent
            else:
                bg_color = color_pending_bg
                border_color = color_pending_border
                text_color = color_pending_text
                num_color = color_pending_text

            # Draw glowing pulse rings for active cloud polling / running steps.
            if state in {"running", "waiting"}:
                glow_color = color_active_glow if state == "running" else color_waiting_glow
                pulse_val = (
                    abs(math.sin(self._anim_tick_count * 0.15))
                    if self._anim_timer.isActive()
                    else 0.0
                )
                glow_radius = radius + 1 + int(5 * pulse_val)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(glow_color))
                painter.drawEllipse(QPoint(x, y_center), glow_radius, glow_radius)

            # Draw outer circle border
            painter.setPen(QPen(border_color, 2))
            painter.setBrush(QBrush(bg_color))
            painter.drawEllipse(QPoint(x, y_center), radius, radius)

            # Draw number inside node circle
            painter.setFont(font_index)
            painter.setPen(QPen(num_color))
            if state == "success":
                check_pen = QPen(
                    num_color,
                    2.0,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
                painter.setPen(check_pen)
                painter.drawPolyline(
                    [
                        QPointF(x - 4.0, y_center + 0.3),
                        QPointF(x - 1.1, y_center + 3.2),
                        QPointF(x + 4.2, y_center - 3.0),
                    ]
                )
            else:
                painter.drawText(
                    QRect(x - radius, y_center - radius, radius * 2, radius * 2),
                    Qt.AlignmentFlag.AlignCenter,
                    str(i + 1),
                )

            # Draw label below the circle
            painter.setPen(QPen(text_color))
            if state in {"running", "waiting", "warning", "ready", "failed"}:
                painter.setFont(font_label_bold)
            else:
                painter.setFont(font_label)

            label_rect = QRect(x - int(spacing / 2), y_center + radius + 4, int(spacing), 20)
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label)

        painter.end()
