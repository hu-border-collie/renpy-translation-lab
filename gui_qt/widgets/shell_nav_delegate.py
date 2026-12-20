"""Fluent NavigationView item delegate for the shell navigation rail."""
from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QModelIndex, QRect, QRectF, QSize, Qt, QVariantAnimation
from PySide6.QtGui import QFont, QIcon, QPainter, QPen
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem, QWidget

from gui_qt.appearance.font_helpers import UI_FONT_SIZE_BODY_PX, UI_FONT_SIZE_HINT_PX
from gui_qt.appearance.motion import system_animations_enabled
from gui_qt.appearance.theme import (
    current_theme_tokens,
    is_high_contrast_theme_active,
    qcolor_from_token,
)


class ShellNavItemDelegate(QStyledItemDelegate):
    """Paint Fluent section headers, labels, and the 3x16px active indicator pill."""

    INDICATOR_WIDTH = 3.0
    INDICATOR_HEIGHT = 16.0
    INDICATOR_RADIUS = 1.5
    INDICATOR_LEFT_INSET = 3.0
    INDICATOR_ANIM_MS = 150
    ROUTE_ITEM_HEIGHT = 36
    FIRST_SECTION_HEIGHT = 24
    SECTION_HEIGHT = 28
    COMPACT_FIRST_SECTION_HEIGHT = FIRST_SECTION_HEIGHT
    COMPACT_SECTION_HEIGHT = SECTION_HEIGHT
    ICON_SIZE = 20
    COMPACT_ICON_SIZE = ICON_SIZE
    ICON_LEFT_INSET = 10
    TEXT_LEFT_INSET = 40

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._compact = False
        self._animated_indicator_y: float | None = None
        self._indicator_anim: QVariantAnimation | None = None

    def animate_indicator(
        self,
        from_rect: QRect,
        to_rect: QRect,
        viewport: QWidget | None,
    ) -> None:
        """Smoothly glide the active indicator pill between two item rects."""
        if self._indicator_anim is not None:
            self._indicator_anim.stop()
            self._indicator_anim = None
        if (
            viewport is None
            or not system_animations_enabled()
            or not from_rect.isValid()
            or not to_rect.isValid()
            or from_rect.top() == to_rect.top()
        ):
            self._animated_indicator_y = None
            return
        start_y = from_rect.top() + (from_rect.height() - self.INDICATOR_HEIGHT) / 2.0
        end_y = to_rect.top() + (to_rect.height() - self.INDICATOR_HEIGHT) / 2.0
        self._animated_indicator_y = start_y

        anim = QVariantAnimation(self)
        anim.setStartValue(start_y)
        anim.setEndValue(end_y)
        anim.setDuration(self.INDICATOR_ANIM_MS)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        def _on_value(value: object) -> None:
            self._animated_indicator_y = float(value)
            viewport.update()

        def _on_finished() -> None:
            self._animated_indicator_y = None
            self._indicator_anim = None
            viewport.update()

        anim.valueChanged.connect(_on_value)
        anim.finished.connect(_on_finished)
        self._indicator_anim = anim
        anim.start(QVariantAnimation.DeletionPolicy.DeleteWhenStopped)

    def is_compact(self) -> bool:
        """Return whether the navigation rail is currently targeting compact mode."""
        return self._compact

    def set_compact(self, compact: bool) -> None:
        """Switch between expanded (icon + label) and compact (icon-only) modes."""
        self._compact = bool(compact)

    @staticmethod
    def is_section_index(index: QModelIndex) -> bool:
        """Return whether *index* represents a non-interactive section header."""
        return not bool(index.data(Qt.ItemDataRole.UserRole))

    @classmethod
    def indicator_rect(cls, item_rect: QRect) -> QRectF:
        """Compute the 3x16px left accent indicator geometry inside *item_rect*."""
        return QRectF(
            item_rect.left() + cls.INDICATOR_LEFT_INSET,
            item_rect.top() + (item_rect.height() - cls.INDICATOR_HEIGHT) / 2.0,
            cls.INDICATOR_WIDTH,
            cls.INDICATOR_HEIGHT,
        )

    @classmethod
    def icon_rect(cls, item_rect: QRect) -> QRect:
        """Return the fixed-inset 20x20px icon box inside *item_rect*."""
        return QRect(
            item_rect.left() + cls.ICON_LEFT_INSET,
            item_rect.top() + (item_rect.height() - cls.ICON_SIZE) // 2,
            cls.ICON_SIZE,
            cls.ICON_SIZE,
        )

    @staticmethod
    def text_opacity_for_width(item_width: int) -> float:
        """Compute label opacity ramp from compact (<=48px) to expanded (>=128px)."""
        return max(0.0, min(1.0, (float(item_width) - 48.0) / 80.0))

    def sizeHint(  # noqa: N802
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> QSize:
        if self.is_section_index(index):
            height = self.FIRST_SECTION_HEIGHT if index.row() == 0 else self.SECTION_HEIGHT
            return QSize(0, height)
        return QSize(0, self.ROUTE_ITEM_HEIGHT)

    def _paint_indicator(
        self,
        painter: QPainter,
        item_rect: QRect,
        color_token: str,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor_from_token(color_token))
        rect = self.indicator_rect(item_rect)
        if self._animated_indicator_y is not None:
            rect = QRectF(
                rect.left(),
                self._animated_indicator_y,
                rect.width(),
                rect.height(),
            )
        painter.drawRoundedRect(
            rect,
            self.INDICATOR_RADIUS,
            self.INDICATOR_RADIUS,
        )
        painter.restore()

    def _paint_section(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
        tokens: dict[str, str],
        opacity: float,
    ) -> None:
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        if opacity > 0.01 and text:
            painter.save()
            painter.setOpacity(opacity)
            painter.setClipRect(option.rect.adjusted(0, 0, -6, 0))
            font = QFont(option.font)
            font.setPixelSize(UI_FONT_SIZE_HINT_PX)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.setPen(qcolor_from_token(tokens["fg_secondary"]))
            top_pad = 4 if index.row() == 0 else 8
            text_rect = option.rect.adjusted(self.ICON_LEFT_INSET, top_pad, -8, -2)
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignVCenter
                | Qt.TextFlag.TextSingleLine,
                text,
            )
            painter.restore()

        divider_opacity = 1.0 - opacity
        if index.row() > 0 and divider_opacity > 0.01:
            painter.save()
            painter.setOpacity(divider_opacity)
            pen = QPen(qcolor_from_token(tokens["border_light"]))
            pen.setWidth(1)
            painter.setPen(pen)
            y = option.rect.center().y()
            painter.drawLine(option.rect.left() + 6, y, option.rect.right() - 6, y)
            painter.restore()

    def _paint_route(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
        tokens: dict[str, str],
        opacity: float,
    ) -> None:
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
        focused = bool(option.state & QStyle.StateFlag.State_HasFocus)

        bg_token: str | None = None
        if (selected and hovered) or (not selected and enabled and hovered):
            bg_token = tokens["bg_subtle_hover"]
        elif selected:
            bg_token = tokens["bg_subtle_pressed"]

        if bg_token is not None:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor_from_token(bg_token))
            painter.drawRoundedRect(
                QRectF(option.rect.adjusted(0, 1, 0, -1)),
                4.0,
                4.0,
            )
            painter.restore()

        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if isinstance(icon, QIcon) and not icon.isNull():
            mode = (
                QIcon.Mode.Disabled
                if not enabled
                else (QIcon.Mode.Selected if selected else QIcon.Mode.Normal)
            )
            icon.paint(
                painter,
                self.icon_rect(option.rect),
                Qt.AlignmentFlag.AlignCenter,
                mode,
                QIcon.State.Off,
            )

        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        if opacity > 0.01 and text:
            painter.save()
            painter.setOpacity(opacity)
            painter.setClipRect(option.rect.adjusted(0, 0, -8, 0))
            font = QFont(option.font)
            font.setPixelSize(UI_FONT_SIZE_BODY_PX)
            font.setWeight(QFont.Weight.Normal)
            painter.setFont(font)
            text_color = (
                tokens["fg_disabled"]
                if not enabled
                else (
                    tokens["fg_primary"]
                    if (selected or hovered)
                    else tokens["fg_body"]
                )
            )
            painter.setPen(qcolor_from_token(text_color))
            text_rect = QRect(
                option.rect.left() + self.TEXT_LEFT_INSET,
                option.rect.top(),
                max(0, option.rect.width() - (self.TEXT_LEFT_INSET + 8)),
                option.rect.height(),
            )
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignVCenter
                | Qt.TextFlag.TextSingleLine,
                text,
            )
            painter.restore()

        if selected:
            self._paint_indicator(painter, option.rect, tokens["nav_indicator"])

        if focused and enabled:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            focus_pen = QPen(qcolor_from_token(tokens["focus_stroke_outer"]), 2.0)
            painter.setPen(focus_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(
                QRectF(option.rect.adjusted(1, 2, -1, -2)),
                4.0,
                4.0,
            )
            painter.restore()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        if is_high_contrast_theme_active():
            # Respect the native highlight, text and keyboard focus colors.
            super().paint(painter, option, index)
            return
        tokens = current_theme_tokens(option.widget)
        opacity = self.text_opacity_for_width(option.rect.width())
        if self.is_section_index(index):
            self._paint_section(painter, option, index, tokens, opacity)
            return
        self._paint_route(painter, option, index, tokens, opacity)
