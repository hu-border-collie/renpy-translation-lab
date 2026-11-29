"""Fluent NavigationView item delegate for the shell navigation rail."""
from __future__ import annotations

from PySide6.QtCore import QModelIndex, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QFont, QIcon, QPainter, QPen
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem, QWidget

from gui_qt.appearance.theme import current_theme_tokens, qcolor_from_token


class ShellNavItemDelegate(QStyledItemDelegate):
    """Paint Fluent section headers and the 3x16px active indicator pill."""

    INDICATOR_WIDTH = 3.0
    INDICATOR_HEIGHT = 16.0
    INDICATOR_RADIUS = 1.5
    INDICATOR_LEFT_INSET = 3.0
    ROUTE_ITEM_HEIGHT = 36
    FIRST_SECTION_HEIGHT = 26
    SECTION_HEIGHT = 34
    COMPACT_FIRST_SECTION_HEIGHT = 4
    COMPACT_SECTION_HEIGHT = 14
    COMPACT_ICON_SIZE = 20

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._compact = False

    def is_compact(self) -> bool:
        """Return whether the navigation rail is currently rendered in compact mode."""
        return self._compact

    def set_compact(self, compact: bool) -> None:
        """Switch between expanded (icon + label) and compact (icon-only) rendering."""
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

    def sizeHint(  # noqa: N802
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> QSize:
        if self.is_section_index(index):
            if self._compact:
                height = (
                    self.COMPACT_FIRST_SECTION_HEIGHT
                    if index.row() == 0
                    else self.COMPACT_SECTION_HEIGHT
                )
            else:
                height = (
                    self.FIRST_SECTION_HEIGHT
                    if index.row() == 0
                    else self.SECTION_HEIGHT
                )
            return QSize(0, height)
        if self._compact:
            return QSize(0, self.ROUTE_ITEM_HEIGHT)
        hint = super().sizeHint(option, index)
        return QSize(hint.width(), self.ROUTE_ITEM_HEIGHT)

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
        painter.drawRoundedRect(
            self.indicator_rect(item_rect),
            self.INDICATOR_RADIUS,
            self.INDICATOR_RADIUS,
        )
        painter.restore()

    def _paint_compact_route(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
        tokens: dict[str, str],
    ) -> None:
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        enabled = bool(option.state & QStyle.StateFlag.State_Enabled)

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
            icon_x = option.rect.left() + (option.rect.width() - self.COMPACT_ICON_SIZE) // 2
            icon_y = option.rect.top() + (option.rect.height() - self.COMPACT_ICON_SIZE) // 2
            icon.paint(
                painter,
                QRect(icon_x, icon_y, self.COMPACT_ICON_SIZE, self.COMPACT_ICON_SIZE),
                Qt.AlignmentFlag.AlignCenter,
                mode,
                QIcon.State.Off,
            )

        if selected:
            self._paint_indicator(painter, option.rect, tokens["nav_indicator"])

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        tokens = current_theme_tokens(option.widget)
        if self.is_section_index(index):
            if self._compact:
                if index.row() > 0:
                    painter.save()
                    pen = QPen(qcolor_from_token(tokens["border_light"]))
                    pen.setWidth(1)
                    painter.setPen(pen)
                    y = option.rect.center().y()
                    painter.drawLine(option.rect.left() + 6, y, option.rect.right() - 6, y)
                    painter.restore()
                return

            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            if not text:
                return
            painter.save()
            font = QFont(option.font)
            font.setPixelSize(12)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.setPen(qcolor_from_token(tokens["fg_secondary"]))
            top_pad = 6 if index.row() == 0 else 12
            text_rect = option.rect.adjusted(12, top_pad, -8, -2)
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                text,
            )
            painter.restore()
            return

        if self._compact:
            self._paint_compact_route(painter, option, index, tokens)
            return

        opt = QStyleOptionViewItem(option)
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        super().paint(painter, opt, index)

        if bool(option.state & QStyle.StateFlag.State_Selected):
            self._paint_indicator(painter, option.rect, tokens["nav_indicator"])
