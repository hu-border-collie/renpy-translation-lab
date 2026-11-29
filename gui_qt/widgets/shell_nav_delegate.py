"""Fluent NavigationView item delegate for the shell navigation rail."""
from __future__ import annotations

from PySide6.QtCore import QModelIndex, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QFont, QPainter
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

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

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
            height = self.FIRST_SECTION_HEIGHT if index.row() == 0 else self.SECTION_HEIGHT
            return QSize(0, height)
        hint = super().sizeHint(option, index)
        return QSize(hint.width(), self.ROUTE_ITEM_HEIGHT)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        tokens = current_theme_tokens(option.widget)
        if self.is_section_index(index):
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

        opt = QStyleOptionViewItem(option)
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        super().paint(painter, opt, index)

        if bool(option.state & QStyle.StateFlag.State_Selected):
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor_from_token(tokens["nav_indicator"]))
            painter.drawRoundedRect(
                self.indicator_rect(option.rect),
                self.INDICATOR_RADIUS,
                self.INDICATOR_RADIUS,
            )
            painter.restore()
