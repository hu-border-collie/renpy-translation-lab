"""Centered empty-state placeholder for tabs that have no data yet."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QResizeEvent
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from gui_qt.appearance.font_helpers import (
    UI_FONT_SIZE_HINT_PX,
    UI_FONT_SIZE_ICON_PX,
    UI_FONT_SIZE_SUBTITLE_PX,
)

_DESC_MAX_WIDTH = 360


class EmptyStateWidget(QWidget):
    """A full-area placeholder shown when a tab has nothing to display.

    Parameters
    ----------
    icon:
        Optional visual marker. Pass an empty string for a text-only state.
    title:
        Short headline (semi-bold).
    description:
        Explanatory body text (word-wrapped, fixed max width so multi-line
        height is stable — avoids QLabel wrap height collapse that paints
        Chinese lines on top of each other).
    action_text:
        If supplied, a ``QPushButton`` is added below the description and
        :pyattr:`action_clicked` is emitted on click.
    action_style:
        Visual style for the optional action button: ``"secondary"`` (default)
        or ``"primary"``. Only meaningful when ``action_text`` is supplied;
        the primary style is used for the dominant first-use CTA (#316).
    parent:
        Optional parent widget.

    The optional button is also exposed as :pyattr:`action_button`, which is
    only created when ``action_text`` is supplied.
    """

    action_clicked = Signal()
    """Emitted when the optional action button is clicked."""

    def __init__(
        self,
        icon: str,
        title: str,
        description: str,
        *,
        action_text: str | None = None,
        action_style: str = "secondary",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        # Outer layout only centers a solid content block — never stretch the
        # labels themselves, or word-wrapped Chinese collapses to one line.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(0)

        self._content = QWidget()
        self._content.setObjectName("empty_state_content")
        self._content.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Preferred,
        )
        content_layout = QVBoxLayout(self._content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(8)
        content_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        # ---- icon --------------------------------------------------------
        self._icon_label = QLabel(icon)
        self._icon_label.setObjectName("empty_state_icon")
        icon_font = QFont(self.font())
        icon_font.setPixelSize(UI_FONT_SIZE_ICON_PX)
        self._icon_label.setFont(icon_font)
        self._icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon_label.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )
        self._icon_label.setVisible(bool(icon))

        # ---- title -------------------------------------------------------
        self._title_label = QLabel(title)
        self._title_label.setObjectName("empty_state_title")
        title_font = QFont(self.font())
        title_font.setPixelSize(UI_FONT_SIZE_SUBTITLE_PX)
        title_font.setWeight(QFont.Weight.DemiBold)
        self._title_label.setFont(title_font)
        self._title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title_label.setWordWrap(True)
        self._title_label.setFixedWidth(_DESC_MAX_WIDTH)
        self._title_label.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Preferred,
        )

        # ---- description -------------------------------------------------
        self._desc_label = QLabel(description)
        self._desc_label.setObjectName("empty_state_desc")
        desc_font = QFont(self.font())
        desc_font.setPixelSize(UI_FONT_SIZE_HINT_PX)
        self._desc_label.setFont(desc_font)
        self._desc_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._desc_label.setWordWrap(True)
        # Fixed width + heightForWidth so multi-line Chinese never collapses.
        self._desc_label.setFixedWidth(_DESC_MAX_WIDTH)
        self._desc_label.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Preferred,
        )
        self._reflow_desc_height()

        # ---- optional action button --------------------------------------
        self._action_btn: QPushButton | None = None
        if action_text is not None:
            self._action_btn = QPushButton(action_text)
            self._action_btn.setObjectName(
                "primary_btn" if action_style == "primary" else "secondary_btn"
            )
            self._action_btn.setSizePolicy(
                QSizePolicy.Policy.Fixed,
                QSizePolicy.Policy.Fixed,
            )
            hint = self._action_btn.sizeHint()
            self._action_btn.setMinimumSize(hint)
            self._action_btn.clicked.connect(self.action_clicked)
            # Public alias so callers can restyle/measure the CTA without
            # reaching into the private widget.
            self.action_button = self._action_btn

        content_layout.addWidget(self._icon_label, 0, Qt.AlignmentFlag.AlignHCenter)
        content_layout.addWidget(self._title_label, 0, Qt.AlignmentFlag.AlignHCenter)
        content_layout.addWidget(self._desc_label, 0, Qt.AlignmentFlag.AlignHCenter)
        if self._action_btn is not None:
            content_layout.addWidget(self._action_btn, 0, Qt.AlignmentFlag.AlignHCenter)

        outer.addStretch(1)
        outer.addWidget(self._content, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addStretch(1)

        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        # Opaque fill so any residual sibling chrome never bleeds through.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._content.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._reflow_content_width()

    def set_action_enabled(self, enabled: bool) -> None:
        """Enable/disable the optional action button (if present)."""
        if self._action_btn is not None:
            self._action_btn.setEnabled(bool(enabled))

    def set_action_text(self, text: str) -> None:
        """Update the optional action button label (if present)."""
        if self._action_btn is not None:
            self._action_btn.setText(text)

    def _reflow_content_width(self) -> None:
        """Keep centered copy inside narrow inspectors instead of overflowing."""
        outer = self.layout()
        margins = outer.contentsMargins() if outer is not None else None
        horizontal_margins = (
            margins.left() + margins.right() if margins is not None else 16
        )
        available = max(1, self.width() - horizontal_margins)
        target = min(_DESC_MAX_WIDTH, available)
        self._content.setFixedWidth(target)
        self._title_label.setFixedWidth(target)
        self._desc_label.setFixedWidth(target)

    def _reflow_desc_height(self) -> None:
        """Reserve full multi-line height for the wrapped description."""
        width = max(1, self._desc_label.width() or _DESC_MAX_WIDTH)
        needed = max(
            self._desc_label.fontMetrics().height(),
            self._desc_label.heightForWidth(width),
        )
        if needed > 0:
            self._desc_label.setMinimumHeight(needed)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._reflow_content_width()
        self._reflow_desc_height()

    # ------------------------------------------------------------------
    # Theme-aware colours
    # ------------------------------------------------------------------

    def refresh_theme(self) -> None:
        """Refresh widget polish after an application theme change."""
        self._apply_theme_colors()

    def _apply_theme_colors(self) -> None:
        """Keep backgrounds transparent and re-polish QSS-styled labels."""
        if getattr(self, "_applying_theme_colors", False):
            return
        self._applying_theme_colors = True
        try:
            # Stay transparent so parent rounded cards (e.g. workbench status)
            # keep visible corner radius. Stacked pages already isolate siblings.
            for widget in (self, self._content):
                widget.setAutoFillBackground(False)

            for label in (self._icon_label, self._title_label, self._desc_label):
                style = label.style()
                if style is not None:
                    style.unpolish(label)
                    style.polish(label)
                label.update()
        finally:
            self._applying_theme_colors = False

    def showEvent(self, event):  # noqa: N802 – Qt naming convention
        """Re-apply theme colours every time the widget becomes visible."""
        super().showEvent(event)
        self._apply_theme_colors()
        self._reflow_content_width()
        self._reflow_desc_height()

    def changeEvent(self, event):  # noqa: N802 – Qt naming convention
        """React to palette / style changes at runtime."""
        super().changeEvent(event)
        if event.type() in (
            event.Type.PaletteChange,
            event.Type.StyleChange,
        ):
            self._apply_theme_colors()
