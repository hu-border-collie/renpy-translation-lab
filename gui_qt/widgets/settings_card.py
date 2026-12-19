"""WinUI 3 / Fluent 2 SettingsCard and SettingsExpander widgets."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class SettingsCard(QFrame):
    """Fluent 2 rounded settings row card with title, description, and control."""

    def __init__(
        self,
        title: str,
        *,
        description: str = "",
        description_widget: QWidget | None = None,
        control: QWidget | None = None,
        icon: QIcon | None = None,
        footer: QWidget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("settings_card")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.setMinimumHeight(60)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(8)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)

        self.icon_label: QLabel | None = None
        if icon is not None and not icon.isNull():
            icon_label = QLabel()
            icon_label.setObjectName("settings_card_icon")
            icon_label.setPixmap(icon.pixmap(20, 20))
            icon_label.setFixedSize(20, 20)
            icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.icon_label = icon_label
            row.addWidget(icon_label, 0, Qt.AlignmentFlag.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("settings_card_title")
        self.title_label.setWordWrap(False)
        text_col.addWidget(self.title_label)

        self.description_label: QLabel | None = None
        if description_widget is not None:
            text_col.addWidget(description_widget)
        elif description:
            desc = QLabel(description)
            desc.setObjectName("settings_card_desc")
            desc.setWordWrap(True)
            self.description_label = desc
            text_col.addWidget(desc)

        row.addLayout(text_col, 1)

        self.control_widget = control
        if control is not None:
            self.title_label.setBuddy(control)
            if not control.accessibleName():
                control.setAccessibleName(title)
            row.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)

        outer.addLayout(row)

        self.footer_widget = footer
        if footer is not None:
            outer.addWidget(footer)


class SettingsExpander(QFrame):
    """Collapsible WinUI 3 settings card with a checkable header and body."""

    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        *,
        description: str = "",
        expanded: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("settings_expander")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.header_button = QPushButton()
        self.header_button.setObjectName("settings_expander_header")
        self.header_button.setCheckable(True)
        self.header_button.setChecked(bool(expanded))
        self.header_button.setMinimumHeight(56)
        self.header_button.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.header_button.setAccessibleName(title)

        header_layout = QHBoxLayout(self.header_button)
        header_layout.setContentsMargins(16, 10, 16, 10)
        header_layout.setSpacing(12)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("settings_card_title")
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        text_col.addWidget(self.title_label)

        self.description_label: QLabel | None = None
        if description:
            desc = QLabel(description)
            desc.setObjectName("settings_card_desc")
            desc.setWordWrap(True)
            desc.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self.description_label = desc
            text_col.addWidget(desc)

        header_layout.addLayout(text_col, 1)

        self.chevron_label = QLabel("⌄" if expanded else "›")
        self.chevron_label.setObjectName("settings_expander_chevron")
        self.chevron_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.chevron_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.chevron_label.setFixedWidth(20)
        header_layout.addWidget(self.chevron_label, 0, Qt.AlignmentFlag.AlignVCenter)

        outer.addWidget(self.header_button)

        self.body = QFrame()
        self.body.setObjectName("settings_expander_body")
        self.body.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(16, 12, 16, 12)
        self.body_layout.setSpacing(12)
        outer.addWidget(self.body)

        self.header_button.toggled.connect(self._apply_expanded_state)
        self._apply_expanded_state(bool(expanded), emit=False)

    def _apply_expanded_state(self, expanded: bool, *, emit: bool = True) -> None:
        is_expanded = bool(expanded)
        self.setProperty("expanded", "true" if is_expanded else "false")
        self.body.setVisible(is_expanded)
        self.chevron_label.setText("⌄" if is_expanded else "›")
        style = self.style()
        if style is not None:
            style.unpolish(self)
            style.polish(self)
        if emit:
            self.toggled.emit(is_expanded)

    def is_expanded(self) -> bool:
        """Return whether the expander body is currently visible."""
        return self.header_button.isChecked()

    def set_expanded(self, expanded: bool) -> None:
        """Expand or collapse the body container."""
        self.header_button.setChecked(bool(expanded))

    def add_content(self, widget: QWidget) -> None:
        """Append a child widget inside the collapsible body."""
        self.body_layout.addWidget(widget)
