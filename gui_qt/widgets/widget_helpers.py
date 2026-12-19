"""Small Qt widget subclasses for safer desktop UX."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from PySide6.QtCore import Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QInputDialog,
    QLabel,
    QLayout,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
)

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

QuestionReply = Literal["yes", "no", "cancel"]


class NoWheelComboBox(QComboBox):
    """Ignore mouse-wheel selection changes unless the dropdown list is open."""

    def wheelEvent(self, event: QWheelEvent) -> None:
        popup = self.view()
        if popup is not None and popup.isVisible():
            super().wheelEvent(event)
            return
        event.ignore()


def set_disclosure_state(button: QAbstractButton, expanded: bool) -> None:
    """Keep the accessible label stable while QSS switches the chevron."""
    direction = "down" if expanded else "right"
    if button.property("disclosure") != direction:
        button.setProperty("disclosure", direction)
        button.style().unpolish(button)
        button.style().polish(button)
        button.update()


def mark_primary_button(button: QAbstractButton | None) -> None:
    """Mark a button as the Fluent primary action via QSS ``[primary="true"]``."""
    if button is None:
        return
    if button.property("primary") is not True:
        button.setProperty("primary", True)
        style = button.style()
        if style is not None:
            style.unpolish(button)
            style.polish(button)
        button.update()


def configure_dialog_layout(
    layout: QLayout,
    *,
    margins: int = 24,
    spacing: int = 12,
) -> None:
    """Apply WinUI 3 ContentDialog padding and 4px-grid vertical spacing."""
    layout.setContentsMargins(margins, margins, margins, margins)
    layout.setSpacing(spacing)


def make_dialog_footer_divider() -> QFrame:
    """Build the 1px horizontal divider separating dialog body from commands."""
    divider = QFrame()
    divider.setObjectName("dialog_footer_divider")
    divider.setFrameShape(QFrame.Shape.HLine)
    divider.setFixedHeight(1)
    return divider


def add_dialog_footer(
    layout: QVBoxLayout,
    footer: "QWidget | QLayout",
) -> QFrame:
    """Append a ContentDialog hairline divider followed by the footer widget/layout."""
    divider = make_dialog_footer_divider()
    layout.addWidget(divider)
    if isinstance(footer, QLayout):
        layout.addLayout(footer)
    else:
        layout.addWidget(footer)
    return divider


def bind_label_buddy(
    label: QLabel,
    target: "QWidget",
    *,
    accessible_name: str | None = None,
) -> QLabel:
    """Bind a label buddy for keyboard mnemonics and set accessibleName if empty."""
    label.setBuddy(target)
    if not target.accessibleName():
        name = (accessible_name or label.text()).replace("：", "").replace(":", "").strip()
        if name:
            target.setAccessibleName(name)
    return label


def configure_dialog_accessibility(
    dialog: QDialog,
    *,
    default_button: QPushButton | None = None,
    initial_focus: "QWidget | None" = None,
    accessible_name: str | None = None,
) -> None:
    """Apply consistent dialog accessible name, default button, and initial focus."""
    if not dialog.accessibleName():
        name = (accessible_name or dialog.windowTitle()).strip()
        if name:
            dialog.setAccessibleName(name)
    if default_button is not None:
        default_button.setDefault(True)
    if initial_focus is not None:
        initial_focus.setFocus()


def _style_input_dialog(dialog: QInputDialog, title: str, label: str) -> None:
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setOkButtonText("确定")
    dialog.setCancelButtonText("取消")
    button_box = dialog.findChild(QDialogButtonBox)
    if button_box is not None:
        mark_primary_button(button_box.button(QDialogButtonBox.StandardButton.Ok))


def input_dialog_item(
    parent: "QWidget | None",
    title: str,
    label: str,
    items: list[str] | tuple[str, ...],
    current: int = 0,
    editable: bool = False,
) -> tuple[str, bool]:
    """Show a single-choice input dialog with Chinese buttons."""
    dialog = QInputDialog(parent)
    dialog.setInputMode(QInputDialog.InputMode.TextInput)
    dialog.setComboBoxItems(list(items))
    dialog.setComboBoxEditable(bool(editable))
    if items:
        clamped = max(0, min(int(current), len(items) - 1))
        dialog.setTextValue(str(items[clamped]))
    _style_input_dialog(dialog, title, label)
    accepted = dialog.exec() == QInputDialog.DialogCode.Accepted
    return dialog.textValue(), accepted


def input_dialog_text(
    parent: "QWidget | None",
    title: str,
    label: str,
    text: str = "",
) -> tuple[str, bool]:
    """Show a text input dialog with Chinese buttons."""
    dialog = QInputDialog(parent)
    dialog.setInputMode(QInputDialog.InputMode.TextInput)
    dialog.setTextValue(str(text))
    _style_input_dialog(dialog, title, label)
    accepted = dialog.exec() == QInputDialog.DialogCode.Accepted
    return dialog.textValue(), accepted


def input_dialog_int(
    parent: "QWidget | None",
    title: str,
    label: str,
    value: int = 0,
    min_value: int = -2147483647,
    max_value: int = 2147483647,
    step: int = 1,
) -> tuple[int, bool]:
    """Show an integer input dialog with Chinese buttons."""
    dialog = QInputDialog(parent)
    dialog.setInputMode(QInputDialog.InputMode.IntInput)
    dialog.setIntRange(int(min_value), int(max_value))
    dialog.setIntStep(int(step))
    dialog.setIntValue(int(value))
    _style_input_dialog(dialog, title, label)
    accepted = dialog.exec() == QInputDialog.DialogCode.Accepted
    return dialog.intValue(), accepted


def _build_ok_box(
    parent: "QWidget | None",
    title: str,
    text: str,
    icon: QMessageBox.Icon,
) -> QMessageBox:
    """Build a single-button box with a Chinese 确定 button (not English OK)."""
    box = QMessageBox(parent)
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(text)
    ok_btn = box.addButton("确定", QMessageBox.ButtonRole.AcceptRole)
    mark_primary_button(ok_btn)
    box.setDefaultButton(ok_btn)
    box.setEscapeButton(ok_btn)
    return box


def build_information_box(
    parent: "QWidget | None",
    title: str,
    text: str,
) -> QMessageBox:
    """Build an information box with a Chinese 确定 button (not English OK)."""
    return _build_ok_box(parent, title, text, QMessageBox.Icon.Information)


def build_warning_box(
    parent: "QWidget | None",
    title: str,
    text: str,
) -> QMessageBox:
    """Build a warning box with a Chinese 确定 button (not English OK)."""
    return _build_ok_box(parent, title, text, QMessageBox.Icon.Warning)


def build_question_box(
    parent: "QWidget | None",
    title: str,
    text: str,
    *,
    yes_text: str = "确定",
    no_text: str = "取消",
    cancel_text: str | None = None,
    default: QuestionReply = "yes",
    icon: QMessageBox.Icon = QMessageBox.Icon.Question,
) -> QMessageBox:
    """Build a question box with explicit Chinese button labels."""
    box = QMessageBox(parent)
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(text)
    yes_btn = box.addButton(yes_text, QMessageBox.ButtonRole.YesRole)
    no_btn = box.addButton(no_text, QMessageBox.ButtonRole.NoRole)
    cancel_btn = None
    if cancel_text is not None:
        cancel_btn = box.addButton(cancel_text, QMessageBox.ButtonRole.RejectRole)
    if default == "no":
        box.setDefaultButton(no_btn)
    elif default == "cancel" and cancel_btn is not None:
        box.setDefaultButton(cancel_btn)
    else:
        mark_primary_button(yes_btn)
        box.setDefaultButton(yes_btn)
    box.setEscapeButton(cancel_btn if cancel_btn is not None else no_btn)
    return box


def message_box_information(
    parent: "QWidget | None",
    title: str,
    text: str,
) -> None:
    """Information box with a Chinese 确定 button (not English OK)."""
    build_information_box(parent, title, text).exec()


def message_box_warning(
    parent: "QWidget | None",
    title: str,
    text: str,
) -> None:
    """Warning box with a Chinese 确定 button (not English OK)."""
    build_warning_box(parent, title, text).exec()


def message_box_question(
    parent: "QWidget | None",
    title: str,
    text: str,
    *,
    yes_text: str = "确定",
    no_text: str = "取消",
    cancel_text: str | None = None,
    default: QuestionReply = "yes",
    icon: QMessageBox.Icon = QMessageBox.Icon.Question,
) -> QuestionReply:
    """Question box with explicit Chinese button labels.

    Returns ``\"yes\"``, ``\"no\"``, or ``\"cancel\"`` (when cancel is shown).
    """
    box = build_question_box(
        parent,
        title,
        text,
        yes_text=yes_text,
        no_text=no_text,
        cancel_text=cancel_text,
        default=default,
        icon=icon,
    )
    box.exec()
    clicked = box.clickedButton()
    if clicked is not None and box.buttonRole(clicked) == QMessageBox.ButtonRole.YesRole:
        return "yes"
    if clicked is not None and box.buttonRole(clicked) == QMessageBox.ButtonRole.RejectRole:
        return "cancel"
    return "no"


class NoWheelTabWidget(QTabWidget):
    """Ignore mouse-wheel tab switching; use clicks to change tabs."""

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()
        return
