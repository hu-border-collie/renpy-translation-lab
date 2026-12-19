"""Small dialog for viewing and editing local API keys."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gui_qt.settings.api_key_helpers import commit_pending_key, mask_api_key
from gui_qt.widgets.widget_helpers import (
    add_dialog_footer,
    configure_dialog_layout,
    mark_primary_button,
    message_box_information,
)


_DEFAULT_INTRO = (
    "密钥仅保存在本地配置文件中，不会上传或代理。"
    "可添加多个 Key；删除选中项后点击「保存」生效。"
)


class ApiKeyDialog(QDialog):
    """Manage a list of API keys (Gemini file store or LiteLLM keyring)."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        keys: list[str],
        env_key_count: int = 0,
        title: str = "管理 API Key",
        intro: str = _DEFAULT_INTRO,
        active_index: int = 0,
        support_active_key: bool = False,
    ):
        super().__init__(parent)
        self.setObjectName("api_key_dialog")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setWindowTitle(str(title or "管理 API Key"))
        self.setModal(True)
        self.resize(480, 420)
        self._keys = [key for key in keys if isinstance(key, str)]
        self._support_active_key = bool(support_active_key)
        try:
            self._active_index = int(active_index)
        except (TypeError, ValueError):
            self._active_index = 0
        if self._keys:
            self._active_index = max(0, min(self._active_index, len(self._keys) - 1))
        else:
            self._active_index = 0

        layout = QVBoxLayout(self)
        configure_dialog_layout(layout)

        intro_label = QLabel(str(intro or _DEFAULT_INTRO))
        intro_label.setWordWrap(True)
        intro_label.setObjectName("config_hint_label")
        layout.addWidget(intro_label)

        layout.addWidget(QLabel("已保存的 Key："))

        self.key_list = QListWidget()
        self.key_list.setObjectName("api_key_list")
        self.key_list.setAccessibleName("已保存的 API Key 列表")
        self.key_list.setMinimumHeight(120)
        layout.addWidget(self.key_list)

        list_actions = QHBoxLayout()
        self.remove_btn = QPushButton("删除选中")
        self.remove_btn.setObjectName("secondary_btn")
        self.remove_btn.clicked.connect(self._on_remove_selected)
        list_actions.addWidget(self.remove_btn)
        self.set_active_btn = QPushButton("设为当前使用")
        self.set_active_btn.setObjectName("secondary_btn")
        self.set_active_btn.clicked.connect(self._on_set_active_selected)
        self.set_active_btn.setVisible(self._support_active_key)
        list_actions.addWidget(self.set_active_btn)
        list_actions.addStretch()
        layout.addLayout(list_actions)

        layout.addWidget(QLabel("添加新 Key："))

        input_hint = QLabel(
            "输入框默认以圆点隐藏 Key。点「显示明文」可核对粘贴内容是否正确，"
            "再点「隐藏明文」恢复隐藏。"
        )
        input_hint.setWordWrap(True)
        input_hint.setObjectName("config_hint_label")
        layout.addWidget(input_hint)

        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self.new_key_edit = QLineEdit()
        self.new_key_edit.setPlaceholderText("在此粘贴新的 API Key")
        self.new_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.new_key_edit.setObjectName("api_key_input")
        input_row.addWidget(self.new_key_edit, 1)

        self.toggle_visible_btn = QPushButton("显示明文")
        self.toggle_visible_btn.setObjectName("secondary_btn")
        self.toggle_visible_btn.setCheckable(True)
        self.toggle_visible_btn.setToolTip("切换输入框中 Key 的显示/隐藏，方便核对是否粘贴正确")
        self.toggle_visible_btn.toggled.connect(self._on_toggle_visibility)
        input_row.addWidget(self.toggle_visible_btn)

        self.add_btn = QPushButton("添加 Key")
        self.add_btn.setObjectName("secondary_btn")
        self.add_btn.setAutoDefault(False)
        self.add_btn.clicked.connect(self._on_add_key)
        input_row.addWidget(self.add_btn)
        layout.addLayout(input_row)

        self.new_key_edit.installEventFilter(self)

        self.env_label = QLabel()
        self.env_label.setWordWrap(True)
        self.env_label.setObjectName("config_hint_label")
        layout.addWidget(self.env_label)

        if env_key_count > 0:
            self.env_label.setText(
                f"另检测到 {env_key_count} 个通过环境变量配置的有效 Key（只读，不会写入文件）。"
            )
        else:
            self.env_label.hide()

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        save_btn = button_box.button(QDialogButtonBox.StandardButton.Save)
        if save_btn is not None:
            save_btn.setText("保存")
            mark_primary_button(save_btn)
            save_btn.setDefault(False)
            save_btn.setAutoDefault(False)
        cancel_btn = button_box.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText("取消")
            cancel_btn.setAutoDefault(False)
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        add_dialog_footer(layout, button_box)
        self.setAccessibleName(self.windowTitle())
        self.new_key_edit.setAccessibleName("新 API Key 输入框")
        self.new_key_edit.setFocus()

        self._refresh_key_list()

    def result_keys(self) -> list[str]:
        return list(self._keys)

    def result_active_index(self) -> int:
        if not self._keys:
            return 0
        return max(0, min(int(self._active_index), len(self._keys) - 1))

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if (
            watched is self.new_key_edit
            and event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            # Consume Return/Enter so pressing Enter adds the key without
            # letting QDialogButtonBox trigger Save and close the dialog.
            self._on_add_key()
            return True
        return super().eventFilter(watched, event)

    def _on_accept(self) -> None:
        pending = self.new_key_edit.text().strip()
        updated_keys, error = commit_pending_key(self._keys, pending)
        if error == "duplicate":
            message_box_information(
                self,
                "Key 已存在",
                "输入框中的 Key 已在列表中。请清空输入框，或先删除列表中的重复项后再保存。",
            )
            return

        if pending:
            self._keys = updated_keys
            self.new_key_edit.clear()
            if self._support_active_key and len(self._keys) == 1:
                self._active_index = 0
            self._refresh_key_list()

        self.accept()

    def _refresh_key_list(self) -> None:
        self.key_list.clear()
        if not self._keys:
            self.key_list.addItem("（尚未保存任何 Key）")
            self.remove_btn.setEnabled(False)
            self.set_active_btn.setEnabled(False)
            return

        self.remove_btn.setEnabled(True)
        self.set_active_btn.setEnabled(self._support_active_key)
        active = self.result_active_index()
        for index, key in enumerate(self._keys, start=1):
            label = f"{index}. {mask_api_key(key)}"
            if self._support_active_key and index - 1 == active:
                label = f"{label}（当前使用）"
            self.key_list.addItem(label)
        if 0 <= active < len(self._keys):
            self.key_list.setCurrentRow(active)

    def _on_toggle_visibility(self, checked: bool) -> None:
        self.new_key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )
        self.toggle_visible_btn.setText("隐藏明文" if checked else "显示明文")

    def _on_add_key(self) -> None:
        value = self.new_key_edit.text().strip()
        if not value:
            message_box_information(self, "请输入 Key", "请先粘贴要添加的 API Key。")
            return

        updated_keys, error = commit_pending_key(self._keys, value)
        if error == "duplicate":
            message_box_information(self, "Key 已存在", "这个 Key 已经在列表中。")
            return

        self._keys = updated_keys
        self.new_key_edit.clear()
        if self._support_active_key and len(self._keys) == 1:
            self._active_index = 0
        self._refresh_key_list()
        self.key_list.setCurrentRow(self.key_list.count() - 1)

    def _on_remove_selected(self) -> None:
        if not self._keys:
            return

        row = self.key_list.currentRow()
        if row < 0 or row >= len(self._keys):
            message_box_information(self, "请选择 Key", "请先在列表中选中要删除的 Key。")
            return

        self._keys.pop(row)
        if not self._keys:
            self._active_index = 0
        elif self._active_index >= len(self._keys):
            self._active_index = len(self._keys) - 1
        elif row < self._active_index:
            self._active_index -= 1
        self._refresh_key_list()
        if self._keys:
            self.key_list.setCurrentRow(min(row, self.key_list.count() - 1))

    def _on_set_active_selected(self) -> None:
        if not self._support_active_key or not self._keys:
            return
        row = self.key_list.currentRow()
        if row < 0 or row >= len(self._keys):
            message_box_information(
                self,
                "请选择 Key",
                "请先在列表中选中要设为当前使用的 Key。",
            )
            return
        self._active_index = row
        self._refresh_key_list()
