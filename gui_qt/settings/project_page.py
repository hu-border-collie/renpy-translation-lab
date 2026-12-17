"""Independent Project Settings page (#202 Phase D).

Owns translator_config fields in the 「项目与资源」 and 「准备流程」 groups.
game_root is display-only here; switching projects stays on the workspace page.
Ren'Py SDK browse/find/download stay on the host (dialogs + SdkInstallWorker).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from PySide6.QtCore import QObject
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QWidget,
)

from engine_adapters.project_config import SUPPORTED_ENGINES
from gui_qt.settings.settings_schema import ADVANCED_SETTING_FIELDS, SettingField, validate_value
from .field_widgets import (
    apply_setting_value_to_widget,
    SettingFieldLabel,
    create_basic_setting_widget,
    setting_field_row,
    setting_value_from_widget,
    update_setting_error_label,
)
from .page_chrome import build_settings_scroll_page, settings_form
from .page_contract import SettingsIssue, SettingsPageActions
from .registry import PROJECT_CONFIG_KEYS, SETTINGS_PAGE_SPEC_OBJECTS
from gui_qt.user_copy import PROJECT_SETTINGS_COPY

PROJECT_PAGE_KEY = "project"
_PROJECT_SPEC = next(
    spec for spec in SETTINGS_PAGE_SPEC_OBJECTS if spec.key == PROJECT_PAGE_KEY
)
PROJECT_NAV_LABEL = _PROJECT_SPEC.nav_label
PROJECT_IMMEDIATE_ACTION_IDS = _PROJECT_SPEC.immediate_action_ids

PROJECT_FIELDS: tuple[SettingField, ...] = tuple(
    field for field in ADVANCED_SETTING_FIELDS if field.key in PROJECT_CONFIG_KEYS
)
_PROJECT_FIELD_BY_KEY: dict[str, SettingField] = {
    field.key: field for field in PROJECT_FIELDS
}
_COMMON_LEADING_KEYS: tuple[str, ...] = (
    "engine",
    "glossary_file",
    "generation_target_language",
    "tl_subdir",
    "include_files",
    "include_prefixes",
)
_RENPY_ONLY_COMMON_KEYS: frozenset[str] = frozenset({"tl_subdir"})
_RENPY_AND_MV_COMMON_KEYS: frozenset[str] = frozenset({"include_files", "include_prefixes"})

PROJECT_WIDGET_ATTRS: tuple[str, ...] = (
    "settings_project_root_value",
    "settings_go_workspace_btn",
    "_prepare_renpy_sdk_browse_btn",
    "_prepare_renpy_sdk_find_btn",
    "_prepare_renpy_sdk_download_btn",
)

SdkPathCallback = Callable[[QLineEdit], None]


class ProjectSettingsPage(QObject):
    """Settings page for the current project's translator_config fields."""

    page_key = PROJECT_PAGE_KEY
    nav_label = PROJECT_NAV_LABEL
    config_keys = PROJECT_CONFIG_KEYS
    immediate_action_ids = PROJECT_IMMEDIATE_ACTION_IDS

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        actions: SettingsPageActions | None = None,
        on_browse_sdk: SdkPathCallback | None = None,
        on_find_sdk: SdkPathCallback | None = None,
        on_download_sdk: SdkPathCallback | None = None,
        is_sdk_install_running: Callable[[], bool] | None = None,
        on_engine_changed: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._actions = actions or SettingsPageActions()
        self._on_browse_sdk = on_browse_sdk
        self._on_find_sdk = on_find_sdk
        self._on_download_sdk = on_download_sdk
        self._is_sdk_install_running = is_sdk_install_running
        self._on_engine_changed = on_engine_changed
        self._loading = False
        self._task_running = False
        self._baseline: dict[str, object] = {}
        self.field_widgets: dict[str, QWidget] = {}
        self.error_labels: dict[str, QLabel] = {}
        self._common_row_widgets: dict[str, QWidget] = {}
        self._field_groups: dict[str, QGroupBox] = {}
        self.widget, self.body = self._build_widgets()
        self._sync_engine_sections()
        self._baseline = dict(self.collect())

    def set_action_callbacks(self, actions: SettingsPageActions) -> None:
        self._actions = actions

    def attach_widget_aliases(self, host_obj: object) -> None:
        target = getattr(host_obj, "__dict__", None)
        if not isinstance(target, dict):
            return
        for name in PROJECT_WIDGET_ATTRS:
            target[name] = getattr(self, name)
        widgets = getattr(host_obj, "_advanced_setting_widgets", None)
        if isinstance(widgets, dict):
            widgets.update(self.field_widgets)
        errors = getattr(host_obj, "_advanced_setting_error_labels", None)
        if isinstance(errors, dict):
            errors.update(self.error_labels)

    def set_game_root_display(self, root: object) -> None:
        if root:
            text = str(root)
            self.settings_project_root_value.setText(text)
            self.settings_project_root_value.setToolTip(text)
            return
        self.settings_project_root_value.setText(
            "（尚未选择项目，请前往「项目列表」切换）"
        )
        self.settings_project_root_value.setToolTip("")

    def load(self, snapshot: Mapping[str, object]) -> None:
        previous = self._loading
        self._loading = True
        try:
            for field in PROJECT_FIELDS:
                if field.key not in snapshot:
                    continue
                widget = self.field_widgets.get(field.key)
                if widget is None:
                    continue
                value = snapshot.get(field.key, field.default)
                apply_setting_value_to_widget(field, widget, value)
                update_setting_error_label(
                    field, self.error_labels.get(field.key), value
                )
            self._sync_engine_sections()
            self._baseline = dict(self.collect())
        finally:
            self._loading = previous

    def collect(self) -> dict[str, object]:
        values: dict[str, object] = {}
        for field in PROJECT_FIELDS:
            widget = self.field_widgets.get(field.key)
            if widget is None:
                continue
            values[field.key] = setting_value_from_widget(field, widget)
        return values

    def validate(self) -> Sequence[SettingsIssue]:
        collected = self.collect()
        issues: list[SettingsIssue] = []
        for field in PROJECT_FIELDS:
            if field.key not in collected:
                continue
            error = validate_value(field, collected[field.key])
            if error:
                issues.append(SettingsIssue(self.page_key, field.key, error))
        return issues

    def reset(self) -> None:
        if self._baseline:
            self.load(self._baseline)

    def focus_issue(self, issue: SettingsIssue) -> bool:
        widget = self.field_widgets.get(issue.field_key)
        if widget is not None and hasattr(widget, "setFocus"):
            row_widget = self._common_row_widgets.get(issue.field_key)
            if row_widget is not None:
                self._common_form.setRowVisible(row_widget, True)
            group = self._field_groups.get(issue.field_key)
            if group is not None:
                group.setVisible(True)
            widget.setFocus()
            return True
        return False

    def current_engine(self) -> str:
        """Return the currently selected supported engine, or empty string if invalid."""
        widget = self.field_widgets.get("engine")
        field = _PROJECT_FIELD_BY_KEY.get("engine")
        if widget is None or field is None:
            return "renpy"
        value = setting_value_from_widget(field, widget)
        if isinstance(value, str) and value in SUPPORTED_ENGINES:
            return value
        return ""

    def _has_field_error(self, key: str) -> bool:
        label = self.error_labels.get(key)
        return bool(label is not None and label.text().strip())

    def _sync_engine_sections(self) -> None:
        engine = self.current_engine()
        unknown_engine = engine not in SUPPORTED_ENGINES

        for key in _RENPY_ONLY_COMMON_KEYS:
            row_widget = self._common_row_widgets.get(key)
            if row_widget is not None:
                visible = unknown_engine or engine == "renpy" or self._has_field_error(key)
                self._common_form.setRowVisible(row_widget, visible)
        for key in _RENPY_AND_MV_COMMON_KEYS:
            row_widget = self._common_row_widgets.get(key)
            if row_widget is not None:
                visible = (
                    unknown_engine
                    or engine in {"renpy", "rpgmaker_mv"}
                    or self._has_field_error(key)
                )
                self._common_form.setRowVisible(row_widget, visible)

        self._renpy_prepare_group.setVisible(
            unknown_engine
            or engine == "renpy"
            or any(
                self._has_field_error(key)
                for key, group in self._field_groups.items()
                if group is self._renpy_prepare_group
            )
        )
        self._mv_group.setVisible(
            unknown_engine
            or engine == "rpgmaker_mv"
            or any(
                self._has_field_error(key)
                for key, group in self._field_groups.items()
                if group is self._mv_group
            )
        )
        self._sugarcube_group.setVisible(
            unknown_engine
            or engine == "sugarcube"
            or any(
                self._has_field_error(key)
                for key, group in self._field_groups.items()
                if group is self._sugarcube_group
            )
        )

        root_labels = PROJECT_SETTINGS_COPY["root_labels"]
        self._project_root_label.setText(root_labels.get(engine, root_labels["default"]))
        engine_hints = PROJECT_SETTINGS_COPY["engine_hints"]
        self.engine_hint_label.setText(engine_hints.get(engine, engine_hints["unknown"]))

    def _on_engine_combo_changed(self, _index: int = -1) -> None:
        self._sync_engine_sections()
        if not self._loading and callable(self._on_engine_changed):
            self._on_engine_changed(self.current_engine() or "renpy")

    def set_task_running(self, running: bool) -> None:
        self._task_running = bool(running)
        idle = not self._task_running
        for widget in self.field_widgets.values():
            widget.setEnabled(idle)
        sdk_busy = bool(
            self._is_sdk_install_running and self._is_sdk_install_running()
        )
        self._prepare_renpy_sdk_browse_btn.setEnabled(idle)
        self._prepare_renpy_sdk_find_btn.setEnabled(idle)
        self._prepare_renpy_sdk_download_btn.setEnabled(idle or sdk_busy)

    def _on_go_workspace(self) -> None:
        navigate = self._actions.navigate
        if callable(navigate):
            navigate("workspace")

    def _wrap_sdk_path(self, line_edit: QLineEdit) -> QWidget:
        host = QWidget()
        host.setObjectName("prepare_renpy_sdk_path_row")
        layout = QHBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(line_edit, 1)

        browse_btn = QPushButton("浏览…")
        browse_btn.setObjectName("secondary_btn")
        browse_btn.setToolTip("手动选择包含 renpy.py 的 Ren'Py SDK 目录。")
        browse_btn.clicked.connect(lambda: self._call_sdk(self._on_browse_sdk, line_edit))
        layout.addWidget(browse_btn)

        find_btn = QPushButton("查找 SDK")
        find_btn.setObjectName("secondary_btn")
        find_btn.setToolTip(
            "仅在点击后才会扫描：当前项目、已选工作区与工具附近的 renpy-*-sdk / renpy.py。"
            "平时加载配置与 prepare 不会自动搜其它目录。找到后填入（多结果时可选）。"
        )
        find_btn.clicked.connect(lambda: self._call_sdk(self._on_find_sdk, line_edit))
        layout.addWidget(find_btn)

        download_btn = QPushButton("下载推荐 SDK…")
        download_btn.setObjectName("secondary_btn")
        download_btn.setToolTip(
            "仅在确认后从官方 renpy.org 下载本工具维护的推荐稳定版 SDK。"
            "不会因打开本页或运行 prepare 自动联网。下载中可再次点击取消。"
        )
        download_btn.clicked.connect(
            lambda: self._call_sdk(self._on_download_sdk, line_edit)
        )
        layout.addWidget(download_btn)

        self._prepare_renpy_sdk_browse_btn = browse_btn
        self._prepare_renpy_sdk_find_btn = find_btn
        self._prepare_renpy_sdk_download_btn = download_btn
        return host

    def _call_sdk(
        self,
        callback: SdkPathCallback | None,
        line_edit: QLineEdit,
    ) -> None:
        if callable(callback):
            callback(line_edit)

    def _add_field_to_form(
        self,
        form: QFormLayout,
        group: QGroupBox,
        field: SettingField,
        *,
        track_common_row: bool = False,
    ) -> None:
        editor = create_basic_setting_widget(field)
        self.field_widgets[field.key] = editor
        error = QLabel()
        self.error_labels[field.key] = error
        row_widget: QWidget = editor
        if field.key == "prepare_renpy_sdk_dir" and isinstance(editor, QLineEdit):
            row_widget = self._wrap_sdk_path(editor)
        if field.key == "engine" and isinstance(editor, QComboBox):
            editor.currentIndexChanged.connect(self._on_engine_combo_changed)
        wrapped_row = setting_field_row(field, row_widget, error)
        form.addRow(SettingFieldLabel(field, editor, suffix="："), wrapped_row)
        self._field_groups[field.key] = group
        if track_common_row:
            self._common_row_widgets[field.key] = wrapped_row

    def _build_widgets(self) -> tuple[QScrollArea, QWidget]:
        page, body, layout = build_settings_scroll_page("settings_project")
        self.engine_hint_label = QLabel(PROJECT_SETTINGS_COPY["engine_hints"]["renpy"])
        self.engine_hint_label.setWordWrap(True)
        self.engine_hint_label.setObjectName("config_hint_label")
        layout.addWidget(self.engine_hint_label)

        current_box = QGroupBox("当前项目")
        current_form = settings_form(current_box)
        self._project_root_label = QLabel(PROJECT_SETTINGS_COPY["root_labels"]["renpy"])
        self.settings_project_root_value = QLabel("（尚未选择项目）")
        self.settings_project_root_value.setWordWrap(True)
        self.settings_project_root_value.setObjectName("settings_project_root_value")
        current_form.addRow(self._project_root_label, self.settings_project_root_value)
        switch_row = QHBoxLayout()
        switch_row.addStretch(1)
        self.settings_go_workspace_btn = QPushButton("在项目列表切换…")
        self.settings_go_workspace_btn.setObjectName("secondary_btn")
        self.settings_go_workspace_btn.clicked.connect(self._on_go_workspace)
        switch_row.addWidget(self.settings_go_workspace_btn)
        current_form.addRow("", switch_row)
        layout.addWidget(current_box)

        titles = PROJECT_SETTINGS_COPY["section_titles"]
        self._common_group = QGroupBox(titles["common"])
        self._common_form = settings_form(self._common_group)
        self._renpy_prepare_group = QGroupBox(titles["renpy_prepare"])
        renpy_prepare_form = settings_form(self._renpy_prepare_group)
        self._mv_group = QGroupBox(titles["rpgmaker_mv"])
        mv_form = settings_form(self._mv_group)
        self._sugarcube_group = QGroupBox(titles["sugarcube"])
        sugarcube_form = settings_form(self._sugarcube_group)

        common_fields: list[SettingField] = []
        renpy_prepare_fields: list[SettingField] = []
        mv_fields: list[SettingField] = []
        sugarcube_fields: list[SettingField] = []
        for field in PROJECT_FIELDS:
            if field.category == "准备流程":
                renpy_prepare_fields.append(field)
            elif field.key.startswith("mv_"):
                mv_fields.append(field)
            elif field.key.startswith("sugarcube_"):
                sugarcube_fields.append(field)
            else:
                common_fields.append(field)

        leading_rank = {key: idx for idx, key in enumerate(_COMMON_LEADING_KEYS)}
        common_fields.sort(
            key=lambda item: (leading_rank.get(item.key, len(_COMMON_LEADING_KEYS)), item.key)
        )

        for field in common_fields:
            self._add_field_to_form(
                self._common_form, self._common_group, field, track_common_row=True
            )
        for field in renpy_prepare_fields:
            self._add_field_to_form(renpy_prepare_form, self._renpy_prepare_group, field)
        for field in mv_fields:
            self._add_field_to_form(mv_form, self._mv_group, field)
        for field in sugarcube_fields:
            self._add_field_to_form(sugarcube_form, self._sugarcube_group, field)

        layout.addWidget(self._common_group)
        layout.addWidget(self._renpy_prepare_group)
        layout.addWidget(self._mv_group)
        layout.addWidget(self._sugarcube_group)
        layout.addStretch(1)
        return page, body
