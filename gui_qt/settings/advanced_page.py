"""Independent Advanced Settings page (#202 Phase D).

Owns ADVANCED_CONFIG_KEYS (schema fields not on project/context/workspace).
Gemini catalog extras and the rotation checklist live here. Persistence still
goes through MainWindow's single save transaction.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QHBoxLayout,
    QListWidget,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from engine_adapters.project_config import SUPPORTED_ENGINES, engine_supports_operation
from providers.gemini_model_catalog import allowed_gemini_rotation_models, write_model_catalog_extras

from gui_qt.settings.settings_schema import (
    CONTEXT_PRIMARY_SETTING_CATEGORY,
    ADVANCED_SETTING_FIELDS,
    SettingField,
    grouped_advanced_fields,
    validate_value,
)
from ..user_copy import ADVANCED_SETTINGS_NAV_COPY as COPY
from gui_qt.widgets.info_bar import InfoBar
from gui_qt.widgets.widget_helpers import NoWheelComboBox
from .field_widgets import (
    apply_setting_value_to_widget,
    SettingFieldLabel,
    create_basic_setting_widget,
    setting_field_row,
    setting_value_from_widget,
    update_setting_error_label,
)
from .gemini_catalog_widgets import (
    create_gemini_catalog_list_editor,
    create_gemini_model_checklist,
    gemini_catalog_list_values,
    gemini_model_checklist_values,
    refresh_gemini_model_checklist,
    set_gemini_catalog_list_values,
    set_gemini_model_checklist_values,
)
from .page_chrome import build_settings_scroll_page, limit_short_field, settings_form
from .page_contract import SettingsIssue, SettingsPageActions
from .registry import ADVANCED_CONFIG_KEYS, SETTINGS_PAGE_SPEC_OBJECTS

ADVANCED_PAGE_KEY = "advanced"
_ADVANCED_SPEC = next(
    spec for spec in SETTINGS_PAGE_SPEC_OBJECTS if spec.key == ADVANCED_PAGE_KEY
)
ADVANCED_NAV_LABEL = _ADVANCED_SPEC.nav_label
ADVANCED_IMMEDIATE_ACTION_IDS = _ADVANCED_SPEC.immediate_action_ids

ADVANCED_FIELDS: tuple[SettingField, ...] = tuple(
    field for field in ADVANCED_SETTING_FIELDS if field.key in ADVANCED_CONFIG_KEYS
)

_SKIPPED_CATEGORIES = frozenset(
    {
        "项目与资源",
        "准备流程",
        CONTEXT_PRIMARY_SETTING_CATEGORY,
    }
)


class AdvancedSettingsPage(QObject):
    """Settings page for remaining translator_config advanced fields."""

    page_key = ADVANCED_PAGE_KEY
    nav_label = ADVANCED_NAV_LABEL
    config_keys = ADVANCED_CONFIG_KEYS
    immediate_action_ids = ADVANCED_IMMEDIATE_ACTION_IDS

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        actions: SettingsPageActions | None = None,
    ) -> None:
        super().__init__(parent)
        self._actions = actions or SettingsPageActions()
        self._loading = False
        self._task_running = False
        self._engine = "renpy"
        self._show_all_engines = False
        self._baseline: dict[str, object] = {}
        self.field_widgets: dict[str, QWidget] = {}
        self.error_labels: dict[str, QLabel] = {}
        self._groups: dict[str, QGroupBox] = {}
        self._category_order: list[str] = []
        self._field_rows: dict[str, tuple[object, object]] = {}
        self._matches: list[str] = []
        self._match_index = -1
        self.widget, self.body = self._build_widgets()
        self._filter_fields()
        self._sync_rotation_enabled()
        self._baseline = dict(self.collect())

    def set_action_callbacks(self, actions: SettingsPageActions) -> None:
        self._actions = actions

    def attach_widget_aliases(self, host_obj: object) -> None:
        widgets = getattr(host_obj, "_advanced_setting_widgets", None)
        if isinstance(widgets, dict):
            widgets.update(self.field_widgets)
        errors = getattr(host_obj, "_advanced_setting_error_labels", None)
        if isinstance(errors, dict):
            errors.update(self.error_labels)

    def load(self, snapshot: Mapping[str, object], *, restore: bool = False) -> None:
        previous = self._loading
        self._loading = True
        try:
            rotation_cfg = self._rotation_config(snapshot)
            for field in ADVANCED_FIELDS:
                if field.key not in snapshot or field.kind == "gemini_model_list":
                    continue
                widget = self.field_widgets.get(field.key)
                if widget is None:
                    continue
                value = snapshot.get(field.key, field.default)
                self._apply_value(field, widget, value)
                update_setting_error_label(
                    field,
                    self.error_labels.get(field.key),
                    value,
                    translator_config=rotation_cfg,
                )
            self._refresh_rotation_checklist(snapshot)
            if "model_rotation_models" in snapshot:
                widget = self.field_widgets.get("model_rotation_models")
                if isinstance(widget, QListWidget):
                    rotation_value = snapshot.get("model_rotation_models")
                    set_gemini_model_checklist_values(widget, rotation_value)
                    rotation_field = next(
                        f for f in ADVANCED_FIELDS if f.key == "model_rotation_models"
                    )
                    update_setting_error_label(
                        rotation_field,
                        self.error_labels.get("model_rotation_models"),
                        rotation_value,
                        translator_config=rotation_cfg,
                    )
            self._sync_rotation_enabled()
            self._filter_fields()
            if not restore:
                self._baseline = dict(self.collect())
        finally:
            self._loading = previous

    def collect(self) -> dict[str, object]:
        values: dict[str, object] = {}
        for field in ADVANCED_FIELDS:
            widget = self.field_widgets.get(field.key)
            if widget is None:
                continue
            values[field.key] = self._value_from_widget(field, widget)
        return values

    def validate(self) -> Sequence[SettingsIssue]:
        collected = self.collect()
        rotation_cfg = self._rotation_config()
        issues: list[SettingsIssue] = []
        for field in ADVANCED_FIELDS:
            if field.key not in collected:
                continue
            error = validate_value(
                field,
                collected[field.key],
                translator_config=rotation_cfg,
            )
            if error:
                issues.append(SettingsIssue(self.page_key, field.key, error))
        return issues

    def reset(self) -> None:
        if self._baseline:
            self.load(self._baseline)

    def focus_issue(self, issue: SettingsIssue) -> bool:
        widget = self.field_widgets.get(issue.field_key)
        if widget is not None and hasattr(widget, "setFocus"):
            field = next((f for f in ADVANCED_FIELDS if f.key == issue.field_key), None)
            if (
                field is not None
                and not self._show_all_engines
                and not self._category_supported_by_engine(field.category)
            ):
                self._show_all_engines = True
            self.search_edit.clear()
            self._filter_fields()
            self.widget.ensureWidgetVisible(widget)
            widget.setFocus()
            return True
        return False

    def set_task_running(self, running: bool) -> None:
        self._task_running = bool(running)
        idle = not self._task_running
        for widget in self.field_widgets.values():
            widget.setEnabled(idle)
        if idle:
            self._sync_rotation_enabled()

    def _show_status(self, message: str) -> None:
        show_status = self._actions.show_status
        if callable(show_status):
            show_status(message)

    def _on_catalog_changed(self, field: SettingField) -> None:
        if self._loading:
            return
        widget = self.field_widgets.get(field.key)
        if widget is None:
            return
        update_setting_error_label(
            field,
            self.error_labels.get(field.key),
            gemini_catalog_list_values(widget),
            translator_config=self._rotation_config(),
        )

    def _make_catalog_change_callback(self, field: SettingField) -> Callable[[], None]:
        return lambda: self._on_catalog_changed(field)

    def _create_field_widget(self, field: SettingField) -> QWidget:
        if field.kind == "gemini_model_list":
            return create_gemini_model_checklist()
        if field.kind == "gemini_catalog_list":
            kind = (
                "embedding"
                if field.key == "catalog_gemini_embedding_models"
                else "translation"
            )
            return create_gemini_catalog_list_editor(
                kind=kind,
                label=field.label,
                entry_label=COPY["catalog_entry"].format(label=field.label),
                on_status=self._show_status,
                on_change=self._make_catalog_change_callback(field),
            )
        widget = create_basic_setting_widget(field)
        if field.kind in {"int", "float"}:
            limit_short_field(widget, numeric=True)
        if field.key == "model_rotation_enabled" and isinstance(widget, QCheckBox):
            widget.toggled.connect(self._on_model_rotation_enabled_toggled)
        return widget

    def _value_from_widget(self, field: SettingField, widget: QWidget) -> object:
        if field.kind == "gemini_model_list" and isinstance(widget, QListWidget):
            return gemini_model_checklist_values(widget)
        if field.kind == "gemini_catalog_list":
            return gemini_catalog_list_values(widget)
        return setting_value_from_widget(field, widget)

    def _apply_value(
        self,
        field: SettingField,
        widget: QWidget,
        value: object,
    ) -> None:
        if field.kind == "gemini_catalog_list":
            set_gemini_catalog_list_values(widget, value)
            return
        if field.kind == "gemini_model_list" and isinstance(widget, QListWidget):
            set_gemini_model_checklist_values(widget, value)
            return
        apply_setting_value_to_widget(field, widget, value)

    def _rotation_config(self, snapshot: Mapping[str, object] | None = None) -> dict:
        translation = None
        embedding = None
        if snapshot is not None:
            if "catalog_gemini_models" in snapshot:
                translation = snapshot.get("catalog_gemini_models") or []
            if "catalog_gemini_embedding_models" in snapshot:
                embedding = snapshot.get("catalog_gemini_embedding_models") or []
        if translation is None:
            widget = self.field_widgets.get("catalog_gemini_models")
            translation = gemini_catalog_list_values(widget) if widget is not None else []
        if embedding is None:
            widget = self.field_widgets.get("catalog_gemini_embedding_models")
            embedding = gemini_catalog_list_values(widget) if widget is not None else []
        config: dict = {}
        write_model_catalog_extras(
            config,
            translation_models=list(translation)
            if isinstance(translation, (list, tuple, set))
            else [],
            embedding_models=list(embedding)
            if isinstance(embedding, (list, tuple, set))
            else [],
        )
        return config

    def _refresh_rotation_checklist(
        self,
        snapshot: Mapping[str, object] | None = None,
    ) -> None:
        widget = self.field_widgets.get("model_rotation_models")
        if not isinstance(widget, QListWidget):
            return
        selected = (
            snapshot.get("model_rotation_models")
            if snapshot is not None and "model_rotation_models" in snapshot
            else gemini_model_checklist_values(widget)
        )
        refresh_gemini_model_checklist(
            widget,
            models=allowed_gemini_rotation_models(self._rotation_config(snapshot)),
            selected=selected,
        )

    def _on_model_rotation_enabled_toggled(self, checked: bool) -> None:
        if self._task_running:
            return
        checklist = self.field_widgets.get("model_rotation_models")
        if checklist is not None:
            checklist.setEnabled(bool(checked))

    def _sync_rotation_enabled(self) -> None:
        enabled_widget = self.field_widgets.get("model_rotation_enabled")
        if isinstance(enabled_widget, QCheckBox):
            self._on_model_rotation_enabled_toggled(enabled_widget.isChecked())

    def _build_model_catalog_group(self, fields: Sequence[SettingField]) -> QWidget:
        group = QGroupBox("模型目录")
        outer = QVBoxLayout(group)
        outer.setContentsMargins(16, 20, 16, 16)
        outer.setSpacing(12)

        intro = QLabel(
            "扩展「设置 → 模型」下拉可选的自定义模型。内置模型始终可用，无需在此添加。"
        )
        intro.setWordWrap(True)
        intro.setObjectName("config_hint_label")
        outer.addWidget(intro)

        for field in fields:
            widget = self._create_field_widget(field)
            self.field_widgets[field.key] = widget
            section = QWidget()
            section_layout = QVBoxLayout(section)
            section_layout.setContentsMargins(0, 0, 0, 0)
            section_layout.setSpacing(4)
            title = SettingFieldLabel(field, widget.focusProxy() or widget)
            title.setObjectName("settings_description_label")
            section_layout.addWidget(title)
            section_layout.addWidget(widget)
            error = QLabel()
            error.setWordWrap(True)
            error.setObjectName("settings_error_label")
            self.error_labels[field.key] = error
            section_layout.addWidget(error)
            outer.addWidget(section)
            self._field_rows[field.key] = (section, None)
        return group

    def set_engine(self, engine: str) -> None:
        """Filter unsupported categories for *engine*, preserving all values."""
        cleaned = str(engine or "").strip()
        normalized = cleaned if cleaned in SUPPORTED_ENGINES else "renpy"
        if normalized == self._engine:
            return
        self._engine = normalized
        self._show_all_engines = False
        self._filter_fields()

    def _toggle_show_all_engines(self) -> None:
        self._show_all_engines = not self._show_all_engines
        self._filter_fields()

    def _category_supported_by_engine(self, category: str) -> bool:
        if category == "关键词提取":
            return engine_supports_operation(
                self._engine, "build-keywords"
            ) or engine_supports_operation(self._engine, "sync-keywords")
        if category == "订正":
            return engine_supports_operation(
                self._engine, "build-revisions"
            ) or engine_supports_operation(self._engine, "sync-revisions")
        if category in {"同步 RAG", "批量 RAG"}:
            return engine_supports_operation(self._engine, "bootstrap-rag")
        if category in {"原文索引", "同步原文索引"}:
            return engine_supports_operation(self._engine, "bootstrap-source-index")
        if category == "上下文路径":
            return engine_supports_operation(
                self._engine, "bootstrap-rag"
            ) or engine_supports_operation(self._engine, "bootstrap-source-index")
        if category == "项目分析":
            return engine_supports_operation(
                self._engine, "project-analysis-build-structure"
            )
        if category == "最终审校":
            return engine_supports_operation(self._engine, "final-review-start")
        if category in {"同步剧情记忆", "批量剧情记忆"}:
            return self._engine == "renpy"
        return True

    def _has_field_error(self, key: str) -> bool:
        label = self.error_labels.get(key)
        return bool(label is not None and label.text().strip())

    def _category_eligible_for_engine(self, category: str) -> bool:
        if self._show_all_engines or self._category_supported_by_engine(category):
            return True
        return any(
            field.category == category and self._has_field_error(field.key)
            for field in ADVANCED_FIELDS
        )

    def _refresh_category_combo(self) -> None:
        blocked = self.category_combo.blockSignals(True)
        try:
            self.category_combo.clear()
            self.category_combo.addItem(COPY["all_categories"], "")
            for category in self._category_order:
                if self._category_eligible_for_engine(category):
                    self.category_combo.addItem(category, category)
        finally:
            self.category_combo.blockSignals(blocked)

    def _refresh_engine_notice(self) -> None:
        unsupported = [
            category
            for category in self._category_order
            if not self._category_supported_by_engine(category)
        ]
        if not unsupported:
            self.engine_notice.setVisible(False)
            return
        title_key = (
            "engine_notice_title_mv"
            if self._engine == "rpgmaker_mv"
            else "engine_notice_title_sugarcube"
        )
        body_key = (
            "engine_notice_showing_all"
            if self._show_all_engines
            else "engine_notice_hidden"
        )
        action_key = (
            "show_current_engine"
            if self._show_all_engines
            else "show_all_engines"
        )
        self.engine_notice.set_content(
            COPY[body_key].format(hidden=len(unsupported)),
            title=COPY[title_key],
            tone="info",
            action_text=COPY[action_key],
        )
        self.engine_notice.setVisible(True)

    def _filter_fields(self) -> None:
        """Hide rows only; collection and the coordinator baseline stay intact."""
        query = self.search_edit.text().strip().casefold()
        self._matches = []
        for field in ADVANCED_FIELDS:
            engine_visible = (
                self._show_all_engines
                or self._category_supported_by_engine(field.category)
                or self._has_field_error(field.key)
            )
            searchable = " ".join((field.label, field.key, ".".join(field.path))).casefold()
            query_visible = not query or query in searchable
            visible = engine_visible and query_visible
            owner, row = self._field_rows[field.key]
            if row is None:
                owner.setVisible(visible)
            else:
                owner.setRowVisible(row, visible)
            if visible:
                self._matches.append(field.key)
        for category, group in self._groups.items():
            group.setVisible(any(f.category == category and f.key in self._matches for f in ADVANCED_FIELDS))
        self._refresh_category_combo()
        self._refresh_engine_notice()
        self._match_index = -1
        for button in (self.next_match_btn, self.previous_match_btn):
            button.setEnabled(bool(self._matches))
        message = COPY["matches" if query else "empty"] if self._matches else COPY["no_matches"]
        self.search_status.setText(message.format(count=len(self._matches)))

    def _focus_match(self, direction: int = 1) -> None:
        if not self._matches:
            return
        self._match_index = (
            (0 if direction > 0 else len(self._matches) - 1)
            if self._match_index < 0 else (self._match_index + direction) % len(self._matches)
        )
        widget = self.field_widgets[self._matches[self._match_index]]
        self.widget.ensureWidgetVisible(widget)
        widget.setFocus(Qt.FocusReason.ShortcutFocusReason)
        if widget.focusProxy() is None and widget.focusPolicy() == Qt.FocusPolicy.NoFocus:
            widget.focusNextChild()

    def _jump_category(self, index: int) -> None:
        category = self.category_combo.itemData(index)
        if not category:
            return
        self.search_edit.clear()
        key = next(f.key for f in ADVANCED_FIELDS if f.category == category)
        if key not in self._matches:
            return
        self._match_index = (self._matches.index(key) - 1) % len(self._matches)
        self._focus_match()
        self.category_combo.setCurrentIndex(0)

    def _focus_search(self) -> None:
        self.widget.ensureWidgetVisible(self.search_edit)
        self.search_edit.setFocus()
        self.search_edit.selectAll()

    def _build_widgets(self) -> tuple[QScrollArea, QWidget]:
        page, body, layout = build_settings_scroll_page("settings_advanced")
        hint = QLabel(COPY["hint"])
        hint.setWordWrap(True)
        hint.setObjectName("config_hint_label")
        layout.addWidget(hint)
        self.engine_notice = InfoBar("", tone="info")
        self.engine_notice.setObjectName("advanced_engine_notice")
        self.engine_notice.setVisible(False)
        self.engine_notice.action_clicked.connect(self._toggle_show_all_engines)
        layout.addWidget(self.engine_notice)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(COPY["search"])
        self.search_edit.setAccessibleName(COPY["search_label"])
        self.search_edit.setToolTip(COPY["search_help"])
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._filter_fields)
        self.search_edit.returnPressed.connect(self._focus_match)
        layout.addWidget(self.search_edit)
        navigation = QHBoxLayout()
        self.category_combo = NoWheelComboBox()
        self.category_combo.setAccessibleName(COPY["category"])
        self.category_combo.addItem(COPY["all_categories"], "")
        self.category_combo.currentIndexChanged.connect(self._jump_category)
        navigation.addWidget(self.category_combo, 1)
        self.previous_match_btn = QPushButton(COPY["previous"])
        self.previous_match_btn.clicked.connect(lambda: self._focus_match(-1))
        self.next_match_btn = QPushButton(COPY["next"])
        self.next_match_btn.clicked.connect(lambda: self._focus_match(1))
        self.clear_search_btn = QPushButton(COPY["clear"])
        self.clear_search_btn.clicked.connect(self.search_edit.clear)
        for button in (self.previous_match_btn, self.next_match_btn, self.clear_search_btn):
            navigation.addWidget(button)
        layout.addLayout(navigation)
        self.search_status = QLabel()
        self.search_status.setWordWrap(True)
        layout.addWidget(self.search_status)
        shortcut = QShortcut(QKeySequence.StandardKey.Find, page)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(self._focus_search)
        clear = QShortcut(QKeySequence("Escape"), self.search_edit)
        clear.setContext(Qt.ShortcutContext.WidgetShortcut)
        clear.activated.connect(self.search_edit.clear)

        for group_title, fields in grouped_advanced_fields(
            include_context_primary=False,
        ):
            owned = [field for field in fields if field.key in ADVANCED_CONFIG_KEYS]
            if not owned or group_title in _SKIPPED_CATEGORIES:
                continue
            if group_title == "模型目录":
                group = self._build_model_catalog_group(owned)
                self._groups[group_title] = group
                self._category_order.append(group_title)
                self.category_combo.addItem(group_title, group_title)
                layout.addWidget(group)
                continue
            group = QGroupBox(group_title)
            form = settings_form(group)
            for field in owned:
                widget = self._create_field_widget(field)
                self.field_widgets[field.key] = widget
                error = QLabel()
                self.error_labels[field.key] = error
                form.addRow(
                    SettingFieldLabel(field, widget, suffix="："),
                    setting_field_row(field, widget, error),
                )
                self._field_rows[field.key] = (form, form.rowCount() - 1)
            if form.rowCount() == 0:
                group.deleteLater()
                continue
            layout.addWidget(group)
            self._groups[group_title] = group
            self._category_order.append(group_title)
            self.category_combo.addItem(group_title, group_title)
        layout.addStretch(1)
        return page, body
