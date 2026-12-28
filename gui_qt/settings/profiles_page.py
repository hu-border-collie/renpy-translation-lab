"""Independent Model Profiles Settings page (#348 P3).

Owns the versioned ``model_routing`` section and renders the unified provider /
profile / strategy / stage-route surface. All mutations go through the Qt-free
``model_profiles_editor`` core; the page never resolves or stores credentials,
and the host keeps the single save transaction and file write.

Blank creation is only offered while the config has no legacy ``sync.*`` /
``batch.*`` fields; legacy configs can preview the shared file migration
so their models, providers and stage routes are not silently dropped (#457).
"""
from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QCompleter,
    QFormLayout,
    QGroupBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

from providers import model_profiles_editor as editor
from providers import profile_model_catalog
from providers import openai_compatible_provider_config as openai_compatible_presets
from providers.openai_compatible_contract import (
    REASONING_EFFORT_ORDER,
    STRUCTURED_OUTPUT_MODE_ORDER,
    validate_reasoning_effort,
)
from ..user_copy import MODEL_PROFILES_PAGE_COPY
from gui_qt.widgets.widget_helpers import NoWheelComboBox
from .page_chrome import (
    SettingsMasterDetail, add_model_navigation, build_settings_scroll_page,
    limit_short_field, settings_form, settings_group,
)
from .page_contract import SettingsIssue, SettingsPageActions
from .registry import SETTINGS_PAGE_SPEC_OBJECTS

PROFILES_PAGE_KEY = "profiles"
_PROFILES_SPEC = next(
    spec for spec in SETTINGS_PAGE_SPEC_OBJECTS if spec.key == PROFILES_PAGE_KEY
)
PROFILES_NAV_LABEL = _PROFILES_SPEC.nav_label
PROFILES_CONFIG_KEYS = _PROFILES_SPEC.config_keys
PROFILES_IMMEDIATE_ACTION_IDS = _PROFILES_SPEC.immediate_action_ids

_CAPABILITY_LABELS = {
    "sync_generation": "同步生成",
    "reasoning_request": "Reasoning 请求",
    "reasoning_response": "Reasoning 返回",
    "usage_stats": "Usage 统计",
    "remote_batch": "远程 Batch",
    "embedding": "Embedding",
}

_FIELD_WIDGETS = {
    "model_routing": "profiles_list",
}

_CONTEXT_LABELS = MODEL_PROFILES_PAGE_COPY["context_labels"]

_STRATEGY_LABELS = MODEL_PROFILES_PAGE_COPY["strategy_labels"]


def _invalid_raw_reason(raw: object) -> str:
    """Describe why a non-object ``model_routing`` value cannot be edited."""
    if isinstance(raw, bool):
        kind = "布尔值"
    elif isinstance(raw, str):
        kind = "字符串"
    elif isinstance(raw, (int, float)):
        kind = "数字"
    elif isinstance(raw, (list, tuple)):
        kind = "数组"
    else:
        kind = type(raw).__name__
    return f"model_routing 必须是对象（当前为{kind}）"


class ProfilesSettingsPage(QObject):
    """Settings page for Model Profiles, providers and stage routes."""

    page_key = PROFILES_PAGE_KEY
    nav_label = PROFILES_NAV_LABEL
    config_keys = PROFILES_CONFIG_KEYS
    immediate_action_ids = PROFILES_IMMEDIATE_ACTION_IDS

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
        self._section: dict[str, Any] | None = None
        self._invalid_raw: Any | None = None
        self._baseline: dict[str, Any] | None = None
        self._baseline_invalid_raw: Any | None = None
        self._legacy_fields: tuple[str, ...] = ()
        self._remove_requested = False
        self._selected_profile_id = ""
        self._selected_provider_id = ""
        self._capability_combos: dict[str, NoWheelComboBox] = {}
        self._context_edits: dict[str, QLineEdit] = {}
        self._route_widgets: dict[str, dict[str, Any]] = {}
        self._catalog_config: dict[str, Any] = {}
        self._catalog_values: dict[str, tuple[str, ...]] = {}
        self.widget, self.body = self._build_widgets()
        self._refresh_all()

    def set_action_callbacks(self, actions: SettingsPageActions) -> None:
        self._actions = actions
        self._refresh_enabled()

    def attach_widget_aliases(self, host_obj: object) -> None:
        target = getattr(host_obj, "__dict__", None)
        if not isinstance(target, dict):
            return
        for name in (
            "profiles_list",
            "profiles_add_btn",
            "profiles_copy_btn",
            "profiles_delete_btn",
            "profiles_diagnose_btn",
            "providers_list",
            "provider_add_btn",
            "provider_delete_btn",
            "profiles_probe_btn",
        ):
            target[name] = getattr(self, name)

    # -- #202 page contract ---------------------------------------------

    def load(self, snapshot: Mapping[str, object], *, restore: bool = False) -> None:
        """Load disk values, or restore edits without replacing the baseline.

        A collected snapshot with an explicit ``model_routing=None`` is a
        pending removal. Preserve that intent during lazy page materialization;
        an ordinary disk load of a missing/null section remains an empty state.
        """
        raw = snapshot.get("model_routing") if isinstance(snapshot, Mapping) else None
        if "model_catalog" in snapshot:
            self._catalog_config = {"model_catalog": copy.deepcopy(snapshot["model_catalog"])}
        if raw is None:
            # Missing key and explicit ``null`` both mean "no section"; this is
            # the legitimate legacy/empty state, not an invalid one.
            section: dict[str, Any] | None = None
            invalid_raw: object | None = None
        elif isinstance(raw, Mapping):
            section = dict(raw)
            invalid_raw = None
        else:
            # Any other type is invalid: never treat it as an empty state or
            # the create button would silently replace it.
            section = None
            invalid_raw = copy.deepcopy(raw)
        self._section = copy.deepcopy(section)
        self._invalid_raw = invalid_raw
        self._remove_requested = (
            restore and raw is None and "model_routing" in snapshot
        )
        if not restore:
            self._baseline = copy.deepcopy(self._section)
            self._baseline_invalid_raw = copy.deepcopy(self._invalid_raw)
        self._refresh_all()

    def set_creation_context(self, *, legacy_fields: Sequence[str] = ()) -> None:
        """Inject read-only legacy detection for the creation guard (#457).

        ``legacy_fields`` carries dotted config paths only (no values or
        credentials) and is deliberately never emitted by ``collect()``.
        """
        self._legacy_fields = tuple(str(path) for path in legacy_fields)
        self._refresh_all()

    def collect(self) -> dict[str, object]:
        if self._remove_requested:
            # Explicit removal: save_apply drops the key so the user can fall
            # back to legacy config or re-create a valid section.
            return {"model_routing": None}
        if self._invalid_raw is not None:
            # Preserve an invalid raw value instead of silently dropping it;
            # ``validate`` blocks the save until the user fixes or removes it.
            return {"model_routing": copy.deepcopy(self._invalid_raw)}
        if self._section is None:
            return {}
        return {"model_routing": copy.deepcopy(self._section)}

    def validate(self) -> Sequence[SettingsIssue]:
        if self._remove_requested:
            return []
        if self._invalid_raw is not None:
            return [
                SettingsIssue(
                    page_key=self.page_key,
                    field_key="model_routing",
                    message=MODEL_PROFILES_PAGE_COPY["invalid_hint"].format(
                        reason=_invalid_raw_reason(self._invalid_raw)
                    ),
                )
            ]
        if self._section is None:
            return []
        issues = editor.section_issues(self._section)
        if not issues:
            return []
        messages = [f"{issue['code']}（{issue['path']}）" for issue in issues[:4]]
        message = "；".join(messages)
        if len(issues) > 4:
            message += f"；另有 {len(issues) - 4} 项"
        return [
            SettingsIssue(
                page_key=self.page_key,
                field_key="model_routing",
                message=f"model_routing 校验失败：{message}",
            )
        ]

    def reset(self) -> None:
        self._remove_requested = False
        self._section = copy.deepcopy(self._baseline)
        self._invalid_raw = copy.deepcopy(self._baseline_invalid_raw)
        self._refresh_all()

    def focus_issue(self, issue: SettingsIssue) -> bool:
        attr = _FIELD_WIDGETS.get(issue.field_key)
        widget = getattr(self, attr, None) if attr else None
        if widget is not None and hasattr(widget, "setFocus"):
            self.section_tabs.setCurrentIndex(1)
            widget.setFocus()
            return True
        return False

    def focus_defaults(self) -> None:
        """Reveal the default route when another page opens the model editor."""
        if self._section is None or self._task_running:
            return
        self.section_tabs.setCurrentIndex(0)
        self.widget.verticalScrollBar().setValue(0)
        self.default_profile_combo.setFocus(Qt.FocusReason.OtherFocusReason)

    def connect_section_changed(self, callback: Callable[[int], None]) -> None:
        """Connect profile section tab changes to a host callback."""
        self.section_tabs.currentChanged.connect(callback)

    def set_task_running(self, running: bool) -> None:
        self._task_running = bool(running)
        self._refresh_enabled()

    # -- widget construction --------------------------------------------

    def _build_widgets(self) -> tuple[QScrollArea, QWidget]:
        page, body, layout = build_settings_scroll_page("settings_profiles")

        self.hint_label = QLabel(MODEL_PROFILES_PAGE_COPY["hint"])
        self.hint_label.setWordWrap(True)
        self.hint_label.setObjectName("config_hint_label")
        layout.addWidget(self.hint_label)

        self.section_tabs = QTabBar()
        self.section_tabs.setObjectName("profiles_section_tabs")
        self.section_tabs.setAccessibleName(MODEL_PROFILES_PAGE_COPY["sections_label"])
        self.section_tabs.setExpanding(False)
        self.section_tabs.setDrawBase(False)
        self.section_tabs.setElideMode(Qt.TextElideMode.ElideNone)
        self.section_tabs.setUsesScrollButtons(True)
        self._sections: list[QWidget] = []
        section_layouts = []
        for key in ("routes_tab", "profiles_tab", "providers_tab"):
            self.section_tabs.addTab(MODEL_PROFILES_PAGE_COPY[key])
            section = QWidget()
            section.setObjectName(f"profiles_{key}_page")
            section_layout = QVBoxLayout(section)
            section_layout.setContentsMargins(0, 0, 0, 0)
            section_layout.setSpacing(16)
            self._sections.append(section)
            section_layouts.append(section_layout)
        routes_section, profiles_section, providers_section = section_layouts
        layout.addWidget(self.section_tabs)
        for section in self._sections:
            layout.addWidget(section)
        self.section_tabs.currentChanged.connect(self._on_section_changed)

        self.management_toggle = QPushButton(MODEL_PROFILES_PAGE_COPY["management_show"])
        self.management_toggle.setObjectName("secondary_btn")
        self.management_toggle.setCheckable(True)
        self.management_toggle.toggled.connect(self._toggle_management)
        management_row = QHBoxLayout()
        management_row.addWidget(self.management_toggle)
        management_row.addStretch(1)
        layout.addLayout(management_row)

        self.notice_group, notice_layout = settings_group("")
        self.notice_group.setObjectName("profiles_notice_group")

        self.legacy_fields_toggle = QPushButton()
        self.legacy_fields_toggle.setObjectName("secondary_btn")
        self.legacy_fields_toggle.setCheckable(True)
        self.legacy_fields_toggle.toggled.connect(self._toggle_legacy_fields)
        details_row = QHBoxLayout()
        details_row.addWidget(self.legacy_fields_toggle)
        details_row.addStretch(1)
        notice_layout.addLayout(details_row)
        self.legacy_fields_label = QLabel()
        self.legacy_fields_label.setObjectName("settings_description_label")
        self.legacy_fields_label.setWordWrap(True)
        self.legacy_fields_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        notice_layout.addWidget(self.legacy_fields_label)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)

        self.create_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["create_button"])
        self.create_btn.setObjectName("profiles_create_btn")
        self.create_btn.clicked.connect(self._on_create_section)
        self.migrate_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["migrate_button"])
        self.migrate_btn.setObjectName("profiles_migrate_btn")
        self.migrate_btn.clicked.connect(self._on_migrate_config)
        self.remove_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["remove_button"])
        self.remove_btn.setObjectName("profiles_remove_btn")
        self.remove_btn.setToolTip(MODEL_PROFILES_PAGE_COPY["remove_tooltip"])
        self.remove_btn.clicked.connect(self._on_remove_section)
        action_row.addWidget(self.create_btn)
        action_row.addWidget(self.migrate_btn)
        action_row.addWidget(self.remove_btn)
        action_row.addStretch(1)
        notice_layout.addLayout(action_row)
        layout.addWidget(self.notice_group)
        self.model_navigation_buttons = add_model_navigation(
            notice_layout,
            lambda key: self._actions.navigate and self._actions.navigate(key),
            page_key=self.page_key,
        )

        self.profiles_group, profiles_layout = settings_group(
            MODEL_PROFILES_PAGE_COPY["profiles_group"]
        )
        self.profiles_list = QListWidget()
        self.profiles_list.setMaximumHeight(240)
        self.profiles_list.setObjectName("profiles_list")
        self.profiles_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.profiles_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.profiles_list.currentRowChanged.connect(self._on_profile_row_changed)
        profiles_layout.addWidget(self.profiles_list)
        profiles_buttons = QHBoxLayout()
        self.profiles_add_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["add_profile"])
        self.profiles_add_btn.clicked.connect(self._on_add_profile)
        self.profiles_copy_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["copy_profile"])
        self.profiles_copy_btn.clicked.connect(self._on_copy_profile)
        self.profiles_delete_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["delete_profile"])
        self.profiles_delete_btn.clicked.connect(self._on_delete_profile)
        self.profiles_diagnose_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["diagnose"])
        self.profiles_diagnose_btn.clicked.connect(self._run_diagnostics)
        self.profiles_probe_btn = QPushButton(
            MODEL_PROFILES_PAGE_COPY["probe_button"]
        )
        self.profiles_probe_btn.setObjectName("profiles_probe_btn")
        self.profiles_probe_btn.setToolTip(MODEL_PROFILES_PAGE_COPY["probe_tooltip"])
        self.profiles_probe_btn.clicked.connect(self._on_probe_profile)
        for button in (
            self.profiles_add_btn,
            self.profiles_copy_btn,
            self.profiles_delete_btn,
        ):
            profiles_buttons.addWidget(button)
        profiles_layout.addLayout(profiles_buttons)
        self.profile_editor_group = QGroupBox(
            MODEL_PROFILES_PAGE_COPY["profile_editor_group"]
        )
        self._profile_form = settings_form(self.profile_editor_group)
        self._build_profile_editor(self._profile_form)
        self.profile_panels = SettingsMasterDetail(self.profiles_group, self.profile_editor_group)
        profiles_section.addWidget(self.profile_panels)

        self.providers_group, providers_layout = settings_group(
            MODEL_PROFILES_PAGE_COPY["providers_group"]
        )
        self.providers_list = QListWidget()
        self.providers_list.setMaximumHeight(240)
        self.providers_list.setObjectName("providers_list")
        self.providers_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.providers_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.providers_list.currentRowChanged.connect(self._on_provider_row_changed)
        providers_layout.addWidget(self.providers_list)
        provider_buttons = QHBoxLayout()
        self.provider_add_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["add_provider"])
        self.provider_add_btn.clicked.connect(self._on_add_provider)
        self.provider_delete_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["delete_provider"])
        self.provider_delete_btn.clicked.connect(self._on_delete_provider)
        provider_buttons.addWidget(self.provider_add_btn)
        provider_buttons.addWidget(self.provider_delete_btn)
        provider_buttons.addStretch(1)
        providers_layout.addLayout(provider_buttons)
        self.provider_editor_group = QGroupBox(
            MODEL_PROFILES_PAGE_COPY["provider_editor_group"]
        )
        self._provider_form = settings_form(self.provider_editor_group)
        self._build_provider_editor(self._provider_form)
        self.provider_panels = SettingsMasterDetail(self.providers_group, self.provider_editor_group)
        providers_section.addWidget(self.provider_panels)

        self.defaults_group = QGroupBox(
            MODEL_PROFILES_PAGE_COPY["defaults_group"]
        )
        defaults_layout = settings_form(self.defaults_group)
        self.default_profile_combo = NoWheelComboBox()
        limit_short_field(self.default_profile_combo)
        self.default_profile_combo.setObjectName("profiles_default_profile_combo")
        self.default_profile_combo.currentIndexChanged.connect(self._on_defaults_changed)
        self.default_strategy_combo = NoWheelComboBox()
        limit_short_field(self.default_strategy_combo)
        self.default_strategy_combo.setObjectName("profiles_default_strategy_combo")
        self.default_strategy_combo.currentIndexChanged.connect(self._on_defaults_changed)
        defaults_layout.addRow(MODEL_PROFILES_PAGE_COPY["default_profile_label"], self.default_profile_combo)
        defaults_layout.addRow(MODEL_PROFILES_PAGE_COPY["default_strategy_label"], self.default_strategy_combo)
        self.readiness_label = QLabel()
        self.readiness_label.setObjectName("profiles_readiness_label")
        self.readiness_label.setWordWrap(True)
        defaults_layout.addRow(self.readiness_label)
        routes_section.addWidget(self.defaults_group)

        self.routes_group, routes_layout = settings_group(
            MODEL_PROFILES_PAGE_COPY["routes_group"]
        )
        self._build_routes_editor(routes_layout)
        routes_section.addWidget(self.routes_group)

        self.diagnostics_group, diagnostics_layout = settings_group(
            MODEL_PROFILES_PAGE_COPY["diagnostics_group"]
        )
        self.diagnostics_label = QLabel(MODEL_PROFILES_PAGE_COPY["saved_hint"])
        self.diagnostics_label.setObjectName("profiles_diagnostics_label")
        self.diagnostics_label.setWordWrap(True)
        diagnostics_layout.addWidget(self.diagnostics_label)
        profiles_section.addWidget(self.diagnostics_group)
        for group in body.findChildren(QGroupBox):
            group.setProperty("compactModelSettings", True)
        layout.addStretch(1)

        self._on_section_changed(0)

        return page, body

    def _build_profile_editor(self, layout: QFormLayout) -> None:
        self.profile_label_edit = QLineEdit()
        limit_short_field(self.profile_label_edit)
        self.profile_label_edit.setObjectName("profiles_profile_label_edit")
        self.profile_label_edit.editingFinished.connect(self._on_profile_fields_changed)
        layout.addRow(MODEL_PROFILES_PAGE_COPY["profile_label"], self.profile_label_edit)

        self.profile_provider_combo = NoWheelComboBox()
        limit_short_field(self.profile_provider_combo)
        self.profile_provider_combo.setObjectName("profiles_profile_provider_combo")
        self.profile_provider_combo.currentIndexChanged.connect(
            self._on_profile_fields_changed
        )
        provider_row = QHBoxLayout()
        provider_row.addWidget(self.profile_provider_combo, 1)
        self.edit_provider_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["edit_provider"])
        self.edit_provider_btn.setObjectName("secondary_btn")
        self.edit_provider_btn.clicked.connect(self._on_edit_provider)
        provider_row.addWidget(self.edit_provider_btn)
        layout.addRow(MODEL_PROFILES_PAGE_COPY["provider_label"], provider_row)

        self.profile_model_combo = NoWheelComboBox()
        self.profile_model_combo.setObjectName("profiles_profile_model_combo")
        self.profile_model_combo.setAccessibleName(MODEL_PROFILES_PAGE_COPY["model_label"])
        self.profile_model_combo.setEditable(True)
        self.profile_model_combo.setInsertPolicy(NoWheelComboBox.InsertPolicy.NoInsert)
        self.profile_model_combo.setSizeAdjustPolicy(
            NoWheelComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.profile_model_combo.setMinimumContentsLength(12)
        self.profile_model_combo.completer().setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.profile_model_combo.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.profile_model_combo.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.profile_model_combo.completer().popup().setObjectName("profiles_model_completions")
        self.profile_model_combo.completer().activated[str].connect(self._on_model_completed)
        self.profile_model_combo.currentIndexChanged.connect(self._on_profile_fields_changed)
        self.profile_model_edit = self.profile_model_combo.lineEdit()
        self.profile_model_edit.setObjectName("profiles_profile_model_edit")
        self.profile_model_edit.setPlaceholderText(MODEL_PROFILES_PAGE_COPY["model_placeholder"])
        self.profile_model_edit.editingFinished.connect(self._on_profile_fields_changed)

        self.profile_model_catalog_btn = QPushButton(MODEL_PROFILES_PAGE_COPY["model_catalog_button"])
        self.profile_model_catalog_btn.setObjectName("profiles_profile_model_catalog_btn")
        self.profile_model_catalog_btn.clicked.connect(self._on_fetch_model_catalog)
        model_row = QHBoxLayout()
        model_row.addWidget(self.profile_model_combo, 1)
        model_row.addWidget(self.profile_model_catalog_btn)
        layout.addRow(MODEL_PROFILES_PAGE_COPY["model_label"], model_row)
        self.model_catalog_hint = QLabel(MODEL_PROFILES_PAGE_COPY["model_choices_hint"])
        self.model_catalog_hint.setObjectName("settings_description_label")
        self.model_catalog_hint.setWordWrap(True)
        layout.addRow(self.model_catalog_hint)

        self.profile_models_edit = QLineEdit()
        self.profile_models_edit.setObjectName("profiles_profile_models_edit")
        self.profile_models_edit.setPlaceholderText(
            MODEL_PROFILES_PAGE_COPY["models_placeholder"]
        )
        self.profile_models_edit.editingFinished.connect(self._on_profile_fields_changed)
        layout.addRow(MODEL_PROFILES_PAGE_COPY["models_label"], self.profile_models_edit)

        self.profile_embedding_combo = NoWheelComboBox()
        self.profile_embedding_combo.setObjectName("profiles_profile_embedding_combo")
        self.profile_embedding_combo.currentIndexChanged.connect(
            self._on_profile_fields_changed
        )
        layout.addRow(MODEL_PROFILES_PAGE_COPY["embedding_label"], self.profile_embedding_combo)

        self.profile_reasoning_effort_combo = NoWheelComboBox()
        self.profile_reasoning_effort_combo.setObjectName("profiles_reasoning_effort_combo")
        self.profile_reasoning_effort_combo.addItem(
            MODEL_PROFILES_PAGE_COPY["reasoning_effort_default"], ""
        )
        for level in REASONING_EFFORT_ORDER:
            self.profile_reasoning_effort_combo.addItem(level, level)
        self.profile_reasoning_effort_combo.currentIndexChanged.connect(
            self._on_profile_reasoning_effort_changed
        )
        self.profile_reasoning_effort_label = QLabel(
            MODEL_PROFILES_PAGE_COPY["reasoning_effort_label"]
        )
        layout.addRow(
            self.profile_reasoning_effort_label,
            self.profile_reasoning_effort_combo,
        )
        self.profile_reasoning_effort_hint = QLabel(
            MODEL_PROFILES_PAGE_COPY["reasoning_effort_hint"]
        )
        self.profile_reasoning_effort_hint.setWordWrap(True)
        self.profile_reasoning_effort_hint.setObjectName("config_hint_label")
        layout.addRow(self.profile_reasoning_effort_hint)

        tools_row = QHBoxLayout()
        tools_row.addWidget(self.profiles_diagnose_btn)
        tools_row.addWidget(self.profiles_probe_btn)
        tools_row.addStretch(1)
        layout.addRow(tools_row)

        capabilities = QGroupBox(MODEL_PROFILES_PAGE_COPY["capabilities_group"])
        self.capabilities_toggle = QPushButton(MODEL_PROFILES_PAGE_COPY["capabilities_show"])
        self.capabilities_toggle.setCheckable(True)
        self.capabilities_toggle.setObjectName("secondary_btn")
        self.capabilities_toggle.toggled.connect(capabilities.setVisible)
        self.capabilities_toggle.toggled.connect(
            lambda expanded: self.capabilities_toggle.setText(MODEL_PROFILES_PAGE_COPY[
                "capabilities_hide" if expanded else "capabilities_show"
            ])
        )
        layout.addRow(self.capabilities_toggle)
        capabilities_layout = QVBoxLayout(capabilities)
        for key, label in _CAPABILITY_LABELS.items():
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            combo = NoWheelComboBox()
            combo.setObjectName(f"profiles_capability_{key}")
            combo.addItem(MODEL_PROFILES_PAGE_COPY["inherit_value"], None)
            combo.addItem(MODEL_PROFILES_PAGE_COPY["force_on"], True)
            combo.addItem(MODEL_PROFILES_PAGE_COPY["force_off"], False)
            combo.currentIndexChanged.connect(self._on_profile_capabilities_changed)
            row.addWidget(combo, 1)
            capabilities_layout.addLayout(row)
            self._capability_combos[key] = combo
        structured_row = QHBoxLayout()
        structured_row.addWidget(
            QLabel(MODEL_PROFILES_PAGE_COPY["structured_output_label"])
        )
        self.profile_structured_output_combo = NoWheelComboBox()
        self.profile_structured_output_combo.setObjectName(
            "profiles_structured_output_combo"
        )
        self.profile_structured_output_combo.addItem(
            MODEL_PROFILES_PAGE_COPY["inherit_value"], None
        )
        for mode in STRUCTURED_OUTPUT_MODE_ORDER:
            self.profile_structured_output_combo.addItem(mode, mode)
        self.profile_structured_output_combo.currentIndexChanged.connect(
            self._on_profile_capabilities_changed
        )
        structured_row.addWidget(self.profile_structured_output_combo, 1)
        capabilities_layout.addLayout(structured_row)
        for key, label in (
            ("context_limit_tokens", _CONTEXT_LABELS["context_limit_tokens"]),
            ("context_budget_tokens", _CONTEXT_LABELS["context_budget_tokens"]),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            edit = QLineEdit()
            limit_short_field(edit, numeric=True)
            edit.setObjectName(f"profiles_{key}")
            edit.setPlaceholderText("留空跟随适配器")
            edit.editingFinished.connect(self._on_profile_capabilities_changed)
            row.addWidget(edit, 1)
            capabilities_layout.addLayout(row)
            self._context_edits[key] = edit
        risk = QLabel(MODEL_PROFILES_PAGE_COPY["capability_risk"])
        risk.setWordWrap(True)
        risk.setObjectName("config_hint_label")
        layout.addRow(risk)
        layout.addRow(capabilities)
        capabilities.hide()

    def _build_provider_editor(self, layout: QFormLayout) -> None:
        self.provider_preset_combo = NoWheelComboBox()
        limit_short_field(self.provider_preset_combo)
        self.provider_preset_combo.setObjectName("profiles_provider_preset_combo")
        self.provider_preset_combo.addItem(
            MODEL_PROFILES_PAGE_COPY["preset_placeholder"], ""
        )
        for preset_id in openai_compatible_presets.preset_ids():
            preset = openai_compatible_presets.get_preset(preset_id)
            self.provider_preset_combo.addItem(preset.label, preset_id)
        self.provider_preset_combo.currentIndexChanged.connect(
            self._on_provider_preset_selected
        )
        layout.addRow(MODEL_PROFILES_PAGE_COPY["provider_fields"]["preset"], self.provider_preset_combo)

        fields = (
            ("provider_label_edit", "label", QLineEdit),
            ("provider_upstream_edit", "upstream", QLineEdit),
            ("provider_base_url_edit", "base_url", QLineEdit),
            ("provider_models_url_edit", "models_url", QLineEdit),
            ("provider_credential_name_edit", "credential_name", QLineEdit),
            ("provider_credential_env_edit", "credential_env", QLineEdit),
            ("provider_extra_headers_edit", "extra_headers", QLineEdit),
        )
        for attr, key, _cls in fields:
            edit = QLineEdit()
            if key in {"label", "upstream", "credential_name", "credential_env"}:
                limit_short_field(edit)
            edit.setObjectName(f"profiles_{attr}")
            edit.editingFinished.connect(self._on_provider_fields_changed)
            setattr(self, attr, edit)

        self.provider_adapter_combo = NoWheelComboBox()
        limit_short_field(self.provider_adapter_combo)
        self.provider_adapter_combo.setObjectName("profiles_provider_adapter_combo")
        for adapter in editor.ADAPTERS:
            self.provider_adapter_combo.addItem(adapter, adapter)
        self.provider_adapter_combo.currentIndexChanged.connect(
            self._on_provider_fields_changed
        )

        self.provider_credential_kind_combo = NoWheelComboBox()
        limit_short_field(self.provider_credential_kind_combo)
        self.provider_credential_kind_combo.setObjectName(
            "profiles_provider_credential_kind_combo"
        )
        for kind in editor.CREDENTIAL_KINDS:
            label = MODEL_PROFILES_PAGE_COPY["credential_kind_labels"].get(kind, kind)
            self.provider_credential_kind_combo.addItem(label, kind)
        self.provider_credential_kind_combo.currentIndexChanged.connect(
            self._on_provider_fields_changed
        )
        for key, widget in (
            ("label", self.provider_label_edit),
            ("adapter", self.provider_adapter_combo),
            ("upstream", self.provider_upstream_edit),
            ("base_url", self.provider_base_url_edit),
            ("models_url", self.provider_models_url_edit),
            ("credential_kind", self.provider_credential_kind_combo),
            ("credential_name", self.provider_credential_name_edit),
            ("credential_env", self.provider_credential_env_edit),
            ("extra_headers", self.provider_extra_headers_edit),
        ):
            layout.addRow(MODEL_PROFILES_PAGE_COPY["provider_fields"][key], widget)

    def _build_routes_editor(self, layout: QVBoxLayout) -> None:
        hint = QLabel(MODEL_PROFILES_PAGE_COPY["routes_hint"])
        hint.setWordWrap(True)
        hint.setObjectName("settings_description_label")
        layout.addWidget(hint)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        for column, key in enumerate(("route_override", "route_profile", "route_strategy")):
            label = QLabel(MODEL_PROFILES_PAGE_COPY[key])
            label.setObjectName("settings_description_label")
            grid.addWidget(label, 0, column)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(2, 1)
        for index, stage in enumerate(editor.STAGE_ORDER, start=1):
            checkbox = QCheckBox(
                MODEL_PROFILES_PAGE_COPY["route_stage_labels"].get(stage, stage)
            )
            checkbox.setObjectName(f"profiles_route_{stage}_override")
            profile_combo = NoWheelComboBox()
            profile_combo.setObjectName(f"profiles_route_{stage}_profile")
            strategy_combo = NoWheelComboBox()
            strategy_combo.setObjectName(f"profiles_route_{stage}_strategy")
            for combo in (profile_combo, strategy_combo):
                combo.currentIndexChanged.connect(
                    lambda _index, stage=stage: self._on_route_changed(stage)
                )
            checkbox.toggled.connect(lambda _checked, stage=stage: self._on_route_changed(stage))
            for column, widget in enumerate((checkbox, profile_combo, strategy_combo)):
                grid.addWidget(widget, index, column)
            stage_label = MODEL_PROFILES_PAGE_COPY["route_stage_labels"].get(stage, stage)
            checkbox.setToolTip(MODEL_PROFILES_PAGE_COPY["routes_hint"])
            profile_combo.setAccessibleName(f"{stage_label} · {MODEL_PROFILES_PAGE_COPY['route_profile']}")
            strategy_combo.setAccessibleName(f"{stage_label} · {MODEL_PROFILES_PAGE_COPY['route_strategy']}")
            self._route_widgets[stage] = {
                "override": checkbox,
                "profile": profile_combo,
                "strategy": strategy_combo,
            }
        layout.addLayout(grid)

    # -- state refresh ---------------------------------------------------

    def _on_section_changed(self, index: int) -> None:
        # Hidden sections leave the outer layout, so a tall advanced form does
        # not impose its height on the default route or the other editor.
        for section_index, section in enumerate(self._sections):
            section.setVisible(self._section is not None and section_index == index)
        if hasattr(self, "widget"):
            self.widget.verticalScrollBar().setValue(0)

    def _toggle_management(self, expanded: bool) -> None:
        self.management_toggle.setText(MODEL_PROFILES_PAGE_COPY[
            "management_hide" if expanded else "management_show"
        ])
        self.notice_group.setVisible(expanded or self._section is None)

    def _on_edit_provider(self) -> None:
        provider_id = self.profile_provider_combo.currentData()
        for row in range(self.providers_list.count()):
            if self.providers_list.item(row).data(256) == provider_id:
                self.providers_list.setCurrentRow(row)
                self.section_tabs.setCurrentIndex(2)
                self.provider_label_edit.setFocus(Qt.FocusReason.OtherFocusReason)
                return

    def _section_or_none(self) -> dict[str, Any] | None:
        return self._section

    def _refresh_all(self) -> None:
        self._refresh_profiles_list()
        self._refresh_providers_list()
        self._refresh_defaults()
        self._refresh_routes()
        self._refresh_enabled()
        if self._remove_requested:
            self.hint_label.setText(MODEL_PROFILES_PAGE_COPY["remove_pending"])
        elif self._invalid_raw is not None:
            self.hint_label.setText(
                MODEL_PROFILES_PAGE_COPY["invalid_hint"].format(
                    reason=_invalid_raw_reason(self._invalid_raw)
                )
            )
        elif self._section is None and self._legacy_fields:
            self.hint_label.setText(MODEL_PROFILES_PAGE_COPY["legacy_hint"])
        elif self._section is None:
            self.hint_label.setText(MODEL_PROFILES_PAGE_COPY["hint"])
        else:
            issues = editor.section_issues(self._section)
            if issues:
                self.hint_label.setText(
                    MODEL_PROFILES_PAGE_COPY["hint"]
                    + " "
                    + MODEL_PROFILES_PAGE_COPY["validation_summary"].format(
                        count=len(issues)
                    )
                )
            else:
                self.hint_label.setText(MODEL_PROFILES_PAGE_COPY["hint"])
        self._refresh_presentation()
        self._populate_profile_editor()
        self._populate_provider_editor()

    def _toggle_legacy_fields(self, expanded: bool) -> None:
        self.legacy_fields_toggle.setText(
            MODEL_PROFILES_PAGE_COPY[
                "legacy_fields_hide" if expanded else "legacy_fields_show"
            ].format(count=len(self._legacy_fields))
        )
        legacy = not self.legacy_fields_toggle.isHidden()
        self.legacy_fields_label.setVisible(expanded and legacy)
        for button in self.model_navigation_buttons.values():
            button.setVisible(not legacy or expanded)

    def _refresh_presentation(self) -> None:
        """Show only the controls relevant to the current routing state."""
        has_section = self._section is not None
        legacy = (
            not has_section
            and self._invalid_raw is None
            and not self._remove_requested
            and bool(self._legacy_fields)
        )
        if self._remove_requested:
            title = MODEL_PROFILES_PAGE_COPY["remove_pending_title"]
        elif self._invalid_raw is not None:
            title = MODEL_PROFILES_PAGE_COPY["invalid_title"]
        elif legacy:
            title = MODEL_PROFILES_PAGE_COPY["legacy_title"]
        elif has_section:
            title = MODEL_PROFILES_PAGE_COPY["management_title"]
        else:
            title = MODEL_PROFILES_PAGE_COPY["empty_title"]
        self.notice_group.setTitle(title)
        self.section_tabs.setVisible(has_section)
        self.management_toggle.setVisible(has_section)
        self.notice_group.setVisible(not has_section or self.management_toggle.isChecked())
        for index, section in enumerate(self._sections):
            section.setVisible(has_section and index == self.section_tabs.currentIndex())

        self.legacy_fields_label.setText("、".join(self._legacy_fields))
        self.legacy_fields_toggle.setVisible(legacy)
        if not legacy and self.legacy_fields_toggle.isChecked():
            self.legacy_fields_toggle.setChecked(False)
        else:
            self._toggle_legacy_fields(self.legacy_fields_toggle.isChecked())
        self.create_btn.setVisible(not has_section and not legacy)
        self.migrate_btn.setVisible(legacy)
        self.remove_btn.setVisible(
            has_section or self._invalid_raw is not None
        )
        for group in (
            self.profile_panels,
            self.provider_panels,
            self.profiles_group,
            self.profile_editor_group,
            self.providers_group,
            self.provider_editor_group,
            self.defaults_group,
            self.routes_group,
            self.diagnostics_group,
        ):
            group.setVisible(has_section)

    def _refresh_enabled(self) -> None:
        editable = self._section is not None and not self._task_running
        for widget in (
            self.profiles_list,
            self.profiles_add_btn,
            self.profiles_copy_btn,
            self.profiles_delete_btn,
            self.providers_list,
            self.provider_add_btn,
            self.provider_delete_btn,
            self.profile_editor_group,
            self.provider_editor_group,
            self.defaults_group,
            self.routes_group,
        ):
            widget.setEnabled(editable)
        blank_creation_available = (
            self._section is None
            and self._invalid_raw is None
            and not self._legacy_fields
        )
        self.create_btn.setEnabled(
            not self._task_running and blank_creation_available
        )
        self.migrate_btn.setEnabled(not self._task_running and self._actions.run_immediate is not None)
        if self._invalid_raw is not None:
            self.create_btn.setToolTip(
                MODEL_PROFILES_PAGE_COPY["create_invalid_tooltip"]
            )
        elif self._legacy_fields:
            self.create_btn.setToolTip(
                MODEL_PROFILES_PAGE_COPY["create_blocked_tooltip"]
            )
        else:
            self.create_btn.setToolTip(MODEL_PROFILES_PAGE_COPY["create_tooltip"])
        self.remove_btn.setEnabled(
            not self._task_running
            and (self._section is not None or self._invalid_raw is not None)
        )
        self.profiles_diagnose_btn.setEnabled(self._section is not None)
        self.profiles_probe_btn.setEnabled(
            editable and bool(self._selected_profile_id)
        )
        catalog_supported = self._model_catalog_supported()
        self.profile_model_catalog_btn.setEnabled(editable and catalog_supported)
        self.profile_model_catalog_btn.setToolTip(MODEL_PROFILES_PAGE_COPY[
            "model_catalog_tooltip" if catalog_supported else "model_catalog_unsupported"
        ])
        self.model_catalog_hint.setText(MODEL_PROFILES_PAGE_COPY[
            "model_choices_hint" if catalog_supported else "model_catalog_unsupported"
        ])

    def _model_catalog_supported(self) -> bool:
        """Keep catalog availability aligned with the shared CLI discovery core."""

        if self._section is None or not self._selected_profile_id:
            return False
        from providers.sync_model_backend import SyncBackendError

        try:
            profile_model_catalog.connection_for_profile(self._section, self._selected_profile_id)
        except SyncBackendError:
            return False
        return True

    def _refresh_profiles_list(self) -> None:
        self._loading = True
        try:
            self.profiles_list.clear()
            for profile in editor.editor_view(self._section)["profiles"]:
                label = f"{profile['label']}（{profile['model'] or '未设置模型'}）"
                item = QListWidgetItem(label)
                item.setToolTip(label)
                item.setData(256, profile["id"])
                self.profiles_list.addItem(item)
            self._selected_profile_id = self._select_by_id(
                self.profiles_list,
                self._selected_profile_id,
            )
        finally:
            self._loading = False

    def _refresh_providers_list(self) -> None:
        self._loading = True
        try:
            self.providers_list.clear()
            for provider in editor.editor_view(self._section)["providers"]:
                item = QListWidgetItem(
                    f"{provider['label']}（{provider['adapter']}）"
                )
                item.setToolTip(item.text())
                item.setData(256, provider["id"])
                self.providers_list.addItem(item)
            self._selected_provider_id = self._select_by_id(
                self.providers_list,
                self._selected_provider_id,
            )
        finally:
            self._loading = False

    @staticmethod
    def _select_by_id(list_widget: QListWidget, wanted: str) -> str:
        if not wanted:
            if list_widget.count():
                list_widget.setCurrentRow(0)
                return str(list_widget.item(0).data(256) or "")
            list_widget.setCurrentRow(-1)
            return ""
        for row in range(list_widget.count()):
            if str(list_widget.item(row).data(256) or "") == wanted:
                list_widget.setCurrentRow(row)
                return wanted
        if list_widget.count():
            list_widget.setCurrentRow(0)
            return str(list_widget.item(0).data(256) or "")
        list_widget.setCurrentRow(-1)
        return ""

    def _refresh_defaults(self) -> None:
        if self._section is None:
            return
        view = editor.editor_view(self._section)
        defaults = view["defaults"] if isinstance(view["defaults"], Mapping) else {}
        self._loading = True
        try:
            self.default_profile_combo.clear()
            for profile in view["profiles"]:
                if profile["purpose"] == "embedding":
                    continue
                self.default_profile_combo.addItem(
                    f"{profile['label']}（{profile['model'] or '未设置模型'}）",
                    profile["id"],
                )
            stored_primary = str(defaults.get("primary_profile_id") or "")
            self._set_combo_data(self.default_profile_combo, stored_primary)
            default_profile_id = str(self.default_profile_combo.currentData() or "")
            if stored_primary and stored_primary != default_profile_id:
                # Missing/unknown primary: show an explicit placeholder. The
                # section is not rewritten on load; validation reports the
                # problem and the user's selection is what repairs it.
                self.default_profile_combo.insertItem(
                    0,
                    MODEL_PROFILES_PAGE_COPY["profile_placeholder"],
                    "",
                )
                self.default_profile_combo.setCurrentIndex(0)
                default_profile_id = ""
            if not stored_primary and self.default_profile_combo.count():
                self.default_profile_combo.insertItem(
                    0,
                    MODEL_PROFILES_PAGE_COPY["profile_placeholder"],
                    "",
                )
                self.default_profile_combo.setCurrentIndex(0)
            self._refresh_strategy_combo(
                self.default_strategy_combo,
                default_profile_id,
                wanted=str(defaults.get("execution_strategy") or ""),
            )
        finally:
            self._loading = False

    def _refresh_strategy_combo(
        self,
        combo: NoWheelComboBox,
        profile_id: str,
        *,
        wanted: str = "",
    ) -> None:
        choices = editor.strategy_choices(self._section)
        supported = list(choices.get(profile_id, ()))
        combo.clear()
        combo.addItem(MODEL_PROFILES_PAGE_COPY["strategy_placeholder"], "")
        for strategy in editor.STRATEGY_ORDER:
            label = _STRATEGY_LABELS.get(strategy, strategy)
            if strategy not in supported:
                label = (
                    f"{label}"
                    f"{MODEL_PROFILES_PAGE_COPY['strategy_unavailable_suffix']}"
                )
            combo.addItem(label, strategy)
            if strategy not in supported:
                item = combo.model().item(combo.count() - 1)
                if item is not None:
                    item.setEnabled(False)
        index = combo.findData(wanted) if wanted and wanted in supported else -1
        if index < 0:
            # Keep the explicit placeholder selected instead of a disabled,
            # stale entry; the user's next pick writes the repaired value.
            index = 0
        combo.setCurrentIndex(index)

    @staticmethod
    def _set_combo_data(combo: NoWheelComboBox, value: str) -> None:
        index = combo.findData(value) if value else -1
        combo.setCurrentIndex(index if index >= 0 else (0 if combo.count() else -1))

    def _refresh_model_choices(self) -> None:
        """Refresh offline and fetched choices without changing the typed model."""
        section = self._section or {}
        current = self.profile_model_edit.text()
        identity = profile_model_catalog.connection_identity(section, self._selected_profile_id)
        choices = dict.fromkeys((
            *self._catalog_values.get(identity, ()),
            *profile_model_catalog.suggested_models(section, self._selected_profile_id, self._catalog_config),
        ))
        if current:
            choices.setdefault(current, None)
        was_loading = self._loading
        self._loading = True
        try:
            self.profile_model_combo.clear()
            for model_id in choices:
                self.profile_model_combo.addItem(model_id, model_id)
            self.profile_model_combo.setCurrentIndex(self.profile_model_combo.findText(current))
            self.profile_model_combo.setEditText(current)
        finally:
            self._loading = was_loading

    def _populate_profile_editor(self) -> None:
        if self._section is None:
            self.profile_label_edit.clear()
            return
        view = editor.editor_view(self._section)
        profile = next(
            (
                item
                for item in view["profiles"]
                if item["id"] == self._selected_profile_id
            ),
            None,
        )
        self._loading = True
        try:
            if profile is None:
                self.profile_label_edit.clear()
                self.profile_model_edit.clear()
                self.profile_models_edit.clear()
                self.profile_structured_output_combo.setCurrentIndex(0)
                self.profile_reasoning_effort_combo.setCurrentIndex(0)
                self.profile_reasoning_effort_combo.setVisible(False)
                self.profile_reasoning_effort_label.setVisible(False)
                self.profile_reasoning_effort_hint.setVisible(False)
                self._refresh_model_choices()
                return
            self.profile_label_edit.setText(profile["label"])
            self.profile_provider_combo.clear()
            for provider in view["providers"]:
                self.profile_provider_combo.addItem(
                    provider["label"],
                    provider["id"],
                )
            self._set_combo_data(self.profile_provider_combo, profile["provider_id"])
            self.profile_model_edit.setText(profile["model"])
            self.profile_models_edit.setText(
                "，".join(profile.get("rotation_extras") or ())
            )
            self._refresh_model_choices()
            self.profile_embedding_combo.clear()
            self.profile_embedding_combo.addItem(
                MODEL_PROFILES_PAGE_COPY["embedding_none_option"],
                "",
            )
            for item in view["profiles"]:
                if item["purpose"] == "embedding":
                    self.profile_embedding_combo.addItem(item["label"], item["id"])
            self._set_combo_data(
                self.profile_embedding_combo,
                profile["embedding_profile_id"],
            )
            overrides = dict(profile["capability_overrides"])
            for key, combo in self._capability_combos.items():
                value = overrides.get(key)
                index = combo.findData(value) if value is not None else 0
                combo.setCurrentIndex(index if index >= 0 else 0)
            structured = overrides.get("structured_output")
            structured_mode = (
                structured.get("mode")
                if isinstance(structured, Mapping)
                else None
            )
            structured_index = (
                self.profile_structured_output_combo.findData(structured_mode)
                if structured_mode
                else 0
            )
            self.profile_structured_output_combo.setCurrentIndex(
                structured_index if structured_index >= 0 else 0
            )
            for key, edit in self._context_edits.items():
                value = overrides.get(key)
                edit.setText("" if value is None else str(value))
            is_openai_compatible = profile.get("adapter") == "openai_compatible"
            self.profile_reasoning_effort_combo.setVisible(is_openai_compatible)
            self.profile_reasoning_effort_label.setVisible(is_openai_compatible)
            self.profile_reasoning_effort_hint.setVisible(is_openai_compatible)
            raw_effort = (profile.get("params") or {}).get("reasoning_effort")
            effort_value = str(raw_effort).strip() if isinstance(raw_effort, str) else ""
            effort_index = self.profile_reasoning_effort_combo.findData(effort_value)
            self.profile_reasoning_effort_combo.setCurrentIndex(
                effort_index if effort_index >= 0 else 0
            )
        finally:
            self._loading = False

    def _populate_provider_editor(self) -> None:
        if self._section is None:
            return
        view = editor.editor_view(self._section)
        provider = next(
            (
                item
                for item in view["providers"]
                if item["id"] == self._selected_provider_id
            ),
            None,
        )
        self._loading = True
        try:
            self._set_combo_data(self.provider_preset_combo, "")
            if provider is None:
                for edit in self._provider_edits().values():
                    edit.clear()
                return
            self.provider_label_edit.setText(provider["label"])
            self._set_combo_data(self.provider_adapter_combo, provider["adapter"])
            self.provider_upstream_edit.setText(provider["provider"])
            self.provider_base_url_edit.setText(provider["base_url"])
            self.provider_models_url_edit.setText(provider["models_url"])
            credential = provider["credential_ref"]
            self._set_combo_data(
                self.provider_credential_kind_combo,
                credential["kind"],
            )
            self.provider_credential_name_edit.setText(credential["name"])
            self.provider_credential_env_edit.setText(credential["env_name"])
            extra_headers = dict(provider.get("extra_headers") or {})
            self.provider_extra_headers_edit.setText(
                json.dumps(extra_headers, ensure_ascii=False, sort_keys=True)
                if extra_headers
                else ""
            )
        finally:
            self._loading = False

    def _provider_edits(self) -> dict[str, QLineEdit]:
        return {
            "label": self.provider_label_edit,
            "upstream": self.provider_upstream_edit,
            "base_url": self.provider_base_url_edit,
            "models_url": self.provider_models_url_edit,
            "credential_name": self.provider_credential_name_edit,
            "credential_env": self.provider_credential_env_edit,
            "extra_headers": self.provider_extra_headers_edit,
        }

    def _refresh_routes(self) -> None:
        if self._section is None:
            return
        view = editor.editor_view(self._section)
        routes = {row["stage"]: row for row in view["routes"]}
        self._loading = True
        try:
            for stage, widgets in self._route_widgets.items():
                route = routes.get(stage, {})
                widgets["override"].setChecked(bool(route.get("explicit")))
                profile_combo = widgets["profile"]
                profile_combo.clear()
                for profile in view["profiles"]:
                    if profile["purpose"] == "embedding":
                        continue
                    profile_combo.addItem(profile["label"], profile["id"])
                self._set_combo_data(
                    profile_combo,
                    str(route.get("profile_id") or ""),
                )
                self._refresh_strategy_combo(
                    widgets["strategy"],
                    str(profile_combo.currentData() or ""),
                    wanted=str(route.get("strategy") or ""),
                )
                editable = bool(route.get("explicit"))
                profile_combo.setEnabled(editable)
                widgets["strategy"].setEnabled(editable)
        finally:
            self._loading = False
        issues = editor.section_issues(self._section)
        self.readiness_label.setText(
            MODEL_PROFILES_PAGE_COPY["readiness_invalid"].format(count=len(issues))
            if issues else MODEL_PROFILES_PAGE_COPY["readiness_valid"]
        )

    # -- user actions ----------------------------------------------------

    def _on_migrate_config(self) -> None:
        if self._actions.run_immediate is not None and not self.migrate_btn.isHidden():
            self._actions.run_immediate("migrate_model_config", {})

    def _on_create_section(self) -> None:
        if (
            self._section is not None
            or self._invalid_raw is not None
            or self._legacy_fields
        ):
            # Defensive guard: the button is disabled in these states, and
            # blank creation must never overwrite or shadow existing config.
            return
        from providers.gemini_model_catalog import DEFAULT_GEMINI_TRANSLATION_MODEL

        try:
            section = editor.initial_section(
                provider_label=MODEL_PROFILES_PAGE_COPY["create_provider_label"],
                profile_label=MODEL_PROFILES_PAGE_COPY["create_profile_label"],
                model=DEFAULT_GEMINI_TRANSLATION_MODEL,
            )
        except editor.ModelProfilesEditorError as exc:
            self._show_error(exc)
            return
        self._remove_requested = False
        self._section = section
        self._invalid_raw = None
        self._selected_profile_id = editor.profile_ids(section)[0]
        self._selected_provider_id = editor.provider_ids(section)[0]
        self._refresh_all()

    def _on_remove_section(self) -> None:
        if self._section is None and self._invalid_raw is None:
            return
        self._remove_requested = True
        self._section = None
        self._invalid_raw = None
        self._selected_profile_id = ""
        self._selected_provider_id = ""
        self._refresh_all()
        self._show_status(MODEL_PROFILES_PAGE_COPY["remove_pending"])

    def _on_add_profile(self) -> None:
        if self._section is None:
            return
        providers = editor.provider_ids(self._section)
        if not providers:
            # Keep the existing profiles/routes/defaults/unknown fields and add
            # a usable default connection instead of rebuilding the section.
            try:
                self._section = editor.add_provider(
                    self._section,
                    label=MODEL_PROFILES_PAGE_COPY["create_provider_label"],
                    adapter="gemini",
                    provider="gemini",
                    credential_kind="api_keys_json",
                    credential_name="api_keys",
                    credential_env_name="GEMINI_API_KEY",
                )
            except editor.ModelProfilesEditorError as exc:
                self._show_error(exc)
                return
            providers = editor.provider_ids(self._section)
        try:
            self._section = editor.add_profile(
                self._section,
                label=MODEL_PROFILES_PAGE_COPY["new_profile_label"],
                provider_id=providers[0],
                model="",
            )
        except editor.ModelProfilesEditorError as exc:
            self._show_error(exc)
            return
        profile_ids = editor.profile_ids(self._section)
        self._selected_profile_id = profile_ids[-1]
        self._refresh_all()

    def _on_copy_profile(self) -> None:
        if self._section is None or not self._selected_profile_id:
            return
        try:
            self._section = editor.copy_profile(
                self._section,
                self._selected_profile_id,
            )
        except editor.ModelProfilesEditorError as exc:
            self._show_error(exc)
            return
        profile_ids = editor.profile_ids(self._section)
        self._selected_profile_id = profile_ids[-1]
        self._refresh_all()

    def _on_delete_profile(self) -> None:
        if self._section is None or not self._selected_profile_id:
            return
        try:
            self._section = editor.delete_profile(
                self._section,
                self._selected_profile_id,
            )
        except editor.ModelProfilesEditorError as exc:
            if exc.code == "PROFILE_IN_USE":
                self._show_status(MODEL_PROFILES_PAGE_COPY["delete_profile_blocked"])
            else:
                self._show_error(exc)
            return
        self._selected_profile_id = ""
        self._refresh_all()

    def _on_add_provider(self) -> None:
        self._section = self._section or editor.empty_section()
        try:
            self._section = editor.add_provider(
                self._section,
                label=MODEL_PROFILES_PAGE_COPY["new_provider_label"],
                adapter="litellm",
                provider="",
            )
        except editor.ModelProfilesEditorError as exc:
            self._show_error(exc)
            return
        provider_ids = editor.provider_ids(self._section)
        self._selected_provider_id = provider_ids[-1]
        self._refresh_all()

    def _on_delete_provider(self) -> None:
        if self._section is None or not self._selected_provider_id:
            return
        try:
            self._section = editor.delete_provider(
                self._section,
                self._selected_provider_id,
            )
        except editor.ModelProfilesEditorError as exc:
            if exc.code == "PROVIDER_IN_USE":
                self._show_status(MODEL_PROFILES_PAGE_COPY["delete_provider_blocked"])
            else:
                self._show_error(exc)
            return
        self._selected_provider_id = ""
        self._refresh_all()

    def _on_probe_profile(self) -> None:
        if self._section is None or not self._selected_profile_id:
            self._show_status(MODEL_PROFILES_PAGE_COPY["no_selection"])
            return
        if self._actions.run_immediate is None:
            self._show_status(MODEL_PROFILES_PAGE_COPY["probe_unavailable"])
            return
        self._actions.run_immediate(
            "probe_profile",
            {"profile_id": self._selected_profile_id},
        )

    def _on_fetch_model_catalog(self) -> None:
        if self._section is None or not self._selected_profile_id:
            self._show_status(MODEL_PROFILES_PAGE_COPY["no_selection"])
            return
        if self._actions.run_immediate is None:
            self._show_status(MODEL_PROFILES_PAGE_COPY["model_catalog_unavailable"])
            return
        self._actions.run_immediate(
            "list_profile_models",
            {"profile_id": self._selected_profile_id},
        )

    def set_model_catalog_running(self, running: bool) -> None:
        """Reflect the host's catalog worker without owning the task lock."""

        if running:
            self.profile_model_catalog_btn.setText(
                MODEL_PROFILES_PAGE_COPY["model_catalog_running"]
            )
        else:
            self.profile_model_catalog_btn.setText(
                MODEL_PROFILES_PAGE_COPY["model_catalog_button"]
            )

    def _catalog_profile_matches(self, profile_id: str, connection_id: str = "") -> bool:
        """Return whether a catalog result belongs to the visible profile.

        Callers must pass the profile id that produced the result; a missing or
        mismatched id never writes into the currently selected profile.
        """

        return profile_id == self._selected_profile_id and (
            not connection_id or connection_id == profile_model_catalog.connection_identity(
                self._section or {}, profile_id,
            )
        )

    def set_model_catalog(
        self,
        models: object,
        *,
        profile_id: str,
        source: str = "",
        connection_id: str = "",
    ) -> None:
        """Merge fetched choices into the editable selector without choosing one.

        A late result for a profile the user has already switched away from is
        ignored so one provider's models cannot be written into another one.
        """

        if not self._catalog_profile_matches(profile_id, connection_id):
            self._show_status(
                MODEL_PROFILES_PAGE_COPY["model_catalog_stale"].format(
                    profile_id=profile_id
                )
            )
            return
        values = [
            str(item).strip()
            for item in (models or ())
            if str(item).strip()
        ]
        identity = profile_model_catalog.connection_identity(self._section or {}, profile_id)
        self._catalog_values[identity] = tuple(values)
        self._refresh_model_choices()
        self._show_status(
            MODEL_PROFILES_PAGE_COPY["model_catalog_loaded"].format(
                count=len(values),
                source=source or "provider",
            )
        )

    def set_model_catalog_error(self, code: str, *, profile_id: str, connection_id: str = "") -> None:
        """Show a stable catalog failure code without provider response text."""

        if not self._catalog_profile_matches(profile_id, connection_id):
            return
        self._show_status(
            MODEL_PROFILES_PAGE_COPY["model_catalog_failed"].format(
                code=str(code or "unknown")
            )
        )

    def set_probe_running(self, running: bool) -> None:
        """Reflect the host's probe worker without owning the task lock."""
        if running:
            self.profiles_probe_btn.setText(
                MODEL_PROFILES_PAGE_COPY["probe_running"]
            )
        else:
            self.profiles_probe_btn.setText(
                MODEL_PROFILES_PAGE_COPY["probe_button"]
            )

    def set_probe_report(self, report: Mapping[str, Any] | None) -> None:
        """Render a credential-free per-capability probe report."""
        data = dict(report or {})
        if not data:
            return
        lines = [
            MODEL_PROFILES_PAGE_COPY["probe_report_title"].format(
                profile=data.get("profile_id") or "(unknown)",
                adapter=data.get("adapter") or "?",
                status=data.get("status") or "unknown",
                requests=data.get("requests", 0),
            )
        ]
        for item in data.get("capabilities") or ():
            if not isinstance(item, Mapping):
                continue
            detail = str(item.get("detail") or "")
            suffix = f"（{detail}）" if detail else ""
            lines.append(
                MODEL_PROFILES_PAGE_COPY["probe_capability_line"].format(
                    name=item.get("name"),
                    status=item.get("status"),
                    detail=suffix,
                )
            )
        self.diagnostics_label.setText("\n".join(lines))

    def set_probe_error(self, code: str) -> None:
        self.diagnostics_label.setText(
            MODEL_PROFILES_PAGE_COPY["probe_failed"].format(code=code or "UNKNOWN")
        )

    def _run_diagnostics(self) -> None:
        if self._section is None:
            return
        view = editor.editor_view(self._section)
        lines: list[str] = []
        for profile in view["profiles"]:
            if profile["purpose"] == "embedding":
                continue
            capabilities = profile["capabilities"]
            strategies = ", ".join(profile["strategies"]) or "无"
            source = capabilities.get("structured_output_source") or "未知"
            references = ", ".join(profile["referenced_by"]) or "无"
            lines.append(
                f"{profile['label']}（{profile['adapter']}）："
                f"可用策略 {strategies}；结构化输出来源 {source}；引用 {references}"
            )
            sources = capabilities.get("sources") or {}
            for key in editor.CAPABILITY_FLAG_KEYS:
                if key not in capabilities:
                    continue
                label = _CAPABILITY_LABELS.get(key, key)
                state = "支持" if capabilities[key] else "不支持"
                lines.append(
                    f"  {label}：{state}（来源 {sources.get(key) or '未知'}）"
                )
            if profile.get("adapter") == "openai_compatible":
                effort_diag = profile.get("reasoning_effort") or {}
                req = effort_diag.get("reasoning_effort_requested") or "（留空/服务端默认）"
                status = effort_diag.get("reasoning_effort_verification_status") or "未知"
                lines.append(f"  推理强度：{req}（状态 {status}）")
        for issue in editor.section_issues(self._section):
            lines.append(f"[{issue['code']}] {issue['path']}")
        self.diagnostics_label.setText(
            "\n".join(lines) or MODEL_PROFILES_PAGE_COPY["diagnostics_empty"]
        )

    # -- write-through handlers ------------------------------------------

    def _on_model_completed(self, model_id: str) -> None:
        if self._loading:
            return
        self.profile_model_edit.setText(model_id)
        self._on_profile_fields_changed()

    def _on_profile_row_changed(self, _row: int) -> None:
        if self._loading:
            return
        item = self.profiles_list.currentItem()
        self._selected_profile_id = str(item.data(256) or "") if item else ""
        self._populate_profile_editor()

    def _on_provider_row_changed(self, _row: int) -> None:
        if self._loading:
            return
        item = self.providers_list.currentItem()
        self._selected_provider_id = str(item.data(256) or "") if item else ""
        self._populate_provider_editor()

    def _on_profile_fields_changed(self, *_args: object) -> None:
        if self._loading or self._section is None or not self._selected_profile_id:
            return
        old_connection = profile_model_catalog.connection_identity(self._section, self._selected_profile_id)
        models = [
            part.strip()
            for part in self.profile_models_edit.text().replace("，", ",").split(",")
            if part.strip()
        ]
        try:
            self._section = editor.update_profile(
                self._section,
                self._selected_profile_id,
                label=self.profile_label_edit.text(),
                provider_id=str(self.profile_provider_combo.currentData() or ""),
                model=self.profile_model_edit.text(),
                models=models,
                embedding_profile_id=str(
                    self.profile_embedding_combo.currentData() or ""
                ),
            )
        except editor.ModelProfilesEditorError as exc:
            self._show_error(exc)
            return
        self._refresh_profiles_list()
        self._refresh_defaults()
        # Keep the completion model stable while accepting a search result.
        if old_connection != profile_model_catalog.connection_identity(self._section, self._selected_profile_id):
            self._refresh_model_choices()
        self._refresh_enabled()

    def _on_profile_capabilities_changed(self, *_args: object) -> None:
        if self._loading or self._section is None or not self._selected_profile_id:
            return
        overrides: dict[str, Any] = {}
        for key, combo in self._capability_combos.items():
            value = combo.currentData()
            if value is not None:
                overrides[key] = bool(value)
        structured_mode = self.profile_structured_output_combo.currentData()
        if structured_mode:
            overrides["structured_output"] = {"mode": str(structured_mode)}
        invalid_fields: list[str] = []
        existing_overrides: dict[str, Any] = {}
        if self._section is not None:
            existing_entry = next(
                (
                    item
                    for item in editor.editor_view(self._section)["profiles"]
                    if item["id"] == self._selected_profile_id
                ),
                {},
            )
            existing_overrides = dict(
                existing_entry.get("capability_overrides") or {}
            )
        for key, edit in self._context_edits.items():
            text = edit.text().strip()
            if not text:
                # Empty means "follow the adapter" and clears the override.
                continue
            try:
                overrides[key] = int(text)
            except ValueError:
                invalid_fields.append(_CONTEXT_LABELS.get(key, key))
                # Do not delete an existing numeric override because of a
                # typo: keep the stored value until the user fixes the field.
                if key in existing_overrides:
                    overrides[key] = existing_overrides[key]
        if invalid_fields:
            self._show_status(
                MODEL_PROFILES_PAGE_COPY["invalid_integer"].format(
                    fields="、".join(invalid_fields)
                )
            )
        try:
            self._section = editor.update_profile(
                self._section,
                self._selected_profile_id,
                capability_overrides=overrides,
            )
        except editor.ModelProfilesEditorError as exc:
            self._show_error(exc)
            return
        self._refresh_defaults()
        self._refresh_routes()

    def _on_profile_reasoning_effort_changed(self, *_args: object) -> None:
        if self._loading or self._section is None or not self._selected_profile_id:
            return
        view = editor.editor_view(self._section)
        profile = next(
            (item for item in view["profiles"] if item["id"] == self._selected_profile_id),
            None,
        )
        if profile is None:
            return
        provider = next(
            (item for item in view["providers"] if item["id"] == profile["provider_id"]),
            {},
        )
        selected = str(self.profile_reasoning_effort_combo.currentData() or "").strip()
        assessment = validate_reasoning_effort(
            selected or None,
            provider=str(provider.get("provider") or ""),
            base_url=str(provider.get("base_url") or ""),
            model=str(profile.get("model") or ""),
            capability_overrides=profile.get("capability_overrides") or {},
        )
        params = dict(profile.get("params") or {})
        if selected:
            params["reasoning_effort"] = selected
        else:
            params.pop("reasoning_effort", None)
        try:
            self._section = editor.update_profile(
                self._section,
                self._selected_profile_id,
                params=params,
            )
        except editor.ModelProfilesEditorError as exc:
            self._show_error(exc)
            return
        if not assessment.valid:
            self._show_status(
                MODEL_PROFILES_PAGE_COPY["reasoning_effort_invalid"].format(
                    reason=assessment.message
                )
            )
        self._refresh_defaults()
        self._refresh_routes()

    def _on_provider_fields_changed(self, *_args: object) -> None:
        if self._loading or self._section is None or not self._selected_provider_id:
            return
        extra_headers = self._parse_extra_headers()
        if extra_headers is None:
            return
        try:
            self._section = editor.update_provider(
                self._section,
                self._selected_provider_id,
                label=self.provider_label_edit.text(),
                adapter=str(self.provider_adapter_combo.currentData() or ""),
                provider=self.provider_upstream_edit.text(),
                base_url=self.provider_base_url_edit.text(),
                models_url=self.provider_models_url_edit.text(),
                credential_kind=str(
                    self.provider_credential_kind_combo.currentData() or "none"
                ),
                credential_name=self.provider_credential_name_edit.text(),
                credential_env_name=self.provider_credential_env_edit.text(),
                extra_headers=extra_headers,
            )
        except editor.ModelProfilesEditorError as exc:
            self._show_error(exc)
            return
        self._refresh_providers_list()
        self._refresh_profiles_list()
        self._refresh_defaults()
        self._refresh_routes()
        self._refresh_model_choices()
        self._refresh_enabled()

    def _parse_extra_headers(self) -> dict[str, str] | None:
        """Parse the provider extra-headers JSON field or show a local error."""

        text = self.provider_extra_headers_edit.text().strip()
        if not text:
            return {}
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            self._show_status(
                MODEL_PROFILES_PAGE_COPY["extra_headers_invalid"].format(
                    reason=exc.msg
                )
            )
            return None
        if not isinstance(value, Mapping):
            self._show_status(
                MODEL_PROFILES_PAGE_COPY["extra_headers_invalid"].format(
                    reason="根节点必须是对象"
                )
            )
            return None
        parsed: dict[str, str] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip() or not isinstance(item, str):
                self._show_status(
                    MODEL_PROFILES_PAGE_COPY["extra_headers_invalid"].format(
                        reason="键和值都必须是字符串"
                    )
                )
                return None
            parsed[key] = item
        return parsed

    def _on_provider_preset_selected(self, _index: int) -> None:
        """Fill the selected provider connection from one built-in preset."""

        if self._loading or self._section is None or not self._selected_provider_id:
            return
        preset_id = str(self.provider_preset_combo.currentData() or "")
        if not preset_id:
            return
        payload = openai_compatible_presets.preset_provider_payload(preset_id)
        credential = payload["credential_ref"]
        preset_mode = str(payload.get("structured_output_mode") or "")
        try:
            self._section = editor.update_provider(
                self._section,
                self._selected_provider_id,
                label=payload["label"],
                adapter=payload["adapter"],
                provider=payload["provider"],
                base_url=payload["base_url"],
                models_url=payload["models_url"],
                credential_kind=credential["kind"],
                credential_name=credential["name"],
                credential_env_name=credential["env_name"],
                extra_headers=payload["extra_headers"],
            )
            if preset_mode:
                self._section = self._apply_preset_structured_mode(
                    self._section,
                    self._selected_provider_id,
                    preset_mode,
                )
        except editor.ModelProfilesEditorError as exc:
            self._show_error(exc)
            return
        self._refresh_providers_list()
        self._refresh_profiles_list()
        self._refresh_defaults()
        self._refresh_routes()
        self._populate_provider_editor()

    @staticmethod
    def _apply_preset_structured_mode(
        section: dict,
        provider_id: str,
        mode: str,
    ) -> dict:
        """Apply a preset's structured-output mode to profiles without one.

        Profiles that already declare an explicit mode keep it; the preset is a
        connection suggestion, not an override of an intentional capability
        decision.
        """

        for profile in editor.editor_view(section)["profiles"]:
            if str(profile.get("provider_id") or "") != provider_id:
                continue
            overrides = dict(profile.get("capability_overrides") or {})
            structured = overrides.get("structured_output")
            if isinstance(structured, Mapping) and str(
                structured.get("mode") or ""
            ).strip():
                continue
            overrides["structured_output"] = {"mode": mode}
            section = editor.update_profile(
                section,
                str(profile["id"]),
                capability_overrides=overrides,
            )
        return section

    def _on_defaults_changed(self, *_args: object) -> None:
        if self._loading or self._section is None:
            return
        profile_id = str(self.default_profile_combo.currentData() or "")
        strategy = str(self.default_strategy_combo.currentData() or "")
        if not profile_id:
            return
        supported = editor.strategy_choices(self._section).get(profile_id, ())
        if strategy not in supported:
            # The strategy combo can still show the previous profile's value
            # while the profile combo is switching; fall back to a supported
            # strategy instead of rejecting and rolling the profile back.
            if not supported:
                self._show_status(
                    MODEL_PROFILES_PAGE_COPY["no_supported_strategy"]
                )
                self._refresh_defaults()
                return
            strategy = supported[0]
        try:
            self._section = editor.set_defaults(
                self._section,
                primary_profile_id=profile_id,
                execution_strategy=strategy,
            )
        except editor.ModelProfilesEditorError as exc:
            self._show_status(self._editor_error_message(exc))
            self._refresh_defaults()
            return
        # The profile changed, so the supported-strategy set must be rebuilt
        # before the user picks the default execution strategy.
        self._refresh_defaults()
        self._refresh_routes()

    def _on_route_changed(self, stage: str) -> None:
        if self._loading or self._section is None:
            return
        widgets = self._route_widgets[stage]
        enabled = widgets["override"].isChecked()
        profile_id = str(widgets["profile"].currentData() or "")
        strategy = str(widgets["strategy"].currentData() or "")
        if enabled:
            supported = editor.strategy_choices(self._section).get(profile_id, ())
            if strategy not in supported:
                # Stage-route profile switches hit the same stale-strategy
                # window as the defaults row; resolve instead of refusing.
                if not supported:
                    self._show_status(
                        MODEL_PROFILES_PAGE_COPY["no_supported_strategy"]
                    )
                    self._refresh_routes()
                    return
                strategy = supported[0]
        try:
            self._section = editor.set_route(
                self._section,
                stage,
                enabled=enabled,
                profile_id=profile_id,
                strategy=strategy,
            )
        except editor.ModelProfilesEditorError as exc:
            self._show_status(self._editor_error_message(exc))
        self._refresh_routes()

    # -- feedback --------------------------------------------------------

    def _show_status(self, message: str) -> None:
        if self._actions.show_status is not None:
            self._actions.show_status(message)
        else:
            self.diagnostics_label.setText(message)

    def _editor_error_message(self, exc: editor.ModelProfilesEditorError) -> str:
        """Map a structured editor refusal to actionable, localized copy."""
        reason_code = str((exc.details or {}).get("reason") or "")
        reason = MODEL_PROFILES_PAGE_COPY["reason_labels"].get(
            reason_code,
            reason_code,
        )
        template = MODEL_PROFILES_PAGE_COPY["error_messages"].get(exc.code)
        if template:
            return template.format(reason=reason) if "{reason}" in template else template
        return MODEL_PROFILES_PAGE_COPY["unknown_error"].format(reason=exc.code)

    def _show_error(self, exc: editor.ModelProfilesEditorError) -> None:
        self._show_status(self._editor_error_message(exc))
