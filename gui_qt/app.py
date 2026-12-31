"""Main GUI application for the optional workbench.

This is the current shell (per #42):
- Pure PySide6 with unified shell navigation (workbench / settings / diagnostics)
- Long-running translation workflows execute the existing CLI through QProcess;
  doctor runs in a QThread with optional child-process isolation. Other
  GUI-local workers use QThread/QThreadPool, and immediate GUI-local actions
  (theme preview, keyring/registry writes, dialogs) run in-process
- Workbench tab: project selection, doctor + translation workflow status
"""
from __future__ import annotations

import copy
import importlib.util
import os
import sys
import time
import re
import json
import hashlib
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QRect,
    QSize,
    Qt,
    QTemporaryDir,
    QThread,
    QThreadPool,
    QTimer,
    QUrl,
    QVariantAnimation,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDesktopServices,
    QGuiApplication,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPalette,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QAbstractButton,
    QDialog,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QFileDialog,
    QMessageBox,
    QGroupBox,
    QLineEdit,
    QCheckBox,
    QFrame,
    QFormLayout,
    QGridLayout,
    QScrollArea,
    QSplitter,
    QLayout,
    QProgressBar,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QSizePolicy,
    QListWidget,
    QListWidgetItem,
    QListView,
    QStackedWidget,
    QSpinBox,
    QComboBox,
    QRadioButton,
    QButtonGroup,
    QToolButton,
)
from foundation.project_asset_paths import suggest_batch_macro_setting_file
from foundation.project_version import __version__
from foundation import cli_contract
from foundation.runtime_config_values import LegacyTranslationDefaults
from providers import model_profile
from quality_review import preflight_display
from providers import model_routing_config
from providers import model_usage_ledger
from quality_review import revision_selection

from .path_utils import canonical_abs_path, normalize_context_storage_location
from gui_qt.widgets.progress_renderer import apply_progress_to_widgets
from gui_qt.widgets.responsive_layout import FlowButtonBar, ResponsiveActionPanel
from gui_qt.widgets.empty_state import EmptyStateWidget
from gui_qt.dialogs.api_key_dialog import ApiKeyDialog
from gui_qt.settings.api_key_helpers import mask_api_key
from gui_qt.reports.bootstrap_report import (
    BootstrapSummary,
    bootstrap_progress_snapshot,
    create_bootstrap_progress_state,
    create_bootstrap_progress_tracker,
    read_batch_context_flags,
    running_bootstrap_summary,
    stale_bootstrap_summary,
    summarize_rag_bootstrap_output,
    summarize_source_index_bootstrap_output,
    update_bootstrap_progress_from_line,
)
from gui_qt.reports.progress_display import (
    ProgressIdentity,
    UnifiedProgressSnapshot,
    format_progress_fact_lines,
    matches_progress_identity,
)
from gui_qt.reports.p2_progress_adapters import (
    batch_remote_waiting_snapshot,
    install_task_progress_snapshot,
    sync_plan_preparation_progress_snapshot,
    workflow_progress_snapshot,
)
from gui_qt.dialogs.apply_failure_dialog import ApplyFailureDialog
from gui_qt.reports.apply_failure_report import (
    apply_failure_report_available,
    build_apply_failure_report,
)
from gui_qt.reports.check_failures_report import build_check_issues_report
from gui_qt.dialogs.check_issues_dialog import CheckIssuesDialog
from gui_qt.dialogs.quality_findings_dialog import QualityFindingsDialog
from gui_qt.reports.quality_findings_report import (
    build_quality_findings_report,
    quality_issues_report_ready,
)
from gui_qt.reports.check_report import (
    WritebackInfoBarState,
    WritebackSummary,
    build_recheck_cli_args,
    build_writeback_info_bar_state,
    idle_writeback_summary,
    idle_writeback_summary_for_work_mode,
    recheck_writeback_ready,
    running_writeback_summary,
    stale_writeback_summary,
    summarize_apply_envelope,
    summarize_apply_output,
    summarize_check_envelope,
    summarize_check_output,
    summarize_manifest_writeback,
)
from .command_dispatch import (
    CommandDispatcher,
    CommandKind,
    CommandOutputBuffer,
    CommandSpec,
)
from .task_controllers import (
    BatchTaskController,
    BootstrapTaskController,
    KeywordTaskController,
    RevisionTaskController,
    SyncTaskController,
    TaskControllerRegistry,
)
from .task_state import TaskState
from .diagnostics_context import (
    DiagnosticsContext,
    build_diagnostics_context,
    doctor_cli_args,
    existing_retry_manifest_path,
    sync_diagnostics_context,
)
from gui_qt.dialogs.export_writeback_dialog import (
    APPLY_EXPORT_MODE,
    EXPORT_ONLY_MODE,
    ExportPreviewFacts,
    ExportWritebackDialog,
)
from gui_qt.reports.probe_report import (
    build_probe_cli_args,
    probe_summary_to_diagnostics_context,
    running_probe_summary,
    summarize_probe_output,
    translation_probe_ready,
)
from gui_qt.reports.ab_experiment_report import (
    AB_VARIANT_CHOICE_FORCE_OFF,
    AB_VARIANT_CHOICE_FORCE_ON,
    AB_VARIANT_CHOICE_SKIP,
    AB_VARIANT_DIMENSIONS,
    ab_experiment_summary_to_diagnostics_context,
    build_compare_variants_cli_args,
    build_variants_from_gui_selection,
    format_variant_names,
    read_ab_dimension_enabled_states,
    running_ab_experiment_summary,
    summarize_compare_variants_output,
    translation_ab_experiment_ready,
    validate_ab_experiment_variants,
    write_variants_to_temp_file,
)
from gui_qt.dialogs.keyword_merge_dialog import KeywordMergeDialog
from gui_qt.reports.keyword_merge_report import (
    KeywordCandidateSelection,
    KeywordReviewContext,
    format_keyword_candidate_selection,
    keyword_candidate_content_fingerprint,
    keyword_candidate_open_ready,
    keyword_merge_candidates_path_from_manifest,
    keyword_merge_candidates_path_from_sync_output,
    keyword_merge_ready,
    keyword_review_context_stale_reason,
    load_keyword_merge_context,
    read_keyword_candidate_snapshot,
    summarize_keyword_merge_result,
)
from gui_qt.reports.keyword_report import (
    summarize_keyword_result_from_manifest,
    summarize_keyword_review_envelope,
    sync_keyword_progress_from_manifest,
    sync_keyword_progress_snapshot,
)
from gui_qt.reports.revision_report import (
    summarize_revision_apply_envelope,
    summarize_revision_apply_output,
)
from gui_qt.reports.revision_writeback_report import (
    summarize_revision_writeback_from_manifest,
    summarize_revision_writeback_from_preview_output,
)
from gui_qt.workflows.split_batch import (
    SplitManifestEntry,
    load_split_manifest_entries,
    summarize_split_entries,
)
from gui_qt.reports.split_report import (
    build_split_cli_args,
    running_split_summary,
    split_summary_to_diagnostics_context,
    summarize_split_output,
    translation_split_ready,
)
from gui_qt.workflows.split_batch_workflow import SplitBatchQueueWorkflow
from gui_qt.workflows.sync_translation_workflow import (
    SyncTranslationWorkflow,
    durable_sync_facts,
    durable_sync_progress_snapshot,
)
from gui_qt.widgets.split_status_delegate import SPLIT_ACTION_DATA_ROLE, SplitStatusActionDelegate
from gui_qt.widgets.split_status_table_helpers import is_split_action_column, split_action_item_payload
from gui_qt.dialogs.retry_preview_dialog import RetryPreviewDialog
from gui_qt.reports.retry_report import (
    assess_retry_eligibility,
    build_retry_cli_args,
    parse_build_retry_output,
    retry_followup_allowed,
    summarize_retry_manifest,
)
from gui_qt.reports.repair_report import (
    RepairReportCandidate,
    assess_repair_eligibility,
    build_repair_cli_args,
    discover_repair_report_candidates,
    parse_repair_output,
    repair_action_ready,
    repair_summary_to_diagnostics_context,
    running_repair_summary,
    summarize_repair_output,
)
from gui_qt.workflows.retry_workflow import (
    create_retry_followup_workflow,
    describe_retry_followup_button,
    retry_followup_workflow_ready,
)
from gui_qt.runtime.cli_runner import CliRunner
from gui_qt.runtime.lifecycle import ShutdownCoordinator
from gui_qt.reports.doctor_report import (
    DoctorSummary,
    idle_summary,
    cancelled_summary,
    running_summary,
    stale_summary,
    summarize_doctor_report,
)
from gui_qt.reports.readiness_display import doctor_overview, preflight_line
from gui_qt.reports.translation_preprocessing import summarize_translation_preprocessing
from .user_copy import (
    BATCH_EXPORT_DIALOG_COPY,
    BATCH_WRITEBACK_DIALOG_COPY,
    BOOTSTRAP_PROGRESS_COPY,
    DIAGNOSTICS_LOG_COPY,
    DOCTOR_RUN_COPY,
    PROGRESS_DISPLAY_COPY,
    DISCLOSURE_COPY,
    READINESS_COPY,
    RETRY_FOLLOWUP_COPY,
    REVISION_WRITEBACK_DIALOG_COPY,
    WRITEBACK_SUMMARY_COPY,
    SETTINGS_SAVE_COPY,
    SPLIT_DIALOG_COPY,
    SYNC_ACTION_DIALOG_COPY,
)
from gui_qt.appearance.font_helpers import (
    core_optional_fonts_installed,
    optional_fonts_installed,
    user_fonts_dir,
)
from gui_qt.workers.font_worker import FontInstallResult, FontInstallWorker

from gui_qt.workbench.games_registry_actions import handle_post_apply_registry_update
from gui_qt.reports.games_registry_doctor_compare import compare_registry_with_doctor_report

from gui_qt.reports.manifest_resume_summary import (
    ManifestWorkflowDisplay,
    build_manifest_workflow_display,
    completed_manifest_entry_fact,
)
from gui_qt.reports.template_generation_report import (
    running_template_generation_summary,
    summarize_template_generation_output,
    template_generation_to_doctor_summary,
)
from gui_qt.reports.work_bootstrap_report import (
    running_work_bootstrap_summary,
    summarize_work_bootstrap_output,
    with_game_root_persist_warning,
    work_bootstrap_to_doctor_summary,
)
from gui_qt.workers.litellm_worker import (
    LiteLLMConnectionTestWorker,
    LiteLLMModelCatalogWorker,
    LiteLLMModuleWarmupWorker,
    LiteLLMProviderCatalogWorker,
    LiteLLMVersionWorker,
)
from gui_qt.settings.litellm_catalog_cache import LiteLLMCatalogCache
from gui_qt.settings.litellm_settings import read_sync_backend_models
from gui_qt.dialogs.custom_provider_dialog import CustomLiteLLMProviderDialog
from providers.gemini_model_catalog import (
    resolve_gemini_embedding_models,
    resolve_gemini_translation_models,
)
from providers.litellm_provider_config import (
    credential_provider_candidates,
    custom_provider_registry,
    load_provider_key_store,
    provider_display_label,
    resolve_provider_id,
    store_provider_key_store,
    ProviderCredentialStoreError,
    load_provider_api_key,
)
from foundation.optional_feature import FeatureInstallState, FeatureStatus
from gui_qt.runtime.optional_feature_install import (
    OptionalFeatureInstallController,
    action_enabled_for_status,
    build_litellm_controller,
    build_relation_analyzer_controller,
)
from .project_state import ProjectState
from gui_qt.appearance.theme import (
    apply_theme,
    is_applying_theme,
    is_high_contrast_active,
    is_syncing_color_scheme,
    qcolor_from_token,
    system_accent_hex,
    system_prefers_dark,
)
from gui_qt.appearance.app_identity import application_icon, set_windows_app_id
from gui_qt.appearance.icon_provider import (
    effective_device_pixel_ratio,
    fluent_icon,
    set_fluent_button_icon,
)
from gui_qt.appearance.theme_helpers import (
    ACCENT_SYSTEM,
    DEFAULT_ACCENT_PREFERENCE,
    DEFAULT_BACKDROP_PREFERENCE,
    DEFAULT_THEME_PREFERENCE,
    THEME_DARK,
    THEME_LIGHT,
    THEME_SYSTEM,
    normalize_accent_preference,
    normalize_backdrop_preference,
    normalize_theme_preference,
    read_gui_accent_from_config,
    read_gui_backdrop_from_config,
    read_gui_theme_from_config,
    resolve_effective_theme,
    write_gui_accent_to_config,
    write_gui_backdrop_to_config,
    write_gui_theme_to_config,
)
from gui_qt.appearance.backdrop import apply_window_backdrop, prepare_window_for_backdrop
from gui_qt.appearance.theme_tokens import tokens_for_theme
from gui_qt.appearance.motion import (
    PageTransitionController,
    SIDEBAR_TRANSITION_DURATION_MS,
    system_animations_enabled,
)
from gui_qt.settings.settings_schema import (
    ADVANCED_SETTING_FIELD_BY_KEY,
    ADVANCED_SETTING_FIELDS,
    CONTEXT_PRIMARY_SETTING_CATEGORY,
    CONTEXT_PRIMARY_SETTING_KEYS,
    BASIC_RECOMMENDED_VALUES,
    SettingField,
    allowed_gemini_rotation_models,
    config_with_pending_catalog_updates,
    read_advanced_settings,
    recommended_advanced_settings,
)
from .settings.coordinator import SettingsCoordinator
from .settings.leave_guard import settings_leave_guard_prompt
from .settings.save_apply import SettingsSaveExtras, apply_collected_settings
from .settings.page_contract import SettingsPageActions
from .settings.litellm_page import (
    RETIRED_LITELLM_WARMUP_WORKERS as _RETIRED_LITELLM_WARMUP_WORKERS,
)
from .settings.models_page import (
    ModelsSettingsPage,
    batch_thinking_value_for_load,
    batch_thinking_value_for_model_change,
    should_save_batch_thinking_level,
    supports_batch_thinking,
)
from .settings.project_page import ProjectSettingsPage
from .settings.context_page import ContextSettingsPage
from .settings.advanced_page import AdvancedSettingsPage
from .settings.appearance_page import AppearanceSettingsPage
from .settings.shortcuts_page import ShortcutsSettingsPage, shortcut_catalog
from .settings.api_keys_page import ApiKeysSettingsPage
from .settings.extensions_page import ExtensionsSettingsPage
from .settings.workspace_page import WorkspaceSettingsPage
from .settings.field_widgets import (
    apply_setting_value_to_widget,
    format_setting_text,
    setting_value_from_widget,
    update_setting_error_label,
)
from .settings.gemini_catalog_widgets import (
    gemini_catalog_list_values,
    gemini_model_checklist_values,
    refresh_gemini_model_checklist,
    set_gemini_catalog_list_values,
    set_gemini_model_checklist_values,
)
from .settings.page_contract import SettingsIssue
from .settings.registry import (
    CONFIG_SNAPSHOT_KEYS_BY_PAGE as _CONFIG_SNAPSHOT_KEYS_BY_PAGE,
    SETTINGS_CONFIG_PAGE_KEYS as _SETTINGS_CONFIG_PAGE_KEYS,
    SETTINGS_LAZY_ATTR_TO_PAGE as _SETTINGS_LAZY_ATTR_TO_PAGE,
    SETTINGS_PAGE_SPECS as _SETTINGS_PAGE_SPECS,
    WORKSPACE_MANAGED_KEYS as _SETTINGS_WORKSPACE_MANAGED_KEYS,
    build_default_registry,
)

from gui_qt.workflows.translation_workflow import (
    TranslationWorkflow,
    WorkflowUpdate,
    build_export_writeback_cli_args,
)
from gui_qt.widgets.widget_helpers import (
    input_dialog_int,
    input_dialog_item,
    input_dialog_text,
    message_box_information,
    message_box_question,
    message_box_warning,
)
from .user_copy import (
    APP_BRAND_COPY,
    SHELL_WRITEBACK_STATUS_COPY,
    DURABLE_SYNC_RUN_COPY,
    SUGARCUBE_BATCH_COPY,
    SUGARCUBE_PROJECT_COPY,
    TRANSLATION_PREFLIGHT_COPY,
    TRANSLATION_TARGET_COPY,
    MODEL_CATALOG_SOURCE_LABELS,
    APP_SHUTDOWN_COPY,
    REVISION_CORPUS_COPY,
    REVIEW_WORKSPACE_COPY,
    REVISION_PROPOSAL_COPY,
    SETTINGS_WORKSPACE_IMMEDIATE_SAVE,
    SETTINGS_WORKSPACE_UNSAVED_CHANGES,
    SETTINGS_MODEL_ENTRY_COPY,
    PROJECT_ANALYSIS_COPY,
    CONTEXT_LIBRARY_COPY,
    COVERAGE_REVIEW_COPY,
    KEYWORD_CANDIDATE_COPY,
    SUGARCUBE_MACRO_COPY,
    FINAL_REVIEW_RECOVERY_MESSAGE,
    REVIEW_RETRY_COPY,
    format_final_review_failure_reasons,
    format_manifest_path_fact,
)
from gui_qt.dialogs.final_review_dialog import FinalReviewFindingsDialog
from gui_qt.workflows.final_review_workflow import FinalReviewWorkflow
from gui_qt.dialogs.revision_selection_dialog import RevisionProposalSelectionDialog
from gui_qt.workflows.revision_workflow import (
    RevisionProposalConfirmWorkflow,
    RevisionProposalImportWorkflow,
)
from gui_qt.workers.coverage_worker import CoverageReviewImportWorker, CoverageExportWorker
from gui_qt.workers.context_library_worker import (
    ContextLibraryStatusJob,
    ContextLibraryStatusResult,
    collect_context_library_status,
)
from gui_qt.runtime.operation_identity import (
    context_library_config_digest,
    is_current_identity,
    revision_corpus_export_identity,
)
from gui_qt.reports.revision_corpus_report import RevisionCorpusExportResult
from gui_qt.workflows.revision_corpus_workflow import RevisionCorpusExportWorkflow
from gui_qt.dialogs.project_analysis_review_dialog import ProjectAnalysisReviewDialog
from gui_qt.workflows.project_analysis_workflow import (
    ProjectAnalysisWorkflow,
    discover_keyword_summary_path,
)
from .work_modes import (
    WORKBENCH_NAV_ORDER,
    WorkMode,
    WorkbenchNavItem,
    bootstrap_disabled_message,
    default_work_mode_for_nav,
    normalize_work_mode,
    work_mode_hint_texts,
    work_mode_spec,
    workbench_nav_for_work_mode,
    workbench_nav_spec,
)

from .workbench import WorkbenchPageActions
from .workbench.coordinator import WorkbenchPageCoordinator
from .workbench.batch_translation_page import BatchActionState, BatchTranslationPage
from .workbench.context_library_page import ContextLibraryPage
from .workbench.keywords_page import KeywordsPage
from .workbench.revision_page import RevisionPage
from .workbench.sync_translation_page import SyncTranslationPage
from .workbench.translation_page import TranslationTargetSection, strategy_label
from .workbench.task_controls import task_status_has_result
from .workbench_session import WorkbenchModeSession
from gui_qt.workflows.batch_workflow_support import (
    machine_output_args,
    resolve_submit_max_cost,
)
from gui_qt.workflows.workflow_factory import create_workflow, resume_workflow
from gui_qt.reports.workflow_progress import (
    WorkflowProgressState,
    create_workflow_progress_state,
    strip_progress_eta_suffix,
    update_workflow_progress_from_line,
)
from gui_qt.widgets.widget_helpers import (
    NoWheelComboBox,
    NoWheelTabWidget,
    set_disclosure_state,
)
from gui_qt.widgets.wizard_timeline import WizardTimeline
from gui_qt.widgets.log_highlighter import LogHighlighter
from gui_qt.appearance.status_icons import StatusBadge
from gui_qt.widgets.breadcrumb_bar import BreadcrumbBar
from gui_qt.widgets.info_bar import InfoBar
from gui_qt.widgets.shell_nav_delegate import ShellNavItemDelegate
from gui_qt.widgets.toast_widget import ToastNotification, ToastStyle

# #348 P3: each work mode maps to the routing stage whose resolved profile is
# shown as a workflow fact.
_RESOLVED_STAGE_BY_WORK_MODE = {
    WorkMode.BATCH_TRANSLATION: model_profile.STAGE_TRANSLATION,
    WorkMode.SYNC_TRANSLATION: model_profile.STAGE_TRANSLATION,
    WorkMode.KEYWORD_EXTRACTION: model_profile.STAGE_KEYWORD,
    WorkMode.SYNC_KEYWORD_EXTRACTION: model_profile.STAGE_KEYWORD,
    WorkMode.REVISION: model_profile.STAGE_REVISION,
    WorkMode.SYNC_REVISION: model_profile.STAGE_REVISION,
    WorkMode.PROJECT_ANALYSIS: model_profile.STAGE_PROJECT_ANALYSIS,
    WorkMode.FINAL_REVIEW: model_profile.STAGE_FINAL_REVIEW,
}
_RESOLVED_STAGE_EXECUTION_BY_WORK_MODE = {
    WorkMode.BATCH_TRANSLATION: model_profile.ExecutionStrategy.GEMINI_BATCH,
    WorkMode.SYNC_TRANSLATION: model_profile.ExecutionStrategy.SYNC,
    WorkMode.KEYWORD_EXTRACTION: model_profile.ExecutionStrategy.GEMINI_BATCH,
    WorkMode.SYNC_KEYWORD_EXTRACTION: model_profile.ExecutionStrategy.SYNC,
    WorkMode.REVISION: model_profile.ExecutionStrategy.GEMINI_BATCH,
    WorkMode.SYNC_REVISION: model_profile.ExecutionStrategy.SYNC,
    WorkMode.PROJECT_ANALYSIS: model_profile.ExecutionStrategy.SYNC,
    WorkMode.FINAL_REVIEW: model_profile.ExecutionStrategy.GEMINI_BATCH,
}

# Diagnostics splitter: empty logs collapse; visible logs favor active output.
_DIAGNOSTICS_IDLE_CONTEXT_RATIO = 0.72
_DIAGNOSTICS_RUNNING_CONTEXT_RATIO = 0.32

# Dedicated status-page indices; task sessions update these values off-surface.
_BATCH_STAGE_PREPARE = 0  # 环境检查
_BATCH_STAGE_EXECUTE = 1  # 进度
_BATCH_STAGE_RESULT = 2  # 写回 / 结果

_LOG_FLUSH_INTERVAL_MS = 80
_LAYOUT_SYNC_DEBOUNCE_MS = 32
_LITELLM_MODEL_SELECTION_SAVE_DEBOUNCE_MS = 400
_UI_PROGRESS_FLUSH_INTERVAL_MS = 100
_CONTEXT_STATUS_CACHE_TTL_S = 2.0

# Unified application-shell routes. The legacy tab/list widgets remain as
# internal state adapters, while these semantic destinations drive the only
# visible primary navigation.
_SHELL_ROUTE_PROJECT_PREPARE = "project_prepare"
_SHELL_ROUTE_SETTINGS = "settings"
_SHELL_ROUTE_DIAGNOSTICS = "diagnostics"
_SHELL_ROUTE_QUEUE = "queue"
_SHELL_WORKBENCH_PREFIX = "workbench:"
_SHELL_TASK_ROUTES = tuple(
    f"{_SHELL_WORKBENCH_PREFIX}{item.value}" for item in WORKBENCH_NAV_ORDER
)
_SHELL_ROUTE_ICONS: dict[str, str] = {
    _SHELL_ROUTE_PROJECT_PREPARE: "folder-cog",
    f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.TRANSLATION.value}": "language",
    f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.KEYWORDS.value}": "tag",
    f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.REVISION.value}": "edit",
    f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.CONTEXT.value}": "library",
    _SHELL_ROUTE_SETTINGS: "settings",
}
_SIDEBAR_EXPANDED_WIDTH = 224
_SIDEBAR_COMPACT_WIDTH = 56
_SIDEBAR_AUTO_COMPACT_BREAKPOINT = 1008
_SIDEBAR_ANIMATION_DURATION_MS = SIDEBAR_TRANSITION_DURATION_MS



def _workflow_output_updates_writeback(step_key: str, output: str) -> bool:
    """Return whether a completed workflow step carries a check result."""

    try:
        envelope = cli_contract.parse_result_envelope(output)
    except ValueError:
        envelope = None
    return bool(
        (
            envelope is not None
            and envelope.get("command") == "check"
            and envelope.get("status")
        )
        or step_key == "check-parent"
    )

class _SettingsNavListWidget(QListWidget):
    """Horizontal settings category bar with pixel scrolling and full right-edge visibility."""

    def updateGeometries(self) -> None:
        bar = self.horizontalScrollBar()
        prev_val = bar.value()
        super().updateGeometries()
        if bar.maximum() > 0:
            bar.setMaximum(bar.maximum() + 2)
            if prev_val > bar.value():
                bar.setValue(min(bar.maximum(), prev_val))

    def _ensure_index_within_viewport(self, index) -> None:
        rect = self.visualRect(index)
        viewport_right = self.viewport().rect().right()
        if rect.isValid() and rect.right() > viewport_right:
            bar = self.horizontalScrollBar()
            bar.setValue(min(bar.maximum(), bar.value() + (rect.right() - viewport_right)))

    def scrollTo(
        self,
        index,
        hint: QAbstractItemView.ScrollHint = QAbstractItemView.ScrollHint.EnsureVisible,
    ) -> None:
        super().scrollTo(index, hint)
        self._ensure_index_within_viewport(index)

    def scrollToItem(
        self,
        item: QListWidgetItem | None,
        hint: QAbstractItemView.ScrollHint = QAbstractItemView.ScrollHint.EnsureVisible,
    ) -> None:
        super().scrollToItem(item, hint)
        if item is not None:
            self._ensure_index_within_viewport(self.indexFromItem(item))


class _ControllerField:
    """Data descriptor forwarding a MainWindow field to its owning TaskController."""

    def __init__(self, controller_name: str, attr_name: str) -> None:
        self._controller_name = controller_name
        self._attr_name = attr_name

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        controller = getattr(instance._task_controllers(), self._controller_name)
        return getattr(controller, self._attr_name)

    def __set__(self, instance: Any, value: Any) -> None:
        controller = getattr(instance._task_controllers(), self._controller_name)
        setattr(controller, self._attr_name, value)


class _TaskStateField:
    """Data descriptor forwarding a MainWindow task flag to its TaskState."""

    def __init__(self, attr_name: str) -> None:
        self._attr_name = attr_name

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        return getattr(instance._task_state(), self._attr_name)

    def __set__(self, instance: Any, value: Any) -> None:
        setattr(instance._task_state(), self._attr_name, value)


class MainWindow(QMainWindow):
    _shutdown_requested: bool = False
    _shutdown_confirmation_active: bool = False
    _loading_config_to_ui: bool = False
    _defer_shell_route_transition: bool = False
    _workflow: Any = None

    _task_running = _TaskStateField("running")
    _active_command = _TaskStateField("active_command")
    _split_status_entries = _ControllerField("batch", "split_status_entries")
    _split_status_selected_manifest_path = _ControllerField(
        "batch", "split_status_selected_manifest_path"
    )
    _completed_manifest_snapshot = _ControllerField(
        "batch", "completed_manifest_snapshot"
    )
    _viewing_completed_manifest = _ControllerField(
        "batch", "viewing_completed_manifest"
    )
    _active_apply_export_mode = _ControllerField(
        "batch", "active_apply_export_mode"
    )
    _retry_followup_confirmed = _ControllerField(
        "batch", "retry_followup_confirmed"
    )
    _sugarcube_batch_manifest = _ControllerField(
        "batch", "sugarcube_batch_manifest"
    )
    _sugarcube_batch_identity = _ControllerField(
        "batch", "sugarcube_batch_identity"
    )
    _compare_variants_names = _ControllerField("batch", "compare_variants_names")
    _compare_variants_temp_file = _ControllerField(
        "batch", "compare_variants_temp_file"
    )
    _pending_translation_start = _ControllerField(
        "batch", "pending_translation_start"
    )

    _durable_status_output_lines = _ControllerField(
        "sync", "durable_status_output_lines"
    )
    _durable_status_poll_active = _ControllerField(
        "sync", "durable_status_poll_active"
    )
    _durable_status_run_id = _ControllerField("sync", "durable_status_run_id")
    _durable_status_project_key = _ControllerField(
        "sync", "durable_status_project_key"
    )
    _durable_status_identity_dir = _ControllerField(
        "sync", "durable_status_identity_dir"
    )
    _workflow_progress = _ControllerField("sync", "workflow_progress")
    _workflow_progress_base_facts = _ControllerField(
        "sync", "workflow_progress_base_facts"
    )
    _workflow_progress_run_id = _ControllerField(
        "sync", "workflow_progress_run_id"
    )
    _progress_stopping = _ControllerField("sync", "progress_stopping")

    _keyword_merge_candidates_path = _ControllerField(
        "keyword", "merge_candidates_path"
    )
    _keyword_candidate_selection = _ControllerField(
        "keyword", "candidate_selection"
    )
    _keyword_candidate_generation = _ControllerField(
        "keyword", "candidate_generation"
    )

    _revision_corpus_export_result = _ControllerField(
        "revision", "corpus_export_result"
    )
    _revision_proposal_stage_result = _ControllerField(
        "revision", "proposal_stage_result"
    )
    _revision_corpus_doctor_report_stale = _ControllerField(
        "revision", "corpus_doctor_report_stale"
    )
    _final_review_findings_cache_key = _ControllerField(
        "revision", "final_review_findings_cache_key"
    )
    _final_review_findings_cache = _ControllerField(
        "revision", "final_review_findings_cache"
    )

    _bootstrap_progress = _ControllerField("bootstrap", "bootstrap_progress")
    _bootstrap_progress_tracker = _ControllerField(
        "bootstrap", "bootstrap_progress_tracker"
    )
    _sugarcube_macro_draft_path = _ControllerField(
        "bootstrap", "sugarcube_macro_draft_path"
    )
    _doctor_summary_mode = _ControllerField("bootstrap", "doctor_summary_mode")
    _doctor_summary_status = _ControllerField("bootstrap", "doctor_summary_status")
    _doctor_check_completed = _ControllerField(
        "bootstrap", "doctor_check_completed"
    )
    _doctor_run_identity = _ControllerField("bootstrap", "doctor_run_identity")
    _doctor_process_error = _ControllerField("bootstrap", "doctor_process_error")
    _doctor_stop_reason = _ControllerField("bootstrap", "doctor_stop_reason")
    _last_doctor_report = _ControllerField("bootstrap", "last_doctor_report")
    _last_doctor_report_game_root = _ControllerField(
        "bootstrap", "last_doctor_report_game_root"
    )

    def __init__(
        self,
        *,
        qt_app: QApplication | None = None,
        resources_dir: Path | None = None,
        project_state: ProjectState | None = None,
        bootstrap_config: dict[str, Any] | None = None,
        litellm_catalog_cache: LiteLLMCatalogCache | None = None,
    ):
        super().__init__()
        prepare_window_for_backdrop(self)
        app = QApplication.instance()
        if app is not None:
            app.focusChanged.connect(self._ensure_focused_widget_visible)
        self.setWindowTitle(APP_BRAND_COPY["window_title"])
        self.setMinimumSize(960, 640)
        self.resize(1180, 780)

        self.state = project_state or ProjectState()
        self._litellm_cache = litellm_catalog_cache or LiteLLMCatalogCache()
        self._diagnostics_context_fingerprint: tuple[object, ...] | None = None
        self._diagnostics_log_panel_visible = False
        self._diagnostics_log_content_present = False
        self._pending_log_content_present = False
        self._diagnostics_log_document_update = False
        self._diagnostics_splitter_user_adjusted = False
        self._diagnostics_splitter_programmatic = False
        self._diagnostics_splitter_manual_context_ratio: float | None = None
        self._context_library_status_cache: ContextLibraryStatusResult | None = None
        self._context_library_status_cache_at = 0.0
        self._context_library_status_job: ContextLibraryStatusJob | None = None
        self._context_library_status_pending_base = ""
        if bootstrap_config is None:
            bootstrap_config = self.state.load_translator_config()
        from engine_adapters.project_config import resolve_project_configuration
        try:
            bootstrap_config = resolve_project_configuration(bootstrap_config, self.state.config_path)
        except (ValueError, OSError, TypeError):
            pass
        self._context_library_config_snapshot = copy.deepcopy(bootstrap_config)
        self._context_library_flags_cache: tuple[str, dict[str, bool]] | None = None
        self._diagnostics_refresh_input_key: tuple[object, ...] | None = None
        self._main_tab_enter_generation = 0
        self._pending_log_lines: list[str] = []
        self._enter_activate_buttons: set[QAbstractButton] = set()
        self._workflow_progress_dirty = False
        self._log_flush_timer = QTimer(self)
        self._log_flush_timer.setSingleShot(True)
        self._log_flush_timer.setInterval(_LOG_FLUSH_INTERVAL_MS)
        self._log_flush_timer.timeout.connect(self._flush_pending_log_lines)
        self._progress_flush_timer = QTimer(self)
        self._progress_flush_timer.setSingleShot(True)
        self._progress_flush_timer.setInterval(_UI_PROGRESS_FLUSH_INTERVAL_MS)
        self._progress_flush_timer.timeout.connect(self._flush_throttled_progress_ui)
        self._layout_sync_timer = QTimer(self)
        self._layout_sync_timer.setSingleShot(True)
        self._layout_sync_timer.setInterval(_LAYOUT_SYNC_DEBOUNCE_MS)
        self._layout_sync_timer.timeout.connect(self._sync_layout_sizes)
        self._qt_app = qt_app
        self._resources_dir = resources_dir or Path(__file__).resolve().parent / "resources"
        self.setWindowIcon(application_icon(self._resources_dir))
        self._theme_preference = (
            read_gui_theme_from_config(bootstrap_config)
            if isinstance(bootstrap_config, dict)
            else DEFAULT_THEME_PREFERENCE
        )
        self._accent_preference = (
            read_gui_accent_from_config(bootstrap_config)
            if isinstance(bootstrap_config, dict)
            else DEFAULT_ACCENT_PREFERENCE
        )
        self._last_applied_system_accent: str | None = None
        self._backdrop_preference = (
            read_gui_backdrop_from_config(bootstrap_config)
            if isinstance(bootstrap_config, dict)
            else DEFAULT_BACKDROP_PREFERENCE
        )
        self._mica_active = False
        self.runner = CliRunner(self)
        self._runner_terminal_generation = 0
        self._loading_config_to_ui = False
        self._loading_theme_to_ui = False
        self._task_state_instance = TaskState()
        self._command_dispatcher_instance = self._build_command_dispatcher()
        self._task_controllers_instance = self._build_task_controllers()
        self._workflow = None
        self._work_mode = WorkMode.SYNC_TRANSLATION if self._mv_project_setup_available() else WorkMode.BATCH_TRANSLATION
        self._workbench_nav_item = WorkbenchNavItem.TRANSLATION
        # Session emptiness is not navigation state: a user can choose 同步
        # before it has produced any workflow or manifest to save.
        self._last_mode_by_nav: dict[WorkbenchNavItem, WorkMode] = {
            item: default_work_mode_for_nav(item) for item in WORKBENCH_NAV_ORDER
        }
        self._last_mode_by_nav[self._workbench_nav_item] = self._work_mode
        # Unified translation entry state (#348 P3): profile/strategy are
        # resolved from model_routing when present; legacy configs keep the
        # empty selection so defaults behave exactly as before.
        self._translation_target: dict[str, str] = {
            "profile_id": "",
            "strategy": "",
        }
        self._translation_routing_active = False
        self._resolved_stage_fact_cache: dict[tuple[WorkMode, str, str], str] = {}
        self._translation_supported_strategies: dict[str, tuple[str, ...]] = {}
        self._translation_profile_models: dict[str, str] = {}
        self._profile_models_profile_id = ""
        self._profile_models_connection_id = ""
        self._readiness_doctor_summary = idle_summary()
        self._readiness_doctor_identity = None
        self._readiness_doctor_report = None
        self._readiness_doctor_error = ""
        self._readiness_preflight_identity = None
        self._readiness_preflight_status = "idle"
        self._readiness_preflight_payload = None
        self._readiness_task_generation = 0
        # Live durable-run progress (#348 P3 A2): a read-only status poller
        # runs beside the main worker and never touches the run state.
        self._durable_status_runner = None
        self._durable_status_poll_timer = QTimer(self)
        self._durable_status_poll_timer.setSingleShot(False)
        self._durable_status_poll_timer.timeout.connect(self._poll_durable_status)
        self._bootstrap_progress_eta_timer = QTimer(self)
        self._bootstrap_progress_eta_timer.setInterval(1000)
        self._bootstrap_progress_eta_timer.timeout.connect(
            self._on_bootstrap_progress_eta_tick
        )
        self._doctor_timeout_timer = QTimer(self)
        self._doctor_timeout_timer.setSingleShot(True)
        self._doctor_timeout_timer.setInterval(5 * 60 * 1000)
        self._doctor_timeout_timer.timeout.connect(self._on_doctor_timeout)
        self._writeback_manifest_path = ""
        self._config_ui_saved_snapshot: dict[str, object] = {}
        self._advanced_setting_widgets: dict[str, QWidget] = {}
        self._advanced_setting_error_labels: dict[str, QLabel] = {}
        self._settings_nav_rows: dict[str, int] = {}
        self._shell_nav_rows: dict[str, int] = {}
        self._shell_footer_rows: dict[str, int] = {}
        self._shell_section_items: list[QListWidgetItem] = []
        self._shell_nav_dispatching = False
        self._sidebar_compact = False
        self._sidebar_user_override: bool | None = None
        self._sidebar_anim: QVariantAnimation | None = None
        self._sidebar_animation_duration_ms = _SIDEBAR_ANIMATION_DURATION_MS
        self._page_transition = PageTransitionController(self)
        self._last_shell_route: str | None = None
        self._pending_config_tab_entrance_replay: bool = False
        self._shell_special_route: str | None = None
        self._shell_task_status_index: int | None = None
        self._last_main_tab_index = 0
        self._handling_config_tab_leave = False
        self._font_install_worker: FontInstallWorker | None = None
        self._sdk_install_worker = None
        # _games_registry_panel is intentionally NOT set here so attribute access
        # triggers __getattr__ lazy materialization of 设置 · 项目列表.
        self._litellm_install: OptionalFeatureInstallController | None = None
        self._relation_analyzer_install: OptionalFeatureInstallController | None = None
        self._shutdown_requested = False
        # QMessageBox.exec() keeps a nested loop alive during close confirmation;
        # pause queued workflow starts until the user confirms or cancels.
        self._shutdown_confirmation_active = False
        self._workflow_step_deferred_for_close_confirmation = False
        self._shutdown_close_ready = False
        self._shutdown_coordinator = ShutdownCoordinator(self)
        self._configure_shutdown_coordinator()
        self._optional_feature_last_failed: set[str] = set()
        self._settings_pages_built: set[str] = set()
        self._settings_lazy_resolving = False

        central = QWidget()
        central.setObjectName("app_shell")
        self._app_shell = central
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_app_sidebar())

        main = QWidget()
        main.setObjectName("app_main")
        self._app_main = main
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        self._page_header = self._build_page_header()
        main_layout.addWidget(self._page_header)
        root_layout.addWidget(main, 1)

        self.tab_widget = NoWheelTabWidget()
        self.tab_widget.setObjectName("main_tabs")
        main_layout.addWidget(self.tab_widget, 1)

        self._build_workbench_tab()
        self._build_config_tab()
        self._build_log_tab()
        self._build_queue_tab()
        # The sidebar replaces tab switching, so the hidden outer tab bar must
        # not stay in the keyboard focus chain: QTabWidget hands Tab focus to
        # its tab bar and claims the event, which stalls traversal when the bar
        # is invisible (#299).
        self.tab_widget.tabBar().setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tab_widget.tabBar().hide()
        self._populate_shell_nav()
        self._setup_shell_status_bar()
        self._refresh_action_icons()

        # batch_model / thinking signals are wired when the models settings page
        # is first built (lazy settings pages).
        self._last_main_tab_index = self.tab_widget.currentIndex()
        self.tab_widget.currentChanged.connect(self._on_tab_changed)
        self._sync_shell_nav_selection()

        # Connect runner
        self.runner.line_ready.connect(self._on_cli_line_ready)
        self.runner.stdout_line_ready.connect(self._on_cli_stdout_line_ready)
        self.runner.stderr_line_ready.connect(self._on_cli_stderr_line_ready)
        self.runner.finished.connect(self._on_finished)
        self.runner.error.connect(self._on_runner_error)

        self._refresh_project_label()
        self._show_pending_game_root_redirect_notice()
        # Settings widgets are lazy: skip API label / full config→UI until a
        # settings section is materialized (or save/reload needs it). Cold start
        # only paints the workbench shell; settings pages build on first visit.
        # Idle chrome only — skip resume/manifest disk walks until deferred
        # startup refresh (see _deferred_startup_refresh).
        self._set_doctor_summary(idle_summary(), resume_available=(False, ""))
        QTimer.singleShot(0, self._deferred_startup_refresh)
        QTimer.singleShot(0, self._sync_work_mode_hint_height)

        # Keyboard shortcuts
        self._setup_shortcuts()

    def _shell_nav_shortcut_entries(self) -> list[tuple[str, str]]:
        """Canonical sidebar destinations for navigation shortcuts.

        Fixed order matching ``_populate_shell_nav`` so the Settings catalog can
        be built before the shell list is populated, and stays aligned with IA.
        """
        return [
            (_SHELL_ROUTE_PROJECT_PREPARE, "项目与环境"),
            (
                f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.TRANSLATION.value}",
                workbench_nav_spec(WorkbenchNavItem.TRANSLATION).label,
            ),
            (
                f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.KEYWORDS.value}",
                "关键词 / 术语",
            ),
            (
                f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.REVISION.value}",
                workbench_nav_spec(WorkbenchNavItem.REVISION).label,
            ),
            (
                f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.CONTEXT.value}",
                workbench_nav_spec(WorkbenchNavItem.CONTEXT).label,
            ),
            (_SHELL_ROUTE_SETTINGS, "设置"),
        ]

    def _shortcut_catalog(self) -> list[tuple[str, list[tuple[str, str]]]]:
        """Human-readable shortcut groups for the Settings · 快捷键 page."""
        return shortcut_catalog(
            [label for _route, label in self._shell_nav_shortcut_entries()]
        )

    def _setup_shortcuts(self) -> None:
        """Bind global keyboard shortcuts aligned with the shell information architecture."""
        self._doctor_shortcut = QShortcut(QKeySequence("Ctrl+D"), self)
        # Use the project-bar dispatcher so Ctrl+D can also cancel doctor / template.
        self._doctor_shortcut.activated.connect(self._on_doctor_button_clicked)

        self._translate_shortcut = QShortcut(QKeySequence("Ctrl+T"), self)
        self._translate_shortcut.activated.connect(self._on_start_translation)

        self._kill_shortcut = QShortcut(QKeySequence("Ctrl+K"), self)
        self._kill_shortcut.activated.connect(self._on_kill)

        self._open_diagnostics_shortcut = QShortcut(QKeySequence("Ctrl+L"), self)
        self._open_diagnostics_shortcut.activated.connect(
            lambda: self._activate_shell_route(_SHELL_ROUTE_DIAGNOSTICS)
        )

        self._open_queue_shortcut = QShortcut(QKeySequence("Ctrl+Shift+Q"), self)
        self._open_queue_shortcut.activated.connect(
            lambda: self._activate_shell_route(_SHELL_ROUTE_QUEUE)
        )

        self._clear_log_shortcut = QShortcut(QKeySequence("Ctrl+Shift+L"), self)
        self._clear_log_shortcut.activated.connect(self._on_clear_log)

        # Config save — only active when config tab is shown
        self._save_config_shortcut = QShortcut(QKeySequence("Ctrl+S"), self)
        self._save_config_shortcut.activated.connect(self._shortcut_save_config)

        # Primary shell destinations (sidebar order), not legacy main-tab indices.
        self._shell_route_shortcuts: list[QShortcut] = []
        for index, (route, _label) in enumerate(
            self._shell_nav_shortcut_entries(),
            start=1,
        ):
            if index > 9:
                break
            sc = QShortcut(QKeySequence(f"Ctrl+{index}"), self)
            sc.activated.connect(
                lambda checked=False, target=route: self._activate_shell_route(target)
            )
            self._shell_route_shortcuts.append(sc)

        self._diagnostics_nav_shortcut = QShortcut(QKeySequence("Ctrl+0"), self)
        self._diagnostics_nav_shortcut.activated.connect(
            lambda: self._activate_shell_route(_SHELL_ROUTE_DIAGNOSTICS)
        )

        self._toggle_sidebar_shortcut = QShortcut(QKeySequence("Ctrl+B"), self)
        self._toggle_sidebar_shortcut.activated.connect(self._toggle_sidebar_compact)

        # Button tooltips with shortcut hints
        if hasattr(self, "doctor_btn"):
            self.doctor_btn.setToolTip("环境检查 (Ctrl+D)")
        if hasattr(self, "translate_btn"):
            self.translate_btn.setToolTip("开始当前任务 (Ctrl+T)")
        if hasattr(self, "kill_btn"):
            self.kill_btn.setToolTip("停止任务 (Ctrl+K)")
        if hasattr(self, "header_log_btn"):
            self.header_log_btn.setToolTip("诊断与运行日志 (Ctrl+L / Ctrl+0)")
        if hasattr(self, "header_queue_btn"):
            self.header_queue_btn.setToolTip("任务中心 (Ctrl+Shift+Q)")
        if hasattr(self, "clear_log_btn"):
            self.clear_log_btn.setToolTip("清空日志 (Ctrl+Shift+L)")
        if hasattr(self, "save_config_btn"):
            self.save_config_btn.setToolTip("保存设置 (Ctrl+S)")
        self._sync_task_shortcuts()

    def _shortcut_save_config(self) -> None:
        """Handle Ctrl+S: only save when the config tab is active."""
        if not self._task_state().can_save_config:
            return
        if hasattr(self, "tab_widget") and hasattr(self, "_config_tab"):
            if self.tab_widget.currentWidget() is self._config_tab:
                self._on_save_config()

    def _deferred_startup_refresh(self) -> None:
        if self._shutdown_requested:
            return
        self._apply_work_mode_ui(
            refresh_manifest_writeback=True,
            refresh_diagnostics=False,
        )
        QTimer.singleShot(0, self._deferred_startup_diagnostics_refresh)

    def _deferred_startup_diagnostics_refresh(self) -> None:
        if self._shutdown_requested:
            return
        self._refresh_manifest_derived_ui(refresh_diagnostics=True)

    def eventFilter(self, watched: Any, event: QEvent) -> bool:
        if (
            isinstance(watched, QAbstractButton)
            and watched in self._enter_activate_buttons
            and event.type() == QEvent.Type.KeyPress
            and event.key() in {Qt.Key.Key_Enter, Qt.Key.Key_Return}
        ):
            # Qt buttons activate with Space only; allow Enter/Return on the
            # explicitly opted-in main-window buttons. Dialog buttons are never
            # registered here, so their default-button semantics are untouched.
            watched.click()
            return True
        if (
            event.type() == QEvent.Type.KeyPress
            and watched in (
                getattr(self, "shell_nav", None),
                getattr(self, "shell_nav_footer", None),
            )
            and watched is not None
        ):
            key = event.key()
            if key in {Qt.Key.Key_Up, Qt.Key.Key_Down}:
                self._move_shell_nav(forward=key == Qt.Key.Key_Down)
                return True
            if key in {Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space}:
                item = watched.currentItem()
                route = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
                if route:
                    self._activate_shell_route(str(route))
                    return True
        if (
            getattr(self, "work_mode_hint_label", None) is watched
            and event.type() == QEvent.Type.Resize
        ):
            self._sync_work_mode_hint_height()
        split_table = getattr(self, "split_status_table", None)
        if split_table is not None and watched in (split_table, split_table.viewport()):
            if event.type() == QEvent.Type.KeyPress and event.key() in {
                Qt.Key.Key_Return,
                Qt.Key.Key_Enter,
                Qt.Key.Key_Space,
            }:
                delegate = getattr(self, "_split_status_action_delegate", None)
                if delegate is not None and delegate.keyboard_activate(
                    split_table.currentIndex()
                ):
                    return True
            if watched is split_table.viewport():
                if event.type() == QEvent.Type.Resize:
                    self._sync_split_status_table_columns()
                elif event.type() in {QEvent.Type.Leave, QEvent.Type.MouseMove}:
                    delegate = getattr(self, "_split_status_action_delegate", None)
                    if delegate is not None:
                        if event.type() == QEvent.Type.Leave:
                            delegate.clear_hover_state()
                            delegate.clear_pressed_state()
                        else:
                            index = split_table.indexAt(event.position().toPoint())
                            if not index.isValid() or not is_split_action_column(index.column()):
                                delegate.clear_hover_state()
                                delegate.clear_pressed_state()
        return super().eventFilter(watched, event)

    def showEvent(self, event: QEvent) -> None:
        """Keep the initial keyboard focus on the window itself.

        On Windows the activation logic can hand focus to the first focusable
        control (the log button), which then swallows arrow keys; the window
        keeps Up/Down page switching working right after startup. Later shows
        (minimize restore, window switching) do not steal focus from controls
        the user is editing (#299).
        """
        super().showEvent(event)
        if not getattr(self, "_screen_changed_connected", False):
            handle = self.windowHandle()
            if handle is not None:
                handle.screenChanged.connect(self._on_screen_or_dpr_changed)
                self._screen_changed_connected = True
        if not getattr(self, "_initial_focus_set", False):
            self._initial_focus_set = True
            self.setFocus()
            self._apply_window_backdrop()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Return keyboard focus to the window when clicking inert background.

        Qt keeps the previous focus when the user clicks a label, frame or
        other non-interactive surface; handing focus back to the window makes
        the arrow-key page switching work again right after such a click.
        Interactive controls consume their own clicks and never reach here.
        """
        super().mousePressEvent(event)
        self.setFocus()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Switch the sidebar page with Up/Down when no control took the key."""
        app = QApplication.instance()
        focus = app.focusWidget() if app is not None else None
        window_owns_focus = focus is self or focus is None
        if (
            window_owns_focus
            and event.key() in {Qt.Key.Key_Up, Qt.Key.Key_Down}
        ):
            self._move_shell_nav(forward=event.key() == Qt.Key.Key_Down)
            event.accept()
            return
        super().keyPressEvent(event)

    def _move_shell_nav(self, *, forward: bool) -> None:
        """Move the shell sidebar selection by one page, skipping section headers."""
        entries = [
            (nav, row, route)
            for nav, row, route in self._all_shell_nav_routes()
            if nav.item(row).flags() & Qt.ItemFlag.ItemIsEnabled
            and not nav.item(row).isHidden()
        ]
        if not entries:
            return
        current_route = self._current_shell_route()
        current_index = next(
            (idx for idx, (_nav, _row, route) in enumerate(entries) if route == current_route),
            -1 if forward else 0,
        )
        delta = 1 if forward else -1
        target_index = (current_index + delta) % len(entries)
        nav, row, route = entries[target_index]
        move_focus = self.shell_nav.hasFocus() or self.shell_nav_footer.hasFocus()
        nav.setCurrentRow(row)
        if move_focus and self._current_shell_route() == route:
            nav.setFocus(Qt.FocusReason.OtherFocusReason)

    def _ensure_focused_widget_visible(self, _old, new) -> None:
        """Scroll the enclosing scroll area so the focused control stays visible.

        Qt's arrow-key focus navigation between buttons inside a scroll area can
        move focus to a control scrolled out of the viewport; the focus frame
        then disappears from the user's view. Scrolling the ancestor scroll area
        keeps the frame visible while preserving the standard navigation (#299).
        """
        if new is None:
            return
        parent = new.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea) and parent.widget() is not None:
                parent.ensureWidgetVisible(new)
                return
            parent = parent.parentWidget()

    def _sync_work_mode_hint_height(self) -> None:
        if self._shutdown_requested:
            return
        label = self.work_mode_hint_label
        width = label.width()
        if width <= 0:
            frame = getattr(self, "_mode_frame", None)
            if frame is not None:
                margins = frame.layout().contentsMargins()
                width = frame.width() - margins.left() - margins.right()
        if width <= 0:
            width = 320

        metrics = label.fontMetrics()
        max_height = metrics.lineSpacing() * 2
        for text in work_mode_hint_texts():
            rect = metrics.boundingRect(
                0,
                0,
                width,
                0,
                Qt.TextFlag.TextWordWrap.value,
                text,
            )
            max_height = max(max_height, rect.height())
        label.setMinimumHeight(max_height + 4)

    def resizeEvent(self, event: QEvent) -> None:
        super().resizeEvent(event)
        if (
            getattr(self, "_sidebar_user_override", None) is None
            and hasattr(self, "app_sidebar")
            and self.width() > 0
        ):
            should_compact = self.width() < _SIDEBAR_AUTO_COMPACT_BREAKPOINT
            if should_compact != self._sidebar_compact:
                self._set_sidebar_compact(should_compact, user_initiated=False)
        self._layout_sync_timer.start()

    def _sync_layout_sizes(self) -> None:
        for section in (getattr(self, "_translation_target_sections", {}) or {}).values():
            if section.isVisible():
                for label in (section.hint_label, section.readiness_label, section.preprocessing_label):
                    label.setMinimumHeight(max(0, label.heightForWidth(label.width())))
        coordinator = getattr(self, "_workbench_coordinator", None)
        if coordinator is not None:
            coordinator.resize(workbench_nav_for_work_mode(self._current_work_mode()))
        self._reflow_button_bars()
        if not hasattr(self, "doctor_message_label") or not hasattr(self, "workbench_status_tabs"):
            return

        width = self.workbench_status_tabs.width()
        workflow_scroll = getattr(self, "workflow_scroll", None)
        if workflow_scroll is not None:
            workflow_viewport = workflow_scroll.viewport()
            if workflow_viewport is not None and workflow_viewport.width() > 0:
                width = workflow_viewport.width()
        if width <= 0:
            width = 400
        label_width = max(100, width - 24)
        changed = False

        def sync_label(label: QLabel) -> None:
            nonlocal changed
            if not label or not label.text() or not label.isVisible():
                target_height = 0
            else:
                metrics = label.fontMetrics()
                rect = metrics.boundingRect(
                    0,
                    0,
                    label_width,
                    9999,
                    Qt.TextFlag.TextWordWrap.value,
                    label.text(),
                )
                target_height = rect.height() + 4
            if label and label.minimumHeight() != target_height:
                label.setMinimumHeight(target_height)
                changed = True

        # The project check pane is scrollable, so Qt can size those labels
        # lazily inside the scroll area. Measuring long doctor output here is
        # synchronous on the GUI thread and makes checks/tab switches feel slow.
        sync_label(self.workflow_message_label)
        sync_label(self.workflow_facts_label)

        if hasattr(self, "split_status_table") and self.split_status_table.isVisible():
            self._sync_split_status_table_columns()

        if changed:
            current = self.workbench_status_tabs.currentWidget()
            if current is not None and current.layout() is not None:
                current.layout().invalidate()
            if workflow_scroll is not None and workflow_scroll.widget() is not None:
                workflow_content_layout = workflow_scroll.widget().layout()
                if workflow_content_layout is not None:
                    workflow_content_layout.invalidate()
                workflow_scroll.widget().updateGeometry()
            self.workbench_status_tabs.updateGeometry()

    def _build_app_sidebar(self) -> QFrame:
        """Build the persistent product and primary-navigation rail."""
        sidebar = QFrame()
        sidebar.setObjectName("app_sidebar")
        sidebar.setFixedWidth(_SIDEBAR_EXPANDED_WIDTH)
        self.app_sidebar = sidebar

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(8, 12, 8, 12)
        layout.setSpacing(8)
        self._app_sidebar_layout = layout

        self.sidebar_collapse_btn = QPushButton("")
        self.sidebar_collapse_btn.setObjectName("sidebar_collapse_btn")
        self.sidebar_collapse_btn.setFixedSize(40, 32)
        self.sidebar_collapse_btn.clicked.connect(self._toggle_sidebar_compact)
        self.sidebar_collapse_btn.installEventFilter(self)
        self._enter_activate_buttons.add(self.sidebar_collapse_btn)
        layout.addWidget(self.sidebar_collapse_btn, 0, Qt.AlignmentFlag.AlignLeft)

        brand = QWidget()
        brand.setFixedHeight(40)
        brand_row = QHBoxLayout(brand)
        brand_row.setContentsMargins(4, 4, 0, 4)
        brand_row.setSpacing(8)
        brand_row.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._sidebar_brand_layout = brand_row
        self.sidebar_brand_icon = QLabel()
        self.sidebar_brand_icon.setObjectName("sidebar_brand_icon")
        self.sidebar_brand_icon.setFixedSize(32, 32)
        self.sidebar_brand_icon.setAccessibleName(APP_BRAND_COPY["icon_accessible_name"])
        self.sidebar_brand_icon.setPixmap(
            self.windowIcon().pixmap(QSize(32, 32), self.devicePixelRatioF())
        )
        brand_row.addWidget(
            self.sidebar_brand_icon,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
        )

        self._sidebar_brand_text = QWidget()
        self._sidebar_brand_text.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        brand_copy_layout = QVBoxLayout(self._sidebar_brand_text)
        brand_copy_layout.setContentsMargins(0, 0, 0, 0)
        brand_copy_layout.setSpacing(2)
        self.sidebar_brand_title = QLabel(APP_BRAND_COPY["name"])
        self.sidebar_brand_title.setObjectName("sidebar_brand_title")
        self.sidebar_brand_title.setWordWrap(False)
        self.sidebar_brand_title.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.sidebar_brand_subtitle = QLabel(APP_BRAND_COPY["subtitle"])
        self.sidebar_brand_subtitle.setObjectName("sidebar_brand_subtitle")
        self.sidebar_brand_subtitle.setWordWrap(False)
        self.sidebar_brand_subtitle.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        brand_copy_layout.addWidget(self.sidebar_brand_title)
        brand_copy_layout.addWidget(self.sidebar_brand_subtitle)
        brand_row.addWidget(
            self._sidebar_brand_text,
            1,
            Qt.AlignmentFlag.AlignVCenter,
        )
        layout.addWidget(brand)

        self.shell_nav = QListWidget()
        self.shell_nav.setObjectName("shell_nav")
        self.shell_nav.setAccessibleName("主导航栏")
        self.shell_nav.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.shell_nav.setFrameShape(QFrame.Shape.NoFrame)
        self.shell_nav.setSpacing(1)
        self.shell_nav.setIconSize(QSize(20, 20))
        self.shell_nav.setMouseTracking(True)
        self._shell_nav_delegate = ShellNavItemDelegate(self.shell_nav)
        self.shell_nav.setItemDelegate(self._shell_nav_delegate)
        self.shell_nav.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.shell_nav.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        # Tab focus can move the current index without selecting a route.
        self.shell_nav.itemSelectionChanged.connect(self._on_shell_nav_selection_changed)
        self.shell_nav.installEventFilter(self)
        layout.addWidget(self.shell_nav, 1)

        self._sidebar_footer_divider = QFrame()
        self._sidebar_footer_divider.setObjectName("sidebar_footer_divider")
        self._sidebar_footer_divider.setFrameShape(QFrame.Shape.HLine)
        self._sidebar_footer_divider.setFixedHeight(1)
        layout.addWidget(self._sidebar_footer_divider)

        self.shell_nav_footer = QListWidget()
        self.shell_nav_footer.setObjectName("shell_nav_footer")
        self.shell_nav_footer.setAccessibleName("系统导航栏")
        self.shell_nav_footer.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.shell_nav_footer.setFrameShape(QFrame.Shape.NoFrame)
        self.shell_nav_footer.setSpacing(1)
        self.shell_nav_footer.setIconSize(QSize(20, 20))
        self.shell_nav_footer.setMouseTracking(True)
        self._shell_nav_footer_delegate = ShellNavItemDelegate(self.shell_nav_footer)
        self.shell_nav_footer.setItemDelegate(self._shell_nav_footer_delegate)
        self.shell_nav_footer.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.shell_nav_footer.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.shell_nav_footer.setFixedHeight(44)
        self.shell_nav_footer.itemSelectionChanged.connect(self._on_shell_nav_selection_changed)
        self.shell_nav_footer.installEventFilter(self)
        layout.addWidget(self.shell_nav_footer, 0)

        self._set_sidebar_compact(
            False,
            user_initiated=False,
            force=True,
            animate=False,
        )
        return sidebar

    def _should_animate_sidebar(self) -> bool:
        """Return whether Fluent width transition should animate on this window."""
        if not self.isVisible() or self._sidebar_animation_duration_ms <= 0:
            return False
        return system_animations_enabled()

    def _stop_sidebar_animation(self) -> None:
        anim = getattr(self, "_sidebar_anim", None)
        if anim is not None:
            anim.stop()
            self._sidebar_anim = None

    def _finalize_sidebar_width(self, compact: bool) -> None:
        sidebar = getattr(self, "app_sidebar", None)
        if sidebar is not None:
            sidebar.setFixedWidth(
                _SIDEBAR_COMPACT_WIDTH if compact else _SIDEBAR_EXPANDED_WIDTH
            )
        if hasattr(self, "sidebar_brand_title"):
            self.sidebar_brand_title.setVisible(not compact)
        if hasattr(self, "sidebar_brand_subtitle"):
            self.sidebar_brand_subtitle.setVisible(not compact)
        if hasattr(self, "_sidebar_brand_text"):
            self._sidebar_brand_text.setVisible(not compact)
        nav = getattr(self, "shell_nav", None)
        if nav is not None:
            nav.viewport().update()
        footer = getattr(self, "shell_nav_footer", None)
        if footer is not None:
            footer.viewport().update()
        sync_timer = getattr(self, "_layout_sync_timer", None)
        if sync_timer is not None:
            sync_timer.start()

    def _finish_sidebar_animation(self) -> None:
        """Complete any in-flight sidebar transition immediately (used in tests)."""
        if getattr(self, "_sidebar_anim", None) is not None:
            self._stop_sidebar_animation()
            self._finalize_sidebar_width(self._sidebar_compact)

    def _stop_page_transition(self) -> None:
        self._pending_config_tab_entrance_replay = False
        controller = getattr(self, "_page_transition", None)
        if controller is not None:
            controller.stop()

    def _finish_page_transition(self) -> None:
        """Complete any in-flight page entrance transition immediately (used in tests)."""
        self._pending_config_tab_entrance_replay = False
        controller = getattr(self, "_page_transition", None)
        if controller is not None:
            controller.finish()

    def _active_settings_section_key(self) -> str | None:
        """Return the Settings page key matching the current settings_nav row."""
        nav = getattr(self, "settings_nav", None)
        row = nav.currentRow() if nav is not None else 0
        for page_key, index in getattr(self, "_settings_nav_rows", {}).items():
            if index == row:
                return page_key
        return None

    def _page_transition_target_for_route(
        self,
        previous_route: str,
        route: str,
    ) -> QWidget | None:
        def _route_tab_kind(target_route: str) -> str:
            if target_route == _SHELL_ROUTE_SETTINGS:
                return "settings"
            if target_route == _SHELL_ROUTE_DIAGNOSTICS:
                return "diagnostics"
            if target_route == _SHELL_ROUTE_QUEUE:
                return "queue"
            return "workbench"

        if _route_tab_kind(previous_route) != _route_tab_kind(route):
            tab_widget = getattr(self, "tab_widget", None)
            return tab_widget.currentWidget() if tab_widget is not None else None
        if (
            route == _SHELL_ROUTE_PROJECT_PREPARE
            or previous_route == _SHELL_ROUTE_PROJECT_PREPARE
        ):
            return getattr(self, "workbench_primary", None)
        return (
            getattr(self, "workbench_body", None)
            or getattr(self, "workbench_stack", None)
        )

    def _animate_shell_route_entrance(
        self,
        previous_route: str,
        route: str,
        *,
        animate: bool | None = None,
    ) -> bool:
        self._pending_config_tab_entrance_replay = False
        controller = getattr(self, "_page_transition", None)
        if controller is None:
            return False
        target = self._page_transition_target_for_route(previous_route, route)
        started = bool(controller.play(target, host=self, animate=animate))
        if started and target is getattr(self, "_config_tab", None):
            active_key = self._active_settings_section_key()
            if (
                active_key is not None
                and active_key not in getattr(self, "_settings_pages_built", set())
            ):
                self._pending_config_tab_entrance_replay = True
        return started

    def _animate_settings_section_entrance(
        self,
        *,
        animate: bool | None = None,
    ) -> bool:
        if self._defer_shell_route_transition:
            return False
        controller = getattr(self, "_page_transition", None)
        stack = getattr(self, "settings_stack", None)
        if controller is None or stack is None or not self._is_config_tab_active():
            return False
        if controller.is_running and controller.active_target is getattr(
            self, "_config_tab", None
        ):
            return False
        return bool(controller.play(stack, host=self, animate=animate))

    def _animate_subpage_entrance(
        self,
        target: QWidget | None,
        *,
        outer_targets: tuple[QWidget | None, ...] = (),
        animate: bool | None = None,
    ) -> bool:
        """Animate an inner page switch unless an enclosing route transition is active."""
        if self._defer_shell_route_transition:
            return False
        controller = getattr(self, "_page_transition", None)
        if controller is None or target is None:
            return False
        if controller.is_running and controller.active_target is not None:
            for outer in outer_targets:
                if outer is not None and controller.active_target is outer:
                    return False
        return bool(controller.play(target, host=self, animate=animate))

    def _set_sidebar_compact(
        self,
        compact: bool,
        *,
        user_initiated: bool = False,
        force: bool = False,
        animate: bool | None = None,
    ) -> None:
        """Toggle between the 224px expanded rail and 56px compact icon rail."""
        if user_initiated:
            self._sidebar_user_override = compact
        if not force and self._sidebar_compact == compact:
            return
        self._stop_sidebar_animation()
        self._sidebar_compact = compact

        delegate = getattr(self, "_shell_nav_delegate", None)
        if delegate is not None:
            delegate.set_compact(compact)
        footer_delegate = getattr(self, "_shell_nav_footer_delegate", None)
        if footer_delegate is not None:
            footer_delegate.set_compact(compact)

        collapse_btn = getattr(self, "sidebar_collapse_btn", None)
        if collapse_btn is not None:
            collapse_btn.setToolTip(
                "展开侧边栏 (Ctrl+B)" if compact else "收起侧边栏 (Ctrl+B)"
            )
            collapse_btn.setAccessibleName(
                "展开侧边栏" if compact else "收起侧边栏"
            )

        use_animation = (
            bool(user_initiated and not force and self._should_animate_sidebar())
            if animate is None
            else bool(animate)
        )
        sidebar = getattr(self, "app_sidebar", None)
        target_width = _SIDEBAR_COMPACT_WIDTH if compact else _SIDEBAR_EXPANDED_WIDTH
        start_width = sidebar.width() if sidebar is not None else 0
        if start_width <= 0:
            start_width = (
                _SIDEBAR_EXPANDED_WIDTH if compact else _SIDEBAR_COMPACT_WIDTH
            )

        if use_animation and sidebar is not None and start_width != target_width:
            if not compact:
                if hasattr(self, "_sidebar_brand_text"):
                    self._sidebar_brand_text.setVisible(True)
                if hasattr(self, "sidebar_brand_title"):
                    self.sidebar_brand_title.setVisible(True)
                if hasattr(self, "sidebar_brand_subtitle"):
                    self.sidebar_brand_subtitle.setVisible(True)

            anim = QVariantAnimation(self)
            anim.setDuration(self._sidebar_animation_duration_ms)
            anim.setStartValue(start_width)
            anim.setEndValue(target_width)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)

            def _on_step(value: object) -> None:
                sidebar.setFixedWidth(int(value))
                nav = getattr(self, "shell_nav", None)
                if nav is not None:
                    nav.viewport().update()
                footer = getattr(self, "shell_nav_footer", None)
                if footer is not None:
                    footer.viewport().update()

            def _on_finished() -> None:
                if getattr(self, "_sidebar_anim", None) is anim:
                    self._sidebar_anim = None
                self._finalize_sidebar_width(compact)

            anim.valueChanged.connect(_on_step)
            anim.finished.connect(_on_finished)
            self._sidebar_anim = anim
            anim.start()
            return

        self._finalize_sidebar_width(compact)

    def _toggle_sidebar_compact(self) -> None:
        self._set_sidebar_compact(not self._sidebar_compact, user_initiated=True)

    def _build_page_header(self) -> QFrame:
        """Build the shared page-level header used by every shell destination."""
        header = QFrame()
        header.setObjectName("page_header")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(24, 12, 24, 12)
        layout.setSpacing(16)

        copy = QVBoxLayout()
        copy.setContentsMargins(0, 0, 0, 0)
        copy.setSpacing(4)
        self.shell_breadcrumb_bar = BreadcrumbBar()
        self.shell_breadcrumb_bar.set_items([("工作流", None), ("批量翻译", None)])
        self.shell_breadcrumb_bar.item_clicked.connect(self._on_breadcrumb_clicked)
        self.shell_breadcrumb_label = self.shell_breadcrumb_bar.current_label
        self.shell_page_title = QLabel("批量翻译")
        self.shell_page_title.setObjectName("shell_page_title")
        self.shell_page_subtitle = QLabel(
            "配置批量任务、跟踪进度，并在检查通过后安全写回。"
        )
        self.shell_page_subtitle.setObjectName("shell_page_subtitle")
        self.shell_page_subtitle.setWordWrap(True)
        copy.addWidget(self.shell_breadcrumb_bar)
        copy.addWidget(self.shell_page_title)
        copy.addWidget(self.shell_page_subtitle)
        layout.addLayout(copy, 1)

        self.header_task_status_label = QLabel("待命")
        self.header_task_status_label.setObjectName("header_task_status_label")
        self.header_task_status_label.setProperty("status", "idle")
        layout.addWidget(
            self.header_task_status_label,
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )

        self.header_queue_btn = QPushButton("任务中心")
        self.header_queue_btn.setObjectName("header_queue_btn")
        self.header_queue_btn.setCheckable(True)
        self.header_queue_btn.clicked.connect(self._on_header_queue_clicked)
        self.header_queue_btn.installEventFilter(self)
        self._enter_activate_buttons.add(self.header_queue_btn)
        layout.addWidget(
            self.header_queue_btn,
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )

        self.header_log_btn = QPushButton("运行日志")
        self.header_log_btn.setObjectName("header_log_btn")
        self.header_log_btn.setCheckable(True)
        self.header_log_btn.clicked.connect(self._on_header_log_clicked)
        self.header_log_btn.installEventFilter(self)
        self._enter_activate_buttons.add(self.header_log_btn)
        layout.addWidget(
            self.header_log_btn,
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        return header

    def _build_queue_tab(self) -> None:
        """Build the lazy-loading background queue Task Center tab (zero cold-start I/O)."""
        from gui_qt.user_copy import QUEUE_TASK_CENTER_COPY
        from gui_qt.widgets.queue_task_center import QueueTaskCenterPanel

        tab = QWidget()
        tab.setObjectName("queue_tab")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._queue_task_center = QueueTaskCenterPanel(
            tab,
            on_new_from_projects=self._open_projects_list_from_queue,
        )
        layout.addWidget(self._queue_task_center, 1)
        self._queue_tab = tab
        self.tab_widget.addTab(tab, QUEUE_TASK_CENTER_COPY["title"])

    def _on_header_queue_clicked(self) -> None:
        self._activate_shell_route(_SHELL_ROUTE_QUEUE)

    def _open_queue_task_center(self, job_id: str = "") -> None:
        self._activate_shell_route(_SHELL_ROUTE_QUEUE)
        panel = getattr(self, "_queue_task_center", None)
        if panel is not None:
            if job_id:
                panel.select_job(job_id)
            else:
                panel.activate_section()

    def _open_projects_list_from_queue(self) -> None:
        self._activate_shell_route(_SHELL_ROUTE_SETTINGS)
        self._focus_settings_section("workspace")

    def _on_header_log_clicked(self) -> None:
        """Open diagnostics without giving an empty log the page's height."""
        if self._diagnostics_tab is not None:
            self.tab_widget.setCurrentWidget(self._diagnostics_tab)
        if self._diagnostics_log_has_content() or self._task_running:
            self._expand_diagnostics_log(switch_tab=False)
        # When diagnostics is already current, QTabWidget emits no change signal;
        # mirror the semantic route explicitly so a checkable button cannot drift.
        self._sync_shell_nav_selection()

    def _add_shell_section(self, label: str) -> None:
        item = QListWidgetItem(label)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        self.shell_nav.addItem(item)
        self._shell_section_items.append(item)

    def _add_shell_route(
        self,
        route: str,
        label: str,
    ) -> None:
        item = QListWidgetItem(label)
        item.setData(Qt.ItemDataRole.UserRole, route)
        item.setToolTip(label)
        self.shell_nav.addItem(item)
        self._shell_nav_rows[route] = self.shell_nav.row(item)

    def _add_shell_footer_route(
        self,
        route: str,
        label: str,
    ) -> None:
        item = QListWidgetItem(label)
        item.setData(Qt.ItemDataRole.UserRole, route)
        item.setToolTip(label)
        self.shell_nav_footer.addItem(item)
        self._shell_footer_rows[route] = self.shell_nav_footer.row(item)

    def _all_shell_nav_routes(self) -> list[tuple[QListWidget, int, str]]:
        entries: list[tuple[QListWidget, int, str]] = []
        nav = getattr(self, "shell_nav", None)
        if nav is not None:
            for route, row in self._shell_nav_rows.items():
                entries.append((nav, row, route))
        footer = getattr(self, "shell_nav_footer", None)
        if footer is not None:
            for route, row in self._shell_footer_rows.items():
                entries.append((footer, row, route))
        return entries

    def _shell_route_item(self, route: str) -> QListWidgetItem | None:
        row = self._shell_nav_rows.get(route)
        if row is not None and getattr(self, "shell_nav", None) is not None:
            return self.shell_nav.item(row)
        footer_row = self._shell_footer_rows.get(route)
        if footer_row is not None and getattr(self, "shell_nav_footer", None) is not None:
            return self.shell_nav_footer.item(footer_row)
        return None

    def _select_shell_nav_route(self, route: str) -> None:
        row = self._shell_nav_rows.get(route)
        if row is not None and getattr(self, "shell_nav", None) is not None:
            self.shell_nav.setCurrentRow(row)
            return
        footer_row = self._shell_footer_rows.get(route)
        if footer_row is not None and getattr(self, "shell_nav_footer", None) is not None:
            self.shell_nav_footer.setCurrentRow(footer_row)

    def _populate_shell_nav(self) -> None:
        """Populate the NavigationView rail with Settings pinned in PaneFooter."""
        self.shell_nav.clear()
        self.shell_nav_footer.clear()
        self._shell_nav_rows = {}
        self._shell_footer_rows = {}
        self._shell_section_items = []

        self._add_shell_section("工作流")
        self._add_shell_route(
            _SHELL_ROUTE_PROJECT_PREPARE,
            "项目与环境",
        )
        self._add_shell_route(
            f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.TRANSLATION.value}",
            workbench_nav_spec(WorkbenchNavItem.TRANSLATION).label,
        )

        self._add_shell_section("翻译资产")
        self._add_shell_route(
            f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.KEYWORDS.value}",
            "关键词 / 术语",
        )
        self._add_shell_route(
            f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.REVISION.value}",
            workbench_nav_spec(WorkbenchNavItem.REVISION).label,
        )
        self._add_shell_route(
            f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.CONTEXT.value}",
            workbench_nav_spec(WorkbenchNavItem.CONTEXT).label,
        )

        self._add_shell_footer_route(
            _SHELL_ROUTE_SETTINGS,
            "设置",
        )
        self._set_shell_nav_task_lock(False)

    def _on_shell_nav_selection_changed(self) -> None:
        nav = self.sender()
        if self._shell_nav_dispatching or not isinstance(nav, QListWidget):
            return
        selected = nav.selectedItems()
        if selected:
            route = selected[0].data(Qt.ItemDataRole.UserRole)
            if route:
                self._activate_shell_route(str(route))

    def _set_shell_special_route(self, route: str | None) -> None:
        """Isolate a special status-page tab from the active task session."""
        previous = getattr(self, "_shell_special_route", None)
        tabs = getattr(self, "workbench_status_tabs", None)

        if route is not None:
            if previous is None and tabs is not None:
                self._shell_task_status_index = self._current_batch_stage_index()
            self._shell_special_route = route
            return

        self._shell_special_route = None
        if previous is None:
            return

        # Reveal the task-owned tabs before restoring their saved index; Qt will
        # not reliably select a tab while it is still hidden by the project route.
        self._sync_workbench_status_surface()

        saved_index = getattr(self, "_shell_task_status_index", None)
        self._shell_task_status_index = None
        if (
            tabs is not None
            and saved_index is not None
            and 0 <= int(saved_index) < tabs.count()
        ):
            self._focus_workbench_status_tab(int(saved_index))

    def _activate_shell_route(self, route: str) -> None:
        """Navigate through existing state-aware entry points, then mirror selection."""
        if not hasattr(self, "tab_widget"):
            return

        previous_defer = self._defer_shell_route_transition
        self._defer_shell_route_transition = True
        try:
            if route.startswith(_SHELL_WORKBENCH_PREFIX):
                nav_value = route[len(_SHELL_WORKBENCH_PREFIX):]
                nav_item = WorkbenchNavItem(nav_value)
                if self._context_switching_locked():
                    if nav_item != workbench_nav_for_work_mode(self._current_work_mode()):
                        self._sync_shell_nav_selection()
                        return
                self.tab_widget.setCurrentWidget(self._workbench_tab)
                if self.tab_widget.currentWidget() is not self._workbench_tab:
                    self._sync_shell_nav_selection()
                    return
                self._set_shell_special_route(None)
                self.workbench_stack.show()
                target_mode = self._last_mode_by_nav.get(
                    nav_item,
                    default_work_mode_for_nav(nav_item),
                )
                if target_mode != self._current_work_mode():
                    # During 环境检查, restore from session snapshots only. Disk
                    # manifest reloads on the UI thread compete with doctor work and
                    # make page switches feel frozen.
                    refresh_disk = not self._is_doctor_active()
                    self._set_work_mode(
                        target_mode,
                        refresh_manifest_writeback=refresh_disk,
                    )
                else:
                    self._sync_task_selectors_from_work_mode()
            elif route == _SHELL_ROUTE_PROJECT_PREPARE:
                self.tab_widget.setCurrentWidget(self._workbench_tab)
                if self.tab_widget.currentWidget() is not self._workbench_tab:
                    self._sync_shell_nav_selection()
                    return
                self._set_shell_special_route(route)
                self.workbench_stack.hide()
                self.workbench_status_tabs.setCurrentIndex(_BATCH_STAGE_PREPARE)
            elif route == _SHELL_ROUTE_SETTINGS:
                self.tab_widget.setCurrentWidget(self._config_tab)
                if self.tab_widget.currentWidget() is not self._config_tab:
                    self._sync_shell_nav_selection()
                    return
            elif route == _SHELL_ROUTE_DIAGNOSTICS:
                self.tab_widget.setCurrentWidget(self._diagnostics_tab)
                if self.tab_widget.currentWidget() is not self._diagnostics_tab:
                    self._sync_shell_nav_selection()
                    return
            elif route == _SHELL_ROUTE_QUEUE:
                queue_tab = getattr(self, "_queue_tab", None)
                if queue_tab is None:
                    return
                self.tab_widget.setCurrentWidget(queue_tab)
                if self.tab_widget.currentWidget() is not queue_tab:
                    self._sync_shell_nav_selection()
                    return
        finally:
            self._defer_shell_route_transition = previous_defer
        self._sync_shell_nav_selection()

    def _current_shell_route(self) -> str:
        if not hasattr(self, "tab_widget"):
            return (
                f"{_SHELL_WORKBENCH_PREFIX}"
                f"{WorkbenchNavItem.TRANSLATION.value}"
            )
        current = self.tab_widget.currentWidget()
        if current is getattr(self, "_config_tab", None):
            return _SHELL_ROUTE_SETTINGS
        if current is getattr(self, "_diagnostics_tab", None):
            return _SHELL_ROUTE_DIAGNOSTICS
        if current is getattr(self, "_queue_tab", None):
            return _SHELL_ROUTE_QUEUE
        if current is getattr(self, "_workbench_tab", None):
            special = getattr(self, "_shell_special_route", None)
            if special == _SHELL_ROUTE_PROJECT_PREPARE:
                return special
            nav = workbench_nav_for_work_mode(self._current_work_mode())
            return f"{_SHELL_WORKBENCH_PREFIX}{nav.value}"
        return (
            f"{_SHELL_WORKBENCH_PREFIX}"
            f"{WorkbenchNavItem.TRANSLATION.value}"
        )

    def _sync_shell_nav_selection(self) -> None:
        nav = getattr(self, "shell_nav", None)
        if nav is None:
            return
        footer = getattr(self, "shell_nav_footer", None)
        route = self._current_shell_route()
        # Selection signals fire after the list has already moved its current row.
        prev_row = self._shell_nav_rows.get(getattr(self, "_indicator_route", None), -1)
        self._indicator_route = route
        prev_item = nav.item(prev_row) if prev_row >= 0 else None
        prev_rect = nav.visualItemRect(prev_item) if prev_item is not None else QRect()
        self._shell_nav_dispatching = True
        blocked = nav.blockSignals(True)
        footer_blocked = footer.blockSignals(True) if footer is not None else False
        try:
            row = self._shell_nav_rows.get(route)
            footer_row = self._shell_footer_rows.get(route)
            if row is None:
                nav.setCurrentRow(-1)
                nav.clearSelection()
            else:
                nav.setCurrentRow(row)
            if footer is not None:
                if footer_row is None:
                    footer.setCurrentRow(-1)
                    footer.clearSelection()
                else:
                    footer.setCurrentRow(footer_row)
        finally:
            nav.blockSignals(blocked)
            if footer is not None:
                footer.blockSignals(footer_blocked)
            self._shell_nav_dispatching = False
        new_row = nav.currentRow()
        delegate = getattr(self, "_shell_nav_delegate", None)
        if delegate is not None and prev_row >= 0 and new_row >= 0 and prev_row != new_row:
            new_item = nav.item(new_row)
            new_rect = nav.visualItemRect(new_item) if new_item is not None else QRect()
            delegate.animate_indicator(prev_rect, new_rect, nav.viewport())
        self._update_shell_header(route)
        self.header_log_btn.setChecked(route == _SHELL_ROUTE_DIAGNOSTICS)
        queue_btn = getattr(self, "header_queue_btn", None)
        if queue_btn is not None:
            queue_btn.setChecked(route == _SHELL_ROUTE_QUEUE)
        self._sync_workbench_status_surface(route)
        if self._defer_shell_route_transition:
            return
        previous_route = getattr(self, "_last_shell_route", None)
        self._last_shell_route = route
        if previous_route is not None and previous_route != route:
            self._animate_shell_route_entrance(previous_route, route)

    def _on_breadcrumb_clicked(self, target: str) -> None:
        """Navigate when a clickable parent breadcrumb segment is pressed."""
        if target == _SHELL_ROUTE_SETTINGS and self._current_shell_route() == _SHELL_ROUTE_SETTINGS:
            nav = getattr(self, "settings_nav", None)
            if nav is not None and nav.count() > 0:
                for row in range(nav.count()):
                    item = nav.item(row)
                    if item is not None and not item.isHidden():
                        nav.setCurrentRow(row)
                        return
            return
        self._activate_shell_route(target)

    def _update_shell_header(self, route: str) -> None:
        keywords_route = f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.KEYWORDS.value}"
        descriptions = {
            _SHELL_ROUTE_PROJECT_PREPARE: (
                [("工作流", None), ("项目与环境", None)],
                "项目与环境",
                "选择项目、检查环境并准备翻译所需材料。",
            ),
            f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.TRANSLATION.value}": (
                [("工作流", _SHELL_ROUTE_PROJECT_PREPARE), ("翻译", None)],
                "翻译",
                "先选择主模型与执行方式，再运行；检查通过后安全写回。",
            ),
            keywords_route: (
                [("翻译资产", None), ("关键词与术语", None)],
                "关键词 / 术语",
                "提取术语与剧情候选，人工审核后合并到项目术语表。",
            ),
            f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.REVISION.value}": (
                [("翻译资产", keywords_route), ("订正", None)],
                "订正",
                "生成、检查并安全写回译文订正结果。",
            ),
            f"{_SHELL_WORKBENCH_PREFIX}{WorkbenchNavItem.CONTEXT.value}": (
                [("翻译资产", keywords_route), ("上下文库", None)],
                "上下文库",
                "管理记忆库、原文索引与项目分析，为翻译任务提供上下文。",
            ),
            _SHELL_ROUTE_SETTINGS: (
                [("系统", None), ("设置", None)],
                "设置",
                "管理项目列表、当前项目参数、模型、上下文、外观与高级参数。",
            ),
            _SHELL_ROUTE_DIAGNOSTICS: (
                [("系统", None), ("运行日志", None)],
                "诊断与运行日志",
                "查看任务上下文、命令参考、任务记录和原始输出。",
            ),
            _SHELL_ROUTE_QUEUE: (
                [("系统", None), ("任务中心", None)],
                "任务中心",
                "管理多项目 Ren'Py 后台队列任务，查看逐项阶段、日志、费用与检查结论（无写回入口）。",
            ),
        }
        items, title, subtitle = descriptions.get(
            route,
            descriptions[
                f"{_SHELL_WORKBENCH_PREFIX}"
                f"{WorkbenchNavItem.TRANSLATION.value}"
            ],
        )
        if route == _SHELL_ROUTE_SETTINGS and hasattr(self, "settings_nav"):
            current = self.settings_nav.currentItem()
            if current is not None:
                items = [("系统", None), ("设置", _SHELL_ROUTE_SETTINGS), (current.text(), None)]
        self.shell_breadcrumb_bar.set_items(items)
        self.shell_page_title.setText(title)
        self.shell_page_subtitle.setText(subtitle)
        self._refresh_shell_status()

    def _is_doctor_active(self) -> bool:
        """True while an environment check owns the global task slot."""
        return self._task_state().is_doctor_active

    def _context_switching_locked(self) -> bool:
        """Whether a running job should freeze workbench context switches.

        Environment check (doctor) is a read-only prep diagnostic: keep shell
        navigation free so users can browse other pages while it finishes.
        """
        return self._task_state().context_switching_locked

    def _task_page_running_chrome(self) -> bool:
        """Whether task pages should show page-owned stop / running chrome.

        Doctor is a project-prep job. Translation and asset pages must not look
        like they own it (which previously enabled mismatched stop buttons).
        """
        return self._task_state().page_running_chrome

    def _is_bootstrap_work_active(self) -> bool:
        """True while 准备工作目录 owns the global task slot."""
        return self._task_state().is_bootstrap_work_active

    def _is_generate_template_active(self) -> bool:
        return self._task_state().is_generate_template_active

    def _task_stop_button_label(self) -> str:
        """Contextual stop label for page-local and legacy kill controls."""
        return self._command_dispatcher().stop_label(
            self._active_command
        )

    def _sync_doctor_prep_button_chrome(self) -> None:
        """Project-bar doctor control: run check / cancel doctor or template gen."""
        if not hasattr(self, "doctor_btn"):
            return
        task_state = self._task_state()
        # generate-template results land in the doctor summary surface; reuse the
        # project-bar control so cancel stays visible when status is focused there.
        if task_state.is_generate_template_active:
            self.doctor_btn.setText("停止生成")
            self.doctor_btn.setObjectName("doctor_stop_btn")
            self.doctor_btn.setEnabled(task_state.can_doctor)
            self.doctor_btn.setToolTip("停止生成翻译模板 (Ctrl+K)")
            self._repolish_widget(self.doctor_btn)
            self._apply_doctor_prep_button_icon(stopping=True)
            return
        if task_state.is_doctor_active:
            self.doctor_btn.setText("停止检查")
            self.doctor_btn.setObjectName("doctor_stop_btn")
            self.doctor_btn.setEnabled(task_state.can_doctor)
            self.doctor_btn.setToolTip("停止环境检查 (Ctrl+K)")
            self._repolish_widget(self.doctor_btn)
            self._apply_doctor_prep_button_icon(stopping=True)
            return
        self.doctor_btn.setText("环境检查")
        self.doctor_btn.setObjectName("secondary_btn")
        self.doctor_btn.setEnabled(task_state.can_doctor)
        self.doctor_btn.setToolTip("环境检查 (Ctrl+D)")
        self._repolish_widget(self.doctor_btn)
        self._apply_doctor_prep_button_icon(stopping=False)

    def _apply_doctor_prep_button_icon(self, *, stopping: bool) -> None:
        """Use the red stop icon while cancelling 环境检查; stethoscope otherwise."""
        if not hasattr(self, "doctor_btn") or not hasattr(self, "_resources_dir"):
            return
        set_fluent_button_icon(
            self.doctor_btn,
            self._resources_dir,
            "player-stop" if stopping else "stethoscope",
            dark=self._effective_theme_is_dark(),
            role="danger" if stopping else "default",
        )

    def _sync_bootstrap_prep_button_chrome(self) -> None:
        """Project-bar bootstrap control: prepare work dir, or cancel while active.

        Legacy kill_btn lives on a hidden action panel; without this chrome the
        user has no visible cancel on 项目与环境 during 准备工作目录.
        """
        if not hasattr(self, "bootstrap_work_btn"):
            return
        task_state = self._task_state()
        if task_state.is_bootstrap_work_active:
            self.bootstrap_work_btn.setText("停止准备")
            self.bootstrap_work_btn.setObjectName("bootstrap_stop_btn")
            self.bootstrap_work_btn.setEnabled(
                task_state.can_bootstrap_work(
                    engine_allows_prepare=True,
                    mv_setup_available=False,
                )
            )
            self.bootstrap_work_btn.setToolTip("停止准备工作目录 (Ctrl+K)")
            self._repolish_widget(self.bootstrap_work_btn)
            self._apply_bootstrap_prep_button_icon(stopping=True)
            return
        mv_setup_available = self._mv_project_setup_available()
        engine_allows_prepare = (
            True if mv_setup_available else self._engine_allows_renpy_prepare()
        )
        self.bootstrap_work_btn.setText("准备工作目录")
        self.bootstrap_work_btn.setObjectName("secondary_btn")
        self.bootstrap_work_btn.setEnabled(
            task_state.can_bootstrap_work(
                engine_allows_prepare=engine_allows_prepare,
                mv_setup_available=mv_setup_available,
            )
        )
        self.bootstrap_work_btn.setToolTip(
            "从 original/game 复制到 work/game（若已存在则按 CLI 规则跳过或更新）。"
        )
        if mv_setup_available:
            from gui_qt.user_copy import MV_PROJECT_COPY
            self.bootstrap_work_btn.setText(MV_PROJECT_COPY['setup_title'])
            self.bootstrap_work_btn.setToolTip(MV_PROJECT_COPY['setup_tip'])
        elif not engine_allows_prepare:
            from gui_qt.user_copy import MV_PROJECT_COPY
            self.bootstrap_work_btn.setToolTip(MV_PROJECT_COPY['prepare_unsupported'])
        self._repolish_widget(self.bootstrap_work_btn)
        self._apply_bootstrap_prep_button_icon(stopping=False)

    def _apply_bootstrap_prep_button_icon(self, *, stopping: bool) -> None:
        if not hasattr(self, "bootstrap_work_btn") or not hasattr(self, "_resources_dir"):
            return
        set_fluent_button_icon(
            self.bootstrap_work_btn,
            self._resources_dir,
            "player-stop" if stopping else "folder-cog",
            dark=self._effective_theme_is_dark(),
            role="danger" if stopping else "default",
        )

    def _set_shell_nav_task_lock(self, running: bool) -> None:
        nav = getattr(self, "shell_nav", None)
        if nav is None:
            return
        lock_task_routes = running and self._context_switching_locked()
        active_task_route = (
            f"{_SHELL_WORKBENCH_PREFIX}"
            f"{workbench_nav_for_work_mode(self._current_work_mode()).value}"
        )
        for nav_widget, row, route in self._all_shell_nav_routes():
            item = nav_widget.item(row)
            if item is None:
                continue
            enabled = True
            if lock_task_routes and route in _SHELL_TASK_ROUTES:
                enabled = route == active_task_route
            flags = Qt.ItemFlag.ItemIsSelectable
            if enabled:
                flags |= Qt.ItemFlag.ItemIsEnabled
            item.setFlags(flags)

    def _work_mode_has_writeback_surface(self, mode: WorkMode | None = None) -> bool:
        """Return whether the active workflow owns a meaningful writeback page."""
        resolved = mode or self._current_work_mode()
        spec = work_mode_spec(resolved)
        return bool(
            spec.supports_translation_writeback
            or self._uses_revision_writeback(spec.mode)
            or spec.mode
            in {WorkMode.KEYWORD_EXTRACTION, WorkMode.SYNC_KEYWORD_EXTRACTION}
        )

    def _workflow_status_page(self):
        """Return the page that owns progress status for the current route.

        Batch translation keeps the shared status card; every other real task
        page owns its workflow / result chrome itself (#298).
        """
        pages = getattr(self, "_workbench_stack_pages", None)
        if not pages:
            return None
        nav = workbench_nav_for_work_mode(self._current_work_mode())
        if self._current_work_mode() == WorkMode.BATCH_TRANSLATION:
            return None
        return pages.get(nav)

    def _batch_has_result_state(self, status: str) -> bool:
        """Return whether batch owns a terminal or archived result."""
        return task_status_has_result(status) or (
            self._completed_manifest_snapshot is not None
        )

    def _batch_status_surface_needed(self) -> bool:
        """Show the shared batch card only for active or persisted task state."""
        page = getattr(self, "batch_translation_page", None)
        if page is not None and page.is_showing_empty_state():
            return False
        if self._task_state().running:
            return True
        badge = getattr(self, "workflow_status_label", None)
        status = str(badge.property("status") or "") if badge is not None else ""
        if (
            self._workflow is not None
            or bool(getattr(self, "_writeback_manifest_path", ""))
            or self._viewing_completed_manifest
            or self._batch_has_result_state(status)
        ):
            return True
        return status not in {"", "idle"}

    def _sync_workbench_status_surface(
        self,
        route: str | None = None,
        *,
        refresh_readiness: bool = True,
    ) -> None:
        """Compose project prep or workflow-owned status pages for the route."""
        card = getattr(self, "workbench_status_card", None)
        tabs = getattr(self, "workbench_status_tabs", None)
        if card is None or tabs is None:
            return

        current_route = route or self._current_shell_route()
        on_workbench = (
            current_route == _SHELL_ROUTE_PROJECT_PREPARE
            or current_route.startswith(_SHELL_WORKBENCH_PREFIX)
        )
        # Keep the hidden workbench intact while visiting settings/logs. Hiding
        # its tabs switches Qt's current tab and triggers manifest reads through
        # currentChanged, then repeats that work when the workbench is restored.
        if not on_workbench:
            return
        project_route = current_route == _SHELL_ROUTE_PROJECT_PREPARE
        batch_route = (
            current_route.startswith(_SHELL_WORKBENCH_PREFIX)
            and self._current_work_mode() == WorkMode.BATCH_TRANSLATION
        )
        # Only the batch workflow keeps the shared progress/writeback card;
        # every other task page owns its own status chrome (#298).
        writeback_visible = batch_route and self._work_mode_has_writeback_surface()
        batch_status_visible = batch_route and self._batch_status_surface_needed()

        project_bar = getattr(self, "global_project_bar", None)
        if project_bar is not None:
            # Task pages keep compact project identity; full prep actions stay
            # on the 项目与环境 route (#298).
            project_bar.setVisible(on_workbench)
            self._set_project_bar_compact(not project_route)
        tabs.setTabVisible(_BATCH_STAGE_PREPARE, project_route)
        tabs.setTabVisible(_BATCH_STAGE_EXECUTE, batch_route)
        tabs.setTabVisible(_BATCH_STAGE_RESULT, writeback_visible)

        target_index = tabs.currentIndex()
        if project_route:
            target_index = _BATCH_STAGE_PREPARE
        elif target_index == _BATCH_STAGE_PREPARE or (
            target_index == _BATCH_STAGE_RESULT and not writeback_visible
        ):
            target_index = _BATCH_STAGE_EXECUTE
        if tabs.currentIndex() != target_index:
            blocked = tabs.blockSignals(True)
            tabs.setCurrentIndex(target_index)
            tabs.blockSignals(blocked)
            self._sync_workbench_status_chrome(
                stage_index=target_index,
                refresh_readiness=refresh_readiness,
            )

        card.setVisible(project_route or batch_status_visible)
        tabs.setVisible(project_route or batch_status_visible)
        card.updateGeometry()
        body = getattr(self, "workbench_body", None)
        if body is not None and body.layout() is not None:
            body.layout().invalidate()
            body.layout().activate()
        primary = getattr(self, "workbench_primary", None)
        if primary is not None and primary.layout() is not None:
            primary.layout().invalidate()
            primary.layout().activate()
        self._layout_sync_timer.start()

    def _setup_shell_status_bar(self) -> None:
        status_bar = self.statusBar()
        status_bar.setObjectName("app_status_bar")
        self.safety_status_label = QLabel()
        self.safety_status_label.setObjectName("safety_status_badge")
        status_bar.addPermanentWidget(self.safety_status_label)
        status_bar.setSizeGripEnabled(False)
        status_bar.hide()
        # Keep progress and command results visible only while a message is active.
        status_bar.messageChanged.connect(lambda message: status_bar.setVisible(bool(message)))
        self._refresh_shell_status()

    @staticmethod
    def _repolish_widget(widget: QWidget) -> None:
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)
        widget.update()

    def _refresh_shell_status(self) -> None:
        running = self._task_running
        header_status = getattr(self, "header_task_status_label", None)
        if header_status is not None:
            if not running:
                status_text = "待命"
            else:
                status_text = self._command_dispatcher().shell_status(
                    self._active_command
                )
            header_status.setText(status_text)
            header_status.setProperty("status", "running" if running else "idle")
            self._repolish_widget(header_status)

        badge = getattr(self, "safety_status_label", None)
        if badge is None:
            return
        summary = self._current_writeback_summary()
        status = summary.status
        if status == "safe":
            if summary.can_apply:
                kind, text = "safe", SHELL_WRITEBACK_STATUS_COPY["safe"]
            else:
                kind, text = "safe", SHELL_WRITEBACK_STATUS_COPY["no_apply"]
        elif status == "applied":
            kind, text = "safe", SHELL_WRITEBACK_STATUS_COPY["applied"]
        elif status == "running":
            kind, text = "running", SHELL_WRITEBACK_STATUS_COPY["running"]
        elif status in {"warn", "stale"}:
            kind, text = "warning", SHELL_WRITEBACK_STATUS_COPY["warning"]
        elif status in {"block", "failed", "unknown"}:
            kind, text = "danger", SHELL_WRITEBACK_STATUS_COPY["blocked"]
        else:
            kind, text = "idle", SHELL_WRITEBACK_STATUS_COPY["idle"]
        badge.setText(text)
        badge.setProperty("status", kind)
        self._repolish_widget(badge)

    def _build_global_project_bar(self) -> QFrame:
        """Always-visible project path + switch entries (GUI IA P0b / #159)."""
        bar = QFrame()
        bar.setObjectName("global_project_bar")
        self.global_project_bar = bar
        bar.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Maximum,
        )
        outer = QGridLayout(bar)
        self.global_project_bar_layout = outer
        outer.setContentsMargins(12, 8, 12, 8)
        outer.setHorizontalSpacing(8)
        outer.setVerticalSpacing(6)

        title = QLabel("当前项目")
        title.setObjectName("global_project_bar_label")
        self.global_project_bar_label = title
        outer.addWidget(title, 0, 0, 1, 2)

        self.global_project_path_edit = QLineEdit("尚未选择项目")
        self.global_project_path_edit.setReadOnly(True)
        self.global_project_path_edit.setObjectName("global_project_path_edit")
        outer.addWidget(self.global_project_path_edit, 1, 0, 1, 2)
        # Keep legacy objectName for mono-font QSS / tests that still look up project_path_edit.
        self.project_path_edit = self.global_project_path_edit
        # Buttons wrap under the path on narrow windows instead of colliding.
        self.global_project_actions = FlowButtonBar(spacing=8)
        self.global_project_actions.setObjectName("global_project_actions")
        self.global_switch_project_btn = QPushButton("切换项目")
        self.global_switch_project_btn.setObjectName("secondary_btn")
        self.global_switch_project_btn.setToolTip(
            "打开设置 → 项目列表，从项目总表选择并切换当前 game_root。"
        )
        self.global_switch_project_btn.clicked.connect(self._on_global_switch_project)
        self.global_project_actions.add_widget(self.global_switch_project_btn, min_width=108)

        self.global_browse_project_btn = QPushButton("指定本地目录…")
        self.global_browse_project_btn.setObjectName("secondary_btn")
        self.global_browse_project_btn.setToolTip(
            "通过文件夹对话框指定本地路径（可与总表无关）；会立即写入 game_root。"
        )
        self.global_browse_project_btn.clicked.connect(self._on_select_project)
        self.global_project_actions.add_widget(self.global_browse_project_btn, min_width=108)
        # Alias for existing enable/disable paths that still reference select_btn.
        self.select_btn = self.global_browse_project_btn

        # Project-level prep lives with directory switch (not per-task action row).
        self.doctor_btn = QPushButton("环境检查")
        self.doctor_btn.setObjectName("secondary_btn")
        self.doctor_btn.setToolTip("环境检查 (Ctrl+D)")
        self.doctor_btn.clicked.connect(self._on_doctor_button_clicked)
        self.global_project_actions.add_widget(self.doctor_btn, min_width=108)

        self.bootstrap_work_btn = QPushButton("准备工作目录")
        self.bootstrap_work_btn.setObjectName("secondary_btn")
        self.bootstrap_work_btn.setToolTip(
            "从 original/game 复制到 work/game（若已存在则按 CLI 规则跳过或更新）。"
        )
        self.bootstrap_work_btn.clicked.connect(self._on_bootstrap_button_clicked)
        self.global_project_actions.add_widget(self.bootstrap_work_btn, min_width=108)

        self.global_project_actions.finish_setup()
        outer.addWidget(self.global_project_actions, 2, 0, 1, 2)
        outer.setColumnStretch(0, 1)
        outer.setColumnStretch(1, 0)

        return bar

    def _set_project_bar_compact(self, compact: bool) -> None:
        """Toggle a true single-row task identity strip vs full prep controls."""
        if self.global_project_bar.property("compact") == compact:
            return
        self.global_browse_project_btn.setVisible(not compact)
        self.doctor_btn.setVisible(not compact)
        self.bootstrap_work_btn.setVisible(not compact)
        layout = self.global_project_bar_layout
        widgets = (
            self.global_project_bar_label,
            self.global_project_path_edit,
            self.global_project_actions,
        )
        for widget in widgets:
            layout.removeWidget(widget)

        if compact:
            self.global_project_bar_label.setVisible(False)
            layout.setContentsMargins(12, 8, 12, 8)
            layout.setVerticalSpacing(0)
            layout.addWidget(self.global_project_path_edit, 0, 0)
            layout.addWidget(self.global_project_actions, 0, 1)
            self.global_project_actions.setSizePolicy(
                QSizePolicy.Policy.Preferred,
                QSizePolicy.Policy.Minimum,
            )
        else:
            self.global_project_bar_label.setVisible(True)
            layout.setContentsMargins(12, 8, 12, 8)
            layout.setVerticalSpacing(8)
            layout.addWidget(self.global_project_bar_label, 0, 0, 1, 2)
            layout.addWidget(self.global_project_path_edit, 1, 0, 1, 2)
            layout.addWidget(self.global_project_actions, 2, 0, 1, 2)
            self.global_project_actions.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Minimum,
            )
        self.global_project_bar.setProperty("compact", compact)
        self.global_project_actions.reflow()
        self.global_project_bar.updateGeometry()

    def _build_workbench_tab(self) -> None:
        tab = QWidget()
        tab.setObjectName("workbench_tab")
        outer = QHBoxLayout(tab)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Left fixed task navigation (GUI IA P1a / #160).
        self.workbench_nav = QListWidget()
        self.workbench_nav.setObjectName("workbench_nav")
        self.workbench_nav.setFixedWidth(148)
        self.workbench_nav.setSpacing(2)
        self.workbench_nav.setFrameShape(QFrame.Shape.NoFrame)
        for nav_item in WORKBENCH_NAV_ORDER:
            item = QListWidgetItem(workbench_nav_spec(nav_item).label)
            item.setData(Qt.ItemDataRole.UserRole, nav_item.value)
            self.workbench_nav.addItem(item)
        blocked_nav = self.workbench_nav.blockSignals(True)
        self.workbench_nav.setCurrentRow(0)
        self.workbench_nav.blockSignals(blocked_nav)
        self.workbench_nav.currentRowChanged.connect(self._on_workbench_nav_changed)
        outer.addWidget(self.workbench_nav)
        self.workbench_nav.hide()

        # Scroll the workbench body so dense chrome (stacked actions + advanced +
        # stages + writeback) never crushes buttons into each other on short windows.
        right_scroll = QScrollArea()
        self._workbench_content_scroll = right_scroll
        right_scroll.setObjectName("workbench_content_scroll")
        # Scroll areas must not take Tab focus themselves: an invisible focus
        # rect between buttons reads as a jumping focus frame (#299).
        right_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._style_themed_surface(right_scroll)
        right_scroll.viewport().setObjectName("workbench_content_viewport")
        self._style_themed_surface(right_scroll.viewport())
        right = QWidget()
        right.setObjectName("workbench_content")
        self._style_themed_surface(right)
        layout = QVBoxLayout(right)
        layout.setContentsMargins(24, 16, 24, 20)
        layout.setSpacing(12)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        right_scroll.setWidget(right)
        outer.addWidget(right_scroll, 1)
        self._keep_writeback_visible = False
        scrollbar = right_scroll.verticalScrollBar()
        scrollbar.valueChanged.connect(self._release_writeback_scroll)
        scrollbar.rangeChanged.connect(
            self._reveal_writeback_actions, Qt.ConnectionType.QueuedConnection,
        )

        # P1: context is the first real, persistent stack page. Other entries
        # remain migration placeholders until their own phase.
        self.workbench_stack = QStackedWidget()
        self.workbench_stack.setObjectName("workbench_stack")
        self.workbench_stack.setMinimumWidth(340)
        self._workbench_stack_pages: dict[WorkbenchNavItem, QWidget] = {}
        for nav_item in WORKBENCH_NAV_ORDER:
            if nav_item == WorkbenchNavItem.TRANSLATION:
                batch_page = BatchTranslationPage()
                batch_page.set_action_callbacks(
                    WorkbenchPageActions(action=self._on_batch_translation_page_action)
                )
                sync_page = SyncTranslationPage()
                sync_page.set_action_callbacks(
                    WorkbenchPageActions(
                        start=self._on_start_translation,
                        resume=self._on_resume_durable_sync,
                        stop=self._on_kill,
                        cancel=self._on_cancel_durable_sync,
                        pause=self._on_pause_durable_sync,
                        derive=self._on_derive_durable_sync,
                        writeback=self._on_apply_sync_translation,
                        action=self._on_task_page_gate_action,
                    )
                )
                self.batch_translation_page = batch_page
                self.sync_translation_page = sync_page
                self._translation_target_sections = {}
                for mode, child in (
                    (WorkMode.BATCH_TRANSLATION, batch_page),
                    (WorkMode.SYNC_TRANSLATION, sync_page),
                ):
                    section = TranslationTargetSection(child)
                    section.set_select_callback(self._on_translation_target_selected)
                    section.set_open_settings_callback(self._on_open_translation_model_settings)
                    section.set_open_context_settings_callback(self._on_open_context_settings)
                    child.layout().insertWidget(0, section)
                    self._translation_target_sections[mode] = section
                # One nav item owns both execution pages; the stack still holds
                # concrete children so page-local chrome and ownership keep
                # their existing semantics (#348 P3).
                self._workbench_stack_pages[nav_item] = batch_page
                self.workbench_stack.addWidget(batch_page)
                self.workbench_stack.addWidget(sync_page)
                continue
            elif nav_item == WorkbenchNavItem.CONTEXT:
                page = ContextLibraryPage()
                page.set_action_callbacks(
                    WorkbenchPageActions(
                        prebuild=self._on_context_bootstrap_clicked,
                        open_settings=self._on_open_context_settings,
                        stop=self._on_kill,
                        action=self._on_context_library_action,
                    )
                )
                self.context_library_page = page
            elif nav_item == WorkbenchNavItem.KEYWORDS:
                page = KeywordsPage()
                page.set_action_callbacks(
                    WorkbenchPageActions(
                        start=self._on_start_translation,
                        resume=self._on_resume_translation,
                        stop=self._on_kill,
                        writeback=self._on_open_keyword_merge,
                        open_candidates=self._on_open_keyword_candidates,
                        select_mode=self._on_keywords_page_mode_selected,
                        action=self._on_keywords_page_action,
                    )
                )
                self.keywords_page = page
            elif nav_item == WorkbenchNavItem.REVISION:
                page = RevisionPage()
                page.set_action_callbacks(
                    WorkbenchPageActions(
                        start=self._on_start_translation,
                        resume=self._on_resume_translation,
                        stop=self._on_kill,
                        writeback=self._on_apply_revision,
                        select_mode=self._on_revision_page_mode_selected,
                        action=self._on_final_review_page_action,
                    )
                )
                self.revision_page = page
                page.connect_proposal_ready(self._import_review_workspace_proposals)
            else:
                page = QWidget()
                page.setObjectName(f"workbench_page_{nav_item.value}")
                page_layout = QVBoxLayout(page)
                page_layout.setContentsMargins(0, 0, 0, 0)
                page_layout.setSpacing(0)
            self._workbench_stack_pages[nav_item] = page
            self.workbench_stack.addWidget(page)
        self._workbench_coordinator = WorkbenchPageCoordinator(
            self.workbench_stack, self._workbench_stack_pages
        )
        self.workbench_primary = QFrame()
        self.workbench_primary.setObjectName("workbench_primary")
        primary_layout = QVBoxLayout(self.workbench_primary)
        primary_layout.setContentsMargins(0, 0, 0, 0)
        primary_layout.setSpacing(12)
        self.project_environment_bar = self._build_global_project_bar()
        primary_layout.addWidget(self.project_environment_bar)
        self.workbench_body = QWidget()
        self.workbench_body.setObjectName("workbench_body")
        self._style_themed_surface(self.workbench_body)
        body_layout = QVBoxLayout(self.workbench_body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(12)
        # The coordinator clears this top alignment only while a project gate
        # owns the page and should fill the remaining workbench height.
        body_layout.addWidget(
            self.workbench_stack,
            0,
            Qt.AlignmentFlag.AlignTop,
        )
        primary_layout.addWidget(self.workbench_body, 1)
        layout.addWidget(self.workbench_primary, 1)

        # Keep redirect notice near the project/workflow content.
        self.project_redirect_label = QLabel()
        self.project_redirect_label.setWordWrap(True)
        self.project_redirect_label.setObjectName("config_hint_label")
        self.project_redirect_label.setVisible(False)
        layout.addWidget(self.project_redirect_label)

        mode_frame = QFrame()
        mode_frame.setObjectName("mode_frame")
        self._mode_frame = mode_frame
        mode_outer = QVBoxLayout(mode_frame)
        mode_outer.setContentsMargins(12, 8, 12, 8)
        mode_outer.setSpacing(8)

        self.work_mode_hint_label = QLabel()
        self.work_mode_hint_label.setWordWrap(True)
        self.work_mode_hint_label.setObjectName("work_mode_hint_label")
        self.work_mode_hint_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.work_mode_hint_label.installEventFilter(self)
        mode_outer.addWidget(self.work_mode_hint_label)

        # Sync-only risk banner (P1c / #162 · §3.2.2).
        self.sync_mode_warning = QLabel(
            "同步翻译默认只生成差异预览；确认预览后才会修改项目脚本。"
        )
        self.sync_mode_warning.setObjectName("sync_mode_warning")
        self.sync_mode_warning.setWordWrap(True)
        self.sync_mode_warning.setVisible(False)
        mode_outer.addWidget(self.sync_mode_warning)
        layout.addWidget(mode_frame)

        action_frame = QFrame()
        action_frame.setObjectName("action_frame")
        self._action_frame = action_frame
        action_outer = QVBoxLayout(action_frame)
        action_outer.setContentsMargins(16, 12, 16, 12)
        action_outer.setSpacing(8)
        action_outer.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)

        # Task actions only (project prep is on the global project bar).
        self.action_panel = ResponsiveActionPanel(compact_width=640)
        self.translate_btn = self.action_panel.add_translate_button(QPushButton("开始翻译"))
        self.translate_btn.setObjectName("translate_btn")
        self.translate_btn.clicked.connect(self._on_start_translation)
        self.resume_btn = self.action_panel.add_translate_button(QPushButton("继续翻译"))
        self.resume_btn.setObjectName("secondary_btn")
        self.resume_btn.clicked.connect(self._on_resume_translation)
        self.split_submit_btn = self.action_panel.add_translate_button(QPushButton("提交剩余包"))
        self.split_submit_btn.setObjectName("secondary_btn")
        self.split_submit_btn.setToolTip("提交当前拆分组中尚未提交的包")
        self.split_submit_btn.clicked.connect(self._on_submit_remaining_split_packages)
        self.split_submit_btn.setVisible(False)
        self.kill_btn = self.action_panel.add_translate_trailing(QPushButton("停止"))
        self.kill_btn.setObjectName("kill_btn")
        self.kill_btn.clicked.connect(self._on_kill)
        self.kill_btn.setEnabled(False)
        self.action_panel.finish_setup()
        action_outer.addWidget(self.action_panel)
        # When the panel stacks to two rows it needs vertical room; don't let the
        # parent VBox crush it under the advanced-tools strip (overlap bug).
        action_frame.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Minimum,
        )

        # Keep main actions + batch advanced tools in one column so stacked
        # action height always pushes probe/split down (no sibling-layout race).
        actions_column = QWidget()
        actions_column.setObjectName("workbench_actions_column")
        self._workbench_actions_column = actions_column
        actions_column_layout = QVBoxLayout(actions_column)
        actions_column_layout.setContentsMargins(0, 0, 0, 0)
        actions_column_layout.setSpacing(8)
        actions_column_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        actions_column.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Minimum,
        )
        actions_column_layout.addWidget(action_frame)
        # Batch · 翻译进度 · 高级：试跑 / 拆分 (P2a / #164); 提交剩余包仍在主按钮行。
        actions_column_layout.addWidget(self._build_batch_advanced_tools_bar())
        layout.addWidget(actions_column)

        self.timeline = WizardTimeline()
        self.timeline.setObjectName("workbench_timeline")
        self.timeline.setVisible(False)
        layout.addWidget(self.timeline)

        # Route-owned status surface: environment on the project page, progress
        # and optional writeback below each workflow page.
        status_card = QFrame()
        status_card.setObjectName("workbench_status_card")
        self.workbench_status_card = status_card
        self._style_themed_surface(status_card)
        status_card.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        status_card.setMinimumWidth(300)
        status_card_layout = QVBoxLayout(status_card)
        status_card_layout.setContentsMargins(0, 0, 0, 0)
        status_card_layout.setSpacing(0)

        self.workbench_status_tabs = NoWheelTabWidget()
        self.workbench_status_tabs.setObjectName("workbench_status_tabs")
        # Stage tabs switch automatically with the task flow; exclude the bar
        # from the Tab chain so arrow keys do not flip stages unexpectedly
        # while the focus is inside the workbench (#299).
        self.workbench_status_tabs.tabBar().setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.workbench_status_tabs.setDocumentMode(True)
        self.workbench_status_tabs.tabBar().setExpanding(True)
        self.workbench_status_tabs.tabBar().setUsesScrollButtons(False)
        self.workbench_status_tabs.setMinimumHeight(200)
        self.workbench_status_tabs.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        # Connect currentChanged after all status tabs exist and the initial
        # index is set — addTab/setCurrentIndex would otherwise fire chrome
        # sync (manifest history walk) during cold construction.
        status_card_layout.addWidget(self.workbench_status_tabs)

        doctor_tab = QWidget()
        doctor_tab.setObjectName("workbench_doctor_page")
        self._style_themed_surface(doctor_tab)
        doctor_layout = QVBoxLayout(doctor_tab)
        doctor_layout.setContentsMargins(12, 12, 12, 12)
        doctor_layout.setSpacing(8)
        # Stack empty CTA vs summary so they never share the same column height
        # (VBox + dual stretch caused multi-line empty description to collapse).
        self.doctor_page_stack = QStackedWidget()
        self.doctor_page_stack.setObjectName("doctor_page_stack")
        doctor_layout.addWidget(self.doctor_page_stack, 1)

        doctor_summary_page = QWidget()
        doctor_summary_page.setObjectName("doctor_summary_page")
        self._style_themed_surface(doctor_summary_page)
        doctor_summary_layout = QVBoxLayout(doctor_summary_page)
        doctor_summary_layout.setContentsMargins(0, 0, 0, 0)
        doctor_summary_layout.setSpacing(8)
        self.doctor_status_label = StatusBadge("doctor_status_label")
        doctor_summary_layout.addWidget(self.doctor_status_label)
        self.doctor_summary_scroll = QScrollArea()
        self.doctor_summary_scroll.setObjectName("doctor_summary_scroll")
        self.doctor_summary_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._style_themed_surface(self.doctor_summary_scroll)
        self.doctor_summary_scroll.setWidgetResizable(True)
        self.doctor_summary_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.doctor_summary_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        doctor_viewport = self.doctor_summary_scroll.viewport()
        doctor_viewport.setObjectName("doctor_summary_viewport")
        self._style_themed_surface(doctor_viewport)
        doctor_content = QWidget()
        doctor_content.setObjectName("doctor_summary_content")
        self._style_themed_surface(doctor_content)
        doctor_content_layout = QVBoxLayout(doctor_content)
        doctor_content_layout.setContentsMargins(0, 0, 0, 0)
        doctor_content_layout.setSpacing(8)
        self.doctor_message_label = QLabel()
        self.doctor_message_label.setWordWrap(True)
        self.doctor_message_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.doctor_message_label.setObjectName("summary_body_label")
        doctor_content_layout.addWidget(self.doctor_message_label)
        self.doctor_facts_label = QLabel()
        self.doctor_facts_label.setWordWrap(True)
        self.doctor_facts_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.doctor_facts_label.setObjectName("doctor_facts_label")
        doctor_content_layout.addWidget(self.doctor_facts_label)
        self.doctor_settings_row = QWidget()
        doctor_settings_layout = QHBoxLayout(self.doctor_settings_row)
        doctor_settings_layout.setContentsMargins(0, 0, 0, 0)
        self._doctor_settings_buttons = {}
        for key, label in READINESS_COPY["settings"].items():
            button = QPushButton(label)
            if key == 'mv_project':
                button.clicked.connect(self._on_mv_project_setup)
            else:
                button.clicked.connect(lambda _checked=False, page=key: self._focus_settings_section(page))
            doctor_settings_layout.addWidget(button)
            self._doctor_settings_buttons[key] = button
        doctor_settings_layout.addStretch(1)
        doctor_content_layout.addWidget(self.doctor_settings_row)
        # Flat disclosure control (not checkable — checked QToolButtons pick up
        # selected-button chrome and change width when the label flips).
        self._doctor_details_expanded = False
        self.doctor_details_toggle = QToolButton()
        self.doctor_details_toggle.setObjectName("doctor_details_toggle")
        self.doctor_details_toggle.setCheckable(False)
        self.doctor_details_toggle.setAutoRaise(True)
        self.doctor_details_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.doctor_details_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.doctor_details_toggle.setText(READINESS_COPY["details"])
        self.doctor_details_toggle.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.doctor_details_toggle.setAccessibleName(READINESS_COPY["details"])
        self.doctor_details_toggle.installEventFilter(self)
        self._enter_activate_buttons.add(self.doctor_details_toggle)
        self.doctor_details_toggle.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Fixed,
        )
        # Reserve a fixed icon slot to keep the toggle stable across states.
        _toggle_fm = self.doctor_details_toggle.fontMetrics()
        _label_w = _toggle_fm.horizontalAdvance(READINESS_COPY["details"])
        _marker_w = max(_toggle_fm.averageCharWidth() * 2, 16)
        self.doctor_details_toggle.setFixedWidth(max(_label_w + _marker_w + 8, 96))
        self.doctor_details_toggle.setVisible(False)
        self.doctor_details_toggle.clicked.connect(self._on_doctor_details_clicked)
        doctor_content_layout.addWidget(
            self.doctor_details_toggle, 0, Qt.AlignmentFlag.AlignLeft
        )
        self.doctor_details_label = QLabel()
        self.doctor_details_label.setWordWrap(True)
        self.doctor_details_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.doctor_details_label.setObjectName("doctor_details_label")
        self.doctor_details_label.setVisible(False)
        doctor_content_layout.addWidget(self.doctor_details_label)
        self._sync_doctor_details_toggle_chrome()

        # Coverage / independent review actions (#424 P6). The display itself
        # comes from the doctor report; these controls only trigger the same
        # read-only rescan and review-import contract as the CLI.
        doctor_action_row = QWidget()
        doctor_action_row.setObjectName("doctor_coverage_action_row")
        self.doctor_coverage_action_row = doctor_action_row
        doctor_action_layout = QHBoxLayout(doctor_action_row)
        doctor_action_layout.setContentsMargins(0, 0, 0, 0)
        doctor_action_layout.setSpacing(8)
        self.coverage_rescan_btn = QPushButton(COVERAGE_REVIEW_COPY["rescan"])
        self.coverage_rescan_btn.setObjectName("doctor_coverage_rescan_btn")
        self.coverage_rescan_btn.setToolTip(COVERAGE_REVIEW_COPY["rescan_tip"])
        self.coverage_rescan_btn.clicked.connect(self._on_doctor_coverage_rescan)
        doctor_action_layout.addWidget(self.coverage_rescan_btn)
        self.coverage_import_btn = QPushButton(COVERAGE_REVIEW_COPY["import_review"])
        self.coverage_import_btn.setObjectName("doctor_coverage_import_btn")
        self.coverage_import_btn.setToolTip(COVERAGE_REVIEW_COPY["import_review_tip"])
        self.coverage_import_btn.clicked.connect(self._on_import_coverage_review)
        doctor_action_layout.addWidget(self.coverage_import_btn)
        from gui_qt.user_copy import MV_PROJECT_COPY
        self.coverage_export_btn = QPushButton(MV_PROJECT_COPY['coverage_export'])
        self.coverage_export_btn.setToolTip(
            MV_PROJECT_COPY['coverage_export_tip'] + '\n' + COVERAGE_REVIEW_COPY['export_wiki_literals_tip']
        )
        self.coverage_export_btn.clicked.connect(self._on_export_coverage_package)
        doctor_action_layout.addWidget(self.coverage_export_btn)
        self._coverage_export_worker = None
        doctor_action_layout.addStretch(1)
        doctor_content_layout.insertWidget(
            doctor_content_layout.indexOf(self.doctor_details_toggle), doctor_action_row)
        self._coverage_import_worker: CoverageReviewImportWorker | None = None
        self._coverage_import_game_root = ""
        self._sync_doctor_coverage_buttons()

        doctor_content_layout.addStretch()
        self.doctor_summary_scroll.setWidget(doctor_content)
        doctor_summary_layout.addWidget(self.doctor_summary_scroll, 1)
        self.doctor_page_stack.addWidget(doctor_summary_page)

        # P3 / #166: empty CTA before the first environment check.
        self.doctor_empty_state = EmptyStateWidget(
            "",
            "尚未运行环境检查",
            "完成检查后这里会显示项目就绪状态与建议下一步。",
            action_text="运行环境检查",
        )
        self.doctor_empty_state.setObjectName("doctor_empty_state")
        self.doctor_empty_state.action_clicked.connect(self._on_run_doctor)
        self.doctor_page_stack.addWidget(self.doctor_empty_state)
        self.doctor_page_stack.setCurrentWidget(self.doctor_empty_state)
        self.workbench_status_tabs.addTab(doctor_tab, "环境检查")

        workflow_tab = QWidget()
        workflow_tab.setObjectName("workbench_workflow_page")
        self._style_themed_surface(workflow_tab)
        workflow_outer_layout = QVBoxLayout(workflow_tab)
        workflow_outer_layout.setContentsMargins(0, 0, 0, 0)
        workflow_outer_layout.setSpacing(0)
        self.workflow_scroll = QScrollArea()
        self.workflow_scroll.setObjectName("workflow_summary_scroll")
        self.workflow_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._style_themed_surface(self.workflow_scroll)
        self.workflow_scroll.setWidgetResizable(True)
        self.workflow_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.workflow_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        workflow_viewport = self.workflow_scroll.viewport()
        workflow_viewport.setObjectName("workflow_summary_viewport")
        self._style_themed_surface(workflow_viewport)
        workflow_content = QWidget()
        workflow_content.setObjectName("workflow_summary_content")
        self._style_themed_surface(workflow_content)
        workflow_layout = QVBoxLayout(workflow_content)
        workflow_layout.setContentsMargins(12, 12, 12, 12)
        workflow_layout.setSpacing(8)
        self.workflow_status_label = StatusBadge("workflow_status_label")
        workflow_layout.addWidget(self.workflow_status_label)
        # P3 / #166: empty CTA when there is no project / no resumable progress yet.
        self.workflow_empty_state = EmptyStateWidget(
            "",
            "还没有任务进度",
            "选择项目并开始翻译后，这里会显示时间线与任务事实。"
            "若已有未完成的批量任务，可点「继续」。",
            action_text="去环境检查",
            action_style="primary",
        )
        self.workflow_empty_state.setObjectName("workflow_empty_state")
        # Environment check lives on the project-prepare shell route; the
        # prepare status tab is hidden on task pages, so tab-index focus alone
        # would be remapped to 进度 and appear to do nothing.
        self.workflow_empty_state.action_clicked.connect(
            self._on_workflow_empty_cta
        )
        workflow_layout.addWidget(self.workflow_empty_state)
        self.workflow_empty_state.setVisible(False)
        self.workflow_message_label = QLabel()
        self.workflow_message_label.setWordWrap(True)
        self.workflow_message_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.workflow_message_label.setObjectName("summary_body_label")
        workflow_layout.addWidget(self.workflow_message_label)
        self.workflow_progress_label = QLabel("")
        self.workflow_progress_label.setObjectName("workflow_progress_label")
        self.workflow_progress_label.setWordWrap(True)
        self.workflow_progress_label.setVisible(False)
        workflow_layout.addWidget(self.workflow_progress_label)
        self.workflow_progress_bar = QProgressBar()
        self.workflow_progress_bar.setObjectName("workflow_progress_bar")
        self.workflow_progress_bar.setVisible(False)
        self.workflow_progress_bar.setTextVisible(False)
        workflow_layout.addWidget(self.workflow_progress_bar)
        self.workflow_facts_label = QLabel()
        self.workflow_facts_label.setWordWrap(True)
        self.workflow_facts_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.workflow_facts_label.setObjectName("workflow_facts_label")
        workflow_layout.addWidget(self.workflow_facts_label)
        completed_actions = QHBoxLayout()
        completed_actions.setSpacing(8)
        self.view_last_completed_btn = QPushButton("查看上次已完成任务")
        self.view_last_completed_btn.setObjectName("secondary_btn")
        self.view_last_completed_btn.setVisible(False)
        self.view_last_completed_btn.clicked.connect(self._on_view_last_completed_task)
        completed_actions.addWidget(self.view_last_completed_btn)
        self.hide_completed_view_btn = QPushButton("返回概览")
        self.hide_completed_view_btn.setObjectName("secondary_btn")
        self.hide_completed_view_btn.setVisible(False)
        self.hide_completed_view_btn.clicked.connect(self._on_hide_completed_manifest_view)
        completed_actions.addWidget(self.hide_completed_view_btn)
        completed_actions.addStretch()
        workflow_layout.addLayout(completed_actions)
        self.split_status_title = QLabel("拆分包状态")
        self.split_status_title.setObjectName("diagnostics_section_label")
        self.split_status_title.setVisible(False)
        workflow_layout.addWidget(self.split_status_title)
        self.split_status_table = QTableWidget(0, 6)
        self.split_status_table.setObjectName("split_status_table")
        self.split_status_table.setHorizontalHeaderLabels(["包", "状态", "项", "块", "云端任务", "操作"])
        self.split_status_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.split_status_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.split_status_table.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.split_status_table.setAccessibleName("拆分包状态表")
        self.split_status_table.setAlternatingRowColors(True)
        self.split_status_table.setWordWrap(False)
        self.split_status_table.setMinimumHeight(260)
        self.split_status_table.setMaximumHeight(360)
        self.split_status_table.verticalHeader().setVisible(False)
        self._configure_split_status_table_hover_palette()
        self.split_status_table.installEventFilter(self)
        self.split_status_table.viewport().installEventFilter(self)
        self._split_status_action_delegate = SplitStatusActionDelegate(self.split_status_table)
        self._split_status_action_delegate.select_requested.connect(self._select_split_manifest)
        split_header = self.split_status_table.horizontalHeader()
        split_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        split_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        split_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        split_header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        split_header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        split_header.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self._configure_split_status_table_columns()
        self.split_status_table.setVisible(False)
        workflow_layout.addWidget(self.split_status_table)
        workflow_layout.addStretch()
        self.workflow_scroll.setWidget(workflow_content)
        workflow_outer_layout.addWidget(self.workflow_scroll, 1)
        self.workbench_status_tabs.addTab(workflow_tab, "翻译进度")

        writeback_tab = QWidget()
        writeback_tab.setObjectName("workbench_writeback_page")
        self._style_themed_surface(writeback_tab)
        writeback_layout = QVBoxLayout(writeback_tab)
        writeback_layout.setContentsMargins(12, 12, 12, 12)
        writeback_layout.setSpacing(8)
        writeback_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.writeback_status_label = StatusBadge("writeback_status_label")
        writeback_layout.addWidget(self.writeback_status_label)
        self.writeback_info_bar = InfoBar("", parent=writeback_tab)
        self.writeback_info_bar.setObjectName("writeback_info_bar")
        # The default Minimum policy reserves the wrapped label's unconstrained
        # size hint even when the actual tab width fits the text in one line.
        self.writeback_info_bar.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred,
        )
        self.writeback_info_bar.setVisible(False)
        self.writeback_info_bar.action_clicked.connect(self._on_writeback_info_bar_action)
        self._writeback_info_bar_action_kind = ""
        writeback_layout.addWidget(self.writeback_info_bar)
        self.writeback_key_facts = QLabel()
        self.writeback_key_facts.setObjectName("writeback_key_facts")
        self.writeback_key_facts.setTextFormat(Qt.TextFormat.PlainText)
        self.writeback_key_facts.setWordWrap(True)
        self.writeback_key_facts.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.writeback_key_facts.hide()
        writeback_layout.addWidget(self.writeback_key_facts)

        # Keep the impact visible while long paths and notices scroll independently.
        self.writeback_details = QTextEdit()
        self.writeback_details.setObjectName("writeback_details")
        self.writeback_details.setReadOnly(True)
        self.writeback_details.setTabChangesFocus(True)
        self.writeback_details.setAccessibleName(WRITEBACK_SUMMARY_COPY["details"])
        self.writeback_details.setToolTip(WRITEBACK_SUMMARY_COPY["scroll_hint"])
        self.writeback_details.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.writeback_details.setMinimumHeight(self.writeback_details.fontMetrics().lineSpacing() * 5 + 16)
        writeback_layout.addWidget(self.writeback_details, 1)

        # Primary writeback row: main action(s) + 「问题处理」 toggle on one strip
        # so fullscreen result view is not a vertical stack of separate toolbars.
        primary_row = QHBoxLayout()
        primary_row.setSpacing(8)
        primary_row.setContentsMargins(0, 0, 0, 0)

        self.writeback_primary_bar = FlowButtonBar(spacing=8)
        self.writeback_primary_bar.setObjectName("writeback_primary_bar")
        self.apply_btn = QPushButton("写回翻译")
        self.apply_btn.setObjectName("apply_btn")
        self.apply_btn.clicked.connect(self._on_apply_writeback)
        self.apply_btn.setEnabled(False)
        self.writeback_primary_bar.add_widget(self.apply_btn, min_width=96)
        self.export_writeback_btn = QPushButton("导出…")
        self.export_writeback_btn.setObjectName("export_writeback_btn")
        self.export_writeback_btn.setToolTip(
            "选择导出目录：仅导出本次变更文件，或写回工作区并导出同一份渲染结果。"
        )
        self.export_writeback_btn.clicked.connect(self._on_open_export_writeback)
        self.export_writeback_btn.setEnabled(False)
        self.writeback_primary_bar.add_widget(self.export_writeback_btn, min_width=80)
        self.apply_revision_btn = QPushButton("写回订正")
        self.apply_revision_btn.setObjectName("apply_revision_btn")
        self.apply_revision_btn.clicked.connect(self._on_apply_revision)
        self.apply_revision_btn.setEnabled(False)
        self.apply_revision_btn.setVisible(False)
        self.writeback_primary_bar.add_widget(self.apply_revision_btn, min_width=96)
        self.keyword_merge_writeback_btn = QPushButton(
            KEYWORD_CANDIDATE_COPY["merge_action"]
        )
        self.keyword_merge_writeback_btn.setObjectName("secondary_btn")
        self.keyword_merge_writeback_btn.setToolTip(
            KEYWORD_CANDIDATE_COPY["merge_tooltip"]
        )
        self.keyword_merge_writeback_btn.clicked.connect(self._on_open_keyword_merge)
        self.keyword_merge_writeback_btn.setEnabled(False)
        self.keyword_merge_writeback_btn.setVisible(False)
        self.writeback_primary_bar.add_widget(self.keyword_merge_writeback_btn, min_width=120)
        self.writeback_primary_bar.finish_setup()
        primary_row.addWidget(self.writeback_primary_bar, 1)

        # Recovery tools collapse under 「问题处理」 (GUI IA P0b / #159; 重新检查 included).
        self.writeback_issues_toggle_btn = QPushButton(DISCLOSURE_COPY["issues"])
        self.writeback_issues_toggle_btn.setObjectName("secondary_btn")
        self.writeback_issues_toggle_btn.setToolTip(
            "展开补译、修补、问题清单、重新检查等恢复操作；检查为「需处理」时会自动提示。"
        )
        self.writeback_issues_toggle_btn.clicked.connect(self._toggle_writeback_issues_panel)
        self.writeback_issues_toggle_btn.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        self.writeback_issues_toggle_btn.setMinimumWidth(100)
        primary_row.addWidget(self.writeback_issues_toggle_btn, 0)
        self.writeback_issues_badge = QLabel("")
        self.writeback_issues_badge.setObjectName("writeback_issues_badge")
        self.writeback_issues_badge.setVisible(False)
        primary_row.addWidget(self.writeback_issues_badge, 0)
        writeback_layout.addLayout(primary_row)

        # Right-align under the primary-row 「问题处理」 toggle.
        self.writeback_issues_panel = FlowButtonBar(
            spacing=8, row_spacing=8, align="right"
        )
        self.writeback_issues_panel.setObjectName("writeback_issues_panel")
        self.check_issues_btn = QPushButton("查看问题清单")
        self.check_issues_btn.setObjectName("secondary_btn")
        self.check_issues_btn.clicked.connect(self._open_check_issues)
        self.check_issues_btn.setEnabled(False)
        self.writeback_issues_panel.add_widget(self.check_issues_btn, min_width=100)
        self.retry_btn = QPushButton("生成补译包")
        self.retry_btn.setObjectName("secondary_btn")
        self.retry_btn.clicked.connect(self._on_retry_action)
        self.retry_btn.setEnabled(False)
        self.retry_btn.setVisible(False)
        self.writeback_issues_panel.add_widget(self.retry_btn, min_width=96)
        self.retry_followup_btn = QPushButton("继续补译")
        self.retry_followup_btn.setObjectName("secondary_btn")
        self.retry_followup_btn.clicked.connect(self._on_retry_followup_action)
        self.retry_followup_btn.setEnabled(False)
        self.retry_followup_btn.setVisible(False)
        self.writeback_issues_panel.add_widget(self.retry_followup_btn, min_width=88)
        self.repair_btn = QPushButton("同步修补")
        self.repair_btn.setObjectName("secondary_btn")
        self.repair_btn.setToolTip(
            "对 repair 类问题执行同步修补；会直接修改翻译文件，请先备份。"
        )
        self.repair_btn.clicked.connect(self._on_run_repair)
        self.repair_btn.setEnabled(False)
        self.repair_btn.setVisible(False)
        self.writeback_issues_panel.add_widget(self.repair_btn, min_width=88)
        # Design SSOT: 重新检查 lives under 「问题处理」, not next to 写回翻译.
        self.recheck_btn = QPushButton("重新检查")
        self.recheck_btn.setObjectName("secondary_btn")
        self.recheck_btn.clicked.connect(self._on_recheck_writeback)
        self.recheck_btn.setEnabled(False)
        self.recheck_btn.setVisible(False)
        self.writeback_issues_panel.add_widget(self.recheck_btn, min_width=88)
        self.apply_failure_btn = QPushButton("查看写回失败报告")
        self.apply_failure_btn.setObjectName("secondary_btn")
        self.apply_failure_btn.clicked.connect(self._open_apply_failure_report)
        self.apply_failure_btn.setEnabled(False)
        self.apply_failure_btn.setVisible(False)
        self.writeback_issues_panel.add_widget(self.apply_failure_btn, min_width=120)
        self.remediation_btn = QPushButton("补救命令")
        self.remediation_btn.setObjectName("secondary_btn")
        self.remediation_btn.clicked.connect(self._open_remediation_commands)
        self.remediation_btn.setEnabled(False)
        self.writeback_issues_panel.add_widget(self.remediation_btn, min_width=88)
        self.writeback_issues_panel.finish_setup()
        writeback_layout.addWidget(self.writeback_issues_panel)

        self._writeback_issues_expanded = False
        self._set_writeback_issues_expanded(False)

        writeback_layout.addStretch()
        self.workbench_status_tabs.addTab(writeback_tab, "写回")

        # Select default stage before wiring currentChanged so construction does
        # not pay for per-tab chrome + manifest readiness scans.
        blocked_status = self.workbench_status_tabs.blockSignals(True)
        self.workbench_status_tabs.setCurrentIndex(_BATCH_STAGE_EXECUTE)
        self.workbench_status_tabs.blockSignals(blocked_status)
        self.workbench_status_tabs.currentChanged.connect(
            self._on_workbench_status_tab_changed
        )
        body_layout.addWidget(self.workbench_status_card)

        # Real pages own all visible task actions. The old action widgets remain
        # internal readiness adapters until their workflow state is made widget-free.
        self._mode_frame.hide()
        self._workbench_actions_column.hide()

        self._workbench_tab = tab
        self.tab_widget.addTab(tab, "工作台")
        # Visibility/layout only — probe/split readiness waits for deferred startup.
        self._sync_workbench_status_chrome(refresh_readiness=False)
        self._sync_workbench_status_surface(refresh_readiness=False)

    def _build_batch_advanced_tools_bar(self) -> QFrame:
        """Batch execute advanced strip: probe + split (P2a / #164)."""
        frame = QFrame()
        frame.setObjectName("batch_advanced_frame")
        self.batch_advanced_frame = frame
        frame.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Minimum,
        )
        outer = QVBoxLayout(frame)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(8)

        title = QLabel("高级工具")
        title.setObjectName("action_group_label")
        outer.addWidget(title)

        self.batch_advanced_bar = FlowButtonBar(spacing=8)
        self.batch_advanced_bar.setObjectName("batch_advanced_bar")
        self.probe_btn = QPushButton("试跑样本请求")
        self.probe_btn.setObjectName("secondary_btn")
        self.probe_btn.setToolTip(
            "对当前翻译包执行少量同步请求，提交批量任务前验证 API 与请求格式。"
        )
        self.probe_btn.clicked.connect(self._on_run_probe)
        self.probe_btn.setEnabled(False)
        self.batch_advanced_bar.add_widget(self.probe_btn, min_width=108)

        self.split_btn = QPushButton("拆分翻译包")
        self.split_btn.setObjectName("secondary_btn")
        self.split_btn.setToolTip(
            "将过大的翻译包拆成多个子包；拆分后需分别提交，RAG 为静态快照。"
        )
        self.split_btn.clicked.connect(self._on_run_split)
        self.split_btn.setEnabled(False)
        self.batch_advanced_bar.add_widget(self.split_btn, min_width=96)
        self.batch_advanced_bar.finish_setup()
        outer.addWidget(self.batch_advanced_bar)

        frame.setVisible(False)
        return frame

    def _on_open_context_settings(self) -> None:
        self._focus_settings_section("context")

    def _on_context_bootstrap_clicked(self, kind: str) -> None:
        target = (
            WorkMode.BOOTSTRAP_RAG
            if kind == "rag"
            else WorkMode.BOOTSTRAP_SOURCE_INDEX
        )
        if self._current_work_mode() != target:
            self._set_work_mode(target, refresh_manifest_writeback=False)
        self._start_bootstrap_task(kind)

    def _on_context_library_action(self, name: str) -> None:
        """Run the Project Analysis lifecycle from the context-library page."""
        if name == "open_doctor":
            self._activate_shell_route(_SHELL_ROUTE_PROJECT_PREPARE)
            return
        if self._task_running:
            return
        runner = getattr(self, "runner", None)
        is_running = getattr(runner, "is_running", None) if runner is not None else None
        if callable(is_running) and bool(is_running()):
            return
        if name in {"engine_snapshot", "reuse_candidates"}:
            if not self.state.get_game_root():
                message_box_information(self, "请先选择项目", "请先选择游戏的 work 目录。")
                return
            self._open_engine_snapshot_dialog(
                start_tab=0 if name == "engine_snapshot" else 2
            )
            return
        if not self._confirm_unsaved_config_before_workflow():
            return
        if not self.state.get_game_root():
            message_box_information(self, "请先选择项目", "请先选择游戏的 work 目录。")
            return

        if name == 'sugarcube_macro':
            self._open_sugarcube_macro_draft()
            return
        if name.startswith("project_analysis_"):
            from engine_adapters.project_config import engine_supports_operation

            if not engine_supports_operation(
                self._active_project_engine(), "project-analysis-build-structure"
            ):
                message_box_information(
                    self, "当前引擎暂不支持", CONTEXT_LIBRARY_COPY["engine_unsupported"]
                )
                return
        if name in {"project_analysis_review", "project_analysis_publish"}:
            self._show_project_analysis_review_dialog()
            return
        if name == "project_analysis_unpublish":
            if message_box_question(
                self,
                PROJECT_ANALYSIS_COPY["unpublish_confirm_title"],
                PROJECT_ANALYSIS_COPY["unpublish_confirm_body"],
                yes_text="停止使用",
                no_text="取消",
                default="yes",
            ) != "yes":
                return
            self._run_project_analysis_command(
                CommandKind.PROJECT_ANALYSIS_UNPUBLISH,
                ["project-analysis-unpublish"],
                "gemini_translate_batch.py project-analysis-unpublish",
            )
            return
        if name == "project_analysis_build_structure":
            self._start_project_analysis_workflow(build=True, generate=True, offer_keywords=True)
            return
        if name == "project_analysis_generate":
            self._start_project_analysis_workflow(build=False, generate=True, offer_keywords=False)

    def _open_sugarcube_macro_draft(self, *, generate=True, draft_path='') -> None:
        if self._active_project_engine() != 'sugarcube':
            return
        from engine_adapters.project_config import read_project_configuration
        from execution.sugarcube_macro import DEFAULT_MACRO_DRAFT_PATH, macro_workspace
        from gui_qt.dialogs.sugarcube_macro_dialog import SugarCubeMacroDialog, SugarCubeMacroOptionsDialog

        config_file = self.state.config_path

        def load_workspace():
            return macro_workspace(read_project_configuration(config_file), config_file, draft_path)

        try:
            if generate:
                options = SugarCubeMacroOptionsDialog(DEFAULT_MACRO_DRAFT_PATH, parent=self)
                if options.exec() != QDialog.DialogCode.Accepted:
                    return
                draft_path, passages = options.selections()
                workspace = load_workspace()
                if not workspace.draft.is_file():
                    args = ['sugarcube-macro-draft', '--non-interactive']
                    if draft_path:
                        args.extend(['--draft', str(workspace.draft)])
                    for passage in passages:
                        args.extend(['--passage', passage])
                    self._sugarcube_macro_draft_path = str(workspace.draft)
                    self._run_project_analysis_command(
                        CommandKind.SUGARCUBE_MACRO_DRAFT,
                        args,
                        SUGARCUBE_MACRO_COPY['entry'],
                    )
                    return
                if passages:
                    raise ValueError(SUGARCUBE_MACRO_COPY['existing_draft'])
            SugarCubeMacroDialog(load_workspace, parent=self).exec()
        except (OSError, ValueError) as exc:
            message_box_warning(self, SUGARCUBE_MACRO_COPY['title'], str(exc))

    def _open_engine_snapshot_dialog(self, *, start_tab: int = 0) -> None:
        """Open the read-only engine/snapshot/reuse dialog for the active project."""
        from gui_qt.dialogs.engine_snapshot_dialog import EngineSnapshotDialog

        game_root = str(self.state.get_game_root() or "")
        engine = self._active_project_engine()
        dialog = EngineSnapshotDialog(
            self,
            game_root=game_root,
            engine=engine,
            start_tab=int(start_tab),
            project_is_current=lambda: (
                game_root == str(self.state.get_game_root() or "")
                and engine == self._active_project_engine()
            ),
        )
        dialog.exec()

    def _project_analysis_max_brief_chars(self) -> int:
        values = read_advanced_settings(self.state.load_translator_config())
        try:
            return max(1, int(values.get("batch_project_analysis_max_brief_chars") or 4000))
        except (TypeError, ValueError):
            return 4000

    def _choose_project_analysis_keyword_summary(self) -> tuple[bool, str]:
        """Ask before importing the newest summary; skipping is always explicit."""
        game_root = self.state.get_game_root()
        manifest_path, manifest = self._latest_keyword_extraction_manifest()
        latest = discover_keyword_summary_path(
            game_root=str(game_root or ""),
            manifest_path=manifest_path,
            manifest=manifest,
        )
        if latest:
            answer = message_box_question(
                self,
                "发现剧情概要",
                f"发现当前项目最近的 keyword_chunk_summaries：\n{latest}\n\n"
                "是否先导入它，再构建结构？选择“否”会明确跳过导入。",
                yes_text="是",
                no_text="否",
                cancel_text="取消",
                default="yes",
            )
            if answer == "cancel":
                return False, ""
            return True, latest if answer == "yes" else ""

        answer = message_box_question(
            self,
            "未发现剧情概要",
            "没有找到当前项目的 keyword_chunk_summaries.jsonl。\n"
            "选择“是”可手动导入一个文件；选择“否”会跳过导入并继续静态构建。",
            yes_text="是",
            no_text="否",
            cancel_text="取消",
            default="yes",
        )
        if answer == "cancel":
            return False, ""
        if answer == "no":
            return True, ""
        selected, _filter = QFileDialog.getOpenFileName(
            self,
            "选择 keyword_chunk_summaries.jsonl",
            str(Path(game_root).parent if game_root else Path.cwd()),
            "JSONL (*.jsonl);;所有文件 (*)",
        )
        return (bool(selected), selected)

    def _start_project_analysis_workflow(
        self,
        *,
        build: bool,
        generate: bool,
        offer_keywords: bool,
    ) -> None:
        keyword_path = ""
        if offer_keywords:
            proceed, keyword_path = self._choose_project_analysis_keyword_summary()
            if not proceed:
                return
        if self._current_work_mode() != WorkMode.PROJECT_ANALYSIS:
            self._set_work_mode(WorkMode.PROJECT_ANALYSIS, refresh_manifest_writeback=False)
        workflow = ProjectAnalysisWorkflow.start_new(
            keyword_summary_path=keyword_path,
            build=build,
            generate=generate,
        )
        self._update_project_analysis_timeline(workflow)
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._active_command = CommandKind.PROJECT_ANALYSIS_WORKFLOW
        self._begin_translation_workflow(
            workflow,
            log_heading="正在运行：项目分析",
            status_tab=_BATCH_STAGE_EXECUTE,
        )

    def _run_project_analysis_command(
        self,
        command: CommandKind | str,
        args: list[str],
        log_heading: str,
    ) -> None:
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._append_log(f"=== 正在运行：{log_heading} ===\n")
        self._start_cli_command(command, self.state.get_batch_script_path(), args)

    def _project_analysis_live_fingerprint(self) -> str:
        """Compute live structure fingerprint for the current game root / store."""
        try:
            import gemini_translate_batch as batch_mod

            game_root = self.state.get_game_root() if hasattr(self, "state") else None
            return str(
                batch_mod.compute_current_project_analysis_fingerprint(
                    str(game_root) if game_root else None
                )
                or ""
            )
        except Exception:
            return ""

    def _project_analysis_publish_gate(self) -> tuple[bool, str, str]:
        """Block publishing drafts whose lineage is behind live scripts."""
        try:
            from quality_review.project_analysis import (
                KIND_PROJECT_BRIEF,
                normalize_lineage,
                resolve_project_analysis_store,
            )

            game_root = self.state.get_game_root() if hasattr(self, "state") else None
            base = str(game_root) if game_root else None
            live_fp = self._project_analysis_live_fingerprint()
            store = resolve_project_analysis_store(base_dir=base)
            draft = store.load_brief_text(published=False).strip()
            if not draft:
                return False, live_fp, "没有待启用的项目摘要。请先构建结构或生成项目摘要。"
            manifest = store.load_manifest() or {}
            brief = (manifest.get("artifacts") or {}).get(KIND_PROJECT_BRIEF) or {}
            lineage = normalize_lineage(brief.get("lineage"))
            draft_fp = str(lineage.get("source_fingerprint") or "")
            if not live_fp:
                return (
                    False,
                    "",
                    "无法核对当前游戏脚本。请确认项目路径有效且包含 RenPy 脚本。",
                )
            if not draft_fp:
                return (
                    False,
                    live_fp,
                    "待审查摘要缺少脚本版本记录。请先运行「构建结构」。",
                )
            if draft_fp != live_fp:
                return (
                    False,
                    live_fp,
                    "游戏脚本在分析后发生了变化。\n"
                    "请先重新分析并生成项目摘要，再启用到翻译。",
                )
            return True, live_fp, ""
        except Exception as exc:
            return False, "", f"发布前检查失败：{exc}"

    def _show_project_analysis_review_dialog(self) -> None:
        """Open the full review workspace and execute its confirmed lifecycle action."""
        game_root = self.state.get_game_root() if hasattr(self, "state") else None
        if not game_root:
            message_box_information(self, "请先选择项目", "请先选择游戏的 work 目录。")
            return
        flags = self._saved_project_analysis_flags()
        try:
            dialog = ProjectAnalysisReviewDialog(
                base_dir=str(game_root),
                live_fingerprint=self._project_analysis_live_fingerprint(),
                inject_enabled=flags["inject_enabled"],
                max_brief_chars=self._project_analysis_max_brief_chars(),
                parent=self,
            )
        except Exception as exc:
            message_box_warning(self, "无法打开项目分析审查", str(exc))
            return
        dialog.exec()
        if dialog.requested_action == "publish":
            ok, live_fp, detail = self._project_analysis_publish_gate()
            if not ok:
                message_box_warning(
                    self,
                    "无法启用项目摘要",
                    detail or "请先重新构建结构或生成摘要后再启用。",
                )
                return
            args = ["project-analysis-publish", "--source-fingerprint", live_fp]
            self._run_project_analysis_command(
                CommandKind.PROJECT_ANALYSIS_PUBLISH,
                args,
                "gemini_translate_batch.py project-analysis-publish --source-fingerprint <live>",
            )
        elif dialog.requested_action == "unpublish":
            self._run_project_analysis_command(
                CommandKind.PROJECT_ANALYSIS_UNPUBLISH,
                ["project-analysis-unpublish"],
                "gemini_translate_batch.py project-analysis-unpublish",
            )

    def _render_context_library_panel(
        self,
        *,
        flags: dict[str, bool],
        analysis_flags: dict[str, bool],
        game_root: object,
        result: ContextLibraryStatusResult | None,
        running: bool,
    ) -> None:
        """Apply an already-collected status snapshot without disk work."""
        page = getattr(self, "context_library_page", None)
        if page is None:
            return
        page.set_context_status(
            rag_enabled=bool(flags.get("rag_enabled")),
            source_index_enabled=bool(flags.get("source_index_enabled")),
            game_root=str(game_root or ""),
            engine=self._active_project_engine(),
            project_analysis_status=result.status if result is not None else None,
            project_analysis_label=(
                result.label
                if result is not None
                else ("" if not game_root else "正在读取项目摘要状态…")
            ),
            project_analysis_enabled=analysis_flags["enabled"],
            project_analysis_inject_enabled=analysis_flags["inject_enabled"],
        )
        page.set_task_running(running, self._active_command)
        context_page = self._context_page()
        advanced_page = self._advanced_page()
        if context_page is not None or advanced_page is not None:
            project_page = self._project_page()
            context_engine = (
                project_page.current_engine()
                if project_page is not None and project_page.current_engine()
                else self._active_project_engine()
            )
            if context_page is not None:
                context_page.set_engine(context_engine)
            if advanced_page is not None:
                advanced_page.set_engine(context_engine)

    def _refresh_context_library_panel(self, *, running: bool | None = None) -> None:
        """Synchronously refresh status for explicit lifecycle/config changes."""
        page = getattr(self, "context_library_page", None)
        if page is None:
            return
        game_root = self.state.get_game_root() if hasattr(self, "state") else None
        base_dir = str(game_root or "")
        config = self.state.load_translator_config()
        self._context_library_config_snapshot = copy.deepcopy(config)
        result = collect_context_library_status(
            base_dir, config, config_file=str(self.state.config_path))
        flags = result.context_flags
        self._context_library_flags_cache = (base_dir, dict(flags))
        analysis_flags = self._saved_project_analysis_flags(context_flags=flags)
        if running is None:
            running = self._task_page_running_chrome()
        self._context_library_status_cache = result
        self._context_library_status_cache_at = time.monotonic()
        self._render_context_library_panel(
            flags=flags,
            analysis_flags=analysis_flags,
            game_root=game_root,
            result=result,
            running=bool(running),
        )

    def _refresh_context_library_panel_async(
        self,
        *,
        running: bool | None = None,
        force: bool = False,
    ) -> None:
        """Paint cached context status immediately and refresh it off the UI thread."""
        if self._shutdown_requested:
            return
        page = getattr(self, "context_library_page", None)
        if page is None:
            return
        game_root = self.state.get_game_root() if hasattr(self, "state") else None
        base_dir = str(game_root or "")
        flags = self._context_library_flags_for_render(base_dir)
        analysis_flags = self._saved_project_analysis_flags(context_flags=flags)
        if running is None:
            running = self._task_page_running_chrome()
        cached = getattr(self, "_context_library_status_cache", None)
        if cached is not None and (
            cached.base_dir != base_dir
            or not is_current_identity(
                getattr(cached, "config_digest", ""),
                self._context_library_config_digest(),
            )
        ):
            cached = None
        self._render_context_library_panel(
            flags=flags,
            analysis_flags=analysis_flags,
            game_root=game_root,
            result=cached,
            running=bool(running),
        )
        cache_age = time.monotonic() - float(
            getattr(self, "_context_library_status_cache_at", 0.0) or 0.0
        )
        if not base_dir or (cached is not None and not force and cache_age < _CONTEXT_STATUS_CACHE_TTL_S):
            return
        job = getattr(self, "_context_library_status_job", None)
        if job is not None:
            self._context_library_status_pending_base = base_dir
            return
        job = ContextLibraryStatusJob(
            base_dir,
            self._context_library_config_snapshot,
            config_file=str(self.state.config_path),
        )
        job.signals.completed.connect(self._on_context_library_status_ready)
        self._context_library_status_job = job
        self._context_library_status_pending_base = ""
        QThreadPool.globalInstance().start(job, -1)

    def _context_library_live_flags(self, base_dir: str = "") -> dict[str, bool]:
        """Resolve enablement flags the same way a context-library worker does."""
        snapshot = getattr(self, "_context_library_config_snapshot", None)
        if not isinstance(snapshot, dict):
            return self._saved_batch_context_flags()
        return read_batch_context_flags(snapshot, game_root=base_dir or None)

    def _context_library_config_digest(self) -> str:
        """Digest live enablement flags, not the last applied flags cache."""
        return context_library_config_digest(
            getattr(self, "_context_library_config_snapshot", None),
            context_flags=self._context_library_live_flags(
                self._game_root_str_for_flags() or ""
            ),
            config_file=str(self.state.config_path),
        )

    def _on_context_library_status_ready(self, result: object) -> None:
        self._context_library_status_job = None
        if self._shutdown_requested:
            self._context_library_status_pending_base = ""
            return
        game_root = self.state.get_game_root() if hasattr(self, "state") else None
        current_base = str(game_root or "")
        pending = str(getattr(self, "_context_library_status_pending_base", "") or "")
        self._context_library_status_pending_base = ""
        applied = False
        if isinstance(result, ContextLibraryStatusResult):
            current_digest = self._context_library_config_digest()
            if current_base == result.base_dir and is_current_identity(
                result.config_digest,
                current_digest,
            ):
                self._context_library_status_cache = result
                self._context_library_status_cache_at = time.monotonic()
                self._context_library_flags_cache = (
                    result.base_dir,
                    dict(result.context_flags),
                )
                flags = result.context_flags
                analysis_flags = self._saved_project_analysis_flags(
                    context_flags=flags
                )
                self._render_context_library_panel(
                    flags=flags,
                    analysis_flags=analysis_flags,
                    game_root=game_root,
                    result=result,
                    running=self._task_page_running_chrome(),
                )
                applied = True
        result_base = getattr(result, "base_dir", "") if result is not None else ""
        should_refresh = False
        if pending and (not applied or pending != result_base):
            should_refresh = True
        elif (
            not applied
            and current_base
            and isinstance(result, ContextLibraryStatusResult)
        ):
            should_refresh = True
        if should_refresh:
            QTimer.singleShot(
                0,
                lambda: self._refresh_context_library_panel_async(force=True),
            )

    def _refresh_active_workbench_page(self, spec) -> None:
        """Refresh the active real page and hide internal readiness adapters."""
        nav = workbench_nav_for_work_mode(spec.mode)
        self._workbench_coordinator.resize(nav)
        if nav == WorkbenchNavItem.CONTEXT:
            self._refresh_context_library_panel_async()

        self.translate_btn.setVisible(False)
        self.resume_btn.setVisible(False)
        self.work_mode_hint_label.setVisible(False)
        if nav == WorkbenchNavItem.KEYWORDS:
            self.keyword_merge_writeback_btn.setVisible(False)
            self.keyword_merge_writeback_btn.setEnabled(False)
        if nav == WorkbenchNavItem.REVISION:
            self.apply_revision_btn.setVisible(False)
            self.apply_revision_btn.setEnabled(False)
    def _style_themed_surface(self, widget: QWidget) -> None:
        widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

    def _build_config_tab(self) -> None:
        tab = QWidget()
        tab.setObjectName("config_tab")
        self._style_themed_surface(tab)
        self._config_tab = tab
        self._advanced_setting_widgets = {}
        self._advanced_setting_error_labels = {}
        self._settings_nav_rows = {}
        self._settings_page_bodies: dict[str, QWidget] = {}

        outer_layout = QVBoxLayout(tab)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self.settings_nav = _SettingsNavListWidget()
        self.settings_nav.setObjectName("settings_nav")
        self.settings_nav.setAccessibleName(SETTINGS_MODEL_ENTRY_COPY["category_navigation"])
        self.settings_nav.setToolTip(SETTINGS_MODEL_ENTRY_COPY["category_tooltip"])
        self.settings_nav.setFixedHeight(44)
        self.settings_nav.setSpacing(4)
        self.settings_nav.setFrameShape(QFrame.Shape.NoFrame)
        self.settings_nav.setFlow(QListView.Flow.LeftToRight)
        self.settings_nav.setMovement(QListView.Movement.Static)
        self.settings_nav.setResizeMode(QListView.ResizeMode.Adjust)
        self.settings_nav.setWrapping(False)
        self.settings_nav.setHorizontalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.settings_nav.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.settings_nav.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        outer_layout.addWidget(self.settings_nav)

        right_panel = QWidget()
        right_panel.setObjectName("settings_right_panel")
        self._style_themed_surface(right_panel)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        outer_layout.addWidget(right_panel, 1)

        self.settings_stack = QStackedWidget()
        self.settings_stack.setObjectName("settings_stack")
        right_layout.addWidget(self.settings_stack, 1)

        self._settings_pages_built = set()
        self._settings_registry = build_default_registry()
        # Placeholder stack pages — real content replaces them on first visit.
        for index, (key, label, _builder) in enumerate(_SETTINGS_PAGE_SPECS):
            self._settings_nav_rows[key] = index
            self.settings_nav.addItem(label)
            if not self._settings_registry.get(key).primary_nav:
                nav_item = self.settings_nav.item(index)
                if nav_item is not None:
                    nav_item.setHidden(True)
            placeholder = QWidget()
            placeholder.setObjectName(f"settings_{key}_placeholder")
            self._style_themed_surface(placeholder)
            self.settings_stack.addWidget(placeholder)
        self._settings_coordinator = SettingsCoordinator(
            self._settings_registry,
            builder=self._build_settings_page_adapter,
            show_page=self._show_settings_page_by_key,
            on_page_built=self._install_settings_page,
            actions=SettingsPageActions(
                save=self._request_settings_save,
                reload=self._request_settings_reload,
                navigate=self._focus_settings_section,
                show_status=self._show_settings_status,
                run_immediate=self._run_settings_immediate,
            ),
            persist=self._persist_collected_settings,
        )
        self.settings_nav.currentRowChanged.connect(self._on_settings_nav_row_changed)

        action_bar = QFrame()
        action_bar.setObjectName("settings_action_bar")
        action_layout = QHBoxLayout(action_bar)
        action_layout.setContentsMargins(16, 12, 16, 12)
        action_layout.setSpacing(8)
        self.settings_action_context_label = QLabel(
            SETTINGS_WORKSPACE_IMMEDIATE_SAVE
        )
        self.settings_action_context_label.setObjectName(
            "settings_action_context_label"
        )
        self.settings_action_context_label.setProperty("tone", "muted")
        action_layout.addWidget(self.settings_action_context_label)
        action_layout.addStretch()
        self.reload_config_btn = QPushButton("重新加载")
        self.reload_config_btn.setObjectName("secondary_btn")
        self.reload_config_btn.setToolTip(
            "从 translator_config.json 重新载入设置页字段。"
            "「项目列表」操作即时写入 registry，不受此按钮影响。"
        )
        self.reload_config_btn.clicked.connect(self._on_reload_config)
        action_layout.addWidget(self.reload_config_btn)
        self.restore_defaults_btn = QPushButton("恢复推荐值")
        self.restore_defaults_btn.setObjectName("secondary_btn")
        self.restore_defaults_btn.setToolTip(
            "将模型、上下文主开关、高级参数等恢复为推荐值（仅填入界面，需再点保存）。"
            "不改写项目列表 registry。"
        )
        self.restore_defaults_btn.clicked.connect(self._on_restore_recommended_config)
        action_layout.addWidget(self.restore_defaults_btn)
        self.save_config_btn = QPushButton("保存设置")
        self.save_config_btn.setObjectName("save_config_btn")
        self.save_config_btn.setToolTip(
            "写入 translator_config.json（项目/模型/上下文/高级/外观等）。"
            "「项目列表」扫描与切换项目即时生效，无需此按钮。"
        )
        self.save_config_btn.clicked.connect(self._on_save_config)
        action_layout.addWidget(self.save_config_btn)
        right_layout.addWidget(action_bar)

        # Select first section without building it yet (signals blocked).
        blocked = self.settings_nav.blockSignals(True)
        self.settings_nav.setCurrentRow(0)
        self.settings_nav.blockSignals(blocked)
        self.settings_stack.setCurrentIndex(0)
        self._sync_settings_action_bar_enabled(
            task_running=self._task_running,
            nav_row=0,
        )

        self.tab_widget.addTab(tab, "设置")

    def __getattr__(self, name: str) -> Any:
        """Materialize lazy settings pages when tests/code access their widgets."""
        # Use __dict__ directly: getattr(self, ...) would re-enter __getattr__
        # while MainWindow is still being constructed.
        registry = self.__dict__.get("_settings_registry")
        if registry is not None:
            page_key = registry.page_for_lazy_attr(name)
        else:
            page_key = _SETTINGS_LAZY_ATTR_TO_PAGE.get(name)
        if name.startswith("_") and page_key is None:
            raise AttributeError(
                f"{type(self).__name__!s} has no attribute {name!r}"
            )
        if page_key is None or self.__dict__.get("_settings_lazy_resolving", False):
            raise AttributeError(
                f"{type(self).__name__!s} has no attribute {name!r}"
            )
        self._settings_lazy_resolving = True
        try:
            # Only materialize the page that owns this attribute. Full config
            # fan-out remains save/reload's job via _ensure_settings_pages_for_config.
            self._ensure_settings_page(page_key)
        finally:
            self._settings_lazy_resolving = False
        try:
            return object.__getattribute__(self, name)
        except AttributeError as exc:
            raise AttributeError(
                f"{type(self).__name__!s} has no attribute {name!r}"
            ) from exc

    def _settings_lazy_ready(self) -> bool:
        """True when the full settings shell exists (not a MainWindow.__new__ stub)."""
        return bool(
            getattr(self, "_settings_registry", None) is not None
            and getattr(self, "_settings_coordinator", None) is not None
            and getattr(self, "settings_stack", None) is not None
            and "state" in self.__dict__
        )

    def _build_settings_page_adapter(self, spec):
        """Build one migrated Settings page for the coordinator."""
        builder = getattr(self, spec.builder_name, None)
        if not callable(builder):
            return None
        return builder()

    def _install_settings_page(self, spec, page_adapter) -> None:
        """Swap a freshly built page into the settings stack."""
        widget = getattr(page_adapter, "widget", page_adapter)
        rows = getattr(self, "_settings_nav_rows", {})
        stack = getattr(self, "settings_stack", None)
        index = rows.get(spec.key)
        if index is None or stack is None:
            return
        old = stack.widget(index)
        current_index = stack.currentIndex()
        if old is not None:
            stack.removeWidget(old)
            old.deleteLater()
        stack.insertWidget(index, widget)
        if current_index == index:
            stack.setCurrentIndex(index)
        self._settings_pages_built.add(spec.key)

    def _set_settings_stack_index(self, index: int, *, animate: bool = True) -> bool:
        stack = getattr(self, "settings_stack", None)
        if stack is None:
            return False
        current_index_fn = getattr(stack, "currentIndex", None)
        previous_index = int(current_index_fn()) if callable(current_index_fn) else index
        stack.setCurrentIndex(index)
        changed = previous_index != index
        if animate and changed:
            self._animate_settings_section_entrance()
        return changed

    def _show_settings_page_by_key(self, key: str) -> None:
        index = getattr(self, "_settings_nav_rows", {}).get(key)
        if index is None:
            return
        stack_changed = self._set_settings_stack_index(index, animate=False)
        nav = getattr(self, "settings_nav", None)
        if nav is not None and nav.currentRow() != index:
            previous = nav.blockSignals(True)
            try:
                nav.setCurrentRow(index)
            finally:
                nav.blockSignals(previous)
        coordinator = getattr(self, "_settings_coordinator", None)
        if (
            coordinator is not None
            and key in _SETTINGS_CONFIG_PAGE_KEYS
            and coordinator.is_built(key)
            and not coordinator.is_loaded(key)
        ):
            # coordinator.focus_issue() builds via ensure_page without the
            # host populate path used by ordinary navigation.
            self._populate_settings_page(key)
        if stack_changed:
            self._animate_settings_section_entrance()

    def _request_settings_save(self) -> None:
        self._on_save_config()

    def _request_settings_reload(self) -> None:
        self._on_reload_config()

    def _populate_settings_page(self, key: str) -> None:
        """Fill one already-built page from the current config or mark it loaded."""
        if not self._settings_lazy_ready():
            return
        if key not in _SETTINGS_CONFIG_PAGE_KEYS:
            self._settings_coordinator.mark_loaded(key)
            return
        if self._loading_config_to_ui:
            return
        self._load_config_to_ui(refresh_task_gates=False, pages={key})
        if key == "api_keys" and "api_status_label" in self.__dict__:
            self._refresh_api_status()
            self._refresh_litellm_keys_page_status()
        self._settings_coordinator.mark_loaded(key)

    def _ensure_settings_page(self, key: str, *, populate: bool = True) -> None:
        """Build one settings section through the coordinator on first visit.

        Visiting a config section only materializes that section. Building every
        config page at once made tab switches hitch after Advanced grew heavier.
        Full config materialization still happens on save/reload via
        ``_ensure_settings_pages_for_config``.
        """
        if not self._settings_lazy_ready():
            return
        built = getattr(self, "_settings_pages_built", None)
        if built is None or key in built:
            return
        coordinator = self._settings_coordinator
        if not coordinator.registry.has(key):
            return
        adapter = coordinator.ensure_page(key)
        if adapter is None:
            return
        if key == "workspace":
            # Inherit current task gate if panel was built after a run started.
            panel = self.__dict__.get("_games_registry_panel")
            if panel is not None and self._task_running:
                set_gate = getattr(panel, "set_host_task_running", None)
                if callable(set_gate):
                    set_gate(True)
        if populate:
            self._populate_settings_page(key)

    def _ensure_settings_pages_for_config(self) -> None:
        """Ensure every section that participates in config load/save/dirty.

        Used by save/reload/restore — not by ordinary settings-tab navigation.
        Only already-loaded pages contribute a preserve snapshot, so a newly
        materialized page can never turn its defaults into "user edits".
        The thinking-level user-changed flag is captured before the disk
        reload and restored afterward so an explicit empty choice survives
        first save.
        """
        if not self._settings_lazy_ready():
            return
        built = getattr(self, "_settings_pages_built", set())
        pending = [
            key
            for key, _label, _builder in _SETTINGS_PAGE_SPECS
            if key in _SETTINGS_CONFIG_PAGE_KEYS and key not in built
        ]
        if not pending:
            return
        preserve: dict[str, object] | None = None
        loading = self._loading_config_to_ui
        thinking_changed = bool(getattr(self._models_page(), "_batch_thinking_user_changed", False))
        if not loading:
            loaded_pages = built.intersection(
                self._settings_coordinator.loaded_keys()
            )
            if loaded_pages:
                owned_keys = self._config_snapshot_keys_for_pages(loaded_pages)
                current = self._current_config_ui_snapshot()
                preserve = {
                    key: value
                    for key, value in current.items()
                    if key in owned_keys
                }
        for key in pending:
            self._ensure_settings_page(key, populate=False)
        if not loading:
            self._load_config_to_ui(refresh_task_gates=False)
            if preserve:
                self._restore_config_ui_snapshot(preserve)
                if thinking_changed:
                    # Disk reload in _load_config_to_ui clears this flag. Keep
                    # the user's explicit thinking choice so first save can
                    # write an empty thinking_level.
                    self._models_page()._batch_thinking_user_changed = True
            if "api_status_label" in self.__dict__:
                self._refresh_api_status()

    def _ensure_relation_analyzer_install_controller(self) -> OptionalFeatureInstallController:
        controller = getattr(self, "_relation_analyzer_install", None)
        if controller is not None:
            return controller
        controller = build_relation_analyzer_controller(self)
        controller.output_received.connect(self._on_optional_feature_install_output)
        controller.state_changed.connect(self._on_relation_analyzer_status_changed)
        controller.finished.connect(self._on_relation_analyzer_install_finished)
        self._relation_analyzer_install = controller
        return controller

    def _on_optional_feature_install_output(self, text: str) -> None:
        if text.startswith("==="):
            self._show_workbench_log_drawer()
        self._append_log(text)

    def _on_relation_analyzer_status_changed(
        self,
        _feature_id: str,
        status: FeatureStatus,
    ) -> None:
        self._apply_relation_analyzer_status(status)

    def _on_relation_analyzer_install_finished(
        self,
        feature_id: str,
        succeeded: bool,
        message: str,
    ) -> None:
        if self._shutdown_requested:
            return
        if succeeded:
            self._optional_feature_last_failed.discard(feature_id)
            self.statusBar().showMessage(message, 5000)
        else:
            self._optional_feature_last_failed.add(feature_id)
            message_box_warning(self, "关系分析器安装失败", message + "\n请查看工作台日志中的 pip 输出。")
        self._refresh_relation_analyzer_extension_ui()

    def _refresh_relation_analyzer_extension_ui(self) -> None:
        if not hasattr(self, "relation_analyzer_status_label"):
            return
        controller = self._ensure_relation_analyzer_install_controller()
        status = controller.current_status()
        if controller.feature.feature_id in self._optional_feature_last_failed:
            # Re-probe with failed overlay when not actively installing.
            if status.state != FeatureInstallState.INSTALLING:
                from foundation.optional_feature import probe_feature

                status = probe_feature(
                    controller.feature,
                    installing=False,
                    last_failed=True,
                )
        self._apply_relation_analyzer_status(status)

    def _apply_relation_analyzer_status(self, status: FeatureStatus) -> None:
        label = getattr(self, "relation_analyzer_status_label", None)
        button = getattr(self, "relation_analyzer_install_btn", None)
        progress = getattr(self, "relation_analyzer_install_progress", None)
        failure = getattr(self, "relation_analyzer_failure_label", None)
        if label is None or button is None:
            return

        versions = ""
        if status.installed_versions:
            versions = "；已装：" + "、".join(
                f"{name} {version}"
                for name, version in sorted(status.installed_versions.items())
            )
        label.setText(f"状态：{status.message}{versions}")

        installing = status.state == FeatureInstallState.INSTALLING
        button.setText(status.action_label)
        button.setEnabled(action_enabled_for_status(status))
        if progress is not None:
            apply_progress_to_widgets(
                progress,
                install_task_progress_snapshot(
                    task_kind="relation_analyzer_install",
                    label=PROGRESS_DISPLAY_COPY["install_relation_analyzer_running"],
                )
                if installing
                else None,
            )

        if failure is not None:
            show_failure = status.state == FeatureInstallState.FAILED
            failure.setVisible(show_failure)
            if show_failure:
                failure.setText("最近一次安装失败。请查看工作台日志中的 pip 输出后重试。")

    def _on_install_relation_analyzer(self) -> None:
        controller = self._ensure_relation_analyzer_install_controller()
        if controller.is_running():
            return
        started, message = controller.start_install()
        if not started:
            message_box_information(self, "无法开始安装", message)
            return
        self._refresh_relation_analyzer_extension_ui()

    def _on_open_relation_analyzer_docs(self) -> None:
        controller = self._ensure_relation_analyzer_install_controller()
        docs = controller.repo_root / controller.feature.docs_relative_path
        if docs.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(docs)))
            return
        message_box_information(
            self,
            "使用说明",
            "请参阅 docs/relation_analysis.md 与 relation_analyzer/README.md。",
        )

    def _litellm_page(self):
        return self.__dict__.get("_litellm_settings_page")

    def _models_page(self):
        return self.__dict__.get("_models_settings_page")

    def _project_page(self):
        return self.__dict__.get("_project_settings_page")

    def _context_page(self):
        return self.__dict__.get("_context_settings_page")

    def _advanced_page(self):
        return self.__dict__.get("_advanced_settings_page")

    def _appearance_page(self):
        return self.__dict__.get("_appearance_settings_page")

    def _shortcuts_page(self):
        return self.__dict__.get("_shortcuts_settings_page")

    def _api_keys_page(self):
        return self.__dict__.get("_api_keys_settings_page")

    def _extensions_page(self):
        return self.__dict__.get("_extensions_settings_page")

    def _workspace_page(self):
        return self.__dict__.get("_workspace_settings_page")

    def _create_context_settings_page(self):
        """Build the migrated Context Settings page and alias its widgets."""
        existing = self._context_page()
        if existing is not None:
            existing.attach_widget_aliases(self)
            return existing
        page = ContextSettingsPage(
            self,
            on_open_analysis_advanced=lambda: self._focus_advanced_setting(
                "batch_project_analysis_max_brief_chars"
            ),
        )
        self.__dict__["_context_settings_page"] = page
        page.attach_widget_aliases(self)
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_context"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        page.set_engine(self._active_project_engine())
        return page

    def _on_settings_project_engine_changed(self, engine: str) -> None:
        context_page = self._context_page()
        if context_page is not None:
            context_page.set_engine(engine)
        advanced_page = self._advanced_page()
        if advanced_page is not None:
            advanced_page.set_engine(engine)

    def _create_advanced_settings_page(self):
        """Build the migrated Advanced Settings page and alias its widgets."""
        existing = self._advanced_page()
        if existing is not None:
            existing.attach_widget_aliases(self)
            return existing
        page = AdvancedSettingsPage(self)
        self.__dict__["_advanced_settings_page"] = page
        page.attach_widget_aliases(self)
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_advanced"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        page.set_engine(self._active_project_engine())
        return page

    def _create_appearance_settings_page(self):
        """Build the migrated Appearance Settings page and alias its widgets."""
        existing = self._appearance_page()
        if existing is not None:
            existing.attach_widget_aliases(self)
            return existing
        page = AppearanceSettingsPage(
            self,
            on_theme_preview=lambda preference: self._set_theme_preference(
                preference, persist=False
            ),
            on_accent_preview=lambda preference: self._set_accent_preference(
                preference, persist=False
            ),
            on_backdrop_preview=lambda preference: self._set_backdrop_preference(
                preference, persist=False
            ),
            on_download_fonts=self._on_download_recommended_fonts,
            is_font_install_running=lambda: bool(
                getattr(self, "_font_install_worker", None) is not None
                and self._font_install_worker.isRunning()
            ),
        )
        self.__dict__["_appearance_settings_page"] = page
        page.attach_widget_aliases(self)
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_appearance"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        self._refresh_font_install_status()
        return page

    def _create_shortcuts_settings_page(self):
        """Build the migrated Shortcuts Settings page."""
        existing = self._shortcuts_page()
        if existing is not None:
            return existing
        page = ShortcutsSettingsPage(
            self,
            nav_labels=tuple(
                label for _route, label in self._shell_nav_shortcut_entries()
            ),
        )
        self.__dict__["_shortcuts_settings_page"] = page
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_shortcuts"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        return page

    def _create_api_keys_settings_page(self):
        """Build the migrated API Keys Settings page and alias its widgets."""
        existing = self._api_keys_page()
        if existing is not None:
            existing.attach_widget_aliases(self)
            existing.set_task_running(self._task_running)
            return existing
        page = ApiKeysSettingsPage(
            self,
            on_manage_gemini_keys=self._on_manage_api_keys,
            on_manage_litellm_keys=self._on_manage_litellm_keys_from_keys_page,
            on_provider_changed=self._refresh_litellm_keys_page_status,
        )
        self.__dict__["_api_keys_settings_page"] = page
        page.attach_widget_aliases(self)
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_api_keys"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        self._refresh_api_status()
        self._refresh_litellm_keys_page_status()
        page.set_task_running(self._task_running)
        return page

    def _create_extensions_settings_page(self):
        """Build the migrated Extensions Settings page and alias its widgets."""
        existing = self._extensions_page()
        if existing is not None:
            existing.attach_widget_aliases(self)
            self._ensure_relation_analyzer_install_controller()
            self._refresh_relation_analyzer_extension_ui()
            return existing
        page = ExtensionsSettingsPage(
            self,
            on_install_relation_analyzer=self._on_install_relation_analyzer,
            on_open_docs=self._on_open_relation_analyzer_docs,
        )
        self.__dict__["_extensions_settings_page"] = page
        page.attach_widget_aliases(self)
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_extensions"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        self._ensure_relation_analyzer_install_controller()
        self._refresh_relation_analyzer_extension_ui()
        return page

    def _create_workspace_settings_page(self):
        """Build the migrated Workspace Settings page and alias its panel."""
        existing = self._workspace_page()
        if existing is not None:
            existing.attach_widget_aliases(self)
            existing.set_task_running(self._task_running)
            return existing
        page = WorkspaceSettingsPage(
            self,
            workspace_root=self.state.get_workspace_root(),
            current_game_root=self.state.get_game_root(),
            get_doctor_report=self._current_registry_doctor_report,
            on_switch_project=self._on_registry_switch_project,
            on_workspace_changed=self._on_workspace_changed,
            on_open_task_center=self._open_queue_task_center,
        )
        self.__dict__["_workspace_settings_page"] = page
        page.attach_widget_aliases(self)
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_workspace"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        page.set_task_running(self._task_running)
        return page

    def _create_project_settings_page(self):
        """Build the migrated Project Settings page and alias its widgets."""
        existing = self._project_page()
        if existing is not None:
            existing.attach_widget_aliases(self)
            return existing
        page = ProjectSettingsPage(
            self,
            on_browse_sdk=self._on_browse_renpy_sdk_dir,
            on_find_sdk=self._on_find_renpy_sdk_dir,
            on_download_sdk=self._on_download_recommended_sdk,
            is_sdk_install_running=lambda: bool(
                getattr(self, "_sdk_install_worker", None) is not None
                and self._sdk_install_worker.isRunning()
            ),
            on_engine_changed=self._on_settings_project_engine_changed,
        )
        self.__dict__["_project_settings_page"] = page
        page.attach_widget_aliases(self)
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_project"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        self._refresh_settings_project_root_display()
        return page

    def _create_models_settings_page(self):
        """Build the migrated Models Settings page and alias its widgets."""
        existing = self._models_page()
        if existing is not None:
            existing.attach_widget_aliases(self)
            return existing
        page = ModelsSettingsPage(self)
        self.__dict__["_models_settings_page"] = page
        page.attach_widget_aliases(self)
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_models"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        self._apply_gemini_sync_model_gating()
        return page

    def _create_profiles_settings_page(self):
        """Build the Model Profiles Settings page (#348 P3)."""
        from .settings.profiles_page import ProfilesSettingsPage

        existing = self.__dict__.get("_profiles_settings_page")
        if existing is not None:
            return existing
        page = ProfilesSettingsPage(self)
        self.__dict__["_profiles_settings_page"] = page
        page.connect_section_changed(self._on_profiles_section_tab_changed)
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_profiles"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        return page

    def _on_profiles_section_tab_changed(self, index: int) -> None:
        page = self._profiles_page()
        stack = getattr(self, "settings_stack", None)
        if (
            page is None
            or stack is None
            or not self._is_config_tab_active()
            or stack.currentWidget() is not page.widget
        ):
            return
        sections = getattr(page, "_sections", ())
        if not (0 <= index < len(sections)):
            return
        section = sections[index]
        if section.isHidden():
            return
        self._animate_subpage_entrance(
            section,
            outer_targets=(getattr(self, "_config_tab", None), stack),
        )

    def _profiles_page(self):
        """Return the built Model Profiles page without materializing it."""
        return self.__dict__.get("_profiles_settings_page")

    def _create_litellm_settings_page(self):
        """Build the migrated LiteLLM Settings page and alias its widgets."""
        from .settings.litellm_page import LiteLLMSettingsPage

        page = LiteLLMSettingsPage(
            self,
            cache=self._litellm_cache,
            host=self._build_litellm_page_host(),
            start_warmup=False,
        )
        self.__dict__["_litellm_settings_page"] = page
        page.attach_widget_aliases(self)
        bodies = getattr(self, "_settings_page_bodies", None)
        if isinstance(bodies, dict):
            bodies["settings_litellm"] = page.body
        for surface in (page.widget, page.widget.viewport(), page.body):
            if surface is not None:
                self._style_themed_surface(surface)
        page._start_litellm_module_warmup()
        return page

    def _build_litellm_page_host(self):
        from .settings.litellm_page import LiteLLMPageHost

        return LiteLLMPageHost(
            show_status=lambda message, timeout_ms=5000: self.statusBar().showMessage(
                message, timeout_ms
            ),
            append_log=lambda message: self._append_log(message),
            dialog_parent=lambda: self,
            is_shutdown_requested=lambda: self._shutdown_requested,
            is_loading_config=lambda: self._loading_config_to_ui,
            is_install_running=lambda: self._litellm_install_running(),
            is_task_running=lambda: self._task_running,
            load_translator_config=lambda: self.state.load_translator_config(),
            open_provider_keys=lambda provider: self._open_litellm_provider_key_dialog(
                provider
            ),
            start_install=lambda: self._start_litellm_install_from_page(),
            on_providers_changed=lambda selected="": (
                self._populate_litellm_keys_provider_combo(selected=selected)
            ),
            on_backend_gating=lambda backend: self._apply_litellm_host_gating(backend),
            environment=lambda: os.environ,
            load_api_key=lambda provider: self._host_load_provider_api_key(provider),
            load_key_store=lambda provider: load_provider_key_store(provider),
            message_information=lambda title, text: message_box_information(
                self, title, text
            ),
            message_warning=lambda title, text: message_box_warning(
                self, title, text
            ),
            message_question=lambda title, text, **kwargs: message_box_question(
                self, title, text, **kwargs
            ),
            create_provider_catalog_worker=lambda: LiteLLMProviderCatalogWorker(self),
            create_model_catalog_worker=lambda provider, api_key, custom_providers: (
                LiteLLMModelCatalogWorker(
                    provider,
                    api_key=api_key,
                    parent=self,
                    custom_providers=custom_providers,
                )
            ),
            create_version_worker=lambda: LiteLLMVersionWorker(self),
            create_connection_worker=lambda model, api_key, custom_providers, identity: (
                LiteLLMConnectionTestWorker(
                    model,
                    api_key,
                    self,
                    custom_providers=custom_providers,
                    operation_identity=identity,
                )
            ),
            create_warmup_worker=lambda: LiteLLMModuleWarmupWorker(self),
            create_custom_provider_dialog=lambda **kwargs: CustomLiteLLMProviderDialog(
                self, **kwargs
            ),
        )

    def _host_load_provider_api_key(self, provider: str) -> str:
        try:
            return str(load_provider_api_key(provider) or "")
        except ProviderCredentialStoreError:
            return ""

    def _start_litellm_install_from_page(self) -> tuple[bool, str]:
        controller = self._ensure_litellm_install_controller()
        if controller.is_running():
            return False, "正在安装"
        return controller.start_install()

    def _run_settings_immediate(self, action_id: str, payload) -> bool:
        if action_id == "manage_provider_keys":
            provider = str((payload or {}).get("provider") or "")
            return bool(self._open_litellm_provider_key_dialog(provider))
        if action_id == "install_litellm":
            self._on_install_litellm()
            return True
        if action_id == "probe_profile":
            return self._on_profile_probe(payload)
        if action_id == "list_profile_models":
            return self._on_profile_models(payload)
        if action_id == "migrate_model_config":
            return self._on_migrate_model_config()
        return False

    def _model_migration_busy(self) -> bool:
        return bool(
            self._task_running or self._cli_runner_is_active()
            or self._shutdown_requested or self._shutdown_confirmation_active
        )

    def _on_migrate_model_config(self) -> bool:
        """Preview the saved file and commit only after explicit confirmation."""
        from providers.model_config_migration import refusal_details
        from providers.model_routing_migration_store import migrate_config_file, read_config_migration_preview
        from .settings.model_migration import format_migration_preview, format_rollback_command
        from .user_copy import MODEL_MIGRATION_COPY

        if self._model_migration_busy():
            return False
        if self._config_tab_has_unsaved_changes():
            message_box_information(self, MODEL_MIGRATION_COPY["preview_title"], MODEL_MIGRATION_COPY["dirty"])
            return True
        config_file = self.state.config_path.absolute()
        game_root = self.state.get_game_root()
        work_mode = self._current_work_mode()
        sync = work_mode == WorkMode.SYNC_TRANSLATION
        execution = "sync" if sync else "gemini_batch"
        try:
            preview, source_fingerprint = read_config_migration_preview(config_file)
        except (ValueError, OSError, TypeError) as exc:
            _, action = refusal_details(exc)
            message_box_warning(self, MODEL_MIGRATION_COPY["refused_title"], action)
            return True
        if preview.status == "already_current":
            self._load_config_to_ui()
            self._refresh_translation_target_choices()
            message_box_information(
                self, MODEL_MIGRATION_COPY["preview_title"], MODEL_MIGRATION_COPY["already_current"],
            )
            return True
        if message_box_question(
            self, MODEL_MIGRATION_COPY["preview_title"],
            format_migration_preview(config_file, preview.config, execution=execution),
            yes_text=MODEL_MIGRATION_COPY["confirm"], default="no",
        ) != "yes":
            return True
        if (
            self._model_migration_busy()
            or self.state.config_path.absolute() != config_file
            or self.state.get_game_root() != game_root
            or self._current_work_mode() != work_mode
            or self._config_tab_has_unsaved_changes()
        ):
            message_box_warning(
                self, MODEL_MIGRATION_COPY["refused_title"], MODEL_MIGRATION_COPY["context_changed"],
            )
            return True

        try:
            report = migrate_config_file(config_file, expected_fingerprint=source_fingerprint)
        except (ValueError, OSError, TypeError) as exc:
            _, action = refusal_details(exc)
            message_box_warning(self, MODEL_MIGRATION_COPY["refused_title"], action)
            return True

        routing = preview.config["model_routing"]
        profile_id = routing["legacy_entrypoints"]["sync_profile_id" if sync else "batch_profile_id"]
        self._translation_target = {"profile_id": profile_id, "strategy": execution}
        shell, rollback_command = format_rollback_command(
            self.state.get_tool_root(), config_file, report["report_path"],
        )
        receipt = MODEL_MIGRATION_COPY["success"].format(
            model=routing["profiles"][profile_id]["model"], strategy=strategy_label(execution), shell=shell,
            backup=report["backup_path"], report=report["report_path"], command=rollback_command,
        )
        try:
            self._load_config_to_ui()
            self._refresh_translation_target_choices()
            self._invalidate_task_readiness()
            self._sync_readiness_display()
        except (OSError, RuntimeError, ValueError):
            receipt = f"{MODEL_MIGRATION_COPY['refresh_failed']}\n\n{receipt}"
        message_box_information(self, MODEL_MIGRATION_COPY["success_title"], receipt)
        return True

    def _on_profile_models(self, payload) -> bool:
        """Fetch the saved connection through CLI without querying a stale draft."""

        profile_id = str((payload or {}).get("profile_id") or "")
        if not profile_id:
            message_box_information(self, "无法拉取模型", "请先选择一个 ModelProfile。")
            return True
        page = self._profiles_page()
        from providers import profile_model_catalog
        from gui_qt.user_copy import MODEL_PROFILES_PAGE_COPY

        saved = self.state.load_translator_config().get("model_routing") or {}
        current = (page.collect().get("model_routing") or {}) if page is not None else saved
        identity = profile_model_catalog.connection_identity(current, profile_id)
        if identity != profile_model_catalog.connection_identity(saved, profile_id):
            message_box_information(
                self, "请先保存连接", MODEL_PROFILES_PAGE_COPY["model_catalog_save_connection"],
            )
            return True
        if page is not None:
            page.set_model_catalog_running(True)
        self._profile_models_profile_id = profile_id
        self._profile_models_connection_id = identity
        self._append_log(f"=== 正在拉取模型目录：{profile_id} ===\n")
        self._start_cli_command(
            CommandKind.PROFILE_MODELS,
            self.state.get_batch_script_path(),
            [
                "profiles-list-models",
                "--profile",
                profile_id,
                "--output",
                "json",
                "--non-interactive",
            ],
        )
        return True

    def _on_profile_probe(self, payload) -> bool:
        """Confirm and run one bounded capability probe through the CLI."""
        profile_id = str((payload or {}).get("profile_id") or "")
        if not profile_id:
            message_box_information(self, "无法测试", "请先选择一个 ModelProfile。")
            return True
        reply = message_box_question(
            self,
            "确认能力探测",
            f"将对 ModelProfile「{profile_id}」发起恰好 1 次真实 Provider 请求，"
            "可能产生少量费用。\n\n"
            "探测分别报告鉴权、同步生成、结构化输出、reasoning 与 usage；"
            "Batch/embedding 只显示声明能力，不会提交 Batch 任务。是否继续？",
            yes_text="开始探测",
            no_text="取消",
            default="no",
        )
        if reply != "yes":
            return True

        from providers.model_capability_probe import BILLABLE_ACK_TOKEN

        page = self._profiles_page()
        if page is not None:
            page.set_probe_running(True)
        self._append_log(f"=== 正在探测 ModelProfile 能力：{profile_id} ===\n")
        self._start_cli_command(
            CommandKind.PROFILE_PROBE,
            self.state.get_batch_script_path(),
            [
                "profiles-probe",
                "--profile",
                profile_id,
                "--acknowledge-billable-request",
                BILLABLE_ACK_TOKEN,
                "--output",
                "json",
                "--non-interactive",
            ],
        )
        return True

    def _apply_litellm_host_gating(self, backend: str = "") -> None:
        """Cross-page gating that cannot live on the LiteLLM page."""
        if getattr(self, "_updating_litellm_gating", False):
            return
        self._updating_litellm_gating = True
        try:
            backend = backend or self._selected_sync_backend()
            self._apply_gemini_sync_model_gating(backend)
            if hasattr(self, "translate_btn") and not self._loading_config_to_ui:
                self._set_task_running(self._task_running)
            self._refresh_litellm_install_action_gating()
        finally:
            self._updating_litellm_gating = False

    def _apply_gemini_sync_model_gating(self, backend: str = "") -> None:
        """Disable the Gemini sync-model combo while LiteLLM is the sync backend."""
        backend = backend or self._selected_sync_backend()
        allowed = backend == "gemini"
        tooltip = (
            "当前同步后端为 LiteLLM；切回 Gemini 后可选择此模型。"
            if backend == "litellm"
            else ""
        )
        page = self._models_page()
        if page is not None:
            page.set_gemini_sync_allowed(allowed, tooltip=tooltip)
            return
        combo = self._settings_widget("sync_model_combo")
        set_enabled = getattr(combo, "setEnabled", None)
        if not callable(set_enabled):
            return
        set_enabled(allowed)
        set_tip = getattr(combo, "setToolTip", None)
        if callable(set_tip):
            set_tip(tooltip)

    def _delegate_litellm_page(self, method_name: str, *args, **kwargs):
        page = self._litellm_page()
        if page is None:
            if method_name == "_selected_sync_backend":
                return "gemini"
            if method_name in {
                "_litellm_model_text",
                "_litellm_provider_combo_value",
                "_current_litellm_provider",
                "_litellm_saved_key_message",
            }:
                return ""
            if method_name == "_custom_provider_entries":
                return []
            if method_name == "_reserved_custom_provider_ids":
                return frozenset()
            return None
        return getattr(page, method_name)(*args, **kwargs)

    def _selected_sync_backend(self, *args, **kwargs):
        page = self._litellm_page()
        if page is not None:
            return page._selected_sync_backend()
        combo = self._settings_widget("sync_backend_combo")
        if combo is None:
            return "gemini"
        value = combo.currentData()
        return value if value in {"gemini", "litellm"} else "gemini"

    def _litellm_model_text(self, *args, **kwargs):
        return self._delegate_litellm_page("_litellm_model_text", *args, **kwargs)

    def _litellm_provider_combo_value(self, *args, **kwargs):
        return self._delegate_litellm_page("_litellm_provider_combo_value", *args, **kwargs)

    def _current_litellm_provider(self, *args, **kwargs):
        return self._delegate_litellm_page("_current_litellm_provider", *args, **kwargs)

    def _refresh_litellm_catalog_status(self, *args, **kwargs):
        return self._delegate_litellm_page("_refresh_litellm_catalog_status", *args, **kwargs)

    def _flush_litellm_model_selection_save(self, *args, **kwargs):
        return self._delegate_litellm_page("_flush_litellm_model_selection_save", *args, **kwargs)

    def _litellm_saved_key_message(self, *args, **kwargs):
        return self._delegate_litellm_page("_litellm_saved_key_message", *args, **kwargs)

    def _custom_provider_entries(self, *args, **kwargs):
        return self._delegate_litellm_page("_custom_provider_entries", *args, **kwargs)

    def _reserved_custom_provider_ids(self, *args, **kwargs):
        return self._delegate_litellm_page("_reserved_custom_provider_ids", *args, **kwargs)

    def _selected_custom_provider(self, *args, **kwargs):
        return self._delegate_litellm_page("_selected_custom_provider", *args, **kwargs)

    def _after_custom_providers_changed(self, *args, **kwargs):
        return self._delegate_litellm_page("_after_custom_providers_changed", *args, **kwargs)

    def _refresh_litellm_credential_status(self, *args, **kwargs):
        return self._delegate_litellm_page("_refresh_litellm_credential_status", *args, **kwargs)

    def _refresh_litellm_version_label(self):
        page = self._litellm_page()
        if page is not None:
            page.refresh_version_label()

    def _start_litellm_module_warmup(self, *args, **kwargs):
        return self._delegate_litellm_page("_start_litellm_module_warmup", *args, **kwargs)


    def _detach_litellm_module_warmup(self, *args, **kwargs):
        return self._delegate_litellm_page("_detach_litellm_module_warmup", *args, **kwargs)

    def _on_check_litellm_version(self, *args, **kwargs):
        return self._delegate_litellm_page("_on_check_litellm_version", *args, **kwargs)

    def _on_refresh_litellm_models(self, *args, **kwargs):
        return self._delegate_litellm_page("_on_refresh_litellm_models", *args, **kwargs)


    def _on_sync_backend_changed(self, _index: int = -1) -> None:
        page = self._litellm_page()
        if page is not None:
            page._on_sync_backend_changed(_index)

    def _on_browse_renpy_sdk_dir(self, line_edit: QLineEdit) -> None:
        current = line_edit.text().strip()
        start_dir = current or str(
            self.state.get_workspace_root()
            or self.state.get_game_root()
            or self.state.get_tool_root()
        )
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择 Ren'Py SDK 目录（应包含 renpy.py）",
            start_dir,
        )
        if not directory:
            return
        from translator_runtime import is_renpy_sdk_dir

        path_text = canonical_abs_path(directory)
        if not is_renpy_sdk_dir(path_text):
            reply = message_box_question(
                self,
                "目录可能不是 Ren'Py SDK",
                f"所选目录未发现 renpy.py：\n{path_text}\n\n仍要填入吗？",
                yes_text="是",
                no_text="否",
                default="no",
            )
            if reply != "yes":
                return
        line_edit.setText(path_text)
        self.statusBar().showMessage(f"已填入 Ren'Py SDK：{path_text}", 5000)

    def _on_download_recommended_sdk(self, line_edit: QLineEdit) -> None:
        """Explicit opt-in download of the tool-maintained official SDK build."""
        from execution.renpy_sdk_install import (
            default_sdk_target,
            format_size_mib,
            recommended_sdk,
        )

        worker = getattr(self, "_sdk_install_worker", None)
        if worker is not None and worker.isRunning():
            worker.request_cancel()
            worker.requestInterruption()
            self.statusBar().showMessage("正在取消 SDK 下载…", 4000)
            self._append_log("用户取消推荐 SDK 下载")
            return

        from execution.renpy_sdk_install import existing_valid_sdk

        spec = recommended_sdk()
        workspace = self.state.get_workspace_root()
        default_target = default_sdk_target(workspace)
        current_text = line_edit.text().strip()
        target_text = current_text or str(default_target)

        # Already-configured or existing-on-disk SDK: never re-download.
        existing = existing_valid_sdk(current_text) or existing_valid_sdk(target_text)
        if existing is not None:
            line_edit.setText(canonical_abs_path(str(existing)))
            message_box_information(
                self,
                "已有有效 SDK",
                (
                    f"已检测到有效 Ren'Py SDK，不会重复下载：\n{existing}\n\n"
                    "请继续使用「浏览…」或「查找 SDK」切换路径；"
                    "仅在需要全新安装到其它空目录时再下载。"
                ),
            )
            self.statusBar().showMessage(f"已有有效 SDK，跳过下载：{existing}", 6000)
            self._append_log(f"跳过推荐 SDK 下载（已有有效目录）：{existing}")
            return

        reply = message_box_question(
            self,
            "下载推荐 Ren'Py SDK",
            (
                f"将从 {spec.source_label} 下载固定推荐版本（不会使用其它 URL）：\n\n"
                f"版本：{spec.version}\n"
                f"来源：{spec.url}\n"
                f"预计大小：约 {format_size_mib(spec.size_bytes)}\n"
                f"SHA-256：{spec.sha256}\n"
                f"目标目录：{target_text}\n\n"
                "下载到临时文件并校验后再解压；失败不会破坏已选工作区。\n"
                "目标目录若已是有效 SDK 将直接复用、不会联网。\n"
                "是否继续？"
            ),
            yes_text="继续",
            no_text="取消",
            default="no",
        )
        if reply != "yes":
            return

        from gui_qt.workers.sdk_install_worker import SdkInstallWorker

        worker = SdkInstallWorker(
            Path(target_text),
            workspace_root=workspace,
            game_root=self.state.get_game_root(),
            persist_config=True,
            parent=self,
        )
        self._sdk_install_worker = worker
        self._sdk_install_line_edit = line_edit
        download_btn = getattr(self, "_prepare_renpy_sdk_download_btn", None)
        if download_btn is not None:
            download_btn.setText("取消下载")
            download_btn.setEnabled(True)
        self.statusBar().showMessage("正在下载推荐 Ren'Py SDK…（可再次点击按钮取消）", 0)
        self._append_log(
            f"开始下载推荐 SDK {spec.version} → {target_text}（官方来源，已确认）"
        )
        worker.progress.connect(self._on_sdk_install_progress)
        worker.completed.connect(self._on_sdk_install_completed)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_sdk_install_progress(self, phase: str, current: int, total: int) -> None:
        if phase == "download" and total > 0:
            pct = min(100, int(100 * current / total))
            self.statusBar().showMessage(f"SDK 下载中… {pct}%（可点「取消下载」）", 0)
        elif phase == "extract":
            self.statusBar().showMessage(f"SDK 解压中… {current}/{total}", 0)

    def _on_sdk_install_completed(self, result: object) -> None:
        from execution.renpy_sdk_install import SdkInstallResult

        self._sdk_install_worker = None
        if self._shutdown_requested:
            return
        download_btn = getattr(self, "_prepare_renpy_sdk_download_btn", None)
        if download_btn is not None:
            download_btn.setText("下载推荐 SDK…")
            download_btn.setEnabled(True)
        if not isinstance(result, SdkInstallResult):
            self.statusBar().showMessage("SDK 安装返回未知结果。", 6000)
            return
        self._append_log(result.message)
        if result.cancelled:
            self.statusBar().showMessage(result.message, 6000)
            return
        if result.ok and result.sdk_dir is not None:
            line_edit = getattr(self, "_sdk_install_line_edit", None)
            if line_edit is not None:
                line_edit.setText(canonical_abs_path(str(result.sdk_dir)))
            self.statusBar().showMessage(result.message, 8000)
        else:
            message_box_warning(self, "SDK 未配置", result.message)
            self.statusBar().showMessage(result.message, 8000)

    def _cancel_sdk_install_worker(self) -> None:
        """Request SDK cancellation without discarding its running QThread."""
        worker = getattr(self, "_sdk_install_worker", None)
        if worker is None:
            return
        if worker.isRunning():
            worker.request_cancel()
            worker.requestInterruption()

    def _configure_shutdown_coordinator(self) -> None:
        """Register application-owned work without materializing lazy pages."""
        coordinator = self._shutdown_coordinator
        coordinator.register_callbacks(
            "workbench_task",
            "当前工作台任务",
            is_active=self._main_task_active_for_shutdown,
            request_shutdown=self._request_main_task_shutdown,
        )
        coordinator.register_callbacks(
            "background_threads",
            "后台下载、检查或列表任务",
            is_active=lambda: bool(self._owned_background_threads()),
            request_shutdown=self._request_background_threads_shutdown,
        )
        coordinator.register_callbacks(
            "context_status",
            "上下文状态扫描",
            is_active=lambda: getattr(self, "_context_library_status_job", None)
            is not None,
            request_shutdown=self._request_context_status_shutdown,
            confirm_on_close=False,
        )
        coordinator.register_callbacks(
            "optional_feature_install",
            "可选功能安装",
            is_active=self._optional_feature_install_active,
            request_shutdown=self._request_optional_feature_install_shutdown,
        )
        coordinator.settled.connect(self._on_shutdown_settled)
        coordinator.stalled.connect(self._on_shutdown_stalled)
        coordinator.cancellation_failed.connect(self._on_shutdown_cancel_failed)

    def _cli_runner_is_active(self) -> bool:
        """Return whether the runner still owns an unfinished invocation."""
        runner = getattr(self, "runner", None)
        if runner is None:
            return False
        is_active = getattr(runner, "is_active", None)
        if not callable(is_active):
            is_active = getattr(runner, "is_running", None)
        try:
            # Permissive mocks/proxies are not evidence of a real process.
            return bool(callable(is_active) and is_active() is True)
        except RuntimeError:
            return False

    def _main_task_active_for_shutdown(self) -> bool:
        return bool(
            self._task_running or self._cli_runner_is_active()
        )

    def _request_main_task_shutdown(self) -> None:
        """Stop the foreground CLI task without waiting in the UI thread."""
        runner = getattr(self, "runner", None)
        runner_active = self._cli_runner_is_active()
        if runner is not None:
            if runner_active:
                request_stop = getattr(runner, "request_stop", None)
                if callable(request_stop):
                    request_stop()
                else:
                    runner.kill()

        if not runner_active and self._task_running:
            self._active_command = ""
            self._set_task_running(False)

    def _owned_background_threads(self) -> tuple[QThread, ...]:
        """Return running descendant threads not represented by foreground chrome."""
        try:
            threads = self.findChildren(QThread)
        except RuntimeError:
            return ()
        # The LiteLLM module warmup import is local, not user-cancellable and
        # fully owned by the settings page; it must not gate window shutdown
        # with a confirmation dialog.  Retired workers are already detached
        # and only kept alive until their import finishes.
        warmup_worker = getattr(self._litellm_page(), "_litellm_module_warmup_worker", None)
        retired_workers = _RETIRED_LITELLM_WARMUP_WORKERS
        active: list[QThread] = []
        for thread in threads:
            try:
                if not thread.isRunning():
                    continue
            except RuntimeError:
                continue
            if thread is warmup_worker or thread in retired_workers:
                continue
            active.append(thread)
        return tuple(active)

    def _request_background_threads_shutdown(self) -> None:
        for thread in self._owned_background_threads():
            for method_name in ("request_cancel", "request_stop"):
                method = getattr(thread, method_name, None)
                if callable(method):
                    method()
                    break
            thread.requestInterruption()

    def _optional_feature_controllers(self) -> tuple[OptionalFeatureInstallController, ...]:
        return tuple(
            controller
            for controller in (
                getattr(self, "_litellm_install", None),
                getattr(self, "_relation_analyzer_install", None),
            )
            if controller is not None
        )

    def _optional_feature_install_active(self) -> bool:
        return any(
            controller.is_running()
            for controller in self._optional_feature_controllers()
        )

    def _request_optional_feature_install_shutdown(self) -> None:
        for controller in self._optional_feature_controllers():
            if not controller.is_running():
                continue
            request_stop = getattr(controller, "request_stop", None)
            if callable(request_stop):
                request_stop()

    def _request_context_status_shutdown(self) -> None:
        self._context_library_status_pending_base = ""
        job = getattr(self, "_context_library_status_job", None)
        request_cancel = getattr(job, "request_cancel", None)
        if callable(request_cancel):
            request_cancel()

    def _confirm_active_tasks_before_close(self, labels: tuple[str, ...]) -> bool:
        if not labels:
            return True
        message = QMessageBox(self)
        message.setIcon(QMessageBox.Icon.Warning)
        message.setWindowTitle(APP_SHUTDOWN_COPY["active_title"])
        message.setText(APP_SHUTDOWN_COPY["active_heading"])
        task_lines = "\n".join(f"• {label}" for label in labels)
        message.setInformativeText(
            f"{task_lines}\n\n{APP_SHUTDOWN_COPY['active_detail']}"
        )
        stop_btn = message.addButton(
            APP_SHUTDOWN_COPY["confirm"],
            QMessageBox.ButtonRole.DestructiveRole,
        )
        cancel_btn = message.addButton(
            APP_SHUTDOWN_COPY["cancel"],
            QMessageBox.ButtonRole.RejectRole,
        )
        message.setDefaultButton(cancel_btn)
        self._shutdown_confirmation_active = True
        try:
            message.exec()
            confirmed = message.clickedButton() is stop_btn
        finally:
            self._shutdown_confirmation_active = False

        deferred_workflow_step = bool(
            getattr(self, "_workflow_step_deferred_for_close_confirmation", False)
        )
        self._workflow_step_deferred_for_close_confirmation = False
        if (
            not confirmed
            and deferred_workflow_step
            and not self._shutdown_requested
            and self._workflow is not None
        ):
            QTimer.singleShot(0, self._run_workflow_current_step)
        return confirmed

    def _on_shutdown_settled(self) -> None:
        if not self._shutdown_requested:
            return
        self._shutdown_close_ready = True
        QTimer.singleShot(0, self.close)

    def _on_shutdown_stalled(self, labels: object) -> None:
        task_labels = tuple(str(label) for label in (labels or ()))
        suffix = f"（{'、'.join(task_labels)}）" if task_labels else ""
        message = f"{APP_SHUTDOWN_COPY['stalled']}{suffix}"
        self._append_log(message)
        self.statusBar().showMessage(message, 0)

    def _on_shutdown_cancel_failed(self, label: str, error: str) -> None:
        self._append_log(f"停止 {label} 时出错：{error}")

    def _lock_ui_for_shutdown(self) -> None:
        """Prevent new user work after the user confirmed application exit."""
        panel = self.__dict__.get("_games_registry_panel")
        request_panel_shutdown = getattr(panel, "request_shutdown", None)
        if callable(request_panel_shutdown):
            request_panel_shutdown()
        queue_panel = getattr(self, "_queue_task_center", None)
        request_queue_shutdown = getattr(queue_panel, "request_shutdown", None)
        if callable(request_queue_shutdown):
            request_queue_shutdown()
        try:
            self.setEnabled(False)
        except RuntimeError:
            # Helper tests may construct a Python-only MainWindow wrapper.
            pass

    def closeEvent(self, event) -> None:  # noqa: N802
        coordinator = getattr(self, "_shutdown_coordinator", None)
        if getattr(self, "_shutdown_close_ready", False):
            # A completion callback may have started follow-up work in the same
            # event-loop turn. Re-check before accepting the terminal close.
            active_labels = coordinator.active_labels() if coordinator is not None else ()
            if not active_labels:
                self._stop_sidebar_animation()
                self._stop_page_transition()
                super().closeEvent(event)
                return
            self._shutdown_close_ready = False
            event.ignore()
            self.statusBar().showMessage(APP_SHUTDOWN_COPY["stopping"], 0)
            if not coordinator.in_progress:
                coordinator.begin(timeout_ms=10_000)
            return
        if coordinator is not None and coordinator.in_progress:
            event.ignore()
            self.statusBar().showMessage(APP_SHUTDOWN_COPY["stopping"], 0)
            return
        # Same unsaved-settings gate as leaving the Settings tab: closing the
        # window must not silently drop translator_config edits.
        if not self._confirm_unsaved_config_before_close():
            event.ignore()
            return
        if coordinator is None:
            self._stop_sidebar_animation()
            self._stop_page_transition()
            super().closeEvent(event)
            return
        active_labels = coordinator.active_labels()
        confirmation_labels = (
            coordinator.active_labels(for_confirmation=True) if active_labels else ()
        )
        if confirmation_labels and not self._confirm_active_tasks_before_close(confirmation_labels):
            event.ignore()
            return
        self._shutdown_requested = True
        self._detach_litellm_module_warmup()
        if active_labels:
            event.ignore()
            self._lock_ui_for_shutdown()
            self.statusBar().showMessage(APP_SHUTDOWN_COPY["stopping"], 0)
            coordinator.begin(timeout_ms=10_000)
            return
        self._stop_sidebar_animation()
        self._stop_page_transition()
        super().closeEvent(event)

    def _on_find_renpy_sdk_dir(self, line_edit: QLineEdit) -> None:
        from translator_runtime import discover_renpy_sdk_candidates

        game_root = self.state.get_game_root()
        workspace_root = self.state.get_workspace_root()
        # Explicit user-selected roots only — no tool parent / CWD inference (#245/#246).
        search_roots: list[str] = []
        if workspace_root is not None:
            search_roots.append(str(workspace_root))
        if game_root is not None:
            search_roots.append(str(game_root))
        candidates = discover_renpy_sdk_candidates(
            search_roots=search_roots or None,
            include_runtime_defaults=False,
        ) if search_roots else []
        if not candidates:
            roots_hint = []
            if workspace_root is not None:
                roots_hint.append(f"工作区：{workspace_root}")
            if game_root is not None:
                roots_hint.append(f"当前项目：{game_root}")
            if not roots_hint:
                roots_hint.append("（尚未设置工作区或项目；请先接入工作区或指定项目）")
            message_box_information(
                self,
                "未找到 Ren'Py SDK",
                "在已选工作区 / 当前项目下未找到包含 renpy.py 的 Ren'Py SDK。\n\n"
                "已搜索：\n- "
                + "\n- ".join(roots_hint)
                + "\n\n不会扫描工具安装目录的上一级。"
                "\n可安装 SDK 后重试，或点「浏览…」手动选择，"
                "或使用「下载推荐 SDK…」。",
            )
            return

        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            labels = [canonical_abs_path(path) for path in candidates]
            chosen_label, ok = input_dialog_item(
                self,
                "选择 Ren'Py SDK",
                f"找到 {len(labels)} 个候选（已按版本优先排序）：",
                labels,
                0,
                False,
            )
            if not ok or not chosen_label:
                return
            chosen = chosen_label

        line_edit.setText(canonical_abs_path(chosen))
        self._notify_status(f"已填入查找到的 Ren'Py SDK：{chosen}", duration_ms=4000, toast=True)
        self._append_log(f"查找 Ren'Py SDK：已选择 {chosen}")

    def _configure_editable_model_combo(self, combo: NoWheelComboBox) -> None:
        """Use the combo's own drop-down alongside free model entry."""
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)

    def _gemini_catalog_list_values(self, widget: QWidget) -> list[str]:
        return gemini_catalog_list_values(widget)

    def _set_gemini_catalog_list_values(self, widget: QWidget, values: object) -> None:
        set_gemini_catalog_list_values(widget, values)

    def _refresh_gemini_model_checklist(
        self,
        widget: QListWidget | None = None,
        *,
        selected: object | None = None,
        config: dict | None = None,
    ) -> None:
        """Rebuild checklist rows from the current Gemini catalog."""
        if widget is None:
            widgets = getattr(self, "_advanced_setting_widgets", {})
            candidate = widgets.get("model_rotation_models")
            widget = candidate if isinstance(candidate, QListWidget) else None
        if widget is None:
            return
        if selected is None:
            selected = self._gemini_model_checklist_values(widget)
        if config is None:
            try:
                loaded = self.state.load_translator_config()
                config = loaded if isinstance(loaded, dict) else {}
            except Exception:
                config = {}
        refresh_gemini_model_checklist(
            widget,
            models=allowed_gemini_rotation_models(config),
            selected=selected,
        )

    def _gemini_model_checklist_values(self, widget: QListWidget) -> list[str]:
        return gemini_model_checklist_values(widget)

    def _set_gemini_model_checklist_values(
        self,
        widget: QListWidget,
        values: object,
    ) -> None:
        set_gemini_model_checklist_values(widget, values)

    def _on_model_rotation_enabled_toggled(self, checked: bool) -> None:
        widgets = getattr(self, "_advanced_setting_widgets", {})
        checklist = widgets.get("model_rotation_models")
        if checklist is not None:
            checklist.setEnabled(bool(checked))

    def _build_log_tab(self) -> None:
        tab = QWidget()
        tab.setObjectName("diagnostics_tab")
        self._diagnostics_tab = tab
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 16, 12, 12)
        layout.setSpacing(12)

        diag_hint = QLabel(
            "查看当前任务的上下文、复现命令、任务记录与原始命令输出。"
        )
        self.diagnostics_hint_label = diag_hint
        diag_hint.setWordWrap(True)
        diag_hint.setObjectName("config_hint_label")
        diag_hint.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout.addWidget(diag_hint)

        self.diagnostics_action_panel = FlowButtonBar(spacing=8, row_spacing=8)
        self.diagnostics_action_panel.setObjectName("diagnostics_action_panel")
        diagnostics_action_panel = self.diagnostics_action_panel

        self.refresh_diagnostics_btn = QPushButton("刷新上下文")
        self.refresh_diagnostics_btn.setObjectName("secondary_btn")
        self.refresh_diagnostics_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.refresh_diagnostics_btn.clicked.connect(
            lambda: self._refresh_diagnostics_context(force=True)
        )
        diagnostics_action_panel.add_widget(
            self.refresh_diagnostics_btn,
            min_width=108,
        )
        self.sugarcube_batch_preflight_btn = QPushButton(
            TRANSLATION_PREFLIGHT_COPY["sugarcube_batch_title"],
        )
        self.sugarcube_batch_preflight_btn.setObjectName("secondary_btn")
        self.sugarcube_batch_preflight_btn.clicked.connect(self._start_sugarcube_batch_preflight)
        self.sugarcube_batch_preflight_btn.hide()
        diagnostics_action_panel.add_widget(self.sugarcube_batch_preflight_btn, min_width=120)
        self.sugarcube_batch_remote_btn = QPushButton(SUGARCUBE_BATCH_COPY["title"])
        self.sugarcube_batch_remote_btn.setObjectName("secondary_btn")
        self.sugarcube_batch_remote_btn.clicked.connect(self._start_sugarcube_batch_operation)
        self.sugarcube_batch_remote_btn.hide()
        diagnostics_action_panel.add_widget(self.sugarcube_batch_remote_btn, min_width=120)

        self.compare_variants_btn = QPushButton("翻译 A/B 对比")
        self.compare_variants_btn.setObjectName("secondary_btn")
        self.compare_variants_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.compare_variants_btn.setToolTip(
            "用同一批 manifest chunk 并排比较多个配置变体的同步译文，不会写回游戏文件。"
        )
        self.compare_variants_btn.clicked.connect(self._on_run_compare_variants)
        self.compare_variants_btn.setEnabled(False)
        diagnostics_action_panel.add_widget(
            self.compare_variants_btn,
            min_width=120,
        )

        # P2b: glossary merge primary entry is workbench · 关键词; keep attribute for
        # enable helpers but do not place a diagnostics toolbar button.
        self.keyword_merge_btn = QPushButton(KEYWORD_CANDIDATE_COPY["merge_action"])
        self.keyword_merge_btn.setObjectName("secondary_btn")
        self.keyword_merge_btn.setVisible(False)
        self.keyword_merge_btn.setEnabled(False)
        self.keyword_merge_btn.clicked.connect(self._on_open_keyword_merge)

        self.clear_log_btn = QPushButton("清空日志")
        self.clear_log_btn.setObjectName("secondary_btn")
        self.clear_log_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.clear_log_btn.clicked.connect(self._on_clear_log)
        diagnostics_action_panel.add_widget(self.clear_log_btn, min_width=108)

        self.diagnostics_log_toggle_btn = QPushButton(
            DIAGNOSTICS_LOG_COPY["show_action"]
        )
        self.diagnostics_log_toggle_btn.setObjectName("secondary_btn")
        self.diagnostics_log_toggle_btn.setCheckable(True)
        self.diagnostics_log_toggle_btn.setAccessibleName(
            DIAGNOSTICS_LOG_COPY["show_action"]
        )
        self.diagnostics_log_toggle_btn.setToolTip(
            DIAGNOSTICS_LOG_COPY["toggle_hint"]
        )
        self.diagnostics_log_toggle_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.diagnostics_log_toggle_btn.clicked.connect(
            self._on_diagnostics_log_toggle_clicked
        )
        diagnostics_action_panel.add_widget(
            self.diagnostics_log_toggle_btn,
            min_width=132,
        )
        diagnostics_action_panel.finish_setup()
        layout.addWidget(diagnostics_action_panel)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setObjectName("diagnostics_splitter")
        splitter.setChildrenCollapsible(False)
        self.diagnostics_splitter = splitter

        self.diagnostics_inner_tabs = NoWheelTabWidget()
        self.diagnostics_inner_tabs.setObjectName("diagnostics_inner_tabs")
        self.diagnostics_inner_tabs.tabBar().setFocusPolicy(
            Qt.FocusPolicy.StrongFocus
        )

        context_tab = QWidget()
        context_tab.setObjectName("diagnostics_context_page")
        self._style_themed_surface(context_tab)
        context_outer = QVBoxLayout(context_tab)
        context_outer.setContentsMargins(0, 0, 0, 0)
        context_scroll = QScrollArea()
        context_scroll.setObjectName("diagnostics_context_scroll")
        context_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._style_themed_surface(context_scroll)
        context_scroll.setWidgetResizable(True)
        context_scroll.setFrameShape(QFrame.Shape.NoFrame)
        context_scroll.viewport().setObjectName("diagnostics_context_viewport")
        self._style_themed_surface(context_scroll.viewport())
        context_content = QWidget()
        context_content.setObjectName("diagnostics_context_content")
        self._style_themed_surface(context_content)
        context_layout = QVBoxLayout(context_content)
        context_layout.setContentsMargins(12, 12, 12, 12)
        context_layout.setSpacing(12)

        self.diagnostics_status_label = StatusBadge("diagnostics_status_label")
        context_layout.addWidget(self.diagnostics_status_label)
        self.diagnostics_message_label = QLabel()
        self.diagnostics_message_label.setWordWrap(True)
        self.diagnostics_message_label.setObjectName("summary_body_label")
        context_layout.addWidget(self.diagnostics_message_label)

        facts_frame = QFrame()
        facts_frame.setObjectName("diagnostics_facts_frame")
        facts_layout = QVBoxLayout(facts_frame)
        facts_layout.setContentsMargins(12, 12, 12, 12)
        self.diagnostics_facts_label = QLabel()
        self.diagnostics_facts_label.setWordWrap(True)
        self.diagnostics_facts_label.setObjectName("diagnostics_facts_label")
        facts_layout.addWidget(self.diagnostics_facts_label)
        context_layout.addWidget(facts_frame)

        paths_header = QLabel("报告与数据文件")
        paths_header.setObjectName("diagnostics_section_label")
        context_layout.addWidget(paths_header)
        self.diagnostics_paths_host = QWidget()
        self.diagnostics_paths_layout = QVBoxLayout(self.diagnostics_paths_host)
        self.diagnostics_paths_layout.setContentsMargins(0, 0, 0, 0)
        self.diagnostics_paths_layout.setSpacing(8)
        context_layout.addWidget(self.diagnostics_paths_host)
        context_layout.addStretch()
        context_scroll.setWidget(context_content)
        context_outer.addWidget(context_scroll)
        self.diagnostics_inner_tabs.addTab(context_tab, "任务上下文")

        commands_tab = QWidget()
        commands_tab.setObjectName("diagnostics_commands_page")
        self._style_themed_surface(commands_tab)
        commands_outer = QVBoxLayout(commands_tab)
        commands_outer.setContentsMargins(0, 0, 0, 0)
        commands_scroll = QScrollArea()
        commands_scroll.setObjectName("diagnostics_commands_scroll")
        commands_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._style_themed_surface(commands_scroll)
        commands_scroll.setWidgetResizable(True)
        commands_scroll.setFrameShape(QFrame.Shape.NoFrame)
        commands_scroll.viewport().setObjectName("diagnostics_commands_viewport")
        self._style_themed_surface(commands_scroll.viewport())
        commands_content = QWidget()
        commands_content.setObjectName("diagnostics_commands_content")
        self._style_themed_surface(commands_content)
        commands_layout = QVBoxLayout(commands_content)
        commands_layout.setContentsMargins(12, 12, 12, 12)
        commands_layout.setSpacing(8)
        commands_hint = QLabel("复制后在终端运行；命令使用当前解释器与脚本路径。")
        commands_hint.setWordWrap(True)
        commands_hint.setObjectName("config_hint_label")
        commands_layout.addWidget(commands_hint)
        self.diagnostics_commands_host = QWidget()
        self.diagnostics_commands_layout = QVBoxLayout(self.diagnostics_commands_host)
        self.diagnostics_commands_layout.setContentsMargins(0, 0, 0, 0)
        self.diagnostics_commands_layout.setSpacing(8)
        commands_layout.addWidget(self.diagnostics_commands_host)
        commands_layout.addStretch()
        commands_scroll.setWidget(commands_content)
        commands_outer.addWidget(commands_scroll)
        self.diagnostics_inner_tabs.addTab(commands_tab, "命令参考")

        manifest_tab = QWidget()
        manifest_tab.setObjectName("diagnostics_manifest_page")
        self._style_themed_surface(manifest_tab)
        manifest_layout = QVBoxLayout(manifest_tab)
        manifest_layout.setContentsMargins(12, 12, 12, 12)
        manifest_layout.setSpacing(8)
        manifest_hint = QLabel("只读预览；大段条目明细已省略。")
        manifest_hint.setWordWrap(True)
        manifest_hint.setObjectName("config_hint_label")
        manifest_layout.addWidget(manifest_hint)
        self.diagnostics_manifest_preview = QTextEdit()
        self.diagnostics_manifest_preview.setReadOnly(True)
        self.diagnostics_manifest_preview.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.diagnostics_manifest_preview.setObjectName("diagnostics_manifest_preview")
        manifest_layout.addWidget(self.diagnostics_manifest_preview, 1)
        self.diagnostics_inner_tabs.addTab(manifest_tab, "任务记录")
        self.diagnostics_inner_tabs.currentChanged.connect(
            self._on_diagnostics_inner_tab_changed
        )

        splitter.addWidget(self.diagnostics_inner_tabs)

        log_panel = QWidget()
        log_panel.setObjectName("diagnostics_log_panel")
        self.diagnostics_log_panel = log_panel
        log_panel_layout = QVBoxLayout(log_panel)
        log_panel_layout.setContentsMargins(0, 4, 0, 0)
        log_panel_layout.setSpacing(8)
        log_title = QLabel(DIAGNOSTICS_LOG_COPY["section_label"])
        log_title.setObjectName("diagnostics_section_label")
        log_panel_layout.addWidget(log_title)
        self.diagnostics_log_empty_label = QLabel(
            DIAGNOSTICS_LOG_COPY["empty_state"]
        )
        self.diagnostics_log_empty_label.setWordWrap(True)
        self.diagnostics_log_empty_label.setAccessibleName(
            DIAGNOSTICS_LOG_COPY["empty_accessible_name"]
        )
        self.diagnostics_log_empty_label.setObjectName("config_hint_label")
        log_panel_layout.addWidget(self.diagnostics_log_empty_label)
        self.log_view = QTextEdit()
        self.log_view.document().contentsChanged.connect(
            self._on_diagnostics_log_document_changed
        )
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.log_view.setObjectName("log_view")
        self.log_view.setMinimumHeight(120)
        self._log_highlighter = LogHighlighter(
            self.log_view.document(),
            dark=self._effective_theme_is_dark(),
        )
        log_panel_layout.addWidget(self.log_view, 1)
        splitter.addWidget(log_panel)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.splitterMoved.connect(self._on_diagnostics_splitter_moved)
        log_panel.hide()
        self.diagnostics_log_empty_label.hide()
        self.log_view.hide()

        layout.addWidget(splitter, 1)
        self.tab_widget.addTab(tab, DIAGNOSTICS_LOG_COPY["tab_title"])
        self._update_diagnostics_log_content_state()

    def _on_diagnostics_inner_tab_changed(self, index: int) -> None:
        tabs = getattr(self, "diagnostics_inner_tabs", None)
        diag_tab = getattr(self, "_diagnostics_tab", None)
        if (
            tabs is None
            or diag_tab is None
            or not hasattr(self, "tab_widget")
            or self.tab_widget.currentWidget() is not diag_tab
        ):
            return
        self._animate_subpage_entrance(
            tabs.widget(index),
            outer_targets=(diag_tab,),
        )

    def _scroll_log_views_to_end(self) -> None:
        view = getattr(self, "log_view", None)
        if view is None or not hasattr(view, "verticalScrollBar"):
            return
        scrollbar = view.verticalScrollBar()
        if scrollbar is not None:
            scrollbar.setValue(scrollbar.maximum())

    def _focus_workbench_main_tab(self, *, special_route: str | None = None) -> None:
        """Switch the top-level shell to Workbench so prep progress is visible."""
        workbench = getattr(self, "_workbench_tab", None)
        if workbench is None or not hasattr(self, "tab_widget"):
            return
        if self.tab_widget.currentWidget() is not workbench:
            self.tab_widget.setCurrentWidget(workbench)
        if self.tab_widget.currentWidget() is workbench:
            self._set_shell_special_route(special_route)
            if hasattr(self, "workbench_stack"):
                self.workbench_stack.setVisible(special_route is None)
            self._sync_shell_nav_selection()

    def _show_workbench_log_drawer(self) -> None:
        """Compatibility hook: logs now live only on the diagnostics page."""
        self._scroll_log_views_to_end()

    def _diagnostics_log_has_content(self) -> bool:
        """Return the cached non-whitespace state of rendered and queued output."""
        return bool(
            getattr(self, "_diagnostics_log_content_present", False)
            or getattr(self, "_pending_log_content_present", False)
        )

    def _on_diagnostics_log_document_changed(self) -> None:
        """Refresh cached content state after external document edits.

        Normal runner output and clear operations update the cache directly and
        suppress this callback. The scan here supports bulk document changes
        such as ``setPlainText`` without putting a full-document read on the
        per-line output path.
        """
        if getattr(self, "_diagnostics_log_document_update", False):
            return
        view = getattr(self, "log_view", None)
        get_text = getattr(view, "toPlainText", None)
        self._diagnostics_log_content_present = bool(
            callable(get_text) and get_text().strip()
        )
        self._update_diagnostics_log_content_state()

    def _update_diagnostics_log_content_state(self) -> None:
        """Show the empty hint or log editor without changing splitter sizes."""
        if not hasattr(self, "log_view"):
            return
        has_content = self._diagnostics_log_has_content()
        set_visible = getattr(self.log_view, "setVisible", None)
        is_hidden = getattr(self.log_view, "isHidden", None)
        if callable(set_visible) and (
            not callable(is_hidden) or bool(is_hidden()) == has_content
        ):
            set_visible(has_content)
        empty_label = getattr(self, "diagnostics_log_empty_label", None)
        if empty_label is not None:
            should_show_empty = (
                not has_content and self._diagnostics_log_panel_visible
            )
            label_is_hidden = getattr(empty_label, "isHidden", None)
            if not callable(label_is_hidden) or bool(label_is_hidden()) != (
                not should_show_empty
            ):
                empty_label.setVisible(should_show_empty)

    def _set_diagnostics_log_panel_visible(
        self,
        visible: bool,
        *,
        active_task: bool = False,
        user_initiated: bool = False,
        animate: bool = False,
    ) -> None:
        """Apply one visibility transition while preserving a user's split choice.

        Automatic transitions choose a compact idle split or a larger active-log
        split once. A manual resize, or hiding the panel by hand, then outranks
        later *automatic* updates (task start, clear back to the empty state) for
        this window, while explicit log requests (header button, error, page
        tools) still re-show the panel with the user's own ratio. Showing the
        panel by hand only changes visibility, so the running balance stays
        available for the next task start.
        """
        panel = getattr(self, "diagnostics_log_panel", None)
        if panel is None:
            return

        visible = bool(visible)
        was_visible = self._diagnostics_log_panel_visible
        was_user_adjusted = self._diagnostics_splitter_user_adjusted
        if user_initiated:
            current_anim = getattr(self, "_splitter_anim", None)
            if current_anim is not None and current_anim.state() == current_anim.State.Running:
                current_anim.stop()
        if user_initiated and was_visible:
            sizes = self.diagnostics_splitter.sizes()
            total = sum(sizes)
            if total > 0:
                self._diagnostics_splitter_manual_context_ratio = sizes[0] / total

        panel.setVisible(visible)
        self._diagnostics_log_panel_visible = visible
        button = getattr(self, "diagnostics_log_toggle_btn", None)
        if button is not None:
            label = (
                DIAGNOSTICS_LOG_COPY["hide_action"]
                if visible
                else DIAGNOSTICS_LOG_COPY["show_action"]
            )
            button.setChecked(visible)
            button.setText(label)
            button.setAccessibleName(label)
        self._update_diagnostics_log_content_state()

        if user_initiated and not visible:
            # Hiding the panel is a layout decision and must survive automatic
            # reveals. Showing it is only a visibility choice: the running/idle
            # balance stays available for the next task start.
            self._diagnostics_splitter_user_adjusted = True
        if visible and not was_visible:
            if was_user_adjusted:
                ratio = self._diagnostics_splitter_manual_context_ratio
            else:
                ratio = (
                    _DIAGNOSTICS_RUNNING_CONTEXT_RATIO
                    if active_task
                    else _DIAGNOSTICS_IDLE_CONTEXT_RATIO
                )
            self._set_diagnostics_splitter_context_ratio(
                ratio if ratio is not None else _DIAGNOSTICS_IDLE_CONTEXT_RATIO,
                animate=animate,
            )

    def _set_diagnostics_splitter_context_ratio(
        self,
        ratio: float,
        *,
        animate: bool = False,
    ) -> None:
        """Set context/log balance for an automatic transition, not on resize."""
        splitter = getattr(self, "diagnostics_splitter", None)
        if splitter is None:
            return
        sizes = splitter.sizes()
        total = max(
            sum(sizes),
            splitter.height() - splitter.handleWidth(),
            1,
        )
        target_context_size = int(total * max(0.0, min(1.0, ratio)))
        start_context_size = sizes[0] if sizes else total
        if abs(start_context_size - target_context_size) < 2:
            return

        current_anim = getattr(self, "_splitter_anim", None)
        if current_anim is not None and current_anim.state() == current_anim.State.Running:
            current_anim.stop()

        def update_sizes(value: int | float) -> None:
            context_size = int(value)
            previous = self._diagnostics_splitter_programmatic
            self._diagnostics_splitter_programmatic = True
            try:
                splitter.setSizes([context_size, total - context_size])
            finally:
                self._diagnostics_splitter_programmatic = previous

        if not animate:
            update_sizes(target_context_size)
            return

        from PySide6.QtCore import QEasingCurve, QVariantAnimation

        anim = QVariantAnimation(self)
        anim.setDuration(300)
        anim.setStartValue(start_context_size)
        anim.setEndValue(target_context_size)
        anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        anim.valueChanged.connect(update_sizes)
        anim.start()
        self._splitter_anim = anim

    def _on_diagnostics_splitter_moved(self, _position: int, _index: int) -> None:
        """Treat a handle move as a per-window preference over automatic sizing."""
        if self._diagnostics_splitter_programmatic or not self._diagnostics_log_panel_visible:
            return
        current_anim = getattr(self, "_splitter_anim", None)
        if current_anim is not None and current_anim.state() == current_anim.State.Running:
            current_anim.stop()
        sizes = self.diagnostics_splitter.sizes()
        total = sum(sizes)
        if total <= 0:
            return
        self._diagnostics_splitter_user_adjusted = True
        self._diagnostics_splitter_manual_context_ratio = sizes[0] / total

    def _on_diagnostics_log_toggle_clicked(self, checked: bool) -> None:
        """Let the user reveal or collapse the log panel explicitly."""
        self._set_diagnostics_log_panel_visible(
            checked,
            active_task=self._task_running,
            user_initiated=True,
        )

    def _expand_diagnostics_log(self, *, switch_tab: bool = True) -> None:
        """Reveal logs for an explicit log request, keeping a manual split ratio."""
        if switch_tab and self._diagnostics_tab is not None:
            self.tab_widget.setCurrentWidget(self._diagnostics_tab)
        if not getattr(self, "_diagnostics_log_panel_visible", False):
            self._set_diagnostics_log_panel_visible(
                True,
                active_task=True,
                animate=True,
            )
        self._scroll_log_views_to_end()

    def _reveal_log_for_active_context(self) -> None:
        """On runner errors, re-open the log even after the user hid it.

        The status bar tells the user to inspect the log, so an error re-shows
        the panel with the user's own ratio instead of leaving it collapsed.
        """
        self._expand_diagnostics_log(switch_tab=True)

    def _focus_log_tab(self) -> None:
        """Deprecated alias retained for callers that still request the log surface."""
        self._expand_diagnostics_log(switch_tab=True)

    def _focus_workbench_status_tab(self, index: int) -> None:
        if not (0 <= index < self.workbench_status_tabs.count()):
            return
        project_route = self._current_shell_route() == _SHELL_ROUTE_PROJECT_PREPARE
        if project_route:
            index = _BATCH_STAGE_PREPARE
        elif index == _BATCH_STAGE_PREPARE or (
            index == _BATCH_STAGE_RESULT
            and not self._work_mode_has_writeback_surface()
        ):
            index = _BATCH_STAGE_EXECUTE
        # Avoid double chrome sync: currentChanged already calls _sync_workbench_status_chrome.
        if self.workbench_status_tabs.currentIndex() == index:
            self._sync_workbench_status_chrome(stage_index=index)
            return
        self.workbench_status_tabs.setCurrentIndex(index)

    def _on_workbench_status_tab_changed(self, index: int) -> None:
        self._sync_workbench_status_chrome(stage_index=index)
        tabs = getattr(self, "workbench_status_tabs", None)
        if (
            tabs is not None
            and tabs.isVisible()
            and self._current_shell_route().startswith(_SHELL_WORKBENCH_PREFIX)
        ):
            self._animate_subpage_entrance(
                tabs.widget(index),
                outer_targets=(
                    getattr(self, "_workbench_tab", None),
                    getattr(self, "workbench_primary", None),
                    getattr(self, "workbench_body", None),
                    getattr(self, "workbench_stack", None),
                ),
            )

    def _batch_stage_mode_active(self) -> bool:
        return self._current_work_mode() == WorkMode.BATCH_TRANSLATION

    def _current_batch_stage_index(self) -> int:
        if not hasattr(self, "workbench_status_tabs"):
            return _BATCH_STAGE_EXECUTE
        index = self.workbench_status_tabs.currentIndex()
        if index < 0:
            return _BATCH_STAGE_EXECUTE
        return max(_BATCH_STAGE_PREPARE, min(_BATCH_STAGE_RESULT, index))

    def _sync_workbench_status_chrome(
        self,
        *,
        stage_index: int | None = None,
        refresh_readiness: bool = True,
    ) -> None:
        """Sync tab-dependent chrome (batch advanced tools, result reflow)."""
        if stage_index is None:
            stage_index = self._current_batch_stage_index()
        stage_index = max(_BATCH_STAGE_PREPARE, min(_BATCH_STAGE_RESULT, stage_index))
        self._sync_batch_advanced_tools_chrome(
            stage_index=stage_index,
            refresh_readiness=refresh_readiness,
        )
        # Result tab hosts writeback flow bars that may have reflowed while off-tab.
        self._keep_writeback_visible = stage_index == _BATCH_STAGE_RESULT
        if stage_index == _BATCH_STAGE_RESULT:
            self._reflow_button_bars()
            QTimer.singleShot(0, self, self._reveal_writeback_actions)

    def _release_writeback_scroll(self) -> None:
        """Respect scrolling by the user or keyboard focus after the initial reveal."""
        self._keep_writeback_visible = False

    def _reveal_writeback_actions(self) -> None:
        """Follow late workbench reflows until the user scrolls or leaves the result."""
        if not self._keep_writeback_visible:
            return
        if not self.writeback_primary_bar.isVisible():
            self._keep_writeback_visible = False
            return
        scroll = self._workbench_content_scroll
        target = self.workbench_status_tabs
        if target.height() > scroll.viewport().height():
            target = self.writeback_primary_bar
        scroll.ensureWidgetVisible(target, 0, 8)
        # Our own synchronous valueChanged also releases the scroll position.
        self._keep_writeback_visible = True

    # Back-compat alias for older call sites / tests.
    def _sync_batch_stage_chrome(
        self,
        *,
        stage_index: int | None = None,
        refresh_readiness: bool = True,
    ) -> None:
        self._sync_workbench_status_chrome(
            stage_index=stage_index,
            refresh_readiness=refresh_readiness,
        )

    def _sync_batch_advanced_tools_chrome(
        self,
        *,
        stage_index: int | None = None,
        refresh_readiness: bool = True,
    ) -> None:
        """Show probe/split whenever batch translation is active (under main actions).

        Stays on the workbench action column (not diagnostics): batch-only tools that
        prepare packages before / around a run, always reachable without tab switching.

        When ``refresh_readiness`` is False, only visibility/layout is updated —
        probe/split enablement (which may walk manifest history) is deferred.
        """
        if not hasattr(self, "batch_advanced_frame"):
            return
        del stage_index  # kept for call-site compat; visibility is mode-based
        is_batch = self._batch_stage_mode_active()
        # First-use guidance (#316): hide project-dependent advanced tools
        # until the environment check passes instead of stacking disabled ones.
        ready = self._doctor_allows_translate_action()
        show = is_batch and ready
        self.batch_advanced_frame.setVisible(show)
        if show and hasattr(self, "batch_advanced_bar"):
            reflow = getattr(self.batch_advanced_bar, "reflow", None)
            if callable(reflow):
                reflow(force=False)
        if is_batch and refresh_readiness:
            # Keep readiness fresh even while the advanced tools are hidden by
            # the first-use gate (#316): switching back after 环境检查 must
            # show correct probe/split enablement.
            running = self._task_state().running
            self._update_probe_btn_enabled(running=running)
            self._update_split_btn_enabled(running=running)

    def _same_manifest_path(self, left: str, right: str) -> bool:
        if not left or not right:
            return False
        return canonical_abs_path(left).lower() == canonical_abs_path(right).lower()

    def _split_entries_unchanged(
        self,
        entries: list[SplitManifestEntry],
    ) -> bool:
        previous = self._split_status_entries
        if len(previous) != len(entries):
            return False
        for old_entry, new_entry in zip(previous, entries, strict=True):
            if (
                old_entry.manifest_path != new_entry.manifest_path
                or old_entry.part_label != new_entry.part_label
                or old_entry.status_kind != new_entry.status_kind
                or old_entry.status_label != new_entry.status_label
                or old_entry.item_count != new_entry.item_count
                or old_entry.chunk_count != new_entry.chunk_count
                or old_entry.job_name != new_entry.job_name
                or old_entry.job_state != new_entry.job_state
                or old_entry.selectable != new_entry.selectable
                or old_entry.needs_submit != new_entry.needs_submit
            ):
                return False
        return True

    def _split_entries_for_manifest(
        self,
        manifest_path: str,
        manifest: dict[str, object] | None = None,
    ) -> list[SplitManifestEntry]:
        if work_mode_spec(self._current_work_mode()).mode != WorkMode.BATCH_TRANSLATION:
            return []
        try:
            loaded = manifest if manifest is not None else self.state.load_manifest_file(manifest_path)
        except ValueError:
            return []
        source_manifest_path = manifest_path
        source_manifest = loaded
        retry_parent = loaded.get("retry_of_manifest") if isinstance(loaded, dict) else None
        if isinstance(retry_parent, str) and retry_parent.strip():
            source_manifest_path = retry_parent.strip()
            try:
                source_manifest = self.state.load_manifest_file(source_manifest_path)
            except ValueError:
                source_manifest = None
        entries = load_split_manifest_entries(source_manifest_path, source_manifest)
        return entries if len(entries) > 1 else []

    def _load_latest_split_entries(self) -> tuple[str, list[SplitManifestEntry]]:
        spec = work_mode_spec(self._current_work_mode())
        if spec.mode != WorkMode.BATCH_TRANSLATION:
            return "", []
        game_root = self.state.get_game_root()
        if game_root is None:
            return "", []
        latest_manifest = self.state.get_latest_manifest_path_for_mode(game_root, spec.mode)
        if latest_manifest is None:
            return "", []
        try:
            manifest = self.state.load_manifest_file(latest_manifest)
        except ValueError:
            return "", []
        return str(latest_manifest), self._split_entries_for_manifest(str(latest_manifest), manifest)

    def _render_split_status_entries(
        self,
        entries: list[SplitManifestEntry],
        *,
        selected_manifest_path: str = "",
    ) -> None:
        self._split_status_entries = list(entries)
        self._split_status_selected_manifest_path = selected_manifest_path
        if not hasattr(self, "split_status_table"):
            return
        if not entries:
            self.split_status_table.setRowCount(0)
            self.split_status_table.setVisible(False)
            self.split_status_title.setVisible(False)
            self._update_split_submit_btn(entries)
            return

        profile = self._configure_split_status_table_columns()
        group_count = max(1, profile["groups"])
        rows = (len(entries) + group_count - 1) // group_count
        delegate = getattr(self, "_split_status_action_delegate", None)
        if delegate is not None:
            delegate.clear_hover_state()
            delegate.clear_pressed_state()
        self.split_status_table.setRowCount(rows)
        for row in range(rows):
            for column in range(self.split_status_table.columnCount()):
                self._set_split_table_item(row, column, "")

        for index, entry in enumerate(entries):
            group_index = index // rows if rows else 0
            row = index % rows if rows else 0
            base_column = group_index * 6
            self._render_split_status_entry(
                row,
                base_column,
                entry,
                profile,
                selected_manifest_path=selected_manifest_path,
            )

        self.split_status_table.resizeRowsToContents()
        for row in range(self.split_status_table.rowCount()):
            self.split_status_table.setRowHeight(row, max(self.split_status_table.rowHeight(row), 44))
        self._configure_split_status_table_columns()
        self.split_status_title.setVisible(True)
        self.split_status_table.setVisible(True)
        self._update_split_submit_btn(entries)

    def _effective_theme_is_dark(self) -> bool:
        system_is_dark = system_prefers_dark(self._qt_app) if self._qt_app is not None else None
        return (
            resolve_effective_theme(self._theme_preference, system_is_dark=system_is_dark)
            == THEME_DARK
        )

    def _on_screen_or_dpr_changed(self, _screen: object = None) -> None:
        """Re-render SVG icons when the window moves to a screen with a different DPR."""
        dpr = effective_device_pixel_ratio(self)
        if dpr != getattr(self, "_last_device_pixel_ratio", None):
            self._refresh_action_icons()

    def _refresh_action_icons(self) -> None:
        """Apply the Fluent UI action and navigation icon sets for the active theme."""
        dark = self._effective_theme_is_dark()
        resources_dir = self._resources_dir
        dpr = effective_device_pixel_ratio(self)
        self._last_device_pixel_ratio = dpr

        specs: list[tuple[object, str, str]] = [
            (getattr(self, "header_queue_btn", None), "library", "default"),
            (getattr(self, "header_log_btn", None), "file-text", "default"),
            (getattr(self, "global_switch_project_btn", None), "folder-open", "default"),
            (getattr(self, "global_browse_project_btn", None), "folder-open", "default"),
            (
                getattr(self, "doctor_btn", None),
                *(
                    ("player-stop", "danger")
                    if self._is_doctor_active() or self._is_generate_template_active()
                    else ("stethoscope", "default")
                ),
            ),
            (
                getattr(self, "bootstrap_work_btn", None),
                *(
                    ("player-stop", "danger")
                    if self._is_bootstrap_work_active()
                    else ("folder-cog", "default")
                ),
            ),
            (getattr(self, "translate_btn", None), "language", "on_accent"),
            (getattr(self, "resume_btn", None), "player-play", "default"),
            (getattr(self, "kill_btn", None), "player-stop", "danger"),
            (getattr(self, "apply_btn", None), "file-import", "success"),
            (getattr(self, "apply_revision_btn", None), "file-import", "success"),
            (getattr(self, "recheck_btn", None), "refresh", "default"),
            (getattr(self, "reload_config_btn", None), "refresh", "default"),
            (getattr(self, "save_config_btn", None), "device-floppy", "on_accent"),
        ]

        for button, name, role in specs:
            if isinstance(button, QPushButton):
                set_fluent_button_icon(
                    button,
                    resources_dir,
                    name,
                    dark=dark,
                    role=role,
                    dpr=dpr,
                )

        for page_attr in (
            "batch_translation_page",
            "sync_translation_page",
            "keywords_page",
            "revision_page",
            "context_library_page",
        ):
            page = getattr(self, page_attr, None)
            if page is not None:
                page.apply_action_icons(resources_dir, dark=dark)

        for nav_widget, row, route in self._all_shell_nav_routes():
            item = nav_widget.item(row)
            icon_name = _SHELL_ROUTE_ICONS.get(route)
            if item is not None and icon_name is not None:
                item.setIcon(
                    fluent_icon(
                        resources_dir,
                        icon_name,
                        dark=dark,
                        role="nav",
                        size=20,
                        dpr=dpr,
                    )
                )
        for nav_attr in ("shell_nav", "shell_nav_footer"):
            nav_widget = getattr(self, nav_attr, None)
            if nav_widget is not None:
                nav_widget.viewport().update()

        collapse_btn = getattr(self, "sidebar_collapse_btn", None)
        if isinstance(collapse_btn, QPushButton):
            set_fluent_button_icon(
                collapse_btn,
                resources_dir,
                "navigation",
                dark=dark,
                role="default",
                size=20,
                dpr=dpr,
            )

    def _refresh_split_status_table_after_theme_change(self) -> None:
        self._configure_split_status_table_hover_palette()
        if not self._split_status_entries:
            return
        self._update_split_status_selection_ui(self._split_status_selected_manifest_path)

    def _configure_split_status_table_hover_palette(self) -> None:
        if not hasattr(self, "split_status_table"):
            return
        theme = THEME_DARK if self._effective_theme_is_dark() else THEME_LIGHT
        tokens = tokens_for_theme(theme)
        table_palette = self.split_status_table.palette()
        table_palette.setColor(
            QPalette.ColorGroup.All,
            QPalette.ColorRole.Highlight,
            qcolor_from_token(tokens["bg_table_hover"]),
        )
        self.split_status_table.setPalette(table_palette)

    def _split_status_table_profile(self) -> dict[str, int]:
        table = getattr(self, "split_status_table", None)
        width = 0
        if table is not None:
            width = table.viewport().width() or table.width()
        if width >= 1500:
            return {
                "groups": 2,
                "part_width": 132,
                "status_width": 150,
                "item_width": 72,
                "chunk_width": 60,
                "action_width": 132,
                "job_chars": 42,
            }
        if width >= 980:
            return {
                "groups": 1,
                "part_width": 130,
                "status_width": 145,
                "item_width": 72,
                "chunk_width": 64,
                "action_width": 124,
                "job_chars": 64,
            }
        return {
            "groups": 1,
            "part_width": 112,
            "status_width": 118,
            "item_width": 62,
            "chunk_width": 56,
            "action_width": 108,
            "job_chars": 32,
        }

    def _configure_split_status_table_columns(self) -> dict[str, int]:
        profile = self._split_status_table_profile()
        if not hasattr(self, "split_status_table"):
            return profile
        group_count = max(1, profile["groups"])
        self._split_status_table_group_count = group_count
        self._split_status_table_profile_key = (group_count, profile["job_chars"])
        headers = ["\u5305", "\u72b6\u6001", "\u9879", "\u5757", "\u4e91\u7aef\u4efb\u52a1", "\u64cd\u4f5c"] * group_count
        if self.split_status_table.columnCount() != len(headers):
            self.split_status_table.setColumnCount(len(headers))
        self.split_status_table.setHorizontalHeaderLabels(headers)
        header = self.split_status_table.horizontalHeader()
        for group_index in range(group_count):
            base = group_index * 6
            header.setSectionResizeMode(base + 0, QHeaderView.ResizeMode.Fixed)
            header.setSectionResizeMode(base + 1, QHeaderView.ResizeMode.Fixed)
            header.setSectionResizeMode(base + 2, QHeaderView.ResizeMode.Fixed)
            header.setSectionResizeMode(base + 3, QHeaderView.ResizeMode.Fixed)
            header.setSectionResizeMode(base + 4, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(base + 5, QHeaderView.ResizeMode.Fixed)
            self.split_status_table.setColumnWidth(base + 0, profile["part_width"])
            self.split_status_table.setColumnWidth(base + 1, profile["status_width"])
            self.split_status_table.setColumnWidth(base + 2, profile["item_width"])
            self.split_status_table.setColumnWidth(base + 3, profile["chunk_width"])
            self.split_status_table.setColumnWidth(base + 5, profile["action_width"])
        self._ensure_split_status_action_delegates()
        return profile

    def _ensure_split_status_action_delegates(self) -> None:
        if not hasattr(self, "split_status_table"):
            return
        delegate = getattr(self, "_split_status_action_delegate", None)
        if delegate is None:
            return
        pass

    def _sync_split_status_table_columns(self) -> None:
        if not hasattr(self, "split_status_table"):
            return
        previous_profile_key = getattr(self, "_split_status_table_profile_key", None)
        profile = self._configure_split_status_table_columns()
        current_profile_key = (max(1, profile["groups"]), profile["job_chars"])
        if (
            current_profile_key != previous_profile_key
            and self.split_status_table.isVisible()
            and self._split_status_entries
        ):
            if (
                previous_profile_key is not None
                and current_profile_key[0] == previous_profile_key[0]
            ):
                self._update_split_status_job_column_texts(profile)
            else:
                entries = list(self._split_status_entries)
                selected_manifest_path = self._split_status_selected_manifest_path
                QTimer.singleShot(
                    0,
                    lambda entries=entries,
                    selected_manifest_path=selected_manifest_path,
                    profile_key=current_profile_key: self._deferred_render_split_status_entries(
                        entries,
                        selected_manifest_path=selected_manifest_path,
                        expected_profile_key=profile_key,
                    ),
                )

    def _deferred_render_split_status_entries(
        self,
        entries: list[SplitManifestEntry],
        *,
        selected_manifest_path: str,
        expected_profile_key: tuple[int, int],
    ) -> None:
        if not hasattr(self, "split_status_table") or not self.split_status_table.isVisible():
            return
        if not self._split_status_entries:
            return
        if list(self._split_status_entries) != entries:
            return
        if self._split_status_selected_manifest_path != selected_manifest_path:
            return
        profile = self._split_status_table_profile()
        current_profile_key = (max(1, profile["groups"]), profile["job_chars"])
        if current_profile_key != expected_profile_key:
            return
        self._render_split_status_entries(
            entries,
            selected_manifest_path=selected_manifest_path,
        )

    def _update_split_status_selection_ui(self, selected_manifest_path: str) -> None:
        if not hasattr(self, "split_status_table") or not self._split_status_entries:
            return
        rows = self.split_status_table.rowCount()
        if rows <= 0:
            return
        for index, entry in enumerate(self._split_status_entries):
            group_index = index // rows if rows else 0
            row = index % rows if rows else 0
            base_column = group_index * 6
            if base_column + 5 >= self.split_status_table.columnCount():
                continue
            is_current = self._same_manifest_path(entry.manifest_path, selected_manifest_path)
            part_item = self.split_status_table.item(row, base_column + 0)
            if part_item is not None:
                current_suffix = "\uff08\u5f53\u524d\uff09" if is_current else ""
                part_item.setText(f"{entry.part_label}{current_suffix}")
                font = part_item.font()
                font.setBold(is_current)
                part_item.setFont(font)
            action_item = self.split_status_table.item(row, base_column + 5)
            if action_item is None:
                continue
            show_action_button = entry.selectable and not is_current
            action_payload = split_action_item_payload(
                selectable=show_action_button,
                manifest_path=entry.manifest_path,
                part_label=entry.part_label,
            )
            if action_payload is not None:
                action_item.setData(SPLIT_ACTION_DATA_ROLE, action_payload)
                action_item.setToolTip(f"\u5207\u6362\u5230 {entry.part_label}")
            if show_action_button:
                self._replace_split_select_button(row, base_column + 5, entry)
            else:
                self.split_status_table.removeCellWidget(row, base_column + 5)

            self._apply_split_table_row_style(row, entry, base_column=base_column, is_current=is_current)

    def _replace_split_select_button(
        self,
        row: int,
        column: int,
        entry: SplitManifestEntry,
    ) -> QPushButton:
        """(Re)build the action button, restoring keyboard focus if it had it."""
        old = self.split_status_table.cellWidget(row, column)
        had_focus = old is not None and QApplication.focusWidget() is old
        btn = self._build_split_select_button(entry)
        self.split_status_table.setCellWidget(row, column, btn)
        if had_focus:
            btn.setFocus()
        return btn

    def _build_split_select_button(self, entry: SplitManifestEntry) -> QPushButton:
        """Build the keyboard-accessible split-status “选择” button."""
        btn = QPushButton("选择")
        btn.setObjectName("split_select_btn")
        btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        btn.setToolTip(f"切换到 {entry.part_label}")
        btn.clicked.connect(
            lambda checked=False, path=entry.manifest_path: self._select_split_manifest(path)
        )
        return btn

    def _update_split_status_job_column_texts(self, profile: dict[str, int]) -> None:
        if not hasattr(self, "split_status_table"):
            return
        rows = self.split_status_table.rowCount()
        if rows <= 0:
            return
        for index, entry in enumerate(self._split_status_entries):
            group_index = index // rows
            row = index % rows
            base_column = group_index * 6
            if base_column + 4 >= self.split_status_table.columnCount():
                continue
            self._set_split_table_item(
                row,
                base_column + 4,
                self._split_job_text(entry, profile["job_chars"]),
                tooltip=entry.job_name or entry.manifest_path,
            )

    def _render_split_status_entry(
        self,
        row: int,
        base_column: int,
        entry: SplitManifestEntry,
        profile: dict[str, int],
        *,
        selected_manifest_path: str,
    ) -> None:
        current_suffix = "\uff08\u5f53\u524d\uff09" if self._same_manifest_path(entry.manifest_path, selected_manifest_path) else ""
        is_current = bool(current_suffix)
        self._set_split_table_item(
            row,
            base_column + 0,
            f"{entry.part_label}{current_suffix}",
            tooltip=entry.manifest_path,
        )
        self._set_split_table_item(row, base_column + 1, entry.status_label, tooltip=entry.job_state or entry.status_label)
        self._set_split_table_item(row, base_column + 2, "" if entry.item_count is None else str(entry.item_count))
        self._set_split_table_item(row, base_column + 3, "" if entry.chunk_count is None else str(entry.chunk_count))
        self._set_split_table_item(
            row,
            base_column + 4,
            self._split_job_text(entry, profile["job_chars"]),
            tooltip=entry.job_name or entry.manifest_path,
        )

        show_action_button = entry.selectable and not is_current

        # Always set an empty QTableWidgetItem to allow background styling on the cell
        action_item = QTableWidgetItem("")
        action_item.setFlags(action_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.split_status_table.setItem(row, base_column + 5, action_item)
        self._apply_split_table_row_style(row, entry, base_column=base_column, is_current=is_current)

        if show_action_button:
            self._replace_split_select_button(row, base_column + 5, entry)
        else:
            self.split_status_table.removeCellWidget(row, base_column + 5)

    def _split_job_text(self, entry: SplitManifestEntry, max_chars: int) -> str:
        text = entry.job_name if entry.job_name else entry.display_name
        if not text or max_chars <= 0 or len(text) <= max_chars:
            return text
        if text.startswith("batches/") and max_chars > 16:
            suffix_limit = max_chars - len("batches/") - 3
            return f"batches/{text.split('/', 1)[1][:suffix_limit]}..."
        return f"{text[:max(1, max_chars - 3)]}..."

    def _set_split_table_item(
        self,
        row: int,
        column: int,
        text: str,
        *,
        tooltip: str = "",
    ) -> None:
        item = QTableWidgetItem(text)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        alignment = Qt.AlignmentFlag.AlignVCenter
        if column % 6 in {2, 3, 5}:
            alignment |= Qt.AlignmentFlag.AlignHCenter
        else:
            alignment |= Qt.AlignmentFlag.AlignLeft
        item.setTextAlignment(alignment)
        if tooltip:
            item.setToolTip(tooltip)
        self.split_status_table.setItem(row, column, item)

    def _apply_split_table_row_style(
        self,
        row: int,
        entry: SplitManifestEntry,
        *,
        base_column: int = 0,
        is_current: bool,
    ) -> None:
        theme = THEME_DARK if self._effective_theme_is_dark() else THEME_LIGHT
        tokens = tokens_for_theme(theme)
        bg_color, text_color, status_color = self._split_status_row_colors(entry.status_kind)

        # Highlight the currently active/selected split manifest row with neutral colors.
        if is_current:
            bg_color = tokens["bg_split_row_current"]
            text_color = tokens["fg_split_row_current"]

        background = QBrush(QColor(bg_color)) if bg_color != "transparent" else None
        foreground = QBrush(QColor(text_color))
        status_foreground = QBrush(QColor(status_color))

        for column in range(base_column, min(base_column + 6, self.split_status_table.columnCount())):
            item = self.split_status_table.item(row, column)
            if item is None:
                continue
            if background is not None:
                item.setBackground(background)
            else:
                item.setData(Qt.ItemDataRole.BackgroundRole, None)
            item.setForeground(status_foreground if column == base_column + 1 else foreground)
            font = item.font()
            font.setBold(column == base_column + 1 or (is_current and column == base_column))
            item.setFont(font)

    def _split_status_row_colors(self, status_kind: str) -> tuple[str, str, str]:
        theme = THEME_DARK if self._effective_theme_is_dark() else THEME_LIGHT
        tokens = tokens_for_theme(theme)
        text_color = tokens["fg_table"]
        muted_color = tokens["fg_muted"]
        colors = {
            "applied": ("transparent", text_color, tokens["badge_success_fg"]),
            "checked_safe": ("transparent", text_color, tokens["badge_success_fg"]),
            "checked_warn": ("transparent", text_color, tokens["badge_warning_fg"]),
            "checked_block": ("transparent", text_color, tokens["badge_danger_fg"]),
            "failed": ("transparent", text_color, tokens["badge_danger_fg"]),
            "downloaded": ("transparent", text_color, tokens["badge_info_fg"]),
            "running": ("transparent", text_color, tokens["badge_warning_fg"]),
            "submitted": ("transparent", text_color, tokens["badge_info_fg"]),
            "succeeded": ("transparent", text_color, tokens["badge_info_fg"]),
            "unsubmitted": ("transparent", muted_color, muted_color),
        }
        return colors.get(status_kind, ("transparent", text_color, text_color))

    def _short_job_name(self, job_name: str) -> str:
        if not job_name:
            return ""
        if job_name.startswith("batches/"):
            suffix = job_name.split("/", 1)[1]
            return f"batches/{suffix[:10]}..." if len(suffix) > 13 else job_name
        return f"{job_name[:18]}..." if len(job_name) > 21 else job_name

    def _refresh_split_status_ui(
        self,
        *,
        manifest_path: str | None = None,
        manifest: dict[str, object] | None = None,
    ) -> list[SplitManifestEntry]:
        if manifest_path:
            entries = self._split_entries_for_manifest(manifest_path, manifest)
            selected_manifest_path = manifest_path
        else:
            selected_manifest_path, entries = self._load_latest_split_entries()
        self._render_split_status_entries(
            entries,
            selected_manifest_path=selected_manifest_path or "",
        )
        return entries

    def _update_split_submit_btn(
        self,
        entries: list[SplitManifestEntry] | None = None,
        *,
        running: bool | None = None,
    ) -> None:
        task_state = self._task_state()
        if not hasattr(self, "split_submit_btn"):
            task_state.split_submit_visible = False
            task_state.split_submit_enabled = False
            return
        if work_mode_spec(self._current_work_mode()).mode != WorkMode.BATCH_TRANSLATION:
            task_state.split_submit_visible = False
            task_state.split_submit_enabled = False
            self.split_submit_btn.setVisible(False)
            self.split_submit_btn.setEnabled(False)
            return
        current_entries = self._split_status_entries if entries is None else entries
        has_split_group = len(current_entries) > 1
        needs_submit = any(entry.needs_submit for entry in current_entries)
        if running is None:
            running = task_state.running
        visible = has_split_group and needs_submit
        enabled = visible and not running
        task_state.split_submit_visible = visible
        task_state.split_submit_enabled = enabled
        self.split_submit_btn.setVisible(visible)
        self.split_submit_btn.setText("提交剩余包")
        self.split_submit_btn.setEnabled(enabled)
        if hasattr(self, "action_panel"):
            self.action_panel.reflow()

    def _refresh_writeback_for_manifest_path(
        self,
        manifest_path: str,
        *,
        current_writeback_gate: dict[str, object] | None = None,
    ) -> None:
        spec = work_mode_spec(self._current_work_mode())
        if not spec.supports_translation_writeback:
            self._set_writeback_summary(idle_writeback_summary_for_work_mode(spec.mode))
            return
        try:
            manifest = self.state.load_manifest_file(manifest_path, lite=True)
        except ValueError:
            self._set_writeback_summary(idle_writeback_summary())
            return
        summary = self._summarize_saved_batch_writeback(
            manifest, current_writeback_gate=current_writeback_gate,
        )
        if summary is None:
            self._set_writeback_summary(idle_writeback_summary())
            return
        self._set_writeback_summary(summary)

    def _summarize_saved_batch_writeback(
        self,
        manifest: dict[str, object],
        *,
        current_writeback_gate: dict[str, object] | None = None,
    ) -> WritebackSummary | None:
        summary = summarize_manifest_writeback(manifest, current_writeback_gate=current_writeback_gate)
        if current_writeback_gate is not None or summary is None or not summary.can_apply:
            return summary
        from gemini_translate_batch import current_batch_writeback_gate
        from quality_review.translation_quality import load_policy_from_config

        try:
            # The display reader may omit chunks needed to verify the fingerprint.
            full_manifest = self.state.load_manifest_file(summary.manifest_path, lite=False)
        except ValueError:
            return summarize_manifest_writeback(manifest, current_writeback_gate={})
        gate = current_batch_writeback_gate(
            {**full_manifest, "_package_dir": str(Path(summary.manifest_path).parent)},
            quality_policy=load_policy_from_config(self.state.load_translator_config()),
        )
        return summarize_manifest_writeback(full_manifest, current_writeback_gate=gate)

    def _select_split_manifest(self, manifest_path: str) -> None:
        self._invalidate_manifest_caches(manifest_path)
        try:
            self.state.remember_latest_manifest_path(manifest_path)
        except ValueError as exc:
            message_box_warning(self, "无法选择拆分包", str(exc))
            return
        self._workflow = None
        self._command_dispatcher().clear_buffer(CommandKind.TRANSLATION_WORKFLOW)
        self._split_status_selected_manifest_path = manifest_path
        if self._split_status_entries:
            self._update_split_status_selection_ui(manifest_path)
        else:
            self._refresh_split_status_ui(manifest_path=manifest_path)
        self._refresh_writeback_for_manifest_path(manifest_path)
        try:
            selected_manifest = self.state.load_manifest_file(manifest_path, lite=True)
        except ValueError:
            selected_manifest = None
        if selected_manifest is not None:
            self._refresh_workflow_from_latest_manifest(
                latest_manifest=manifest_path,
                manifest=selected_manifest,
                split_entries=self._split_status_entries or None,
                force_expand=True,
            )
        writeback_summary = self._current_writeback_summary()
        if writeback_summary.status not in {"idle", "running", "stale"}:
            self._focus_workbench_status_tab(_BATCH_STAGE_RESULT)
        else:
            self._focus_workbench_status_tab(_BATCH_STAGE_EXECUTE)
        self.statusBar().showMessage("已选择拆分包；可继续下载、检查或写回。", 5000)

    def _writeback_issues_ready(self, summary: WritebackSummary) -> bool:
        if self._uses_revision_writeback():
            return False
        return summary.status == "warn" and bool(summary.manifest_path)

    def _load_writeback_manifest(self) -> dict[str, object] | None:
        if not self._writeback_manifest_path:
            return None
        try:
            return self.state.load_manifest_file(self._writeback_manifest_path)
        except ValueError:
            return None

    def _remediation_ready(
        self,
        summary: WritebackSummary,
        *,
        manifest: dict[str, object] | None = None,
    ) -> bool:
        if not self._writeback_issues_ready(summary):
            return False
        loaded = manifest if manifest is not None else self._load_writeback_manifest()
        if loaded is None:
            return False
        return retry_followup_allowed(
            loaded,
            parent_manifest_path=summary.manifest_path,
            confirmed_parent_paths=self._retry_followup_confirmed,
        )

    def _retry_button_mode(
        self,
        summary: WritebackSummary,
        *,
        manifest: dict[str, object] | None = None,
    ) -> str:
        if not self._writeback_issues_ready(summary):
            return "hidden"
        loaded = manifest if manifest is not None else self._load_writeback_manifest()
        if loaded is None:
            return "hidden"
        if existing_retry_manifest_path(loaded):
            return "view"
        eligibility = assess_retry_eligibility(
            loaded,
            manifest_path=summary.manifest_path,
        )
        return "build" if eligibility.eligible else "hidden"

    def _apply_failure_report_ready(
        self,
        summary: WritebackSummary,
        *,
        manifest: dict[str, object] | None,
    ) -> bool:
        if summary.status == "failed" and summary.manifest_path:
            return True
        if manifest is None or not summary.manifest_path:
            return False
        return apply_failure_report_available(
            manifest,
            manifest_path=summary.manifest_path,
        )

    def _open_apply_failure_report(self) -> None:
        manifest_path = self._writeback_manifest_path
        if not manifest_path:
            message_box_warning(self, "无法查看写回失败报告", "当前没有可用的任务记录。")
            return
        try:
            manifest = self.state.load_manifest_file(manifest_path)
        except ValueError as exc:
            message_box_warning(self, "无法查看写回失败报告", str(exc))
            return

        report = build_apply_failure_report(manifest, manifest_path=manifest_path)
        dialog = ApplyFailureDialog(self, report=report)
        dialog.exec()
        self.statusBar().showMessage("已查看写回失败报告。", 3000)

    def _set_writeback_issues_expanded(self, expanded: bool) -> None:
        self._writeback_issues_expanded = bool(expanded)
        if hasattr(self, "writeback_issues_panel"):
            self.writeback_issues_panel.setVisible(expanded)
            reflow = getattr(self.writeback_issues_panel, "reflow", None)
            if callable(reflow) and expanded:
                reflow(force=False)
        if hasattr(self, "writeback_issues_toggle_btn"):
            set_disclosure_state(self.writeback_issues_toggle_btn, expanded)

    def _toggle_writeback_issues_panel(self) -> None:
        self._set_writeback_issues_expanded(not getattr(self, "_writeback_issues_expanded", False))

    def _sync_action_frame_min_height(self) -> None:
        """Ensure action_frame / actions column are tall enough for stacked rows."""
        panel = getattr(self, "action_panel", None)
        frame = getattr(self, "_action_frame", None)
        if panel is None or frame is None:
            return
        margins = 20
        layout = frame.layout()
        if layout is not None:
            m = layout.contentsMargins()
            margins = int(m.top() + m.bottom())
        frame.setMinimumHeight(max(0, int(panel.minimumHeight()) + margins))
        frame.updateGeometry()

        # Advanced tools strip also reports min height after FlowButtonBar reflow.
        advanced = getattr(self, "batch_advanced_frame", None)
        if advanced is not None and advanced.isVisible():
            adv_layout = advanced.layout()
            adv_margins = 20
            if adv_layout is not None:
                m = adv_layout.contentsMargins()
                adv_margins = int(m.top() + m.bottom())
            bar = getattr(self, "batch_advanced_bar", None)
            bar_h = int(bar.minimumHeight()) if bar is not None else 38
            title_h = 22
            advanced.setMinimumHeight(max(60, bar_h + adv_margins + title_h))
            advanced.updateGeometry()
        elif advanced is not None:
            advanced.setMinimumHeight(0)

        column = getattr(self, "_workbench_actions_column", None)
        if column is not None:
            col_layout = column.layout()
            if isinstance(col_layout, QLayout):
                col_layout.invalidate()
                col_layout.activate()
            # Explicit column min height = sum of visible children mins + spacing.
            col_h = 0
            if isinstance(col_layout, QLayout):
                spacing = col_layout.spacing()
                visible_kids = 0
                for i in range(col_layout.count()):
                    item = col_layout.itemAt(i)
                    child = item.widget() if item is not None else None
                    if child is None or not child.isVisible():
                        continue
                    col_h += max(child.minimumHeight(), child.sizeHint().height())
                    visible_kids += 1
                if visible_kids > 1:
                    col_h += spacing * (visible_kids - 1)
            if col_h > 0:
                column.setMinimumHeight(col_h)
            column.updateGeometry()
            parent = column.parentWidget()
            if parent is not None:
                layout = parent.layout()
                if isinstance(layout, QLayout):
                    layout.invalidate()
                    layout.activate()

    def _reflow_button_bars(self) -> None:
        """Re-pack all flow/responsive button strips after visibility or size changes."""
        if self._shutdown_requested:
            return
        for name in (
            "action_panel",
            "diagnostics_action_panel",
            "global_project_actions",
            "writeback_primary_bar",
            "writeback_issues_panel",
            "batch_advanced_bar",
        ):
            panel = getattr(self, name, None)
            reflow = getattr(panel, "reflow", None) if panel is not None else None
            if callable(reflow):
                reflow(force=False)
        self._sync_action_frame_min_height()
        # Deferred second pass: parent widths settle after min-height changes.
        # Use the 2-arg form: helper tests construct MainWindow via __new__ without
        # QObject init, and the 3-arg context overload requires a live C++ base.
        if not self.__dict__.get("_button_bars_reflow_pending", False):
            self._button_bars_reflow_pending = True
            QTimer.singleShot(0, self._reflow_button_bars_deferred)

    def _reflow_button_bars_deferred(self) -> None:
        self._button_bars_reflow_pending = False
        if self._shutdown_requested:
            return
        for name in (
            "action_panel",
            "writeback_primary_bar",
            "writeback_issues_panel",
            "batch_advanced_bar",
            "global_project_actions",
        ):
            panel = getattr(self, name, None)
            reflow = getattr(panel, "reflow", None) if panel is not None else None
            if callable(reflow):
                reflow(force=False)
        self._sync_action_frame_min_height()

    def _sync_writeback_issues_panel_visibility(
        self,
        summary: WritebackSummary,
        *,
        force_expand: bool = False,
    ) -> None:
        """Show badge / auto-expand when recovery tools are relevant."""
        if not hasattr(self, "writeback_issues_toggle_btn"):
            return
        status = str(getattr(summary, "status", "") or "")
        needs_attention = status in {"warn", "failed", "block", "unknown"} or bool(
            force_expand
        )
        if hasattr(self, "writeback_issues_badge"):
            if needs_attention and status == "warn":
                self.writeback_issues_badge.setText("有待处理问题")
                self.writeback_issues_badge.setVisible(True)
            elif needs_attention and status in {"failed", "block", "unknown"}:
                self.writeback_issues_badge.setText("需处理")
                self.writeback_issues_badge.setVisible(True)
            else:
                self.writeback_issues_badge.setText("")
                self.writeback_issues_badge.setVisible(False)
        if needs_attention:
            self._set_writeback_issues_expanded(True)
        # Keep toggle visible for batch translation modes only; callers hide when N/A.
        self.writeback_issues_toggle_btn.setVisible(True)

    def _update_writeback_action_buttons(
        self,
        summary: WritebackSummary,
        *,
        running: bool,
    ) -> None:
        spec = work_mode_spec(self._current_work_mode())
        uses_revision_writeback = self._uses_revision_writeback(spec.mode)
        uses_keyword_merge = spec.mode in {
            WorkMode.KEYWORD_EXTRACTION,
            WorkMode.SYNC_KEYWORD_EXTRACTION,
        }
        has_writeback_actions = (
            spec.supports_translation_writeback
            or uses_revision_writeback
            or uses_keyword_merge
        )
        action_buttons = (
            "apply_btn",
            "export_writeback_btn",
            "apply_revision_btn",
            "recheck_btn",
            "check_issues_btn",
            "retry_btn",
            "retry_followup_btn",
            "repair_btn",
            "apply_failure_btn",
            "remediation_btn",
            "keyword_merge_writeback_btn",
        )
        task_state = self._task_state()
        if not has_writeback_actions:
            task_state.can_open_check_issues = False
            task_state.can_recheck = False
            for button_name in action_buttons:
                if hasattr(self, button_name):
                    button = getattr(self, button_name)
                    button.setVisible(False)
                    button.setEnabled(False)
            if hasattr(self, "writeback_issues_toggle_btn"):
                self.writeback_issues_toggle_btn.setVisible(False)
            if hasattr(self, "writeback_issues_panel"):
                self.writeback_issues_panel.setVisible(False)
            if hasattr(self, "writeback_issues_badge"):
                self.writeback_issues_badge.setVisible(False)
            return

        needs_translation_manifest = (
            spec.supports_translation_writeback or uses_revision_writeback
        )
        keyword_only = uses_keyword_merge and not needs_translation_manifest
        if keyword_only:
            task_state.can_open_check_issues = False
            task_state.can_recheck = False
            translation_buttons = (
                "apply_btn",
                "export_writeback_btn",
                "apply_revision_btn",
                "recheck_btn",
                "check_issues_btn",
                "retry_btn",
                "retry_followup_btn",
                "repair_btn",
                "apply_failure_btn",
                "remediation_btn",
            )
            for button_name in translation_buttons:
                if hasattr(self, button_name):
                    button = getattr(self, button_name)
                    button.setVisible(False)
                    button.setEnabled(False)

            manifest = None
            state = getattr(self, "state", None)
            if summary.manifest_path and state is not None:
                try:
                    manifest = state.load_manifest_file(summary.manifest_path)
                except ValueError:
                    manifest = None

            candidates_path = self._resolve_keyword_merge_candidates_path(
                manifest_path=summary.manifest_path,
                manifest=manifest,
            )

            glossary_path = ""
            if state is not None:
                try:
                    glossary_path = self._resolve_keyword_merge_glossary_path()
                except Exception:
                    glossary_path = ""

            keyword_merge_ready_flag, _message = keyword_merge_ready(
                candidates_path=candidates_path,
                glossary_path=glossary_path,
            )
            if hasattr(self, "keyword_merge_writeback_btn"):
                self.keyword_merge_writeback_btn.setVisible(
                    workbench_nav_for_work_mode(self._current_work_mode())
                    != WorkbenchNavItem.KEYWORDS
                )
                self.keyword_merge_writeback_btn.setEnabled(
                    not running and keyword_merge_ready_flag
                )
            if hasattr(self, "writeback_issues_toggle_btn"):
                self.writeback_issues_toggle_btn.setVisible(False)
            if hasattr(self, "writeback_issues_panel"):
                self.writeback_issues_panel.setVisible(False)
            if hasattr(self, "writeback_issues_badge"):
                self.writeback_issues_badge.setVisible(False)
            return

        issues_ready = self._writeback_issues_ready(summary)
        manifest = (
            self._load_writeback_manifest()
            if summary.manifest_path and needs_translation_manifest
            else None
        )

        recheck_ready = recheck_writeback_ready(
            summary,
            supports_translation_writeback=spec.supports_translation_writeback,
        )
        recheck_enabled = not running and recheck_ready
        task_state.can_recheck = recheck_enabled
        if hasattr(self, "recheck_btn"):
            self.recheck_btn.setVisible(spec.supports_translation_writeback)
            self.recheck_btn.setEnabled(recheck_enabled)

        quality_issues_ready = (
            manifest is not None
            and quality_issues_report_ready(
                manifest,
                manifest_path=summary.manifest_path,
            )
        )
        check_issues_enabled = (
            not running
            and needs_translation_manifest
            and (issues_ready or quality_issues_ready)
        )
        task_state.can_open_check_issues = check_issues_enabled
        if hasattr(self, "check_issues_btn"):
            self.check_issues_btn.setVisible(needs_translation_manifest)
            self.check_issues_btn.setEnabled(check_issues_enabled)
            self.check_issues_btn.setToolTip(
                "查看结构失败或译文质量报警清单；质量报警默认不阻止写回。"
                if quality_issues_ready
                else "展开检查失败清单；检查为「需处理」时会自动提示。"
            )

        apply_failure_ready = self._apply_failure_report_ready(
            summary,
            manifest=manifest,
        )
        if hasattr(self, "apply_failure_btn"):
            self.apply_failure_btn.setVisible(apply_failure_ready)
            self.apply_failure_btn.setEnabled(not running and apply_failure_ready)

        if hasattr(self, "retry_btn"):
            mode = (
                self._retry_button_mode(summary, manifest=manifest)
                if issues_ready
                else "hidden"
            )
            if mode == "hidden":
                self.retry_btn.setVisible(False)
                self.retry_btn.setEnabled(False)
            else:
                self.retry_btn.setVisible(True)
                self.retry_btn.setText(
                    "查看补译包" if mode == "view" else "生成补译包"
                )
                self.retry_btn.setEnabled(not running)

        retry_manifest = None
        retry_manifest_path = ""
        if manifest is not None:
            retry_manifest_path = existing_retry_manifest_path(manifest) or ""
            if retry_manifest_path:
                try:
                    retry_manifest = self.state.load_manifest_file(retry_manifest_path)
                except ValueError:
                    retry_manifest = None
        followup_ready = retry_followup_workflow_ready(
            summary,
            parent_manifest=manifest,
            retry_manifest=retry_manifest,
            retry_manifest_path=retry_manifest_path,
            parent_manifest_path=summary.manifest_path,
            confirmed_parent_paths=self._retry_followup_confirmed,
            supports_translation_writeback=spec.supports_translation_writeback,
        )
        if hasattr(self, "retry_followup_btn"):
            self.retry_followup_btn.setVisible(spec.supports_translation_writeback)
            if followup_ready and retry_manifest is not None and retry_manifest_path:
                label, tooltip = describe_retry_followup_button(
                    retry_manifest_path,
                    retry_manifest,
                    summary.manifest_path,
                )
                self.retry_followup_btn.setText(label)
                self.retry_followup_btn.setToolTip(tooltip)
            else:
                self.retry_followup_btn.setText("继续补译")
                self.retry_followup_btn.setToolTip("")
            self.retry_followup_btn.setEnabled(not running and followup_ready)

        from engine_adapters.project_config import engine_supports_operation

        engine = self._active_project_engine()
        repair_ready = (
            repair_action_ready(manifest, manifest_path=summary.manifest_path)
            if issues_ready and manifest is not None
            else False
        )
        if not engine_supports_operation(engine, "repair"):
            repair_ready = False
        if hasattr(self, "repair_btn"):
            self.repair_btn.setVisible(spec.supports_translation_writeback and repair_ready)
            self.repair_btn.setEnabled(not running and repair_ready)

        if hasattr(self, "remediation_btn"):
            remediation_ready = (
                self._remediation_ready(summary, manifest=manifest)
                if needs_translation_manifest and issues_ready
                else False
            )
            self.remediation_btn.setVisible(needs_translation_manifest)
            self.remediation_btn.setEnabled(not running and remediation_ready)

        if hasattr(self, "apply_btn"):
            self.apply_btn.setVisible(spec.supports_translation_writeback)
        if hasattr(self, "export_writeback_btn"):
            # Batch --export-only only supports Ren'Py translation manifests.
            export_supported = engine == "renpy"
            export_ready = (
                spec.supports_translation_writeback
                and export_supported
                and not uses_revision_writeback
                and bool(summary.can_apply)
            )
            self.export_writeback_btn.setVisible(spec.supports_translation_writeback and export_supported)
            self.export_writeback_btn.setEnabled(not running and export_ready)
        if hasattr(self, "apply_revision_btn"):
            self.apply_revision_btn.setVisible(
                uses_revision_writeback
                and workbench_nav_for_work_mode(self._current_work_mode())
                != WorkbenchNavItem.REVISION
            )
        keyword_merge_ready_flag = False
        if uses_keyword_merge:
            candidates_path = self._resolve_keyword_merge_candidates_path(
                manifest_path=summary.manifest_path,
                manifest=manifest,
            )
            glossary_path = self._resolve_keyword_merge_glossary_path()
            keyword_merge_ready_flag, _message = keyword_merge_ready(
                candidates_path=candidates_path,
                glossary_path=glossary_path,
            )
        if hasattr(self, "keyword_merge_writeback_btn"):
            self.keyword_merge_writeback_btn.setVisible(
                uses_keyword_merge
                and workbench_nav_for_work_mode(self._current_work_mode())
                != WorkbenchNavItem.KEYWORDS
            )
            self.keyword_merge_writeback_btn.setEnabled(
                not running and keyword_merge_ready_flag
            )

        if hasattr(self, "writeback_issues_toggle_btn"):
            show_issues_chrome = bool(spec.supports_translation_writeback)
            self.writeback_issues_toggle_btn.setVisible(show_issues_chrome)
            if show_issues_chrome:
                attention = bool(
                    str(getattr(summary, "status", "") or "")
                    in {"warn", "failed", "block", "unknown"}
                    or issues_ready
                    or apply_failure_ready
                    or repair_ready
                    or followup_ready
                )
                self._sync_writeback_issues_panel_visibility(
                    summary,
                    force_expand=attention,
                )
                self.writeback_issues_panel.setVisible(self._writeback_issues_expanded)
            else:
                self.writeback_issues_panel.setVisible(False)
                if hasattr(self, "writeback_issues_badge"):
                    self.writeback_issues_badge.setVisible(False)
        if hasattr(self, "writeback_primary_bar"):
            self.writeback_primary_bar.reflow()
        if hasattr(self, "writeback_issues_panel"):
            reflow = getattr(self.writeback_issues_panel, "reflow", None)
            if callable(reflow) and self.writeback_issues_panel.isVisible():
                reflow(force=False)

    def _show_retry_preview(
        self,
        retry_manifest_path: str,
        *,
        start_followup_on_confirm: bool = False,
    ) -> str:
        try:
            retry_manifest = self.state.load_manifest_file(retry_manifest_path)
        except ValueError as exc:
            message_box_warning(self, "无法预览补译包", str(exc))
            return "error"

        report = summarize_retry_manifest(
            retry_manifest,
            manifest_path=retry_manifest_path,
        )
        dialog = RetryPreviewDialog(self, report=report)
        dialog.exec()
        if not dialog.confirmed:
            return "cancelled"

        parent_path = report.parent_manifest_path or self._writeback_manifest_path
        if parent_path:
            self._retry_followup_confirmed.add(parent_path)
        summary = self._current_writeback_summary()
        self._update_writeback_action_buttons(
            summary,
            running=self._task_state().running,
        )
        if start_followup_on_confirm:
            self._start_retry_followup_workflow()
        else:
            self.statusBar().showMessage("已确认补译包范围。", 3000)
        return "confirmed"

    def _start_retry_followup_workflow(self, *, retry_manifest_path: str = "") -> bool:
        parent_path = self._writeback_manifest_path
        if not parent_path:
            message_box_information(self, "无法继续补译", "当前没有可用的父任务记录。")
            return False

        try:
            parent_manifest = self.state.load_manifest_file(parent_path)
        except ValueError as exc:
            message_box_warning(self, "无法继续补译", str(exc))
            return False

        if parent_path not in self._retry_followup_confirmed:
            resolved_retry_path = retry_manifest_path or existing_retry_manifest_path(parent_manifest)
            if not resolved_retry_path:
                message_box_information(self, "无法继续补译", "请先生成并预览补译包。")
                return False
            preview_result = self._show_retry_preview(resolved_retry_path)
            if preview_result != "confirmed":
                return False
            try:
                parent_manifest = self.state.load_manifest_file(parent_path)
            except ValueError as exc:
                message_box_warning(self, "无法继续补译", str(exc))
                return False

        resolved_retry_path = retry_manifest_path or existing_retry_manifest_path(parent_manifest)
        if not resolved_retry_path:
            message_box_information(self, "无法继续补译", "未找到补译任务记录。")
            return False

        try:
            self.state.load_manifest_file(resolved_retry_path)
        except ValueError as exc:
            message_box_warning(self, "无法继续补译", str(exc))
            return False

        workflow = create_retry_followup_workflow(
            resolved_retry_path,
            parent_path,
            submit_max_cost=self._submit_max_cost_from_config(),
        )
        next_step = workflow.current_step()
        if next_step is None:
            message_box_information(
                self,
                RETRY_FOLLOWUP_COPY["cannot_continue_title"],
                RETRY_FOLLOWUP_COPY["no_pending_steps"],
            )
            return False

        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._begin_translation_workflow(
            workflow,
            log_heading=(
                f"{RETRY_FOLLOWUP_COPY['log_heading_prefix']}："
                f"gemini_translate_batch.py {' '.join(next_step.args)}"
            ),
        )
        return True

    def _on_retry_followup_action(self) -> None:
        if not work_mode_spec(self._current_work_mode()).supports_translation_writeback:
            message_box_information(
                self,
                "当前模式不支持",
                "「继续补译」仅适用于批量翻译。",
            )
            return
        self._start_retry_followup_workflow()

    def _on_retry_action(self) -> None:
        summary = self._current_writeback_summary()
        mode = self._retry_button_mode(summary)
        if mode == "view":
            manifest = self._load_writeback_manifest()
            if manifest is None:
                return
            retry_path = existing_retry_manifest_path(manifest)
            if retry_path:
                self._show_retry_preview(retry_path)
            return

        if mode != "build" or not self._writeback_manifest_path:
            return

        manifest = self._load_writeback_manifest()
        if manifest is None:
            message_box_warning(self, "无法生成补译包", "无法读取当前任务记录。")
            return

        eligibility = assess_retry_eligibility(
            manifest,
            manifest_path=self._writeback_manifest_path,
        )
        reply = message_box_question(
            self,
            "确认生成补译包",
            "\n".join(
                [
                    eligibility.message,
                    "",
                    "将生成本地补译包。",
                    "界面不会自动提交云端任务；生成后会先让您预览范围。",
                ]
            ),
            yes_text="生成",
            no_text="取消",
            default="no",
        )
        if reply != "yes":
            return

        self._show_workbench_log_drawer()
        self._append_log(
            "\n=== 正在生成补译包："
            f"gemini_translate_batch.py {' '.join(build_retry_cli_args(self._writeback_manifest_path))} ===\n"
        )
        self._start_cli_command(
            CommandKind.BUILD_RETRY,
            self.state.get_batch_script_path(),
            build_retry_cli_args(self._writeback_manifest_path),
        )

    def _open_check_issues(self) -> None:
        manifest_path = self._writeback_manifest_path
        if not manifest_path:
            message_box_warning(self, "无法查看问题清单", "当前没有可用的任务记录。")
            return
        try:
            manifest = self.state.load_manifest_file(manifest_path)
        except ValueError as exc:
            message_box_warning(self, "无法查看问题清单", str(exc))
            return

        last_summary = manifest.get("last_check_summary")
        writeback_gate = (
            last_summary.get("writeback_gate")
            if isinstance(last_summary, dict)
            else None
        )
        structural_blocked = (
            isinstance(writeback_gate, dict)
            and int(writeback_gate.get("structural_blocker_count") or 0) > 0
        ) or (
            isinstance(writeback_gate, dict) is False
            and isinstance(last_summary, dict)
            and last_summary.get("safety_level") in {"warn", "block"}
        )
        if quality_issues_report_ready(
            manifest,
            manifest_path=manifest_path,
        ) and not structural_blocked:
            quality_report = build_quality_findings_report(
                manifest,
                manifest_path=manifest_path,
            )
            dialog = QualityFindingsDialog(
                self,
                report=quality_report,
                manifest=manifest,
                manifest_path=manifest_path,
            )
            dialog.quality_acknowledged.connect(self._on_quality_acknowledged)
            dialog.exec()
            self.statusBar().showMessage("已查看译文质量报警。", 3000)
            return

        report = build_check_issues_report(manifest, manifest_path=manifest_path)
        dialog = CheckIssuesDialog(
            self,
            report=report,
            show_repair_action=repair_action_ready(manifest, manifest_path=manifest_path),
        )
        dialog.repair_requested.connect(self._on_run_repair)
        dialog.exec()
        self.statusBar().showMessage("已查看检查问题清单。", 3000)

    def _on_quality_acknowledged(self) -> None:
        manifest_path = getattr(self, "_writeback_manifest_path", "")
        if not manifest_path:
            return
        state = getattr(self, "state", None)
        if state is not None:
            state.invalidate_manifest_file_cache(manifest_path)
        try:
            manifest = state.load_manifest_file(manifest_path)
        except ValueError:
            return
        summary = self._summarize_saved_batch_writeback(manifest)
        if summary is not None:
            self._set_writeback_summary(summary)
        self.statusBar().showMessage("质量报警确认状态已更新。", 3000)

    def _open_remediation_commands(self) -> None:
        self._refresh_diagnostics_context()
        if self._diagnostics_tab is not None:
            self.tab_widget.setCurrentWidget(self._diagnostics_tab)
        if hasattr(self, "diagnostics_inner_tabs"):
            self.diagnostics_inner_tabs.setCurrentIndex(1)
        self.statusBar().showMessage("已打开补救命令参考。", 3000)

    def _sync_doctor_details_toggle_chrome(self) -> None:
        set_disclosure_state(self.doctor_details_toggle, self._doctor_details_expanded)

    def _on_doctor_details_clicked(self) -> None:
        self._doctor_details_expanded = not self._doctor_details_expanded
        has_text = bool(self.doctor_details_label.text().strip())
        self.doctor_details_label.setVisible(self._doctor_details_expanded and has_text)
        self._sync_doctor_details_toggle_chrome()

    def _set_doctor_detail_facts(self, detail_facts: list[str] | None) -> None:
        lines = [line for line in (detail_facts or []) if str(line).strip()]
        if not lines:
            self._doctor_details_expanded = False
            self.doctor_details_toggle.setVisible(False)
            self.doctor_details_label.setText("")
            self.doctor_details_label.setVisible(False)
            self._sync_doctor_details_toggle_chrome()
            return
        self.doctor_details_label.setText("\n".join(lines))
        self.doctor_details_toggle.setVisible(True)
        self.doctor_details_label.setVisible(self._doctor_details_expanded)
        self._sync_doctor_details_toggle_chrome()

    def _clear_layout(self, layout: QLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            child_layout = item.layout()
            if child_layout is not None:
                self._clear_layout(child_layout)
                child_layout.deleteLater()

    def _notify_status(
        self,
        message: str,
        *,
        duration_ms: int = 3500,
        toast: bool = False,
        style: ToastStyle = ToastStyle.SUCCESS,
    ) -> None:
        """Use a toast for brief confirmations without duplicating status feedback."""
        if toast and self.isVisible():
            ToastNotification.show_toast(
                self,
                message,
                style,
                duration_ms=duration_ms,
            )
        else:
            self.statusBar().showMessage(message, duration_ms)

    def _copy_to_clipboard(self, text: str, *, kind: str = "command") -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        if kind == "path":
            message = "路径已复制到剪贴板。"
        else:
            message = "命令已复制到剪贴板。"
        self._notify_status(message, duration_ms=3000, toast=True)

    def _on_clear_log(self) -> None:
        self._clear_log_view()
        self._notify_status("运行日志已清空。", duration_ms=3000, toast=True)

    def _resolve_diagnostics_manifest_path(self) -> str | None:
        if self._workflow is not None and self._workflow.manifest_path:
            return self._workflow.manifest_path
        spec = work_mode_spec(self._current_work_mode())
        if spec.manifest_mode is None:
            return None
        if self._writeback_manifest_path:
            return self._writeback_manifest_path
        game_root = self.state.get_game_root()
        latest_manifest = (
            self.state.get_latest_manifest_path_for_mode(game_root, spec.mode)
            if game_root is not None
            else None
        )
        return str(latest_manifest) if latest_manifest is not None else None

    def _load_diagnostics_manifest(self, manifest_path: str | None) -> dict[str, object] | None:
        if not manifest_path:
            return None
        try:
            return self.state.load_manifest_file(manifest_path)
        except ValueError:
            return None

    def _current_diagnostics_manifest(self) -> tuple[str, dict[str, object] | None]:
        spec = work_mode_spec(self._current_work_mode())
        if spec.manifest_mode is None:
            return "", None

        if self._workflow is not None and self._workflow.manifest_path:
            manifest_path = self._workflow.manifest_path
        elif self._writeback_manifest_path:
            manifest_path = self._writeback_manifest_path
        else:
            game_root = self.state.get_game_root()
            latest_manifest = (
                self.state.get_latest_manifest_path_for_mode(game_root, spec.mode)
                if game_root is not None else None
            )
            manifest_path = str(latest_manifest) if latest_manifest is not None else ""
        manifest = self._load_diagnostics_manifest(manifest_path or None)
        return manifest_path, manifest

    def _update_probe_btn_enabled(
        self,
        *,
        running: bool | None = None,
        manifest_path: str | None = None,
        manifest: dict[str, object] | None = None,
    ) -> None:
        task_state = self._task_state()
        if not hasattr(self, "probe_btn"):
            task_state.can_probe = False
            return
        if running is None:
            running = task_state.running
        if manifest_path is None:
            manifest_path, manifest = self._current_diagnostics_manifest()
        from engine_adapters.project_config import engine_supports_operation

        ready, _message = translation_probe_ready(manifest_path, manifest)
        enabled = (
            not running
            and ready
            and engine_supports_operation(self._active_project_engine(), "probe")
        )
        task_state.can_probe = enabled
        self.probe_btn.setEnabled(enabled)

    def _resolve_keyword_merge_glossary_path(self) -> str:
        from quality_review import keyword_glossary_merge as merge_mod

        config = self.state.load_translator_config()
        game_root = str(self.state.get_game_root() or "")
        tool_root = str(self.state.get_tool_root())
        return merge_mod.resolve_glossary_path_from_config(
            config,
            game_root=game_root,
            tool_root=tool_root,
        )

    def _validated_cached_keyword_merge_candidates_path(self) -> str:
        cached_candidates = self._keyword_merge_candidates_path
        if not cached_candidates or not os.path.isfile(cached_candidates):
            if cached_candidates:
                self._keyword_merge_candidates_path = ""
            return ""

        state = getattr(self, "state", None)
        if state is None:
            return cached_candidates

        game_root = state.get_game_root()
        if game_root is not None:
            try:
                root = Path(canonical_abs_path(str(game_root)))
                candidate = Path(canonical_abs_path(cached_candidates))
                if candidate == root or root in candidate.parents:
                    return cached_candidates
            except (OSError, ValueError):
                pass

        keyword_manifest_path, keyword_manifest = self._latest_keyword_extraction_manifest()
        expected = keyword_merge_candidates_path_from_manifest(
            keyword_manifest_path,
            keyword_manifest,
        )
        if expected:
            try:
                if (
                    canonical_abs_path(cached_candidates).lower()
                    == canonical_abs_path(expected).lower()
                ):
                    return cached_candidates
            except (OSError, ValueError):
                pass

        self._keyword_merge_candidates_path = ""
        return ""

    def _latest_keyword_extraction_manifest(
        self,
    ) -> tuple[str, dict[str, object] | None]:
        state = getattr(self, "state", None)
        if state is None:
            return "", None
        game_root = state.get_game_root()
        if game_root is None:
            return "", None
        latest_manifest = state.get_latest_manifest_path_for_mode(
            game_root,
            WorkMode.SYNC_KEYWORD_EXTRACTION
            if self._current_work_mode() == WorkMode.SYNC_KEYWORD_EXTRACTION
            else WorkMode.KEYWORD_EXTRACTION,
        )
        if latest_manifest is None:
            return "", None
        manifest_path = str(latest_manifest)
        return manifest_path, self._load_diagnostics_manifest(manifest_path)

    def _resolve_keyword_merge_candidates_path(
        self,
        *,
        manifest_path: str = "",
        manifest: dict[str, object] | None = None,
    ) -> str:
        if not manifest_path and manifest is None:
            # #539: an explicitly opened candidate file is the user's current
            # review target; manifest-driven callers keep their own manifest.
            selection = self._current_keyword_candidate_selection()
            if selection is not None:
                return selection.candidates_path
        cached_candidates = self._validated_cached_keyword_merge_candidates_path()
        if cached_candidates:
            return cached_candidates
        if manifest is None and manifest_path:
            state = getattr(self, "state", None)
            if state is not None:
                try:
                    manifest = state.load_manifest_file(manifest_path)
                except ValueError:
                    manifest = None
        if not manifest_path:
            manifest_path, manifest = self._current_diagnostics_manifest()
        elif manifest is None and getattr(self, "state", None) is None:
            manifest_path = ""
        resolved = keyword_merge_candidates_path_from_manifest(manifest_path, manifest)
        if resolved:
            return resolved
        writeback_manifest_path = getattr(self, "_writeback_manifest_path", "")
        if writeback_manifest_path:
            writeback_manifest = None
            state = getattr(self, "state", None)
            if state is not None:
                try:
                    writeback_manifest = state.load_manifest_file(writeback_manifest_path)
                except ValueError:
                    writeback_manifest = None
            resolved = keyword_merge_candidates_path_from_manifest(
                writeback_manifest_path,
                writeback_manifest,
            )
            if resolved:
                return resolved
        keyword_manifest_path, keyword_manifest = self._latest_keyword_extraction_manifest()
        return keyword_merge_candidates_path_from_manifest(
            keyword_manifest_path,
            keyword_manifest,
        )

    @staticmethod
    def _same_project_path(left: str, right: str) -> bool:
        """Case-insensitive canonical path comparison for project identity."""
        try:
            return (
                canonical_abs_path(left).casefold()
                == canonical_abs_path(right).casefold()
            )
        except (OSError, ValueError):
            return False

    def _current_keyword_candidate_selection(self) -> KeywordCandidateSelection | None:
        """Return the opened candidate file while it still matches this project.

        #539: a file opened through 打开候选文件 is bound to the ``game_root`` and
        the glossary target captured at that moment. A project switch, a glossary
        retarget or a removed candidate file drops the stale context (and bumps
        the candidate generation) instead of letting the page keep merging a
        review into the previous target.
        """
        selection = self._keyword_candidate_selection
        if selection is None:
            return None
        state = getattr(self, "state", None)
        game_root = str(state.get_game_root() or "") if state is not None else ""
        if not game_root or not os.path.isfile(selection.candidates_path):
            self._drop_keyword_candidate_selection()
            return None
        if not self._same_project_path(game_root, selection.game_root):
            self._drop_keyword_candidate_selection()
            return None
        try:
            glossary_now = self._resolve_keyword_merge_glossary_path()
        except Exception:
            glossary_now = ""
        if not self._same_project_path(glossary_now, selection.glossary_path):
            self._drop_keyword_candidate_selection()
            return None
        return selection

    def _drop_keyword_candidate_selection(self) -> None:
        """Forget the current candidate selection and invalidate open reviews."""
        self._keyword_candidate_selection = None
        self._keyword_candidate_generation = int(
            self._keyword_candidate_generation
        ) + 1

    def _keyword_candidate_open_state(
        self,
        *,
        running: bool | None = None,
    ) -> tuple[bool, str]:
        """Return (enabled, reason) for the standalone 打开候选文件 entry (#539)."""
        if running is None:
            running = self._task_page_running_chrome()
        state = getattr(self, "state", None)
        game_root = str(state.get_game_root() or "") if state is not None else ""
        return keyword_candidate_open_ready(
            running=running,
            game_root=game_root,
            project_ready=self._doctor_allows_translate_action(),
        )

    def _keyword_candidate_info_text(self) -> str:
        """Render the loaded candidate context; empty when nothing is opened."""
        selection = self._current_keyword_candidate_selection()
        if selection is None:
            return ""
        return format_keyword_candidate_selection(selection)

    def _keyword_candidate_default_dir(self) -> str:
        state = getattr(self, "state", None)
        if state is None:
            return ""
        return str(state.get_game_root() or state.get_tool_root() or "")

    def _choose_keyword_candidates_file(self) -> str:
        """Ask for one keyword candidate JSONL; an empty result means cancel."""
        picked, _filter = QFileDialog.getOpenFileName(
            self,
            KEYWORD_CANDIDATE_COPY["open_dialog_title"],
            self._keyword_candidate_default_dir(),
            KEYWORD_CANDIDATE_COPY["open_dialog_filter"],
        )
        return str(picked or "").strip()

    def _load_keyword_candidate_selection(
        self,
        candidates_path: str,
        *,
        source: str = "external",
    ) -> KeywordCandidateSelection | None:
        """Parse one candidate JSONL through the shared merge service (#539).

        Returns ``None`` after explaining why for unreadable, invalid or empty
        files, so an unusable file can never enable the merge action.
        """
        state = getattr(self, "state", None)
        if state is None:
            return None
        game_root = str(state.get_game_root() or "")
        try:
            rows, candidates, glossary_path, macro_path = load_keyword_merge_context(
                candidates_path=candidates_path,
                config=state.load_translator_config(),
                game_root=game_root,
                tool_root=str(state.get_tool_root()),
            )
        except ValueError as exc:
            message_box_warning(self, KEYWORD_CANDIDATE_COPY["invalid_title"], str(exc))
            return None
        if not rows:
            message_box_information(
                self,
                KEYWORD_CANDIDATE_COPY["empty_title"],
                KEYWORD_CANDIDATE_COPY["empty_body"],
            )
            return None
        return KeywordCandidateSelection(
            candidates_path=candidates_path,
            game_root=game_root,
            glossary_path=glossary_path,
            macro_path=macro_path,
            candidate_total=len(candidates),
            mergeable_total=len(rows),
            source=source,
        )

    def _on_open_keyword_candidates(self) -> None:
        """Open an existing keyword candidate file for review (#539).

        Independent from extraction: it only resolves and displays the candidate
        context (source, counts, glossary target) and never writes the glossary.
        """
        ready, reason = self._keyword_candidate_open_state()
        if not ready:
            message_box_information(
                self,
                KEYWORD_CANDIDATE_COPY["unavailable_title"],
                reason,
            )
            return
        picked = self._choose_keyword_candidates_file()
        if not picked:
            # Cancelling a file dialog keeps the already loaded candidate.
            return
        selection = self._load_keyword_candidate_selection(picked)
        if selection is None:
            return
        self._keyword_candidate_selection = selection
        self._keyword_candidate_generation = int(
            self._keyword_candidate_generation
        ) + 1
        self._sync_keywords_page_controls()
        self._update_keyword_merge_btn_enabled()
        self.statusBar().showMessage(
            f"{KEYWORD_CANDIDATE_COPY['open_action']}：{picked}"
            f"（可审核 {selection.mergeable_total} 条）",
            8000,
        )

    def _remember_keyword_merge_candidates(self, candidates_path: str) -> None:
        """Adopt an extraction-produced candidate file as the current target.

        A fresh batch/sync extraction result supersedes an earlier manual pick
        from 打开候选文件 (#539) and invalidates any review opened before it.
        """
        if not candidates_path:
            return
        self._keyword_merge_candidates_path = candidates_path
        self._keyword_candidate_selection = None
        self._keyword_candidate_generation = int(
            self._keyword_candidate_generation
        ) + 1

    def _keyword_review_stale_reason(self, review: KeywordReviewContext) -> str:
        """Explain why an open review no longer matches the live context (#539).

        Re-reads the live project, candidate identity, candidate content version
        and glossary target; a non-empty result means the dialog must not write.
        """
        state = getattr(self, "state", None)
        current_game_root = str(state.get_game_root() or "") if state is not None else ""
        try:
            current_glossary = self._resolve_keyword_merge_glossary_path()
        except Exception:
            current_glossary = ""
        current_candidates_path = self._resolve_keyword_merge_candidates_path()
        current = KeywordReviewContext(
            candidates_path=current_candidates_path,
            fingerprint=keyword_candidate_content_fingerprint(
                current_candidates_path
            ),
            game_root=current_game_root,
            glossary_path=current_glossary,
            generation=int(self._keyword_candidate_generation),
        )
        return keyword_review_context_stale_reason(
            review,
            current,
        )

    def _update_keyword_merge_btn_enabled(self, *, running: bool | None = None) -> None:
        if not hasattr(self, "keyword_merge_btn"):
            return
        if running is None:
            running = self._task_state().running
        candidates_path = self._resolve_keyword_merge_candidates_path()
        glossary_path = self._resolve_keyword_merge_glossary_path()
        ready, message = keyword_merge_ready(
            candidates_path=candidates_path,
            glossary_path=glossary_path,
        )
        self.keyword_merge_btn.setEnabled(not running and ready)
        primary_hint = "主入口在工作台「关键词 / 术语」结果区。"
        if ready:
            self.keyword_merge_btn.setToolTip(
                f"{primary_hint} {KEYWORD_CANDIDATE_COPY['merge_tooltip']}",
            )
        elif message:
            self.keyword_merge_btn.setToolTip(
                f"{primary_hint} {message} 也可在该页先用「{KEYWORD_CANDIDATE_COPY['open_action']}」加载已有候选。",
            )
        else:
            self.keyword_merge_btn.setToolTip(
                f"{primary_hint} {KEYWORD_CANDIDATE_COPY['merge_tooltip']}",
            )

    def _on_open_keyword_merge(self) -> None:
        """Review the resolved candidates and merge only what the user checks.

        File picking belongs to the standalone 打开候选文件 entry (#539): this
        callback only continues once a candidate file is resolved from that
        entry or from an extraction result.
        """
        from quality_review.keyword_glossary_merge import load_macro_setting_text

        candidates_path = self._resolve_keyword_merge_candidates_path()
        if not candidates_path:
            message_box_information(
                self,
                KEYWORD_CANDIDATE_COPY["merge_unavailable_title"],
                KEYWORD_CANDIDATE_COPY["merge_no_candidates"],
            )
            return
        glossary_path = self._resolve_keyword_merge_glossary_path()
        ready, message = keyword_merge_ready(
            candidates_path=candidates_path,
            glossary_path=glossary_path,
        )
        if not ready:
            message_box_information(
                self,
                KEYWORD_CANDIDATE_COPY["merge_unavailable_title"],
                message,
            )
            return
        # #539: freeze the candidate identity plus the exact content version this
        # review read; the dialog refuses a late write once anything moves on.
        try:
            snapshot = read_keyword_candidate_snapshot(candidates_path)
        except ValueError as exc:
            message_box_warning(self, KEYWORD_CANDIDATE_COPY["invalid_title"], str(exc))
            return
        try:
            rows, candidates, resolved_glossary_path, _macro_path = load_keyword_merge_context(
                candidates_path=candidates_path,
                config=self.state.load_translator_config(),
                game_root=str(self.state.get_game_root() or ""),
                tool_root=str(self.state.get_tool_root()),
                candidates_text=snapshot.text,
            )
        except ValueError as exc:
            message_box_warning(self, KEYWORD_CANDIDATE_COPY["invalid_title"], str(exc))
            return
        if not rows:
            message_box_information(
                self,
                KEYWORD_CANDIDATE_COPY["empty_title"],
                KEYWORD_CANDIDATE_COPY["empty_body"],
            )
            return

        review_context = KeywordReviewContext(
            candidates_path=candidates_path,
            fingerprint=snapshot.fingerprint,
            game_root=str(self.state.get_game_root() or ""),
            glossary_path=resolved_glossary_path,
            generation=int(self._keyword_candidate_generation),
        )
        dialog = KeywordMergeDialog(
            self,
            rows=rows,
            candidates_path=candidates_path,
            glossary_path=resolved_glossary_path,
            candidates=candidates,
            **({'editable_review': True, 'macro_setting_text': load_macro_setting_text(_macro_path)}
               if self._active_project_engine() == 'sugarcube' else {}),
            pre_write_check=partial(
                self._keyword_review_stale_reason,
                review_context,
            ),
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        result = dialog.result
        if result is None:
            return

        merge_summary = summarize_keyword_merge_result(result.summary)
        self.statusBar().showMessage(merge_summary["message"], 8000)
        if result.summary.wrote_glossary:
            self._keyword_merge_candidates_path = candidates_path
        manifest_path, manifest = self._current_diagnostics_manifest()
        base_context = build_diagnostics_context(
            engine=self._active_project_engine(),
            latest_manifest_path=manifest_path or None,
            manifest=manifest,
            batch_script_path=str(self.state.get_batch_script_path()),
            logs_dir=str(self.state.get_logs_dir()),
            python_exe=sys.executable,
            submit_max_cost=self._submit_max_cost_from_config(),
            game_root=str(self.state.get_game_root() or ""),
        )
        merged_context = DiagnosticsContext(
            status=str(merge_summary["status"]),
            heading=str(merge_summary["heading"]),
            message=str(merge_summary["message"]),
            facts=[*merge_summary["facts"], *base_context.facts],
            paths=base_context.paths,
            commands=base_context.commands,
            manifest_json_preview=base_context.manifest_json_preview,
        )
        self._set_diagnostics_context(merged_context)
        self._sync_keywords_page_controls()
        self._update_keyword_merge_btn_enabled()

    def _active_project_engine(self) -> str:
        """Use the saved project configuration already loaded by the workbench."""
        config = getattr(self, "_context_library_config_snapshot", None)
        if not isinstance(config, dict):
            return "renpy"
        from engine_adapters.project_config import project_engine

        if "engine" in config:
            try:
                return project_engine(config)
            except (ValueError, TypeError):
                return "renpy"
        state = getattr(self, "state", None)
        game_root = (
            state.get_game_root()
            if state is not None and callable(getattr(state, "get_game_root", None))
            else None
        )
        config_path = getattr(state, "config_path", None) if state is not None else None
        probe = (
            config
            if "game_root" in config or not game_root
            else {**config, "game_root": str(game_root)}
        )
        try:
            return project_engine(probe, config_file=config_path)
        except (ValueError, TypeError, OSError):
            return "renpy"

    def _update_compare_variants_btn_enabled(
        self,
        *,
        running: bool | None = None,
        manifest_path: str | None = None,
        manifest: dict[str, object] | None = None,
    ) -> None:
        if not hasattr(self, "compare_variants_btn"):
            return
        if running is None:
            running = self._task_state().running
        if manifest_path is None:
            manifest_path, manifest = self._current_diagnostics_manifest()
        engine = self._active_project_engine()
        if hasattr(self, "sugarcube_batch_preflight_btn"):
            self.sugarcube_batch_preflight_btn.setVisible(engine == "sugarcube")
            self.sugarcube_batch_preflight_btn.setEnabled(engine == "sugarcube" and not running)
        if hasattr(self, "sugarcube_batch_remote_btn"):
            self.sugarcube_batch_remote_btn.setVisible(engine == "sugarcube")
            self.sugarcube_batch_remote_btn.setEnabled(engine == "sugarcube" and not running)
        ready, message = translation_ab_experiment_ready(manifest_path, manifest, engine=engine)
        self.compare_variants_btn.setEnabled(not running and ready)
        if ready:
            self.compare_variants_btn.setToolTip(
                "用同一批 manifest chunk 并排比较多个配置变体的同步译文，不会写回游戏文件。",
            )
        elif message:
            self.compare_variants_btn.setToolTip(message)

    def _update_split_btn_enabled(
        self,
        *,
        running: bool | None = None,
        manifest_path: str | None = None,
        manifest: dict[str, object] | None = None,
    ) -> None:
        task_state = self._task_state()
        if not hasattr(self, "split_btn"):
            task_state.can_split = False
            return
        if running is None:
            running = task_state.running
        if manifest_path is None:
            manifest_path, manifest = self._current_diagnostics_manifest()
        from engine_adapters.project_config import engine_supports_operation

        ready, _message = translation_split_ready(manifest_path, manifest)
        enabled = (
            not running
            and ready
            and engine_supports_operation(self._active_project_engine(), "split")
        )
        task_state.can_split = enabled
        self.split_btn.setEnabled(enabled)

    def _refresh_manifest_derived_ui(
        self,
        *,
        refresh_writeback: bool = False,
        refresh_diagnostics: bool = False,
    ) -> bool:
        """Refresh manifest views and report whether a current task was loaded."""
        spec = work_mode_spec(self._current_work_mode())
        game_root = self.state.get_game_root()
        latest_manifest = None
        manifest = None

        needs_manifest = (
            (spec.supports_resume and not self._task_state().running)
            or refresh_writeback
            or refresh_diagnostics
        )
        if needs_manifest and game_root is not None and (
            spec.manifest_mode is not None or spec.mode == WorkMode.SYNC_KEYWORD_EXTRACTION
        ):
            latest_manifest, manifest = self.state.load_latest_resume_manifest_for_mode(
                game_root,
                spec.mode,
            )

        self._refresh_workflow_from_latest_manifest(
            latest_manifest=latest_manifest,
            manifest=manifest,
        )
        if refresh_writeback:
            self._refresh_writeback_from_latest_manifest(
                latest_manifest=latest_manifest,
                manifest=manifest,
            )
        if refresh_diagnostics:
            self._refresh_diagnostics_context(
                latest_manifest_path=latest_manifest,
                manifest=manifest,
            )
        return manifest is not None

    def _diagnostics_manifest_mtime_ns(self, manifest_path: str | None) -> int:
        if not manifest_path:
            return -1
        try:
            return Path(manifest_path).stat().st_mtime_ns
        except OSError:
            return -1

    def _diagnostics_file_signature(self, path: str) -> tuple[int, int, int, int] | None:
        """Identify an unchanged UI preview, including atomic file replacement."""
        if not path:
            return None
        try:
            stat = Path(path).stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, stat.st_ino

    def _refresh_diagnostics_context(
        self,
        *,
        latest_manifest_path: Path | str | None = None,
        manifest: dict[str, object] | None = None,
        force: bool = False,
    ) -> None:
        spec = work_mode_spec(self._current_work_mode())
        running = self._task_state().running
        game_root = self.state.get_game_root()
        usage_ledger_path = ""
        if game_root is not None:
            try:
                usage_ledger_path = model_usage_ledger.usage_ledger_path(game_root)
            except model_usage_ledger.UsageLedgerError:
                usage_ledger_path = ""
        usage_ledger_mtime = self._diagnostics_manifest_mtime_ns(
            usage_ledger_path or None
        )
        if spec.mode == WorkMode.SYNC_TRANSLATION:
            sync_preview_path = self.sync_translation_page.preview_manifest_path()
            diagnostics_engine = self._active_project_engine()
            sync_preview_signature = self._diagnostics_file_signature(sync_preview_path)
            input_key = (
                "sync",
                str(self.state.get_sync_script_path()),
                str(self.state.get_batch_script_path()),
                sync_preview_path,
                sync_preview_signature,
                sys.executable,
                str(game_root or ""),
                usage_ledger_mtime,
                running,
                diagnostics_engine,
            )
            if not force and self._diagnostics_refresh_input_key == input_key:
                return
            sync_preview_manifest = None
            if sync_preview_path:
                try:
                    loaded_preview = json.loads(
                        Path(sync_preview_path).read_text(encoding="utf-8-sig")
                    )
                    if isinstance(loaded_preview, dict):
                        sync_preview_manifest = loaded_preview
                except (OSError, UnicodeError, json.JSONDecodeError):
                    sync_preview_manifest = None
            context = sync_diagnostics_context(
                engine=diagnostics_engine,
                sync_script_path=str(self.state.get_sync_script_path()),
                batch_script_path=str(self.state.get_batch_script_path()),
                game_root=str(game_root or ""),
                python_exe=sys.executable,
                preview_manifest_path=sync_preview_path,
                preview_manifest=sync_preview_manifest,
            )
            self._set_diagnostics_context(context)
            self._diagnostics_refresh_input_key = input_key
            self._update_probe_btn_enabled(running=running, manifest_path="", manifest=None)
            self._update_compare_variants_btn_enabled(
                running=running,
                manifest_path="",
                manifest=None,
            )
            self._update_keyword_merge_btn_enabled(running=running)
            self._update_split_btn_enabled(running=running, manifest_path="", manifest=None)
            return

        uses_batch_manifest = spec.manifest_mode is not None
        latest_manifest = latest_manifest_path
        if latest_manifest is None and uses_batch_manifest and game_root is not None:
            latest_manifest = self.state.get_latest_manifest_path_for_mode(
                game_root,
                spec.mode,
            )
        if self._workflow is not None and self._workflow.manifest_path:
            manifest_path = self._workflow.manifest_path
        elif self._writeback_manifest_path:
            manifest_path = self._writeback_manifest_path
        else:
            manifest_path = str(latest_manifest) if latest_manifest is not None else None
        shared_path = str(manifest_path or "")
        submit_max_cost = self._submit_max_cost_from_config()
        diagnostics_engine = self._active_project_engine()
        input_key = (
            "batch",
            spec.mode.value,
            str(game_root or ""),
            str(latest_manifest or ""),
            shared_path,
            self._diagnostics_manifest_mtime_ns(shared_path or None),
            str(self.state.get_batch_script_path()),
            str(self.state.get_logs_dir()),
            submit_max_cost,
            running,
            usage_ledger_mtime,
            diagnostics_engine,
        )
        if not force and self._diagnostics_refresh_input_key == input_key:
            # Inputs unchanged since last tab visit — skip disk/widget rebuild.
            return

        if manifest is None or (
            manifest_path
            and str(manifest.get("_manifest_path", "")) != str(manifest_path)
        ):
            manifest = self._load_diagnostics_manifest(manifest_path)
        context = build_diagnostics_context(
            engine=diagnostics_engine,
            latest_manifest_path=str(latest_manifest) if latest_manifest is not None else None,
            manifest=manifest,
            batch_script_path=str(self.state.get_batch_script_path()),
            logs_dir=str(self.state.get_logs_dir()),
            python_exe=sys.executable,
            submit_max_cost=submit_max_cost,
            game_root=str(game_root or ""),
        )
        self._set_diagnostics_context(context)
        self._diagnostics_refresh_input_key = input_key
        # Share one loaded manifest across button readiness checks (tab switch hot path).
        self._update_probe_btn_enabled(
            running=running,
            manifest_path=shared_path,
            manifest=manifest,
        )
        self._update_compare_variants_btn_enabled(
            running=running,
            manifest_path=shared_path,
            manifest=manifest,
        )
        self._update_keyword_merge_btn_enabled(running=running)
        self._update_split_btn_enabled(
            running=running,
            manifest_path=shared_path,
            manifest=manifest,
        )

    def _set_diagnostics_context(self, context: DiagnosticsContext) -> None:
        fingerprint = (
            context.status,
            context.heading,
            context.message,
            tuple(context.facts),
            tuple((entry.label, entry.path) for entry in context.paths),
            tuple((command.label, command.command) for command in context.commands),
            context.manifest_json_preview,
        )
        if self._diagnostics_context_fingerprint == fingerprint:
            return
        self._diagnostics_context_fingerprint = fingerprint

        self.diagnostics_status_label.set_status(context.status, context.heading)
        self.diagnostics_message_label.setText(context.message)
        self.diagnostics_facts_label.setText("\n".join(context.facts))

        self._clear_layout(self.diagnostics_paths_layout)
        if context.paths:
            for entry in context.paths:
                row_host = QWidget()
                row_layout = QHBoxLayout(row_host)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(8)
                row_layout.addWidget(QLabel(f"{entry.label}："))
                path_edit = QLineEdit(entry.path)
                path_edit.setReadOnly(True)
                path_edit.setObjectName("diagnostics_path_edit")
                row_layout.addWidget(path_edit, 1)
                copy_btn = QPushButton("复制")
                copy_btn.setObjectName("secondary_btn")
                copy_btn.clicked.connect(
                    lambda _checked=False, text=entry.path: self._copy_to_clipboard(
                        text,
                        kind="path",
                    )
                )
                row_layout.addWidget(copy_btn)
                self.diagnostics_paths_layout.addWidget(row_host)
        else:
            placeholder = QLabel("暂无已生成的报告或数据文件。")
            placeholder.setWordWrap(True)
            placeholder.setObjectName("config_hint_label")
            self.diagnostics_paths_layout.addWidget(placeholder)

        self._clear_layout(self.diagnostics_commands_layout)
        if context.commands:
            for command in context.commands:
                row_host = QWidget()
                row_layout = QHBoxLayout(row_host)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(8)
                row_layout.addWidget(QLabel(f"{command.label}："))
                command_edit = QLineEdit(command.command)
                command_edit.setReadOnly(True)
                command_edit.setObjectName("diagnostics_command_edit")
                command_edit.setToolTip(
                    DIAGNOSTICS_LOG_COPY["command_field_hint"]
                )
                command_edit.setAccessibleDescription(
                    DIAGNOSTICS_LOG_COPY["command_field_hint"]
                )
                row_layout.addWidget(command_edit, 1)
                copy_btn = QPushButton("复制")
                copy_btn.setObjectName("secondary_btn")
                copy_btn.clicked.connect(
                    lambda _checked=False, text=command.command: self._copy_to_clipboard(text)
                )
                row_layout.addWidget(copy_btn)
                self.diagnostics_commands_layout.addWidget(row_host)
        else:
            placeholder = QLabel("开始翻译任务后，这里会出现可复制的手动命令。")
            placeholder.setWordWrap(True)
            placeholder.setObjectName("config_hint_label")
            self.diagnostics_commands_layout.addWidget(placeholder)

        self.diagnostics_manifest_preview.setPlainText(context.manifest_json_preview)

    def _current_work_mode(self) -> WorkMode:
        return normalize_work_mode(self._work_mode)

    def _litellm_provider_registry(self):
        """Use page edits when loaded, otherwise the saved provider configuration."""
        page = self._litellm_page()
        if page is not None:
            return page._custom_litellm_providers
        config = self.state.load_translator_config()
        sync = self._config_section(config, "sync")
        try:
            return custom_provider_registry(
                sync.get("custom_litellm_providers") or [], allow_import=False
            )
        except (TypeError, ValueError):
            # The LiteLLM page reports invalid provider config and blocks save.
            # Merely opening the keys page must remain possible for recovery.
            return {}

    def _litellm_keys_page_provider(self) -> str:
        combo = self._settings_widget("litellm_keys_provider_combo")
        if combo is None:
            return ""
        index = combo.currentIndex()
        if index >= 0 and combo.currentText() == combo.itemText(index):
            data = combo.itemData(index)
            provider = str(data or "").strip().lower()
            if provider:
                return provider
        return resolve_provider_id(combo.currentText()) or ""

    def _populate_litellm_keys_provider_combo(self, *, selected: str = "") -> None:
        """Fill keys-page provider list: common + online cache + free-typed ids."""
        combo = self._settings_widget("litellm_keys_provider_combo")
        if combo is None:
            return
        previous = selected or self._litellm_keys_page_provider()
        cache = getattr(self, "_litellm_cache", None)
        cached_providers = ()
        if cache is not None:
            cached_providers = getattr(cache.providers, "values", ()) or ()
        # Prefer current LiteLLM page selection when keys page has no choice yet.
        litellm_selected = ""
        try:
            litellm_selected = self._current_litellm_provider()
        except Exception:
            litellm_selected = ""
        providers = credential_provider_candidates(
            cached_providers,
            (previous, litellm_selected, *self._litellm_provider_registry()),
            include_ollama=False,
        )
        choose = resolve_provider_id(previous) or resolve_provider_id(litellm_selected)
        combo.blockSignals(True)
        combo.clear()
        for provider in providers:
            combo.addItem(
                provider_display_label(provider, self._litellm_provider_registry()),
                provider,
            )
        if choose:
            index = combo.findData(choose)
            if index < 0:
                combo.addItem(
                    provider_display_label(choose, self._litellm_provider_registry()),
                    choose,
                )
                index = combo.findData(choose)
            combo.setCurrentIndex(index)
        else:
            combo.setCurrentIndex(-1)
            if combo.isEditable():
                combo.lineEdit().clear()
        combo.blockSignals(False)

    def _refresh_litellm_keys_page_status(self) -> None:
        label = self._settings_widget("litellm_keys_status_label")
        if label is None:
            return
        # Keep the combo in sync with newly cached online providers when possible.
        self._populate_litellm_keys_provider_combo()
        provider = self._litellm_keys_page_provider()
        if not provider:
            label.setText(
                "请选择或输入 Provider（常用 + 已联网加载的供应商均可；"
                "也可手填自定义 id）。"
            )
            return
        label.setText(self._litellm_saved_key_message(provider, force_reload=True))

    def _open_litellm_provider_key_dialog(self, provider: str) -> bool:
        """Open multi-key manager for one LiteLLM provider; return True if saved."""
        provider = str(provider or "").strip().lower()
        provider = resolve_provider_id(provider) or provider
        if not provider:
            message_box_information(self, "缺少 Provider", "请先选择 Provider。")
            return False
        if provider == "ollama":
            message_box_information(
                self,
                "无需 API Key",
                "Ollama 通常不需要 API Key；请确保本地服务可访问。",
            )
            return False
        try:
            store = load_provider_key_store(provider)
        except ProviderCredentialStoreError as exc:
            message_box_warning(self, "无法读取密钥", str(exc))
            return False
        label = provider_display_label(provider, self._litellm_provider_registry())
        dialog = ApiKeyDialog(
            self,
            keys=list(store.keys),
            active_index=store.active_index,
            support_active_key=True,
            title=f"管理 {label} API Key",
            intro=(
                f"{label} 密钥保存在操作系统凭据管理器中，与 Gemini 的 api_keys.json 完全分离；"
                "不会上传或写入 translator_config.json。"
                "可添加多个 Key；删除或调整后点「保存」生效。"
                "「设为当前使用」指定联网加载模型与同步请求优先使用的那一把。"
            ),
        )
        # Compare against QDialog.DialogCode so tests can patch ApiKeyDialog.
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        try:
            store_provider_key_store(
                provider,
                dialog.result_keys(),
                active_index=dialog.result_active_index(),
            )
        except (ValueError, ProviderCredentialStoreError) as exc:
            message_box_warning(self, "无法保存密钥", str(exc))
            return False
        page = self._litellm_page()
        if page is not None:
            page.invalidate_saved_key_status(provider)
        self._refresh_litellm_credential_status()
        self._refresh_litellm_keys_page_status()
        self._refresh_litellm_catalog_status()
        count = len(dialog.result_keys())
        self.statusBar().showMessage(
            f"已保存 {label} 密钥（共 {count} 把）。",
            5000,
        )
        self._append_log(f"LiteLLM {provider} 密钥已更新（数量：{count}）。")
        return True

    def _on_manage_litellm_keys(self) -> None:
        self._open_litellm_provider_key_dialog(self._current_litellm_provider())

    def _on_manage_litellm_keys_from_keys_page(self) -> None:
        self._open_litellm_provider_key_dialog(self._litellm_keys_page_provider())

    def _saved_sync_backend(self) -> str:
        try:
            config = self.state.load_translator_config()
        except Exception:
            return "gemini"
        sync = config.get("sync") if isinstance(config, dict) else None
        if not isinstance(sync, dict):
            return "gemini"
        value = str(sync.get("backend") or "gemini").strip().lower()
        return value if value in {"gemini", "litellm"} else "gemini"

    def _refresh_litellm_install_action_gating(self) -> None:
        """Disable only LiteLLM-backed task actions while installation is active."""
        mode = self._current_work_mode()
        if self._litellm_install_blocks_mode(mode):
            self._set_start_action_enabled(False)
            self._sync_task_shortcuts()
            self._sync_sync_translation_page_controls()
            self._sync_keywords_page_controls()
            self._sync_revision_page_controls()

    def _litellm_install_blocks_mode(self, mode: WorkMode) -> bool:
        return (
            self._litellm_install_running()
            and self._saved_sync_backend() == "litellm"
            and mode in self._sync_work_modes_requiring_api_key()
        )

    def _ensure_litellm_install_controller(self) -> OptionalFeatureInstallController:
        controller = getattr(self, "_litellm_install", None)
        if controller is not None:
            return controller
        controller = build_litellm_controller(self)
        controller.output_received.connect(self._on_optional_feature_install_output)
        controller.state_changed.connect(self._on_litellm_install_state_changed)
        controller.finished.connect(self._on_litellm_install_finished)
        self._litellm_install = controller
        return controller

    def _litellm_install_running(self) -> bool:
        controller = getattr(self, "_litellm_install", None)
        if controller is not None and controller.is_running():
            return True
        # Lightweight unit tests may force busy state without a QProcess.
        return bool(getattr(self, "_litellm_install_active", False))

    def _on_install_litellm(self) -> None:
        controller = self._ensure_litellm_install_controller()
        if controller.is_running():
            return
        started, message = controller.start_install()
        if not started:
            message_box_information(self, "无法安装 LiteLLM", message)
            return
        self._on_sync_backend_changed(-1)

    def _on_litellm_install_state_changed(
        self,
        _feature_id: str,
        _status: FeatureStatus,
    ) -> None:
        self._on_sync_backend_changed(-1)

    def _on_litellm_install_finished(
        self,
        feature_id: str,
        succeeded: bool,
        message: str,
    ) -> None:
        if feature_id != "litellm":
            return
        if self._shutdown_requested:
            return
        if succeeded:
            self.statusBar().showMessage(message, 5000)
        else:
            message_box_warning(
                self,
                "LiteLLM 安装失败",
                f"{message}\n请查看工作台日志中的 pip 输出。",
            )
        self._refresh_litellm_version_label()
        self._on_sync_backend_changed(-1)
        if succeeded:
            self._on_check_litellm_version()
            if self._selected_sync_backend() == "litellm":
                self._on_refresh_litellm_models()

    def _sync_work_modes_requiring_api_key(self) -> frozenset[WorkMode]:
        return frozenset(
            {
                WorkMode.SYNC_TRANSLATION,
                WorkMode.SYNC_KEYWORD_EXTRACTION,
                WorkMode.SYNC_REVISION,
            }
        )

    def _revision_writeback_modes(self) -> frozenset[WorkMode]:
        return frozenset({WorkMode.REVISION, WorkMode.SYNC_REVISION, WorkMode.FINAL_REVIEW})

    def _uses_revision_writeback(self, mode: WorkMode | None = None) -> bool:
        return work_mode_spec(mode or self._current_work_mode()).mode in (
            self._revision_writeback_modes()
        )

    def _capture_mode_session(self) -> WorkbenchModeSession:
        # Align with product default (进度 tab) when tabs are unavailable.
        stage_index = _BATCH_STAGE_EXECUTE
        if hasattr(self, "workbench_status_tabs"):
            stage_index = self._current_batch_stage_index()
        if getattr(self, "_shell_special_route", None) is not None:
            saved_index = getattr(self, "_shell_task_status_index", None)
            if saved_index is not None:
                stage_index = int(saved_index)
        wf_status = ""
        wf_heading = ""
        wf_message = ""
        wf_facts: list[str] = []
        status_page = self._workflow_status_page()
        if status_page is not None and callable(
            getattr(status_page, "workflow_status_snapshot", None)
        ):
            snap_status, snap_heading, wf_message, wf_facts = (
                status_page.workflow_status_snapshot()
            )
            wf_status = snap_status
            wf_heading = (
                str(getattr(self, "_workflow_heading_text", "") or "")
                or snap_heading
            )
        elif hasattr(self, "workflow_status_label"):
            raw = self.workflow_status_label.property("status")
            wf_status = str(raw) if raw is not None else ""
            wf_heading = str(getattr(self, "_workflow_heading_text", "") or "")
            if not wf_heading:
                wf_heading = self.workflow_status_label.text()
            if hasattr(self, "workflow_message_label"):
                wf_message = self.workflow_message_label.text()
            if hasattr(self, "workflow_facts_label"):
                facts_text = self.workflow_facts_label.text()
                wf_facts = [
                    line for line in facts_text.splitlines() if line.strip()
                ]
        return WorkbenchModeSession(
            workflow=self._workflow,
            workflow_step_output_lines=list(
                self._command_dispatcher()
                .buffer_for(CommandKind.TRANSLATION_WORKFLOW)
                .stdout_lines
            ),
            writeback_manifest_path=str(
                getattr(self, "_writeback_manifest_path", "") or ""
            ),
            completed_manifest_snapshot=self._completed_manifest_snapshot,
            viewing_completed_manifest=self._viewing_completed_manifest,
            keyword_merge_candidates_path=str(
                self._keyword_merge_candidates_path or ""
            ),
            stage_index=stage_index,
            workflow_status=wf_status,
            workflow_heading=wf_heading,
            workflow_message=wf_message,
            workflow_facts=wf_facts,
            writeback_summary=getattr(self, "_writeback_summary", None),
            revision_corpus_export_result=self._revision_corpus_export_result,
            revision_proposal_stage_result=self._revision_proposal_stage_result,
        )

    def _restore_mode_session(self, session: WorkbenchModeSession) -> None:
        self._workflow = session.workflow
        self._command_dispatcher().buffer_for(
            CommandKind.TRANSLATION_WORKFLOW
        ).stdout_lines[:] = list(session.workflow_step_output_lines)
        self._writeback_manifest_path = session.writeback_manifest_path
        self._completed_manifest_snapshot = session.completed_manifest_snapshot
        self._viewing_completed_manifest = session.viewing_completed_manifest
        self._keyword_merge_candidates_path = session.keyword_merge_candidates_path
        # Keep 0 (准备) as a real stage — do not use `or` falsy fallback.
        self._pending_restore_stage_index = int(session.stage_index)
        self._pending_restore_workflow_ui = {
            "status": session.workflow_status,
            "heading": session.workflow_heading,
            "message": session.workflow_message,
            "facts": list(session.workflow_facts),
        }
        self._pending_restore_writeback_summary = session.writeback_summary
        self._revision_corpus_export_result = getattr(
            session, "revision_corpus_export_result", None
        )
        self._revision_proposal_stage_result = getattr(
            session, "revision_proposal_stage_result", None
        )

    def _apply_session_workflow_ui(self, payload: dict[str, object] | None) -> bool:
        """Re-paint progress labels from a frozen session; return True if applied."""
        if not payload:
            return False
        status = str(payload.get("status") or "").strip()
        heading = str(payload.get("heading") or "").strip()
        message = str(payload.get("message") or "")
        facts_raw = payload.get("facts") or []
        facts = [str(x) for x in facts_raw] if isinstance(facts_raw, list) else []
        if not status and not heading and not message:
            return False
        # Skip pure idle placeholders so mode switch can still show mode-specific idle.
        if status in {"", "idle", "stale"} and not facts and not message.strip():
            return False
        self._set_workflow_summary(status or "idle", heading or "任务状态", message, facts)
        return True

    def _clear_all_mode_sessions(self) -> None:
        """Clear per-mode sessions across all TaskControllers."""
        self._task_controllers().clear_all_sessions()

    def _reset_last_mode_by_nav(self) -> None:
        """Restore each navigation entry's default mode after a project switch."""
        self._last_mode_by_nav = {
            item: default_work_mode_for_nav(item) for item in WORKBENCH_NAV_ORDER
        }

    def _sync_task_selectors_from_work_mode(self) -> None:
        """Sync the visible navigation and page-local mode selectors."""
        mode = self._current_work_mode()
        nav_item = workbench_nav_for_work_mode(mode)
        self._workbench_nav_item = nav_item
        if nav_item == WorkbenchNavItem.TRANSLATION:
            active_child = (
                self.batch_translation_page
                if mode == WorkMode.BATCH_TRANSLATION
                else self.sync_translation_page
            )
            self._workbench_stack_pages[nav_item] = active_child
            coordinator = getattr(self, "_workbench_coordinator", None)
            if coordinator is not None:
                coordinator.set_page(nav_item, active_child)

        if hasattr(self, "workbench_nav"):
            blocked = self.workbench_nav.blockSignals(True)
            for row in range(self.workbench_nav.count()):
                item = self.workbench_nav.item(row)
                if item is not None and item.data(Qt.ItemDataRole.UserRole) == nav_item.value:
                    self.workbench_nav.setCurrentRow(row)
                    break
            self.workbench_nav.blockSignals(blocked)

        session = self._task_controllers().session_for(mode)
        self._workbench_coordinator.activate(
            mode,
            session or WorkbenchModeSession(),
            running=self._task_page_running_chrome(),
        )
        if nav_item == WorkbenchNavItem.TRANSLATION:
            self._sync_batch_translation_page_controls()
            self._sync_sync_translation_page_controls()
        elif nav_item == WorkbenchNavItem.KEYWORDS:
            self._sync_keywords_page_controls()
        elif nav_item == WorkbenchNavItem.REVISION:
            self._sync_revision_page_controls()
        self._sync_shell_nav_selection()

    def _on_workbench_nav_changed(self, row: int) -> None:
        if row < 0:
            return
        if self._context_switching_locked():
            self._sync_task_selectors_from_work_mode()
            return
        item = self.workbench_nav.item(row)
        if item is None:
            return
        nav_item = WorkbenchNavItem(str(item.data(Qt.ItemDataRole.UserRole)))
        if nav_item == self._workbench_nav_item and workbench_nav_for_work_mode(
            self._work_mode
        ) == nav_item:
            return
        target_mode = self._last_mode_by_nav.get(
            nav_item,
            default_work_mode_for_nav(nav_item),
        )
        self._set_work_mode(target_mode, refresh_manifest_writeback=True)

    def _on_keywords_page_mode_selected(self, mode: WorkMode) -> None:
        """Apply the page-local batch/sync selector through the coordinator."""
        if self._context_switching_locked():
            self._sync_task_selectors_from_work_mode()
            return
        if mode in {WorkMode.KEYWORD_EXTRACTION, WorkMode.SYNC_KEYWORD_EXTRACTION}:
            self._set_work_mode(mode, refresh_manifest_writeback=True)

    def _on_revision_page_mode_selected(self, mode: WorkMode) -> None:
        """Apply the page-local revision batch/sync selector through the coordinator."""
        if self._context_switching_locked():
            self._sync_task_selectors_from_work_mode()
            return
        if mode in self._revision_writeback_modes():
            self._set_work_mode(mode, refresh_manifest_writeback=True)

    def _set_work_mode(
        self,
        mode: WorkMode,
        *,
        refresh_manifest_writeback: bool,
        reset_session: bool = False,
    ) -> None:
        """Activate *mode*, preserving per-mode sessions unless reset_session=True."""
        mode = normalize_work_mode(mode)
        self._set_shell_special_route(None)
        if hasattr(self, "workbench_stack"):
            self.workbench_stack.show()
        previous = getattr(self, "_work_mode", None)
        if previous != mode or reset_session:
            self._invalidate_task_readiness()
        controllers = self._task_controllers()

        if previous is not None and previous != mode and not reset_session:
            controllers.set_session(previous, self._capture_mode_session())

        self._work_mode = mode
        self._workbench_nav_item = workbench_nav_for_work_mode(mode)
        last_mode_by_nav = getattr(self, "_last_mode_by_nav", None)
        if not isinstance(last_mode_by_nav, dict):
            self._reset_last_mode_by_nav()
            last_mode_by_nav = self._last_mode_by_nav
        last_mode_by_nav[self._workbench_nav_item] = mode
        self._pending_restore_workflow_ui = None
        self._pending_restore_writeback_summary = None

        if reset_session or not controllers.has_session(mode):
            controllers.set_session(mode, WorkbenchModeSession())
            self._workflow = None
            self._command_dispatcher().clear_buffer(CommandKind.TRANSLATION_WORKFLOW)
            self._writeback_manifest_path = ""
            self._revision_corpus_export_result = None
            self._revision_proposal_stage_result = None
            if hasattr(self, "_clear_completed_manifest_snapshot"):
                self._clear_completed_manifest_snapshot()
            else:
                self._completed_manifest_snapshot = None
                self._viewing_completed_manifest = False
            self._keyword_merge_candidates_path = ""
        else:
            session = controllers.session_for(mode)
            if session is not None:
                self._restore_mode_session(session)

        self._apply_work_mode_ui(refresh_manifest_writeback=refresh_manifest_writeback)
        if (
            not reset_session
            and previous is not None
            and previous != mode
            and workbench_nav_for_work_mode(previous)
            == workbench_nav_for_work_mode(mode)
            and self._current_shell_route().startswith(_SHELL_WORKBENCH_PREFIX)
        ):
            self._animate_subpage_entrance(
                getattr(self, "workbench_body", None)
                or getattr(self, "workbench_stack", None),
                outer_targets=(
                    getattr(self, "_workbench_tab", None),
                    getattr(self, "workbench_primary", None),
                ),
            )

    def _update_resume_btn_text(self) -> None:
        if not hasattr(self, "resume_btn") or not hasattr(self, "workflow_status_label"):
            return
        spec = work_mode_spec(self._current_work_mode())
        is_waiting = False
        if self._workflow is not None:
            step = self._workflow.current_step()
            is_waiting = step is not None and step.key == "status"

        status = self.workflow_status_label.property("status")
        if status == "waiting" or is_waiting:
            self.resume_btn.setText("查询云端状态")
        else:
            self.resume_btn.setText(spec.resume_button_label or "继续任务")

    def _resume_button_is_query_mode(self) -> bool:
        return hasattr(self, "resume_btn") and self.resume_btn.text() == "查询云端状态"

    def _latest_resume_manifest_path(self, game_root, spec_or_mode):
        """Choose the cloud task behind an explicit status query when possible."""
        mode = getattr(spec_or_mode, "mode", spec_or_mode)
        if self._resume_button_is_query_mode():
            get_submitted = getattr(
                self.state,
                "get_latest_submitted_manifest_path_for_mode",
                None,
            )
            if callable(get_submitted):
                submitted = get_submitted(game_root, mode)
                if submitted is not None:
                    return submitted
        return self.state.get_latest_manifest_path_for_mode(game_root, mode)
    def _resume_task_available(self) -> tuple[bool, str]:
        """Whether 「继续」 can load a resumable task for the current mode (P3 / #166)."""
        spec = work_mode_spec(self._current_work_mode())
        if not self._engine_allows_work_mode(spec.mode):
            return False, self._engine_work_mode_hint(spec.mode)
        if not spec.implemented or not spec.supports_resume:
            return False, "当前模式不支持继续任务。"
        if self._task_state().running:
            return False, "任务运行中。"
        # Mid-workflow waiting: keep enabled for status query.
        if self._workflow is not None and self._workflow.current_step() is not None:
            return True, ""
        game_root = self.state.get_game_root() if hasattr(self, "state") else None
        if game_root is None:
            return False, "请先选择游戏的 work 目录。"
        latest = self._latest_resume_manifest_path(game_root, spec)
        if latest is None:
            return False, f"未找到可继续的{spec.label}任务；请先开始一个任务。"
        try:
            self.state.load_resume_manifest(latest, work_mode=spec.mode)
        except ValueError as exc:
            return False, str(exc)
        return True, ""

    def _update_resume_btn_enabled(
        self,
        *,
        running: bool | None = None,
        resume_available: tuple[bool, str] | None = None,
    ) -> None:
        task_state = self._task_state()
        resume_btn = getattr(self, "resume_btn", None)
        if running is None:
            running = task_state.running
        spec = work_mode_spec(self._current_work_mode())
        if not spec.supports_resume or not spec.implemented:
            task_state.can_resume = False
            if resume_btn is not None:
                resume_btn.setEnabled(False)
                resume_btn.setToolTip("")
            return
        if running:
            task_state.can_resume = False
            if resume_btn is not None:
                resume_btn.setEnabled(False)
                resume_btn.setToolTip("任务运行中，请等待结束后再继续。")
            return
        if resume_available is None:
            available, reason = self._resume_task_available()
        else:
            available, reason = resume_available
        task_state.can_resume = bool(available)
        if resume_btn is None:
            return
        resume_btn.setEnabled(bool(available))
        if available:
            if spec.mode == WorkMode.SYNC_KEYWORD_EXTRACTION:
                from gui_qt.user_copy import SYNC_KEYWORD_COPY
                resume_btn.setToolTip(SYNC_KEYWORD_COPY['resume_tooltip'])
            elif spec.mode == WorkMode.SYNC_REVISION:
                from gui_qt.user_copy import SYNC_REVISION_COPY
                resume_btn.setToolTip(SYNC_REVISION_COPY['resume_tooltip'])
            else:
                resume_btn.setToolTip("从最近任务记录继续未完成的步骤，或查询云端状态。")
        else:
            resume_btn.setToolTip(reason or "当前没有可继续的任务。")

    def _sync_workbench_empty_states(
        self,
        *,
        resume_available: tuple[bool, str] | None = None,
    ) -> None:
        """Show/hide EmptyState widgets on prepare/execute pages (P3 / #166)."""
        self._sync_readiness_display()
        doctor_done = self._doctor_check_completed
        running = self._task_state().running
        # Page-owned project gates (#298/#316): non-batch task pages show the
        # doctor CTA until project prep passes; gating semantics unchanged.
        if not running:
            gate_ready = self._doctor_allows_translate_action()
            for attr in (
                "batch_translation_page",
                "sync_translation_page",
                "keywords_page",
                "revision_page",
            ):
                page = getattr(self, attr, None)
                if page is None or not callable(
                    getattr(page, "set_project_ready", None)
                ):
                    continue
                if attr == "batch_translation_page" and self._active_project_engine() == 'sugarcube':
                    page.set_project_ready(bool(self.state.get_game_root()))
                elif attr == "batch_translation_page" and not gate_ready:
                    # Batch results live in the shared status card; keep the
                    # page visible when a real result exists (#298 review).
                    raw = self.workflow_status_label.property("status")
                    status = str(raw) if raw is not None else ""
                    has_result = self._batch_has_result_state(status)
                    page.set_project_ready(has_result)
                else:
                    page.set_project_ready(gate_ready)
            coordinator = getattr(self, "_workbench_coordinator", None)
            if coordinator is not None:
                coordinator.resize(
                    workbench_nav_for_work_mode(self._current_work_mode())
                )

        if hasattr(self, "doctor_empty_state"):
            summary = getattr(self, "_readiness_doctor_summary", None)
            summary_status = getattr(summary, "status", "idle")
            # Failed and stale evidence must remain visible even though neither
            # completes the doctor gate; only an idle page uses the initial CTA.
            show_doctor_empty = (
                not doctor_done and not running and summary_status in {"", "idle"}
            )
            stack = getattr(self, "doctor_page_stack", None)
            if stack is not None and hasattr(self, "doctor_empty_state"):
                # Mutual exclusion via stack — no VBox dual-stretch overlap.
                if show_doctor_empty:
                    stack.setCurrentWidget(self.doctor_empty_state)
                else:
                    # Summary page is index 0 (status + scroll).
                    stack.setCurrentIndex(0)
            else:
                # Fallback if stack is unavailable (older layout).
                self.doctor_empty_state.setVisible(show_doctor_empty)
                for attr in ("doctor_status_label",):
                    widget = getattr(self, attr, None)
                    if widget is not None:
                        widget.setVisible(not show_doctor_empty)
                doctor_scroll = getattr(self, "doctor_summary_scroll", None)
                if doctor_scroll is not None:
                    doctor_scroll.setVisible(not show_doctor_empty)

        if hasattr(self, "workflow_empty_state") and self._batch_stage_mode_active():
            # The task page owns the idle/start action. The shared batch card is
            # reserved for active or persisted progress, so it must never add a
            # second primary CTA below the page controls (#298 visual follow-up).
            self.workflow_empty_state.setVisible(False)
            for attr in (
                "workflow_status_label",
                "workflow_message_label",
                "workflow_facts_label",
            ):
                widget = getattr(self, attr, None)
                if widget is not None:
                    widget.setVisible(True)
            if hasattr(self, "_apply_workflow_progress_ui"):
                self._apply_workflow_progress_ui()
            if hasattr(self, "_update_completed_manifest_entry_ui"):
                self._update_completed_manifest_entry_ui()

        if hasattr(self, "workbench_status_card"):
            self._sync_workbench_status_surface(
                self._current_shell_route(),
                refresh_readiness=False,
            )

    def _ensure_workflow_empty_cta_visible(self) -> None:
        """Scroll outer/inner workbench scroll areas so the empty CTA is on-screen."""
        empty = getattr(self, "workflow_empty_state", None)
        if empty is None or not empty.isVisible():
            return
        target = getattr(empty, "_action_btn", None) or empty

        def _scroll_ancestors(widget) -> None:
            parent = widget.parentWidget()
            while parent is not None:
                if isinstance(parent, QScrollArea):
                    parent.ensureWidgetVisible(target, 16, 24)
                parent = parent.parentWidget()

        # Defer until after the current layout pass finishes.
        QTimer.singleShot(0, lambda: _scroll_ancestors(empty))

    def _restore_diagnostics_splitter_idle(self) -> None:
        """Collapse an empty automatic log after completion; keep user sizing."""
        if not hasattr(self, "diagnostics_splitter"):
            return
        if self._diagnostics_splitter_user_adjusted or self._task_running:
            return
        if not self._diagnostics_log_has_content():
            self._set_diagnostics_log_panel_visible(False)

    def _should_generate_template_only(self) -> bool:
        spec = work_mode_spec(self._current_work_mode())
        if spec.mode not in {WorkMode.BATCH_TRANSLATION, WorkMode.SYNC_TRANSLATION}:
            return False
        return self._doctor_summary_mode == "can_generate_template"

    def _translate_button_label(self) -> str:
        spec = work_mode_spec(self._current_work_mode())
        if self._should_generate_template_only():
            return "生成翻译模板"
        return spec.start_button_label

    def _translation_requires_doctor_check(self, mode: WorkMode) -> bool:
        return mode in {WorkMode.BATCH_TRANSLATION, WorkMode.SYNC_TRANSLATION}

    def _doctor_allows_translate_action(self) -> bool:
        if not self._doctor_check_completed:
            return False
        if self._doctor_summary_mode == 'mv_setup_required':
            return False
        if self._should_generate_template_only():
            return True
        return self._doctor_summary_status in {"ready", "warning"}

    def _translate_button_enabled(
        self,
        *,
        spec,
        bootstrap_ready: bool,
        running: bool,
    ) -> bool:
        if self._litellm_install_blocks_mode(spec.mode):
            return False
        if running or not spec.implemented or not bootstrap_ready:
            return False
        if not self._engine_allows_work_mode(spec.mode):
            return False
        if spec.mode == WorkMode.KEYWORD_EXTRACTION:
            status_page = self._workflow_status_page()
            if status_page is not None and callable(
                getattr(status_page, "workflow_status_snapshot", None)
            ):
                page_status, _, _, _ = status_page.workflow_status_snapshot()
            else:
                raw = self.workflow_status_label.property("status")
                page_status = str(raw) if raw is not None else ""
            if page_status == "waiting":
                return False
        if self._translation_requires_doctor_check(spec.mode):
            return self._doctor_allows_translate_action()
        return True

    def _engine_allows_work_mode(self, mode) -> bool:
        """Gate generic workflows; SugarCube Batch uses its manifest-based actions."""
        config = getattr(self, '_context_library_config_snapshot', None)
        config = config if isinstance(config, dict) else {}
        try:
            from engine_adapters.project_config import detect_project_engine_mismatch, project_engine
            if detect_project_engine_mismatch(
                config, self.state.config_path, game_root=self.state.get_game_root(),
            ) is not None:
                return False
            engine = project_engine(config, config_file=self.state.config_path)
            if engine == 'sugarcube':
                return mode == WorkMode.SYNC_TRANSLATION
            if engine == 'rpgmaker_mv':
                from engine_adapters.project_setup import mv_project_setup_status
                if mv_project_setup_status(config, self.state.config_path)['missing']:
                    return False
            return engine != 'rpgmaker_mv' or mode in {
                WorkMode.BATCH_TRANSLATION, WorkMode.SYNC_TRANSLATION, WorkMode.SYNC_KEYWORD_EXTRACTION,
                WorkMode.BOOTSTRAP_RAG, WorkMode.BOOTSTRAP_SOURCE_INDEX}
        except (OSError, ValueError, TypeError):
            return False

    def _engine_work_mode_hint(self, mode) -> str:
        if self._active_project_engine() == 'sugarcube':
            return (SUGARCUBE_BATCH_COPY['work_mode'] if mode == WorkMode.BATCH_TRANSLATION
                    else SUGARCUBE_PROJECT_COPY['unsupported_work_mode'])
        from gui_qt.user_copy import MV_PROJECT_COPY
        return MV_PROJECT_COPY['unsupported']

    def _mv_project_setup_available(self) -> bool:
        """Offer MV preparation for detected materials, including old explicit defaults."""
        state = getattr(self, 'state', None)
        if state is None:
            return False
        from engine_adapters.project_config import detect_project_material, project_engine
        config = getattr(self, '_context_library_config_snapshot', {}) or {}
        try:
            material = detect_project_material(state.get_game_root(), state.config_path)
            if material and material['engine'] == 'rpgmaker_mv':
                return True
            return project_engine(config, config_file=state.config_path) == 'rpgmaker_mv'
        except (OSError, ValueError, TypeError):
            return False

    def _engine_allows_renpy_prepare(self) -> bool:
        """Keep native preparation separate from supported context bootstrap tasks."""
        from engine_adapters.project_config import require_engine_operation
        try:
            require_engine_operation(
                getattr(self, '_context_library_config_snapshot', {}) or {}, 'prepare',
                config_file=self.state.config_path, game_root=self.state.get_game_root(),
            )
            return True
        except (OSError, ValueError, TypeError):
            return False

    def _update_translate_button_label(self) -> None:
        self.translate_btn.setText(self._translate_button_label())
        self._sync_sync_translation_page_controls(label_only=True)

    def _on_task_page_gate_action(self, action: str) -> None:
        """Route page-level gate CTAs (e.g. 去环境检查) to shell routes."""
        if action == "open_doctor":
            self._activate_shell_route(_SHELL_ROUTE_PROJECT_PREPARE)

    def _on_workflow_empty_cta(self) -> None:
        """Route the batch empty CTA through the complete start-action gate."""
        if self._task_state().running:
            return
        has_project = bool(
            hasattr(self, "state") and self.state.get_game_root() is not None
        )
        if not has_project or not self._doctor_allows_translate_action():
            self._activate_shell_route(_SHELL_ROUTE_PROJECT_PREPARE)
            return
        spec = work_mode_spec(self._current_work_mode())
        if not self._translate_button_enabled(
            spec=spec,
            bootstrap_ready=self._bootstrap_task_ready(spec),
            running=False,
        ):
            return
        self._on_start_translation()

    def _on_batch_translation_page_action(self, action: str) -> None:
        """Route a P5 page-local action to the existing batch coordinator."""
        if action == "open_doctor":
            self._activate_shell_route(_SHELL_ROUTE_PROJECT_PREPARE)
            return
        callbacks = {
            "start": self._on_start_translation,
            "resume": self._on_resume_translation,
            "stop": self._on_kill,
            "split_submit": self._on_submit_remaining_split_packages,

            "probe": self._on_run_probe,
            "split": self._on_run_split,
        }
        callback = callbacks.get(action)
        if callback is not None:
            callback()

    def _batch_translation_action_state(
        self,
        *,
        running: bool | None = None,
    ) -> BatchActionState:
        """Compose the single render state consumed by the real batch page."""
        task_state = self._task_state()
        if running is None:
            running = task_state.page_running_chrome

        stop_label = (
            self._task_stop_button_label()
            if running
            else (self.kill_btn.text() if hasattr(self, "kill_btn") else "停止")
        )
        if self._active_project_engine() == 'sugarcube':
            available = bool(self.state.get_game_root()) and not running
            return BatchActionState(running=running, controls={
                'start': (True, available, TRANSLATION_PREFLIGHT_COPY['sugarcube_batch_title']),
                'resume': (True, available, SUGARCUBE_BATCH_COPY['title']),
                'stop': (True, task_state.can_stop, stop_label),
            })
        return BatchActionState(
            running=running,
            controls={
                "start": (True, task_state.can_start, self.translate_btn.text()),
                "resume": (True, task_state.can_resume, self.resume_btn.text()),
                "stop": (True, task_state.can_stop, stop_label),
                "split_submit": (
                    task_state.split_submit_visible,
                    task_state.split_submit_enabled,
                    self.split_submit_btn.text(),
                ),
                "probe": (True, task_state.can_probe, self.probe_btn.text()),
                "split": (True, task_state.can_split, self.split_btn.text()),
            },
        )
    def _sync_batch_translation_page_controls(
        self,
        *,
        running: bool | None = None,
    ) -> None:
        """Render coordinator readiness on the real batch task page."""
        page = getattr(self, "batch_translation_page", None)
        if page is None or self._current_work_mode() != WorkMode.BATCH_TRANSLATION:
            return
        page.set_action_state(
            self._batch_translation_action_state(running=running)
        )
        self._refresh_active_workbench_page(work_mode_spec(WorkMode.BATCH_TRANSLATION))

    def _keyword_review_saved_state(
        self,
        *,
        running: bool | None = None,
    ) -> tuple[bool, str]:
        """Return (enabled, reason) for read-only saved keyword review (#736)."""
        from engine_adapters.project_config import engine_supports_operation

        if running is None:
            running = self._task_page_running_chrome()
        if running:
            return False, KEYWORD_CANDIDATE_COPY["review_running"]
        state = getattr(self, "state", None)
        game_root = str(state.get_game_root() or "") if state is not None else ""
        if not game_root:
            return False, KEYWORD_CANDIDATE_COPY["review_no_project"]
        if not engine_supports_operation(self._active_project_engine(), "review-keywords"):
            return False, KEYWORD_CANDIDATE_COPY["review_unsupported"]
        return True, ""

    def _sync_keywords_page_controls(self, *, running: bool | None = None) -> None:
        """Mirror coordinator-owned keyword actions onto the real page."""
        from engine_adapters.project_config import engine_supports_operation

        page = getattr(self, "keywords_page", None)
        if page is None:
            return
        mode = self._current_work_mode()
        if mode not in {WorkMode.KEYWORD_EXTRACTION, WorkMode.SYNC_KEYWORD_EXTRACTION}:
            return
        if running is None:
            running = self._task_page_running_chrome()
        candidates_path = self._resolve_keyword_merge_candidates_path()
        glossary_path = self._resolve_keyword_merge_glossary_path()
        merge_ready, merge_message = keyword_merge_ready(
            candidates_path=candidates_path,
            glossary_path=glossary_path,
        )
        if running:
            result_hint = KEYWORD_CANDIDATE_COPY['running_hint']
        elif merge_ready:
            result_hint = "关键词候选已就绪；可审核并合并到术语表（glossary.json）。"
        elif merge_message:
            result_hint = f"关键词结果：{merge_message}"
        else:
            result_hint = "提取完成后，可在此审核并合并术语候选。"
        # #539: the standalone open entry mirrors the coordinator's project gate
        # and running lock, and the loaded candidate context stays visible.
        open_ready, open_message = self._keyword_candidate_open_state(running=running)
        engine = self._active_project_engine()
        sugarcube = engine == 'sugarcube'
        review_saved_visible = engine_supports_operation(engine, "review-keywords")
        review_saved_ready, review_saved_message = self._keyword_review_saved_state(running=running)
        page.set_engine_chrome(
            start_label=KEYWORD_CANDIDATE_COPY["sugarcube_start"] if sugarcube else "提取关键词",
            mode_selector_visible=not sugarcube,
            codex_export_visible=sugarcube,
        )
        page.set_task_running(running)
        page.set_stop_label(self._task_stop_button_label() if running else "停止")
        page.set_candidate_context(self._keyword_candidate_info_text())
        task_state = self._task_state()
        page.set_controls(
            start_enabled=open_ready if sugarcube else task_state.can_start,
            resume_enabled=task_state.can_resume,
            resume_visible=not sugarcube and work_mode_spec(mode).supports_resume,
            resume_label=self.resume_btn.text(),
            merge_enabled=merge_ready,
            merge_message=result_hint,
            open_enabled=open_ready,
            open_message=open_message,
            codex_export_enabled=open_ready if sugarcube else False,
            review_saved_enabled=review_saved_ready,
            review_saved_visible=review_saved_visible,
            review_saved_message=review_saved_message,
        )
        if workbench_nav_for_work_mode(mode) == WorkbenchNavItem.KEYWORDS:
            self._refresh_active_workbench_page(work_mode_spec(mode))

    def _final_review_findings_context(self):
        """Load the latest final-review package once per manifest revision.

        The returned package is later gated on ``STATUS_DONE`` and only manual
        finding selections are allowed to enter the revision-preview workflow.
        """
        if self._current_work_mode() != WorkMode.FINAL_REVIEW:
            return "", None
        game_root = self.state.get_game_root()
        if game_root is None:
            return "", None
        path = self.state.get_latest_manifest_path_for_mode(game_root, WorkMode.FINAL_REVIEW)
        if path is None:
            return "", None
        path_text = str(path)
        from quality_review import final_review as fr

        pending = fr.sync_result_pending(path_text)
        try:
            cache_key = (path_text, Path(path).stat().st_mtime_ns, pending)
        except OSError:
            cache_key = (path_text, -1, pending)
        if (
            self._final_review_findings_cache_key == cache_key
            and self._final_review_findings_cache is not None
        ):
            return self._final_review_findings_cache
        try:
            result: tuple[str, dict[str, object] | None] = (
                path_text,
                fr.load_campaign_package(path_text),
            )
        except (fr.FinalReviewError, OSError, ValueError):
            result = (path_text, None)
        self._final_review_findings_cache_key = cache_key
        self._final_review_findings_cache = result
        return result

    def _revision_corpus_has_exportable_translations(
        self,
        report: Mapping[str, object] | None,
    ) -> bool:
        """Use the latest doctor artifact to gate an empty corpus before launch."""
        if not isinstance(report, Mapping):
            return False

        # This count comes from the latest doctor scan; old/new lines alone also
        # occur in blank templates and are not a safe substitute.
        if "translated_task_count" in report:
            try:
                return int(report.get("translated_task_count") or 0) > 0
            except (TypeError, ValueError):
                return False

        return False

    def _mark_revision_corpus_doctor_report_stale(self) -> None:
        """Invalidate the cached translation count after a write-capable job."""
        self._revision_corpus_doctor_report_stale = True
        self._readiness_doctor_summary = stale_summary()
        self._readiness_doctor_report = None
        self._readiness_doctor_identity = None
        self._readiness_doctor_error = ""
        self._invalidate_task_readiness()
        self._sync_readiness_display()

    def _revision_corpus_export_preflight(self) -> tuple[bool, str]:
        """Return whether the read-only corpus export may be started."""
        if self._current_work_mode() != WorkMode.REVISION:
            return False, REVISION_CORPUS_COPY["gate_wrong_mode"]
        if self._task_running or self._cli_runner_is_active():
            return False, REVISION_CORPUS_COPY["gate_running"]

        state = getattr(self, "state", None)
        game_root = state.get_game_root() if state is not None else None
        if game_root is None:
            return False, REVISION_CORPUS_COPY["gate_no_project"]
        from engine_adapters.project_config import engine_supports_operation

        if not engine_supports_operation(
            self._active_project_engine(), "export-revision-corpus"
        ):
            return False, self._engine_work_mode_hint(WorkMode.REVISION)
        if not self._doctor_check_completed or not self._doctor_allows_translate_action():
            return False, REVISION_CORPUS_COPY["gate_doctor"]
        if self._revision_corpus_doctor_report_stale:
            return False, REVISION_CORPUS_COPY["gate_doctor_stale"]

        report = self._last_doctor_report
        reported_root = str(self._last_doctor_report_game_root or "")
        if reported_root and canonical_abs_path(reported_root).casefold() != canonical_abs_path(
            str(game_root)
        ).casefold():
            return False, REVISION_CORPUS_COPY["gate_doctor"]
        if not self._revision_corpus_has_exportable_translations(report):
            return False, REVISION_CORPUS_COPY["gate_no_translations"]
        return True, ""

    def _current_revision_corpus_export_identity(self) -> str:
        game_root = self.state.get_game_root() if hasattr(self, "state") else None
        return revision_corpus_export_identity(game_root=game_root)

    def _current_review_workspace_identity(self) -> str:
        """Bind delayed review loading to the active project, language and mode."""
        root = str(self.state.get_game_root() or "")
        runtime = self._snapshot_runtime_config_for_job(
            persist_corrected_game_root=False
        )
        tl_dir = str(getattr(runtime, "tl_dir", "") or "")
        return json.dumps(
            [canonical_abs_path(root), canonical_abs_path(tl_dir),
             self._current_work_mode().value],
            ensure_ascii=False,
        )

    def _current_revision_proposal_operation_identity(
        self,
        proposal_path: str,
        corpus_manifest_path: str = "",
    ) -> str:
        """Compute the GUI owner identity for one staged proposal session."""
        game_root = self.state.get_game_root() if hasattr(self, "state") else None
        runtime_game_root = str(game_root or "")
        tl_dir = ""
        snapshotter = getattr(self, "_snapshot_runtime_config_for_job", None)
        if callable(snapshotter):
            runtime_config = snapshotter(persist_corrected_game_root=False)
            if runtime_config is not None:
                runtime_game_root = str(
                    getattr(runtime_config, "base_dir", "") or runtime_game_root
                )
                tl_dir = str(getattr(runtime_config, "tl_dir", "") or "")
        proposal_sha256 = ""
        corpus_manifest_sha256 = ""
        try:
            if proposal_path and Path(proposal_path).is_file():
                proposal_sha256 = revision_selection.file_sha256(proposal_path)
            if corpus_manifest_path and Path(corpus_manifest_path).is_file():
                corpus_manifest_sha256 = revision_selection.file_sha256(corpus_manifest_path)
        except OSError:
            # The CLI will return a structured missing/stale-artifact result;
            # the identity still binds the operation to its selected paths.
            proposal_sha256 = ""
            corpus_manifest_sha256 = ""
        return revision_selection.operation_identity(
            project_identity=revision_selection.project_identity_from_paths(
                game_root=runtime_game_root,
                tl_dir=tl_dir,
            ),
            proposal_path=proposal_path,
            proposal_sha256=proposal_sha256,
            corpus_manifest_path=corpus_manifest_path,
            corpus_manifest_sha256=corpus_manifest_sha256,
        )

    def _on_export_revision_corpus(self) -> None:
        allowed, reason = self._revision_corpus_export_preflight()
        if not allowed:
            message_box_information(self, "暂时无法导出润色语料", reason)
            return
        if not self._confirm_unsaved_config_before_workflow():
            return

        self._revision_corpus_export_result = None
        page = getattr(self, "revision_page", None)
        if page is not None:
            page.set_corpus_export_result(None)
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._begin_translation_workflow(
            RevisionCorpusExportWorkflow(
                operation_identity=self._current_revision_corpus_export_identity()
            ),
            log_heading=REVISION_CORPUS_COPY["running"],
            status_tab=_BATCH_STAGE_EXECUTE,
        )

    def _revision_corpus_result_for_action(self) -> RevisionCorpusExportResult | None:
        result = self._revision_corpus_export_result
        if result is not None:
            return result
        page = getattr(self, "revision_page", None)
        getter = getattr(page, "corpus_export_result", None)
        return getter() if callable(getter) else None

    def _on_open_revision_corpus_output(self) -> None:
        result = self._revision_corpus_result_for_action()
        output_dir = str(result.output_dir if result is not None else "").strip()
        if not output_dir:
            message_box_information(
                self,
                "输出目录不可用",
                "导出结果没有记录输出目录；请重新导出润色语料。",
            )
            return
        path = Path(output_dir)
        if not path.is_dir():
            message_box_warning(
                self,
                "输出目录不可用",
                "输出目录不存在或已被移动；请重新导出润色语料后再打开。",
            )
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            message_box_warning(
                self,
                "无法打开输出目录",
                "系统未能打开该目录；可点击「复制路径」后手动打开。",
            )

    def _on_copy_revision_corpus_paths(self) -> None:
        result = self._revision_corpus_result_for_action()
        if result is None or not result.has_paths:
            message_box_information(
                self,
                "没有可复制的路径",
                "当前没有可用的导出 artifact；请先完成一次导出。",
            )
            return
        paths = "\n".join(
            (
                f"输出目录：{result.output_dir}",
                f"JSONL：{result.jsonl_path}",
                f"Markdown：{result.markdown_path}",
                f"manifest：{result.manifest_path}",
            )
        )
        self._copy_to_clipboard(paths, kind="path")

    def _open_revision_proposal_selection(self) -> None:
        """Open the shared staged candidate view and launch explicit confirmation."""
        if self._task_running:
            return
        result = self._revision_proposal_stage_result
        if not isinstance(result, dict):
            return
        if (
            str(result.get("session_status") or "") != "ready"
            or int(result.get("selectable_count") or 0) <= 0
        ):
            message_box_information(
                self,
                "当前没有可选择候选",
                "请先处理摘要中的过期、无效或冲突提案，再重新导入当前语料。",
            )
            return
        paths = result.get("paths")
        paths = paths if isinstance(paths, dict) else {}
        stage_path = str(paths.get("staged_selection") or "").strip()
        if not stage_path:
            message_box_warning(
                self,
                "候选会话不可用",
                "导入结果没有记录 staged-selection 文件；请重新导入润色提案。",
            )
            return
        try:
            stage = revision_selection.load_staged_selection(stage_path)
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
            message_box_warning(
                self,
                "候选会话不可用",
                f"无法读取候选会话：{exc}\n请重新导入润色提案。",
            )
            return
        session = stage.get("session") if isinstance(stage, dict) else {}
        session = session if isinstance(session, dict) else {}
        current_identity = self._current_revision_proposal_operation_identity(
            str(session.get("proposal_path") or ""),
            str(session.get("corpus_manifest_path") or ""),
        )
        if not is_current_identity(
            str(session.get("operation_identity") or ""),
            current_identity,
        ):
            message_box_information(
                self,
                "候选会话已过期",
                "项目或提案文件已变化；请重新导入当前项目后再选择。",
            )
            self._revision_proposal_stage_result = None
            page = getattr(self, "revision_page", None)
            if page is not None:
                page.set_proposal_stage_result(None)
            self._set_writeback_summary(idle_writeback_summary_for_work_mode(WorkMode.REVISION))
            self._set_workflow_summary("stale", "候选会话已过期", REVISION_PROPOSAL_COPY["selection_stale"], [])
            return

        dialog = RevisionProposalSelectionDialog(stage, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            request = dialog.selection_request()
            selection_path = str(
                Path(stage_path).with_name("revision_proposal_selection.json")
            )
            revision_selection.write_selection_request(selection_path, request)
        except (OSError, ValueError) as exc:
            message_box_warning(self, "无法保存候选选择", str(exc))
            return

        self._set_writeback_summary(
            idle_writeback_summary_for_work_mode(WorkMode.REVISION)
        )
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._begin_translation_workflow(
            RevisionProposalConfirmWorkflow(
                stage_path,
                selection_path,
                operation_identity=str(session.get("operation_identity") or ""),
            ),
            log_heading=REVISION_PROPOSAL_COPY["selection_running"],
            status_tab=_BATCH_STAGE_EXECUTE,
        )

    def _refresh_writeback_from_revision_manifest(self, manifest_path: str) -> None:
        """Load a confirmed revision manifest fully before deriving writeback UI."""

        try:
            manifest = self.state.load_manifest_file(manifest_path, lite=False)
        except ValueError as exc:
            self._append_log(f"[GUI] 无法读取订正预览 manifest：{exc}\n")
            self._set_writeback_summary(
                idle_writeback_summary_for_work_mode(WorkMode.REVISION)
            )
            return
        self._refresh_writeback_from_latest_manifest(
            latest_manifest=manifest_path,
            manifest=manifest,
        )

    def _choose_revision_corpus_manifest(self, proposal_path: str) -> str | None:
        """Distinguish skipping optional evidence from cancelling import."""
        message = QMessageBox(self)
        message.setWindowTitle(REVISION_PROPOSAL_COPY["corpus_choice_title"])
        message.setText(REVISION_PROPOSAL_COPY["corpus_choice_body"])
        choose = message.addButton(REVISION_PROPOSAL_COPY["corpus_choose"], QMessageBox.ButtonRole.ActionRole)
        without = message.addButton(REVISION_PROPOSAL_COPY["corpus_without"], QMessageBox.ButtonRole.ActionRole)
        cancel = message.addButton(REVISION_PROPOSAL_COPY["corpus_cancel"], QMessageBox.ButtonRole.RejectRole)
        message.setDefaultButton(choose)
        message.setEscapeButton(cancel)
        message.exec()
        if message.clickedButton() is without:
            return ""
        if message.clickedButton() is not choose:
            return None
        selected, _filter = QFileDialog.getOpenFileName(
            self, REVISION_PROPOSAL_COPY["corpus_dialog_title"],
            str(Path(proposal_path).parent), "JSON (*.json);;All files (*)",
        )
        return selected or None

    def _on_final_review_page_action(self, action: str) -> None:
        """Start manual finding selection only for a completed review campaign."""
        if action == "open_doctor":
            self._activate_shell_route(_SHELL_ROUTE_PROJECT_PREPARE)
            return
        if action == "open_review_workspace":
            from engine_adapters.project_config import engine_supports_operation

            if (
                self._task_running
                or self._current_work_mode() != WorkMode.REVISION
                or not engine_supports_operation(
                    self._active_project_engine(), "review-index-build"
                )
            ):
                return
            result = self._revision_corpus_result_for_action()
            default_path = result.manifest_path if result is not None else ""
            selected, _filter = QFileDialog.getOpenFileName(
                self, REVIEW_WORKSPACE_COPY["dialog_title"], default_path,
                "JSON (*.json);;All files (*)",
            )
            if selected:
                game_root = str(self.state.get_game_root() or "")
                runtime_config = self._snapshot_runtime_config_for_job(
                    persist_corrected_game_root=False
                )
                tl_dir = str(getattr(runtime_config, "tl_dir", "") or "")
                self.revision_page.load_review_workspace(
                    selected, game_root, tl_dir,
                    lambda: self._current_review_workspace_identity(),
                )
                self._workbench_coordinator.resize(WorkbenchNavItem.REVISION)
            return
        if action == "export_revision_corpus":
            self._on_export_revision_corpus()
            return
        if action == "open_revision_corpus_output":
            self._on_open_revision_corpus_output()
            return
        if action == "copy_revision_corpus_paths":
            self._on_copy_revision_corpus_paths()
            return
        if action == "import_revision_proposals":
            if self._task_running:
                return
            selected, _filter = QFileDialog.getOpenFileName(
                self,
                REVISION_PROPOSAL_COPY["dialog_title"],
                "",
                "JSON Lines (*.jsonl);;All files (*)",
            )
            if not selected:
                return
            corpus_manifest_path = ""
            companion_manifest = Path(selected).with_name(
                "revision_corpus_manifest.json"
            )
            if companion_manifest.is_file():
                corpus_manifest_path = str(companion_manifest)
            else:
                corpus_manifest_path = self._choose_revision_corpus_manifest(selected)
                if corpus_manifest_path is None:
                    return
            self._import_review_workspace_proposals(selected, corpus_manifest_path)
            return
        if action == "select_revision_proposals":
            self._open_revision_proposal_selection()
            return
        if action != "select_final_review_findings":
            return
        if self._task_running:
            return
        runner = getattr(self, "runner", None)
        is_running = getattr(runner, "is_running", None) if runner is not None else None
        if callable(is_running) and bool(is_running()):
            return
        if not self._confirm_unsaved_config_before_workflow():
            return

        manifest_path, package = self._final_review_findings_context()
        from quality_review import final_review as fr

        if package is None:
            message = (
                FINAL_REVIEW_RECOVERY_MESSAGE if manifest_path and fr.sync_result_pending(manifest_path)
                else "请先完成一个最终审校任务。"
            )
            message_box_information(self, "没有可审核的报告", message)
            return

        status = fr.collect_campaign_status(package=package)
        if status.get("status") != fr.STATUS_DONE:
            message_box_information(self, "最终审校尚未完成", "请先继续任务并整理全部审查结果。")
            return
        dialog = FinalReviewFindingsDialog(package.get("findings") or [], self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        finding_ids = dialog.selected_finding_ids()
        if not finding_ids:
            return
        self._set_writeback_summary(idle_writeback_summary_for_work_mode(WorkMode.FINAL_REVIEW))
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._begin_translation_workflow(
            FinalReviewWorkflow.create_revisions(manifest_path, finding_ids),
            log_heading="正在把所选问题生成订正预览",
            status_tab=_BATCH_STAGE_EXECUTE,
        )

    def _import_review_workspace_proposals(
        self, proposal_path: str, corpus_manifest_path: str
    ) -> None:
        """Route generated proposals through the existing staged CLI import."""
        if self._task_running:
            return
        if not self._confirm_unsaved_config_before_workflow():
            return
        self._set_writeback_summary(
            idle_writeback_summary_for_work_mode(WorkMode.REVISION)
        )
        operation_identity = self._current_revision_proposal_operation_identity(
            proposal_path, corpus_manifest_path
        )
        self._revision_proposal_stage_result = None
        page = getattr(self, "revision_page", None)
        if page is not None:
            page.set_proposal_stage_result(None)
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._begin_translation_workflow(
            RevisionProposalImportWorkflow(
                proposal_path, corpus_manifest_path, stage=True,
                operation_identity=operation_identity,
            ),
            log_heading=REVISION_PROPOSAL_COPY["running"], status_tab=_BATCH_STAGE_EXECUTE,
        )

    def _sync_revision_page_controls(self, *, running: bool | None = None) -> None:
        """Mirror coordinator-owned revision actions onto the real page."""
        page = getattr(self, "revision_page", None)
        if page is None:
            return
        mode = self._current_work_mode()
        if mode not in self._revision_writeback_modes():
            return
        if running is None:
            running = self._task_page_running_chrome()
        summary = self._current_writeback_summary()
        if mode == WorkMode.REVISION:
            export_enabled, export_tooltip = (
                (False, REVISION_CORPUS_COPY["gate_running"])
                if running
                else self._revision_corpus_export_preflight()
            )
            corpus_result = self._revision_corpus_export_result
        else:
            export_enabled = False
            export_tooltip = REVISION_CORPUS_COPY["gate_wrong_mode"]
            corpus_result = None
        if callable(getattr(page, "corpus_export_result", None)):
            if page.corpus_export_result() is not corpus_result:
                page.set_corpus_export_result(corpus_result)
        proposal_stage_result = (
            self._revision_proposal_stage_result
            if mode == WorkMode.REVISION
            else None
        )
        if callable(getattr(page, "proposal_stage_result", None)):
            if page.proposal_stage_result() is not proposal_stage_result:
                page.set_proposal_stage_result(proposal_stage_result)
        findings_enabled = False
        review_status_message = ""
        if mode == WorkMode.FINAL_REVIEW:
            manifest_path, package = self._final_review_findings_context()
            from quality_review import final_review as fr

            if package is not None:
                review_status = fr.collect_campaign_status(package=package)
                scope = review_status.get("scope") or {}
                counts = review_status.get("status_counts") or {}
                snapshot = str(review_status.get("snapshot_digest") or "")
                failure_note = format_final_review_failure_reasons(
                    review_status.get("failure_reason_counts")
                )
                failure_suffix = f"；失败原因：{failure_note}" if failure_note else ""
                review_status_message = (
                    f"最终审校：{review_status.get('status')}；"
                    f"范围 {scope.get('file_count', 0)} 个文件 / {scope.get('item_count', 0)} 条译文；"
                    f"unit 完成 {counts.get('done', 0)}、失败 {counts.get('failed', 0)}、"
                    f"过期 {counts.get('stale', 0)}；findings {review_status.get('finding_count', 0)}；"
                    f"快照 {snapshot[:12] or '—'}{failure_suffix}。"
                )
                if manifest_path and fr.sync_dispatch_pending(manifest_path):
                    review_status_message += " 有未确认的同步派发，点击「继续审查」核对并恢复。"

                findings_enabled = (
                    review_status.get("status") == fr.STATUS_DONE
                    and any(
                        str(row.get("suggested_revision") or "").strip()
                        and row.get("revision_state") != fr.REVISION_STATE_APPLIED
                        for row in package.get("findings") or []
                    )
                )
            elif manifest_path and fr.sync_result_pending(manifest_path):
                review_status_message = FINAL_REVIEW_RECOVERY_MESSAGE
        if summary.can_apply:
            result_message = summary.message or "订正预览已通过，可安全写回。"
        elif review_status_message:
            result_message = review_status_message
        elif summary.message:
            result_message = f"订正结果：{summary.message}"
        else:
            result_message = "生成预览后，可在此确认订正结果并安全写回。"
        page.set_task_running(running)
        page.set_stop_label(self._task_stop_button_label() if running else "停止")
        task_state = self._task_state()
        page.set_controls(
            start_enabled=task_state.can_start,
            resume_enabled=task_state.can_resume,
            resume_visible=work_mode_spec(mode).supports_resume,
            resume_label=self.resume_btn.text(),
            writeback_enabled=summary.can_apply,
            findings_enabled=findings_enabled,
            export_enabled=export_enabled,
            export_tooltip=export_tooltip,
            selection_enabled=(
                proposal_stage_result is not None
                and int(proposal_stage_result.get("selectable_count") or 0) > 0
            ),
            result_message=result_message,
        )
        page.set_guidance_state(
            running=running,
            stopped=bool(getattr(self.runner, "stop_requested", False)),
            workflow_status=page.guidance_workflow_status,
            writeback_status=summary.status,
            can_apply=summary.can_apply,
            has_preview=bool(summary.manifest_path),
            resume_available=task_state.can_resume,
            findings_available=findings_enabled,
        )
        if workbench_nav_for_work_mode(mode) == WorkbenchNavItem.REVISION:
            self._refresh_active_workbench_page(work_mode_spec(mode))

    def _sync_sync_translation_page_controls(
        self,
        *,
        running: bool | None = None,
        label_only: bool = False,
    ) -> None:
        """Keep page-local Start/Stop aligned with the legacy translate/kill buttons."""
        sync_page = getattr(self, "sync_translation_page", None)
        if sync_page is None:
            return
        sync_page.set_start_label(self._translate_button_label())
        if label_only:
            return
        if running is None:
            running = self._task_page_running_chrome()
        sync_page.set_task_running(running)
        sync_page.set_stop_label(self._task_stop_button_label() if running else "停止")
        sync_page.set_start_enabled(self._task_state().can_start)

    def _on_open_translation_model_settings(self) -> None:
        """Open the unified editor, including its legacy migration entry."""
        self._focus_settings_section("profiles")

    def _refresh_translation_preprocessing_summary(
        self, config: dict[str, Any] | None, *, strategy: str = "",
    ) -> None:
        """Reuse a saved config read; unrelated navigation does no extra I/O."""
        sections = getattr(self, "_translation_target_sections", {}) or {}
        if not sections:
            return
        strategy = strategy or str(
            (getattr(self, "_translation_target", {}) or {}).get("strategy") or "gemini_batch"
        )
        summary = summarize_translation_preprocessing(
            config, game_root=str(self.state.get_game_root() or ""), strategy=strategy,
        )
        for section in sections.values():
            section.set_preprocessing_summary(summary.text, details=summary.details)

    def _refresh_translation_target_choices(self) -> None:
        """Sync the unified translation selector with the routing config."""
        sections = getattr(self, "_translation_target_sections", None)
        if not sections:
            return
        target = dict(getattr(self, "_translation_target", {}) or {})
        current_mode = self._current_work_mode()
        mode_strategy = (
            "sync"
            if current_mode == WorkMode.SYNC_TRANSLATION
            else "gemini_batch"
        )
        try:
            config = self.state.load_translator_config()
        except Exception:
            config = None

        self._refresh_translation_preprocessing_summary(config, strategy=mode_strategy)
        if not isinstance(config, dict) or "model_routing" not in config:
            self._translation_routing_active = False
            self._translation_supported_strategies = {}
            self._translation_profile_models = {}
            self._translation_target = {"profile_id": "", "strategy": mode_strategy}
            payload: dict[str, Any] = {
                "profiles": [],
                "hint": TRANSLATION_TARGET_COPY["legacy_unresolved_hint"],
                "selected_profile_id": "",
                "selected_strategy": mode_strategy,
                "disabled": True,
            }
            if isinstance(config, dict):
                from providers.model_routing_reader import read_routing_plan

                try:
                    plan = read_routing_plan(config, legacy_execution=mode_strategy)
                    route = plan.routes["translation"]
                    profile = plan.profiles[route.profile_id]
                except (ValueError, TypeError, KeyError, AttributeError):
                    pass
                else:
                    # Display the resolved legacy target, but never send its
                    # internal profile id as an explicit --profile override.
                    payload.update({
                        "profiles": [{
                            "id": profile.id,
                            "label": TRANSLATION_TARGET_COPY["legacy_profile"],
                            "model": profile.model,
                            "strategies": (route.strategy.value,),
                        }],
                        "hint": TRANSLATION_TARGET_COPY["legacy_hint"],
                        "selected_profile_id": profile.id,
                    })
            for section in sections.values():
                section.set_target_choices(payload)
            return

        from providers.model_routing_reader import profile_strategy_choices

        try:
            choices = profile_strategy_choices(config)
        except Exception as exc:
            self._translation_routing_active = False
            self._translation_supported_strategies = {}
            self._translation_profile_models = {}
            self._translation_target = {"profile_id": "", "strategy": mode_strategy}
            for section in sections.values():
                section.set_target_choices(
                    {
                        "profiles": [],
                        "hint": TRANSLATION_TARGET_COPY["invalid_hint"].format(
                            reason=type(exc).__name__,
                        ),
                        "selected_profile_id": "",
                        "selected_strategy": mode_strategy,
                        "disabled": True,
                    }
                )
            return

        entries = [dict(entry) for entry in choices.get("profiles") or ()]
        by_id = {str(entry.get("id") or ""): entry for entry in entries}
        profile_id = str(target.get("profile_id") or "")
        if profile_id not in by_id:
            default_profile = str(
                (choices.get("defaults") or {}).get("primary_profile_id") or ""
            )
            profile_id = (
                default_profile
                if default_profile in by_id
                else (next(iter(by_id), "") if by_id else "")
            )
        # Never silently fall back to another strategy: the visible execution
        # page must match the selected strategy, otherwise the start command
        # would contradict the selector. Unsupported pairs stay selected and
        # are blocked by _translation_target_is_runnable() with a clear hint.
        strategy = mode_strategy
        self._translation_routing_active = bool(entries)
        self._translation_profile_models = {
            str(entry.get("id") or ""): str(entry.get("model") or "")
            for entry in entries
        }
        self._translation_supported_strategies = {
            str(entry.get("id") or ""): tuple(
                str(item) for item in (entry.get("strategies") or ())
            )
            for entry in entries
        }
        self._translation_target = {"profile_id": profile_id, "strategy": strategy}
        for section in sections.values():
            section.set_target_choices(
                {
                    "profiles": entries,
                    "selected_profile_id": profile_id,
                    "selected_strategy": strategy,
                }
            )

    def _selected_translation_profile_id(self) -> str:
        if not getattr(self, "_translation_routing_active", False):
            return ""
        target = getattr(self, "_translation_target", {}) or {}
        return str(target.get("profile_id") or "")

    def _translation_target_is_runnable(self) -> bool:
        if not self._engine_allows_work_mode(self._current_work_mode()):
            return False
        if not getattr(self, "_translation_routing_active", False):
            return True
        target = getattr(self, "_translation_target", {}) or {}
        profile_id = str(target.get("profile_id") or "")
        strategy = str(target.get("strategy") or "")
        supported = (
            getattr(self, "_translation_supported_strategies", {}) or {}
        ).get(profile_id, ())
        mode_strategy = (
            "sync"
            if self._current_work_mode() == WorkMode.SYNC_TRANSLATION
            else "gemini_batch"
        )
        return bool(
            profile_id
            and strategy
            and strategy == mode_strategy
            and strategy in supported
        )

    def _on_translation_target_selected(self, profile_id: str, strategy: str) -> None:
        """Apply an explicit profile/strategy choice from the unified page."""
        if getattr(self, "_translation_target", {}) != {"profile_id": profile_id, "strategy": strategy}:
            self._invalidate_task_readiness()
        self._translation_target = {
            "profile_id": str(profile_id or ""),
            "strategy": str(strategy or ""),
        }
        target_mode = (
            WorkMode.SYNC_TRANSLATION
            if strategy == "sync"
            else WorkMode.BATCH_TRANSLATION
        )
        if target_mode != self._current_work_mode():
            self._set_work_mode(target_mode, refresh_manifest_writeback=True)
        else:
            # Same execution page: keep the hidden sibling selector in sync.
            self._refresh_translation_target_choices()
            model = (
                getattr(self, "_translation_profile_models", {}) or {}
            ).get(profile_id, profile_id)
            self.statusBar().showMessage(
                TRANSLATION_TARGET_COPY["resolved"].format(
                    model=model,
                    strategy=strategy_label(strategy),
                ),
                4000,
            )
            session = self._capture_mode_session()
            self._apply_session_workflow_ui({
                "status": session.workflow_status,
                "heading": session.workflow_heading,
                "message": session.workflow_message,
                "facts": session.workflow_facts,
            })
        self._sync_readiness_display()

    def _apply_work_mode_ui(
        self,
        *,
        refresh_manifest_writeback: bool = False,
        refresh_diagnostics: bool = False,
    ) -> None:
        spec = work_mode_spec(self._current_work_mode())
        self._update_timeline_steps(spec.mode)
        self.timeline.setVisible(False)
        if spec.mode in {
            WorkMode.BATCH_TRANSLATION,
            WorkMode.SYNC_TRANSLATION,
        }:
            self._refresh_translation_target_choices()
        self._sync_task_selectors_from_work_mode()
        self.action_panel.set_translate_label(spec.task_group_label)
        self._update_translate_button_label()
        if spec.resume_button_label:
            self.resume_btn.setText(spec.resume_button_label)
        self._update_resume_btn_text()
        self.resume_btn.setVisible(spec.supports_resume)
        # Task pages own progress and only expose writeback when the mode supports it.
        self.workbench_status_tabs.setTabText(0, "环境检查")
        self.workbench_status_tabs.setTabText(1, spec.progress_tab_label)
        self.workbench_status_tabs.setTabText(2, spec.writeback_tab_label)
        self._sync_workbench_status_surface()
        if spec.implemented:
            if spec.is_bootstrap and not self._bootstrap_task_ready(spec):
                hint = bootstrap_disabled_message(spec.bootstrap_kind)
            else:
                hint = spec.idle_workflow_message
        else:
            hint = spec.not_implemented_message
        self.work_mode_hint_label.setText(hint)
        if not self._engine_allows_work_mode(spec.mode):
            self.work_mode_hint_label.setText(self._engine_work_mode_hint(spec.mode))
        self._refresh_active_workbench_page(spec)

        # Prefer session-bound writeback path when restoring a page.
        session_manifest = str(self._writeback_manifest_path or "").strip() or None
        pending_workflow_ui = getattr(self, "_pending_restore_workflow_ui", None)
        pending_writeback = getattr(self, "_pending_restore_writeback_summary", None)
        self._pending_restore_workflow_ui = None
        self._pending_restore_writeback_summary = None
        restored_workflow_ui = False
        restored_writeback_ui = False

        def _try_restore_workflow_snapshot() -> bool:
            return self._apply_session_workflow_ui(pending_workflow_ui)

        def _try_restore_writeback_snapshot() -> bool:
            if pending_writeback is None:
                return False
            if spec.supports_translation_writeback and pending_writeback.can_apply:
                self._refresh_writeback_for_manifest_path(pending_writeback.manifest_path)
            else:
                self._set_writeback_summary(pending_writeback)
            return True

        if refresh_manifest_writeback or refresh_diagnostics:
            if session_manifest:
                try:
                    session_data = self.state.load_resume_manifest(
                        session_manifest,
                        work_mode=spec.mode,
                    )
                except ValueError:
                    session_data = None
                if session_data is not None:
                    self._refresh_workflow_from_latest_manifest(
                        latest_manifest=session_manifest,
                        manifest=session_data,
                    )
                    if refresh_manifest_writeback:
                        self._refresh_writeback_from_latest_manifest(
                            latest_manifest=session_manifest,
                            manifest=session_data,
                        )
                else:
                    # Path remembered but unloadable — keep UI snapshot if any.
                    restored_workflow_ui = _try_restore_workflow_snapshot()
                    if not restored_workflow_ui:
                        self._refresh_workflow_from_latest_manifest()
                    if refresh_manifest_writeback:
                        restored_writeback_ui = _try_restore_writeback_snapshot()
                        if not restored_writeback_ui:
                            self._refresh_writeback_from_latest_manifest()
                if refresh_diagnostics:
                    self._refresh_diagnostics_context(force=True)
            else:
                loaded_manifest = self._refresh_manifest_derived_ui(
                    refresh_writeback=refresh_manifest_writeback,
                    refresh_diagnostics=refresh_diagnostics,
                )
                # Non-resume modes have no disk manifest; re-apply progress snapshot.
                if not restored_workflow_ui and not (
                    spec.mode == WorkMode.SYNC_KEYWORD_EXTRACTION and loaded_manifest
                ):
                    restored_workflow_ui = _try_restore_workflow_snapshot()
                if refresh_manifest_writeback and not restored_writeback_ui:
                    restored_writeback_ui = _try_restore_writeback_snapshot()
        else:
            if session_manifest and spec.supports_resume:
                self._refresh_workflow_from_latest_manifest(latest_manifest=session_manifest)
            elif spec.mode == WorkMode.SYNC_KEYWORD_EXTRACTION:
                self._refresh_manifest_derived_ui()
            else:
                restored_workflow_ui = _try_restore_workflow_snapshot()
                if not restored_workflow_ui:
                    self._refresh_workflow_from_latest_manifest()
            # Soft switch (no disk refresh): restore frozen writeback UI when present.
            if pending_writeback is not None:
                _try_restore_writeback_snapshot()

        # Restore status-tab index when returning to a page.
        pending_stage = getattr(self, "_pending_restore_stage_index", None)
        self._pending_restore_stage_index = None
        if (
            pending_stage is not None
            and hasattr(self, "workbench_status_tabs")
            and 0 <= int(pending_stage) < self.workbench_status_tabs.count()
        ):
            blocked = self.workbench_status_tabs.blockSignals(True)
            self.workbench_status_tabs.setCurrentIndex(int(pending_stage))
            self.workbench_status_tabs.blockSignals(blocked)
        self._sync_workbench_status_surface()
        self._sync_workbench_status_chrome()

        # Keep session bag aligned after UI refresh mutates active fields.
        self._task_controllers().set_session(
            spec.mode, self._capture_mode_session()
        )
        # Global job gate (disables start/resume) vs page-owned stop chrome.
        task_state = self._task_state()
        running = task_state.running
        page_running = task_state.page_running_chrome
        bootstrap_ready = self._bootstrap_task_ready(spec)
        self._set_start_action_enabled(
            self._translate_button_enabled(
                spec=spec,
                bootstrap_ready=bootstrap_ready,
                running=running,
            )
        )
        if spec.mode == WorkMode.SYNC_TRANSLATION:
            self._sync_sync_translation_page_controls(running=page_running)
        resume_available = (
            (False, "任务运行中。") if running else self._resume_task_available()
        )
        self._update_resume_btn_enabled(
            running=running,
            resume_available=resume_available,
        )
        self._sync_batch_translation_page_controls(running=page_running)
        self._sync_keywords_page_controls(running=page_running)
        self._sync_revision_page_controls(running=page_running)
        self._update_split_submit_btn(running=running)
        self._sync_task_shortcuts()
        # Re-apply page chrome after enable flags so context cards stay correct.
        self._refresh_active_workbench_page(spec)
        self._sync_workbench_empty_states(resume_available=resume_available)

    def _update_timeline_steps(self, mode: WorkMode) -> None:
        from .work_modes import WorkMode
        if mode == WorkMode.BATCH_TRANSLATION:
            steps = [
                ("build", "准备"),
                ("submit", "提交"),
                ("status", "云端执行"),
                ("download", "下载结果"),
                ("check", "安全校验"),
            ]
        elif mode == WorkMode.KEYWORD_EXTRACTION:
            steps = [
                ("build-keywords", "准备"),
                ("submit", "提交"),
                ("status", "云端执行"),
                ("download", "下载结果"),
                ("export-keywords", "导出报告"),
            ]
        elif mode == WorkMode.REVISION:
            steps = [
                ("build-revisions", "准备"),
                ("submit", "提交"),
                ("status", "云端执行"),
                ("download", "下载结果"),
                ("preview-revisions", "校验预览"),
            ]
        elif mode in {
            WorkMode.SYNC_TRANSLATION,
            WorkMode.SYNC_KEYWORD_EXTRACTION,
            WorkMode.SYNC_REVISION,
            WorkMode.BOOTSTRAP_RAG,
            WorkMode.BOOTSTRAP_SOURCE_INDEX,
        }:
            steps = [
                ("run", "同步运行"),
            ]
        elif mode == WorkMode.PROJECT_ANALYSIS:
            steps = [
                ("project-analysis-ingest-keywords", "导入概要"),
                ("project-analysis-build-structure", "构建结构"),
                ("project-analysis-generate", "生成摘要"),
            ]
        else:
            steps = []
        self.timeline.set_steps(steps)
        self.timeline.set_current_step(None, "idle")

    def _update_project_analysis_timeline(
        self,
        workflow: ProjectAnalysisWorkflow,
    ) -> None:
        """Match Project Analysis progress chrome to the steps that will run."""
        labels = {
            "project-analysis-ingest-keywords": "导入概要",
            "project-analysis-build-structure": "构建结构",
            "project-analysis-generate": "生成摘要",
        }
        self.timeline.set_steps(
            [(key, labels[key]) for key in workflow.step_keys()]
        )
        self.timeline.set_current_step(None, "idle")

    def _sync_timeline_from_workflow_status(
        self,
        status: str,
        workflow: Any | None = None,
        *,
        step_key: str | None = None,
    ) -> None:
        if not hasattr(self, "timeline"):
            return
        if not self.timeline.steps:
            self.timeline.set_current_step(None, "idle")
            self.timeline.setVisible(False)
            return
        if step_key is None and workflow is not None:
            current_step = workflow.current_step()
            step_key = current_step.key if current_step else None
        if status == "idle":
            self.timeline.set_current_step(None, "idle")
            self.timeline.setVisible(False)
            return
        if status == "done":
            self.timeline.set_current_step(None, "done")
        else:
            self.timeline.set_current_step(step_key, status)
        self.timeline.setVisible(True)

    def _invalidate_manifest_caches(self, manifest_path: str | Path | None = None) -> None:
        state = getattr(self, "state", None)
        self._final_review_findings_cache_key = None
        self._final_review_findings_cache = None
        if state is None:
            return
        invalidate_history = getattr(state, "invalidate_manifest_history_cache", None)
        invalidate_file = getattr(state, "invalidate_manifest_file_cache", None)
        if callable(invalidate_history):
            invalidate_history()
        if callable(invalidate_file):
            invalidate_file(manifest_path)

    def _clear_completed_manifest_snapshot(self) -> None:
        self._completed_manifest_snapshot = None
        self._viewing_completed_manifest = False
        self._update_completed_manifest_entry_ui()

    def _update_completed_manifest_entry_ui(self) -> None:
        if not hasattr(self, "view_last_completed_btn"):
            return
        running = self._task_state().running
        if self._viewing_completed_manifest:
            self.view_last_completed_btn.setVisible(False)
            self.hide_completed_view_btn.setVisible(not running)
            return
        has_snapshot = self._completed_manifest_snapshot is not None
        self.view_last_completed_btn.setVisible(has_snapshot and not running)
        self.hide_completed_view_btn.setVisible(False)

    def _apply_manifest_workflow_display(
        self,
        display: ManifestWorkflowDisplay,
        split_entries: list[SplitManifestEntry],
    ) -> None:
        self._set_workflow_summary(
            display.status,
            display.heading,
            display.message,
            list(display.facts),
        )
        if display.progress is not None:
            self._workflow_progress = display.progress
            self._workflow_progress_base_facts = list(display.facts)
            self._workflow_progress_run_id = str(display.selected_manifest_path or "")
            self._apply_workflow_progress_ui()
        self._sync_timeline_from_workflow_status(
            display.status,
            display.workflow,
            step_key=display.timeline_step_key,
        )
        if self._split_entries_unchanged(split_entries):
            self._split_status_selected_manifest_path = display.selected_manifest_path
            self._update_split_status_selection_ui(display.selected_manifest_path)
        else:
            self._render_split_status_entries(
                split_entries,
                selected_manifest_path=display.selected_manifest_path,
            )

    def _show_completed_manifest_snapshot(self) -> None:
        snapshot = self._completed_manifest_snapshot
        if not isinstance(snapshot, dict):
            return
        display = snapshot.get("display")
        split_entries = snapshot.get("split_entries")
        if not isinstance(display, ManifestWorkflowDisplay):
            return
        entries = split_entries if isinstance(split_entries, list) else []
        self._viewing_completed_manifest = True
        self._apply_manifest_workflow_display(display, entries)
        self._update_completed_manifest_entry_ui()

    def _on_view_last_completed_task(self) -> None:
        self._show_completed_manifest_snapshot()
        snapshot = self._completed_manifest_snapshot or {}
        manifest_path = snapshot.get("manifest_path")
        if self._current_work_mode() == WorkMode.BATCH_TRANSLATION and isinstance(manifest_path, str):
            self._refresh_writeback_for_manifest_path(manifest_path)
        self._focus_workbench_status_tab(_BATCH_STAGE_EXECUTE)

    def _on_hide_completed_manifest_view(self) -> None:
        self._viewing_completed_manifest = False
        self._refresh_workflow_idle_summary()

    def _refresh_workflow_idle_summary(self) -> None:
        if self._task_state().running:
            return
        if hasattr(self, "timeline"):
            self.timeline.set_current_step(None, "idle")
            self.timeline.setVisible(False)
        self._render_split_status_entries([])
        spec = work_mode_spec(self._current_work_mode())
        facts: list[str] = []
        if self._completed_manifest_snapshot and not self._viewing_completed_manifest:
            manifest_path = self._completed_manifest_snapshot.get("manifest_path")
            if isinstance(manifest_path, str) and manifest_path.strip():
                facts.append(completed_manifest_entry_fact(spec, manifest_path))
        self._set_workflow_summary(
            "idle",
            spec.idle_workflow_heading,
            spec.idle_workflow_message,
            facts,
        )
        self._update_completed_manifest_entry_ui()

    def _refresh_workflow_from_latest_manifest(
        self,
        *,
        latest_manifest: Path | str | None = None,
        manifest: dict[str, object] | None = None,
        split_entries: list[SplitManifestEntry] | None = None,
        force_expand: bool = False,
    ) -> None:
        if self._task_state().running:
            return
        spec = work_mode_spec(self._current_work_mode())
        if not spec.implemented or not spec.supports_resume:
            self._refresh_workflow_idle_summary()
            return

        game_root = self.state.get_game_root()
        if game_root is None:
            self._refresh_workflow_idle_summary()
            return

        if latest_manifest is None:
            latest_manifest = self.state.get_latest_manifest_path_for_mode(
                game_root,
                spec.mode,
            )
        if latest_manifest is None:
            self._refresh_workflow_idle_summary()
            return

        if manifest is None:
            try:
                manifest = self.state.load_resume_manifest(
                    latest_manifest,
                    work_mode=spec.mode,
                )
            except ValueError:
                self._refresh_workflow_idle_summary()
                return

        if self._viewing_completed_manifest and not force_expand:
            snapshot = self._completed_manifest_snapshot
            if isinstance(snapshot, dict) and snapshot.get("manifest_path") == str(latest_manifest):
                self._show_completed_manifest_snapshot()
                return

        if split_entries is None:
            split_entries = self._split_entries_for_manifest(str(latest_manifest), manifest)
        split_fact_lines = summarize_split_entries(split_entries)
        display = build_manifest_workflow_display(
            spec,
            str(latest_manifest),
            manifest,
            extra_facts=split_fact_lines,
        )

        if display.archive_when_idle and not force_expand:
            self._completed_manifest_snapshot = {
                "manifest_path": str(latest_manifest),
                "display": display,
                "split_entries": list(split_entries),
            }
            self._viewing_completed_manifest = False
            self._refresh_workflow_idle_summary()
            return

        self._completed_manifest_snapshot = None
        self._viewing_completed_manifest = False
        self._apply_manifest_workflow_display(display, split_entries)
        self._update_completed_manifest_entry_ui()

    def _clear_bootstrap_progress_ui(self) -> None:
        self._bootstrap_progress = None
        self._bootstrap_progress_tracker = None
        self._workflow_progress = None
        self._workflow_progress_base_facts = []
        self._workflow_progress_run_id = ""
        self._progress_stopping = False
        if hasattr(self, "_bootstrap_progress_eta_timer"):
            self._bootstrap_progress_eta_timer.stop()
        if hasattr(self, "workflow_progress_bar"):
            self.workflow_progress_bar.setVisible(False)
        if hasattr(self, "workflow_progress_label"):
            self.workflow_progress_label.setVisible(False)
        page = getattr(self, "context_library_page", None)
        if page is not None:
            page.set_bootstrap_progress(None)

    def _clear_workflow_progress_ui(self) -> None:
        self._workflow_progress = None
        self._workflow_progress_base_facts = []
        self._workflow_progress_run_id = ""
        self._progress_stopping = False
        if hasattr(self, "workflow_progress_bar"):
            self.workflow_progress_bar.setVisible(False)
        if hasattr(self, "workflow_progress_label"):
            self.workflow_progress_label.setVisible(False)

    def _adapt_workflow_progress_for_display(self) -> object | None:
        state = self._workflow_progress
        if state is None:
            return None
        if isinstance(state, UnifiedProgressSnapshot):
            return state
        state_obj = getattr(self, "state", None)
        project_key = (
            str(state_obj.get_game_root() or "")
            if state_obj is not None and callable(getattr(state_obj, "get_game_root", None))
            else ""
        )
        workflow_obj = self._workflow
        run_id = str(
            getattr(workflow_obj, "manifest_path", "")
            or self._workflow_progress_run_id
            or ""
        )
        active_cmd = self._active_command
        stopping = self._progress_stopping and active_cmd in {
            CommandKind.TRANSLATION_WORKFLOW,
            CommandKind.PROJECT_ANALYSIS_WORKFLOW,
            CommandKind.BOOTSTRAP_WORK,
        }
        if getattr(state, "kind", "") == "sync_keywords":
            return sync_keyword_progress_snapshot(
                state,
                project_key=project_key,
                run_id=run_id,
                stopping=stopping and active_cmd == CommandKind.TRANSLATION_WORKFLOW,
            )
        if getattr(state, "kind", "") == "sync_plan_preparation":
            return sync_plan_preparation_progress_snapshot(
                state,
                project_key=project_key,
                run_id=run_id,
                stopping=stopping and active_cmd == CommandKind.TRANSLATION_WORKFLOW,
            )
        if isinstance(state, WorkflowProgressState):
            return workflow_progress_snapshot(
                state,
                project_key=project_key,
                run_id=run_id,
                stopping=stopping,
            )
        return state

    def _apply_workflow_progress_ui(self) -> None:
        if not hasattr(self, "workflow_progress_bar"):
            return

        adapted = self._adapt_workflow_progress_for_display()
        page = self._workflow_status_page()
        if (
            adapted is None
            and page is getattr(self, "sync_translation_page", None)
            and getattr(self._workflow_progress, "kind", "") == "sync_plan_preparation"
        ):
            return
        if page is not None and callable(getattr(page, "set_workflow_progress", None)):
            page.set_workflow_progress(adapted)
            if adapted is not None and hasattr(adapted, "extra_facts"):
                facts = format_progress_fact_lines(
                    adapted,
                    base_facts=self._workflow_progress_base_facts,
                )
            else:
                state = self._workflow_progress
                facts = list(self._workflow_progress_base_facts)
                if state is not None:
                    for fact in state.facts:
                        if fact and fact not in facts:
                            facts.append(fact)
            if callable(getattr(page, "set_workflow_facts", None)):
                page.set_workflow_facts(facts)
            return

        apply_progress_to_widgets(
            self.workflow_progress_bar,
            adapted,
            label_widget=getattr(self, "workflow_progress_label", None),
            facts_widget=getattr(self, "workflow_facts_label", None),
            base_facts=self._workflow_progress_base_facts,
        )

    def _restore_sync_keyword_progress_after_interrupt(
        self,
        last_progress: WorkflowProgressState | None,
        *,
        manifest_path: str = "",
        update_status: str = "",
    ) -> None:
        """Keep last trusted sync_keywords progress visible after stop or non-zero exit."""
        from .work_modes import WorkMode

        keywords_page = getattr(self, "keywords_page", None)
        if keywords_page is None:
            return
        state_obj = getattr(self, "state", None)
        game_root = state_obj.get_game_root() if state_obj is not None else None
        project_key = str(game_root or "")
        restored_progress: WorkflowProgressState | None = None
        restored_run_id = str(manifest_path or "")
        fallback_status = "paused_resumable" if update_status == "stopped" else "failed"

        # Prefer the current attempt's live queue counts: gemini_translate_batch.py
        # only writes sync_summary after the loop finishes, so an interrupted
        # resume still has the previous attempt's summary on disk.
        if (
            last_progress is not None
            and last_progress.visible
            and (last_progress.keyword_queue_known or not last_progress.indeterminate)
        ):
            restored_progress = replace(
                last_progress,
                status=fallback_status,
                remaining_seconds=None,
                label=strip_progress_eta_suffix(last_progress.label),
            )

        if restored_progress is None:
            candidate_path: Path | str | None = manifest_path or None
            if candidate_path is None and state_obj is not None and game_root is not None:
                try:
                    candidate_path = state_obj.get_latest_manifest_path_for_mode(
                        game_root,
                        WorkMode.SYNC_KEYWORD_EXTRACTION,
                    )
                except ValueError:
                    candidate_path = None
            if candidate_path and state_obj is not None:
                try:
                    loaded_manifest = state_obj.load_resume_manifest(
                        candidate_path,
                        work_mode=WorkMode.SYNC_KEYWORD_EXTRACTION,
                    )
                except ValueError:
                    loaded_manifest = None
                if isinstance(loaded_manifest, dict):
                    manifest_progress = sync_keyword_progress_from_manifest(loaded_manifest)
                    if manifest_progress.visible:
                        restored_progress = manifest_progress
                        restored_run_id = str(candidate_path)

        if restored_progress is None and last_progress is not None and last_progress.visible:
            restored_progress = replace(
                last_progress,
                status=fallback_status,
                remaining_seconds=None,
                label=strip_progress_eta_suffix(last_progress.label),
            )

        snapshot = sync_keyword_progress_snapshot(
            restored_progress,
            project_key=project_key,
            run_id=restored_run_id,
        )
        if snapshot is not None:
            keywords_page.set_workflow_progress(snapshot)

    def _workflow_progress_kind_for_step(self, step: Any) -> str:
        spec = work_mode_spec(self._current_work_mode())
        if step.key == "project-analysis-generate":
            return "project_analysis"
        if spec.mode == WorkMode.BATCH_TRANSLATION and step.key == "build":
            return "source_index_build"
        if spec.mode == WorkMode.SYNC_TRANSLATION and step.key in {"preview", "apply"}:
            return "sync_translation"
        if spec.mode == WorkMode.SYNC_TRANSLATION and step.key in {"sync-start", "sync-derive"}:
            return "sync_plan_preparation"
        if spec.mode == WorkMode.SYNC_KEYWORD_EXTRACTION:
            return "sync_keywords"
        if spec.mode == WorkMode.SYNC_REVISION:
            return "sync_revision"
        return ""

    def _apply_batch_remote_waiting_progress(
        self,
        mode: WorkMode,
        *,
        manifest_path: str = "",
    ) -> None:
        """Render honest indeterminate waiting progress after submitting remote Batch work."""
        state_obj = getattr(self, "state", None)
        project_key = (
            str(state_obj.get_game_root() or "")
            if state_obj is not None and callable(getattr(state_obj, "get_game_root", None))
            else ""
        )
        snap = batch_remote_waiting_snapshot(
            task_kind=mode.value,
            project_key=project_key,
            run_id=str(manifest_path or ""),
        )
        page = self._workflow_status_page()
        if page is not None and callable(getattr(page, "set_workflow_progress", None)):
            page.set_workflow_progress(snap)
            return
        if hasattr(self, "workflow_progress_bar"):
            apply_progress_to_widgets(
                self.workflow_progress_bar,
                snap,
                label_widget=getattr(self, "workflow_progress_label", None),
            )

    def _on_bootstrap_progress_eta_tick(self) -> None:
        if (
            self._active_command == CommandKind.BOOTSTRAP_SOURCE_INDEX
            and self._bootstrap_progress is not None
        ):
            self._apply_bootstrap_progress_ui()

    def _adapt_bootstrap_progress_for_page(self) -> object | None:
        """Adapt ``BootstrapProgressState`` into a ``UnifiedProgressSnapshot``."""
        state = self._bootstrap_progress
        if state is None:
            return None
        stopping = self._progress_stopping
        tracker = self._bootstrap_progress_tracker
        if tracker is not None:
            tracker.observe(state)
        remaining = (
            tracker.estimate_remaining_seconds(state)
            if tracker is not None and not stopping
            else None
        )
        return bootstrap_progress_snapshot(
            state,
            workflow_progress=self._workflow_progress,
            remaining_seconds=remaining,
            project_key=str(self.state.get_game_root() or ""),
            stopping=stopping,
        )

    def _apply_bootstrap_progress_ui(self) -> None:
        if not hasattr(self, "workflow_progress_bar"):
            return

        page = self._workflow_status_page()
        if page is not None and callable(getattr(page, "set_bootstrap_progress", None)):
            kind = self._bootstrap_progress.kind if self._bootstrap_progress is not None else ""
            page.set_bootstrap_progress(
                self._adapt_bootstrap_progress_for_page(),
                kind=kind,
            )
            return

        label_widget = getattr(self, "workflow_progress_label", None)
        state = self._bootstrap_progress
        if self._active_command == CommandKind.BOOTSTRAP_RAG and (
            self._task_state().running or self._progress_stopping
        ):
            workflow_state = self._workflow_progress
            if (
                workflow_state is not None
                and workflow_state.visible
                and not self._progress_stopping
            ):
                self._apply_workflow_progress_ui()
                return
            apply_progress_to_widgets(
                self.workflow_progress_bar,
                self._adapt_bootstrap_progress_for_page(),
                label_widget=label_widget,
            )
            return

        if state is None or state.kind != "source_index":
            apply_progress_to_widgets(
                self.workflow_progress_bar,
                None,
                label_widget=label_widget,
            )
            return

        adapted = self._adapt_bootstrap_progress_for_page()
        has_facts = bool(
            adapted is not None
            and (
                getattr(adapted, "extra_facts", None)
                or getattr(adapted, "metrics", None)
                or getattr(adapted, "facts", None)
            )
        )
        facts_widget = getattr(self, "workflow_facts_label", None) if has_facts else None
        apply_progress_to_widgets(
            self.workflow_progress_bar,
            adapted,
            label_widget=label_widget,
            facts_widget=facts_widget,
        )

    def _set_workflow_from_bootstrap_summary(self, summary: BootstrapSummary) -> None:
        if summary.status == "running":
            self._sync_timeline_from_workflow_status("running", step_key="run")
        elif summary.status in {"ready", "warning"}:
            self._sync_timeline_from_workflow_status("done", step_key="run")
            self._clear_bootstrap_progress_ui()
        elif summary.status == "failed":
            self._sync_timeline_from_workflow_status("failed", step_key="run")
            self._clear_bootstrap_progress_ui()
        elif summary.status in {"idle", "stale"}:
            self._sync_timeline_from_workflow_status("idle", step_key="run")
            self._clear_bootstrap_progress_ui()
        if hasattr(self, "timeline"):
            self.timeline.setVisible(False)
        self._set_workflow_summary(
            summary.status,
            summary.heading,
            summary.message,
            summary.facts,
        )

    def _refresh_writeback_from_latest_manifest(
        self,
        *,
        latest_manifest: Path | str | None = None,
        manifest: dict[str, object] | None = None,
    ) -> None:
        spec = work_mode_spec(self._current_work_mode())
        game_root = self.state.get_game_root()
        if spec.mode in {WorkMode.REVISION, WorkMode.SYNC_REVISION}:
            if latest_manifest is None and game_root is not None:
                latest_manifest = self.state.get_latest_manifest_path_for_mode(
                    game_root,
                    spec.mode,
                )
            if latest_manifest is None:
                self._set_writeback_summary(idle_writeback_summary_for_work_mode(spec.mode))
                return
            if manifest is None:
                try:
                    manifest = self.state.load_resume_manifest(
                        latest_manifest,
                        work_mode=spec.mode,
                    )
                except ValueError:
                    self._set_writeback_summary(idle_writeback_summary_for_work_mode(spec.mode))
                    return
            summary = summarize_revision_writeback_from_manifest(manifest)
            if summary is None:
                self._set_writeback_summary(idle_writeback_summary_for_work_mode(spec.mode))
                return
            self._set_writeback_summary(summary)
            return
        if spec.mode == WorkMode.KEYWORD_EXTRACTION:
            if latest_manifest is None and game_root is not None:
                latest_manifest = self.state.get_latest_manifest_path_for_mode(
                    game_root,
                    spec.mode,
                )
            if latest_manifest is None:
                self._set_writeback_summary(idle_writeback_summary_for_work_mode(spec.mode))
                return
            if manifest is None:
                try:
                    manifest = self.state.load_resume_manifest(
                        latest_manifest,
                        work_mode=spec.mode,
                    )
                except ValueError:
                    self._set_writeback_summary(idle_writeback_summary_for_work_mode(spec.mode))
                    return
            summary = summarize_keyword_result_from_manifest(manifest)
            if summary is None:
                self._set_writeback_summary(idle_writeback_summary_for_work_mode(spec.mode))
                return
            self._set_writeback_summary(summary)
            return

        if not spec.supports_translation_writeback:
            self._set_writeback_summary(idle_writeback_summary_for_work_mode(spec.mode))
            return

        if latest_manifest is None and game_root is not None:
            latest_manifest = self.state.get_latest_manifest_path_for_mode(
                game_root,
                spec.mode,
            )
        if latest_manifest is None:
            self._set_writeback_summary(idle_writeback_summary())
            return
        if manifest is None:
            try:
                manifest = self.state.load_resume_manifest(
                    latest_manifest,
                    work_mode=spec.mode,
                )
            except ValueError:
                self._set_writeback_summary(idle_writeback_summary())
                return

        summary = self._summarize_saved_batch_writeback(manifest)
        if summary is None:
            self._set_writeback_summary(idle_writeback_summary())
            return
        self._set_writeback_summary(summary)
        if not self._split_status_entries:
            self._refresh_split_status_ui(
                manifest_path=str(latest_manifest),
                manifest=manifest,
            )

    # --- UI actions ---

    def _on_global_switch_project(self) -> None:
        """Open settings workspace — same registry switch path, no third state machine."""
        if self._task_running:
            return
        self._on_go_to_workspace_for_project_switch()
        if self.state.get_workspace_root() is None:
            self.statusBar().showMessage(
                "请先创建 / 接入工作区，再从项目列表切换项目。",
                6000,
            )
        else:
            self.statusBar().showMessage(
                "请在项目列表中选择项目并「切换到此项目」。",
                5000,
            )

    def _on_select_project(self):
        if self._task_running:
            return
        # Same dirty-settings leave-guard as registry switch (global bar contract).
        if not self._confirm_unsaved_config_before_registry_switch():
            return
        start_dir = str(self.state.get_game_root() or Path.home())
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择游戏目录（项目根目录或 work 目录；项目根目录下存在 work/ 时会自动切换）",
            start_dir,
        )
        if directory:
            self._switch_game_root(directory)

    def _switch_game_root(self, directory: str) -> bool:
        runner_active = self.runner.is_running()
        if self._is_doctor_active():
            # Release the old project's UI ownership before a queued terminal
            # callback can interpret an old report as current evidence.
            self._task_controllers().bootstrap.discard_active_doctor(
                runner_active=runner_active
            )
            self._active_command = ""
            self._set_doctor_summary(stale_summary())
        if runner_active:
            self.runner.kill()
            self._set_task_running(False)
        try:
            effective_root, adjusted = self.state.set_game_root(directory)
            if adjusted:
                self._show_game_root_redirect_notice(
                    Path(directory),
                    effective_root,
                )
            else:
                self._clear_game_root_redirect_notice()
        except ValueError as exc:
            message_box_warning(self, "无法更新配置", str(exc))
            self._append_log(f"更新 translator_config.json 失败：{exc}")
            return False

        self._refresh_project_label()
        self._load_config_to_ui()
        self._active_command = ""
        # Project sessions are reset below, so their status-tab snapshot must
        # also start from the product default instead of leaking the old root.
        if getattr(self, "_shell_special_route", None) is not None:
            self._shell_task_status_index = _BATCH_STAGE_EXECUTE
        else:
            self._shell_task_status_index = None
            if hasattr(self, "workbench_status_tabs"):
                self._focus_workbench_status_tab(_BATCH_STAGE_EXECUTE)
        previous_mode = getattr(self, "_work_mode", WorkMode.BATCH_TRANSLATION)
        self._workbench_nav_item = workbench_nav_for_work_mode(previous_mode)
        self._reset_last_mode_by_nav()
        self._work_mode = default_work_mode_for_nav(self._workbench_nav_item)
        if self._mv_project_setup_available():
            self._workbench_nav_item = workbench_nav_for_work_mode(WorkMode.SYNC_TRANSLATION)
            self._work_mode = WorkMode.SYNC_TRANSLATION
            self._last_mode_by_nav[self._workbench_nav_item] = self._work_mode
        self._workflow = None
        self._writeback_manifest_path = ""
        controllers = self._task_controllers()
        controllers.reset_all_projects()
        self._task_state().reset_project_actions()
        self._set_doctor_summary(stale_summary())
        spec = work_mode_spec(self._current_work_mode())
        if spec.is_bootstrap:
            self._set_workflow_from_bootstrap_summary(stale_bootstrap_summary())
        else:
            self._set_workflow_summary(
                "stale",
                "项目已切换",
                "任务状态已清空；请先针对新项目重新检查。",
            )
        work_mode = getattr(self, "_work_mode", WorkMode.BATCH_TRANSLATION)
        controllers.set_session(work_mode, self._capture_mode_session())
        if spec.supports_translation_writeback:
            self._set_writeback_summary(stale_writeback_summary())
        else:
            self._set_writeback_summary(idle_writeback_summary_for_work_mode(spec.mode))
        self._apply_work_mode_ui(refresh_manifest_writeback=False)
        self._refresh_diagnostics_context()
        self._invalidate_manifest_caches()
        self._append_log(f"项目目录已设置为：{directory}")
        return True

    def _handle_post_apply_registry_sync(self) -> None:
        manifest_path = self._writeback_manifest_path
        if not manifest_path:
            return
        workspace_root = self.state.get_workspace_root()
        if workspace_root is None:
            return
        result = handle_post_apply_registry_update(
            self,
            workspace_root=workspace_root,
            game_root=self.state.get_game_root(),
            manifest_path=manifest_path,
        )
        if result.message:
            self._append_log(result.message)

    def _on_workspace_changed(self, workspace_root: Path) -> None:
        """Persist explicit workspace selection from the project list panel."""
        panel = self.__dict__.get("_games_registry_panel")
        try:
            self.state.set_workspace_root(workspace_root)
        except ValueError as exc:
            # Revert panel UI if it already showed the unpersisted path.
            if panel is not None and hasattr(panel, "set_workspace_root"):
                panel.set_workspace_root(self.state.get_workspace_root())
            message_box_warning(self, "无法更新工作区", str(exc))
            self._append_log(f"更新 workspace_root 失败：{exc}")
            return
        if panel is not None and hasattr(panel, "set_workspace_root"):
            panel.set_workspace_root(self.state.get_workspace_root())
        self._append_log(f"工作区已设置为：{workspace_root}")
        self.statusBar().showMessage(f"工作区：{workspace_root}", 5000)

    def _current_registry_doctor_report(self) -> dict | None:
        current_game_root = self.state.get_game_root()
        if (
            self._last_doctor_report is not None
            and current_game_root
            and self._last_doctor_report_game_root == current_game_root
        ):
            return self._last_doctor_report
        return None

    def _on_registry_switch_project(self, target: str) -> bool:
        if not self._confirm_unsaved_config_before_registry_switch():
            return False
        if not self._switch_game_root(target):
            return False
        panel = getattr(self, "_games_registry_panel", None)
        if panel is not None:
            # Highlight against the effective work root, not the Game_* folder.
            panel.set_current_game_root(self.state.get_game_root())
        # Stay on 项目列表; user can open 项目 when they need per-project knobs.
        self._show_settings_status("已切换项目", 5000)
        return True

    def _focus_settings_section(self, key: str) -> None:
        was_on_config = self._is_config_tab_active()
        previous_defer = self._defer_shell_route_transition
        self._defer_shell_route_transition = not was_on_config
        try:
            self._ensure_settings_page(key)
            if hasattr(self, "_config_tab") and hasattr(self, "tab_widget"):
                settings_index = self.tab_widget.indexOf(self._config_tab)
                if settings_index >= 0:
                    self.tab_widget.setCurrentIndex(settings_index)
            row = getattr(self, "_settings_nav_rows", {}).get(key)
            nav = getattr(self, "settings_nav", None)
            if nav is not None and row is not None:
                nav.setCurrentRow(row)
                stack = getattr(self, "settings_stack", None)
                if stack is not None:
                    stack.setCurrentIndex(row)
        finally:
            self._defer_shell_route_transition = previous_defer
        self._sync_shell_nav_selection()

        if key == "profiles":
            page = self._profiles_page()
            if page is not None:
                page.focus_defaults()

    def _on_go_to_workspace_for_project_switch(self) -> None:
        self._focus_settings_section("workspace")

    def _is_config_tab_active(self) -> bool:
        tab_widget = getattr(self, "tab_widget", None)
        config_tab = getattr(self, "_config_tab", None)
        if tab_widget is None or config_tab is None:
            return False
        return tab_widget.currentWidget() is config_tab

    def _activate_workspace_registry_section(self) -> None:
        # Materialize workspace page if the user navigated there.
        self._ensure_settings_page("workspace")
        panel = self.__dict__.get("_games_registry_panel")
        if panel is None:
            return
        panel.set_current_game_root(self.state.get_game_root())
        panel.activate_section()

    def _on_settings_nav_row_changed(self, row: int) -> None:
        if row < 0:
            return
        key = None
        for page_key, index in getattr(self, "_settings_nav_rows", {}).items():
            if index == row:
                key = page_key
                break
        coordinator = getattr(self, "_settings_coordinator", None) if key is not None else None
        if key is not None:
            self._ensure_settings_page(key)
        if coordinator is not None and key is not None:
            coordinator.activate(key)
        else:
            self._set_settings_stack_index(row)
        self._sync_settings_action_bar_enabled(task_running=self._task_running, nav_row=row)
        if self._settings_nav_rows.get("workspace") == row and self._is_config_tab_active():
            self._activate_workspace_registry_section()
        self._sync_shell_nav_selection()

    def _sync_settings_action_bar_enabled(
        self,
        *,
        task_running: bool,
        nav_row: int | None = None,
    ) -> None:
        """Sync Settings bottom chrome for the active section.

        Workspace/project-list actions write registry state immediately, so the
        usual reload/restore/save buttons stay hidden and a muted instant-save
        label is shown — unless another settings section left unsaved config
        changes. In that dirty case, save and reload reappear with a warning
        label so the user can persist or discard before switching projects;
        restore-defaults stays off the project list.
        """
        if nav_row is None:
            nav = getattr(self, "settings_nav", None)
            current_row = nav.currentRow() if nav is not None else -1
        else:
            current_row = nav_row
        on_workspace = self._settings_nav_rows.get("workspace") == current_row
        has_unsaved_config = (
            on_workspace and self._config_tab_has_unsaved_changes()
        )
        # Workspace is registry-immediate; hide config chrome unless other
        # sections left unsaved changes (then offer save + reload-to-discard).
        show_dirty_config_actions = not on_workspace or has_unsaved_config
        allow_config_save = not task_running and show_dirty_config_actions
        self._task_state().can_save_config = allow_config_save
        context_label = getattr(self, "settings_action_context_label", None)
        if context_label is not None:
            context_label.setVisible(on_workspace)
            if on_workspace:
                context_label.setText(
                    SETTINGS_WORKSPACE_UNSAVED_CHANGES
                    if has_unsaved_config
                    else SETTINGS_WORKSPACE_IMMEDIATE_SAVE
                )
                tone = "warning" if has_unsaved_config else "muted"
                if context_label.property("tone") != tone:
                    context_label.setProperty("tone", tone)
                    self._repolish_widget(context_label)
        if hasattr(self, "save_config_btn"):
            self.save_config_btn.setVisible(show_dirty_config_actions)
            self.save_config_btn.setEnabled(allow_config_save)
        if hasattr(self, "restore_defaults_btn"):
            # Restore-defaults stays off the project list (writes UI only for
            # model/context knobs; not a discard of in-flight edits alone).
            self.restore_defaults_btn.setVisible(not on_workspace)
            self.restore_defaults_btn.setEnabled(allow_config_save)
        if hasattr(self, "reload_config_btn"):
            self.reload_config_btn.setVisible(show_dirty_config_actions)
            self.reload_config_btn.setEnabled(not task_running)
        save_shortcut = getattr(self, "_save_config_shortcut", None)
        if save_shortcut is not None:
            save_shortcut.setEnabled(allow_config_save)

    def _refresh_api_status(self) -> None:
        # Do not materialize the keys page just to refresh a hidden label.
        label = self._settings_widget("api_status_label") if hasattr(self, "_settings_widget") else self.__dict__.get("api_status_label")
        if label is None:
            return
        # Load keys once — get_api_key_status reuses the same list.
        file_keys = self.state.load_api_keys()
        count, source = self.state.get_api_key_status(file_keys=file_keys)

        if count == 0:
            message = "当前状态：尚未配置有效 API Key。"
        elif source == "environment":
            message = f"当前状态：已通过环境变量配置 {count} 个有效 Key（只读）。"
            if file_keys:
                message += f" 本地文件另保存了 {len(file_keys)} 条 Key 记录。"
        else:
            masked = "、".join(mask_api_key(key) for key in file_keys if key.strip())
            message = f"当前状态：已保存 {len(file_keys)} 个 Key（有效 {count} 个）。"
            if masked:
                message += f"\n{masked}"

        label.setText(message)

    def _current_theme_preference_from_ui(self) -> str:
        # Do not materialize Settings · 外观 just to read a theme preference.
        combo = self._settings_widget("theme_combo")
        if combo is not None:
            try:
                preference = combo.currentData()
            except Exception:
                preference = None
            if isinstance(preference, str):
                return normalize_theme_preference(preference)
        return normalize_theme_preference(getattr(self, "_theme_preference", DEFAULT_THEME_PREFERENCE))

    def _current_accent_preference_from_ui(self) -> str:
        # Do not materialize Settings · 外观 just to read an accent preference.
        combo = self._settings_widget("accent_combo")
        if combo is not None:
            try:
                preference = combo.currentData()
            except Exception:
                preference = None
            if isinstance(preference, str):
                return normalize_accent_preference(preference)
        return normalize_accent_preference(
            getattr(self, "_accent_preference", DEFAULT_ACCENT_PREFERENCE)
        )

    def _current_backdrop_preference_from_ui(self) -> str:
        # Do not materialize Settings · 外观 just to read a backdrop preference.
        combo = self._settings_widget("backdrop_combo")
        if combo is not None:
            try:
                preference = combo.currentData()
            except Exception:
                preference = None
            if isinstance(preference, str):
                return normalize_backdrop_preference(preference)
        return normalize_backdrop_preference(
            getattr(self, "_backdrop_preference", DEFAULT_BACKDROP_PREFERENCE)
        )

    def _advanced_settings_values_from_ui(self) -> dict[str, object]:
        widgets = getattr(self, "_advanced_setting_widgets", {})
        if not widgets:
            return {}
        values: dict[str, object] = {}
        for field in ADVANCED_SETTING_FIELDS:
            if field.key in _SETTINGS_WORKSPACE_MANAGED_KEYS:
                continue
            widget = widgets.get(field.key)
            if widget is None:
                continue
            if field.kind == "gemini_model_list" and isinstance(widget, QListWidget):
                values[field.key] = self._gemini_model_checklist_values(widget)
            elif field.kind == "gemini_catalog_list":
                values[field.key] = self._gemini_catalog_list_values(widget)
            else:
                values[field.key] = setting_value_from_widget(field, widget)
        return values

    def _load_advanced_settings_to_ui(
        self,
        values: dict[str, object],
        *,
        keys: frozenset[str] | None = None,
    ) -> None:
        widgets = getattr(self, "_advanced_setting_widgets", {})
        if not widgets:
            return
        error_labels = getattr(self, "_advanced_setting_error_labels", {})
        provisional = config_with_pending_catalog_updates(None, values)
        for field in ADVANCED_SETTING_FIELDS:
            if field.key in _SETTINGS_WORKSPACE_MANAGED_KEYS:
                continue
            if keys is not None and field.key not in keys:
                continue
            widget = widgets.get(field.key)
            if widget is None:
                continue
            value = values.get(field.key, field.default)
            if field.kind == "gemini_model_list" and isinstance(widget, QListWidget):
                try:
                    config = self.state.load_translator_config()
                except Exception:
                    config = {}
                checklist_config = (
                    config_with_pending_catalog_updates(config, values)
                    if isinstance(config, dict)
                    else provisional
                )
                self._refresh_gemini_model_checklist(
                    widget,
                    selected=value,
                    config=checklist_config,
                )
                self._set_gemini_model_checklist_values(widget, value)
                update_setting_error_label(
                    field,
                    error_labels.get(field.key),
                    value,
                    translator_config=checklist_config,
                )
            elif field.kind == "gemini_catalog_list":
                self._set_gemini_catalog_list_values(widget, value)
                update_setting_error_label(
                    field,
                    error_labels.get(field.key),
                    value,
                    translator_config=provisional,
                )
            else:
                apply_setting_value_to_widget(field, widget, value)
                update_setting_error_label(
                    field,
                    error_labels.get(field.key),
                    value,
                    translator_config=provisional,
                )
        # Keep rotation pool checklist enabled only when model rotation is on.
        enabled_widget = widgets.get("model_rotation_enabled")
        if isinstance(enabled_widget, QCheckBox):
            self._on_model_rotation_enabled_toggled(enabled_widget.isChecked())

    def _format_advanced_setting_text(self, field: SettingField, value: object) -> str:
        return format_setting_text(field, value)

    def _refresh_font_install_status(self) -> None:
        label = getattr(self, "font_install_status_label", None)
        button = getattr(self, "download_fonts_btn", None)
        if label is None:
            return
        installed = optional_fonts_installed()
        core_installed = installed or core_optional_fonts_installed()
        if installed:
            label.setText(
                f"已安装到 {user_fonts_dir()}。GUI 将使用 HarmonyOS Sans SC（含多字重）和 "
                "LXGW WenKai Mono GB。"
            )
        elif core_installed:
            label.setText(
                f"已安装基础推荐字体到 {user_fonts_dir()}，但缺少 Medium / Bold 字重；"
                "重新下载可补齐粗体字重。"
            )
        else:
            label.setText(
                "尚未完整安装推荐字体；当前使用系统字体回退，不影响 GUI 功能。"
            )
        if button is not None and getattr(self, "_font_install_worker", None) is None:
            button.setEnabled(True)
            button.setText("重新下载推荐字体" if core_installed else "下载推荐字体")

    def _on_download_recommended_fonts(self) -> None:
        active_worker = getattr(self, "_font_install_worker", None)
        if active_worker is not None:
            self._request_cancel_font_install(active_worker)
            return
        reply = message_box_question(
            self,
            "下载推荐字体",
            (
                "将从华为官方资源下载 HarmonyOS Sans，并从霞鹜文楷官方 Release "
                "下载 LXGW WenKai Mono GB。\n\n"
                "预计下载约 80 MB；下载后会校验 SHA-256，并保存到当前用户缓存目录。"
                "是否继续？"
            ),
            yes_text="下载",
            no_text="取消",
            default="yes",
        )
        if reply != "yes":
            return

        button = getattr(self, "download_fonts_btn", None)
        if button is not None:
            button.setEnabled(True)
            button.setText("停止下载")
        label = getattr(self, "font_install_status_label", None)
        if label is not None:
            label.setText("正在从字体发布者的官方来源下载并校验，请稍候…")
        progress = getattr(self, "font_install_progress", None)
        if progress is not None:
            apply_progress_to_widgets(
                progress,
                install_task_progress_snapshot(
                    task_kind="font_install",
                    label=PROGRESS_DISPLAY_COPY["install_font_running"],
                ),
            )

        worker = FontInstallWorker(self)
        worker.completed.connect(self._on_recommended_fonts_downloaded)
        worker.finished.connect(worker.deleteLater)
        self._font_install_worker = worker
        worker.start()

    def _request_cancel_font_install(self, worker: object) -> bool:
        """If the font install is running, request cancel and flip the button."""
        if worker is None or not getattr(worker, "isRunning", lambda: False)():
            return False
        request_cancel = getattr(worker, "request_cancel", None)
        if callable(request_cancel):
            request_cancel()
        button = getattr(self, "download_fonts_btn", None)
        if button is not None:
            button.setEnabled(True)
            button.setText("正在取消…")
        progress = getattr(self, "font_install_progress", None)
        if progress is not None:
            apply_progress_to_widgets(
                progress,
                install_task_progress_snapshot(
                    task_kind="font_install",
                    label=PROGRESS_DISPLAY_COPY["install_font_stopping"],
                    stopping=True,
                ),
            )
        self.statusBar().showMessage("正在取消字体下载…", 4000)
        return True

    def _on_recommended_fonts_downloaded(self, result: FontInstallResult) -> None:
        self._font_install_worker = None
        if self._shutdown_requested:
            return
        progress = getattr(self, "font_install_progress", None)
        if progress is not None:
            apply_progress_to_widgets(progress, None)
        self._refresh_font_install_status()
        if getattr(result, "cancelled", False):
            self._show_settings_status("已取消推荐字体下载。", 4000)
            return
        if result.ok:
            self._show_settings_status("推荐字体下载完成；重启 GUI 后生效。", 8000)
            message_box_information(
                self,
                "字体安装完成",
                "HarmonyOS Sans SC 和 LXGW WenKai Mono GB 已安装。\n"
                "请重启 GUI 以加载推荐字体。",
            )
            return
        label = getattr(self, "font_install_status_label", None)
        if label is not None:
            label.setText(
                "字体下载失败，GUI 将继续使用系统字体回退。\n"
                f"错误：{result.error}"
            )
        self._show_settings_status("推荐字体下载失败；已继续使用系统字体。", 8000)

    def _show_advanced_setting_errors(self, errors: dict[str, str]) -> None:
        labels = getattr(self, "_advanced_setting_error_labels", {})
        for key, label in labels.items():
            label.setText(errors.get(key, ""))
        if errors:
            self._focus_advanced_setting(next(iter(errors)))

    def _clear_advanced_setting_errors(self) -> None:
        self._show_advanced_setting_errors({})

    def _focus_advanced_setting(self, key: str) -> None:
        if key in _SETTINGS_WORKSPACE_MANAGED_KEYS:
            self._focus_settings_section("workspace")
            widget = getattr(self, "_advanced_setting_widgets", {}).get(key)
            if widget is not None:
                widget.setFocus()
            return
        field = ADVANCED_SETTING_FIELD_BY_KEY.get(key)
        if key in CONTEXT_PRIMARY_SETTING_KEYS or (
            field is not None and field.category == CONTEXT_PRIMARY_SETTING_CATEGORY
        ):
            page_key = "context"
        elif field is not None and field.category in {"项目与资源", "准备流程"}:
            page_key = "project"
        else:
            page_key = "advanced"
        self._focus_settings_section(page_key)
        if page_key == "advanced" and self._advanced_page() is not None:
            self._advanced_page().focus_issue(SettingsIssue("advanced", key, ""))
            return
        if page_key == "project" and self._project_page() is not None:
            self._project_page().focus_issue(SettingsIssue("project", key, ""))
            return
        widget = getattr(self, "_advanced_setting_widgets", {}).get(key)
        if widget is not None:
            widget.setFocus()

    def _show_settings_status(self, message: str, timeout: int = 4000) -> None:
        try:
            self.statusBar().showMessage(message, timeout)
        except Exception:
            return

    def _config_snapshot_keys_for_pages(self, pages: set[str]) -> set[str]:
        """Dirty-snapshot keys owned by the given settings sections."""
        registry = getattr(self, "_settings_registry", None)
        if registry is not None:
            return set(registry.config_keys_for_pages(pages))
        keys: set[str] = set()
        for page in pages:
            keys.update(_CONFIG_SNAPSHOT_KEYS_BY_PAGE.get(page, ()))
        if "advanced" in pages:
            keys.update(
                field.key
                for field in ADVANCED_SETTING_FIELDS
                if field.key not in _SETTINGS_WORKSPACE_MANAGED_KEYS
            )
        return keys

    def _sync_settings_dirty_baseline(self, snapshot: Mapping[str, object]) -> None:
        """Keep the host snapshot and coordinator dirty baseline in lockstep."""
        self._config_ui_saved_snapshot = dict(snapshot)
        coordinator = getattr(self, "_settings_coordinator", None)
        setter = getattr(coordinator, "set_baseline", None) if coordinator is not None else None
        if callable(setter):
            setter(snapshot)

    def _update_config_ui_saved_snapshot(
        self, *, pages: set[str] | None = None
    ) -> None:
        """Refresh the unsaved-changes baseline after loading config into widgets.

        Full loads (``pages is None``) replace the baseline entirely. Partial
        loads only update keys for the reloaded sections so edits on other open
        pages stay dirty and are not folded into the "saved" baseline.
        """
        current = self._current_config_ui_snapshot()
        if pages is None:
            self._sync_settings_dirty_baseline(current)
            return
        baseline = getattr(self, "_config_ui_saved_snapshot", None) or {}
        if not baseline:
            # First materialization: accept the full current shape (defaults for
            # unbuilt widgets) so later comparisons are well-defined.
            self._sync_settings_dirty_baseline(current)
            return
        page_keys = self._config_snapshot_keys_for_pages(pages)
        if not page_keys:
            return
        merged = dict(baseline)
        for key in page_keys:
            if key in current:
                merged[key] = current[key]
        self._sync_settings_dirty_baseline(merged)

    def _mapping_from_entry(self, entry: object) -> dict[str, object] | None:
        """Convert a config-snapshot custom-provider entry to a mapping.

        Malformed sequences (e.g. a single-element tuple) are skipped instead of
        raising, so hand-edited or stale snapshots degrade gracefully.
        """
        if isinstance(entry, Mapping):
            return dict(entry)
        if isinstance(entry, (list, tuple)) and all(
            isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in entry
        ):
            try:
                return dict(entry)
            except (TypeError, ValueError):
                return None
        return None

    def _current_config_ui_snapshot(self) -> dict[str, object]:
        """Snapshot only already-built settings widgets (no lazy page build)."""

        def _checked(name: str, default: bool = False) -> bool:
            widget = self._settings_widget(name)
            return bool(widget.isChecked()) if widget is not None else default

        def _combo_text(name: str, default: str = "") -> str:
            widget = self._settings_widget(name)
            if widget is None:
                return default
            return self._config_string(widget.currentText())

        thinking_combo = self._settings_widget("batch_thinking_combo")
        thinking_val = thinking_combo.currentData() if thinking_combo is not None else ""
        thinking_level = thinking_val if isinstance(thinking_val, str) else ""
        storage_cb = self._settings_widget("context_storage_game_cb")
        storage_location = (
            "game"
            if storage_cb is not None and storage_cb.isChecked()
            else "tool"
        )
        snapshot: dict[str, object] = {
            "rag_enabled": _checked("rag_enabled_cb"),
            "source_index_enabled": _checked("source_index_enabled_cb"),
            "bootstrap_on_build": _checked("bootstrap_on_build_cb"),
            "sync_source_index_enabled": _checked("sync_source_index_enabled_cb"),
            "sync_project_analysis_inject_enabled": _checked(
                "sync_inject_published_brief_cb"
            ),
            "context_storage_location": storage_location,
            "sync_backend": self._selected_sync_backend(),
            "sync_model": _combo_text("sync_model_combo"),
            "litellm_model": self._litellm_model_text(),
            "custom_litellm_providers": (
                self._litellm_page().collect()["custom_litellm_providers"]
                if self._litellm_page() is not None
                else tuple(
                    tuple(sorted(entry.items()))
                    for entry in self._custom_provider_entries()
                )
            ),
            "batch_model": _combo_text("batch_model_combo"),
            "sync_embedding_model": _combo_text("sync_embedding_combo"),
            "batch_embedding_model": _combo_text("batch_embedding_combo"),
            "batch_thinking_level": thinking_level,
            "theme": self._current_theme_preference_from_ui(),
            "accent": self._current_accent_preference_from_ui(),
            "backdrop": self._current_backdrop_preference_from_ui(),
        }
        snapshot.update(self._advanced_settings_values_from_ui())
        models_page = self._models_page()
        if models_page is not None:
            snapshot.update(models_page.collect())
        profiles_page = self.__dict__.get("_profiles_settings_page")
        if profiles_page is not None:
            snapshot.update(profiles_page.collect())
        context_page = self._context_page()
        if context_page is not None:
            snapshot.update(context_page.collect())
        advanced_page = self._advanced_page()
        if advanced_page is not None:
            snapshot.update(advanced_page.collect())
        appearance_page = self._appearance_page()
        if appearance_page is not None:
            snapshot.update(appearance_page.collect())
        return snapshot

    def _restore_config_ui_snapshot(self, snapshot: dict[str, object]) -> None:
        """Re-apply a prior UI snapshot onto already-built settings widgets."""
        if not snapshot:
            return
        previous_loading = self._loading_config_to_ui
        self._loading_config_to_ui = True
        try:
            context_page = self._context_page()
            if context_page is not None:
                context_snapshot = {
                    key: snapshot[key]
                    for key in context_page.config_keys
                    if key in snapshot
                }
                if context_snapshot:
                    context_page.load(context_snapshot, restore=True)
            else:
                rag_cb = self._settings_widget("rag_enabled_cb")
                if rag_cb is not None and "rag_enabled" in snapshot:
                    rag_cb.setChecked(bool(snapshot["rag_enabled"]))
                source_cb = self._settings_widget("source_index_enabled_cb")
                if source_cb is not None and "source_index_enabled" in snapshot:
                    source_cb.setChecked(bool(snapshot["source_index_enabled"]))
                sync_source_cb = self._settings_widget("sync_source_index_enabled_cb")
                if sync_source_cb is not None and "sync_source_index_enabled" in snapshot:
                    sync_source_cb.setChecked(
                        bool(snapshot["sync_source_index_enabled"])
                    )
                sync_inject_cb = self._settings_widget("sync_inject_published_brief_cb")
                if (
                    sync_inject_cb is not None
                    and "sync_project_analysis_inject_enabled" in snapshot
                ):
                    sync_inject_cb.setChecked(
                        bool(snapshot["sync_project_analysis_inject_enabled"])
                    )
                bootstrap_cb = self._settings_widget("bootstrap_on_build_cb")
                if bootstrap_cb is not None and "bootstrap_on_build" in snapshot:
                    bootstrap_cb.setChecked(bool(snapshot["bootstrap_on_build"]))
                storage_cb = self._settings_widget("context_storage_game_cb")
                if storage_cb is not None and "context_storage_location" in snapshot:
                    storage_cb.setChecked(
                        snapshot["context_storage_location"] == "game"
                    )

            profiles_page = self._profiles_page()
            if profiles_page is not None and "model_routing" in snapshot:
                profiles_page.load(
                    {"model_routing": snapshot["model_routing"]}, restore=True
                )

            backend_combo = self._settings_widget("sync_backend_combo")
            if backend_combo is not None and "sync_backend" in snapshot:
                backend = str(snapshot.get("sync_backend") or "gemini")
                idx = backend_combo.findData(backend)
                if idx >= 0:
                    backend_combo.setCurrentIndex(idx)

            models_page = self._models_page()
            if models_page is not None:
                models_snapshot = {
                    key: snapshot[key]
                    for key in (
                        "sync_model",
                        "sync_embedding_model",
                        "batch_model",
                        "batch_embedding_model",
                        "batch_thinking_level",
                    )
                    if key in snapshot
                }
                if models_snapshot:
                    models_page.load(models_snapshot, restore=True)
            else:
                if "sync_model" in snapshot:
                    sync_model = self._settings_widget("sync_model_combo")
                    if sync_model is not None:
                        self._set_combo_value(sync_model, snapshot["sync_model"])
                if "batch_model" in snapshot:
                    batch_model = self._settings_widget("batch_model_combo")
                    if batch_model is not None:
                        self._set_combo_value(batch_model, snapshot["batch_model"])
                if "sync_embedding_model" in snapshot:
                    sync_emb = self._settings_widget("sync_embedding_combo")
                    if sync_emb is not None:
                        self._set_combo_value(sync_emb, snapshot["sync_embedding_model"])
                if "batch_embedding_model" in snapshot:
                    batch_emb = self._settings_widget("batch_embedding_combo")
                    if batch_emb is not None:
                        self._set_combo_value(batch_emb, snapshot["batch_embedding_model"])
                if "batch_thinking_level" in snapshot:
                    self._set_batch_thinking_value(
                        str(snapshot.get("batch_thinking_level") or "")
                    )
            page = self._litellm_page()
            if page is not None:
                litellm_snapshot = {
                    key: snapshot[key]
                    for key in (
                        "sync_backend",
                        "litellm_model",
                        "custom_litellm_providers",
                    )
                    if key in snapshot
                }
                if litellm_snapshot:
                    page.load(litellm_snapshot, restore=True)
                    self._populate_litellm_keys_provider_combo(
                        selected=page._current_litellm_provider()
                    )
            if "theme" in snapshot or "accent" in snapshot or "backdrop" in snapshot:
                theme = str(
                    snapshot.get(
                        "theme",
                        getattr(self, "_theme_preference", DEFAULT_THEME_PREFERENCE),
                    )
                    or DEFAULT_THEME_PREFERENCE
                )
                accent = str(
                    snapshot.get(
                        "accent",
                        getattr(self, "_accent_preference", DEFAULT_ACCENT_PREFERENCE),
                    )
                    or DEFAULT_ACCENT_PREFERENCE
                )
                backdrop = str(
                    snapshot.get(
                        "backdrop",
                        getattr(self, "_backdrop_preference", DEFAULT_BACKDROP_PREFERENCE),
                    )
                    or DEFAULT_BACKDROP_PREFERENCE
                )
                appearance_page = self._appearance_page()
                if appearance_page is not None:
                    appearance_page.load(
                        {"theme": theme, "accent": accent, "backdrop": backdrop},
                        restore=True,
                    )
                else:
                    self._set_theme_combo_value(theme)
                    self._set_accent_combo_value(accent)
                    self._set_backdrop_combo_value(backdrop)
                # load(..., restore=True) blocks combo signals, so preview
                # callbacks never run. Keep the live host preference aligned
                # with the restored combo (unsaved preview included).
                self._set_theme_preference(theme, persist=False)
                self._set_accent_preference(accent, persist=False)
                self._set_backdrop_preference(backdrop, persist=False)

            advanced_keys = {
                field.key
                for field in ADVANCED_SETTING_FIELDS
                if field.key not in _SETTINGS_WORKSPACE_MANAGED_KEYS
            }
            advanced_values = {
                key: snapshot[key] for key in advanced_keys if key in snapshot
            }
            if advanced_values and self.__dict__.get("_advanced_setting_widgets"):
                # Only write advanced keys present in the snapshot; keys owned
                # by newly materialized pages must keep their loaded values.
                merged = recommended_advanced_settings()
                merged.update(advanced_values)
                self._load_advanced_settings_to_ui(
                    merged,
                    keys=frozenset(advanced_values),
                )
            advanced_page = self._advanced_page()
            if advanced_page is not None:
                advanced_snapshot = {
                    key: snapshot[key]
                    for key in advanced_page.config_keys
                    if key in snapshot
                }
                if advanced_snapshot:
                    advanced_page.load(advanced_snapshot, restore=True)
        finally:
            self._loading_config_to_ui = previous_loading

    def _read_settings_ui_snapshot(self) -> dict[str, object] | None:
        """Return the current settings snapshot, or None for incomplete hosts.

        Only swallows AttributeError / RuntimeError from ``MainWindow.__new__``
        helpers and deleted Qt objects. Other snapshot failures must propagate
        so leave-guard cannot treat a broken read as a clean config.
        """
        current_fn = getattr(self, "_current_config_ui_snapshot", None)
        if not callable(current_fn):
            return None
        try:
            current = current_fn()
        except (AttributeError, RuntimeError):
            return None
        if not isinstance(current, dict):
            return None
        return current

    def _config_tab_has_unsaved_changes(self) -> bool:
        if self._loading_config_to_ui:
            return False
        current = self._read_settings_ui_snapshot()
        coordinator = getattr(self, "_settings_coordinator", None)
        if coordinator is not None and current is not None:
            return bool(coordinator.is_dirty(current))
        # Cold start / helper tests: empty snapshot means nothing editable yet.
        saved = getattr(self, "_config_ui_saved_snapshot", None) or {}
        if not saved or current is None:
            return False
        return current != saved

    def _unsaved_config_choice(self, kind: str) -> str:
        """Return proceed/save/discard/cancel for one leave-guard kind."""
        coordinator = getattr(self, "_settings_coordinator", None)
        current = self._read_settings_ui_snapshot()
        prompt = None
        if coordinator is not None and current is not None:
            prompt = coordinator.leave_guard_prompt(kind, current=current)
        elif self._config_tab_has_unsaved_changes():
            prompt = settings_leave_guard_prompt(kind)
        if prompt is None:
            return "proceed"

        message = QMessageBox(self)
        message.setIcon(QMessageBox.Icon.Warning)
        message.setWindowTitle(prompt.title)
        message.setText(prompt.text)
        message.setInformativeText(prompt.informative)
        save_btn = message.addButton(
            prompt.save_label, QMessageBox.ButtonRole.AcceptRole
        )
        discard_btn = message.addButton(
            prompt.discard_label, QMessageBox.ButtonRole.DestructiveRole
        )
        message.addButton(
            prompt.cancel_label, QMessageBox.ButtonRole.RejectRole
        )
        message.setDefaultButton(save_btn)
        message.exec()
        clicked = message.clickedButton()
        if clicked is save_btn:
            return "save"
        if clicked is discard_btn:
            return "discard"
        return "cancel"

    def _confirm_unsaved_config_before_workflow(self) -> bool:
        choice = self._unsaved_config_choice("workflow")
        if choice == "proceed":
            return True
        if choice == "save":
            return self._on_save_config()
        if choice == "discard":
            return True
        return False

    def _confirm_unsaved_config_before_registry_switch(self) -> bool:
        choice = self._unsaved_config_choice("registry_switch")
        if choice == "proceed":
            return True
        if choice == "save":
            return self._on_save_config()
        if choice == "discard":
            return True
        return False

    def _confirm_unsaved_config_before_close(self) -> bool:
        """Return True if the window may close (saved, discarded, or clean)."""
        choice = self._unsaved_config_choice("close")
        if choice == "proceed":
            return True
        if choice == "save":
            return bool(self._on_save_config())
        if choice == "discard":
            return True
        return False

    def _confirm_leave_config_tab(self, previous_index: int) -> bool:
        choice = self._unsaved_config_choice("leave_tab")
        if choice == "proceed":
            return True
        if choice == "save":
            if self._on_save_config():
                return True
        elif choice == "discard":
            if _SETTINGS_CONFIG_PAGE_KEYS & getattr(self, "_settings_pages_built", set()):
                self._load_config_to_ui()
            return True

        self._handling_config_tab_leave = True
        try:
            self.tab_widget.setCurrentIndex(previous_index)
        finally:
            self._handling_config_tab_leave = False
        return False

    def _on_tab_changed(self, index: int) -> None:
        if self._handling_config_tab_leave:
            self._last_main_tab_index = index
            return

        previous_index = self._last_main_tab_index
        previous_widget = self.tab_widget.widget(previous_index) if previous_index >= 0 else None
        current_widget = self.tab_widget.widget(index)
        if (
            previous_widget is self._config_tab
            and current_widget is not self._config_tab
            and self._config_tab_has_unsaved_changes()
        ):
            if not self._confirm_leave_config_tab(previous_index):
                self._sync_shell_nav_selection()
                return

        # Commit the new tab index immediately, then defer heavy enter work so Qt
        # can paint the switched tab first (settings / diagnostics enter path).
        self._last_main_tab_index = index
        self._sync_shell_nav_selection()
        self._schedule_main_tab_enter_effects(current_widget)

    def _schedule_main_tab_enter_effects(self, widget: QWidget | None) -> None:
        self._main_tab_enter_generation = int(getattr(self, "_main_tab_enter_generation", 0)) + 1
        generation = self._main_tab_enter_generation
        # Defer only for a fully constructed window with a live Qt event loop.
        # Partial MainWindow.__new__ tests (and headless runs) execute synchronously.
        can_defer = False
        try:
            can_defer = (
                QApplication.instance() is not None
                and self.thread() is not None
            )
        except RuntimeError:
            can_defer = False
        if not can_defer:
            self._apply_main_tab_enter_effects(widget, generation)
            return
        QTimer.singleShot(
            0,
            lambda w=widget, g=generation: self._apply_main_tab_enter_effects(w, g),
        )

    def _apply_main_tab_enter_effects(
        self,
        widget: QWidget | None,
        generation: int,
    ) -> None:
        if generation != getattr(self, "_main_tab_enter_generation", 0):
            return
        if self.tab_widget.widget(self._last_main_tab_index) is not widget:
            return

        if widget is self._config_tab:
            key = self._active_settings_section_key()
            was_built = (
                key is not None
                and key in getattr(self, "_settings_pages_built", set())
            )
            if key is not None:
                self._ensure_settings_page(key)
            self._refresh_api_status()
            nav = getattr(self, "settings_nav", None)
            if (
                nav is not None
                and self._settings_nav_rows.get("workspace") == nav.currentRow()
            ):
                self._activate_workspace_registry_section()
            should_replay = bool(
                getattr(self, "_pending_config_tab_entrance_replay", False)
            )
            self._pending_config_tab_entrance_replay = False
            if should_replay and not was_built and self._is_config_tab_active():
                controller = getattr(self, "_page_transition", None)
                if controller is not None:
                    controller.play(self._config_tab, host=self)
            return

        if widget is getattr(self, "_diagnostics_tab", None):
            self._refresh_diagnostics_context()

    def _on_reload_config(self) -> None:
        self._ensure_settings_pages_for_config()
        self._load_config_to_ui()
        self._refresh_translation_target_choices()
        self._refresh_api_status()
        self._sync_readiness_display()
        # Drop workspace dirty chrome after discard-via-reload (same as save).
        if "save_config_btn" in self.__dict__:
            self._sync_settings_action_bar_enabled(
                task_running=self._task_running
            )
        self._show_settings_status("已重新加载已保存设置。")

    def _on_restore_recommended_config(self) -> None:
        self._ensure_settings_pages_for_config()
        values = BASIC_RECOMMENDED_VALUES
        self.rag_enabled_cb.setChecked(bool(values["rag_enabled"]))
        self.source_index_enabled_cb.setChecked(bool(values["source_index_enabled"]))
        self.sync_source_index_enabled_cb.setChecked(False)
        self.sync_inject_published_brief_cb.setChecked(False)
        self.bootstrap_on_build_cb.setChecked(bool(values["bootstrap_on_build"]))
        self.context_storage_game_cb.setChecked(values["context_storage_location"] == "game")
        backend_combo = getattr(self, "sync_backend_combo", None)
        backend_idx = backend_combo.findData("gemini") if backend_combo is not None else -1
        if backend_combo is not None:
            backend_combo.setCurrentIndex(backend_idx)
        self._set_combo_value(self.sync_model_combo, values["sync_model"])
        litellm_combo = getattr(self, "litellm_model_combo", None)
        if litellm_combo is not None:
            self._set_combo_value(litellm_combo, "")
        self._on_sync_backend_changed(backend_idx)
        self._set_combo_value(self.batch_model_combo, values["batch_model"])
        self._set_combo_value(self.sync_embedding_combo, values["sync_embedding_model"])
        self._set_combo_value(self.batch_embedding_combo, values["batch_embedding_model"])
        self._set_batch_thinking_value(str(values["batch_thinking_level"]))
        self._set_theme_combo_value(str(values["theme"]))
        self._set_theme_preference(str(values["theme"]), persist=False)
        self._set_accent_combo_value(str(values["accent"]))
        self._set_accent_preference(str(values["accent"]), persist=False)
        self._set_backdrop_combo_value(str(values["backdrop"]))
        self._set_backdrop_preference(str(values["backdrop"]), persist=False)
        advanced_defaults = recommended_advanced_settings()
        state = getattr(self, "state", None)
        get_game_root = getattr(state, "get_game_root", None)
        current_game_root = get_game_root() if callable(get_game_root) else None
        if current_game_root:
            advanced_defaults["game_root"] = str(current_game_root)
        self._load_advanced_settings_to_ui(advanced_defaults)
        self._clear_advanced_setting_errors()
        self._models_page()._batch_thinking_user_changed = True
        self._show_settings_status("已恢复推荐值，保存后生效。")

    def _on_manage_api_keys(self):
        env_count, env_source = self.state.get_api_key_status()
        env_key_count = env_count if env_source == "environment" else 0

        dialog = ApiKeyDialog(
            self,
            keys=self.state.load_api_keys(),
            env_key_count=env_key_count,
        )
        if dialog.exec() != ApiKeyDialog.DialogCode.Accepted:
            return

        new_keys = dialog.result_keys()
        try:
            self.state.save_api_keys(new_keys)
        except ValueError as exc:
            message_box_warning(self, "无法更新 API Key", str(exc))
            self._append_log(f"更新 api_keys.json 失败：{exc}")
            return

        self._refresh_api_status()
        self._append_log(f"API Key 已保存（当前数量：{len(new_keys)}）。")

    def _format_game_root_redirect_notice(self, original: Path, effective: Path) -> str:
        if self._mv_project_setup_available():
            return f"已识别 RPG Maker MV，游戏内容目录：{effective}"
        return (
            f"提示：检测到 work 目录，已从 {original} 自动切换到 {effective}。"
        )

    def _show_game_root_redirect_notice(self, original: Path, effective: Path) -> None:
        notice = self._format_game_root_redirect_notice(original, effective)
        self.project_redirect_label.setText(notice)
        self.project_redirect_label.setVisible(True)
        self.statusBar().showMessage(
            notice,
            8000,
        )

    def _clear_game_root_redirect_notice(self) -> None:
        self.project_redirect_label.setText("")
        self.project_redirect_label.setVisible(False)

    def _show_pending_game_root_redirect_notice(self) -> None:
        original = self.state.take_game_root_redirect_from()
        effective = self.state.get_game_root()
        if original is None or effective is None:
            self._clear_game_root_redirect_notice()
            return
        self._show_game_root_redirect_notice(original, effective)

    def _refresh_settings_project_root_display(self) -> None:
        # Never lazy-materialize the project settings page just to update a label.
        page = self._project_page()
        root = None
        state = getattr(self, "state", None)
        get_game_root = getattr(state, "get_game_root", None)
        if callable(get_game_root):
            root = get_game_root()
        if page is not None:
            page.set_game_root_display(root)
            return
        label = self.__dict__.get("settings_project_root_value")
        if label is None:
            return
        if root:
            label.setText(str(root))
            label.setToolTip(str(root))
        else:
            label.setText("（尚未选择项目，请前往「项目列表」切换）")
            label.setToolTip("")

    def _refresh_project_label(self):
        root = self.state.get_game_root()
        path_text = str(root) if root else "（尚未选择项目）"
        if hasattr(self, "global_project_path_edit"):
            self.global_project_path_edit.setText(path_text)
            self.global_project_path_edit.setToolTip(path_text)
        elif hasattr(self, "project_path_edit"):
            self.project_path_edit.setText(path_text)
        if not root:
            self._clear_game_root_redirect_notice()
        self._refresh_settings_project_root_display()

    def _on_doctor_button_clicked(self) -> None:
        """Project-bar CTA: start 环境检查, or cancel doctor/template jobs."""
        if self._is_doctor_active() or self._is_generate_template_active():
            self._on_kill()
            return
        self._on_run_doctor()

    def _on_bootstrap_button_clicked(self) -> None:
        """Project-bar CTA: start 准备工作目录, or cancel while it is running."""
        if self._is_bootstrap_work_active():
            self._on_kill()
            return
        self._on_bootstrap_work()

    def _snapshot_runtime_config_for_job(self, *, persist_corrected_game_root: bool = True):
        """Build a frozen RuntimeConfig for an in-process background job.

        Reloads translator settings under the runtime lock so the snapshot
        matches the current project on disk, then returns an independent copy.
        Returns None if runtime cannot be imported (worker will reload itself).

        Read-only coverage jobs must pass ``persist_corrected_game_root=False``
        so auto-corrected ``game_root`` never rewrites translator_config.json.
        """
        try:
            import translator_runtime as legacy
        except Exception:
            return None
        try:
            with legacy.locked_runtime_state():
                legacy.load_translator_settings(
                    persist_corrected_game_root=persist_corrected_game_root,
                    allow_litellm_import=False,
                )
                return legacy.snapshot_runtime_config()
        except SystemExit:
            # The worker will report the configuration error.
            return None
        except Exception:
            return None

    def _on_run_doctor(self) -> None:
        if (
            self._cli_runner_is_active()
            or self._task_running
            or self._shutdown_requested
            or self._shutdown_confirmation_active
        ):
            return
        if not self._confirm_unsaved_config_before_workflow():
            return
        if not self.state.get_game_root():
            message_box_information(self, DOCTOR_RUN_COPY["select_title"], DOCTOR_RUN_COPY["select_message"])
            return

        self._focus_workbench_main_tab(special_route=_SHELL_ROUTE_PROJECT_PREPARE)
        self._clear_log_view()
        self._focus_workbench_status_tab(_BATCH_STAGE_PREPARE)
        self._show_workbench_log_drawer()
        self._doctor_run_identity = self._readiness_project_identity()
        self._doctor_process_error = ""
        self._doctor_stop_reason = ""
        self._doctor_check_completed = False
        self._last_doctor_report = None
        self._last_doctor_report_game_root = ""
        self._revision_corpus_doctor_report_stale = True
        self._set_doctor_summary(running_summary())
        self._append_log(DOCTOR_RUN_COPY["starting"])
        started = self._start_cli_command(
            CommandKind.DOCTOR,
            self.state.get_batch_script_path(),
            doctor_cli_args(self.state.config_path),
        )
        if started and self._is_doctor_active():
            self._doctor_timeout_timer.start()
        elif not started and self._readiness_doctor_summary.status == "running":
            self._finish_doctor_command(-1)

    def _stop_doctor_command(self, reason: str) -> None:
        """Request a non-blocking stop and give it priority over any queued result."""
        if not self._is_doctor_active() or self._doctor_stop_reason:
            return
        self._doctor_stop_reason = reason
        self._doctor_timeout_timer.stop()
        self.runner.kill()

    def _on_doctor_timeout(self) -> None:
        self._stop_doctor_command("timeout")

    def _finish_doctor_command(self, exit_code: int) -> None:
        """Consume only this invocation's stdout envelope after the process settles."""
        self._doctor_timeout_timer.stop()
        identity, self._doctor_run_identity = self._doctor_run_identity, None
        stdout = self._command_dispatcher().buffer_for(CommandKind.DOCTOR).take_stdout_text()
        self._active_command = ""
        self._set_task_running(False)
        if self._shutdown_requested:
            return
        if identity != self._readiness_project_identity():
            self._set_doctor_summary(stale_summary())
            return

        if self._doctor_stop_reason == "cancelled":
            self._append_log(DOCTOR_RUN_COPY["cancelled"])
            self._set_doctor_summary(cancelled_summary())
            self.statusBar().showMessage(DOCTOR_RUN_COPY["cancelled"], 6000)
            return
        if self._doctor_stop_reason == "timeout":
            self._show_doctor_failure(DOCTOR_RUN_COPY["timeout"], identity)
            return

        try:
            envelope = cli_contract.parse_result_envelope(stdout)
            if envelope["command"] != "doctor":
                raise ValueError("unexpected command")
        except ValueError:
            self._show_doctor_failure(
                self._doctor_process_error or DOCTOR_RUN_COPY["invalid_result"], identity,
            )
            return

        if not envelope["ok"] or exit_code != 0:
            detail = str((envelope.get("error") or {}).get("message") or "")
            self._show_doctor_failure(
                detail or self._doctor_process_error or DOCTOR_RUN_COPY["invalid_result"], identity,
            )
            return

        report = envelope["result"]
        if not report:
            self._show_doctor_failure(DOCTOR_RUN_COPY["invalid_result"], identity)
            return

        self._append_log(DOCTOR_RUN_COPY["finished"])
        self._readiness_doctor_error = ""
        self._readiness_doctor_report = report
        self._readiness_doctor_identity = identity
        self._last_doctor_report = report
        self._last_doctor_report_game_root = self.state.get_game_root() or ""
        self._revision_corpus_doctor_report_stale = False
        api_key_count, api_key_source = self.state.get_api_key_status()
        summary = summarize_doctor_report(
            report, api_key_count=api_key_count, api_key_source=api_key_source,
        )
        workspace_root = self.state.get_workspace_root()
        compare = None
        if workspace_root is not None:
            compare = compare_registry_with_doctor_report(
                workspace_root, game_root=self.state.get_game_root(), report=report,
            )
        if compare is not None:
            self._append_log(compare.log_line)
            summary = DoctorSummary(
                status=summary.status,
                heading=summary.heading,
                message=summary.message,
                facts=[*summary.facts, compare.message],
                findings=summary.findings,
                mode=summary.mode,
                detail_facts=list(summary.detail_facts or []),
            )
        self._doctor_check_completed = True
        status_message = DOCTOR_RUN_COPY["completed"]
        if compare is not None and compare.matched is False:
            status_message = DOCTOR_RUN_COPY["registry_stale"]
        elif compare is not None and compare.matched is None:
            status_message = DOCTOR_RUN_COPY["registry_missing"]
        self.statusBar().showMessage(status_message, 8000)
        self._set_doctor_summary(summary)

    def _show_doctor_failure(self, detail: str, identity: str | None) -> None:
        self._readiness_doctor_identity = identity
        self._readiness_doctor_error = detail
        self._append_log(detail)
        self._set_doctor_summary(DoctorSummary(
            status="blocked",
            heading=DOCTOR_RUN_COPY["failure_heading"],
            message=DOCTOR_RUN_COPY["failure_message"],
            facts=[],
            findings=[],
            mode="",
        ))
        self.statusBar().showMessage(DOCTOR_RUN_COPY["failure_heading"], 6000)

    def _sync_doctor_coverage_buttons(self, running=None) -> None:
        """Enable coverage actions only for a selected, idle project."""
        rescan_btn = getattr(self, "coverage_rescan_btn", None)
        import_btn = getattr(self, "coverage_import_btn", None)
        if rescan_btn is None or import_btn is None:
            return
        if running is None:
            running = self._task_state().running
        game_root = ""
        try:
            game_root = str(self.state.get_game_root() or "")
        except Exception:
            game_root = ""
        import_running = (getattr(self, "_coverage_import_worker", None) is not None
                          or getattr(self, '_coverage_export_worker', None) is not None)
        enabled = bool(game_root) and not bool(running) and not import_running
        rescan_btn.setEnabled(enabled)
        import_btn.setEnabled(enabled)
        export_btn = getattr(self, 'coverage_export_btn', None)
        if export_btn is not None:
            export_btn.setEnabled(enabled)

    def _on_export_coverage_package(self):
        if (getattr(self, '_coverage_export_worker', None) is not None
                or getattr(self, '_coverage_import_worker', None) is not None
                or self._task_running):
            return
        if not self._confirm_unsaved_config_before_workflow():
            return
        output = QFileDialog.getExistingDirectory(self, '选择覆盖材料导出目录')
        if not output:
            return
        config = self._snapshot_runtime_config_for_job(persist_corrected_game_root=False)
        worker = CoverageExportWorker(output, self, config=config)
        worker._rtl_readiness_identity = self._readiness_project_identity()
        worker.completed.connect(self._on_coverage_export_completed)
        self._coverage_export_worker = worker
        self._sync_doctor_coverage_buttons()
        worker.start()

    def _on_coverage_export_completed(self, result):
        worker = self.sender()
        if worker is not getattr(self, '_coverage_export_worker', None):
            return
        self._coverage_export_worker = None
        worker.finished.connect(worker.deleteLater)
        self._sync_doctor_coverage_buttons()
        if getattr(worker, '_rtl_readiness_identity', None) != self._readiness_project_identity():
            return
        if result.get('ok') and result.get('wiki_literal_review_path'):
            self.statusBar().showMessage(COVERAGE_REVIEW_COPY['wiki_literals_exported'].format(
                path=result['wiki_literal_review_path'],
            ), 8000)
        elif result.get('ok'):
            self.statusBar().showMessage(f"覆盖材料已导出：{result['output_dir']}", 8000)
        else:
            message_box_warning(self, '导出覆盖材料失败', result.get('error', ''))

    def _on_doctor_coverage_rescan(self) -> None:
        if getattr(self, "_coverage_import_worker", None) is not None:
            return
        self._on_run_doctor()

    def _on_import_coverage_review(self) -> None:
        """Install one completed review JSON through the shared CLI contract."""
        if getattr(self, "_coverage_import_worker", None) is not None:
            return
        if self._task_running or self._cli_runner_is_active():
            return
        if not self._confirm_unsaved_config_before_workflow():
            return
        game_root = str(self.state.get_game_root() or "")
        if not game_root:
            message_box_information(
                self,
                "请先选择项目",
                "请先选择游戏的 work 目录。",
            )
            return
        try:
            import gemini_translate_batch as batch_mod

            target_path = batch_mod.resolve_coverage_review_path(game_root)
        except Exception:
            target_path = ""
        selected, _filter = QFileDialog.getOpenFileName(
            self,
            COVERAGE_REVIEW_COPY["import_dialog_title"],
            str(Path(game_root)),
            "JSON (*.json);;All Files (*)",
        )
        selected = str(selected or "").strip()
        if not selected:
            return
        target_text = target_path or "(game_root/translation_context/coverage_review.json)"
        if (
            message_box_question(
                self,
                COVERAGE_REVIEW_COPY["import_confirm_title"],
                COVERAGE_REVIEW_COPY["import_confirm_body"].format(target=target_text),
                yes_text="导入",
                no_text="取消",
                default="yes",
            )
            != "yes"
        ):
            return
        self._coverage_import_game_root = game_root
        self._append_log(f"=== 正在导入覆盖核对：{selected} ===\n")
        self.statusBar().showMessage(COVERAGE_REVIEW_COPY["import_running"], 0)
        self._sync_doctor_coverage_buttons(running=True)
        worker = CoverageReviewImportWorker(selected, parent=self,
            config=self._snapshot_runtime_config_for_job(persist_corrected_game_root=False))
        worker.completed.connect(self._on_coverage_review_import_completed)
        self._coverage_import_worker = worker
        worker.start()

    def _on_coverage_review_import_completed(self, result: object) -> None:
        worker = self.sender()
        if worker is not self._coverage_import_worker:
            return
        self._coverage_import_worker = None
        delete_later = getattr(worker, "deleteLater", None)
        if callable(delete_later):
            delete_later()
        self.statusBar().clearMessage()
        self._sync_doctor_coverage_buttons()
        if self._shutdown_requested:
            return
        current_root = str(self.state.get_game_root() or "")
        if current_root != str(getattr(self, "_coverage_import_game_root", "") or ""):
            message_box_warning(
                self,
                COVERAGE_REVIEW_COPY["import_failed_title"],
                COVERAGE_REVIEW_COPY["project_changed"],
            )
            return
        if not bool(getattr(result, "ok", False)):
            user_message = getattr(result, "user_message", None)
            detail = user_message() if callable(user_message) else str(result)
            self._append_log(f"{detail}\n")
            message_box_warning(
                self,
                COVERAGE_REVIEW_COPY["import_failed_title"],
                detail,
            )
            return
        payload = dict(getattr(result, "payload", None) or {})
        self._append_log(
            "覆盖核对已导入："
            f"{payload.get('review_path') or ''} "
            f"({payload.get('review_status') or ''})\n"
        )
        message_box_information(
            self,
            COVERAGE_REVIEW_COPY["import_done_title"],
            COVERAGE_REVIEW_COPY["import_done_body"].format(
                path=payload.get("review_path") or "",
                review_status=payload.get("review_status") or "",
                review_policy=payload.get("review_policy") or "",
                unresolved_findings=int(payload.get("unresolved_findings") or 0),
            ),
        )
        self._on_run_doctor()

    def _on_bootstrap_work(self):
        if self._mv_project_setup_available():
            self._on_mv_project_setup()
            return
        if not self._confirm_unsaved_config_before_workflow():
            return
        if not self._engine_allows_renpy_prepare():
            from gui_qt.user_copy import MV_PROJECT_COPY
            message_box_information(self, '准备流程不可用', MV_PROJECT_COPY['prepare_unsupported'])
            return
        if not self.state.get_game_root():
            message_box_information(
                self,
                "请先选择项目",
                "请先选择游戏目录（项目根目录或 work 目录均可）。\n"
                "准备工作目录会在存在 original/game 时，把内容复制到 work/game。",
            )
            return

        # Global bar can launch from Settings/Diagnostics; show status on Workbench.
        self._focus_workbench_main_tab(special_route=_SHELL_ROUTE_PROJECT_PREPARE)
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._workflow_progress = create_workflow_progress_state("work_bootstrap")
        self._workflow_progress_base_facts = []
        # 项目与环境只有环境检查页；准备进度折叠进同一项目状态摘要。
        self._focus_workbench_status_tab(_BATCH_STAGE_PREPARE)
        doctor_summary = work_bootstrap_to_doctor_summary(running_work_bootstrap_summary())
        self._set_doctor_summary(doctor_summary)
        self._set_workflow_summary(
            "running",
            doctor_summary.heading,
            doctor_summary.message,
            doctor_summary.facts,
        )
        self._apply_workflow_progress_ui()
        self._append_log("=== 正在运行：gemini_translate_batch.py bootstrap-work ===\n")
        self._start_cli_command(
            CommandKind.BOOTSTRAP_WORK,
            self.state.get_batch_script_path(),
            ["bootstrap-work"],
        )

    def _on_mv_project_setup(self):
        """Save explicit MV material choices, then run the shared offline doctor."""
        if self._task_running or not self._confirm_unsaved_config_before_workflow():
            return
        from gui_qt.dialogs.mv_project_setup_dialog import MvProjectSetupDialog
        identity = self._readiness_project_identity()
        dialog = MvProjectSetupDialog(self, config=self.state.load_translator_config(),
            config_file=self.state.config_path, target_root=str(self.state.get_game_root() or ''))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.result_config()
        if config is None:
            return
        if identity != self._readiness_project_identity():
            message_box_warning(self, '项目设置已变化', '请重新打开 MV 项目准备，核对当前目录后再保存。')
            return
        try:
            self.state.save_translator_config(config)
        except ValueError as exc:
            message_box_warning(self, '无法保存项目设置', str(exc))
            return
        if self._switch_game_root(config['game_root']):
            self._on_run_doctor()

    def _on_generate_template(self):
        if not self._confirm_unsaved_config_before_workflow():
            return
        if not self._engine_allows_renpy_prepare():
            from gui_qt.user_copy import MV_PROJECT_COPY
            message_box_information(self, '准备流程不可用', MV_PROJECT_COPY['prepare_unsupported'])
            return
        if not self.state.get_game_root():
            message_box_information(
                self,
                "请先选择项目",
                "请先选择游戏的 work 目录。",
            )
            return

        # Status + cancel live on 项目与环境 (doctor summary surface).
        self._focus_workbench_main_tab(special_route=_SHELL_ROUTE_PROJECT_PREPARE)
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._focus_workbench_status_tab(_BATCH_STAGE_PREPARE)
        running_summary = running_template_generation_summary()
        doctor_summary = template_generation_to_doctor_summary(running_summary)
        self._set_doctor_summary(doctor_summary)
        self._set_workflow_summary(
            "running",
            running_summary.heading,
            running_summary.message,
            running_summary.facts,
        )
        self._append_log("=== 正在运行：gemini_translate_batch.py generate-template ===\n")
        self._start_cli_command(
            CommandKind.GENERATE_TEMPLATE,
            self.state.get_batch_script_path(),
            ["generate-template"],
        )

    def _game_root_str_for_flags(self) -> str | None:
        """Resolve current game_root for project-scoped context flags (defensive)."""
        state = getattr(self, "state", None)
        get_game_root = getattr(state, "get_game_root", None)
        game_root = get_game_root() if callable(get_game_root) else None
        return str(game_root) if game_root else None

    def _saved_batch_context_flags(self) -> dict[str, bool]:
        return read_batch_context_flags(
            self.state.load_translator_config(),
            game_root=self._game_root_str_for_flags(),
        )

    def _context_library_flags_for_render(self, base_dir: str) -> dict[str, bool]:
        """Prefer the last saved/applied flags; otherwise resolve like the worker."""
        cached = getattr(self, "_context_library_flags_cache", None)
        if cached is not None and cached[0] == base_dir:
            return dict(cached[1])
        return self._context_library_live_flags(base_dir)

    def _saved_project_analysis_flags(
        self,
        *,
        context_flags: dict[str, bool] | None = None,
    ) -> dict[str, bool]:
        flags = context_flags
        if flags is None:
            flags = read_batch_context_flags(
                self.state.load_translator_config(),
                game_root=self._game_root_str_for_flags(),
            )
        return {
            "enabled": bool(flags.get("project_analysis_enabled")),
            "inject_enabled": bool(flags.get("project_analysis_inject_enabled")),
        }
    def _submit_max_cost_from_config(self) -> float | None:
        load_config = getattr(self.state, "load_translator_config", None)
        if not callable(load_config):
            return None
        return resolve_submit_max_cost(load_config())

    def _bootstrap_task_ready(self, spec) -> bool:
        if not spec.is_bootstrap:
            return True
        flags = self._context_library_flags_for_render(
            self._game_root_str_for_flags() or ""
        )
        if spec.bootstrap_kind == "rag":
            return flags["rag_enabled"]
        if spec.bootstrap_kind == "source_index":
            return flags["source_index_enabled"]
        return True

    def _start_bootstrap_task(self, kind: str, *, retry_token: str = "") -> bool:
        if self._task_running:
            return False
        # FakeRunner stubs in unit tests may omit is_running(); treat as idle then.
        runner = getattr(self, "runner", None)
        is_running = getattr(runner, "is_running", None) if runner is not None else None
        if callable(is_running) and bool(is_running()):
            return False
        if not self._confirm_unsaved_config_before_workflow():
            return False
        if not self.state.get_game_root():
            message_box_information(self, "请先选择项目", "请先选择游戏的 work 目录。")
            return False

        from engine_adapters.project_config import engine_supports_operation

        op = "bootstrap-rag" if kind == "rag" else "bootstrap-source-index"
        if not engine_supports_operation(self._active_project_engine(), op):
            message_box_information(
                self, "当前引擎暂不支持", CONTEXT_LIBRARY_COPY["engine_unsupported"]
            )
            return False

        flags = self._saved_batch_context_flags()
        if kind == "rag":
            if not flags["rag_enabled"]:
                message_box_information(
                    self,
                    "记忆库未启用",
                    bootstrap_disabled_message("rag"),
                )
                return False
            command = CommandKind.BOOTSTRAP_RAG
            args = ["bootstrap-rag", "--skip-prepare"]
            log_heading = "gemini_translate_batch.py bootstrap-rag --skip-prepare"
            running_summary = running_bootstrap_summary("rag")
        else:
            if not flags["source_index_enabled"]:
                message_box_information(
                    self,
                    "原文索引未启用",
                    bootstrap_disabled_message("source_index"),
                )
                return False
            command = CommandKind.BOOTSTRAP_SOURCE_INDEX
            args = ["bootstrap-source-index", "--skip-prepare"]
            log_heading = "gemini_translate_batch.py bootstrap-source-index --skip-prepare"
            running_summary = running_bootstrap_summary("source_index")

        if retry_token:
            retry_flag = "--retry-unknown-rag" if kind == "rag" else "--retry-unknown-source-index"
            args.extend([retry_flag, retry_token])
            log_heading += f" {retry_flag}"
        if flags.get('mv_batch_context'):
            args.extend(['--strategy', 'gemini_batch'])
            log_heading += ' --strategy gemini_batch'
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._progress_stopping = False
        self._workflow_progress_run_id = ""
        progress = create_bootstrap_progress_state(kind)
        self._bootstrap_progress = progress
        self._bootstrap_progress_tracker = (
            create_bootstrap_progress_tracker()
            if kind == "source_index"
            else None
        )
        self._workflow_progress = (
            create_workflow_progress_state("rag_bootstrap")
            if kind == "rag"
            else None
        )
        self._workflow_progress_base_facts = list(running_summary.facts)
        if kind == "source_index" and hasattr(self, "_bootstrap_progress_eta_timer"):
            self._bootstrap_progress_eta_timer.start()
        elif hasattr(self, "_bootstrap_progress_eta_timer"):
            self._bootstrap_progress_eta_timer.stop()
        self._focus_workbench_status_tab(_BATCH_STAGE_EXECUTE)
        self._set_workflow_from_bootstrap_summary(running_summary)
        self._append_log(f"=== 正在运行：{log_heading} ===\n")
        self._apply_bootstrap_progress_ui()
        started = self._start_cli_command(
            command,
            self.state.get_batch_script_path(),
            args,
        )
        if not started and self._bootstrap_progress is progress and not self._task_running:
            summarize = (
                summarize_rag_bootstrap_output if kind == "rag"
                else summarize_source_index_bootstrap_output
            )
            self._set_workflow_from_bootstrap_summary(summarize("", 1))
        return started

    def _on_start_translation(self):
        spec = work_mode_spec(self._current_work_mode())
        if self._active_project_engine() == 'sugarcube':
            if spec.mode == WorkMode.BATCH_TRANSLATION:
                self._start_sugarcube_batch_preflight()
                return
            if spec.mode in {WorkMode.KEYWORD_EXTRACTION, WorkMode.SYNC_KEYWORD_EXTRACTION}:
                self._start_sugarcube_keyword_screen()
                return
        if not self._engine_allows_work_mode(spec.mode):
            message_box_information(self, '执行方式不可用', self._engine_work_mode_hint(spec.mode))
            return
        if not spec.implemented:
            message_box_information(self, "功能开发中", spec.not_implemented_message)
            return
        if spec.is_bootstrap:
            self._start_bootstrap_task(spec.bootstrap_kind)
            return
        if spec.mode == WorkMode.PROJECT_ANALYSIS:
            page = getattr(self, "context_library_page", None)
            action = getattr(
                page,
                "_project_analysis_primary_action",
                "project_analysis_build_structure",
            )
            self._on_context_library_action(str(action))
            return
        if self._should_generate_template_only():
            self._on_generate_template()
            return
        if not self.state.get_game_root():
            message_box_information(
                self,
                "请先选择项目",
                "请先选择游戏的 work 目录。",
            )
            return
        if not self._translation_target_is_runnable():
            profile_id = str(
                (getattr(self, "_translation_target", {}) or {}).get("profile_id") or ""
            )
            model = (
                getattr(self, "_translation_profile_models", {}) or {}
            ).get(profile_id, profile_id)
            message_box_information(
                self,
                "执行方式不可用",
                f"当前主模型（{model}）不支持当前执行方式；"
                "请在「模型与执行方式」中选择该模型支持的执行方式。",
            )
            return
        if self._translation_requires_doctor_check(spec.mode) and not self._doctor_allows_translate_action():
            if not self._doctor_check_completed:
                detail = "批量翻译与同步翻译需要先完成环境检查，确认项目状态后再开始。"
            else:
                detail = (
                    "当前环境检查未通过或仍有阻塞项，无法开始翻译。"
                    "请查看环境检查摘要，处理问题后重新运行检查。"
                )
            message_box_information(self, "请先运行环境检查", detail)
            return

        if not self._confirm_unsaved_config_before_workflow():
            return

        if self._litellm_install_blocks_mode(spec.mode):
            message_box_information(
                self,
                "LiteLLM 正在安装",
                "请等待 LiteLLM 后台安装完成后再启动同步任务。其他功能仍可继续使用。",
            )
            return

        if spec.mode in self._sync_work_modes_requiring_api_key():
            sync_backend = self._saved_sync_backend()
            if sync_backend == "litellm":
                if importlib.util.find_spec("litellm") is None:
                    message_box_information(
                        self,
                        "尚未安装 LiteLLM",
                        "当前同步后端是 LiteLLM。请先运行：\n"
                        "pip install -r requirements-litellm.txt\n\n"
                        "供应商密钥可在设置 · LiteLLM 中保存，也可使用环境变量。",
                    )
                    return
            else:
                api_key_count, _ = self.state.get_api_key_status()
                if api_key_count == 0:
                    message_box_information(
                        self,
                        "请先配置 API Key",
                        "Gemini 同步模式需要 API 密钥；请在设置页管理 API Key 或设置环境变量。",
                    )
                    return

        execution = _RESOLVED_STAGE_EXECUTION_BY_WORK_MODE.get(spec.mode)
        strategy = (
            execution.value
            if execution is not None
            else (
                "sync"
                if spec.mode == WorkMode.SYNC_TRANSLATION
                else "gemini_batch"
            )
        )
        profile_id = self._selected_translation_profile_id()
        args = ["translate-preflight", "--strategy", strategy]
        if profile_id:
            args.extend(["--profile", profile_id])
        args.extend(["--output", "json", "--non-interactive"])
        self._invalidate_task_readiness()
        self._pending_translation_start = {
            "mode": spec.mode,
            "strategy": strategy,
            "profile_id": profile_id,
            "readiness_identity": self._readiness_task_identity(),
        }
        self._readiness_preflight_identity = self._readiness_task_identity()
        self._readiness_preflight_status = "running"
        self._readiness_preflight_payload = None
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._append_log(
            "=== 正在生成启动前预检摘要（不调用 Provider） ===\n"
        )
        started = self._start_cli_command(
            CommandKind.TRANSLATE_PREFLIGHT,
            self.state.get_batch_script_path(),
            args,
        )
        if not started:
            self._readiness_preflight_status = "failed"
            self._sync_readiness_display()
            self._pending_translation_start = None
            message_box_information(
                self,
                TRANSLATION_PREFLIGHT_COPY["start_failed_title"],
                TRANSLATION_PREFLIGHT_COPY["start_failed_message"],
            )

    def _on_keywords_page_action(self, action_id: str) -> None:
        if action_id == "sugarcube_codex_keywords":
            self._start_sugarcube_keyword_screen(codex_only=True)
            return
        if action_id == "review_saved_keywords":
            self._on_review_saved_keywords()
            return
        self._on_task_page_gate_action(action_id)

    def _choose_keyword_review_manifest(self) -> str:
        """Ask for a saved keyword manifest.json to review read-only (#736)."""
        default_dir = self._keyword_candidate_default_dir()
        latest_path, _latest = self._latest_keyword_extraction_manifest()
        if latest_path:
            default_dir = str(Path(latest_path).parent)
        picked, _filter = QFileDialog.getOpenFileName(
            self,
            KEYWORD_CANDIDATE_COPY["review_dialog_title"],
            default_dir,
            KEYWORD_CANDIDATE_COPY["review_dialog_filter"],
        )
        return str(picked or "").strip()

    def _on_review_saved_keywords(
        self,
        manifest_path: str = "",
        *,
        output_dir: str = "",
    ) -> bool:
        """Launch read-only ``review-keywords --output json`` for a saved manifest (#736)."""
        ready, reason = self._keyword_review_saved_state()
        if not ready:
            message_box_information(
                self,
                KEYWORD_CANDIDATE_COPY["review_unavailable_title"],
                reason,
            )
            return False
        target = str(manifest_path or "").strip() or self._choose_keyword_review_manifest()
        if not target:
            return False
        args = ["review-keywords", target, "--output", "json", "--non-interactive"]
        if str(output_dir or "").strip():
            args.extend(["--output-dir", str(output_dir).strip()])
        self._pending_keyword_review_identity = self._readiness_task_identity()
        started = bool(
            self._start_cli_command(
                CommandKind.REVIEW_KEYWORDS,
                self.state.get_batch_script_path(),
                args,
            )
        )
        if not started:
            self._pending_keyword_review_identity = None
            return False
        page = getattr(self, "keywords_page", None)
        if page is not None:
            page.set_workflow_status(
                "running",
                KEYWORD_CANDIDATE_COPY["review_running_heading"],
                KEYWORD_CANDIDATE_COPY["review_running_message"],
                [f"任务记录：{target}"],
            )
            page.set_project_ready(True)
        return True

    def _finish_review_keywords_command(self, exit_code: int, _buf: object = None) -> None:
        requested_identity = getattr(self, "_pending_keyword_review_identity", None)
        self._pending_keyword_review_identity = None
        self._active_command = ""
        self._set_task_running(False)
        if requested_identity is not None and requested_identity != self._readiness_task_identity():
            return
        buf = self._command_dispatcher().buffer_for(CommandKind.REVIEW_KEYWORDS)
        raw_stdout = buf.stdout_text()
        raw_lines = buf.lines_text()
        envelope = None
        try:
            envelope = cli_contract.parse_result_envelope(raw_stdout)
        except ValueError:
            envelope = None
        update = summarize_keyword_review_envelope(
            envelope,
            exit_code=exit_code,
            raw_output=raw_lines or raw_stdout,
        )
        page = getattr(self, "keywords_page", None)
        if page is not None:
            page.set_workflow_status(
                update.status,
                update.heading,
                update.message,
                update.facts,
            )
            page.set_project_ready(True)
        self._set_workflow_update(update)
        self._refresh_diagnostics_context()
        self.statusBar().showMessage(update.heading, 8000)

    def _start_sugarcube_keyword_screen(self, *, codex_only: bool = False):
        ready, reason = self._keyword_candidate_open_state()
        if not ready:
            message_box_information(self, KEYWORD_CANDIDATE_COPY['unavailable_title'], reason)
            return
        args = ['sugarcube-keywords']
        if codex_only:
            args.append('--codex-only')
        args.extend(['--output', 'json', '--non-interactive'])
        self._start_cli_command(
            CommandKind.SUGARCUBE_KEYWORDS,
            self.state.get_batch_script_path(),
            args,
        )

    def _finish_sugarcube_keyword_screen(self):
        copy = KEYWORD_CANDIDATE_COPY
        output = self._command_dispatcher().buffer_for(
            CommandKind.SUGARCUBE_KEYWORDS
        ).stdout_text()
        try:
            envelope = cli_contract.parse_result_envelope(output) or {}
        except ValueError:
            envelope = {}
        self._active_command = ''
        self._set_task_running(False)
        result = envelope.get('result') or {}
        is_codex = result.get('mode') == 'codex'
        count = int(result.get('candidate_count') or 0)
        path = str(result.get('candidates_jsonl') or '')
        if envelope.get('ok') and path and count:
            self._remember_keyword_merge_candidates(path)
            self._keyword_candidate_selection = self._load_keyword_candidate_selection(path, source='extraction')
            self._sync_keywords_page_controls()
            self._update_keyword_merge_btn_enabled()
            template = copy['sugarcube_codex_done'] if is_codex else copy['sugarcube_done']
            message = template.format(count=count)
        elif envelope.get('ok'):
            message = copy['sugarcube_codex_empty'] if is_codex else copy['sugarcube_empty']
        else:
            message = (envelope.get('error') or {}).get('message') or copy['sugarcube_failed']
        title = copy['sugarcube_codex_start'] if is_codex else copy['sugarcube_start']
        message_box_information(self, title, message)

    def _select_sugarcube_batch_profile(self) -> str | None:
        from providers.model_routing_reader import profile_strategy_choices

        copy = SUGARCUBE_BATCH_COPY
        try:
            config = self.state.load_translator_config()
            if 'model_routing' not in config:
                return ''
            entries = [row for row in profile_strategy_choices(config)['profiles']
                       if 'gemini_batch' in row['strategies']]
        except (OSError, ValueError, TypeError) as exc:
            message_box_warning(self, copy['profile_title'], str(exc))
            return None
        if not entries:
            message_box_information(self, copy['profile_title'], copy['profile_unavailable'])
            return None
        choices = {copy['profile_configured']: ''}
        choices.update({f"{row['label']} · {row['model']} [{row['id']}]": row['id'] for row in entries})
        preferred = self._selected_translation_profile_id()
        current = next((index for index, profile in enumerate(choices.values()) if profile == preferred), 0)
        label, chosen = input_dialog_item(self, copy['profile_title'], copy['profile_label'],
                                            list(choices), current, editable=False)
        return choices[label] if chosen else None

    def _start_sugarcube_batch_preflight(self):
        """Show a read-only estimate without creating a translation workflow."""
        if self._active_project_engine() != "sugarcube" or self._task_running:
            return
        profile = self._select_sugarcube_batch_profile()
        if profile is None:
            return
        args = ["translate-preflight", "--strategy", "gemini_batch"]
        if profile:
            args.extend(['--profile', profile])
        self._pending_translation_start = {
            "offline_batch": True, "readiness_identity": self._readiness_task_identity(),
        }
        if not self._start_cli_command(
            CommandKind.TRANSLATE_PREFLIGHT,
            self.state.get_batch_script_path(),
            [*args, "--output", "json", "--non-interactive"],
        ):
            self._pending_translation_start = None

    def _start_sugarcube_batch_operation(self):
        from engine_adapters.project_config import (
            SUGARCUBE_BATCH_MANIFEST_KIND, engine_supports_operation, sugarcube_batch_manifest_path,
        )

        engine = self._active_project_engine()
        if engine != "sugarcube" or self._task_running:
            return
        copy = SUGARCUBE_BATCH_COPY
        choices = {label: (command, flags) for label, command, flags in copy["actions"]}
        label, chosen = input_dialog_item(self, copy["title"], copy["action"], list(choices), editable=False)
        if not chosen:
            return
        command, flags = choices[label]
        identity = self._readiness_task_identity()
        if self._sugarcube_batch_identity != identity:
            self._sugarcube_batch_manifest = ""
        self._sugarcube_batch_identity = identity
        if command == "sugarcube-batch-build":
            target, accepted = input_dialog_text(self, copy["title"], copy["create_directory"])
            if not accepted or not target.strip():
                return
            profile = self._select_sugarcube_batch_profile()
            if profile is None:
                return
            args = [command, "--output-dir", target.strip()]
            if profile:
                args.extend(['--profile', profile])
        else:
            target, _ = QFileDialog.getOpenFileName(
                self, copy["manifest"], self._sugarcube_batch_manifest, "manifest.json (manifest.json)",
            )
            if not target:
                return
            path = sugarcube_batch_manifest_path(target)
            if path is None or not engine_supports_operation(engine, command, manifest_kind=SUGARCUBE_BATCH_MANIFEST_KIND):
                message_box_information(self, copy["title"], copy["invalid_manifest"])
                return
            self._sugarcube_batch_manifest = str(path)
            args = [command, str(path), *flags]
        part = 0
        if command in {"submit", "recover-submit", "download"} or (command == "status" and not flags):
            part, chosen = input_dialog_int(self, copy["title"], copy["part"], 1, 1, 2147483647)
            if not chosen:
                return
            args.extend(["--part", str(part)])
        question = {
            "submit": copy["confirm_submit"].format(part=part), "apply": copy["confirm_apply"],
            "sugarcube-batch-sync": copy["confirm_sync_unknown" if flags else "confirm_sync"],
        }.get(command)
        if command == "sugarcube-batch-collect" and flags:
            question = copy["confirm_collect_skips"]
        if question:
            if message_box_question(self, copy["title"], question, yes_text=label, no_text="取消", default="no") != "yes":
                return
        if command == "submit" and (limit := self._submit_max_cost_from_config()) is not None:
            args.extend(["--max-cost", str(limit)])
        self._start_cli_command(
            CommandKind.SUGARCUBE_BATCH,
            self.state.get_batch_script_path(),
            [*args, "--output", "json", "--non-interactive"],
        )

    def _finish_sugarcube_batch_operation(self):
        copy = SUGARCUBE_BATCH_COPY
        output = self._command_dispatcher().buffer_for(
            CommandKind.SUGARCUBE_BATCH
        ).stdout_text()
        try:
            envelope = cli_contract.parse_result_envelope(output) or {}
        except ValueError:
            envelope = {}
        result = envelope.get("result") or {}
        lines = []
        if "valid_items" in result:
            lines.append(copy["coverage"].format(**result))
            if result.get("retry_manifest_path"):
                self._sugarcube_batch_manifest = result["retry_manifest_path"]
                lines.append(copy["retry_created"].format(**result))
            if result.get("sync_run_id"):
                lines.append(copy["sync_run"].format(**result))
            if result.get("sync_unknown_items"):
                lines.append(copy["sync_unknown"].format(count=result["sync_unknown_items"]))
            elif result.get("unresolved_items") and "collection_complete" in result and not result.get("sync_in_progress"):
                lines.append(copy["collection_complete" if result["collection_complete"] else "collection_pending"])
            groups = [("", result["parts"])]
            groups.extend((copy["retry_group"].format(**retry), retry["parts"])
                          for retry in result.get("retry_packages", ())
                          if retry["manifest_path"] != result.get("manifest_path"))
            for heading, parts in groups:
                if heading:
                    lines.append(heading)
                for part in parts:
                    line = copy["part_status"].format(**part)
                    if part.get("recovery_required"):
                        line += copy["part_recover"]
                    elif part.get("upload_saved") and not part.get("job_name") and not part.get("collected"):
                        line += copy["part_resume"]
                    if part.get("accepted_items") is not None:
                        line += copy["part_results"].format(**part)
                    lines.append(line)
        elif "check" in result:
            gate = result["check"].get("writeback_gate") or {}
            lines.append(copy["gate_allow"] if gate.get("decision") == "allow" else copy["gate_deny"])
            if gate.get("reason"):
                lines.append(gate["reason"])
            if result.get("preview_html"):
                lines.append(copy["preview"].format(path=result["preview_html"]))
        elif result.get("applied_files"):
            lines.extend(copy["output"].format(path=path) for path in result["applied_files"])
        elif result.get("part_count") is not None and result.get("manifest_path"):
            self._sugarcube_batch_manifest = result["manifest_path"]
            lines.append(copy["created"].format(**result))
        self._active_command = ""
        self._set_task_running(False)
        message = "\n".join(lines) or (envelope.get("error") or {}).get("message") or copy["failure"]
        preview = result.get('preview_html')
        digest = (result.get('binding') or {}).get('preview_sha256')
        if envelope.get('ok') and envelope.get('command') == 'check' and result.get('check') and preview and digest:
            if message_box_question(self, copy['title'], message, yes_text=copy['open_preview'],
                                    no_text='关闭', default='no') == 'yes':
                self._open_sugarcube_batch_preview(preview, digest)
        else:
            message_box_information(self, copy['title'], message)

    def _open_sugarcube_batch_preview(self, filename: str, digest: str) -> None:
        from foundation.atomic_io import file_sha256

        path = Path(filename)
        try:
            if (path.is_absolute() and path.suffix.casefold() == '.html' and path.is_file()
                    and file_sha256(path) == digest):
                if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                    return
        except OSError:
            pass
        message_box_warning(self, SUGARCUBE_BATCH_COPY['title'], SUGARCUBE_BATCH_COPY['preview_unavailable'])

    def _start_translation_workflow_now(self, *, expected_identity: tuple | None = None) -> None:
        """Create and run the pending translation workflow after preflight."""
        pending = self._pending_translation_start
        if expected_identity is not None and (
            not isinstance(pending, Mapping)
            or pending.get("readiness_identity") != expected_identity
        ):
            return
        self._pending_translation_start = None
        self._durable_status_run_id = ""
        if not isinstance(pending, Mapping):
            return
        if pending.get("readiness_identity") is not None and pending["readiness_identity"] != self._readiness_task_identity():
            self._sync_readiness_display()
            return
        try:
            spec = work_mode_spec(pending.get("mode"))
        except (KeyError, ValueError):
            return
        profile_id = str(pending.get("profile_id") or "")
        if spec.mode == WorkMode.SYNC_TRANSLATION:
            workflow = SyncTranslationWorkflow.start_new(
                profile_id=profile_id,
                allow_segmented_run=bool(pending.get("allow_segmented_run", False)),
            )
        else:
            workflow = create_workflow(
                spec.mode,
                submit_max_cost=self._submit_max_cost_from_config(),
                profile_id=profile_id,
            )
        if workflow is None:
            message_box_information(self, "无法开始任务", spec.not_implemented_message)
            return

        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._clear_completed_manifest_snapshot()
        self._writeback_manifest_path = ""
        if spec.mode == WorkMode.SYNC_TRANSLATION:
            self.sync_translation_page.clear_preview()
        if spec.supports_translation_writeback:
            self._set_writeback_summary(stale_writeback_summary())
        else:
            self._set_writeback_summary(idle_writeback_summary_for_work_mode(spec.mode))
        self._begin_translation_workflow(
            workflow,
            log_heading=f"正在运行：{spec.label}",
            status_tab=_BATCH_STAGE_EXECUTE,
        )

    def _format_translation_preflight_facts(self, payload: Mapping[str, object]) -> str:
        copy = TRANSLATION_PREFLIGHT_COPY
        profile = payload.get("profile")
        profile = dict(profile) if isinstance(profile, Mapping) else {}
        project = payload.get("project")
        project = dict(project) if isinstance(project, Mapping) else {}
        counts = payload.get("counts")
        counts = dict(counts) if isinstance(counts, Mapping) else {}
        policy = payload.get("chunk_policy")
        policy = dict(policy) if isinstance(policy, Mapping) else {}
        sources = payload.get("context_sources")
        sources = dict(sources) if isinstance(sources, Mapping) else {}
        local = sources.get("local_context")
        local = dict(local) if isinstance(local, Mapping) else {}
        context_bits = [
            f"{copy['context_labels']['rag']}："
            f"{copy['context_on'] if sources.get('rag') else copy['context_off']}",
            f"{copy['context_labels']['source_index']}："
            f"{copy['context_on'] if sources.get('source_index') else copy['context_off']}",
            f"{copy['context_labels']['story_memory']}："
            f"{copy['context_on'] if sources.get('story_memory') else copy['context_off']}",
            f"{copy['context_labels']['project_analysis_brief']}："
            f"{copy['context_on'] if sources.get('project_analysis_brief') else copy['context_off']}",
            f"{copy['context_labels']['local_context']}："
            f"{copy['context_local_window'].format(before=local.get('before', 0), after=local.get('after', 0))}",
        ]
        if sources.get("macro_setting_file"):
            context_bits.append(
                f"{copy['context_labels']['macro_setting']}："
                f"{sources.get('macro_setting_file')}"
            )
        risk_lines = []
        severity_labels = copy.get("severity_labels") or {}
        for risk in payload.get("risks") or ():
            if not isinstance(risk, Mapping):
                continue
            severity = str(risk.get("severity") or "")
            risk_lines.append(
                copy["risk_line"].format(
                    severity=severity_labels.get(severity, severity),
                    code=str(risk.get("code") or ""),
                    message=str(risk.get("message") or ""),
                )
            )
        strategy = str(payload.get("strategy") or "")
        summary = preflight_display.format_preflight_summary_fields(payload)
        run_budget = payload.get("run_budget")
        budget_line = ""
        if isinstance(run_budget, Mapping) and {
            "initial_requests", "max_total_attempts_per_run", "retry_headroom", "max_elapsed_seconds",
        } <= run_budget.keys():
            budget_line = copy["run_budget"].format_map(run_budget)
            if "max_in_flight" in run_budget:
                budget_line += copy["run_concurrency"].format_map(run_budget)
            if any(
                key in run_budget
                for key in ("defaults", "override_sources", "frozen", "attempt_timeout_seconds", "time_estimate", "run_kind")
            ):
                from execution.sync_run_budget import format_run_budget_detail_lines

                detail_lines = format_run_budget_detail_lines(run_budget)
                if detail_lines:
                    budget_line += "\n".join(detail_lines) + "\n"
        glossary = payload.get("glossary")
        if isinstance(glossary, Mapping) and {
            "matched", "included", "estimated_units", "budget_per_request", "truncated_by_budget",
            "truncated_by_input", "cross_passage_rows_evicted",
        } <= glossary.keys():
            budget_line += copy["glossary_budget"].format_map(glossary)
            terms = glossary.get("omitted_terms")
            if isinstance(terms, list) and terms:
                budget_line += copy["glossary_omitted"].format(terms="、".join(map(str, terms[:8])))
        macro = payload.get("macro_setting")
        if isinstance(macro, Mapping) and {
            "status", "required_units_per_request", "budget_per_request", "included_requests", "estimated_units",
        } <= macro.keys():
            budget_line += copy["macro_budget"].format_map({
                **macro,
                "status": copy["macro_statuses"].get(str(macro["status"]), macro["status"]),
            })
        priority = payload.get("priority_context")
        if isinstance(priority, Mapping) and {
            "estimated_units", "cross_passage_rows_evicted", "same_passage_rows_evicted",
        } <= priority.keys():
            budget_line += copy["priority_context_budget"].format_map(priority)
        offline = payload.get("offline_batch")
        if isinstance(offline, Mapping) and {"request_count", "part_count", "jsonl_bytes"} <= offline.keys():
            budget_line += copy["offline_batch"].format_map(offline)
            for part in offline.get("parts") or ():
                if isinstance(part, Mapping) and {
                    "file", "request_count", "jsonl_bytes", "estimated_enqueued_tokens",
                } <= part.keys():
                    budget_line += copy["offline_batch_part"].format_map(part)
        if payload.get("mv_event_reuse"):
            from gui_qt.user_copy import mv_reuse_label
            budget_line += "\n" + mv_reuse_label(payload["mv_event_reuse"])
        return copy["body"].format(
            model=profile.get("model") or "(unknown)",
            profile=profile.get("id") or "",
            strategy=copy["strategy_labels"].get(strategy, strategy),
            root=project.get("root") or "",
            files=counts.get("files_with_pending", 0),
            items=counts.get("pending_items", 0),
            chunks=counts.get("chunks", 0),
            max_items=policy.get("max_items", 0),
            max_chars=policy.get("max_chars", 0),
            run_budget=budget_line,
            contexts="；".join(context_bits),
            cost=summary["cost"],
            coverage=summary["coverage"],
            quality=summary["quality"],
            risks="\n".join(risk_lines) or copy["no_risks"],
        )

    def _begin_translation_workflow(
        self,
        workflow,
        *,
        log_heading: str,
        status_tab: int = _BATCH_STAGE_EXECUTE,
    ) -> None:
        self._workflow = workflow
        self._active_command = (
            CommandKind.PROJECT_ANALYSIS_WORKFLOW
            if self._current_work_mode() == WorkMode.PROJECT_ANALYSIS
            else CommandKind.TRANSLATION_WORKFLOW
        )
        self._command_dispatcher().clear_buffer(CommandKind.TRANSLATION_WORKFLOW)
        self._focus_workbench_status_tab(status_tab)
        self._append_log(f"=== {log_heading} ===\n")
        self._run_workflow_current_step()

    def _durable_status_polling_supported(self) -> bool:
        """Whether the active runner supports sidecar durable-status polling."""
        runner = getattr(self, "runner", None)
        return (
            getattr(runner, "supports_durable_status_polling", False) is True
            and not self._shutdown_requested
        )

    def _get_durable_status_runner(self):
        if self._durable_status_runner is None:
            runner = CliRunner(self)
            runner.stdout_line_ready.connect(self._on_durable_status_stdout)
            runner.finished.connect(self._on_durable_status_finished)
            runner.error.connect(self._on_durable_status_error)
            self._durable_status_runner = runner
        return self._durable_status_runner

    def _maybe_start_durable_status_poll(self, step) -> None:
        if not self._durable_status_polling_supported():
            return
        step_key = str(getattr(step, "key", "") or "")
        if step_key not in {"sync-start", "sync-resume", "sync-derive"}:
            return
        self._durable_status_run_id = self._workflow.run_id if step_key == "sync-resume" else ""
        self._durable_status_project_key = str(self.state.get_game_root() or "")
        self._durable_status_poll_active = True
        self._durable_status_poll_timer.start(3000)

    def _durable_status_launch_args(self, step) -> list[str]:
        if step.key in {"sync-start", "sync-derive"}:
            self._durable_status_run_id = ""
        self._durable_status_project_key = str(self.state.get_game_root() or "")
        if step.key not in {"sync-start", "sync-derive"} or not self._durable_status_polling_supported():
            return step.args
        directory = QTemporaryDir()
        if not directory.isValid():
            return step.args
        self._durable_status_identity_dir = directory
        return [*step.args, "--run-id-file", directory.filePath("run.json")]

    def _stop_durable_status_poll(self, *, preserve_identity: bool = False) -> None:
        self._durable_status_poll_active = False
        timer = getattr(self, "_durable_status_poll_timer", None)
        if timer is not None:
            timer.stop()
        runner = getattr(self, "_durable_status_runner", None)
        if runner is not None and runner.is_active():
            runner.kill()
        if not preserve_identity:
            self._durable_status_identity_dir = None
            self._durable_status_project_key = ""

    def _poll_durable_status(self) -> None:
        if not self._durable_status_poll_active or self._shutdown_requested:
            return
        if not self._durable_status_run_id:
            self._durable_status_run_id = self._read_created_durable_run_id()
        if not self._durable_status_run_id:
            return
        runner = self._get_durable_status_runner()
        if runner.is_active():
            return
        self._durable_status_output_lines = []
        runner.run(
            self.state.get_batch_script_path(),
            [
                "sync-status",
                "--run-id",
                self._durable_status_run_id,
                "--output",
                "json",
                "--non-interactive",
            ],
        )

    def _read_created_durable_run_id(self) -> str:
        directory = self._durable_status_identity_dir
        if directory is None:
            return ""
        try:
            identity = json.loads(Path(directory.filePath("run.json")).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        run_id = identity.get("run_id") if isinstance(identity, dict) else None
        return run_id.strip() if isinstance(run_id, str) else ""

    def _on_durable_status_stdout(self, text: str) -> None:
        self._durable_status_output_lines.append(text)

    def _on_durable_status_error(self, _message: str) -> None:
        # A failed poll is best-effort; the main workflow owns final status.
        self._durable_status_output_lines = []

    def _on_durable_status_finished(self, _exit_code: int) -> None:
        if not self._durable_status_poll_active:
            return
        output = "\n".join(self._durable_status_output_lines)
        self._durable_status_output_lines = []
        try:
            envelope = cli_contract.parse_result_envelope(output)
        except ValueError:
            return
        if envelope["command"] != "sync-status" or not envelope["ok"]:
            return
        raw_result = envelope.get("result")
        snapshot = dict(raw_result) if isinstance(raw_result, Mapping) else {}
        if not snapshot:
            return
        expected_run_id = str(
            self._durable_status_run_id or ""
        ).strip()
        snapshot_run_id = str(snapshot.get("run_id") or "").strip()
        if not expected_run_id or snapshot_run_id != expected_run_id:
            return
        current_project_key = str(self.state.get_game_root() or "")
        poll_project_key = str(
            self._durable_status_project_key or current_project_key
        )
        run_dir = str((envelope.get("artifacts") or {}).get("run_dir") or "")
        expected_identity = ProgressIdentity(
            project_key=current_project_key,
            task_kind="sync_translation",
            run_id=expected_run_id,
        )
        progress_snapshot = durable_sync_progress_snapshot(
            snapshot,
            project_key=poll_project_key,
            run_dir=run_dir,
        )
        if progress_snapshot is None or not matches_progress_identity(
            expected_identity,
            progress_snapshot.identity,
        ):
            return
        page = getattr(self, "sync_translation_page", None)
        if page is None or page.is_older_snapshot(snapshot):
            return
        page.set_run_snapshot(
            snapshot,
            project_key=current_project_key,
            run_dir=run_dir,
            stopping=self._progress_stopping,
        )
        page.set_workflow_facts(durable_sync_facts(snapshot, run_dir=run_dir))

    def _on_resume_translation(self):
        if not self._confirm_unsaved_config_before_workflow():
            return
        spec = work_mode_spec(self._current_work_mode())
        if spec.mode == WorkMode.BATCH_TRANSLATION and self._active_project_engine() == 'sugarcube':
            self._start_sugarcube_batch_operation()
            return
        if not spec.implemented or not spec.supports_resume:
            message_box_information(self, "功能开发中", spec.not_implemented_message)
            return
        if not self.state.get_game_root():
            message_box_information(
                self,
                "请先选择项目",
                "请先选择游戏的 work 目录。",
            )
            return

        game_root = self.state.get_game_root()
        latest_manifest = self._latest_resume_manifest_path(game_root, spec)
        if latest_manifest is None:
            message_box_information(
                self,
                "没有可继续的任务",
                f"未找到最近任务记录；请先开始一个{spec.label}任务。",
            )
            return

        try:
            manifest = self.state.load_resume_manifest(
                latest_manifest,
                work_mode=spec.mode,
            )
        except ValueError as exc:
            message_box_warning(self, "无法继续最新任务", str(exc))
            return

        only_query = self._resume_button_is_query_mode()
        split_entries = self._split_entries_for_manifest(str(latest_manifest), manifest)
        if only_query and spec.mode == WorkMode.BATCH_TRANSLATION and len(split_entries) > 1:
            split_workflow = SplitBatchQueueWorkflow.refresh_status(
                split_entries,
                anchor_manifest_path=str(latest_manifest),
            )
            if split_workflow.current_step() is not None:
                self._clear_log_view()
                self._show_workbench_log_drawer()
                self._workflow = split_workflow
                self._refresh_diagnostics_context()
                self._active_command = CommandKind.TRANSLATION_WORKFLOW
                self._command_dispatcher().clear_buffer(CommandKind.TRANSLATION_WORKFLOW)
                self._focus_workbench_status_tab(_BATCH_STAGE_EXECUTE)
                self._append_log("=== 正在刷新全部拆分包状态 ===\n")
                self._run_workflow_current_step()
                return

        retry_unknown = False
        if spec.mode in {WorkMode.SYNC_KEYWORD_EXTRACTION, WorkMode.SYNC_REVISION}:
            from execution.keyword_checkpoint import unknown_keyword_requests
            from execution.sync_response_checkpoint import SyncResponseCheckpointError, unknown_sync_requests
            from gui_qt.user_copy import SYNC_KEYWORD_COPY, SYNC_REVISION_COPY
            revision = spec.mode == WorkMode.SYNC_REVISION
            package = Path(latest_manifest).parent
            try:
                unknown = unknown_sync_requests(package, 'revision') if revision else unknown_keyword_requests(package)
            except SyncResponseCheckpointError as exc:
                title = SYNC_REVISION_COPY['resume_error'] if revision else "无法继续关键词任务"
                message_box_warning(self, title, str(exc))
                return
            if unknown:
                confirm = SYNC_REVISION_COPY['unknown_confirm'] if revision else SYNC_KEYWORD_COPY['resume']
                if message_box_question(self, SYNC_KEYWORD_COPY['unknown_title'],
                        SYNC_KEYWORD_COPY['unknown_message'].format(count=len(unknown)),
                        yes_text=confirm, no_text="取消", default="no") != "yes":
                    return
                retry_unknown = True
        if only_query and spec.mode == WorkMode.BATCH_TRANSLATION:
            workflow = TranslationWorkflow.resume_latest(str(latest_manifest))
        else:
            workflow = resume_workflow(
                spec.mode,
                str(latest_manifest),
                manifest,
                submit_max_cost=self._submit_max_cost_from_config(),
                retry_unknown=retry_unknown,
            )
        if workflow is None:
            message_box_information(self, "无法继续任务", spec.not_implemented_message)
            return
        if workflow.current_step() is None:
            self._refresh_diagnostics_context()
            self._refresh_writeback_from_latest_manifest()
            self._refresh_workflow_from_latest_manifest(
                latest_manifest=latest_manifest,
                manifest=manifest,
            )
            writeback_summary = self._current_writeback_summary()
            if writeback_summary.status not in {"idle", "running", "stale"}:
                self._focus_workbench_status_tab(_BATCH_STAGE_RESULT)
            self.statusBar().showMessage(f"最新{spec.label}任务已完成。", 6000)
            return

        only_query = self._resume_button_is_query_mode()
        workflow.only_query = only_query

        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._workflow = workflow
        self._refresh_diagnostics_context()
        self._active_command = CommandKind.TRANSLATION_WORKFLOW
        self._command_dispatcher().clear_buffer(CommandKind.TRANSLATION_WORKFLOW)
        self._focus_workbench_status_tab(_BATCH_STAGE_EXECUTE)
        self._append_log(f"=== 正在继续最新 {spec.label} 任务 ===\n")
        self._run_workflow_current_step()

    def _on_submit_remaining_split_packages(self) -> None:
        spec = work_mode_spec(self._current_work_mode())
        if spec.mode != WorkMode.BATCH_TRANSLATION:
            return
        latest_manifest, entries = self._load_latest_split_entries()
        pending_count = sum(1 for entry in entries if entry.needs_submit)
        if not latest_manifest or not entries or pending_count <= 0:
            message_box_information(self, "没有待提交拆分包", "当前拆分组没有尚未提交的包。")
            self._refresh_split_status_ui()
            return

        reply = message_box_question(
            self,
            "确认批量提交",
            (
                f"将按顺序提交 {pending_count} 个尚未提交的拆分包。\n"
                "已提交、处理中、已完成或已写回的包不会重复提交。"
            ),
            yes_text="提交",
            no_text="取消",
            default="yes",
        )
        if reply != "yes":
            return

        workflow = SplitBatchQueueWorkflow.submit_remaining(
            entries,
            anchor_manifest_path=latest_manifest,
            submit_max_cost=self._submit_max_cost_from_config(),
        )
        if workflow.current_step() is None:
            message_box_information(self, "没有待提交拆分包", "当前拆分组没有尚未提交的包。")
            return

        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._workflow = workflow
        self._refresh_diagnostics_context()
        self._active_command = CommandKind.TRANSLATION_WORKFLOW
        self._command_dispatcher().clear_buffer(CommandKind.TRANSLATION_WORKFLOW)
        self._focus_workbench_status_tab(_BATCH_STAGE_EXECUTE)
        self._append_log(f"=== 正在批量提交剩余拆分包（{pending_count} 个） ===\n")
        self._run_workflow_current_step()

    def _on_kill(self):
        self._stop_durable_status_poll(
            preserve_identity=self._active_command == CommandKind.TRANSLATION_WORKFLOW
        )
        if self._is_doctor_active():
            self._stop_doctor_command("cancelled")
            return
        runner_active = callable(getattr(self.runner, "is_active", None)) and bool(
            self.runner.is_active()
        )
        active_cmd = str(self._active_command or "")
        if runner_active or active_cmd:
            self._progress_stopping = True
            eta_timer = getattr(self, "_bootstrap_progress_eta_timer", None)
            if eta_timer is not None:
                eta_timer.stop()
            if active_cmd in {
                CommandKind.BOOTSTRAP_SOURCE_INDEX,
                CommandKind.BOOTSTRAP_RAG,
            } and self._bootstrap_progress is not None:
                self._apply_bootstrap_progress_ui()
            elif active_cmd in {
                CommandKind.TRANSLATION_WORKFLOW,
                CommandKind.PROJECT_ANALYSIS_WORKFLOW,
                CommandKind.BOOTSTRAP_WORK,
            }:
                if active_cmd == CommandKind.TRANSLATION_WORKFLOW and isinstance(
                    self._workflow, SyncTranslationWorkflow
                ):
                    sync_page = getattr(self, "sync_translation_page", None)
                    if sync_page is not None and callable(
                        getattr(sync_page, "mark_stopping", None)
                    ):
                        sync_page.mark_stopping(
                            project_key=str(self.state.get_game_root() or "")
                        )
                elif self._workflow_progress is not None:
                    self._apply_workflow_progress_ui()
        self.runner.kill()
        self._sync_revision_page_controls()

    def _prompt_probe_options(self) -> dict[str, int | None] | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("试跑样本请求")
        layout = QVBoxLayout(dialog)

        hint = QLabel(
            "将对当前翻译包执行少量同步请求，不会提交批量任务，也不会修改项目文件。"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        limit_spin = QSpinBox()
        limit_spin.setRange(1, 50)
        limit_spin.setValue(3)
        form.addRow("样本条数 (--limit)", limit_spin)

        offset_spin = QSpinBox()
        offset_spin.setRange(0, 1_000_000)
        offset_spin.setValue(0)
        form.addRow("起始偏移 (--offset)", offset_spin)

        api_key_spin = QSpinBox()
        api_key_spin.setRange(-1, 99)
        api_key_spin.setValue(-1)
        api_key_spin.setSpecialValueText("默认")
        form.addRow("API Key 索引 (--api-key-index)", api_key_spin)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        buttons.addWidget(cancel_btn)
        run_btn = QPushButton("开始试跑")
        run_btn.setObjectName("primary_btn")
        run_btn.clicked.connect(dialog.accept)
        buttons.addWidget(run_btn)
        layout.addLayout(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None

        api_key_index = None if api_key_spin.value() < 0 else api_key_spin.value()
        return {
            "limit": limit_spin.value(),
            "offset": offset_spin.value(),
            "api_key_index": api_key_index,
        }

    def _prompt_compare_variants_options(self) -> dict[str, object] | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("翻译 A/B 对比")
        layout = QVBoxLayout(dialog)

        hint = QLabel(
            "将对当前翻译包采样若干 chunk，用 baseline（当前 translator_config）"
            "与所选配置变体并排生成译文报告；不会写回 .rpy 或 glossary.json。"
            "每个对比项只能选一种：不参与、强制开启或强制关闭。"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        variants_group = QGroupBox("对比变体")
        variants_layout = QVBoxLayout(variants_group)
        baseline_check = QCheckBox("baseline（当前配置，始终包含）")
        baseline_check.setChecked(True)
        baseline_check.setEnabled(False)
        variants_layout.addWidget(baseline_check)

        current_states = read_ab_dimension_enabled_states(self.state.load_translator_config())
        dimension_button_groups: dict[str, QButtonGroup] = {}
        for dimension in AB_VARIANT_DIMENSIONS:
            dimension_id = str(dimension["id"])
            label = str(dimension["label"])
            current_enabled = current_states.get(dimension_id, False)
            current_text = "当前：开启" if current_enabled else "当前：关闭"

            row = QHBoxLayout()
            row.addWidget(QLabel(f"{label}（{current_text}）"))

            button_group = QButtonGroup(dialog)
            skip_radio = QRadioButton("不参与")
            on_radio = QRadioButton("强制开启")
            off_radio = QRadioButton("强制关闭")
            skip_radio.setChecked(True)
            button_group.addButton(skip_radio, 0)
            button_group.addButton(on_radio, 1)
            button_group.addButton(off_radio, 2)
            row.addWidget(skip_radio)
            row.addWidget(on_radio)
            row.addWidget(off_radio)
            row.addStretch(1)
            variants_layout.addLayout(row)
            dimension_button_groups[dimension_id] = button_group

        form.addRow(variants_group)

        limit_spin = QSpinBox()
        limit_spin.setRange(1, 50)
        limit_spin.setValue(3)
        form.addRow("采样块数 (--limit)", limit_spin)

        offset_spin = QSpinBox()
        offset_spin.setRange(0, 1_000_000)
        offset_spin.setValue(0)
        form.addRow("起始偏移 (--offset)", offset_spin)

        output_dir_edit = QLineEdit()
        output_dir_edit.setPlaceholderText("留空则写入 logs/experiments/")
        form.addRow("输出目录 (--output-dir)", output_dir_edit)

        dry_run_check = QCheckBox("仅试跑（不调用翻译 API）")
        dry_run_check.setChecked(True)
        form.addRow("", dry_run_check)

        api_key_spin = QSpinBox()
        api_key_spin.setRange(-1, 99)
        api_key_spin.setValue(-1)
        api_key_spin.setSpecialValueText("默认")
        form.addRow("API Key 索引 (--api-key-index)", api_key_spin)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        buttons.addWidget(cancel_btn)
        run_btn = QPushButton("开始对比")
        run_btn.setObjectName("primary_btn")
        run_btn.clicked.connect(dialog.accept)
        buttons.addWidget(run_btn)
        layout.addLayout(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None

        dimension_choices: dict[str, str] = {}
        for dimension_id, button_group in dimension_button_groups.items():
            checked_id = button_group.checkedId()
            if checked_id == 1:
                dimension_choices[dimension_id] = AB_VARIANT_CHOICE_FORCE_ON
            elif checked_id == 2:
                dimension_choices[dimension_id] = AB_VARIANT_CHOICE_FORCE_OFF
            else:
                dimension_choices[dimension_id] = AB_VARIANT_CHOICE_SKIP
        variants = build_variants_from_gui_selection(dimension_choices)
        valid, validation_message = validate_ab_experiment_variants(variants)
        if not valid:
            message_box_warning(dialog, "对比项不足", validation_message)
            return None

        api_key_index = None if api_key_spin.value() < 0 else api_key_spin.value()
        return {
            "variants": variants,
            "limit": limit_spin.value(),
            "offset": offset_spin.value(),
            "output_dir": output_dir_edit.text().strip(),
            "dry_run": dry_run_check.isChecked(),
            "api_key_index": api_key_index,
        }

    def _prompt_split_options(self) -> dict[str, int | str] | None:
        dialog = QDialog(self)
        dialog.setWindowTitle(SPLIT_DIALOG_COPY["title"])
        layout = QVBoxLayout(dialog)

        hint = QLabel(SPLIT_DIALOG_COPY["hint"])
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        max_chunks_spin = QSpinBox()
        max_chunks_spin.setRange(1, 10_000)
        max_chunks_spin.setValue(600)
        form.addRow(SPLIT_DIALOG_COPY["max_chunks_label"], max_chunks_spin)

        max_items_spin = QSpinBox()
        max_items_spin.setRange(0, 1_000_000)
        max_items_spin.setValue(0)
        max_items_spin.setSpecialValueText(SPLIT_DIALOG_COPY["unlimited"])
        form.addRow(SPLIT_DIALOG_COPY["max_items_label"], max_items_spin)

        prefix_edit = QLineEdit()
        prefix_edit.setPlaceholderText(SPLIT_DIALOG_COPY["display_prefix_placeholder"])
        form.addRow(SPLIT_DIALOG_COPY["display_prefix_label"], prefix_edit)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = QPushButton(SPLIT_DIALOG_COPY["cancel"])
        cancel_btn.clicked.connect(dialog.reject)
        buttons.addWidget(cancel_btn)
        run_btn = QPushButton(SPLIT_DIALOG_COPY["confirm"])
        run_btn.setObjectName("primary_btn")
        run_btn.clicked.connect(dialog.accept)
        buttons.addWidget(run_btn)
        layout.addLayout(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None

        return {
            "max_chunks": max_chunks_spin.value(),
            "max_items": max_items_spin.value(),
            "display_name_prefix": prefix_edit.text().strip(),
        }

    def _on_run_probe(self) -> None:
        manifest_path, manifest = self._current_diagnostics_manifest()
        ready, message = translation_probe_ready(manifest_path, manifest)
        if not ready:
            message_box_information(self, "无法试跑样本请求", message)
            return

        options = self._prompt_probe_options()
        if options is None:
            return

        self._clear_log_view()
        # Workbench entry (P2a): keep user on batch · 执行 with drawer logs.
        self._show_workbench_log_drawer()
        base_context = build_diagnostics_context(
            engine=self._active_project_engine(),
            latest_manifest_path=manifest_path,
            manifest=manifest,
            batch_script_path=str(self.state.get_batch_script_path()),
            logs_dir=str(self.state.get_logs_dir()),
            python_exe=sys.executable,
            submit_max_cost=self._submit_max_cost_from_config(),
            game_root=str(self.state.get_game_root() or ""),
        )
        self._set_diagnostics_context(
            probe_summary_to_diagnostics_context(
                running_probe_summary(manifest_path=manifest_path),
                base_context,
            )
        )
        args = build_probe_cli_args(
            manifest_path,
            limit=int(options["limit"]),
            offset=int(options["offset"]),
            api_key_index=options["api_key_index"],
        )
        self._append_log(
            f"=== 正在试跑样本请求：gemini_translate_batch.py {' '.join(args)} ===\n"
        )
        self._start_cli_command(CommandKind.PROBE, self.state.get_batch_script_path(), args)

    def _cleanup_compare_variants_temp_file(self) -> None:
        self._task_controllers().batch.cleanup_compare_variants_temp_file()

    def _on_run_compare_variants(self) -> None:
        manifest_path, manifest = self._current_diagnostics_manifest()
        ready, message = translation_ab_experiment_ready(
            manifest_path, manifest, engine=self._active_project_engine(),
        )
        if not ready:
            message_box_information(self, "无法运行翻译 A/B 对比", message)
            return

        options = self._prompt_compare_variants_options()
        if options is None:
            return

        self._clear_log_view()
        self._expand_diagnostics_log()
        variants = list(options["variants"])
        variant_names = format_variant_names(variants)
        self._compare_variants_names = variant_names
        variants_file = write_variants_to_temp_file(variants)
        self._compare_variants_temp_file = variants_file
        dry_run = bool(options["dry_run"])
        base_context = build_diagnostics_context(
            engine=self._active_project_engine(),
            latest_manifest_path=manifest_path,
            manifest=manifest,
            batch_script_path=str(self.state.get_batch_script_path()),
            logs_dir=str(self.state.get_logs_dir()),
            python_exe=sys.executable,
            submit_max_cost=self._submit_max_cost_from_config(),
            game_root=str(self.state.get_game_root() or ""),
        )
        self._set_diagnostics_context(
            ab_experiment_summary_to_diagnostics_context(
                running_ab_experiment_summary(
                    manifest_path=manifest_path,
                    variant_names=variant_names,
                    dry_run=dry_run,
                ),
                base_context,
            )
        )
        args = build_compare_variants_cli_args(
            manifest_path,
            variants_file,
            limit=int(options["limit"]),
            offset=int(options["offset"]),
            output_dir=str(options["output_dir"]),
            dry_run=dry_run,
            api_key_index=options["api_key_index"],  # type: ignore[arg-type]
        )
        self._append_log(
            f"=== 正在运行翻译 A/B 对比：gemini_translate_batch.py {' '.join(args)} ===\n"
        )
        self._start_cli_command(
            CommandKind.COMPARE_VARIANTS,
            self.state.get_batch_script_path(),
            args,
        )

    def _on_run_split(self) -> None:
        manifest_path, manifest = self._current_diagnostics_manifest()
        ready, message = translation_split_ready(manifest_path, manifest)
        if not ready:
            message_box_information(self, "无法拆分翻译包", message)
            return

        options = self._prompt_split_options()
        if options is None:
            return

        self._clear_log_view()
        # Workbench entry (P2a): keep user on batch · 执行 with drawer logs.
        self._show_workbench_log_drawer()
        base_context = build_diagnostics_context(
            engine=self._active_project_engine(),
            latest_manifest_path=manifest_path,
            manifest=manifest,
            batch_script_path=str(self.state.get_batch_script_path()),
            logs_dir=str(self.state.get_logs_dir()),
            python_exe=sys.executable,
            submit_max_cost=self._submit_max_cost_from_config(),
            game_root=str(self.state.get_game_root() or ""),
        )
        self._set_diagnostics_context(
            split_summary_to_diagnostics_context(
                running_split_summary(manifest_path=manifest_path),
                base_context,
            )
        )
        args = build_split_cli_args(
            manifest_path,
            max_chunks=int(options["max_chunks"]),
            max_items=int(options["max_items"]),
            display_name_prefix=str(options["display_name_prefix"]),
        )
        self._append_log(
            f"=== 正在拆分翻译包：gemini_translate_batch.py {' '.join(args)} ===\n"
        )
        self._start_cli_command(CommandKind.SPLIT, self.state.get_batch_script_path(), args)

    def _repair_search_roots(self) -> list[str]:
        roots: list[str] = []
        game_root = self.state.get_game_root()
        if game_root is not None:
            roots.append(str(game_root))
        return roots

    def _discover_repair_report_candidates(
        self,
        manifest: dict[str, object],
        *,
        manifest_path: str,
    ) -> list[RepairReportCandidate]:
        return discover_repair_report_candidates(
            manifest,
            manifest_path=manifest_path,
            search_roots=self._repair_search_roots(),
        )

    def _prompt_repair_report_path(
        self,
        candidates: list[RepairReportCandidate],
    ) -> str:
        if not candidates:
            return ""
        if len(candidates) == 1:
            return candidates[0].path

        dialog = QDialog(self)
        dialog.setWindowTitle("选择修补报告")
        layout = QVBoxLayout(dialog)
        hint = QLabel("找到多个可用于同步修补的报告，请选择其一：")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        combo = QComboBox()
        for candidate in candidates:
            combo.addItem(f"{candidate.label} — {candidate.path}", candidate.path)
        layout.addWidget(combo)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        buttons.addWidget(cancel_btn)
        ok_btn = QPushButton("继续")
        ok_btn.setObjectName("primary_btn")
        ok_btn.clicked.connect(dialog.accept)
        buttons.addWidget(ok_btn)
        layout.addLayout(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return ""
        return str(combo.currentData() or "")

    def _prompt_repair_options(self) -> dict[str, int | None] | None:
        dialog = QDialog(self)
        dialog.setWindowTitle("同步修补")
        layout = QVBoxLayout(dialog)

        hint = QLabel(
            "将按 JSONL 报告同步修补剩余条目。"
            "该操作会直接修改翻译文件，不会提交批量任务。"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        batch_size_spin = QSpinBox()
        batch_size_spin.setRange(1, 20)
        batch_size_spin.setValue(2)
        form.addRow("每批条目 (--batch-size)", batch_size_spin)

        limit_spin = QSpinBox()
        limit_spin.setRange(0, 1_000_000)
        limit_spin.setValue(0)
        limit_spin.setSpecialValueText("不限制")
        form.addRow("最大条目 (--limit)", limit_spin)

        offset_spin = QSpinBox()
        offset_spin.setRange(0, 1_000_000)
        offset_spin.setValue(0)
        form.addRow("起始偏移 (--offset)", offset_spin)

        context_before_spin = QSpinBox()
        context_before_spin.setRange(0, 20)
        context_before_spin.setValue(2)
        form.addRow("上文条数 (--context-before)", context_before_spin)

        context_after_spin = QSpinBox()
        context_after_spin.setRange(0, 20)
        context_after_spin.setValue(2)
        form.addRow("下文条数 (--context-after)", context_after_spin)

        api_key_spin = QSpinBox()
        api_key_spin.setRange(-1, 99)
        api_key_spin.setValue(-1)
        api_key_spin.setSpecialValueText("默认")
        form.addRow("API Key 索引 (--api-key-index)", api_key_spin)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        buttons.addWidget(cancel_btn)
        run_btn = QPushButton("开始修补")
        run_btn.setObjectName("primary_btn")
        run_btn.clicked.connect(dialog.accept)
        buttons.addWidget(run_btn)
        layout.addLayout(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None

        api_key_index = None if api_key_spin.value() < 0 else api_key_spin.value()
        return {
            "batch_size": batch_size_spin.value(),
            "limit": limit_spin.value(),
            "offset": offset_spin.value(),
            "context_before": context_before_spin.value(),
            "context_after": context_after_spin.value(),
            "api_key_index": api_key_index,
        }

    def _on_run_repair(self) -> None:
        from engine_adapters.project_config import project_engine
        from gui_qt.user_copy import MV_PROJECT_COPY
        if project_engine(getattr(self, '_context_library_config_snapshot', {}) or {}) == 'rpgmaker_mv':
            message_box_information(self, '当前模式不支持', MV_PROJECT_COPY['repair_unsupported'])
            return
        spec = work_mode_spec(self._current_work_mode())
        if not spec.supports_translation_writeback:
            message_box_information(
                self,
                "当前模式不支持",
                "「同步修补」仅适用于批量翻译。",
            )
            return

        manifest_path = self._writeback_manifest_path
        if not manifest_path:
            message_box_information(self, "无法同步修补", "没有可用的任务记录。")
            return

        try:
            manifest = self.state.load_manifest_file(manifest_path)
        except ValueError as exc:
            message_box_warning(self, "无法同步修补", str(exc))
            return

        eligibility = assess_repair_eligibility(manifest, manifest_path=manifest_path)
        if not eligibility.eligible:
            message_box_information(self, eligibility.heading, eligibility.message)
            return

        candidates = self._discover_repair_report_candidates(
            manifest,
            manifest_path=manifest_path,
        )
        report_path = self._prompt_repair_report_path(candidates)
        if not report_path:
            if not candidates:
                message_box_information(
                    self,
                    "没有可用的修补报告",
                    "未在任务包或项目目录找到 remaining_need_translate_*.jsonl、"
                    "failures.jsonl，也无法从检查报告提取 repair 类条目。"
                    "请先生成或准备 JSONL 报告后再试。",
                )
            return

        options = self._prompt_repair_options()
        if options is None:
            return

        confirm_lines = [
            "即将执行同步修补，并直接修改翻译文件。",
            "修补前请确认已在副本或备份上验证。",
            "",
            eligibility.message,
            f"修补报告：{report_path}",
        ]
        reply = message_box_question(
            self,
            "确认同步修补",
            "\n".join(confirm_lines),
            yes_text="确认修补",
            no_text="取消",
            default="no",
        )
        if reply != "yes":
            return

        self._mark_revision_corpus_doctor_report_stale()
        self._clear_log_view()
        self._show_workbench_log_drawer()
        base_context = build_diagnostics_context(
            engine=self._active_project_engine(),
            latest_manifest_path=manifest_path,
            manifest=manifest,
            batch_script_path=str(self.state.get_batch_script_path()),
            logs_dir=str(self.state.get_logs_dir()),
            python_exe=sys.executable,
            submit_max_cost=self._submit_max_cost_from_config(),
            game_root=str(self.state.get_game_root() or ""),
        )
        self._set_diagnostics_context(
            repair_summary_to_diagnostics_context(
                running_repair_summary(
                    report_path=report_path,
                    manifest_path=manifest_path,
                ),
                base_context,
            )
        )
        args = build_repair_cli_args(
            report_path,
            limit=int(options["limit"]),
            offset=int(options["offset"]),
            batch_size=int(options["batch_size"]),
            context_before=int(options["context_before"]),
            context_after=int(options["context_after"]),
            api_key_index=options["api_key_index"],
        )
        self._append_log(
            f"=== 正在同步修补：gemini_translate_batch.py {' '.join(args)} ===\n"
        )
        self._start_cli_command(CommandKind.REPAIR, self.state.get_batch_script_path(), args)

    def _on_recheck_writeback(self) -> None:
        spec = work_mode_spec(self._current_work_mode())
        if not spec.supports_translation_writeback:
            message_box_information(
                self,
                BATCH_WRITEBACK_DIALOG_COPY["unsupported_title"],
                BATCH_WRITEBACK_DIALOG_COPY["recheck_unsupported"],
            )
            return
        if not self._writeback_manifest_path:
            message_box_information(
                self,
                BATCH_WRITEBACK_DIALOG_COPY["recheck_unavailable_title"],
                BATCH_WRITEBACK_DIALOG_COPY["recheck_no_manifest"],
            )
            return

        summary = self._current_writeback_summary()
        if not recheck_writeback_ready(
            summary,
            supports_translation_writeback=spec.supports_translation_writeback,
        ):
            message_box_information(
                self,
                BATCH_WRITEBACK_DIALOG_COPY["recheck_unavailable_title"],
                BATCH_WRITEBACK_DIALOG_COPY["recheck_not_ready"],
            )
            return

        manifest_path = self._writeback_manifest_path
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._focus_workbench_status_tab(_BATCH_STAGE_RESULT)
        self._set_writeback_summary(
            running_writeback_summary(
                manifest_path=manifest_path,
                heading=BATCH_WRITEBACK_DIALOG_COPY["recheck_running_heading"],
                message=BATCH_WRITEBACK_DIALOG_COPY["recheck_running_message"],
            )
        )
        args = build_recheck_cli_args(manifest_path)
        self._append_log(
            f"=== {BATCH_WRITEBACK_DIALOG_COPY['recheck_log_prefix']}："
            f"gemini_translate_batch.py {' '.join(args)} ===\n"
        )
        self._start_cli_command(CommandKind.RECHECK, self.state.get_batch_script_path(), args)

    def _on_apply_writeback(self):
        if not work_mode_spec(self._current_work_mode()).supports_translation_writeback:
            message_box_information(
                self,
                BATCH_WRITEBACK_DIALOG_COPY["unsupported_title"],
                BATCH_WRITEBACK_DIALOG_COPY["apply_unsupported"],
            )
            return
        if not self._writeback_manifest_path:
            message_box_information(
                self,
                BATCH_WRITEBACK_DIALOG_COPY["apply_no_manifest_title"],
                BATCH_WRITEBACK_DIALOG_COPY["apply_no_manifest"],
            )
            return

        summary = self._current_writeback_summary()
        if not summary.can_apply:
            message_box_information(
                self,
                BATCH_WRITEBACK_DIALOG_COPY["apply_blocked_title"],
                summary.message or BATCH_WRITEBACK_DIALOG_COPY["apply_blocked_fallback"],
            )
            return

        confirm_lines = [
            BATCH_WRITEBACK_DIALOG_COPY["apply_confirm_intro"],
            BATCH_WRITEBACK_DIALOG_COPY["apply_confirm_backup"],
            "",
            *summary.facts,
        ]

        reply = message_box_question(
            self,
            BATCH_WRITEBACK_DIALOG_COPY["apply_confirm_title"],
            "\n".join(confirm_lines),
            yes_text=BATCH_WRITEBACK_DIALOG_COPY["apply_confirm_yes"],
            no_text=BATCH_WRITEBACK_DIALOG_COPY["apply_confirm_no"],
            default="no",
        )
        if reply != "yes":
            return

        self._mark_revision_corpus_doctor_report_stale()
        manifest_path = self._writeback_manifest_path
        self._active_apply_export_mode = "apply"
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._focus_workbench_status_tab(_BATCH_STAGE_RESULT)
        self._set_writeback_summary(running_writeback_summary(manifest_path=manifest_path))
        self._append_log(
            f"=== {BATCH_WRITEBACK_DIALOG_COPY['apply_log_prefix']}："
            f"gemini_translate_batch.py apply {manifest_path} ===\n"
        )
        self._start_cli_command(
            CommandKind.APPLY,
            self.state.get_batch_script_path(),
            ["apply", manifest_path, "--output", "json", "--non-interactive"],
        )

    def _export_preview_facts(self, summary) -> ExportPreviewFacts | None:
        manifest_path = self._writeback_manifest_path
        if not manifest_path:
            return None
        try:
            manifest = self.state.load_manifest_file(manifest_path, lite=False)
        except ValueError:
            return None
        game_root = str(manifest.get("base_dir") or self.state.get_game_root() or "")
        tl_dir = str(manifest.get("tl_dir") or "")
        package_dir = str(Path(manifest_path).parent)
        check_summary = (
            manifest.get("last_check_summary")
            if isinstance(manifest.get("last_check_summary"), dict)
            else {}
        )
        files = tuple(
            sorted(
                (
                    str(relative_path),
                    int(info.get("task_count") or 0)
                    if isinstance(info, dict)
                    else 0,
                )
                for relative_path, info in (
                    manifest.get("files")
                    if isinstance(manifest.get("files"), dict)
                    else {}
                ).items()
            )
        )
        return ExportPreviewFacts(
            game_root=game_root,
            tl_dir=tl_dir,
            package_dir=package_dir,
            pending_files=int(check_summary.get("pending_files") or 0),
            pending_lines=int(check_summary.get("pending_lines") or 0),
            gate_label=summary.heading or summary.status or BATCH_EXPORT_DIALOG_COPY["unknown_gate"],
            files=files,
        )

    def _on_open_export_writeback(self):
        from engine_adapters.project_config import project_engine
        from gui_qt.user_copy import MV_PROJECT_COPY
        if project_engine(getattr(self, '_context_library_config_snapshot', {}) or {}) == 'rpgmaker_mv':
            message_box_information(
                self,
                BATCH_EXPORT_DIALOG_COPY["unsupported_title"],
                MV_PROJECT_COPY['export_unsupported'],
            )
            return
        if not work_mode_spec(self._current_work_mode()).supports_translation_writeback:
            message_box_information(
                self,
                BATCH_EXPORT_DIALOG_COPY["unsupported_title"],
                BATCH_EXPORT_DIALOG_COPY["export_unsupported"],
            )
            return
        if not self._writeback_manifest_path:
            message_box_information(
                self,
                BATCH_EXPORT_DIALOG_COPY["no_manifest_title"],
                BATCH_EXPORT_DIALOG_COPY["no_manifest"],
            )
            return
        summary = self._current_writeback_summary()
        if not summary.can_apply:
            message_box_information(
                self,
                BATCH_EXPORT_DIALOG_COPY["blocked_title"],
                summary.message or BATCH_EXPORT_DIALOG_COPY["blocked_fallback"],
            )
            return
        facts = self._export_preview_facts(summary)
        if facts is None:
            message_box_information(
                self,
                BATCH_EXPORT_DIALOG_COPY["unreadable_title"],
                BATCH_EXPORT_DIALOG_COPY["unreadable_manifest"],
            )
            return
        manifest_snapshot = self._writeback_manifest_path
        dialog = ExportWritebackDialog(self, facts=facts, start_dir=Path(facts.game_root or facts.package_dir))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        choice = dialog.choice()
        if choice is None:
            return
        if manifest_snapshot != self._writeback_manifest_path:
            message_box_information(
                self,
                "任务已切换",
                "导出预览已失效，请基于当前任务重新打开导出窗口。",
            )
            return
        if choice.mode == EXPORT_ONLY_MODE:
            title = BATCH_EXPORT_DIALOG_COPY["export_only_confirm_title"]
            body = BATCH_EXPORT_DIALOG_COPY["export_only_confirm_body"].format(
                export_root=choice.export_root
            )
        else:
            title = BATCH_EXPORT_DIALOG_COPY["apply_export_confirm_title"]
            body = BATCH_EXPORT_DIALOG_COPY["apply_export_confirm_body"].format(
                export_root=choice.export_root
            )
        reply = message_box_question(
            self,
            title,
            body,
            yes_text=BATCH_EXPORT_DIALOG_COPY["confirm_yes"],
            no_text=BATCH_EXPORT_DIALOG_COPY["confirm_no"],
            default="no",
        )
        if reply != "yes":
            return
        try:
            args = build_export_writeback_cli_args(
                manifest_snapshot,
                mode=choice.mode,
                export_root=choice.export_root,
            )
        except ValueError as exc:
            message_box_information(self, BATCH_EXPORT_DIALOG_COPY["invalid_args_title"], str(exc))
            return
        self._mark_revision_corpus_doctor_report_stale()
        self._active_apply_export_mode = choice.mode
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._focus_workbench_status_tab(_BATCH_STAGE_RESULT)
        self._set_writeback_summary(
            running_writeback_summary(manifest_path=manifest_snapshot)
        )
        self._append_log(
            f"=== {BATCH_EXPORT_DIALOG_COPY['log_prefix']}：gemini_translate_batch.py "
            + " ".join(args)
            + " ===\n"
        )
        self._start_cli_command(
            CommandKind.APPLY,
            self.state.get_batch_script_path(),
            args,
        )

    def _on_derive_durable_sync(self) -> None:
        """Preview compatibility read-only before deriving a new durable run (#746)."""
        if self._current_work_mode() != WorkMode.SYNC_TRANSLATION:
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["unsupported_title"],
                SYNC_ACTION_DIALOG_COPY["switch_to_sync"],
            )
            return
        page = getattr(self, "sync_translation_page", None)
        run_id = page.run_id() if page is not None else ""
        if not run_id or page is None or not page.current_run_can_derive():
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["derive_unavailable_title"],
                SYNC_ACTION_DIALOG_COPY["derive_unavailable_body"],
            )
            return
        if self._task_running or self._cli_runner_is_active():
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["running_title"],
                SYNC_ACTION_DIALOG_COPY["stop_or_wait"],
            )
            return

        profile_id = self._selected_translation_profile_id()
        self._start_derive_preview(run_id, profile_id)

    def _start_derive_preview(
        self, run_id: str, profile_id: str, *, selected: dict[str, Any] | None = None,
    ) -> None:
        options = dict(selected or {})
        if profile_id:
            options.setdefault("profile_id", profile_id)
        args = SyncTranslationWorkflow.derive_run(run_id, **options).derive_preview_args()
        self._pending_sync_derive = {
            "run_id": run_id,
            "profile_id": profile_id,
            "readiness_identity": self._readiness_task_identity(),
            "selected": options if selected is not None else None,
        }
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._append_log(f"=== {DURABLE_SYNC_RUN_COPY['derive_preview_running']} ===\n")
        started = self._start_cli_command(
            CommandKind.SYNC_DERIVE_PREVIEW,
            self.state.get_batch_script_path(),
            args,
        )
        if not started:
            self._pending_sync_derive = None
            message_box_information(
                self,
                DURABLE_SYNC_RUN_COPY["derive_preview_failed_title"],
                DURABLE_SYNC_RUN_COPY["derive_preview_failed_message"],
            )

    def _finish_sync_derive_preview_command(
        self,
        exit_code: int,
        buf: CommandOutputBuffer,
    ) -> None:
        pending = getattr(self, "_pending_sync_derive", None) or {}
        self._pending_sync_derive = None
        self._active_command = ""
        self._set_task_running(False)
        requested_identity = pending.get("readiness_identity")
        if requested_identity is not None and requested_identity != self._readiness_task_identity():
            return
        run_id = str(pending.get("run_id") or "")
        profile_id = str(pending.get("profile_id") or "")
        output = buf.stdout_text()
        try:
            envelope = cli_contract.parse_result_envelope(output)
        except ValueError:
            envelope = None
        if exit_code != 0 or envelope is None or not envelope.get("ok"):
            error = (envelope or {}).get("error") or {}
            err_msg = str(error.get("message") or "").strip() if isinstance(error, Mapping) else ""
            message_box_information(
                self,
                DURABLE_SYNC_RUN_COPY["derive_preview_failed_title"],
                err_msg or DURABLE_SYNC_RUN_COPY["derive_preview_failed_message"],
            )
            return
        raw_result = envelope.get("result")
        payload = dict(raw_result) if isinstance(raw_result, Mapping) else {}
        selected = pending.get("selected")
        if selected is None:
            options = self._prompt_derive_options_from_preview(run_id, payload)
            if options is None:
                return
            if options.get("reuse_accepted_on_model_change") or not options.get("reuse_frozen_context", True):
                self._start_derive_preview(run_id, profile_id, selected=options)
                return
            if profile_id:
                options.setdefault("profile_id", profile_id)
        else:
            options = selected
            if not self._confirm_updated_derive_preview(run_id, payload, options):
                return
        self._clear_log_view()
        self._show_workbench_log_drawer()
        workflow = SyncTranslationWorkflow.derive_run(run_id, **options)
        self._begin_translation_workflow(
            workflow,
            log_heading=SYNC_ACTION_DIALOG_COPY["derive_log_heading"].format(run_id=run_id),
            status_tab=_BATCH_STAGE_EXECUTE,
        )

    def _confirm_updated_derive_preview(
        self, run_id: str, payload: Mapping[str, Any], options: Mapping[str, Any],
    ) -> bool:
        """Require a fresh, read-only estimate before dispatching changed reuse options."""
        from execution.sync_derive_reuse import format_derive_preview_lines
        from execution.sync_run_budget import format_run_budget_detail_lines

        copy = DURABLE_SYNC_RUN_COPY
        budget = payload.get("run_budget")
        summary = payload.get("summary")
        policy = payload.get("reuse_policy")
        if (
            not isinstance(policy, Mapping)
            or policy.get("reuse_accepted_on_model_change") != options.get("reuse_accepted_on_model_change", False)
            or ("reuse_frozen_context" in options and policy.get("reuse_frozen_context") != options["reuse_frozen_context"])
            or payload.get("preview_only") is not True or payload.get("source_run_id") != run_id
            or not isinstance(summary, Mapping)
            or not {"reusable_translation_items", "retranslate_items"} <= summary.keys()
            or not isinstance(budget, Mapping) or not budget
        ):
            message_box_information(self, copy["derive_preview_failed_title"], copy["derive_preview_failed_message"])
            return False
        lines = format_derive_preview_lines(payload) + format_run_budget_detail_lines(budget)
        return message_box_question(
            self, copy["derive_updated_title"], "\n".join(lines),
            yes_text=copy["derive_button"], default="no",
        ) == "yes"

    def _prompt_derive_options_from_preview(
        self,
        run_id: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """Show the read-only 5-layer derive preview and collect explicit opt-ins."""
        from execution.sync_derive_reuse import format_derive_preview_lines
        from execution.sync_run_budget import format_run_budget_detail_lines

        copy = DURABLE_SYNC_RUN_COPY
        summary = payload.get("summary") if isinstance(payload.get("summary"), Mapping) else {}
        unknown_info = (
            payload.get("outcome_unknown")
            if isinstance(payload.get("outcome_unknown"), Mapping)
            else {}
        )
        unknown_count = int(unknown_info.get("count") or 0)
        opt_in_count = int(summary.get("opt_in_reusable_translation_items") or 0)
        reusable_retrieval_chunks = int(summary.get("reusable_retrieval_chunks") or 0)
        model_changed = bool(payload.get("model_change_detected"))

        lines = format_derive_preview_lines(payload)
        run_budget = payload.get("run_budget")
        if isinstance(run_budget, Mapping) and run_budget:
            lines.extend(format_run_budget_detail_lines(run_budget))

        dialog = QDialog(self)
        dialog.setWindowTitle(copy["derive_preview_title"])
        layout = QVBoxLayout(dialog)

        summary_label = QLabel("\n".join(lines))
        summary_label.setWordWrap(True)
        layout.addWidget(summary_label)

        hint = QLabel(copy["derive_dialog_hint"])
        hint.setWordWrap(True)
        layout.addWidget(hint)

        model_reuse_cb: QCheckBox | None = None
        if model_changed and opt_in_count > 0:
            model_reuse_cb = QCheckBox(
                copy["derive_reuse_model_change_checkbox"].format(count=opt_in_count)
            )
            # Explicit opt-in only: default unchecked.
            model_reuse_cb.setChecked(False)
            layout.addWidget(model_reuse_cb)

        context_reuse_cb: QCheckBox | None = None
        if reusable_retrieval_chunks > 0:
            context_reuse_cb = QCheckBox(
                copy["derive_reuse_frozen_context_checkbox"].format(count=reusable_retrieval_chunks)
            )
            context_reuse_cb.setChecked(True)
            layout.addWidget(context_reuse_cb)

        exclude_radio: QRadioButton | None = None
        retry_radio: QRadioButton | None = None
        exclusion_blocked = int(unknown_info.get("in_scope_count") or 0) > 0
        if unknown_count > 0:
            unknown_label = QLabel(
                copy["derive_unknown_body"].format(run_id=run_id, count=unknown_count)
            )
            unknown_label.setWordWrap(True)
            layout.addWidget(unknown_label)
            exclude_radio = QRadioButton(copy["derive_exclude_option"])
            exclude_radio.setEnabled(not exclusion_blocked)
            exclude_radio.setChecked(not exclusion_blocked)
            retry_radio = QRadioButton(copy["derive_retry_option"])
            group = QButtonGroup(dialog)
            group.addButton(exclude_radio)
            group.addButton(retry_radio)
            layout.addWidget(exclude_radio)
            layout.addWidget(retry_radio)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        buttons.addWidget(cancel_btn)
        confirm_btn = QPushButton(copy["derive_button"])
        if model_reuse_cb is not None or context_reuse_cb is not None:
            reuse_hint = QLabel(copy["derive_reuse_budget_hint"])
            reuse_hint.setWordWrap(True)
            layout.addWidget(reuse_hint)

            def update_action() -> None:
                changed = (
                    (model_reuse_cb is not None and model_reuse_cb.isChecked())
                    or (context_reuse_cb is not None and not context_reuse_cb.isChecked())
                )
                confirm_btn.setText(copy["derive_refresh_button" if changed else "derive_button"])

            for checkbox in (model_reuse_cb, context_reuse_cb):
                if checkbox is not None:
                    checkbox.toggled.connect(update_action)

        if exclusion_blocked and retry_radio is not None:
            # Do not auto-select a potentially billable retry.
            confirm_btn.setEnabled(False)
            retry_radio.toggled.connect(confirm_btn.setEnabled)
        confirm_btn.setObjectName("primary_btn")
        confirm_btn.clicked.connect(dialog.accept)
        buttons.addWidget(confirm_btn)
        layout.addLayout(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None

        options: dict[str, Any] = {}
        if model_reuse_cb is not None and model_reuse_cb.isChecked():
            options["reuse_accepted_on_model_change"] = True
        if context_reuse_cb is not None and not context_reuse_cb.isChecked():
            options["reuse_frozen_context"] = False
        if unknown_count > 0 and retry_radio is not None:
            if retry_radio.isChecked():
                options["retry_unknown"] = True
            else:
                if exclusion_blocked:
                    return None
                options["exclude_unknown"] = True
        return options

    def _prompt_derive_options(
        self,
        run_id: str,
        unknown_count: int,
    ) -> dict[str, bool] | None:
        """Ask how outcome_unknown requests should be handled before deriving."""
        copy = DURABLE_SYNC_RUN_COPY
        if unknown_count <= 0:
            reply = message_box_question(
                self,
                copy["derive_confirm_title"],
                copy["derive_confirm_body"].format(run_id=run_id),
                yes_text=copy["derive_button"],
                no_text="取消",
                default="no",
            )
            return {} if reply == "yes" else None

        dialog = QDialog(self)
        dialog.setWindowTitle(copy["derive_unknown_title"])
        layout = QVBoxLayout(dialog)
        body = QLabel(
            copy["derive_unknown_body"].format(
                run_id=run_id,
                count=unknown_count,
            )
        )
        body.setWordWrap(True)
        layout.addWidget(body)
        hint = QLabel(copy["derive_dialog_hint"])
        hint.setWordWrap(True)
        layout.addWidget(hint)

        exclude_radio = QRadioButton(copy["derive_exclude_option"])
        exclude_radio.setChecked(True)
        retry_radio = QRadioButton(copy["derive_retry_option"])
        group = QButtonGroup(dialog)
        group.addButton(exclude_radio)
        group.addButton(retry_radio)
        layout.addWidget(exclude_radio)
        layout.addWidget(retry_radio)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        buttons.addWidget(cancel_btn)
        confirm_btn = QPushButton(copy["derive_button"])
        confirm_btn.setObjectName("primary_btn")
        confirm_btn.clicked.connect(dialog.accept)
        buttons.addWidget(confirm_btn)
        layout.addLayout(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        if retry_radio.isChecked():
            return {"retry_unknown": True}
        return {"exclude_unknown": True}

    def _on_apply_sync_translation(self) -> None:
        if self._current_work_mode() != WorkMode.SYNC_TRANSLATION:
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["unsupported_title"],
                SYNC_ACTION_DIALOG_COPY["switch_to_sync"],
            )
            return
        run_id = self.sync_translation_page.preview_run_id()
        if not run_id:
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["apply_unavailable_title"],
                SYNC_ACTION_DIALOG_COPY["apply_unavailable_body"],
            )
            return

        history_recovery = self.sync_translation_page.history_recovery_pending
        if history_recovery:
            title = yes_text = DURABLE_SYNC_RUN_COPY["rag_recovery_button"]
            question = f"{DURABLE_SYNC_RUN_COPY['rag_recovery_confirm']}\n\n运行 ID：{run_id}"
        else:
            title = SYNC_ACTION_DIALOG_COPY["apply_confirm_title"]
            yes_text = SYNC_ACTION_DIALOG_COPY["apply_confirm_yes"]
            question = SYNC_ACTION_DIALOG_COPY["apply_confirm_body"].format(run_id=run_id)
        reply = message_box_question(
            self,
            title,
            question,
            yes_text=yes_text,
            no_text=SYNC_ACTION_DIALOG_COPY["apply_confirm_no"],
            default="no",
        )
        if reply != "yes":
            return

        if not history_recovery:
            self._mark_revision_corpus_doctor_report_stale()
        self._clear_log_view()
        self._show_workbench_log_drawer()
        workflow = SyncTranslationWorkflow.apply_run(run_id, history_recovery_pending=history_recovery)
        self._begin_translation_workflow(
            workflow,
            log_heading=(
                DURABLE_SYNC_RUN_COPY["rag_recovery_running"]
                if history_recovery else SYNC_ACTION_DIALOG_COPY["apply_log_heading"]
            ),
            status_tab=_BATCH_STAGE_EXECUTE,
        )

    def _on_resume_durable_sync(self) -> None:
        """Query the latest durable run and resume or check it when appropriate."""
        if self._current_work_mode() != WorkMode.SYNC_TRANSLATION:
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["unsupported_title"],
                SYNC_ACTION_DIALOG_COPY["switch_to_sync"],
            )
            return
        if self._task_running or self._cli_runner_is_active():
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["running_title"],
                SYNC_ACTION_DIALOG_COPY["stop_or_wait"],
            )
            return
        if not self.state.get_game_root():
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["resume_no_project_title"],
                SYNC_ACTION_DIALOG_COPY["resume_no_project_body"],
            )
            return
        if not self._confirm_unsaved_config_before_workflow():
            return
        if (
            self._translation_requires_doctor_check(WorkMode.SYNC_TRANSLATION)
            and not self._doctor_allows_translate_action()
        ):
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["resume_requires_doctor_title"],
                SYNC_ACTION_DIALOG_COPY["resume_requires_doctor_body"],
            )
            return
        if self._litellm_install_blocks_mode(WorkMode.SYNC_TRANSLATION):
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["resume_blocked_by_litellm_title"],
                SYNC_ACTION_DIALOG_COPY["resume_blocked_by_litellm_body"],
            )
            return

        self._clear_log_view()
        self._show_workbench_log_drawer()
        workflow = SyncTranslationWorkflow.resume_latest()
        self._begin_translation_workflow(
            workflow,
            log_heading=SYNC_ACTION_DIALOG_COPY["resume_log_heading"],
            status_tab=_BATCH_STAGE_EXECUTE,
        )

    def _on_pause_durable_sync(self) -> None:
        """Use a separate process so the translation worker can drain its receipts."""
        page = self.sync_translation_page
        run_id = page.run_id()
        runner = getattr(self, "_pause_runner", None)
        if not run_id or (runner and runner.is_active()):
            return
        runner = self._pause_runner = CliRunner(self)
        project = self.state.get_game_root()
        lines = []
        runner.stdout_line_ready.connect(lines.append)

        def finish(_code):
            if project != self.state.get_game_root() or run_id != page.run_id():
                return
            try:
                envelope = cli_contract.parse_result_envelope("\n".join(lines))
                result = envelope.get("result") or {}
                if not envelope["ok"] or result.get("run_id") != run_id:
                    raise ValueError
            except ValueError:
                self.statusBar().showMessage(DURABLE_SYNC_RUN_COPY["pause_failed"], 8000)
                return
            if not page.current_run_is_terminal() and not page.is_older_snapshot(result):
                page.set_run_snapshot(result, project_key=str(project or ""))
                page.set_workflow_facts(durable_sync_facts(result))

        runner.finished.connect(finish)
        runner.error.connect(lambda _msg: self.statusBar().showMessage(
            DURABLE_SYNC_RUN_COPY["pause_failed"], 8000))
        runner.run(self.state.get_batch_script_path(), [
            "sync-pause", run_id, "--output", "json", "--non-interactive",
        ])

    def _paused_resume_args(self, snapshot):
        from PySide6.QtWidgets import QDialogButtonBox
        from execution.sync_concurrency import MAX_SAFE_CONCURRENCY_LIMIT
        from execution.sync_run_budget import RUN_BUDGET_MAX_VALUE

        dialog = QDialog(self)
        dialog.setWindowTitle(DURABLE_SYNC_RUN_COPY["resume_limits"])
        form = QFormLayout(dialog)
        form.addRow(QLabel(snapshot["run_id"]))
        form.addRow(QLabel(DURABLE_SYNC_RUN_COPY["budget_usage"].format(**snapshot["budget_usage"])))
        form.addRow(QLabel("暂停期间仍计时。继续后可能产生费用，以下均为总上限。"))
        fields = {}
        for key, label, flag, maximum in (
            ("max_in_flight", "并发", "--max-in-flight", MAX_SAFE_CONCURRENCY_LIMIT),
            ("max_total_attempts_per_run", "尝试次数", "--max-total-attempts", RUN_BUDGET_MAX_VALUE),
            ("max_elapsed_seconds", "时限（秒）", "--max-elapsed-seconds", RUN_BUDGET_MAX_VALUE),
        ):
            spin = QSpinBox(dialog)
            spin.setRange(1, maximum)
            spin.setValue(int(snapshot["policy"][key]))
            form.addRow(label, spin)
            fields[flag] = (spin, spin.value())
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        args = ["--pause-generation", str(snapshot["dispatch_control"]["generation"])]
        for flag, (spin, original) in fields.items():
            if spin.value() != original:
                args.extend([flag, str(spin.value())])
        return args

    def _on_cancel_durable_sync(self) -> None:
        """Explicitly cancel a non-terminal durable run (never implicit on stop)."""
        if self._current_work_mode() != WorkMode.SYNC_TRANSLATION:
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["unsupported_title"],
                SYNC_ACTION_DIALOG_COPY["switch_to_sync"],
            )
            return
        page = getattr(self, "sync_translation_page", None)
        run_id = page.run_id() if page is not None else ""
        if not run_id or page.current_run_is_terminal():
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["cancel_unavailable_title"],
                SYNC_ACTION_DIALOG_COPY["cancel_unavailable_body"],
            )
            return
        if self._task_running or self._cli_runner_is_active():
            message_box_information(
                self,
                SYNC_ACTION_DIALOG_COPY["cancel_requires_stop_title"],
                SYNC_ACTION_DIALOG_COPY["cancel_requires_stop_body"],
            )
            return

        reply = message_box_question(
            self,
            SYNC_ACTION_DIALOG_COPY["cancel_confirm_title"],
            SYNC_ACTION_DIALOG_COPY["cancel_confirm_body"].format(run_id=run_id),
            yes_text=SYNC_ACTION_DIALOG_COPY["cancel_confirm_yes"],
            no_text=SYNC_ACTION_DIALOG_COPY["cancel_confirm_no"],
            default="no",
        )
        if reply != "yes":
            return

        self._clear_log_view()
        self._show_workbench_log_drawer()
        workflow = SyncTranslationWorkflow.cancel_run(run_id)
        self._begin_translation_workflow(
            workflow,
            log_heading=SYNC_ACTION_DIALOG_COPY["cancel_log_heading"],
            status_tab=_BATCH_STAGE_EXECUTE,
        )

    def _on_apply_revision(self) -> None:
        spec = work_mode_spec(self._current_work_mode())
        if not self._uses_revision_writeback(spec.mode):
            message_box_information(
                self,
                REVISION_WRITEBACK_DIALOG_COPY["unsupported_title"],
                REVISION_WRITEBACK_DIALOG_COPY["unsupported_body"],
            )
            return

        summary = self._current_writeback_summary()
        if not summary.can_apply:
            message_box_information(
                self,
                REVISION_WRITEBACK_DIALOG_COPY["blocked_title"],
                summary.message or REVISION_WRITEBACK_DIALOG_COPY["blocked_fallback"],
            )
            return

        confirm_lines = [
            REVISION_WRITEBACK_DIALOG_COPY["confirm_intro"],
            REVISION_WRITEBACK_DIALOG_COPY["confirm_backup"],
            "",
            *summary.facts,
        ]
        reply = message_box_question(
            self,
            REVISION_WRITEBACK_DIALOG_COPY["confirm_title"],
            "\n".join(confirm_lines),
            yes_text=REVISION_WRITEBACK_DIALOG_COPY["confirm_yes"],
            no_text=REVISION_WRITEBACK_DIALOG_COPY["confirm_no"],
            default="no",
        )
        if reply != "yes":
            return

        manifest_path = summary.manifest_path or self._writeback_manifest_path
        if not manifest_path:
            message_box_information(
                self,
                REVISION_WRITEBACK_DIALOG_COPY["no_manifest_title"],
                REVISION_WRITEBACK_DIALOG_COPY["no_manifest"],
            )
            return

        self._mark_revision_corpus_doctor_report_stale()
        self._clear_log_view()
        self._show_workbench_log_drawer()
        self._focus_workbench_status_tab(_BATCH_STAGE_RESULT)
        self._set_writeback_summary(
            running_writeback_summary(
                manifest_path=manifest_path,
                heading=REVISION_WRITEBACK_DIALOG_COPY["running_heading"],
                message=REVISION_WRITEBACK_DIALOG_COPY["running_message"],
            )
        )
        args = machine_output_args(["apply-revisions", manifest_path])
        command_label = f"gemini_translate_batch.py {' '.join(args)}"

        self._append_log(
            f"=== {REVISION_WRITEBACK_DIALOG_COPY['log_prefix']}：{command_label} ===\n"
        )
        self._start_cli_command(
            CommandKind.APPLY_REVISION,
            self.state.get_batch_script_path(),
            args,
        )

    def _update_revision_writeback_from_preview(
        self,
        output: str,
        exit_code: int,
        manifest_path: str,
    ) -> None:
        resolved_manifest_path = manifest_path or self._manifest_path_from_sync_revision_output(
            output
        )
        already_applied = False
        if resolved_manifest_path:
            try:
                loaded = self.state.load_manifest_file(resolved_manifest_path)
                already_applied = bool(loaded.get("revision_applied_at"))
            except ValueError:
                pass
        summary = summarize_revision_writeback_from_preview_output(
            output,
            exit_code,
            manifest_path=resolved_manifest_path,
            already_applied=already_applied,
        )
        self._set_writeback_summary(summary)
        self._refresh_diagnostics_context()
        if summary.status not in {"idle", "running", "stale"}:
            if self._workflow_status_page() is None:
                self._focus_workbench_status_tab(_BATCH_STAGE_RESULT)

    @staticmethod
    def _manifest_path_from_sync_revision_output(output: str) -> str:
        import re
        from pathlib import Path

        match = re.search(r"^Sync revision run:\s*(.+?)\s*$", output, re.MULTILINE)
        if not match:
            return ""
        return str(Path(match.group(1).strip()) / "manifest.json")

    # --- Runner callbacks & command dispatch ---

    def _command_dispatcher(self) -> CommandDispatcher:
        """Return (lazily creating for test stubs) the MainWindow command registry."""
        dispatcher = self.__dict__.get("_command_dispatcher_instance")
        if dispatcher is None:
            dispatcher = self._build_command_dispatcher()
            self._command_dispatcher_instance = dispatcher
        return dispatcher

    def _task_state(self) -> TaskState:
        """Return explicit task execution & action state (lazily built for stubs)."""
        state = self.__dict__.get("_task_state_instance")
        if state is None:
            state = TaskState()
            self.__dict__["_task_state_instance"] = state
        return state

    def _set_start_action_enabled(self, enabled: bool) -> None:
        value = bool(enabled)
        self._task_state().can_start = value
        translate_btn = getattr(self, "translate_btn", None)
        if translate_btn is not None:
            translate_btn.setEnabled(value)

    def _task_controllers(self) -> TaskControllerRegistry:
        """Return (lazily creating for test stubs) the work-mode TaskControllers."""
        registry = self.__dict__.get("_task_controllers_instance")
        if registry is None:
            registry = self._build_task_controllers()
            self._task_controllers_instance = registry
        return registry

    def _stop_bootstrap_eta_timer(self) -> None:
        timer = getattr(self, "_bootstrap_progress_eta_timer", None)
        if timer is not None:
            timer.stop()

    def _stop_doctor_timeout_timer(self) -> None:
        timer = getattr(self, "_doctor_timeout_timer", None)
        if timer is not None:
            timer.stop()

    def _build_task_controllers(self) -> TaskControllerRegistry:
        """Instantiate the 5 work-mode TaskControllers sharing CommandDispatcher."""
        dispatcher = self._command_dispatcher()
        return TaskControllerRegistry(
            batch=BatchTaskController(
                dispatcher,
                page_getter=lambda: getattr(self, "batch_translation_page", None),
                on_clear_completed_snapshot=lambda: self._clear_completed_manifest_snapshot(),
            ),
            sync=SyncTaskController(
                dispatcher,
                page_getter=lambda: getattr(self, "sync_translation_page", None),
                on_stop_durable_poll=lambda: self._stop_durable_status_poll(
                    preserve_identity=False
                ),
            ),
            keyword=KeywordTaskController(
                dispatcher,
                page_getter=lambda: getattr(self, "keywords_page", None),
            ),
            revision=RevisionTaskController(
                dispatcher,
                page_getter=lambda: getattr(self, "revision_page", None),
            ),
            bootstrap=BootstrapTaskController(
                dispatcher,
                page_getter=lambda: getattr(self, "context_library_page", None),
                on_stop_eta_timer=self._stop_bootstrap_eta_timer,
                on_stop_doctor_timer=self._stop_doctor_timeout_timer,
            ),
        )

    def _on_workflow_progress_line(self, text: str) -> None:
        self._workflow_progress = update_workflow_progress_from_line(
            text,
            self._workflow_progress,
        )
        self._schedule_progress_ui_flush()

    def _on_bootstrap_progress_line(self, kind: CommandKind, text: str) -> None:
        if self._bootstrap_progress is not None:
            self._bootstrap_progress = update_bootstrap_progress_from_line(
                text,
                self._bootstrap_progress,
            )
        if kind == CommandKind.BOOTSTRAP_RAG:
            self._workflow_progress = update_workflow_progress_from_line(
                text,
                self._workflow_progress,
            )
        self._schedule_progress_ui_flush()

    def _on_doctor_runner_error(self, message: str) -> None:
        self._doctor_process_error = message

    def _build_command_dispatcher(self) -> CommandDispatcher:
        """Build the declarative registry for all runner-backed MainWindow commands."""
        return CommandDispatcher(
            (
                CommandSpec(
                    kind=CommandKind.TRANSLATION_WORKFLOW,
                    capture_stdout=True,
                    error_channel="stdout",
                    on_line=self._on_workflow_progress_line,
                    on_flush_progress=self._apply_workflow_progress_ui,
                    on_error=lambda _msg: self._stop_durable_status_poll(
                        preserve_identity=True
                    ),
                    on_finished=lambda code, _buf: self._on_workflow_step_finished(code),
                    stop_label="停止",
                    shell_status="任务运行中",
                ),
                CommandSpec(
                    kind=CommandKind.PROJECT_ANALYSIS_WORKFLOW,
                    capture_stdout=True,
                    error_channel="stdout",
                    buffer_key=CommandKind.TRANSLATION_WORKFLOW,
                    on_line=self._on_workflow_progress_line,
                    on_flush_progress=self._apply_workflow_progress_ui,
                    on_finished=lambda code, _buf: self._on_workflow_step_finished(code),
                    stop_label="停止分析",
                    shell_status="任务运行中",
                ),
                CommandSpec(
                    kind=CommandKind.APPLY,
                    capture_stdout=True,
                    error_channel="stdout",
                    on_finished=self._finish_apply_command,
                ),
                CommandSpec(
                    kind=CommandKind.RECHECK,
                    capture_stdout=True,
                    error_channel="stdout",
                    on_finished=self._finish_recheck_command,
                ),
                CommandSpec(
                    kind=CommandKind.DOCTOR,
                    capture_stdout=True,
                    on_error=self._on_doctor_runner_error,
                    on_finished=lambda code, _buf: self._finish_doctor_command(code),
                    stop_label="停止检查",
                    shell_status="环境检查中",
                ),
                CommandSpec(
                    kind=CommandKind.TRANSLATE_PREFLIGHT,
                    capture_stdout=True,
                    on_finished=self._finish_translate_preflight_command,
                ),
                CommandSpec(
                    kind=CommandKind.SYNC_DERIVE_PREVIEW,
                    capture_stdout=True,
                    on_finished=self._finish_sync_derive_preview_command,
                ),
                CommandSpec(
                    kind=CommandKind.SUGARCUBE_BATCH,
                    capture_stdout=True,
                    on_finished=lambda _code, _buf: self._finish_sugarcube_batch_operation(),
                ),
                CommandSpec(
                    kind=CommandKind.SUGARCUBE_KEYWORDS,
                    capture_stdout=True,
                    on_finished=lambda _code, _buf: self._finish_sugarcube_keyword_screen(),
                ),
                CommandSpec(
                    kind=CommandKind.REVIEW_KEYWORDS,
                    capture_stdout=True,
                    capture_lines=True,
                    on_finished=self._finish_review_keywords_command,
                ),
                CommandSpec(
                    kind=CommandKind.SUGARCUBE_MACRO_DRAFT,
                    on_finished=self._finish_sugarcube_macro_draft_command,
                ),
                CommandSpec(
                    kind=CommandKind.PROFILE_PROBE,
                    capture_lines=True,
                    on_finished=self._finish_profile_probe_command,
                ),
                CommandSpec(
                    kind=CommandKind.PROFILE_MODELS,
                    capture_lines=True,
                    on_finished=self._finish_profile_models_command,
                ),
                CommandSpec(
                    kind=CommandKind.PROBE,
                    capture_lines=True,
                    error_channel="lines",
                    on_finished=self._finish_probe_command,
                ),
                CommandSpec(
                    kind=CommandKind.COMPARE_VARIANTS,
                    capture_lines=True,
                    error_channel="lines",
                    on_error=lambda _msg: self._cleanup_compare_variants_temp_file(),
                    on_shutdown=self._cleanup_compare_variants_temp_file,
                    on_finished=self._finish_compare_variants_command,
                ),
                CommandSpec(
                    kind=CommandKind.SPLIT,
                    capture_lines=True,
                    error_channel="lines",
                    on_finished=self._finish_split_command,
                ),
                CommandSpec(
                    kind=CommandKind.REPAIR,
                    capture_lines=True,
                    error_channel="lines",
                    on_finished=self._finish_repair_command,
                ),
                CommandSpec(
                    kind=CommandKind.APPLY_REVISION,
                    capture_stdout=True,
                    capture_lines=True,
                    on_finished=self._finish_apply_revision_command,
                ),
                CommandSpec(
                    kind=CommandKind.BUILD_RETRY,
                    capture_lines=True,
                    error_channel="lines",
                    on_finished=self._finish_build_retry_command,
                ),
                CommandSpec(
                    kind=CommandKind.BOOTSTRAP_RAG,
                    capture_lines=True,
                    error_channel="lines",
                    on_line=lambda text: self._on_bootstrap_progress_line(
                        CommandKind.BOOTSTRAP_RAG, text
                    ),
                    on_flush_progress=self._apply_bootstrap_progress_ui,
                    on_finished=lambda code, buf: self._finish_bootstrap_command(
                        CommandKind.BOOTSTRAP_RAG, code, buf
                    ),
                    stop_label="停止预建",
                    shell_status="预建中",
                ),
                CommandSpec(
                    kind=CommandKind.BOOTSTRAP_SOURCE_INDEX,
                    capture_lines=True,
                    error_channel="lines",
                    on_line=lambda text: self._on_bootstrap_progress_line(
                        CommandKind.BOOTSTRAP_SOURCE_INDEX, text
                    ),
                    on_flush_progress=self._apply_bootstrap_progress_ui,
                    on_finished=lambda code, buf: self._finish_bootstrap_command(
                        CommandKind.BOOTSTRAP_SOURCE_INDEX, code, buf
                    ),
                    stop_label="停止预建",
                    shell_status="预建中",
                ),
                CommandSpec(
                    kind=CommandKind.BOOTSTRAP_WORK,
                    capture_lines=True,
                    error_channel="lines",
                    on_line=self._on_workflow_progress_line,
                    on_flush_progress=self._apply_workflow_progress_ui,
                    on_finished=self._finish_bootstrap_work_command,
                    stop_label="停止准备",
                    shell_status="准备工作目录中",
                ),
                CommandSpec(
                    kind=CommandKind.GENERATE_TEMPLATE,
                    capture_lines=True,
                    error_channel="lines",
                    on_finished=self._finish_generate_template_command,
                    stop_label="停止生成",
                    shell_status="生成模板中",
                ),
                CommandSpec(
                    kind=CommandKind.PROJECT_ANALYSIS_BUILD_STRUCTURE,
                    on_finished=lambda code, buf: self._finish_project_analysis_action_command(
                        "项目结构构建", code, buf
                    ),
                    stop_label="停止构建",
                ),
                CommandSpec(
                    kind=CommandKind.PROJECT_ANALYSIS_GENERATE,
                    on_finished=lambda code, buf: self._finish_project_analysis_action_command(
                        "项目摘要生成", code, buf
                    ),
                    stop_label="停止生成",
                ),
                CommandSpec(
                    kind=CommandKind.PROJECT_ANALYSIS_PUBLISH,
                    on_finished=lambda code, buf: self._finish_project_analysis_action_command(
                        "项目摘要启用", code, buf
                    ),
                ),
                CommandSpec(
                    kind=CommandKind.PROJECT_ANALYSIS_UNPUBLISH,
                    on_finished=lambda code, buf: self._finish_project_analysis_action_command(
                        "项目摘要停用", code, buf
                    ),
                ),
            )
        )

    def _on_cli_stdout_line_ready(self, text: str):
        """Collect command results without GUI startup or stderr diagnostics."""
        self._command_dispatcher().handle_stdout_line(
            self._active_command,
            text,
        )

    def _on_cli_stderr_line_ready(self, text: str) -> None:
        if self._is_doctor_active():
            self._append_log(text)

    def _on_cli_line_ready(self, text: str):
        if self._is_doctor_active() or self._doctor_stop_reason == "discarded":
            # Machine stdout can be large; show only stderr diagnostics.
            return
        self._command_dispatcher().handle_line(
            self._active_command,
            text,
        )
        self._append_log(text)

    def _schedule_progress_ui_flush(self) -> None:
        self._workflow_progress_dirty = True
        timer = getattr(self, "_progress_flush_timer", None)
        if timer is None:
            self._flush_throttled_progress_ui()
            return
        if not timer.isActive():
            timer.start()

    def _flush_throttled_progress_ui(self) -> None:
        if not self._workflow_progress_dirty:
            return
        self._workflow_progress_dirty = False
        self._command_dispatcher().flush_progress(
            self._active_command
        )

    def _clear_log_view(self) -> None:
        pending = getattr(self, "_pending_log_lines", None)
        if pending is not None:
            pending.clear()
        self._pending_log_content_present = False
        self._diagnostics_log_content_present = False
        timer = getattr(self, "_log_flush_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
        if hasattr(self, "log_view"):
            self._diagnostics_log_document_update = True
            try:
                self.log_view.clear()
            finally:
                self._diagnostics_log_document_update = False
            self._update_diagnostics_log_content_state()
        if not self._task_running:
            self._restore_diagnostics_splitter_idle()

    def _append_log(self, text: str) -> None:
        line = text.rstrip("\n")
        if not line:
            return
        pending = getattr(self, "_pending_log_lines", None)
        timer = getattr(self, "_log_flush_timer", None)
        if pending is None or timer is None:
            if hasattr(self, "log_view"):
                had_content = self._diagnostics_log_has_content()
                scrollbar = self.log_view.verticalScrollBar()
                previous_value = scrollbar.value()
                was_at_end = previous_value >= max(scrollbar.maximum() - 1, 0)
                self._diagnostics_log_document_update = True
                try:
                    self.log_view.append(line)
                finally:
                    self._diagnostics_log_document_update = False
                if line.strip():
                    self._diagnostics_log_content_present = True
                if was_at_end:
                    self._scroll_log_views_to_end()
                else:
                    scrollbar.setValue(min(previous_value, scrollbar.maximum()))
                if had_content != self._diagnostics_log_has_content():
                    self._update_diagnostics_log_content_state()
            return
        had_content = self._diagnostics_log_has_content()
        pending.append(line)
        if line.strip():
            self._pending_log_content_present = True
        if had_content != self._diagnostics_log_has_content():
            self._update_diagnostics_log_content_state()
        if not timer.isActive():
            timer.start()

    def _flush_pending_log_lines(self) -> None:
        pending = getattr(self, "_pending_log_lines", [])
        if not pending or not hasattr(self, "log_view"):
            self._pending_log_lines = []
            self._pending_log_content_present = False
            self._update_diagnostics_log_content_state()
            return
        had_content = self._diagnostics_log_has_content()
        lines = pending
        self._pending_log_lines = []
        if self._pending_log_content_present:
            self._diagnostics_log_content_present = True
        self._pending_log_content_present = False
        scrollbar = self.log_view.verticalScrollBar()
        previous_value = scrollbar.value()
        was_at_end = previous_value >= max(scrollbar.maximum() - 1, 0)
        self._diagnostics_log_document_update = True
        try:
            self.log_view.append("\n".join(lines))
        finally:
            self._diagnostics_log_document_update = False
        if was_at_end:
            self._scroll_log_views_to_end()
        else:
            scrollbar.setValue(min(previous_value, scrollbar.maximum()))
        if had_content != self._diagnostics_log_has_content():
            self._update_diagnostics_log_content_state()

    def _start_cli_command(
        self,
        command: CommandKind | str,
        script_path: str | Path,
        args: list[str],
    ) -> bool:
        """Start one CLI command and keep task chrome coherent on rejection."""
        if self._shutdown_requested or self._shutdown_confirmation_active:
            return False
        if self._cli_runner_is_active():
            # Preserve the existing command owner. ``run`` emits the canonical
            # user-facing rejection and its False return is consumed here.
            return self.runner.run(script_path, args) is True

        terminal_generation = int(
            getattr(self, "_runner_terminal_generation", 0)
        )
        resolved = self._command_dispatcher().begin(command)
        self._active_command = resolved if resolved is not None else command
        self._set_task_running(True)
        started = self.runner.run(script_path, args)
        if started is not False:
            # run() clears the previous process's stop flag; project that new
            # owner after startup so a resumed task does not look stopped.
            self._sync_revision_page_controls()
            # Some lightweight test runners predate the bool contract and
            # return None; only an explicit False means the start was rejected.
            return True

        # ``CliRunner`` can emit ``finished`` synchronously on a rejected start.
        # The callback owns any resulting workflow/command state; do not roll it
        # back from this older stack frame.
        if int(getattr(self, "_runner_terminal_generation", 0)) != terminal_generation:
            return False
        if self._cli_runner_is_active():
            return False
        self._active_command = ""
        self._set_task_running(False)
        return False

    def _set_task_running(self, running: bool):
        task_state = self._task_state()
        was_running = bool(task_state.running)
        task_state.running = bool(running)
        if running and not was_running and not self._diagnostics_splitter_user_adjusted:
            if self._diagnostics_log_panel_visible:
                # The panel is already on screen (the user peeked at an empty
                # log, or the previous task left it open): still give a starting
                # task the running balance once.
                self._set_diagnostics_splitter_context_ratio(
                    _DIAGNOSTICS_RUNNING_CONTEXT_RATIO,
                    animate=True,
                )
            else:
                self._set_diagnostics_log_panel_visible(True, active_task=True)
        # Project explicit stop availability from TaskState.can_stop before
        # recomputing resume availability and syncing shortcuts.
        self.kill_btn.setEnabled(task_state.can_stop)
        if hasattr(self, "kill_btn"):
            self.kill_btn.setText(self._task_stop_button_label() if running else "停止")
        spec = work_mode_spec(self._current_work_mode())
        project_switch_enabled = not running
        if hasattr(self, "select_btn"):
            self.select_btn.setEnabled(project_switch_enabled)
        if hasattr(self, "global_browse_project_btn"):
            self.global_browse_project_btn.setEnabled(project_switch_enabled)
        if hasattr(self, "global_switch_project_btn"):
            self.global_switch_project_btn.setEnabled(project_switch_enabled)
        # Use __dict__ so task-running gates never force-build 设置 · 项目列表.
        panel = self.__dict__.get("_games_registry_panel")
        if panel is not None:
            # Browse/filter stay usable; only switch/mutate paths are gated.
            set_gate = getattr(panel, "set_host_task_running", None)
            if callable(set_gate):
                set_gate(running)
            else:
                panel.setEnabled(not running)
        go_workspace = self._settings_widget("settings_go_workspace_btn")
        if go_workspace is not None:
            # Settings entry stays openable; workspace switch is gated in-panel.
            go_workspace.setEnabled(True)
        # Doctor does not freeze shell/context browsing; keep nav usable.
        if hasattr(self, "workbench_nav"):
            self.workbench_nav.setEnabled(not self._context_switching_locked())
        self._set_shell_nav_task_lock(running)
        self._sync_doctor_prep_button_chrome()
        self._sync_doctor_coverage_buttons(running=running)
        self._sync_bootstrap_prep_button_chrome()
        api_btn = self._settings_widget("api_btn")
        if api_btn is not None:
            api_btn.setEnabled(not running)
        bootstrap_ready = self._bootstrap_task_ready(spec)
        self._set_start_action_enabled(
            self._translate_button_enabled(
                spec=spec,
                bootstrap_ready=bootstrap_ready,
                running=running,
            )
        )
        resume_available = (
            (False, "任务运行中。") if running else self._resume_task_available()
        )
        self._update_resume_btn_enabled(
            running=running,
            resume_available=resume_available,
        )
        self._update_split_submit_btn(running=running)
        self._sync_settings_action_bar_enabled(task_running=running)
        coordinator = getattr(self, "_settings_coordinator", None)
        if coordinator is not None:
            coordinator.set_task_running(running)
        writeback_summary = self._current_writeback_summary()
        self.apply_btn.setEnabled(
            not running
            and writeback_summary.can_apply
            and not self._uses_revision_writeback()
        )
        if hasattr(self, "apply_revision_btn"):
            self.apply_revision_btn.setEnabled(
                not running
                and self._uses_revision_writeback()
                and writeback_summary.can_apply
            )
        self._update_writeback_action_buttons(writeback_summary, running=running)
        self._update_probe_btn_enabled(running=running)
        self._update_compare_variants_btn_enabled(running=running)
        self._update_keyword_merge_btn_enabled(running=running)
        self._update_split_btn_enabled(running=running)
        # Task pages only show stop chrome for page-owned jobs, not doctor.
        page_running = self._task_page_running_chrome()
        self._sync_sync_translation_page_controls(running=page_running)
        self._sync_batch_translation_page_controls(running=page_running)
        self._sync_keywords_page_controls(running=page_running)
        self._sync_revision_page_controls(running=page_running)
        # Context-library actions only need task chrome here. Status collection can
        # scan every script, so lifecycle completions refresh it explicitly.
        if hasattr(self, "context_library_page"):
            self.context_library_page.set_task_running(
                page_running,
                self._active_command,
            )
        self._sync_task_shortcuts()
        self._reflow_button_bars()
        self._sync_workbench_empty_states(resume_available=resume_available)
        self._refresh_shell_status()
        # After a workbench/diagnostics task finishes, ease splitter back to idle.
        if was_running and not running:
            self._restore_diagnostics_splitter_idle()

    def _sync_task_shortcuts(self) -> None:
        """Project task shortcut enablement from explicit TaskState."""
        shortcuts = self._task_state().shortcut_states()
        if hasattr(self, "_doctor_shortcut"):
            self._doctor_shortcut.setEnabled(shortcuts.doctor)
        if hasattr(self, "_translate_shortcut"):
            self._translate_shortcut.setEnabled(shortcuts.translate)
        if hasattr(self, "_kill_shortcut"):
            self._kill_shortcut.setEnabled(shortcuts.kill)
        if hasattr(self, "_save_config_shortcut"):
            self._save_config_shortcut.setEnabled(shortcuts.save_config)

    def _resolved_stage_target_fact(self, mode: WorkMode | None = None) -> str:
        """Describe the actual resolved ModelProfile/strategy for this stage."""

        selected_mode = mode or self._current_work_mode()
        cache_key = (
            selected_mode,
            str(self.state.get_game_root() or ""),
            self._stage_target_profile_override(selected_mode),
        )
        cached = self._resolved_stage_fact_cache.get(cache_key)
        if cached is not None:
            return cached
        value = self._compute_resolved_stage_target_fact(selected_mode)
        self._resolved_stage_fact_cache[cache_key] = value
        return value

    def _stage_target_profile_override(self, mode: WorkMode) -> str:
        if mode in {WorkMode.BATCH_TRANSLATION, WorkMode.SYNC_TRANSLATION}:
            return self._selected_translation_profile_id()
        return ""

    def _compute_resolved_stage_target_fact(self, selected_mode: WorkMode) -> str:
        """Resolve the selected command's route using the same checks as startup."""
        stage = _RESOLVED_STAGE_BY_WORK_MODE.get(selected_mode)
        if not stage:
            return ""
        config = self.state.load_translator_config()
        if not isinstance(config, Mapping) or "model_routing" not in config:
            return ""
        section = config["model_routing"]
        if not isinstance(section, Mapping):
            return TRANSLATION_TARGET_COPY["resolved_stage_error"].format(
                error=TRANSLATION_TARGET_COPY["resolved_stage_invalid_section"],
            )
        from providers.model_routing_reader import (
            primary_profile_override,
            read_explicit_final_review_plan,
            require_entrypoint_strategy,
            section_custom_providers,
        )

        execution = _RESOLVED_STAGE_EXECUTION_BY_WORK_MODE[selected_mode]
        try:
            plan = read_explicit_final_review_plan(config) if selected_mode == WorkMode.FINAL_REVIEW else None
            if plan is None:
                with primary_profile_override(self._stage_target_profile_override(selected_mode)):
                    plan = model_profile.resolve_routing_plan_from_runtime(
                        model_routing_config=section, sync_backend="", execution=execution,
                    )
                require_entrypoint_strategy(plan, execution=execution, stages=(stage,))
            issues = model_profile.validate_routing_plan(
                plan, stages=(stage,), custom_providers=section_custom_providers(section),
            )
        except (ValueError, TypeError, OverflowError) as exc:
            issue = model_profile.routing_resolution_issue(exc, stage=stage)
            return TRANSLATION_TARGET_COPY["resolved_stage_error"].format(error=issue.message)
        if issues:
            return TRANSLATION_TARGET_COPY["resolved_stage_error"].format(error=issues[0].message)
        route = plan.routes.get(stage)
        profile = plan.profiles.get(route.profile_id) if route is not None else None
        if route is None or profile is None:
            return TRANSLATION_TARGET_COPY["resolved_stage_unavailable"]
        strategy = route.strategy.value
        explicit = route.source in {
            model_profile.ROUTE_SOURCE_STAGE_CONFIG,
            model_profile.ROUTE_SOURCE_EXPLICIT,
        }
        return TRANSLATION_TARGET_COPY["resolved_stage"].format(
            label=profile.label or profile.id,
            model=TRANSLATION_TARGET_COPY["resolved_stage_model_suffix"].format(model=profile.model),
            strategy=TRANSLATION_TARGET_COPY["strategy_labels"].get(strategy, strategy),
            origin=TRANSLATION_TARGET_COPY[
                "resolved_stage_origin_explicit" if explicit else "resolved_stage_origin_inherited"
            ],
        )

    def _set_workflow_summary(
        self,
        status: str,
        heading: str,
        message: str,
        facts: list[str] | None = None,
    ):
        facts = [
            fact for fact in (facts or [])
            if not fact.startswith(TRANSLATION_TARGET_COPY["resolved_stage_prefix"])
        ]
        resolved_fact = self._resolved_stage_target_fact()
        if resolved_fact and resolved_fact not in facts:
            facts.append(resolved_fact)
        self._workflow_heading_text = heading
        page = self._workflow_status_page()
        if page is not None and callable(getattr(page, "set_workflow_status", None)):
            page.set_workflow_status(status, heading, message, list(facts or []))
        else:
            self.workflow_status_label.set_status(status, heading)
            self.workflow_message_label.setText(message)
            self.workflow_facts_label.setText("\n".join(facts or []))
        self._update_resume_btn_text()
        resume_available = self._resume_task_available()
        self._update_resume_btn_enabled(resume_available=resume_available)
        self._sync_batch_translation_page_controls()
        self._sync_keywords_page_controls()
        self._sync_revision_page_controls()
        self._sync_workbench_empty_states(resume_available=resume_available)
        self._sync_layout_sizes()

    def _set_workflow_update(self, update: WorkflowUpdate):
        override_step_key = update.timeline_step_key
        if self._workflow is not None:
            current_step = self._workflow.current_step()
            step_key = override_step_key or (current_step.key if current_step else self.timeline.current_step_key)
            self.timeline.set_current_step(step_key, update.status)
        else:
            self.timeline.set_current_step(override_step_key or self.timeline.current_step_key, update.status)
        self._set_workflow_summary(
            update.status,
            update.heading,
            update.message,
            update.facts,
        )

    def _run_workflow_current_step(self):
        if self._shutdown_confirmation_active:
            # The current process may finish inside the close dialog's nested
            # event loop. Preserve the workflow so cancelling close can resume it.
            self._workflow_step_deferred_for_close_confirmation = (
                self._workflow is not None
            )
            return
        if self._shutdown_requested:
            self._workflow_step_deferred_for_close_confirmation = False
            self._active_command = ""
            self._workflow = None
            self._set_task_running(False)
            self._clear_workflow_progress_ui()
            return
        self._workflow_step_deferred_for_close_confirmation = False
        if self._workflow is not None:
            step = self._workflow.current_step()
            if step is not None:
                self.timeline.setVisible(True)
                self.timeline.set_current_step(step.key, "running")
        if self._workflow is None:
            self._set_task_running(False)
            return

        step = self._workflow.current_step()
        if step is None:
            self._set_task_running(False)
            self._active_command = ""
            self._workflow = None
            self._clear_workflow_progress_ui()
            return

        facts = []
        if self._workflow.manifest_path:
            facts.append(format_manifest_path_fact(self._workflow.manifest_path))
        self._workflow_progress_base_facts = list(facts)
        self._workflow_progress_run_id = str(self._workflow.manifest_path or "")
        self._progress_stopping = False
        progress_kind = self._workflow_progress_kind_for_step(step)
        self._workflow_progress = (
            create_workflow_progress_state(progress_kind)
            if progress_kind
            else None
        )
        self._command_dispatcher().clear_buffer(CommandKind.TRANSLATION_WORKFLOW)
        self._set_workflow_summary("running", step.heading, step.message, facts)
        self._apply_workflow_progress_ui()
        if isinstance(self._workflow, SyncTranslationWorkflow) and step.key in {
            "sync-start",
            "sync-derive",
        }:
            sync_page = getattr(self, "sync_translation_page", None)
            if sync_page is not None and callable(
                getattr(sync_page, "set_run_preparing", None)
            ):
                sync_page.set_run_preparing(
                    project_key=str(self.state.get_game_root() or ""),
                    run_id=str(getattr(self._workflow, "run_id", "") or ""),
                )
        if step.script_basename == "gemini_translate.py":
            script_path = self.state.get_sync_script_path()
        else:
            script_path = self.state.get_batch_script_path()
        args_text = " ".join(step.args)
        command_label = f"{step.script_basename} {args_text}".strip()
        self._append_log(f"\n=== {step.heading}：{command_label} ===\n")
        args = self._durable_status_launch_args(step)
        started = self._start_cli_command(self._active_command, script_path, args)
        if started:
            self._maybe_start_durable_status_poll(step)
        elif args is not step.args:
            self._durable_status_identity_dir = None

    def _current_writeback_summary(self) -> WritebackSummary:
        return getattr(self, "_writeback_summary", idle_writeback_summary())

    def _on_writeback_info_bar_action(self) -> None:
        if self._task_state().running:
            return
        action_kind = getattr(self, "_writeback_info_bar_action_kind", "")
        if action_kind == "open_check_issues":
            self._open_check_issues()
        elif action_kind == "recheck":
            self._on_recheck_writeback()

    def _update_writeback_info_bar(
        self,
        summary: WritebackSummary,
        *,
        running: bool,
    ) -> WritebackInfoBarState:
        info_bar = getattr(self, "writeback_info_bar", None)
        if info_bar is None:
            return WritebackInfoBarState(visible=False)
        manifest = None
        state = getattr(self, "state", None)
        if summary.manifest_path and state is not None:
            try:
                manifest = state.load_manifest_file(summary.manifest_path)
            except (OSError, ValueError):
                manifest = None
        bar_state = build_writeback_info_bar_state(summary, manifest=manifest)
        if not bar_state.visible:
            self._writeback_info_bar_action_kind = ""
            info_bar.setVisible(False)
            return bar_state

        self._writeback_info_bar_action_kind = bar_state.action_kind
        action_enabled = self._task_state().writeback_info_bar_action_enabled(
            bar_state.action_kind,
            running=running,
        )
        show_action = bool(bar_state.action_label) and action_enabled

        info_bar.set_content(
            bar_state.message,
            title=bar_state.title,
            tone=bar_state.tone,
            action_text=bar_state.action_label if show_action else "",
            action_enabled=action_enabled,
        )
        info_bar.setVisible(True)
        return bar_state

    def _set_writeback_summary(self, summary: WritebackSummary) -> None:
        self._writeback_summary = summary
        self._writeback_manifest_path = summary.manifest_path
        page = self._workflow_status_page()
        if page is not None and callable(getattr(page, "set_writeback_status", None)):
            # Keep the captured workflow heading aligned with the writeback
            # message/facts for pages without a separate writeback surface.
            # Sync keywords keep their extraction progress when writeback is idle.
            if self._current_work_mode() != WorkMode.SYNC_KEYWORD_EXTRACTION or summary.status != 'idle':
                self._workflow_heading_text = summary.heading
                page.set_writeback_status(summary)
        else:
            self.writeback_status_label.set_status(summary.status, summary.heading)
        running = self._task_state().running
        self._update_writeback_action_buttons(
            summary,
            running=running,
        )
        bar_state = self._update_writeback_info_bar(
            summary,
            running=running,
        )
        self.writeback_status_label.setVisible(not bar_state.visible)
        self.writeback_key_facts.setText("　·　".join(summary.key_facts))
        self.writeback_key_facts.setVisible(bool(summary.key_facts))
        self.writeback_details.setAccessibleDescription(
            "\n".join((*summary.key_facts, WRITEBACK_SUMMARY_COPY["scroll_hint"]))
        )
        # The danger banner already contains the full message. Keep backup and
        # delivery guidance for allowed results, and leave confirmation facts intact.
        lines = [fact for fact in summary.facts if fact not in summary.key_facts]
        if summary.message and not (bar_state.visible and bar_state.tone == "danger"):
            lines.insert(0, summary.message)
        details = "\n".join(lines)
        if self.writeback_details.toPlainText() != details:
            self.writeback_details.setPlainText(details)
        self.writeback_details.setVisible(bool(details))
        self._sync_batch_translation_page_controls()
        self._sync_keywords_page_controls()
        self._sync_revision_page_controls()
        if not running:
            self.apply_btn.setEnabled(
                summary.can_apply and not self._uses_revision_writeback()
            )
            if hasattr(self, "apply_revision_btn"):
                self.apply_revision_btn.setEnabled(
                    self._uses_revision_writeback() and summary.can_apply
                )
        self._refresh_shell_status()
        self._sync_layout_sizes()

    def _update_writeback_from_check(
        self,
        output: str,
        exit_code: int,
        manifest_path: str,
    ) -> None:
        already_applied = False
        if manifest_path:
            try:
                manifest = self.state.load_manifest_file(manifest_path)
                already_applied = bool(manifest.get("applied_at"))
            except ValueError:
                pass
        try:
            envelope = cli_contract.parse_result_envelope(output)
        except ValueError:
            envelope = None
        if envelope is not None:
            summary = summarize_check_envelope(
                envelope,
                exit_code,
                manifest_path=manifest_path,
                already_applied=already_applied,
            )
        else:
            summary = summarize_check_output(
                output,
                exit_code,
                manifest_path=manifest_path,
                already_applied=already_applied,
            )
        self._set_writeback_summary(summary)
        self._refresh_diagnostics_context()
        if summary.status not in {"idle", "running", "stale"}:
            self._focus_workbench_status_tab(_BATCH_STAGE_RESULT)

    def _set_doctor_summary(
        self,
        summary: DoctorSummary,
        *,
        resume_available: tuple[bool, str] | None = None,
    ) -> None:
        self._readiness_doctor_summary = summary
        if summary.status in {"idle", "running", "stale"}:
            self._readiness_doctor_report = None
            self._readiness_doctor_identity = None
            self._readiness_doctor_error = ""
            self._invalidate_task_readiness()
        self._doctor_summary_mode = summary.mode
        self._doctor_summary_status = summary.status
        self.doctor_status_label.set_status(summary.status, summary.heading)
        self._sync_readiness_display()
        self._sync_doctor_coverage_buttons()
        self._update_translate_button_label()
        spec = work_mode_spec(self._current_work_mode())
        task_state = self._task_state()
        running = task_state.running
        page_running = task_state.page_running_chrome
        bootstrap_ready = self._bootstrap_task_ready(spec)
        self._set_start_action_enabled(
            self._translate_button_enabled(
                spec=spec,
                bootstrap_ready=bootstrap_ready,
                running=running,
            )
        )
        self._sync_sync_translation_page_controls(running=page_running)
        self._sync_batch_translation_page_controls(running=page_running)
        self._sync_keywords_page_controls(running=page_running)
        self._sync_revision_page_controls(running=page_running)
        self._sync_task_shortcuts()
        # When resume_available is provided (including cold-start False), skip
        # _resume_task_available's manifest history walk.
        self._sync_workbench_empty_states(resume_available=resume_available)
        self._sync_layout_sizes()

    def _readiness_project_identity(self) -> str | None:
        """Bind presentation to saved project settings, never log their contents."""
        from foundation.project_context_settings import load_project_context_settings

        try:
            root = str(self.state.get_game_root() or "")
            config = self.state.load_translator_config()
            flags = load_project_context_settings(root)
            credentials = self.state.get_api_key_status()
            from engine_adapters.project_config import mv_material_revision
            material = mv_material_revision(config, getattr(self.state, 'config_path', 'translator_config.json'))
            encoded = json.dumps([root, config, flags, credentials, material], sort_keys=True, ensure_ascii=False).encode("utf-8")
        except (OSError, ValueError, TypeError):
            return None
        return hashlib.sha256(encoded).hexdigest()

    def _readiness_task_identity(self, *, project_identity: str | None = None) -> tuple:
        target = getattr(self, "_translation_target", {}) or {}
        return (
            project_identity or self._readiness_project_identity(),
            self._current_work_mode(),
            str(target.get("profile_id") or ""),
            str(target.get("strategy") or ""),
            getattr(self, "_readiness_task_generation", 0),
        )

    def _invalidate_task_readiness(self) -> None:
        self._readiness_task_generation = getattr(self, "_readiness_task_generation", 0) + 1
        if getattr(self, "_readiness_preflight_status", "idle") != "idle":
            self._readiness_preflight_status = "stale"
            self._readiness_preflight_payload = None

    def _sync_readiness_display(self) -> None:
        """Render two pages from owned evidence; never update execution gates."""
        if not hasattr(self, "doctor_message_label"):
            return
        summary = getattr(self, "_readiness_doctor_summary", idle_summary())
        report = getattr(self, "_readiness_doctor_report", None)
        status = getattr(self, "_readiness_preflight_status", "idle")
        bound = getattr(self, "_readiness_doctor_identity", None)
        identity = self._readiness_project_identity() if bound is not None or status != "idle" else None
        if bound is not None and (identity is None or identity != bound):
            summary = stale_summary()
            self._readiness_doctor_summary = summary
            self._readiness_doctor_report = None
            self._readiness_doctor_identity = None
            self._readiness_doctor_error = ""
            report = None
            self._invalidate_task_readiness()
        completed = bool(report is not None and self._doctor_check_completed)
        key_count = self.state.get_api_key_status()[0] if completed else None
        overview = doctor_overview(summary, report, completed=completed, api_key_count=key_count)
        self.doctor_status_label.set_status(summary.status, summary.heading)
        # Work/template preparation shares this surface, but is not doctor
        # evidence. Keep its own result visible without claiming a fresh scan.
        preparation_result = report is None and bool(summary.mode)
        self.doctor_message_label.setText(summary.message if preparation_result else overview.message)
        primary_facts = summary.facts if preparation_result else [overview.counts, *overview.attention]
        self.doctor_facts_label.setText("\n".join(primary_facts))
        details = list(overview.details)
        if getattr(self, "_readiness_doctor_error", ""):
            details.append(self._readiness_doctor_error)
        self._set_doctor_detail_facts(details)
        if hasattr(self, 'doctor_coverage_action_row'):
            self.doctor_coverage_action_row.setVisible(
                summary.mode not in {'mv_setup_required', 'engine_mismatch'})
        for key, button in getattr(self, "_doctor_settings_buttons", {}).items():
            button.setVisible(key in overview.settings)
            button.setEnabled(not self._task_running)
        if hasattr(self, "doctor_settings_row"):
            self.doctor_settings_row.setVisible(bool(overview.settings))
        if status != "idle" and getattr(self, "_readiness_preflight_identity", None) != self._readiness_task_identity(project_identity=identity):
            status = "stale"
            self._readiness_preflight_status = status
            self._readiness_preflight_payload = None
        project_line = overview.message if self.state.get_game_root() else READINESS_COPY["empty"]
        lines = [project_line]
        if completed:
            lines.append(overview.counts)
        lines.append(preflight_line(status, getattr(self, "_readiness_preflight_payload", None)))
        if self._current_work_mode() == WorkMode.BATCH_TRANSLATION and self._active_project_engine() == 'sugarcube':
            lines.append(SUGARCUBE_BATCH_COPY['work_mode'])
        elif not self._engine_allows_work_mode(self._current_work_mode()):
            lines.append(READINESS_COPY["project_unavailable"])
        elif not self._translation_target_is_runnable():
            lines.append(READINESS_COPY["unsupported"])
        elif self._task_running:
            lines.append(READINESS_COPY["busy"])
        lines.append(READINESS_COPY["writeback"])
        for section in (getattr(self, "_translation_target_sections", {}) or {}).values():
            section.set_readiness_summary("\n".join(lines), details="\n".join(overview.attention))

    def _on_runner_error(self, message: str):
        if self._doctor_stop_reason == "discarded":
            return
        self._append_log(message)
        active_command = self._active_command
        self._command_dispatcher().handle_error(active_command, message)
        if self._is_doctor_active():
            return
        self._reveal_log_for_active_context()
        self.statusBar().showMessage("任务运行失败，请查看运行日志。", 6000)

    def _on_finished(self, exit_code: int):
        self._runner_terminal_generation = int(
            getattr(self, "_runner_terminal_generation", 0)
        ) + 1
        if self._doctor_stop_reason == "discarded":
            self._doctor_stop_reason = ""
            return
        self._append_log(f"\n[进程已结束，退出码：{exit_code}]")
        if self._is_doctor_active():
            self._finish_doctor_command(exit_code)
            return
        active_command = self._active_command
        if self._shutdown_requested:
            self._command_dispatcher().handle_shutdown(active_command)
            self._durable_status_identity_dir = None
            self._active_command = ""
            self._workflow = None
            self._set_task_running(False)
            return
        if not self._command_dispatcher().handle_finished(active_command, exit_code):
            self._set_task_running(False)

    def _finish_apply_command(self, exit_code: int, buf: CommandOutputBuffer) -> None:
        self._invalidate_manifest_caches(self._writeback_manifest_path or None)
        apply_output = buf.stdout_text()
        try:
            envelope = cli_contract.parse_result_envelope(apply_output)
        except ValueError:
            envelope = None
        if envelope is not None:
            summary = summarize_apply_envelope(
                envelope,
                exit_code,
                manifest_path=self._writeback_manifest_path,
            )
        else:
            summary = summarize_apply_output(
                apply_output,
                exit_code,
                manifest_path=self._writeback_manifest_path,
            )
        apply_export_mode = self._active_apply_export_mode or 'apply'
        self._set_writeback_summary(summary)
        self._refresh_diagnostics_context()
        if exit_code == 0:
            self._refresh_workflow_from_latest_manifest()
            if apply_export_mode != EXPORT_ONLY_MODE:
                self._handle_post_apply_registry_sync()
        self._active_command = ""
        self._active_apply_export_mode = ""
        self._set_task_running(False)
        if exit_code == 0:
            if apply_export_mode == EXPORT_ONLY_MODE:
                self.statusBar().showMessage("翻译文件导出完成。", 6000)
            elif apply_export_mode == APPLY_EXPORT_MODE:
                self.statusBar().showMessage("写回并导出完成。", 6000)
            else:
                self.statusBar().showMessage("翻译写回完成。", 6000)
        else:
            self.statusBar().showMessage("操作失败，请查看诊断日志。", 8000)

    def _finish_recheck_command(self, exit_code: int, buf: CommandOutputBuffer) -> None:
        manifest_path = self._writeback_manifest_path
        self._invalidate_manifest_caches(manifest_path or None)
        self._update_writeback_from_check(
            buf.stdout_text(),
            exit_code,
            manifest_path,
        )
        self._active_command = ""
        self._set_task_running(False)
        if exit_code == 0:
            self._refresh_workflow_from_latest_manifest()
        if exit_code != 0:
            self.statusBar().showMessage("重新检查失败，请查看诊断日志。", 8000)
        else:
            summary = self._current_writeback_summary()
            if summary.status == "safe":
                self.statusBar().showMessage("重新检查完成，当前可写回。", 6000)
            elif summary.status == "warn":
                self.statusBar().showMessage("重新检查完成，仍需处理问题。", 6000)
            elif summary.status == "block":
                self.statusBar().showMessage("重新检查完成，当前禁止写回。", 6000)
            else:
                self.statusBar().showMessage("重新检查完成。", 6000)

    def _finish_sugarcube_macro_draft_command(
        self,
        exit_code: int,
        _buf: CommandOutputBuffer,
    ) -> None:
        draft_path, self._sugarcube_macro_draft_path = self._sugarcube_macro_draft_path, ''
        self._active_command = ''
        self._set_task_running(False)
        if exit_code == 0:
            self._open_sugarcube_macro_draft(generate=False, draft_path=draft_path)
        else:
            message_box_warning(
                self,
                SUGARCUBE_MACRO_COPY['title'],
                SUGARCUBE_MACRO_COPY['generate_failed'],
            )

    def _finish_translate_preflight_command(
        self,
        exit_code: int,
        buf: CommandOutputBuffer,
    ) -> None:
        pending = self._pending_translation_start or {}
        requested_identity = pending.get("readiness_identity")
        if requested_identity is not None and requested_identity != self._readiness_task_identity():
            self._pending_translation_start = None
            self._active_command = ""
            self._set_task_running(False)
            self._sync_readiness_display()
            return
        output = buf.stdout_text()
        try:
            envelope = cli_contract.parse_result_envelope(output)
        except ValueError:
            envelope = None
        payload: dict[str, object] = {}
        envelope_status = ""
        if envelope is not None and envelope.get("ok"):
            envelope_status = str(envelope.get("status") or "")
            raw_result = envelope.get("result")
            payload = dict(raw_result) if isinstance(raw_result, Mapping) else {}
        if pending.get("offline_batch"):
            self._pending_translation_start = None
            self._active_command = ""
            self._set_task_running(False)
            message_box_information(
                self, TRANSLATION_PREFLIGHT_COPY["sugarcube_batch_title"],
                self._format_translation_preflight_facts(payload)
                if payload else TRANSLATION_PREFLIGHT_COPY["failed_message"],
            )
            return
        self._readiness_preflight_identity = self._readiness_task_identity()
        self._readiness_preflight_status = (
            "failed" if exit_code != 0
            else "blocked" if envelope_status == "blocked" or payload.get("status") == "blocked"
            else str(payload.get("status") or envelope_status or "failed") if payload
            else "failed"
        )
        self._readiness_preflight_payload = payload or None
        self._active_command = ""
        self._set_task_running(False)
        if not payload:
            self._pending_translation_start = None
            message_box_information(
                self,
                TRANSLATION_PREFLIGHT_COPY["blocked_title"],
                TRANSLATION_PREFLIGHT_COPY["failed_message"],
            )
            return
        facts = self._format_translation_preflight_facts(payload)
        if (
            envelope_status == "blocked"
            or str(payload.get("status") or "") == "blocked"
        ):
            from execution.sync_run_budget import is_only_segmentable_budget_blocked

            if (
                str(payload.get("strategy") or "") == "sync"
                and is_only_segmentable_budget_blocked(payload)
            ):
                reply = message_box_question(
                    self,
                    TRANSLATION_PREFLIGHT_COPY["segmented_title"],
                    TRANSLATION_PREFLIGHT_COPY["segmented_message"].format(facts=facts),
                    yes_text=TRANSLATION_PREFLIGHT_COPY["segmented_confirm_yes"],
                    no_text=TRANSLATION_PREFLIGHT_COPY["segmented_confirm_no"],
                    default="no",
                )
                if reply != "yes":
                    self._pending_translation_start = None
                    self.statusBar().showMessage(
                        TRANSLATION_PREFLIGHT_COPY["cancel_hint"],
                        4000,
                    )
                    return
                pending["allow_segmented_run"] = True
                expected_identity = pending.get("readiness_identity")
                QTimer.singleShot(
                    0,
                    lambda: self._start_translation_workflow_now(expected_identity=expected_identity),
                )
                return
            self._pending_translation_start = None
            message_box_information(
                self,
                TRANSLATION_PREFLIGHT_COPY["blocked_title"],
                TRANSLATION_PREFLIGHT_COPY["blocked_message"].format(facts=facts),
            )
            return
        reply = message_box_question(
            self,
            TRANSLATION_PREFLIGHT_COPY["title"],
            facts + "\n\n" + TRANSLATION_PREFLIGHT_COPY["confirm_question"],
            yes_text=TRANSLATION_PREFLIGHT_COPY["confirm_yes"],
            no_text=TRANSLATION_PREFLIGHT_COPY["confirm_no"],
            default="yes",
        )
        if reply != "yes":
            self._pending_translation_start = None
            self.statusBar().showMessage(
                TRANSLATION_PREFLIGHT_COPY["cancel_hint"],
                4000,
            )
            return
        # Defer the next QProcess start until the runner's finished
        # callback has returned; starting it re-entrantly inside that
        # signal is not safe for every runner implementation.
        expected_identity = pending.get("readiness_identity")
        QTimer.singleShot(
            0,
            lambda: self._start_translation_workflow_now(expected_identity=expected_identity),
        )

    def _finish_profile_probe_command(
        self,
        exit_code: int,
        buf: CommandOutputBuffer,
    ) -> None:
        output = buf.lines_text()
        try:
            envelope = cli_contract.parse_result_envelope(output)
        except ValueError:
            envelope = None
        page = self._profiles_page()
        if envelope is not None and envelope.get("ok"):
            raw_result = envelope.get("result")
            report = dict(raw_result) if isinstance(raw_result, Mapping) else {}
            report.setdefault("status", str(envelope.get("status") or ""))
            if page is not None:
                page.set_probe_report(report)
            self.statusBar().showMessage(
                f"能力探测完成：{report.get('status') or 'unknown'}",
                6000,
            )
        else:
            code = ""
            if envelope is not None:
                error = envelope.get("error")
                if isinstance(error, Mapping):
                    code = str(error.get("code") or "")
            if page is not None:
                page.set_probe_error(code or f"exit_{exit_code}")
            self.statusBar().showMessage(
                "能力探测失败，请查看诊断与运行日志。",
                8000,
            )
        if page is not None:
            page.set_probe_running(False)
        self._active_command = ""
        self._set_task_running(False)
        self._refresh_diagnostics_context()

    def _finish_profile_models_command(
        self,
        exit_code: int,
        buf: CommandOutputBuffer,
    ) -> None:
        output = buf.lines_text()
        try:
            envelope = cli_contract.parse_result_envelope(output)
        except ValueError:
            envelope = None
        page = self._profiles_page()
        if envelope is not None and envelope.get("ok"):
            raw_result = envelope.get("result")
            result = dict(raw_result) if isinstance(raw_result, Mapping) else {}
            if page is not None:
                source = str(result.get("source") or "")
                source_label = MODEL_CATALOG_SOURCE_LABELS.get(
                    source, source or "供应商模型列表"
                )
                page.set_model_catalog(
                    result.get("models") or (),
                    source=source_label,
                    profile_id=str(
                        result.get("profile_id")
                        or self._profile_models_profile_id
                    ),
                    connection_id=self._profile_models_connection_id,
                )
            self.statusBar().showMessage(
                f"模型目录完成：{int(result.get('count') or 0)} 个模型",
                6000,
            )
        else:
            code = ""
            if envelope is not None:
                error = envelope.get("error")
                if isinstance(error, Mapping):
                    code = str(error.get("code") or "")
            if page is not None:
                page.set_model_catalog_error(
                    code or f"exit_{exit_code}",
                    profile_id=self._profile_models_profile_id,
                    connection_id=self._profile_models_connection_id,
                )
            self.statusBar().showMessage(
                "模型目录拉取失败，仍可手动输入模型 ID。",
                8000,
            )
        self._profile_models_profile_id = ""
        self._profile_models_connection_id = ""
        if page is not None:
            page.set_model_catalog_running(False)
        self._active_command = ""
        self._set_task_running(False)
        self._refresh_diagnostics_context()

    def _finish_probe_command(self, exit_code: int, buf: CommandOutputBuffer) -> None:
        manifest_path, manifest = self._current_diagnostics_manifest()
        probe_summary = summarize_probe_output(
            buf.lines_text(),
            exit_code,
            manifest_path=manifest_path,
        )
        base_context = build_diagnostics_context(
            engine=self._active_project_engine(),
            latest_manifest_path=manifest_path or None,
            manifest=manifest,
            batch_script_path=str(self.state.get_batch_script_path()),
            logs_dir=str(self.state.get_logs_dir()),
            python_exe=sys.executable,
            submit_max_cost=self._submit_max_cost_from_config(),
            game_root=str(self.state.get_game_root() or ""),
        )
        self._set_diagnostics_context(
            probe_summary_to_diagnostics_context(probe_summary, base_context)
        )
        self._active_command = ""
        self._set_task_running(False)
        if probe_summary.status == "ok":
            self.statusBar().showMessage("样本试跑通过。", 6000)
        elif probe_summary.status == "warn":
            self.statusBar().showMessage("样本试跑完成，但需关注部分结果。", 6000)
        elif probe_summary.status == "failed":
            self.statusBar().showMessage("样本试跑失败，请查看诊断日志。", 8000)
        else:
            self.statusBar().showMessage("样本试跑已结束。", 6000)

    def _finish_compare_variants_command(
        self,
        exit_code: int,
        buf: CommandOutputBuffer,
    ) -> None:
        manifest_path, manifest = self._current_diagnostics_manifest()
        ab_summary = summarize_compare_variants_output(
            buf.lines_text(),
            exit_code,
            manifest_path=manifest_path,
            variant_names=self._compare_variants_names,
        )
        base_context = build_diagnostics_context(
            engine=self._active_project_engine(),
            latest_manifest_path=manifest_path or None,
            manifest=manifest,
            batch_script_path=str(self.state.get_batch_script_path()),
            logs_dir=str(self.state.get_logs_dir()),
            python_exe=sys.executable,
            submit_max_cost=self._submit_max_cost_from_config(),
            game_root=str(self.state.get_game_root() or ""),
        )
        self._set_diagnostics_context(
            ab_experiment_summary_to_diagnostics_context(ab_summary, base_context)
        )
        self._active_command = ""
        self._set_task_running(False)
        if ab_summary.status == "ok":
            if ab_summary.dry_run:
                self.statusBar().showMessage("翻译 A/B 试跑完成。", 6000)
            else:
                self.statusBar().showMessage("翻译 A/B 对比完成。", 6000)
        elif ab_summary.status == "failed":
            self.statusBar().showMessage("翻译 A/B 对比失败，请查看诊断日志。", 8000)
        elif ab_summary.status == "warn":
            self.statusBar().showMessage("翻译 A/B 对比完成，但需关注部分结果。", 6000)
        else:
            self.statusBar().showMessage("翻译 A/B 对比已结束。", 6000)
        self._cleanup_compare_variants_temp_file()

    def _finish_split_command(self, exit_code: int, buf: CommandOutputBuffer) -> None:
        manifest_path, _manifest = self._current_diagnostics_manifest()
        split_summary = summarize_split_output(
            buf.lines_text(),
            exit_code,
            manifest_path=manifest_path,
        )
        latest_manifest_path = split_summary.latest_manifest_path or manifest_path
        context_manifest_path = (
            split_summary.source_manifest_path or manifest_path
        )
        context_manifest = self._load_diagnostics_manifest(
            context_manifest_path or None
        )
        base_context = build_diagnostics_context(
            engine=self._active_project_engine(),
            latest_manifest_path=latest_manifest_path or None,
            manifest=context_manifest,
            batch_script_path=str(self.state.get_batch_script_path()),
            logs_dir=str(self.state.get_logs_dir()),
            python_exe=sys.executable,
            submit_max_cost=self._submit_max_cost_from_config(),
            game_root=str(self.state.get_game_root() or ""),
        )
        self._set_diagnostics_context(
            split_summary_to_diagnostics_context(split_summary, base_context)
        )
        self._active_command = ""
        self._set_task_running(False)
        if split_summary.status == "ok":
            latest_manifest = self._load_diagnostics_manifest(
                latest_manifest_path or None
            )
            self._refresh_workflow_from_latest_manifest(
                latest_manifest=latest_manifest_path or None,
                manifest=latest_manifest,
            )
            self._refresh_split_status_ui(
                manifest_path=context_manifest_path or manifest_path,
                manifest=context_manifest,
            )
            self.statusBar().showMessage(
                f"拆分完成，已生成 {len(split_summary.child_manifest_paths or [])} 个子包。",
                8000,
            )
        elif split_summary.status == "unchanged":
            self.statusBar().showMessage("当前翻译包无需拆分。", 6000)
        elif split_summary.status == "failed":
            self.statusBar().showMessage("拆分翻译包失败，请查看诊断日志。", 8000)
        else:
            self.statusBar().showMessage("拆分翻译包已结束。", 6000)

    def _finish_repair_command(self, exit_code: int, buf: CommandOutputBuffer) -> None:
        manifest_path = self._writeback_manifest_path
        manifest = self._load_diagnostics_manifest(manifest_path or None)
        output_text = buf.lines_text()
        parsed_output = parse_repair_output(output_text)
        report_path = parsed_output.get("report_path")
        parsed = summarize_repair_output(
            output_text,
            exit_code,
            report_path=report_path if isinstance(report_path, str) else "",
            manifest_path=manifest_path or "",
        )
        base_context = build_diagnostics_context(
            engine=self._active_project_engine(),
            latest_manifest_path=manifest_path or None,
            manifest=manifest,
            batch_script_path=str(self.state.get_batch_script_path()),
            logs_dir=str(self.state.get_logs_dir()),
            python_exe=sys.executable,
            submit_max_cost=self._submit_max_cost_from_config(),
            game_root=str(self.state.get_game_root() or ""),
        )
        self._set_diagnostics_context(
            repair_summary_to_diagnostics_context(parsed, base_context)
        )
        self._active_command = ""
        self._set_task_running(False)
        if parsed.status == "ok":
            self.statusBar().showMessage(
                "同步修补完成；建议点击「重新检查」。",
                8000,
            )
            message_box_information(
                self,
                "同步修补完成",
                "修补已写入翻译文件。请在「批量翻译 · 结果」的「问题处理」中"
                "点击「重新检查」更新检查结果，"
                "显示「可写回」后再决定是否写入项目。",
            )
        elif parsed.status == "warn":
            self.statusBar().showMessage(
                "同步修补部分完成；请查看摘要并重新检查。",
                8000,
            )
        elif parsed.status == "failed":
            self.statusBar().showMessage("同步修补失败，请查看诊断日志。", 8000)
        else:
            self.statusBar().showMessage("同步修补已结束。", 6000)

    def _finish_apply_revision_command(
        self,
        exit_code: int,
        buf: CommandOutputBuffer,
    ) -> None:
        revision_output = buf.lines_text()
        try:
            envelope = cli_contract.parse_result_envelope(buf.stdout_text())
        except ValueError:
            envelope = None
        if envelope is not None:
            summary = summarize_revision_apply_envelope(
                envelope,
                exit_code,
                manifest_path=self._writeback_manifest_path,
                output=revision_output,
            )
        else:
            summary = summarize_revision_apply_output(
                revision_output,
                exit_code,
                manifest_path=self._writeback_manifest_path,
            )
        self._set_writeback_summary(summary)
        self._refresh_diagnostics_context()
        self._active_command = ""
        self._set_task_running(False)
        if exit_code == 0:
            self.statusBar().showMessage("订正写回完成。", 6000)
        else:
            self.statusBar().showMessage("订正写回失败，请查看诊断日志。", 8000)

    def _finish_build_retry_command(
        self,
        exit_code: int,
        buf: CommandOutputBuffer,
    ) -> None:
        result = parse_build_retry_output(buf.lines_text(), exit_code)
        self._active_command = ""
        self._set_task_running(False)
        self._refresh_diagnostics_context()
        if result.status == "ok":
            parent_manifest = self._load_writeback_manifest()
            retry_path = ""
            if parent_manifest is not None:
                retry_path = existing_retry_manifest_path(parent_manifest)
            if not retry_path:
                retry_path = result.retry_manifest_path
            preview_result = "cancelled"
            if retry_path:
                preview_result = self._show_retry_preview(
                    retry_path,
                    start_followup_on_confirm=True,
                )
            if preview_result == "cancelled":
                self.statusBar().showMessage("补译包已生成，请先确认预览范围。", 6000)
        else:
            message_box_warning(self, result.heading, result.message)
            self.statusBar().showMessage(result.heading, 6000)

    def _finish_bootstrap_command(
        self,
        kind: CommandKind,
        exit_code: int,
        buf: CommandOutputBuffer,
    ) -> None:
        history = kind == CommandKind.BOOTSTRAP_RAG
        summarize = (
            summarize_rag_bootstrap_output
            if history
            else summarize_source_index_bootstrap_output
        )
        summary = summarize(buf.lines_text(), exit_code)
        self._set_workflow_from_bootstrap_summary(summary)
        self._active_command = ""
        self._set_task_running(False)
        retry_title = "batch_history_retry_title" if history else "source_index_retry_title"
        if (
            summary.confirmation_token and not getattr(self.runner, "stop_requested", False)
            and message_box_question(
                self, BOOTSTRAP_PROGRESS_COPY[retry_title],
                BOOTSTRAP_PROGRESS_COPY["batch_history_retry_message"],
                yes_text=DURABLE_SYNC_RUN_COPY["rag_retry_confirm"], no_text="取消", default="no",
            ) == "yes"
            and self._start_bootstrap_task(summary.kind, retry_token=summary.confirmation_token)
        ):
            return
        name = "预建记忆库" if history else "原文索引预建"
        if exit_code == 0 and summary.status == "ready":
            self.statusBar().showMessage(f"{name}完成。", 6000)
        elif exit_code == 0 or summary.status == "warning":
            self.statusBar().showMessage(f"{name}已结束，请查看摘要。", 6000)
        else:
            self.statusBar().showMessage(f"{name}失败，请查看诊断日志。", 8000)

    def _finish_bootstrap_work_command(
        self,
        exit_code: int,
        buf: CommandOutputBuffer,
    ) -> None:
        summary = summarize_work_bootstrap_output(buf.lines_text(), exit_code)
        game_root_update_failed = False
        if summary.status == "ready" and summary.work_dir:
            if not self._switch_game_root(summary.work_dir):
                game_root_update_failed = True
                summary = with_game_root_persist_warning(summary)
        self._set_doctor_summary(work_bootstrap_to_doctor_summary(summary))
        self._set_workflow_summary(
            summary.status,
            summary.heading,
            summary.message,
            summary.facts,
        )
        self._clear_workflow_progress_ui()
        self._active_command = ""
        self._set_task_running(False)
        if game_root_update_failed:
            self.statusBar().showMessage(
                "工作目录已复制，但项目路径未保存，请查看诊断日志。",
                8000,
            )
        elif exit_code == 0 and summary.status == "ready":
            self.statusBar().showMessage("工作目录已准备完成。", 6000)
        elif exit_code == 0:
            self.statusBar().showMessage("准备工作目录已结束，请查看摘要。", 6000)
        else:
            self.statusBar().showMessage("准备工作目录失败，请查看诊断日志。", 8000)

    def _finish_project_analysis_action_command(
        self,
        action_label: str,
        exit_code: int,
        _buf: CommandOutputBuffer,
    ) -> None:
        self._active_command = ""
        self._set_task_running(False)
        self._refresh_context_library_panel(running=False)
        if exit_code == 0:
            self.statusBar().showMessage(
                f"{action_label}完成；上下文库状态已更新。", 6000
            )
        else:
            self.statusBar().showMessage(
                f"{action_label}失败，请查看运行日志。", 8000
            )

    def _finish_generate_template_command(
        self,
        exit_code: int,
        buf: CommandOutputBuffer,
    ) -> None:
        summary = summarize_template_generation_output(buf.lines_text(), exit_code)
        self._set_doctor_summary(template_generation_to_doctor_summary(summary))
        self._set_workflow_summary(
            summary.status,
            summary.heading,
            summary.message,
            summary.facts,
        )
        self._active_command = ""
        self._set_task_running(False)
        if exit_code == 0 and summary.status == "ready":
            self.statusBar().showMessage(
                "翻译模板已生成，可以开始翻译。",
                6000,
            )
        elif exit_code == 0:
            self.statusBar().showMessage("翻译模板生成已结束，请查看摘要。", 6000)
        else:
            self.statusBar().showMessage("翻译模板生成失败，请查看诊断日志。", 8000)

    def _copy_keyword_report_dir_to_game_parent(self, report_dir: Path | str | None) -> None:
        if not report_dir:
            return
        game_root = self.state.get_game_root()
        if not game_root:
            return

        target_dir = game_root.parent / "extracted_keywords"
        source_dir = Path(report_dir)

        files_to_copy = [
            "keyword_candidates.jsonl",
            "keyword_candidates.md",
            "keyword_candidates_review.jsonl",
            "keyword_candidates_review.md",
            "keyword_chunk_summaries.jsonl",
            "keyword_chunk_summaries.md",
        ]

        copied_files = []
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            import shutil
            for filename in files_to_copy:
                src = source_dir / filename
                if src.exists():
                    dest = target_dir / filename
                    shutil.copy2(src, dest)
                    copied_files.append(filename)
            if copied_files:
                self._append_log(
                    f"\n[系统] 已将关键词提取报告复制一份至：{target_dir}\n"
                    f"复制的文件：{', '.join(copied_files)}\n"
                )
        except Exception as e:
            self._append_log(f"\n[系统警告] 复制关键词提取报告到游戏上级目录失败：{e}\n")

    def _copy_keyword_reports_to_game_parent(self, manifest_path: str) -> None:
        if not manifest_path:
            return
        self._copy_keyword_report_dir_to_game_parent(Path(manifest_path).parent)

    def _copy_sync_keyword_reports_to_game_parent(self, output: str) -> None:
        match = re.search(r"^Sync keyword run:\s*(.+?)\s*$", output, re.MULTILINE)
        if not match:
            return
        self._copy_keyword_report_dir_to_game_parent(match.group(1).strip())

    def _on_workflow_step_finished(self, exit_code: int):
        if self._workflow is None:
            self._active_command = ""
            self._set_task_running(False)
            return

        step_output = (
            self._command_dispatcher()
            .buffer_for(CommandKind.TRANSLATION_WORKFLOW)
            .stdout_text()
        )
        manifest_path = self._workflow.manifest_path
        self._invalidate_manifest_caches(manifest_path or None)

        current_step = self._workflow.current_step()
        step_key = current_step.key if current_step else ""

        restore_latest_manifest_path = getattr(self._workflow, "restore_latest_manifest_path", "")
        workflow = self._workflow
        is_sync_translation_workflow = isinstance(self._workflow, SyncTranslationWorkflow)
        if is_sync_translation_workflow and step_key in {"sync-start", "sync-derive"}:
            workflow.created_run_id = (
                self._read_created_durable_run_id()
                or str(self._durable_status_run_id or "").strip()
            )
            self._durable_status_identity_dir = None
        is_project_analysis_workflow = isinstance(self._workflow, ProjectAnalysisWorkflow)
        is_revision_corpus_export_workflow = isinstance(
            self._workflow,
            RevisionCorpusExportWorkflow,
        )
        is_revision_proposal_import_workflow = isinstance(
            self._workflow,
            RevisionProposalImportWorkflow,
        )
        is_revision_proposal_confirm_workflow = isinstance(
            self._workflow,
            RevisionProposalConfirmWorkflow,
        )
        is_revision_proposal_workflow = (
            is_revision_proposal_import_workflow
            or is_revision_proposal_confirm_workflow
        )
        current_operation_identity = ""
        if is_revision_proposal_import_workflow:
            current_operation_identity = self._current_revision_proposal_operation_identity(
                workflow.proposal_path,
                workflow.corpus_manifest_path,
            )
        elif is_revision_proposal_confirm_workflow:
            try:
                staged = revision_selection.load_staged_selection(
                    workflow.staged_selection_path
                )
                session = staged.get("session") if isinstance(staged, dict) else {}
                session = session if isinstance(session, dict) else {}
                current_operation_identity = self._current_revision_proposal_operation_identity(
                    str(session.get("proposal_path") or ""),
                    str(session.get("corpus_manifest_path") or ""),
                )
            except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
                current_operation_identity = ""
        if is_revision_corpus_export_workflow and not is_current_identity(
            workflow.operation_identity,
            self._current_revision_corpus_export_identity(),
        ):
            update = workflow.stale_update()
        elif is_revision_proposal_workflow and not is_current_identity(
            workflow.operation_identity,
            current_operation_identity,
        ):
            update = workflow.stale_update()
        else:
            update = workflow.complete_current_step(exit_code, step_output)
        if (
            isinstance(workflow, (FinalReviewWorkflow, ProjectAnalysisWorkflow))
            and workflow.review_retry.token and not self.runner.stop_requested
            and message_box_question(
                self, REVIEW_RETRY_COPY["title"], REVIEW_RETRY_COPY["question"],
                yes_text=REVIEW_RETRY_COPY["confirm"], no_text="取消", default="no",
            ) == "yes"
            and self._workflow is workflow
        ):
            update = workflow.review_retry.confirm()
        if (
            is_sync_translation_workflow and workflow.query_confirmation_token
            and not self.runner.stop_requested
            and message_box_question(
                self, DURABLE_SYNC_RUN_COPY["query_retry_title"], DURABLE_SYNC_RUN_COPY["query_retry_message"],
                yes_text=DURABLE_SYNC_RUN_COPY["query_retry_confirm"], no_text="取消", default="no",
            ) == "yes"
        ):
            update = workflow.confirm_query_retry()
        if (
            is_sync_translation_workflow and workflow.segmented_run_budget
            and not self.runner.stop_requested
        ):
            from execution.sync_run_budget import format_run_budget_detail_lines

            summary = "\n".join(format_run_budget_detail_lines(workflow.segmented_run_budget))
            if message_box_question(
                self,
                DURABLE_SYNC_RUN_COPY["segmented_retry_title"],
                DURABLE_SYNC_RUN_COPY["segmented_retry_message"].format(summary=summary),
                yes_text=DURABLE_SYNC_RUN_COPY["segmented_retry_confirm"],
                no_text="取消",
                default="no",
            ) == "yes":
                update = workflow.confirm_segmented_run()
        if (
            is_sync_translation_workflow and workflow.rag_confirmation_token
            and not self.runner.stop_requested
            and message_box_question(
                self, DURABLE_SYNC_RUN_COPY["rag_retry_title"], DURABLE_SYNC_RUN_COPY["rag_retry_message"],
                yes_text=DURABLE_SYNC_RUN_COPY["rag_retry_confirm"], no_text="取消", default="no",
            ) == "yes"
        ):
            update = workflow.confirm_rag_retry()
        if (
            self._uses_revision_writeback() and exit_code == -1
            and self.runner.stop_requested and update.status == "failed"
        ):
            update = WorkflowUpdate(
                status="stopped", heading="本机订正执行已停止",
                message=update.message, facts=update.facts,
                should_continue=False, timeline_step_key=update.timeline_step_key,
            )
        if is_revision_corpus_export_workflow:
            self._revision_corpus_export_result = workflow.result
            page = getattr(self, "revision_page", None)
            if page is not None:
                page.set_corpus_export_result(workflow.result)
        if is_revision_proposal_import_workflow:
            # A success envelope may arrive just before a stopped process exits.
            # Only publish candidates from a completed current import operation.
            self._revision_proposal_stage_result = (
                None if update.status in {"failed", "stopped", "stale"}
                else workflow.stage_result
            )
            page = getattr(self, "revision_page", None)
            if page is not None:
                page.set_proposal_stage_result(self._revision_proposal_stage_result)
        if is_sync_translation_workflow:
            snapshot = getattr(workflow, "run_snapshot", None)
            run_is_terminal = False
            if isinstance(snapshot, dict) and snapshot:
                snapshot_run_id = str(
                    snapshot.get("run_id") or getattr(workflow, "run_id", "") or ""
                ).strip()
                if snapshot_run_id:
                    self._durable_status_run_id = snapshot_run_id
                self.sync_translation_page.set_run_snapshot(
                    snapshot,
                    project_key=str(self.state.get_game_root() or ""),
                    run_dir=str(getattr(workflow, "run_dir", "") or ""),
                )
                if (step_key == "sync-status" and update.should_continue
                        and snapshot.get("run_status") == "paused"):
                    options = self._paused_resume_args(snapshot)
                    if options is None:
                        update = WorkflowUpdate(
                            status="waiting", heading=DURABLE_SYNC_RUN_COPY["paused"],
                            message=DURABLE_SYNC_RUN_COPY["pause_hint"], facts=update.facts,
                        )
                    else:
                        workflow.resume_args = options
                run_is_terminal = str(snapshot.get("run_status") or "") in {
                    "completed",
                    "completed_with_errors",
                    "failed",
                    "cancelled",
                }
            if not update.should_continue or run_is_terminal:
                # The executor no longer dispatches once the run is terminal;
                # keep the side poll from outliving the fact it reports.
                self._stop_durable_status_poll()
            if not update.should_continue:
                if step_key == "check":
                    history_recovery = bool(getattr(workflow, "history_recovery_pending", False))
                    if bool(getattr(workflow, "preview_ready", False)) or history_recovery:
                        self.sync_translation_page.set_durable_preview(
                            getattr(workflow, "run_id", ""),
                            check_manifest=getattr(workflow, "check_manifest", ""),
                            preview_html=getattr(workflow, "preview_html", ""),
                            history_recovery_pending=history_recovery,
                        )
                    else:
                        self.sync_translation_page.clear_preview(
                            already_applied=bool(getattr(workflow, "check_already_applied", False)),
                        )
                elif step_key == "apply" and update.status == "done":
                    self.sync_translation_page.clear_preview()
                elif step_key == "apply" and workflow.history_recovery_pending:
                    self.sync_translation_page.set_durable_preview(workflow.run_id, history_recovery_pending=True)

        if restore_latest_manifest_path and not update.should_continue:
            try:
                self.state.remember_latest_manifest_path(restore_latest_manifest_path)
            except ValueError as exc:
                self._append_log(f"[GUI] 无法恢复最新任务指针：{exc}")

        keyword_export_completed = step_key == "export-keywords" and exit_code == 0
        if keyword_export_completed:
            self._copy_keyword_reports_to_game_parent(manifest_path)
            exported_manifest = None
            state = getattr(self, "state", None)
            if state is not None:
                try:
                    exported_manifest = state.load_manifest_file(manifest_path)
                except ValueError:
                    exported_manifest = None
            exported_candidates = keyword_merge_candidates_path_from_manifest(
                manifest_path,
                exported_manifest,
            )
            if exported_candidates:
                self._remember_keyword_merge_candidates(exported_candidates)
        sync_keyword_completed = step_key == "sync-keywords" and exit_code == 0
        if sync_keyword_completed:
            self._copy_sync_keyword_reports_to_game_parent(step_output)
            sync_candidates = keyword_merge_candidates_path_from_sync_output(step_output)
            if sync_candidates:
                self._remember_keyword_merge_candidates(sync_candidates)

        checking_retry = (
            step_key == "check"
            and isinstance(workflow, TranslationWorkflow)
            and bool(workflow.retry_parent_manifest_path)
        )
        if not checking_retry and _workflow_output_updates_writeback(step_key, step_output):
            self._update_writeback_from_check(step_output, exit_code, manifest_path)
        if self._uses_revision_writeback() and (
            "Preview JSONL:" in step_output or "Preview Markdown:" in step_output
        ):
            self._update_revision_writeback_from_preview(
                step_output,
                exit_code,
                manifest_path,
            )
        if (
            is_revision_proposal_confirm_workflow
            and update.status == "done"
            and workflow.manifest_path
        ):
            self._writeback_manifest_path = workflow.manifest_path
            self._refresh_writeback_from_revision_manifest(workflow.manifest_path)
        archive_completed = (
            not is_project_analysis_workflow
            and not is_revision_corpus_export_workflow
            and not is_revision_proposal_workflow
            and not is_sync_translation_workflow
            and step_key != "sync-keywords"
            and not update.should_continue
            and update.status == "done"
        )
        last_sync_kw_progress = (
            self._workflow_progress
            if step_key == "sync-keywords"
            else None
        )
        last_sync_kw_manifest_path = str(getattr(workflow, "manifest_path", "") or "")
        if not archive_completed:
            self._set_workflow_update(update)
        self._clear_workflow_progress_ui()
        self._command_dispatcher().clear_buffer(CommandKind.TRANSLATION_WORKFLOW)
        self._refresh_diagnostics_context()
        if restore_latest_manifest_path:
            self._refresh_split_status_ui(manifest_path=restore_latest_manifest_path)

        if update.should_continue:
            self.statusBar().showMessage(update.heading, 3000)
            QTimer.singleShot(0, self._run_workflow_current_step)
            return

        self._active_command = ""
        self._workflow = None
        self._set_task_running(False)
        if (
            is_revision_proposal_import_workflow
            and workflow.stage_result is not None
            and update.status == "done"
            and workflow.can_open_selection()
        ):
            QTimer.singleShot(0, self._open_revision_proposal_selection)
        finish_spec = work_mode_spec(self._current_work_mode())
        if is_project_analysis_workflow:
            self._refresh_context_library_panel(running=False)
            if update.status == "done":
                QTimer.singleShot(0, self._show_project_analysis_review_dialog)
        if sync_keyword_completed and finish_spec.mode == WorkMode.SYNC_KEYWORD_EXTRACTION:
            self._refresh_workflow_from_latest_manifest()
        elif (
            not finish_spec.supports_translation_writeback
            and finish_spec.mode not in self._revision_writeback_modes()
            and not is_sync_translation_workflow
        ):
            if finish_spec.mode == WorkMode.KEYWORD_EXTRACTION and keyword_export_completed:
                self._refresh_writeback_from_latest_manifest()
            else:
                self._set_writeback_summary(
                    idle_writeback_summary_for_work_mode(finish_spec.mode)
                )
        if (
            not sync_keyword_completed
            and step_key == "sync-keywords"
            and finish_spec.mode == WorkMode.SYNC_KEYWORD_EXTRACTION
        ):
            self._restore_sync_keyword_progress_after_interrupt(
                last_sync_kw_progress,
                manifest_path=last_sync_kw_manifest_path,
                update_status=update.status,
            )
        if update.status == "failed":
            message = (
                "项目分析失败，请查看诊断与运行日志。"
                if is_project_analysis_workflow
                else "润色语料导出失败，请查看诊断与运行日志。"
                if is_revision_corpus_export_workflow
                else "润色提案候选处理失败，请查看诊断与运行日志。"
                if is_revision_proposal_workflow
                else "翻译任务失败，请查看诊断日志。"
            )
            self.statusBar().showMessage(message, 8000)
        elif update.status == "stopped":
            self.statusBar().showMessage(update.heading, 8000)
        elif update.status == "waiting":
            self.statusBar().showMessage("批量任务仍在处理，可稍后继续最新任务。", 8000)
            if not update.should_continue and finish_spec.mode in {
                WorkMode.BATCH_TRANSLATION,
                WorkMode.KEYWORD_EXTRACTION,
                WorkMode.REVISION,
                WorkMode.FINAL_REVIEW,
            }:
                self._apply_batch_remote_waiting_progress(
                    finish_spec.mode,
                    manifest_path=manifest_path,
                )
        elif archive_completed:
            self._viewing_completed_manifest = False
            self._refresh_workflow_from_latest_manifest()
            if manifest_path and update.batch_writeback_gate is not None:
                self._refresh_writeback_for_manifest_path(
                    manifest_path, current_writeback_gate=update.batch_writeback_gate,
                )
                if self._current_writeback_summary().status != "idle":
                    self._focus_workbench_status_tab(_BATCH_STAGE_RESULT)
            self.statusBar().showMessage(update.heading, 6000)
        else:
            message = (
                update.heading
                if is_project_analysis_workflow or is_revision_corpus_export_workflow
                or is_revision_proposal_workflow or is_sync_translation_workflow
                or sync_keyword_completed
                else "翻译任务流程完成。"
            )
            self.statusBar().showMessage(message, 6000)

    # --- Config loading/saving helpers ---

    def _config_section(self, config: dict[str, Any], key: str) -> dict[str, Any]:
        section = config.get(key)
        return section if isinstance(section, dict) else {}

    def _ensure_config_section(self, config: dict[str, Any], key: str) -> dict[str, Any]:
        section = config.get(key)
        if not isinstance(section, dict):
            section = {}
            config[key] = section
        return section

    def _config_string(self, value: Any) -> str:
        return value.strip() if isinstance(value, str) else ""

    def _supports_batch_thinking(self, model_name: Any) -> bool:
        return supports_batch_thinking(model_name)

    def _sync_models_for_save(
        self,
        existing_models: Any,
        selected_model: str,
    ) -> list[str] | None:
        existing: list[str] = []
        if isinstance(existing_models, list):
            for model in existing_models:
                cleaned = self._config_string(model)
                if cleaned and cleaned not in existing:
                    existing.append(cleaned)
        else:
            cleaned = self._config_string(existing_models)
            if cleaned:
                existing.append(cleaned)

        if not selected_model:
            return existing or None

        return [
            selected_model,
            *[model for model in existing if model != selected_model],
        ]

    def _batch_thinking_value_for_load(
        self,
        batch_config: dict[str, Any],
        batch_model: Any,
    ) -> str:
        return batch_thinking_value_for_load(batch_config, batch_model)

    def _batch_thinking_value_for_model_change(
        self,
        batch_model: Any,
        current_thinking_level: Any,
        config_has_key: bool,
        user_changed: bool,
    ) -> str | None:
        return batch_thinking_value_for_model_change(
            batch_model,
            current_thinking_level,
            config_has_key,
            user_changed,
        )

    def _should_save_batch_thinking_level(
        self,
        batch_config: dict[str, Any],
        batch_model: str,
        thinking_level: str,
        user_changed: bool,
    ) -> bool:
        return should_save_batch_thinking_level(
            batch_config,
            batch_model,
            thinking_level,
            user_changed,
        )

    def _combo_item_texts(self, combo: NoWheelComboBox | None) -> list[str]:
        if combo is None:
            return []
        items: list[str] = []
        count = getattr(combo, "count", None)
        item_text = getattr(combo, "itemText", None)
        if callable(count) and callable(item_text):
            for index in range(int(count())):
                text = self._config_string(item_text(index))
                if text and text not in items:
                    items.append(text)
        current = self._config_string(combo.currentText())
        if current and current not in items:
            items.append(current)
        return items

    def _repopulate_model_combo(
        self,
        combo: NoWheelComboBox | None,
        models: list[str],
        selected: str,
    ) -> None:
        if combo is None:
            return
        selected = self._config_string(selected)
        block_signals = getattr(combo, "blockSignals", None)
        previous_block = block_signals(True) if callable(block_signals) else False
        try:
            clear = getattr(combo, "clear", None)
            if callable(clear):
                clear()
            add_items = getattr(combo, "addItems", None)
            if models and callable(add_items):
                add_items(models)
            if selected:
                self._set_combo_value(combo, selected)
            else:
                count = getattr(combo, "count", None)
                if callable(count) and int(count()) > 0:
                    combo.setCurrentIndex(0)
                else:
                    combo.setCurrentIndex(-1)
        finally:
            if callable(block_signals):
                block_signals(previous_block)

    def _set_combo_value(self, combo: NoWheelComboBox, value: Any):
        value = self._config_string(value)
        if not value:
            combo.setCurrentIndex(-1)
            return
        idx = combo.findText(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        else:
            combo.addItem(value)
            count = getattr(combo, "count", None)
            if callable(count):
                combo.setCurrentIndex(int(count()) - 1)
        is_editable = getattr(combo, "isEditable", None)
        line_edit = getattr(combo, "lineEdit", None)
        if callable(is_editable) and is_editable() and callable(line_edit):
            editor = line_edit()
            if editor is not None and hasattr(editor, "setText"):
                editor.setText(value)

    def _set_theme_combo_value(self, value: str) -> None:
        # Use __dict__ lookup so _load_config_to_ui / project switch never force
        # construction of every config settings page via theme_combo getattr.
        combo = self._settings_widget("theme_combo")
        if combo is None:
            return
        theme = normalize_theme_preference(value)
        idx = combo.findData(theme)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _set_accent_combo_value(self, value: str) -> None:
        # Use __dict__ lookup so lazy appearance page stays unbuilt on startup.
        combo = self._settings_widget("accent_combo")
        if combo is None:
            return
        accent = normalize_accent_preference(value)
        idx = combo.findData(accent)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _set_backdrop_combo_value(self, value: str) -> None:
        # Use __dict__ lookup so lazy appearance page stays unbuilt on startup.
        combo = self._settings_widget("backdrop_combo")
        if combo is None:
            return
        backdrop = normalize_backdrop_preference(value)
        idx = combo.findData(backdrop)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _backdrop_chrome_widgets(self) -> tuple[QWidget, ...]:
        candidates = (
            getattr(self, "_app_shell", None),
            getattr(self, "_app_main", None),
            getattr(self, "app_sidebar", None),
            getattr(self, "_page_header", None),
        )
        return tuple(widget for widget in candidates if widget is not None)

    def _apply_window_backdrop(self, effective_theme: str | None = None) -> None:
        qt_app = getattr(self, "_qt_app", None)
        resolved_theme = effective_theme
        if resolved_theme is None:
            pref = getattr(self, "_theme_preference", DEFAULT_THEME_PREFERENCE)
            system_is_dark = system_prefers_dark(qt_app) if qt_app is not None else None
            resolved_theme = resolve_effective_theme(pref, system_is_dark=system_is_dark)
        backdrop_pref = normalize_backdrop_preference(
            getattr(self, "_backdrop_preference", DEFAULT_BACKDROP_PREFERENCE)
        )
        self._mica_active = apply_window_backdrop(
            self,
            backdrop_pref,
            effective_theme=resolved_theme,
            chrome_widgets=self._backdrop_chrome_widgets(),
        )

    def _set_batch_thinking_value(self, value: str):
        page = self._models_page()
        if page is not None:
            page._set_batch_thinking_value(value)

    def _load_theme_to_ui(self, config: dict[str, Any], *, apply: bool = True) -> None:
        theme = read_gui_theme_from_config(config)
        accent = read_gui_accent_from_config(config)
        backdrop = read_gui_backdrop_from_config(config)
        prev_theme = getattr(self, "_theme_preference", None)
        prev_accent = getattr(self, "_accent_preference", None)
        prev_backdrop = getattr(self, "_backdrop_preference", None)
        self._theme_preference = theme
        self._accent_preference = accent
        self._backdrop_preference = backdrop
        self._loading_theme_to_ui = True
        try:
            self._set_theme_combo_value(theme)
            self._set_accent_combo_value(accent)
            self._set_backdrop_combo_value(backdrop)
        finally:
            self._loading_theme_to_ui = False
        # Re-applying QSS on every settings tab open is a major hitch.
        if apply and (prev_theme != theme or prev_accent != accent):
            self._apply_theme()
        elif apply and prev_backdrop != backdrop:
            self._apply_window_backdrop()

    def _apply_theme(self) -> None:
        qt_app = getattr(self, "_qt_app", None)
        if qt_app is None:
            return
        try:
            resources_dir = getattr(self, "_resources_dir", Path(__file__).resolve().parent / "resources")
            accent_pref = getattr(self, "_accent_preference", DEFAULT_ACCENT_PREFERENCE)
            effective = apply_theme(
                qt_app,
                resources_dir,
                self._theme_preference,
                accent_preference=accent_pref,
            )
            self._last_applied_system_accent = system_accent_hex(qt_app)
            self._last_high_contrast_active = is_high_contrast_active(qt_app)
            self._apply_window_backdrop(effective)
            self._refresh_action_icons()
            if hasattr(self, "_log_highlighter"):
                self._log_highlighter.update_theme(self._effective_theme_is_dark())
            if hasattr(self, "shell_nav"):
                self.shell_nav.viewport().update()
            for timeline in self.findChildren(WizardTimeline):
                timeline.update()
            for empty_state in self.findChildren(EmptyStateWidget):
                empty_state.refresh_theme()
            for toast in self.findChildren(ToastNotification):
                toast.refresh_theme()
            QTimer.singleShot(0, self._refresh_split_status_table_after_theme_change)
        except OSError as exc:
            self.statusBar().showMessage("主题样式加载失败，已保留当前样式。", 6000)
            self._append_log(f"加载主题样式失败：{exc}")

    def _set_theme_preference(self, preference: str, *, persist: bool) -> None:
        normalized = normalize_theme_preference(preference)
        changed = getattr(self, "_theme_preference", None) != normalized
        self._theme_preference = normalized
        if changed:
            self._apply_theme()
        if not persist:
            return
        try:
            config = self.state.load_translator_config()
            write_gui_theme_to_config(config, self._theme_preference)
            self.state.save_translator_config(config)
            self._append_log(f"外观主题已保存：{self._theme_preference}。")
        except Exception as exc:
            message_box_warning(self, "保存主题失败", str(exc))
            self._append_log(f"保存主题失败：{exc}")

    def _set_accent_preference(self, preference: str, *, persist: bool) -> None:
        normalized = normalize_accent_preference(preference)
        changed = getattr(self, "_accent_preference", None) != normalized
        self._accent_preference = normalized
        if changed:
            self._apply_theme()
        if not persist:
            return
        try:
            config = self.state.load_translator_config()
            write_gui_accent_to_config(config, self._accent_preference)
            self.state.save_translator_config(config)
            self._append_log(f"外观强调色已保存：{self._accent_preference}。")
        except Exception as exc:
            message_box_warning(self, "保存强调色失败", str(exc))
            self._append_log(f"保存强调色失败：{exc}")

    def _set_backdrop_preference(self, preference: str, *, persist: bool) -> None:
        normalized = normalize_backdrop_preference(preference)
        changed = getattr(self, "_backdrop_preference", None) != normalized
        self._backdrop_preference = normalized
        if changed:
            self._apply_window_backdrop()
        if not persist:
            return
        try:
            config = self.state.load_translator_config()
            write_gui_backdrop_to_config(config, self._backdrop_preference)
            self.state.save_translator_config(config)
            self._append_log(f"外观窗口背景已保存：{self._backdrop_preference}。")
        except Exception as exc:
            message_box_warning(self, "保存窗口背景失败", str(exc))
            self._append_log(f"保存窗口背景失败：{exc}")

    def _on_theme_changed(self, _index: int) -> None:
        if self._loading_config_to_ui or self._loading_theme_to_ui:
            return
        preference = self.theme_combo.currentData()
        if not isinstance(preference, str):
            return
        self._set_theme_preference(preference, persist=False)

    def _on_system_color_scheme_changed(self, _scheme: object) -> None:
        if is_syncing_color_scheme():
            return
        theme_follows = self._theme_preference == THEME_SYSTEM
        accent_follows = (
            getattr(self, "_accent_preference", DEFAULT_ACCENT_PREFERENCE) == ACCENT_SYSTEM
        )
        if not theme_follows and not accent_follows:
            return
        self._apply_theme()

    def event(self, event: QEvent) -> bool:  # noqa: N802 — Qt override
        dpr_event_types = {
            t
            for name in ("ScreenChangeInternal", "DevicePixelRatioChange")
            if (t := getattr(QEvent.Type, name, None)) is not None
        }
        handled = super().event(event)
        if event.type() in dpr_event_types:
            self._on_screen_or_dpr_changed()
        return handled

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 — Qt override
        super().changeEvent(event)
        if event.type() != QEvent.Type.ApplicationPaletteChange:
            return
        if is_applying_theme() or is_syncing_color_scheme():
            return
        qt_app = getattr(self, "_qt_app", None)
        if qt_app is None:
            return
        hc_now = is_high_contrast_active(qt_app)
        if hc_now or hc_now != getattr(self, "_last_high_contrast_active", None):
            self._apply_theme()
            return
        if getattr(self, "_accent_preference", DEFAULT_ACCENT_PREFERENCE) != ACCENT_SYSTEM:
            return
        if system_accent_hex(qt_app) != getattr(self, "_last_applied_system_accent", None):
            self._apply_theme()

    def _settings_widget(self, name: str) -> Any:
        """Return a settings widget only if its page is already built.

        Does not trigger lazy materialization (unlike normal attribute access).
        """
        return self.__dict__.get(name)

    def _load_config_to_ui(
        self,
        *,
        refresh_task_gates: bool = True,
        pages: set[str] | None = None,
    ) -> None:
        """Push translator_config into settings widgets that already exist.

        When ``pages`` is set, only widgets belonging to those settings sections
        are updated (fast path for first opening a single tab).

        When ``refresh_task_gates`` is False (cold start), skip probe/resume
        readiness walks; ``_deferred_startup_refresh`` applies them after show.
        Missing lazy settings widgets are skipped — call
        ``_ensure_settings_pages_for_config()`` first for a full UI sync.
        """
        want = pages  # None => all built pages
        self._loading_config_to_ui = True
        try:
            config = self.state.load_translator_config()
            self._context_library_config_snapshot = copy.deepcopy(config)
            self._refresh_translation_preprocessing_summary(config)
            # Theme QSS is global; only touch appearance widgets / re-apply when needed.
            if want is None or "appearance" in want:
                self._load_theme_to_ui(config, apply=(want is None or "appearance" in want))
                appearance_page = self._appearance_page()
                if appearance_page is not None:
                    appearance_page.load(
                        {
                            "theme": self._theme_preference,
                            "accent": self._accent_preference,
                            "backdrop": self._backdrop_preference,
                        }
                    )
            elif want is not None and self._appearance_page() is None:
                # Keep preference in sync without re-applying stylesheets.
                # Skip when the appearance page is already built: it may be
                # holding an unsaved preview that a later restore must keep.
                self._theme_preference = read_gui_theme_from_config(config)
                self._accent_preference = read_gui_accent_from_config(config)
                self._backdrop_preference = read_gui_backdrop_from_config(config)

            # Nothing else to fill until config-bearing pages exist.
            # Use __dict__ so we do not trigger lazy materialization here.
            if (
                self._settings_widget("rag_enabled_cb") is None
                and self._settings_widget("batch_model_combo") is None
                and self._settings_widget("sync_backend_combo") is None
                and not self.__dict__.get("_advanced_setting_widgets")
                and self._settings_widget("theme_combo") is None
                and self._settings_widget("accent_combo") is None
                and self._settings_widget("backdrop_combo") is None
                and self.__dict__.get("_profiles_settings_page") is None
            ):
                return

            profiles_page = self.__dict__.get("_profiles_settings_page")
            if profiles_page is not None and (
                want is None or "profiles" in want
            ):
                raw_model_routing = config.get("model_routing")
                legacy_fields = (
                    ()
                    if isinstance(raw_model_routing, Mapping)
                    else tuple(
                        ".".join(str(part) for part in path)
                        for path in model_routing_config.legacy_fields_present(
                            config
                        )
                    )
                )
                profiles_page.set_creation_context(legacy_fields=legacy_fields)
                profiles_page.load({"model_routing": raw_model_routing})

            sync_config = self._config_section(config, "sync")
            batch_config = self._config_section(config, "batch")
            sync_rag_config = self._config_section(sync_config, "rag")
            batch_rag_config = self._config_section(batch_config, "rag")

            if want is None or "context" in want:
                context_flags = read_batch_context_flags(
                    config,
                    game_root=self._game_root_str_for_flags(),
                )
                rag_cb = self._settings_widget("rag_enabled_cb")
                if rag_cb is not None:
                    rag_cb.setChecked(context_flags["rag_enabled"])
                source_cb = self._settings_widget("source_index_enabled_cb")
                if source_cb is not None:
                    source_cb.setChecked(context_flags["source_index_enabled"])
                sync_source_cb = self._settings_widget("sync_source_index_enabled_cb")
                if sync_source_cb is not None:
                    sync_source_cb.setChecked(
                        bool(context_flags.get("sync_source_index_enabled"))
                    )
                sync_inject_cb = self._settings_widget("sync_inject_published_brief_cb")
                if sync_inject_cb is not None:
                    sync_inject_cb.setChecked(
                        bool(context_flags.get("sync_project_analysis_inject_enabled"))
                    )
                bootstrap_cb = self._settings_widget("bootstrap_on_build_cb")
                if bootstrap_cb is not None:
                    bootstrap_cb.setChecked(context_flags["bootstrap_on_build"])
                storage_config = self._config_section(config, "context_storage")
                storage_location = normalize_context_storage_location(
                    storage_config.get(
                        "location", config.get("context_storage_location", "")
                    )
                )
                storage_cb = self._settings_widget("context_storage_game_cb")
                if storage_cb is not None:
                    storage_cb.setChecked(storage_location == "game")

            need_models = want is None or "models" in want
            need_litellm = want is None or "litellm" in want
            if need_models or need_litellm:
                if self._models_page() is not None:
                    self._models_page()._batch_thinking_config_has_key = "thinking_level" in batch_config
                sync_backend = self._config_string(
                    sync_config.get("backend", "gemini")
                ).lower()
                if sync_backend not in {"gemini", "litellm"}:
                    sync_backend = "gemini"
                backend_combo = self._settings_widget("sync_backend_combo")
                backend_idx = (
                    backend_combo.findData(sync_backend)
                    if backend_combo is not None
                    else -1
                )
                if need_litellm and backend_combo is not None:
                    backend_combo.setCurrentIndex(backend_idx)

                backend_models = read_sync_backend_models(
                    sync_config,
                    sync_backend,
                    str(BASIC_RECOMMENDED_VALUES["sync_model"]),
                )
                batch_val = self._config_string(batch_config.get("model", "")) or str(
                    BASIC_RECOMMENDED_VALUES["batch_model"]
                )
                sync_emb_val = self._config_string(
                    sync_rag_config.get("embedding_model", "")
                ) or str(BASIC_RECOMMENDED_VALUES["sync_embedding_model"])
                batch_emb_val = self._config_string(
                    batch_rag_config.get("embedding_model", "")
                ) or str(BASIC_RECOMMENDED_VALUES["batch_embedding_model"])

                if need_models:
                    translation_models = resolve_gemini_translation_models(
                        config,
                        extra_selected=[backend_models.gemini_model, batch_val],
                    )
                    embedding_models = resolve_gemini_embedding_models(
                        config,
                        extra_selected=[sync_emb_val, batch_emb_val],
                    )
                    models_page = self._models_page()
                    thinking_val = self._batch_thinking_value_for_load(
                        batch_config, batch_val
                    )
                    if models_page is not None:
                        models_page.set_catalog(translation_models, embedding_models)
                        models_page.load(
                            {
                                "sync_model": backend_models.gemini_model,
                                "sync_embedding_model": sync_emb_val,
                                "batch_model": batch_val,
                                "batch_embedding_model": batch_emb_val,
                                "batch_thinking_level": thinking_val,
                            }
                        )
                        self._apply_gemini_sync_model_gating()
                    else:
                        sync_model = self._settings_widget("sync_model_combo")
                        self._repopulate_model_combo(
                            sync_model,
                            translation_models,
                            backend_models.gemini_model,
                        )
                        batch_model = self._settings_widget("batch_model_combo")
                        self._repopulate_model_combo(
                            batch_model, translation_models, batch_val
                        )
                        sync_emb = self._settings_widget("sync_embedding_combo")
                        self._repopulate_model_combo(
                            sync_emb, embedding_models, sync_emb_val
                        )
                        batch_emb = self._settings_widget("batch_embedding_combo")
                        self._repopulate_model_combo(
                            batch_emb, embedding_models, batch_emb_val
                        )
                        if batch_model is not None:
                            self._on_batch_model_changed(batch_val)
                            self._set_batch_thinking_value(thinking_val)

                if need_litellm:
                    page = self._litellm_page()
                    if page is not None:
                        page.load_from_sync_config(
                            sync_config,
                            recommended_gemini=str(
                                BASIC_RECOMMENDED_VALUES["sync_model"]
                            ),
                        )
                        self._populate_litellm_keys_provider_combo(
                            selected=page._current_litellm_provider()
                        )
                    elif backend_combo is not None:
                        self._on_sync_backend_changed(backend_idx)

            if (
                want is None
                or "advanced" in want
                or "context" in want
                or "project" in want
            ):
                advanced_values = read_advanced_settings(
                    config,
                    legacy_defaults=self._settings_legacy_translation_defaults(),
                )
                project_flags = read_batch_context_flags(
                    config,
                    game_root=self._game_root_str_for_flags(),
                )
                advanced_values["batch_project_analysis_enabled"] = project_flags[
                    "project_analysis_enabled"
                ]
                advanced_values[
                    "batch_project_analysis_inject_published_brief"
                ] = project_flags["project_analysis_inject_enabled"]
                get_game_root = getattr(self.state, "get_game_root", None)
                current_game_root = get_game_root() if callable(get_game_root) else None
                if current_game_root and not self._config_string(
                    advanced_values.get("game_root")
                ):
                    advanced_values["game_root"] = str(current_game_root)
                if want is None or "advanced" in want:
                    suggested_file = suggest_batch_macro_setting_file(
                        config, game_root=self._config_string(advanced_values.get("game_root"))
                    )
                    if suggested_file:
                        advanced_values["batch_macro_setting_file"] = suggested_file
                if self.__dict__.get("_advanced_setting_widgets"):
                    registry = getattr(self, "_settings_registry", None)
                    advanced_keys = (
                        registry.config_keys_for_pages(want)
                        if want is not None and registry is not None
                        else None
                    )
                    self._load_advanced_settings_to_ui(
                        advanced_values,
                        keys=advanced_keys,
                    )
                    project_page = self._project_page()
                    if project_page is not None and (
                        want is None or "project" in want
                    ):
                        project_snapshot = {
                            key: advanced_values[key]
                            for key in project_page.config_keys
                            if key in advanced_values
                        }
                        if project_snapshot:
                            project_page.load(project_snapshot)
                    context_page = self._context_page()
                    if context_page is not None and (
                        want is None or "context" in want
                    ):
                        storage_config = self._config_section(
                            config, "context_storage"
                        )
                        storage_location = normalize_context_storage_location(
                            storage_config.get(
                                "location",
                                config.get("context_storage_location", ""),
                            )
                        )
                        context_snapshot = {
                            "rag_enabled": project_flags["rag_enabled"],
                            "source_index_enabled": project_flags[
                                "source_index_enabled"
                            ],
                            "bootstrap_on_build": project_flags[
                                "bootstrap_on_build"
                            ],
                            "sync_source_index_enabled": bool(
                                project_flags.get("sync_source_index_enabled")
                            ),
                            "sync_project_analysis_inject_enabled": bool(
                                project_flags.get(
                                    "sync_project_analysis_inject_enabled"
                                )
                            ),
                            "context_storage_location": storage_location,
                        }
                        for key in context_page.config_keys:
                            if (
                                key in advanced_values
                                and key not in context_snapshot
                            ):
                                context_snapshot[key] = advanced_values[key]
                        context_page.load(context_snapshot)
                        context_engine = (
                            project_page.current_engine()
                            if project_page is not None and project_page.current_engine()
                            else self._active_project_engine()
                        )
                        context_page.set_engine(context_engine)
                    advanced_page = self._advanced_page()
                    if advanced_page is not None and (
                        want is None or "advanced" in want
                    ):
                        advanced_snapshot = {
                            key: advanced_values[key]
                            for key in advanced_page.config_keys
                            if key in advanced_values
                        }
                        if advanced_snapshot:
                            advanced_page.load(advanced_snapshot)
                        advanced_engine = (
                            project_page.current_engine()
                            if project_page is not None and project_page.current_engine()
                            else self._active_project_engine()
                        )
                        advanced_page.set_engine(advanced_engine)

            if want is None or "project" in want:
                # Project page is mostly read-only labels; refresh if present.
                root_label = self._settings_widget("settings_project_root_value")
                if root_label is not None:
                    game_root = self.state.get_game_root()
                    root_label.setText(str(game_root) if game_root else "（未选择）")
        finally:
            if self._models_page() is not None:
                self._models_page()._batch_thinking_user_changed = False
            self._loading_config_to_ui = False
        if (
            self._settings_widget("rag_enabled_cb") is not None
            or self._settings_widget("batch_model_combo") is not None
            or self._settings_widget("sync_backend_combo") is not None
            or self._profiles_page() is not None
            or self.__dict__.get("_advanced_setting_widgets")
        ):
            # Partial tab loads must not rewrite the whole baseline — that would
            # treat dirty widgets on other open pages as "already saved".
            self._update_config_ui_saved_snapshot(pages=want)
        coordinator = getattr(self, "_settings_coordinator", None)
        if coordinator is not None:
            built = getattr(self, "_settings_pages_built", set())
            if want is None:
                for key in _SETTINGS_CONFIG_PAGE_KEYS:
                    if key in built:
                        coordinator.mark_loaded(key)
            else:
                for key in want:
                    if key in _SETTINGS_CONFIG_PAGE_KEYS and key in built:
                        coordinator.mark_loaded(key)
        # A settings page load can pass through a transient "unsaved changes"
        # state (for example while cached LiteLLM selections are populated
        # before the saved baseline is captured).  Re-sync the workspace action
        # bar now that loading is finished and the saved snapshot is current.
        if "settings_action_context_label" in self.__dict__:
            self._sync_settings_action_bar_enabled(
                task_running=self._task_running
            )
        if refresh_task_gates and "translate_btn" in self.__dict__:
            self._set_task_running(self._task_running)

    def _on_batch_model_changed(self, text: str):
        page = self._models_page()
        if page is not None:
            page._on_batch_model_changed(text)

    def _on_batch_thinking_changed(self, _index: int):
        page = self._models_page()
        if page is not None:
            page._on_batch_thinking_changed(_index)

    def _widget_settings_collect(self) -> dict[str, object]:
        """Collect save values from host widget aliases (helper-test path)."""

        def _checked(name: str, default: bool = False) -> bool:
            widget = getattr(self, name, None)
            getter = getattr(widget, "isChecked", None)
            if not callable(getter):
                return default
            return bool(getter())

        def _combo_text(name: str, default: str = "") -> str:
            widget = getattr(self, name, None)
            getter = getattr(widget, "currentText", None)
            if not callable(getter):
                return default
            return self._config_string(getter())

        thinking_combo = getattr(self, "batch_thinking_combo", None)
        thinking_val = (
            thinking_combo.currentData() if thinking_combo is not None else ""
        )
        thinking_level = thinking_val if isinstance(thinking_val, str) else ""
        storage_cb = getattr(self, "context_storage_game_cb", None)
        storage_location = (
            "game"
            if storage_cb is not None and storage_cb.isChecked()
            else "tool"
        )
        collected: dict[str, object] = {
            "rag_enabled": _checked("rag_enabled_cb"),
            "source_index_enabled": _checked("source_index_enabled_cb"),
            "bootstrap_on_build": _checked("bootstrap_on_build_cb"),
            "sync_source_index_enabled": _checked("sync_source_index_enabled_cb"),
            "sync_project_analysis_inject_enabled": _checked(
                "sync_inject_published_brief_cb"
            ),
            "context_storage_location": storage_location,
            "sync_backend": self._selected_sync_backend(),
            "sync_model": _combo_text("sync_model_combo"),
            "litellm_model": self._litellm_model_text(),
            "batch_model": _combo_text("batch_model_combo"),
            "sync_embedding_model": _combo_text("sync_embedding_combo"),
            "batch_embedding_model": _combo_text("batch_embedding_combo"),
            "batch_thinking_level": thinking_level,
            "theme": self._current_theme_preference_from_ui(),
            "accent": self._current_accent_preference_from_ui(),
            "backdrop": self._current_backdrop_preference_from_ui(),
        }
        collected["custom_litellm_providers"] = self._custom_provider_entries()
        profiles_page = self.__dict__.get("_profiles_settings_page")
        if profiles_page is not None:
            collected.update(profiles_page.collect())
        collected.update(self._advanced_settings_values_from_ui())
        return collected

    def _settings_legacy_translation_defaults(self) -> LegacyTranslationDefaults:
        loader = getattr(getattr(self, "state", None), "load_legacy_translation_defaults", None)
        defaults = loader() if callable(loader) else None
        return defaults if isinstance(defaults, Mapping) else {}

    def _settings_save_extras(self) -> SettingsSaveExtras:
        litellm_page = self._litellm_page() if hasattr(self, "_litellm_page") else None
        models_page = self._models_page() if hasattr(self, "_models_page") else None
        game_root = None
        getter = getattr(getattr(self, "state", None), "get_game_root", None)
        if callable(getter):
            root = getter()
            if root is not None:
                game_root = str(root)
        thinking_changed = bool(
            getattr(models_page, "_batch_thinking_user_changed", False)
        )
        return SettingsSaveExtras(
            game_root=game_root,
            custom_providers_modified=bool(
                getattr(litellm_page, "_custom_litellm_providers_modified", False)
            )
            if litellm_page is not None
            else False,
            custom_providers_load_error=str(
                getattr(litellm_page, "_custom_litellm_providers_load_error", "") or ""
            )
            if litellm_page is not None
            else "",
            batch_thinking_user_changed=thinking_changed,
            legacy_defaults=self._settings_legacy_translation_defaults(),
        )

    def _persist_collected_settings(self, collected: Mapping[str, object]) -> bool:
        """Apply collected values and run the unique two-file save transaction."""
        try:
            config = self.state.load_translator_config()
            original_config = copy.deepcopy(config)
            result = apply_collected_settings(
                config,
                collected,
                original_config=original_config,
                extras=self._settings_save_extras(),
            )
            if result.block_page:
                self._focus_settings_section(result.block_page)
                if result.block_warning:
                    message_box_warning(
                        self,
                        result.block_title or SETTINGS_SAVE_COPY["save_blocked_title"],
                        result.block_message or "",
                    )
                else:
                    message_box_information(
                        self,
                        result.block_title or SETTINGS_SAVE_COPY["save_blocked_title"],
                        result.block_message or "",
                    )
                return False
            if result.advanced_errors:
                self._show_advanced_setting_errors(result.advanced_errors)
                self._show_settings_status(SETTINGS_SAVE_COPY["advanced_invalid_status"], 6000)
                return False
            self._clear_advanced_setting_errors()
            from foundation.project_context_settings import save_project_context_settings

            self.state.save_translator_config(config)
            cache = getattr(self, "_resolved_stage_fact_cache", None)
            if cache is not None:
                cache.clear()
            try:
                project_settings_path = save_project_context_settings(
                    self.state.get_game_root(),
                    result.project_context_flags,
                )
            except Exception:
                try:
                    self.state.save_translator_config(original_config)
                except Exception as rollback_exc:
                    self._append_log(
                        SETTINGS_SAVE_COPY["rollback_failed_log"].format(error=rollback_exc)
                    )
                raise
            self._context_library_config_snapshot = copy.deepcopy(config)
            self._context_library_flags_cache = (
                self._game_root_str_for_flags() or "",
                dict(result.project_context_flags),
            )
            self._sync_readiness_display()
            self._append_log(
                SETTINGS_SAVE_COPY["project_context_saved_log"].format(
                    path=project_settings_path
                )
            )
            if not self._sync_state_game_root_from_settings(config.get("game_root")):
                self._show_settings_status(SETTINGS_SAVE_COPY["sync_game_root_partial_status"], 6000)
                self._append_log(SETTINGS_SAVE_COPY["sync_game_root_partial_status"])
                snapshot_fn = getattr(self, "_current_config_ui_snapshot", None)
                if callable(snapshot_fn):
                    self._sync_settings_dirty_baseline(snapshot_fn())
                if "save_config_btn" in self.__dict__:
                    self._sync_settings_action_bar_enabled(
                        task_running=self._task_running
                    )
                return True
            if work_mode_spec(self._current_work_mode()).is_bootstrap:
                self._apply_work_mode_ui(refresh_manifest_writeback=False)
            self._append_log(SETTINGS_SAVE_COPY["saved_log"])
            try:
                self._load_config_to_ui(refresh_task_gates=False)
            except Exception as refresh_exc:
                self._append_log(
                    SETTINGS_SAVE_COPY["model_refresh_failed_log"].format(error=refresh_exc)
                )
            try:
                ToastNotification.show_toast(self, SETTINGS_SAVE_COPY["saved_toast"])
            except Exception as exc:
                self._append_log(SETTINGS_SAVE_COPY["toast_failed_log"].format(error=exc))
                self.statusBar().showMessage(SETTINGS_SAVE_COPY["saved_toast"], 3000)
            snapshot_fn = getattr(self, "_current_config_ui_snapshot", None)
            if callable(snapshot_fn):
                self._sync_settings_dirty_baseline(snapshot_fn())
            if "save_config_btn" in self.__dict__:
                self._sync_settings_action_bar_enabled(
                    task_running=self._task_running
                )
            return True
        except Exception as exc:
            message_box_warning(self, SETTINGS_SAVE_COPY["save_failed_title"], str(exc))
            self._append_log(SETTINGS_SAVE_COPY["save_failed_log"].format(error=exc))
            return False

    def _on_save_config(self) -> bool:
        if not self.state.get_game_root():
            message_box_information(
                self,
                SETTINGS_SAVE_COPY["no_project_title"],
                SETTINGS_SAVE_COPY["no_project_body"],
            )
            return False
        if self._settings_lazy_ready():
            self._ensure_settings_pages_for_config()
            self._flush_litellm_model_selection_save()
            return bool(self._settings_coordinator.save())
        return self._persist_collected_settings(self._widget_settings_collect())

    def _sync_state_game_root_from_settings(self, value: object) -> bool:
        if not isinstance(value, str) or not value.strip():
            return True
        try:
            new_root, _adjusted = self.state.normalize_game_root(value)
        except (TypeError, ValueError) as exc:
            message_box_warning(self, SETTINGS_SAVE_COPY["sync_game_root_failed_title"], str(exc))
            self._append_log(SETTINGS_SAVE_COPY["sync_game_root_failed_log"].format(error=exc))
            return False

        current_root = self.state.get_game_root()
        if current_root is not None:
            try:
                current_normalized, _ = self.state.normalize_game_root(current_root)
                if canonical_abs_path(str(current_normalized)).lower() == canonical_abs_path(str(new_root)).lower():
                    self._refresh_project_label()
                    return True
            except (TypeError, ValueError):
                pass

        return self._switch_game_root(value.strip())


def run_app(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv

    set_windows_app_id()
    app = QApplication(argv)
    app.setApplicationName(APP_BRAND_COPY["name"])
    app.setApplicationVersion(__version__)
    resources_dir = Path(__file__).resolve().parent / "resources"
    app.setWindowIcon(application_icon(resources_dir))
    project_state = ProjectState()
    try:
        bootstrap_config = project_state.load_translator_config()
        theme_preference = read_gui_theme_from_config(bootstrap_config)
        accent_preference = read_gui_accent_from_config(bootstrap_config)
        backdrop_preference = read_gui_backdrop_from_config(bootstrap_config)
    except Exception as exc:
        bootstrap_config = {}
        print(f"警告：无法读取主题配置，将使用系统跟随：{exc}")
        theme_preference = DEFAULT_THEME_PREFERENCE
        accent_preference = DEFAULT_ACCENT_PREFERENCE
        backdrop_preference = DEFAULT_BACKDROP_PREFERENCE

    # Build the widget tree *before* applying the app stylesheet. Under a large
    # QSS, every QStackedWidget/QBoxLayout.addWidget pays style-polish cost and
    # dominated cold startup (~0.5s). One setStyleSheet after construction is
    # cheaper and matches the first painted theme.
    win = MainWindow(
        qt_app=app,
        resources_dir=resources_dir,
        project_state=project_state,
        bootstrap_config=bootstrap_config,
    )
    win._theme_preference = normalize_theme_preference(theme_preference)
    win._accent_preference = normalize_accent_preference(accent_preference)
    win._backdrop_preference = normalize_backdrop_preference(backdrop_preference)
    try:
        effective = apply_theme(
            app,
            resources_dir,
            theme_preference,
            accent_preference=accent_preference,
        )
        win._last_applied_system_accent = system_accent_hex(app)
        win._last_high_contrast_active = is_high_contrast_active(app)
        if win._last_high_contrast_active:
            win._refresh_action_icons()
        win._apply_window_backdrop(effective)
    except OSError as exc:
        print(f"警告：无法加载 GUI 样式表：{exc}")

    app.styleHints().colorSchemeChanged.connect(win._on_system_color_scheme_changed)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run_app())
