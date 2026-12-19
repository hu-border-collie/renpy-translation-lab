"""Persistent context-library page used by the workbench stack (#176 P1)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from engine_adapters.project_config import engine_supports_operation
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui_qt.appearance.icon_provider import set_fluent_button_icon
from gui_qt.reports.progress_display import (
    coerce_progress_snapshot,
    format_progress_bar_text,
    format_progress_fact_lines,
)
from gui_qt.widgets.empty_state import EmptyStateWidget
from ..user_copy import (
    CONTEXT_LIBRARY_COPY,
    ENGINE_SNAPSHOT_COPY,
    PROGRESS_DISPLAY_COPY,
    PROJECT_ANALYSIS_COPY,
    SUGARCUBE_MACRO_COPY,
    TASK_PROJECT_GATE_COPY,
)
from ..work_modes import WorkMode
from ..workbench_session import WorkbenchModeSession
from .page_contract import WorkbenchPageActions
from .task_controls import TaskPageLayout, TaskStatusActionRow


class ContextLibraryPage(QFrame):
    """Page-local presentation for RAG, source-index, and project-analysis status."""

    supported_modes = (
        WorkMode.BOOTSTRAP_RAG,
        WorkMode.BOOTSTRAP_SOURCE_INDEX,
        WorkMode.PROJECT_ANALYSIS,
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("context_library_panel")
        self.setAccessibleName("上下文库工作台")
        self._actions = WorkbenchPageActions()
        self._running = False
        self._engine = "renpy"
        self._rag_enabled = False
        self._source_index_enabled = False
        self._project_analysis_present = False
        self._project_analysis_enabled = False
        self._project_analysis_inject_enabled = False
        self._project_analysis_status: dict[str, Any] = {}
        self._project_analysis_primary_action = "project_analysis_build_structure"
        self._has_project = False
        self._active_mode = WorkMode.BOOTSTRAP_RAG

        outer = QVBoxLayout(self)
        # No page title — left nav already names the task (same as sync page).
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        self.page_stack = QStackedWidget()
        self.page_stack.setObjectName("context_library_page_stack")
        outer.addWidget(self.page_stack)

        self.empty_state = EmptyStateWidget(
            "",
            CONTEXT_LIBRARY_COPY["empty_title"],
            CONTEXT_LIBRARY_COPY["empty_body"],
            action_text="打开设置 · 上下文",
        )
        self.empty_state.setObjectName("context_library_empty_state")
        self.empty_state.action_clicked.connect(self._trigger_open_settings)
        self.page_stack.addWidget(self.empty_state)

        self.project_gate_state = EmptyStateWidget(
            "",
            TASK_PROJECT_GATE_COPY["title"],
            CONTEXT_LIBRARY_COPY["project_gate_body"],
            action_text=TASK_PROJECT_GATE_COPY["action"],
            action_style="primary",
        )
        self.project_gate_state.setObjectName("context_library_project_gate")
        self.project_gate_state.action_clicked.connect(self._trigger_open_doctor)
        self.page_stack.addWidget(self.project_gate_state)

        self.status_page = QWidget()
        self.status_page.setObjectName("context_library_status_page")
        self.status_layout = TaskPageLayout(self.status_page)

        self.bootstrap_rag_btn = QPushButton("预建记忆库")
        self.bootstrap_rag_btn.setObjectName("context_bootstrap_rag_btn")
        self.bootstrap_rag_btn.clicked.connect(lambda: self._trigger_prebuild("rag"))
        self.rag_status_row = TaskStatusActionRow(
            "记忆库",
            self.bootstrap_rag_btn,
            parent=self.status_page,
        )
        self.rag_status_label = self.rag_status_row.status_label
        self.status_layout.root.addWidget(self.rag_status_row)

        self.bootstrap_source_index_btn = QPushButton("预建原文索引")
        self.bootstrap_source_index_btn.setObjectName("context_bootstrap_source_index_btn")
        self.bootstrap_source_index_btn.clicked.connect(
            lambda: self._trigger_prebuild("source_index")
        )
        self.source_index_status_row = TaskStatusActionRow(
            "原文索引",
            self.bootstrap_source_index_btn,
            parent=self.status_page,
        )
        self.source_index_status_label = self.source_index_status_row.status_label
        self.status_layout.root.addWidget(self.source_index_status_row)

        # Project analysis (#254): generate / publish / unpublish via coordinator CLI.
        self.project_analysis_generate_btn = QPushButton(PROJECT_ANALYSIS_COPY["start"])
        self.project_analysis_generate_btn.setObjectName(
            "context_project_analysis_primary_btn"
        )
        self.project_analysis_generate_btn.setToolTip(
            "自动衔接可用的剧情概要、结构构建与摘要生成；"
            "生成后进入审查，不会自动用于翻译。"
        )
        self.project_analysis_generate_btn.clicked.connect(
            self._trigger_project_analysis_primary
        )
        self.project_analysis_status_row = TaskStatusActionRow(
            "项目分析",
            self.project_analysis_generate_btn,
            parent=self.status_page,
        )
        self.project_analysis_status_label = self.project_analysis_status_row.status_label
        # Keep alias used by older tests that looked for a readonly badge.
        self.project_analysis_readonly_label = self.project_analysis_generate_btn
        self.status_layout.root.addWidget(self.project_analysis_status_row)

        self.context_actions = self.status_layout.add_section(
            "上下文任务",
            role="context_library",
            secondary=True,
        )
        self.project_analysis_review_btn = QPushButton("审查对照")
        self.project_analysis_review_btn.setObjectName(
            "context_project_analysis_review_btn"
        )
        self.project_analysis_review_btn.setToolTip(
            "查看完整差异、摘要全文、证据来源与实际注入预览。"
        )
        self.project_analysis_review_btn.clicked.connect(
            lambda: self._trigger_action("project_analysis_review")
        )
        self.context_actions.add_action(self.project_analysis_review_btn, min_width=100)

        self.project_analysis_publish_btn = QPushButton(PROJECT_ANALYSIS_COPY["publish"])
        self.project_analysis_publish_btn.setObjectName(
            "context_project_analysis_publish_btn"
        )
        self.project_analysis_publish_btn.setToolTip(
            PROJECT_ANALYSIS_COPY["publish_tip"]
        )
        self.project_analysis_publish_btn.clicked.connect(
            lambda: self._trigger_action("project_analysis_publish")
        )
        self.context_actions.add_action(self.project_analysis_publish_btn, min_width=100)

        self.project_analysis_unpublish_btn = QPushButton("撤销发布")
        self.project_analysis_unpublish_btn.setObjectName(
            "context_project_analysis_unpublish_btn"
        )
        self.project_analysis_unpublish_btn.setToolTip(PROJECT_ANALYSIS_COPY["unpublish_tip"])
        self.project_analysis_unpublish_btn.clicked.connect(
            lambda: self._trigger_action("project_analysis_unpublish")
        )
        self.context_actions.add_action(self.project_analysis_unpublish_btn, min_width=100)

        self.project_analysis_build_btn = QPushButton("构建结构")
        self.project_analysis_build_btn.setObjectName(
            "context_project_analysis_build_btn"
        )
        self.project_analysis_build_btn.setToolTip(
            PROJECT_ANALYSIS_COPY["rebuild_tip"]
        )
        self.project_analysis_build_btn.clicked.connect(
            lambda: self._trigger_action("project_analysis_build_structure")
        )
        self.context_actions.add_action(self.project_analysis_build_btn, min_width=100)

        self.open_settings_btn = QPushButton("打开设置 · 上下文")
        self.open_settings_btn.setObjectName("secondary_btn")
        self.open_settings_btn.setToolTip(
            "开关须在设置中保存后才能预建；打开设置的「上下文」分区。"
        )
        self.open_settings_btn.clicked.connect(self._trigger_open_settings)
        self.context_actions.add_action(self.open_settings_btn, min_width=140)

        self.stop_btn = QPushButton("停止预建")
        self.stop_btn.setObjectName("context_library_stop_btn")
        self.stop_btn.setToolTip("停止当前预建任务")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._trigger_stop)
        self.context_actions.add_action(self.stop_btn, min_width=100)
        self.context_actions.finish_setup()

        self.bootstrap_status_section = self.status_layout.add_status_section(
            "运行进度"
        )
        self.bootstrap_status_section.setVisible(False)

        self.status_layout.root.addStretch(1)
        self.page_stack.addWidget(self.status_page)
        self.page_stack.setCurrentWidget(self.empty_state)

        # Read-only P3/P4 presentation (#424 P6): capabilities, snapshots,
        # version diff and existing reuse candidates. The row stays visible for
        # any selected project (even when all context features are disabled);
        # export/build/decision actions stay in the CLI for this slice.
        self.engine_actions_bar = QWidget()
        self.engine_actions_bar.setObjectName("context_engine_actions_bar")
        engine_layout = QHBoxLayout(self.engine_actions_bar)
        engine_layout.setContentsMargins(0, 0, 0, 0)
        engine_layout.setSpacing(8)
        self.engine_snapshot_btn = QPushButton(ENGINE_SNAPSHOT_COPY["open_dialog"])
        self.engine_snapshot_btn.setObjectName("context_engine_snapshot_btn")
        self.engine_snapshot_btn.setToolTip(ENGINE_SNAPSHOT_COPY["open_dialog_tip"])
        self.engine_snapshot_btn.clicked.connect(
            lambda: self._trigger_action("engine_snapshot")
        )
        engine_layout.addWidget(self.engine_snapshot_btn)
        self.reuse_candidates_btn = QPushButton(ENGINE_SNAPSHOT_COPY["reuse_entry"])
        self.reuse_candidates_btn.setObjectName("context_reuse_candidates_btn")
        self.reuse_candidates_btn.setToolTip(ENGINE_SNAPSHOT_COPY["reuse_entry_tip"])
        self.reuse_candidates_btn.clicked.connect(
            lambda: self._trigger_action("reuse_candidates")
        )
        engine_layout.addWidget(self.reuse_candidates_btn)
        self.sugarcube_macro_btn = QPushButton(SUGARCUBE_MACRO_COPY['entry'])
        self.sugarcube_macro_btn.setObjectName('context_sugarcube_macro_btn')
        self.sugarcube_macro_btn.setToolTip(SUGARCUBE_MACRO_COPY['entry_tip'])
        self.sugarcube_macro_btn.clicked.connect(lambda: self._trigger_action('sugarcube_macro'))
        engine_layout.addWidget(self.sugarcube_macro_btn)
        engine_layout.addStretch(1)
        outer.addWidget(self.engine_actions_bar)

        self._refresh_action_states()
    def set_action_callbacks(self, actions: WorkbenchPageActions) -> None:
        self._actions = actions

    def activate(self, mode: WorkMode, session: WorkbenchModeSession) -> None:
        if mode not in self.supported_modes:
            raise ValueError(f"Unsupported context-library mode: {mode.value}")
        self._active_mode = mode
        # Session remains owned by MainWindow; the page only renders it when P1
        # eventually gains page-local bootstrap progress presentation.
        del session

    def status_summary_texts(self) -> dict[str, str]:
        """Return rendered summary labels for RAG, source index, and analysis."""
        return {
            "rag": self.rag_status_label.text(),
            "source_index": self.source_index_status_label.text(),
            "project_analysis": self.project_analysis_status_label.text(),
        }

    def apply_action_icons(self, resources_dir: Path, *, dark: bool) -> None:
        """Apply theme-aware icons to page-local action buttons."""
        for button, name, role in (
            (self.bootstrap_rag_btn, "folder-cog", "default"),
            (self.bootstrap_source_index_btn, "folder-cog", "default"),
            (self.project_analysis_generate_btn, "file-text", "on_accent"),
            (self.open_settings_btn, "folder-cog", "default"),
            (self.stop_btn, "player-stop", "danger"),
        ):
            if isinstance(button, QPushButton):
                set_fluent_button_icon(button, resources_dir, name, dark=dark, role=role)

    def set_context_status(
        self,
        *,
        rag_enabled: bool,
        source_index_enabled: bool,
        game_root: str,
        engine: str = "renpy",
        project_analysis_status: Mapping[str, Any] | None = None,
        project_analysis_label: str = "",
        project_analysis_enabled: bool = False,
        project_analysis_inject_enabled: bool = False,
    ) -> None:
        """Render context availability and the Project Analysis lifecycle.

        ``rag_enabled`` and ``source_index_enabled`` control their respective
        context rows. ``project_analysis_enabled`` gates lifecycle actions,
        while ``project_analysis_inject_enabled`` controls translation
        eligibility. ``project_analysis_status`` supplies artifact lifecycle
        state, and ``project_analysis_label`` optionally overrides its rendered
        label. A non-empty ``game_root`` indicates that project-scoped actions
        may run. ``engine`` controls version asset availability.
        """
        self._rag_enabled = rag_enabled
        self._source_index_enabled = source_index_enabled
        self._has_project = bool(game_root)
        self._engine = engine
        rag_supported = engine_supports_operation(engine, "bootstrap-rag")
        source_index_supported = engine_supports_operation(engine, "bootstrap-source-index")
        analysis_supported = engine_supports_operation(engine, "project-analysis-build-structure")
        root_hint = game_root or ""
        project_suffix = (
            f" · 项目 {root_hint}"
            if root_hint
            else f" · {TASK_PROJECT_GATE_COPY['project_hint']}"
        )
        self._project_analysis_enabled = project_analysis_enabled
        self._project_analysis_inject_enabled = project_analysis_inject_enabled
        self._project_analysis_status = dict(project_analysis_status or {})
        if not rag_supported:
            self.rag_status_row.set_status(f"当前引擎暂不支持{project_suffix}")
        else:
            self.rag_status_row.set_status(
                f"{'已启用' if rag_enabled else '未启用'}{project_suffix}"
                + ("" if rag_enabled else " · 请先在设置 · 上下文开启并保存")
            )
        if not source_index_supported:
            self.source_index_status_row.set_status(f"当前引擎暂不支持{project_suffix}")
        else:
            self.source_index_status_row.set_status(
                f"{'已启用' if source_index_enabled else '未启用'}{project_suffix}"
                + ("" if source_index_enabled else " · 请先在设置 · 上下文开启并保存")
            )
        if project_analysis_status and 'mv_preparation' in project_analysis_status:
            from gui_qt.user_copy import mv_context_status_label, MV_PREPARATION_COPY
            preparation = project_analysis_status['mv_preparation']
            strategy = 'Gemini Batch' if preparation.get('execution_strategy') == 'gemini_batch' else '同步'
            scope = MV_PREPARATION_COPY['scope'].format(strategy=strategy)
            self.rag_status_row.set_status(scope + ' · ' + mv_context_status_label(preparation.get('history')))
            self.source_index_status_row.set_status(scope + ' · ' + mv_context_status_label(preparation.get('source_index')))
        if project_analysis_label:
            analysis_text = project_analysis_label
        elif not analysis_supported:
            analysis_text = "当前引擎暂不支持"
        elif project_analysis_status is not None:
            from quality_review.project_analysis import format_status_label

            analysis_text = format_status_label(project_analysis_status)
        else:
            analysis_text = "未检测"
        overall = ""
        if analysis_supported:
            if not project_analysis_enabled:
                analysis_text += " · 功能未启用"
            elif project_analysis_inject_enabled and bool(
                (project_analysis_status or {}).get("injectable")
            ):
                analysis_text += " · 当前会用于翻译"
            elif project_analysis_inject_enabled:
                analysis_text += " · 尚不可用于翻译"
            else:
                analysis_text += " · 用于翻译：关闭"
        self.project_analysis_status_row.set_status(
            f"{analysis_text}{project_suffix}"
        )
        if project_analysis_status is not None:
            overall = str(project_analysis_status.get("overall_status") or "")
            self._project_analysis_present = bool(
                project_analysis_status.get("store_exists")
            ) or overall not in {"", "missing"}
        else:
            self._project_analysis_present = bool(project_analysis_label) and project_analysis_label not in {
                "未检测",
                "未生成",
            }
        if not self._has_project:
            # 无项目时统一展示「去环境检查」门禁，与其它任务页一致 (#298)。
            self.page_stack.setCurrentWidget(self.project_gate_state)
        else:
            show_status = (
                rag_enabled
                or source_index_enabled
                or project_analysis_enabled
                or self._project_analysis_present
            )
            self.page_stack.setCurrentWidget(
                self.status_page if show_status else self.empty_state
            )
        self._refresh_action_states()

    def set_bootstrap_progress(
        self,
        state: object | None,
        *,
        kind: str = "",
    ) -> None:
        """Render bootstrap progress inside the context page (#298)."""
        snapshot = coerce_progress_snapshot(state)
        if snapshot is None or not snapshot.visible:
            self.bootstrap_status_section.set_progress(None)
            self.bootstrap_status_section.setVisible(False)
            # Clear the stale snapshot so session freeze cannot persist a
            # completed/stopped run as still running (#298 review).
            self.bootstrap_status_section.set_status("", "", "", [])
            return
        self.bootstrap_status_section.setVisible(True)
        bar_text = format_progress_bar_text(snapshot)
        fact_lines = format_progress_fact_lines(snapshot)
        if snapshot.status == "stopping":
            badge_status = "warning"
            heading = (
                PROGRESS_DISPLAY_COPY["bootstrap_rag_stopping_heading"]
                if kind == "rag"
                else PROGRESS_DISPLAY_COPY["bootstrap_source_index_stopping_heading"]
            )
        else:
            badge_status = "running"
            heading = "正在预建记忆库" if kind == "rag" else "正在预建原文索引"
        self.bootstrap_status_section.set_status(
            badge_status,
            heading,
            bar_text,
            fact_lines,
        )
        self.bootstrap_status_section.set_progress(snapshot)

    def set_workflow_status(
        self,
        status: str,
        heading: str,
        message: str,
        facts: list[str] | None = None,
    ) -> None:
        """Render project-analysis workflow status inside the context page."""
        self.bootstrap_status_section.setVisible(True)
        self.bootstrap_status_section.set_status(status, heading, message, facts)

    def set_workflow_progress(self, state: object | None) -> None:
        """Render optional project-analysis progress inside the context page."""
        if state is not None and getattr(state, "visible", False):
            self.bootstrap_status_section.setVisible(True)
        self.bootstrap_status_section.set_progress(state)

    def set_workflow_facts(self, facts: list[str]) -> None:
        """Replace project-analysis workflow facts in the context page."""
        self.bootstrap_status_section.set_facts(facts)

    def workflow_status_snapshot(self) -> tuple[str, str, str, list[str]]:
        """Return (status, heading, message, facts) for session freeze."""
        if not self.bootstrap_status_section.isVisible():
            return "", "", "", []
        badge = self.bootstrap_status_section.status_badge
        status = str(badge.property("status") or "")
        heading = badge.text()
        message = self.bootstrap_status_section.message_label.text()
        facts = [
            line
            for line in self.bootstrap_status_section.facts_label.text().splitlines()
            if line.strip()
        ]
        return status, heading, message, facts

    def _trigger_open_doctor(self) -> None:
        if self._actions.action is not None:
            self._actions.action("open_doctor")

    def set_task_running(self, running: bool, operation: str = "") -> None:
        self._running = running
        if not running:
            self.stop_btn.setText("停止")
        elif operation == "project_analysis_build_structure":
            self.stop_btn.setText("停止构建")
        elif operation == "project_analysis_generate":
            self.stop_btn.setText("停止生成")
        elif operation == "project_analysis_workflow":
            self.stop_btn.setText("停止分析")
        elif operation in {"bootstrap_rag", "bootstrap_source_index"}:
            self.stop_btn.setText("停止预建")
        else:
            self.stop_btn.setText("停止任务")
        self._refresh_action_states()

    def reset_project(self) -> None:
        self.set_context_status(
            rag_enabled=False,
            source_index_enabled=False,
            game_root="",
            project_analysis_status=None,
            project_analysis_label="未检测",
        )

    def _refresh_action_states(self) -> None:
        rag_supported = engine_supports_operation(self._engine, "bootstrap-rag")
        source_index_supported = engine_supports_operation(
            self._engine, "bootstrap-source-index"
        )
        analysis_supported = engine_supports_operation(
            self._engine, "project-analysis-build-structure"
        )
        self.bootstrap_rag_btn.setEnabled(
            not self._running and self._rag_enabled and rag_supported
        )
        self.bootstrap_rag_btn.setToolTip(
            "立即预建历史译文记忆库，避免提交翻译时再耗时初始化。"
            if rag_supported
            else CONTEXT_LIBRARY_COPY["engine_unsupported"]
        )
        self.bootstrap_source_index_btn.setEnabled(
            not self._running and self._source_index_enabled and source_index_supported
        )
        self.bootstrap_source_index_btn.setToolTip(
            "立即预建原文索引库，提升上下文检索速度。"
            if source_index_supported
            else CONTEXT_LIBRARY_COPY["engine_unsupported"]
        )
        status = self._project_analysis_status
        overall = str(status.get("overall_status") or "missing")
        has_draft = bool(status.get("brief_draft_present")) or overall in {
            "draft",
            "review_required",
        }
        has_published = bool(status.get("brief_published_present"))
        if "structure_present" in status:
            has_structure = bool(status.get("structure_present"))
        else:
            # Compatibility for older/mocked status payloads.
            has_structure = bool(
                has_draft
                or has_published
                or status.get("label_count")
                or status.get("route_count")
            )

        can_manage = (
            not self._running
            and self._has_project
            and self._project_analysis_enabled
            and analysis_supported
        )

        if overall == "missing":
            self._project_analysis_primary_action = (
                "project_analysis_build_structure"
            )
            primary_text = PROJECT_ANALYSIS_COPY["start"]
            primary_tip = "导入可用剧情概要（可跳过），再构建结构并生成待审查摘要。"
        elif overall in {"failed", "stale"} or not has_structure:
            self._project_analysis_primary_action = (
                "project_analysis_build_structure"
            )
            primary_text = PROJECT_ANALYSIS_COPY["rebuild"]
            primary_tip = (
                "上次分析失败，请重新分析并查看运行日志。"  # noqa: RUF001
                if overall == "failed"
                else "项目结构不可用或已过期，将重新分析并更新项目摘要。"  # noqa: RUF001
            )
        else:
            self._project_analysis_primary_action = "project_analysis_generate"
            primary_text = (
                PROJECT_ANALYSIS_COPY["refresh"]
                if overall == "published"
                else PROJECT_ANALYSIS_COPY["generate"]
            )
            primary_tip = "基于现有结构生成或更新项目摘要；生成后仍需审查并启用。"

        self.project_analysis_generate_btn.setText(primary_text)
        if not analysis_supported:
            generate_tip = CONTEXT_LIBRARY_COPY["engine_unsupported"]
        elif can_manage:
            generate_tip = primary_tip
        else:
            generate_tip = "请先选择项目，并在设置 · 上下文启用项目剧情分析后保存。"
        self.project_analysis_generate_btn.setToolTip(generate_tip)
        self.project_analysis_generate_btn.setEnabled(can_manage)
        self.project_analysis_review_btn.setText(PROJECT_ANALYSIS_COPY["review"])
        self.project_analysis_review_btn.setEnabled(
            can_manage and (has_structure or has_draft or has_published)
        )
        self.project_analysis_publish_btn.setText(PROJECT_ANALYSIS_COPY["publish"])
        self.project_analysis_publish_btn.setEnabled(
            can_manage and has_draft and overall in {"draft", "review_required"}
        )
        self.project_analysis_unpublish_btn.setText(
            PROJECT_ANALYSIS_COPY["unpublish"]
        )
        self.project_analysis_unpublish_btn.setEnabled(
            can_manage and has_published
        )
        self.project_analysis_build_btn.setText("重新分析")
        self.project_analysis_build_btn.setEnabled(can_manage and has_structure)
        self.open_settings_btn.setEnabled(not self._running)
        self.stop_btn.setEnabled(self._running)
        self.engine_snapshot_btn.setEnabled(not self._running and self._has_project)
        snapshots_supported = engine_supports_operation(self._engine, "export-project-snapshot")
        reuse_supported = engine_supports_operation(self._engine, "build-reuse-candidates")
        self.engine_snapshot_btn.setToolTip(ENGINE_SNAPSHOT_COPY[
            "open_dialog_tip" if snapshots_supported else "snapshot_unsupported"
        ])
        self.reuse_candidates_btn.setEnabled(not self._running and self._has_project and reuse_supported)
        self.reuse_candidates_btn.setToolTip(ENGINE_SNAPSHOT_COPY[
            "reuse_entry_tip" if reuse_supported else "reuse_unsupported"
        ])
        self.sugarcube_macro_btn.setVisible(self._engine == 'sugarcube')
        self.sugarcube_macro_btn.setEnabled(not self._running and self._has_project and self._engine == 'sugarcube')
        self.context_actions.reflow()

    def _trigger_project_analysis_primary(self) -> None:
        self._trigger_action(self._project_analysis_primary_action)

    def _trigger_prebuild(self, kind: str) -> None:
        if self._running or self._actions.prebuild is None:
            return
        self._actions.prebuild(kind)

    def _trigger_action(self, name: str) -> None:
        if self._running or self._actions.action is None:
            return
        self._actions.action(name)

    def _trigger_open_settings(self) -> None:
        if not self._running and self._actions.open_settings is not None:
            self._actions.open_settings()

    def _trigger_stop(self) -> None:
        if self._running and self._actions.stop is not None:
            self._actions.stop()
