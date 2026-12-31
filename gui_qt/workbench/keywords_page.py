"""Persistent keywords/terminology page for the workbench stack (#176 P3)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui_qt.appearance.icon_provider import set_fluent_button_icon
from gui_qt.widgets.empty_state import EmptyStateWidget
from ..user_copy import KEYWORD_CANDIDATE_COPY, TASK_PROJECT_GATE_COPY
from ..work_modes import WorkMode, work_mode_submode_label
from ..workbench_session import WorkbenchModeSession
from .page_contract import WorkbenchPageActions
from .task_controls import TaskPageLayout, task_status_has_result


class KeywordsPage(QFrame):
    """Page-local controls for batch and synchronous keyword extraction."""

    supported_modes = (
        WorkMode.KEYWORD_EXTRACTION,
        WorkMode.SYNC_KEYWORD_EXTRACTION,
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("keywords_page")
        self.setAccessibleName("关键词与术语工作台")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._actions = WorkbenchPageActions()
        self._running = False
        self._active_mode = WorkMode.KEYWORD_EXTRACTION

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.page_stack = QStackedWidget()
        self.page_stack.setObjectName("keywords_page_stack")
        outer.addWidget(self.page_stack)

        # Project gate (#298/#316): until project prep passes, the only
        # dominant action is 去环境检查.
        self.empty_state = EmptyStateWidget(
            "",
            TASK_PROJECT_GATE_COPY["title"],
            TASK_PROJECT_GATE_COPY["keywords_body"],
            action_text=TASK_PROJECT_GATE_COPY["action"],
            action_style="primary",
        )
        self.empty_state.setObjectName("keywords_empty_state")
        self.empty_state.action_clicked.connect(self._trigger_open_doctor)
        self.page_stack.addWidget(self.empty_state)

        self.content_page = QWidget()
        self.content_page.setObjectName("keywords_content")
        self.task_layout = TaskPageLayout(self.content_page)

        self.mode_combo = QComboBox()
        self.mode_combo.setObjectName("keywords_mode_combo")
        for mode in self.supported_modes:
            self.mode_combo.addItem(work_mode_submode_label(mode), mode.value)
        self.mode_combo.currentIndexChanged.connect(self._trigger_mode_change)
        self.mode_label = self.task_layout.add_mode_selector(
            "关键词 / 术语模式：",
            self.mode_combo,
        )

        self.actions = self.task_layout.add_section(
            "关键词任务",
            role="keywords",
        )
        self.start_btn = QPushButton("提取关键词")
        self.start_btn.setObjectName("keywords_start_btn")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._trigger_start)
        self.actions.add_action(self.start_btn, min_width=108)

        self.codex_export_btn = QPushButton(KEYWORD_CANDIDATE_COPY["sugarcube_codex_start"])
        self.codex_export_btn.setObjectName("keywords_codex_export_btn")
        self.codex_export_btn.setToolTip(KEYWORD_CANDIDATE_COPY["sugarcube_codex_tooltip"])
        self.codex_export_btn.setVisible(False)
        self.codex_export_btn.setEnabled(False)
        self.codex_export_btn.clicked.connect(self._trigger_codex_export)
        self.actions.add_action(self.codex_export_btn, min_width=136)

        self.resume_btn = QPushButton("继续提取")
        self.resume_btn.setObjectName("keywords_resume_btn")
        self.resume_btn.setEnabled(False)
        self.resume_btn.clicked.connect(self._trigger_resume)
        self.actions.add_action(self.resume_btn, min_width=108)

        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("keywords_stop_btn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._trigger_stop)
        self.actions.add_action(self.stop_btn, min_width=80)

        # #539: an explicitly named entry that works without any extraction
        # result, so an existing external candidate JSONL stays reachable.
        self.open_candidates_btn = QPushButton(KEYWORD_CANDIDATE_COPY["open_action"])
        self.open_candidates_btn.setObjectName("keywords_open_candidates_btn")
        self.open_candidates_btn.setEnabled(False)
        self.open_candidates_btn.setToolTip(KEYWORD_CANDIDATE_COPY["open_tooltip"])
        self.open_candidates_btn.clicked.connect(self._trigger_open_candidates)
        self.actions.add_action(self.open_candidates_btn, min_width=124)

        self.review_saved_btn = QPushButton(KEYWORD_CANDIDATE_COPY["review_action"])
        self.review_saved_btn.setObjectName("keywords_review_saved_btn")
        self.review_saved_btn.setEnabled(False)
        self.review_saved_btn.setToolTip(KEYWORD_CANDIDATE_COPY["review_tooltip"])
        self.review_saved_btn.clicked.connect(self._trigger_review_saved)
        self.actions.add_action(self.review_saved_btn, min_width=116)

        self.merge_btn = QPushButton(KEYWORD_CANDIDATE_COPY["merge_action"])
        self.merge_btn.setObjectName("keywords_merge_btn")
        self.merge_btn.setEnabled(False)
        self.merge_btn.setToolTip(KEYWORD_CANDIDATE_COPY["merge_tooltip"])
        self.merge_btn.clicked.connect(self._trigger_merge)
        self.actions.add_action(self.merge_btn, min_width=160)
        self.actions.finish_setup()

        self.result_hint = self.task_layout.add_result_hint(
            "提取完成后，可在此审核并合并术语候选。"
        )

        # Candidate context loaded from the standalone entry: source, file,
        # counts and the current project glossary target (#539). Hidden until a
        # candidate file is actually loaded so the idle page stays compact.
        self.candidate_info_label = QLabel("")
        self.candidate_info_label.setObjectName("keywords_candidate_info")
        self.candidate_info_label.setWordWrap(True)
        self.candidate_info_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.candidate_info_label.setVisible(False)
        self.task_layout.root.addWidget(self.candidate_info_label)

        self.status_section = self.task_layout.add_status_section(
            TASK_PROJECT_GATE_COPY["status_section_title"]
        )
        self.page_stack.addWidget(self.content_page)
        self.page_stack.setCurrentWidget(self.empty_state)

    def preferred_height(self, width: int) -> int:
        """Return the layout's word-wrap-aware height for the current page width."""
        return self.task_layout.preferred_height(width)

    def set_action_callbacks(self, actions: WorkbenchPageActions) -> None:
        self._actions = actions

    def set_project_ready(self, ready: bool) -> None:
        """Show the environment-check gate until project prep is done.

        Existing task results keep the content view visible: the gate only
        controls operation availability, never hides finished results (#298).
        """
        self._project_ready = bool(ready)
        if self._project_ready:
            self.page_stack.setCurrentWidget(self.content_page)
            return
        status, _heading, _message, _facts = self.workflow_status_snapshot()
        has_result = task_status_has_result(status)
        self.page_stack.setCurrentWidget(
            self.content_page if has_result else self.empty_state
        )

    def set_workflow_status(
        self,
        status: str,
        heading: str,
        message: str,
        facts: list[str] | None = None,
    ) -> None:
        """Render workflow progress inside the page (#298)."""
        self.status_section.set_status(status, heading, message, facts)

    def set_workflow_progress(self, state: object | None) -> None:
        """Render an optional progress bar inside the page."""
        self.status_section.set_progress(state)

    def set_workflow_facts(self, facts: list[str]) -> None:
        """Replace the workflow facts shown in the page status section."""
        self.status_section.set_facts(facts)

    def set_writeback_status(self, summary: object | None) -> None:
        """Render the writeback/merge result inside the page (#298)."""
        if summary is None:
            return
        self.status_section.set_status(
            getattr(summary, "status", "idle"),
            getattr(summary, "heading", ""),
            getattr(summary, "message", ""),
            list(getattr(summary, "facts", []) or []),
        )
        self.status_section.set_details(getattr(summary, "findings", None))


    def workflow_status_snapshot(self) -> tuple[str, str, str, list[str]]:
        """Return (status, heading, message, facts) for session freeze."""
        badge = self.status_section.status_badge
        status = str(badge.property("status") or "")
        heading = badge.text()
        message = self.status_section.message_label.text()
        facts = [
            line
            for line in self.status_section.facts_label.text().splitlines()
            if line.strip()
        ]
        return status, heading, message, facts

    def _trigger_open_doctor(self) -> None:
        if self._actions.action is not None:
            self._actions.action("open_doctor")

    def activate(self, mode: WorkMode, session: WorkbenchModeSession) -> None:
        if mode not in self.supported_modes:
            raise ValueError(f"Unsupported keywords mode: {mode.value}")
        self._active_mode = mode
        index = self.mode_combo.findData(mode.value)
        if index >= 0:
            blocked = self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(index)
            self.mode_combo.blockSignals(blocked)
        del session

    def set_task_running(self, running: bool) -> None:
        self._running = running
        self.mode_combo.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        if running:
            self.start_btn.setEnabled(False)
            self.codex_export_btn.setEnabled(False)
            self.resume_btn.setEnabled(False)
            self.open_candidates_btn.setEnabled(False)
            self.review_saved_btn.setEnabled(False)
            self.merge_btn.setEnabled(False)

    def set_stop_label(self, text: str) -> None:
        """Update the label of the page-local stop button."""
        self.stop_btn.setText(text)

    def set_engine_chrome(
        self,
        *,
        start_label: str,
        mode_selector_visible: bool,
        codex_export_visible: bool = False,
    ) -> None:
        """Update start label, batch/sync mode-selector, and codex export visibility."""
        self.start_btn.setText(start_label)
        self.codex_export_btn.setVisible(codex_export_visible)
        self.mode_label.setVisible(mode_selector_visible)
        self.mode_combo.setVisible(mode_selector_visible)

    def apply_action_icons(self, resources_dir: Path, *, dark: bool) -> None:
        """Apply theme-aware icons to page-local action buttons."""
        for button, name, role in (
            (self.start_btn, "language", "on_accent"),
            (self.resume_btn, "player-play", "default"),
            (self.stop_btn, "player-stop", "danger"),
            (self.review_saved_btn, "file-text", "default"),
            (self.merge_btn, "file-import", "default"),
        ):
            if isinstance(button, QPushButton):
                set_fluent_button_icon(button, resources_dir, name, dark=dark, role=role)

    def set_controls(
        self,
        *,
        start_enabled: bool,
        resume_enabled: bool,
        resume_visible: bool,
        resume_label: str,
        merge_enabled: bool,
        merge_message: str,
        open_enabled: bool = True,
        open_message: str = "",
        codex_export_enabled: bool = False,
        review_saved_enabled: bool = False,
        review_saved_visible: bool = True,
        review_saved_message: str = "",
    ) -> None:
        self.start_btn.setEnabled(start_enabled and not self._running)
        self.codex_export_btn.setEnabled(codex_export_enabled and not self._running)
        self.resume_btn.setVisible(resume_visible)
        self.resume_btn.setText(resume_label)
        self.resume_btn.setEnabled(resume_enabled and not self._running)
        # The 打开候选文件 entry stays available without extraction results; the
        # coordinator only disables it while running or before project prep and
        # explains the reason through this tooltip (#539).
        self.open_candidates_btn.setEnabled(open_enabled and not self._running)
        self.open_candidates_btn.setToolTip(
            open_message or KEYWORD_CANDIDATE_COPY["open_tooltip"]
        )
        self.review_saved_btn.setVisible(review_saved_visible)
        self.review_saved_btn.setEnabled(review_saved_enabled and not self._running)
        self.review_saved_btn.setToolTip(
            review_saved_message or KEYWORD_CANDIDATE_COPY["review_tooltip"]
        )
        self.merge_btn.setEnabled(merge_enabled and not self._running)
        self.result_hint.setText(merge_message)
        self.task_layout.reflow()
        self.updateGeometry()

    def set_candidate_context(self, text: str) -> None:
        """Show the loaded candidate source, counts and glossary target (#539)."""
        self.candidate_info_label.setText(text)
        self.candidate_info_label.setVisible(bool(text))
        self.task_layout.reflow()
        self.updateGeometry()

    def reset_project(self) -> None:
        self.set_task_running(False)
        self.status_section.set_status("", "", "", [])
        self.status_section.set_progress(None)
        self.set_candidate_context("")
        self.set_controls(
            start_enabled=False,
            resume_enabled=False,
            resume_visible=True,
            resume_label="继续提取",
            merge_enabled=False,
            merge_message="项目已切换；请先完成环境检查并重新提取关键词。",
            open_enabled=False,
            open_message="项目已切换；请先完成环境检查，再打开候选文件。",
        )

    def _trigger_mode_change(self) -> None:
        mode = WorkMode(str(self.mode_combo.currentData()))
        if not self._running and mode != self._active_mode and self._actions.select_mode is not None:
            self._actions.select_mode(mode)

    def _trigger_start(self) -> None:
        if not self._running and self._actions.start is not None:
            self._actions.start()

    def _trigger_codex_export(self) -> None:
        if (
            not self._running
            and self.codex_export_btn.isEnabled()
            and self._actions.action is not None
        ):
            self._actions.action("sugarcube_codex_keywords")

    def _trigger_resume(self) -> None:
        if not self._running and self._actions.resume is not None:
            self._actions.resume()

    def _trigger_stop(self) -> None:
        if self._running and self._actions.stop is not None:
            self._actions.stop()

    def _trigger_open_candidates(self) -> None:
        if (
            not self._running
            and self.open_candidates_btn.isEnabled()
            and self._actions.open_candidates is not None
        ):
            self._actions.open_candidates()

    def _trigger_review_saved(self) -> None:
        if (
            not self._running
            and self.review_saved_btn.isEnabled()
            and self._actions.action is not None
        ):
            self._actions.action("review_saved_keywords")

    def _trigger_merge(self) -> None:
        if not self._running and self.merge_btn.isEnabled() and self._actions.writeback is not None:
            self._actions.writeback()
