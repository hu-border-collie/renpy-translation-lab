"""Work-mode TaskControllers and project-switch registry for MainWindow (#588).

Each controller owns the ``WorkbenchModeSession`` bag, command/poller buffers,
mode-scoped runtime state, and ``reset_project()`` lifecycle for its group of
work modes so ``MainWindow._switch_game_root()`` delegates uniformly instead of
resetting dozens of fields by hand. Kept PySide6-free so controller contracts
are fast to unit-test.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .command_dispatch import CommandDispatcher, CommandKind, CommandOutputBuffer
from .work_modes import WorkMode
from .workbench_session import WorkbenchModeSession


class TaskController:
    """Base controller owning sessions, command buffers, and project reset."""

    name: str = ""
    modes: tuple[WorkMode, ...] = ()
    commands: tuple[CommandKind, ...] = ()

    def __init__(
        self,
        dispatcher: CommandDispatcher,
        *,
        page_getter: Callable[[], Any] | None = None,
    ) -> None:
        self._dispatcher = dispatcher
        self._page_getter = page_getter
        self.sessions: dict[WorkMode, WorkbenchModeSession] = {}

    def buffer_for(self, command: CommandKind) -> CommandOutputBuffer:
        """Return the ``CommandOutputBuffer`` for *command*."""
        return self._dispatcher.buffer_for(command)

    def session_for(self, mode: WorkMode) -> WorkbenchModeSession | None:
        """Return the saved ``WorkbenchModeSession`` for *mode*, if any."""
        return self.sessions.get(mode)

    def set_session(self, mode: WorkMode, session: WorkbenchModeSession) -> None:
        """Store *session* for *mode*, enforcing controller mode ownership."""
        if mode not in self.modes:
            raise ValueError(f"{type(self).__name__} does not own mode {mode!r}")
        self.sessions[mode] = session

    def has_session(self, mode: WorkMode) -> bool:
        """Return ``True`` when a session exists for *mode*."""
        return mode in self.sessions

    def clear_sessions(self) -> None:
        """Drop all stored per-mode workbench sessions."""
        self.sessions.clear()

    def clear_buffers(self) -> None:
        """Clear output buffers for every ``CommandKind`` owned by this controller."""
        for command in self.commands:
            self._dispatcher.clear_buffer(command)

    def reset_page(self) -> None:
        """Reset the associated workbench page if it has been materialized."""
        if self._page_getter is None:
            return
        page = self._page_getter()
        if page is None:
            return
        reset_fn = getattr(page, "reset_project", None)
        if callable(reset_fn):
            reset_fn()

    def reset_project(self) -> None:
        """Reset sessions, buffers, mode-scoped fields, and page state."""
        self.clear_sessions()
        self.clear_buffers()
        self._reset_state()
        self.reset_page()

    def _reset_state(self) -> None:
        """Reset controller-specific runtime fields on project switch."""


class BatchTaskController(TaskController):
    """Controller for batch translation, split/check/apply, and A/B state."""

    name = "batch"
    modes = (WorkMode.BATCH_TRANSLATION,)
    commands = (
        CommandKind.TRANSLATION_WORKFLOW,
        CommandKind.APPLY,
        CommandKind.RECHECK,
        CommandKind.PROBE,
        CommandKind.COMPARE_VARIANTS,
        CommandKind.SPLIT,
        CommandKind.REPAIR,
        CommandKind.BUILD_RETRY,
        CommandKind.SUGARCUBE_BATCH,
        CommandKind.TRANSLATE_PREFLIGHT,
    )

    def __init__(
        self,
        dispatcher: CommandDispatcher,
        *,
        page_getter: Callable[[], Any] | None = None,
        on_clear_completed_snapshot: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(dispatcher, page_getter=page_getter)
        self._on_clear_completed_snapshot = on_clear_completed_snapshot
        self.split_status_entries: list[Any] = []
        self.split_status_selected_manifest_path: str = ""
        self.completed_manifest_snapshot: dict[str, object] | None = None
        self.viewing_completed_manifest: bool = False
        self.active_apply_export_mode: str = ""
        self.retry_followup_confirmed: set[str] = set()
        self.sugarcube_batch_manifest: str = ""
        self.sugarcube_batch_identity: tuple | None = None
        self.compare_variants_names: str = ""
        self.compare_variants_temp_file: str = ""
        self.pending_translation_start: dict[str, object] | None = None

    def cleanup_compare_variants_temp_file(self) -> None:
        """Unlink any temporary A/B variants JSON file owned by this controller."""
        temp_file = self.compare_variants_temp_file
        self.compare_variants_temp_file = ""
        if not temp_file:
            return
        Path(temp_file).unlink(missing_ok=True)

    def _reset_state(self) -> None:
        self.split_status_entries = []
        self.split_status_selected_manifest_path = ""
        self.completed_manifest_snapshot = None
        self.viewing_completed_manifest = False
        self.active_apply_export_mode = ""
        self.retry_followup_confirmed.clear()
        self.sugarcube_batch_manifest = ""
        self.sugarcube_batch_identity = None
        self.compare_variants_names = ""
        self.cleanup_compare_variants_temp_file()
        self.pending_translation_start = None
        if self._on_clear_completed_snapshot is not None:
            self._on_clear_completed_snapshot()


class SyncTaskController(TaskController):
    """Controller for durable sync translation polling and shared progress state."""

    name = "sync"
    modes = (WorkMode.SYNC_TRANSLATION,)
    commands = (CommandKind.SYNC_DERIVE_PREVIEW,)

    def __init__(
        self,
        dispatcher: CommandDispatcher,
        *,
        page_getter: Callable[[], Any] | None = None,
        on_stop_durable_poll: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(dispatcher, page_getter=page_getter)
        self._on_stop_durable_poll = on_stop_durable_poll
        self.durable_status_output_lines: list[str] = []
        self.durable_status_poll_active: bool = False
        self.durable_status_run_id: str = ""
        self.durable_status_project_key: str = ""
        self.durable_status_identity_dir: Any = None
        self.workflow_progress: Any = None
        self.workflow_progress_base_facts: list[str] = []
        self.workflow_progress_run_id: str = ""
        self.progress_stopping: bool = False

    def clear_buffers(self) -> None:
        """Clear owned command buffers and the sidecar durable-status line buffer."""
        super().clear_buffers()
        self.durable_status_output_lines.clear()

    def _reset_state(self) -> None:
        if self._on_stop_durable_poll is not None:
            self._on_stop_durable_poll()
        self.durable_status_poll_active = False
        self.durable_status_run_id = ""
        self.durable_status_project_key = ""
        self.durable_status_identity_dir = None
        self.workflow_progress = None
        self.workflow_progress_base_facts = []
        self.workflow_progress_run_id = ""
        self.progress_stopping = False


class KeywordTaskController(TaskController):
    """Controller for keyword extraction and candidate review selection state."""

    name = "keyword"
    modes = (WorkMode.KEYWORD_EXTRACTION, WorkMode.SYNC_KEYWORD_EXTRACTION)
    commands = (CommandKind.SUGARCUBE_KEYWORDS, CommandKind.REVIEW_KEYWORDS)

    def __init__(
        self,
        dispatcher: CommandDispatcher,
        *,
        page_getter: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(dispatcher, page_getter=page_getter)
        self.merge_candidates_path: str = ""
        self.candidate_selection: Any = None
        self.candidate_generation: int = 0

    def _reset_state(self) -> None:
        self.merge_candidates_path = ""
        self.candidate_selection = None
        # Bump generation so any still-open candidate review refuses writes (#539).
        self.candidate_generation += 1


class RevisionTaskController(TaskController):
    """Controller for revision corpus, proposal staging, and final review cache."""

    name = "revision"
    modes = (
        WorkMode.REVISION,
        WorkMode.SYNC_REVISION,
        WorkMode.FINAL_REVIEW,
    )
    commands = (CommandKind.APPLY_REVISION,)

    def __init__(
        self,
        dispatcher: CommandDispatcher,
        *,
        page_getter: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(dispatcher, page_getter=page_getter)
        self.corpus_export_result: Any = None
        self.proposal_stage_result: dict[str, object] | None = None
        self.corpus_doctor_report_stale: bool = False
        self.final_review_findings_cache_key: tuple[str, int, bool] | None = None
        self.final_review_findings_cache: tuple[str, dict[str, object] | None] | None = None

    def _reset_state(self) -> None:
        self.corpus_export_result = None
        self.proposal_stage_result = None
        self.corpus_doctor_report_stale = False
        self.final_review_findings_cache_key = None
        self.final_review_findings_cache = None


class BootstrapTaskController(TaskController):
    """Controller for context-library bootstrap, project analysis, and doctor prep."""

    name = "bootstrap"
    modes = (
        WorkMode.BOOTSTRAP_RAG,
        WorkMode.BOOTSTRAP_SOURCE_INDEX,
        WorkMode.PROJECT_ANALYSIS,
    )
    commands = (
        CommandKind.BOOTSTRAP_RAG,
        CommandKind.BOOTSTRAP_SOURCE_INDEX,
        CommandKind.BOOTSTRAP_WORK,
        CommandKind.GENERATE_TEMPLATE,
        CommandKind.PROJECT_ANALYSIS_WORKFLOW,
        CommandKind.PROJECT_ANALYSIS_BUILD_STRUCTURE,
        CommandKind.PROJECT_ANALYSIS_GENERATE,
        CommandKind.PROJECT_ANALYSIS_PUBLISH,
        CommandKind.PROJECT_ANALYSIS_UNPUBLISH,
        CommandKind.SUGARCUBE_MACRO_DRAFT,
        CommandKind.DOCTOR,
        CommandKind.PROFILE_PROBE,
        CommandKind.PROFILE_MODELS,
    )

    def __init__(
        self,
        dispatcher: CommandDispatcher,
        *,
        page_getter: Callable[[], Any] | None = None,
        on_stop_eta_timer: Callable[[], None] | None = None,
        on_stop_doctor_timer: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(dispatcher, page_getter=page_getter)
        self._on_stop_eta_timer = on_stop_eta_timer
        self._on_stop_doctor_timer = on_stop_doctor_timer
        self.bootstrap_progress: Any = None
        self.bootstrap_progress_tracker: Any = None
        self.sugarcube_macro_draft_path: str = ""
        self.doctor_summary_mode: str = ""
        self.doctor_summary_status: str = ""
        self.doctor_check_completed: bool = False
        self.doctor_run_identity: str | None = None
        self.doctor_process_error: str = ""
        self.doctor_stop_reason: str = ""
        self.last_doctor_report: dict | None = None
        self.last_doctor_report_game_root: str = ""

    def discard_active_doctor(self, *, runner_active: bool) -> None:
        """Release old-project doctor ownership before killing or switching roots."""
        if self._on_stop_doctor_timer is not None:
            self._on_stop_doctor_timer()
        self.doctor_run_identity = None
        self._dispatcher.clear_buffer(CommandKind.DOCTOR)
        self.doctor_stop_reason = "discarded" if runner_active else ""

    def _reset_state(self) -> None:
        if self._on_stop_eta_timer is not None:
            self._on_stop_eta_timer()
        self.bootstrap_progress = None
        self.bootstrap_progress_tracker = None
        self.sugarcube_macro_draft_path = ""
        self.doctor_summary_mode = ""
        self.doctor_summary_status = ""
        self.doctor_check_completed = False
        self.doctor_process_error = ""
        self.last_doctor_report = None
        self.last_doctor_report_game_root = ""
        # Keep doctor_stop_reason == "discarded" so late output from a dying
        # previous-project doctor process cannot publish into the new project.
        if self.doctor_stop_reason != "discarded":
            self.doctor_stop_reason = ""


class TaskControllerRegistry:
    """Validated registry holding all 5 work-mode TaskControllers."""

    def __init__(
        self,
        *,
        batch: BatchTaskController,
        sync: SyncTaskController,
        keyword: KeywordTaskController,
        revision: RevisionTaskController,
        bootstrap: BootstrapTaskController,
    ) -> None:
        self.batch = batch
        self.sync = sync
        self.keyword = keyword
        self.revision = revision
        self.bootstrap = bootstrap
        self._controllers: tuple[TaskController, ...] = (
            batch,
            sync,
            keyword,
            revision,
            bootstrap,
        )
        self._by_mode: dict[WorkMode, TaskController] = {}
        seen_commands: set[CommandKind] = set()
        for controller in self._controllers:
            for mode in controller.modes:
                if mode in self._by_mode:
                    raise ValueError(f"Duplicate WorkMode ownership: {mode!r}")
                self._by_mode[mode] = controller
            for command in controller.commands:
                if command in seen_commands:
                    raise ValueError(f"Duplicate CommandKind ownership: {command!r}")
                seen_commands.add(command)
        missing_modes = set(WorkMode) - set(self._by_mode)
        if missing_modes:
            raise ValueError(f"Unowned WorkModes: {sorted(m.value for m in missing_modes)}")
        missing_commands = set(CommandKind) - seen_commands
        if missing_commands:
            raise ValueError(
                f"Unowned CommandKinds: {sorted(c.value for c in missing_commands)}"
            )

    def controllers(self) -> tuple[TaskController, ...]:
        """Return all registered controllers in deterministic order."""
        return self._controllers

    def for_mode(self, mode: WorkMode) -> TaskController:
        """Return the controller that owns *mode*."""
        return self._by_mode[mode]

    def session_for(self, mode: WorkMode) -> WorkbenchModeSession | None:
        """Return the saved session for *mode*, if any."""
        return self.for_mode(mode).session_for(mode)

    def set_session(self, mode: WorkMode, session: WorkbenchModeSession) -> None:
        """Save *session* on the controller owning *mode*."""
        self.for_mode(mode).set_session(mode, session)

    def has_session(self, mode: WorkMode) -> bool:
        """Return ``True`` when *mode* has a stored session."""
        return self.for_mode(mode).has_session(mode)

    def clear_all_sessions(self) -> None:
        """Clear saved sessions across every controller."""
        for controller in self._controllers:
            controller.clear_sessions()

    def reset_all_projects(self) -> None:
        """Run ``reset_project()`` on every registered controller."""
        for controller in self._controllers:
            controller.reset_project()
