from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gui_qt.command_dispatch import CommandDispatcher, CommandKind, CommandSpec
from gui_qt.task_controllers import (
    BatchTaskController,
    BootstrapTaskController,
    KeywordTaskController,
    RevisionTaskController,
    SyncTaskController,
    TaskControllerRegistry,
)
from gui_qt.work_modes import WorkMode
from gui_qt.workbench_session import WorkbenchModeSession

try:
    from gui_qt.app import MainWindow
except ImportError as exc:
    MainWindow = None  # type: ignore[assignment]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


def _make_dispatcher() -> CommandDispatcher:
    return CommandDispatcher(CommandSpec(kind=kind) for kind in CommandKind)


def _make_registry(
    dispatcher: CommandDispatcher | None = None,
    *,
    pages: dict[str, object] | None = None,
    on_clear_completed_snapshot=None,
    on_stop_durable_poll=None,
    on_stop_eta_timer=None,
    on_stop_doctor_timer=None,
) -> TaskControllerRegistry:
    disp = dispatcher or _make_dispatcher()
    page_map = pages or {}
    return TaskControllerRegistry(
        batch=BatchTaskController(
            disp,
            page_getter=lambda: page_map.get("batch"),
            on_clear_completed_snapshot=on_clear_completed_snapshot,
        ),
        sync=SyncTaskController(
            disp,
            page_getter=lambda: page_map.get("sync"),
            on_stop_durable_poll=on_stop_durable_poll,
        ),
        keyword=KeywordTaskController(
            disp,
            page_getter=lambda: page_map.get("keyword"),
        ),
        revision=RevisionTaskController(
            disp,
            page_getter=lambda: page_map.get("revision"),
        ),
        bootstrap=BootstrapTaskController(
            disp,
            page_getter=lambda: page_map.get("bootstrap"),
            on_stop_eta_timer=on_stop_eta_timer,
            on_stop_doctor_timer=on_stop_doctor_timer,
        ),
    )


class TaskControllerUnitTests(unittest.TestCase):
    def test_registry_partitions_all_work_modes_and_commands(self) -> None:
        registry = _make_registry()
        owned_modes: list[WorkMode] = []
        owned_commands: list[CommandKind] = []
        for controller in registry.controllers():
            owned_modes.extend(controller.modes)
            owned_commands.extend(controller.commands)

        self.assertEqual(len(owned_modes), len(set(owned_modes)))
        self.assertEqual(set(owned_modes), set(WorkMode))
        self.assertEqual(len(owned_commands), len(set(owned_commands)))
        self.assertEqual(set(owned_commands), set(CommandKind))

    def test_registry_rejects_duplicate_mode_or_missing_command(self) -> None:
        disp = _make_dispatcher()

        class _DupModeBatch(BatchTaskController):
            modes = (WorkMode.BATCH_TRANSLATION, WorkMode.SYNC_TRANSLATION)

        with self.assertRaises(ValueError):
            TaskControllerRegistry(
                batch=_DupModeBatch(disp),
                sync=SyncTaskController(disp),
                keyword=KeywordTaskController(disp),
                revision=RevisionTaskController(disp),
                bootstrap=BootstrapTaskController(disp),
            )

        class _MissingCmdKeyword(KeywordTaskController):
            commands = ()

        with self.assertRaises(ValueError):
            TaskControllerRegistry(
                batch=BatchTaskController(disp),
                sync=SyncTaskController(disp),
                keyword=_MissingCmdKeyword(disp),
                revision=RevisionTaskController(disp),
                bootstrap=BootstrapTaskController(disp),
            )

    def test_session_ownership_enforced_per_controller(self) -> None:
        registry = _make_registry()
        session = WorkbenchModeSession(writeback_manifest_path="C:/batch/manifest.json")
        registry.set_session(WorkMode.BATCH_TRANSLATION, session)
        self.assertTrue(registry.has_session(WorkMode.BATCH_TRANSLATION))
        self.assertIs(registry.session_for(WorkMode.BATCH_TRANSLATION), session)

        with self.assertRaises(ValueError):
            registry.keyword.set_session(WorkMode.BATCH_TRANSLATION, session)

    def test_reset_all_projects_clears_state_buffers_temp_files_and_pages(self) -> None:
        disp = _make_dispatcher()
        pages = {
            name: mock.Mock()
            for name in ("batch", "sync", "keyword", "revision", "bootstrap")
        }
        cleared_snapshots: list[bool] = []
        stopped_polls: list[bool] = []
        stopped_eta: list[bool] = []
        stopped_doctor: list[bool] = []
        registry = _make_registry(
            disp,
            pages=pages,
            on_clear_completed_snapshot=lambda: cleared_snapshots.append(True),
            on_stop_durable_poll=lambda: stopped_polls.append(True),
            on_stop_eta_timer=lambda: stopped_eta.append(True),
            on_stop_doctor_timer=lambda: stopped_doctor.append(True),
        )

        with tempfile.NamedTemporaryFile(delete=False) as handle:
            temp_ab_path = Path(handle.name)
        try:
            self.assertTrue(temp_ab_path.exists())
            registry.batch.split_status_entries = ["entry"]
            registry.batch.split_status_selected_manifest_path = "C:/split.json"
            registry.batch.completed_manifest_snapshot = {"manifest_path": "C:/done.json"}
            registry.batch.viewing_completed_manifest = True
            registry.batch.active_apply_export_mode = "apply"
            registry.batch.retry_followup_confirmed = {"retry.json"}
            registry.batch.sugarcube_batch_manifest = "C:/sc.json"
            registry.batch.sugarcube_batch_identity = ("sc",)
            registry.batch.compare_variants_names = "baseline,rag_on"
            registry.batch.compare_variants_temp_file = str(temp_ab_path)
            registry.batch.pending_translation_start = {"mode": WorkMode.BATCH_TRANSLATION}
            registry.set_session(
                WorkMode.BATCH_TRANSLATION,
                WorkbenchModeSession(writeback_manifest_path="C:/old.json"),
            )
            disp.buffer_for(CommandKind.APPLY).stdout_lines.append("apply-line")

            registry.sync.durable_status_output_lines.append("status-line")
            registry.sync.durable_status_poll_active = True
            registry.sync.durable_status_run_id = "run-1"
            registry.sync.durable_status_project_key = "C:/game"
            registry.sync.durable_status_identity_dir = object()
            registry.sync.workflow_progress = object()
            registry.sync.workflow_progress_base_facts = ["fact"]
            registry.sync.workflow_progress_run_id = "run-1"
            registry.sync.progress_stopping = True

            registry.keyword.merge_candidates_path = "C:/cand.jsonl"
            registry.keyword.candidate_selection = object()
            registry.keyword.candidate_generation = 4
            disp.buffer_for(CommandKind.SUGARCUBE_KEYWORDS).stdout_lines.append("kw-line")

            registry.revision.corpus_export_result = object()
            registry.revision.proposal_stage_result = {"staged": True}
            registry.revision.corpus_doctor_report_stale = True
            registry.revision.final_review_findings_cache_key = ("p", 1, True)
            registry.revision.final_review_findings_cache = ("fp", {"findings": []})
            disp.buffer_for(CommandKind.APPLY_REVISION).stdout_lines.append("rev-line")

            registry.bootstrap.bootstrap_progress = object()
            registry.bootstrap.bootstrap_progress_tracker = object()
            registry.bootstrap.sugarcube_macro_draft_path = "C:/macro.json"
            registry.bootstrap.doctor_summary_mode = "can_generate_template"
            registry.bootstrap.doctor_summary_status = "ready"
            registry.bootstrap.doctor_check_completed = True
            registry.bootstrap.doctor_process_error = "old error"
            registry.bootstrap.last_doctor_report = {"ok": True}
            registry.bootstrap.last_doctor_report_game_root = "C:/game"
            disp.buffer_for(CommandKind.DOCTOR).stdout_lines.append("doctor-line")
            registry.bootstrap.discard_active_doctor(runner_active=True)

            registry.reset_all_projects()

            self.assertFalse(temp_ab_path.exists())
            self.assertEqual(cleared_snapshots, [True])
            self.assertEqual(stopped_polls, [True])
            self.assertEqual(stopped_eta, [True])
            self.assertEqual(stopped_doctor, [True])
            for page in pages.values():
                page.reset_project.assert_called_once_with()

            self.assertEqual(registry.batch.split_status_entries, [])
            self.assertEqual(registry.batch.split_status_selected_manifest_path, "")
            self.assertIsNone(registry.batch.completed_manifest_snapshot)
            self.assertFalse(registry.batch.viewing_completed_manifest)
            self.assertEqual(registry.batch.active_apply_export_mode, "")
            self.assertEqual(registry.batch.retry_followup_confirmed, set())
            self.assertEqual(registry.batch.sugarcube_batch_manifest, "")
            self.assertIsNone(registry.batch.sugarcube_batch_identity)
            self.assertEqual(registry.batch.compare_variants_names, "")
            self.assertEqual(registry.batch.compare_variants_temp_file, "")
            self.assertIsNone(registry.batch.pending_translation_start)
            self.assertFalse(registry.has_session(WorkMode.BATCH_TRANSLATION))

            self.assertEqual(registry.sync.durable_status_output_lines, [])
            self.assertFalse(registry.sync.durable_status_poll_active)
            self.assertEqual(registry.sync.durable_status_run_id, "")
            self.assertEqual(registry.sync.durable_status_project_key, "")
            self.assertIsNone(registry.sync.durable_status_identity_dir)
            self.assertIsNone(registry.sync.workflow_progress)
            self.assertEqual(registry.sync.workflow_progress_base_facts, [])
            self.assertEqual(registry.sync.workflow_progress_run_id, "")
            self.assertFalse(registry.sync.progress_stopping)

            self.assertEqual(registry.keyword.merge_candidates_path, "")
            self.assertIsNone(registry.keyword.candidate_selection)
            self.assertEqual(registry.keyword.candidate_generation, 5)

            self.assertIsNone(registry.revision.corpus_export_result)
            self.assertIsNone(registry.revision.proposal_stage_result)
            self.assertFalse(registry.revision.corpus_doctor_report_stale)
            self.assertIsNone(registry.revision.final_review_findings_cache_key)
            self.assertIsNone(registry.revision.final_review_findings_cache)

            self.assertIsNone(registry.bootstrap.bootstrap_progress)
            self.assertIsNone(registry.bootstrap.bootstrap_progress_tracker)
            self.assertEqual(registry.bootstrap.sugarcube_macro_draft_path, "")
            self.assertEqual(registry.bootstrap.doctor_summary_mode, "")
            self.assertEqual(registry.bootstrap.doctor_summary_status, "")
            self.assertFalse(registry.bootstrap.doctor_check_completed)
            self.assertEqual(registry.bootstrap.doctor_process_error, "")
            self.assertIsNone(registry.bootstrap.last_doctor_report)
            self.assertEqual(registry.bootstrap.last_doctor_report_game_root, "")
            self.assertEqual(registry.bootstrap.doctor_stop_reason, "discarded")

            for cmd in (
                CommandKind.APPLY,
                CommandKind.SUGARCUBE_KEYWORDS,
                CommandKind.APPLY_REVISION,
                CommandKind.DOCTOR,
            ):
                self.assertEqual(disp.buffer_for(cmd).stdout_lines, [])
        finally:
            temp_ab_path.unlink(missing_ok=True)


@unittest.skipIf(MainWindow is None, f"GUI dependencies are unavailable: {IMPORT_ERROR}")
class MainWindowTaskControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.window = MainWindow.__new__(MainWindow)

    def test_mainwindow_controllers_cover_all_modes_and_commands(self) -> None:
        registry = self.window._task_controllers()
        modes = {m for c in registry.controllers() for m in c.modes}
        commands = {cmd for c in registry.controllers() for cmd in c.commands}
        self.assertEqual(modes, set(WorkMode))
        self.assertEqual(commands, set(CommandKind))

    def test_controller_fields_reflect_single_source_of_truth(self) -> None:
        registry = self.window._task_controllers()
        self.window._keyword_merge_candidates_path = "C:/from_window.jsonl"
        self.assertEqual(registry.keyword.merge_candidates_path, "C:/from_window.jsonl")
        self.assertNotIn("_keyword_merge_candidates_path", self.window.__dict__)

        registry.revision.corpus_doctor_report_stale = True
        self.assertTrue(self.window._revision_corpus_doctor_report_stale)

    def test_switch_game_root_resets_all_controllers_and_pages(self) -> None:
        w = self.window
        w.state = mock.Mock()
        w.state.set_game_root.return_value = (Path("C:/Games/Next/work"), False)
        w.runner = mock.Mock()
        w.runner.is_running.return_value = True
        w._active_command = CommandKind.DOCTOR
        w._doctor_timeout_timer = mock.Mock()
        w._bootstrap_progress_eta_timer = mock.Mock()
        w._durable_status_poll_timer = mock.Mock()
        w._durable_status_runner = None
        w._refresh_project_label = mock.Mock()
        w._load_config_to_ui = mock.Mock()
        w._mv_project_setup_available = mock.Mock(return_value=False)
        w._set_doctor_summary = mock.Mock()
        w._set_workflow_summary = mock.Mock()
        w._set_writeback_summary = mock.Mock()
        w._apply_work_mode_ui = mock.Mock()
        w._refresh_diagnostics_context = mock.Mock()
        w._invalidate_manifest_caches = mock.Mock()
        w._append_log = mock.Mock()
        w._clear_game_root_redirect_notice = mock.Mock()
        w._set_task_running = mock.Mock()
        w._update_completed_manifest_entry_ui = mock.Mock()
        w._capture_mode_session = mock.Mock(return_value=WorkbenchModeSession())

        pages = {}
        for attr in (
            "batch_translation_page",
            "sync_translation_page",
            "keywords_page",
            "revision_page",
            "context_library_page",
        ):
            page = mock.Mock()
            setattr(w, attr, page)
            pages[attr] = page

        w._split_status_entries = ["x"]
        w._completed_manifest_snapshot = {"manifest_path": "C:/old.json"}
        w._viewing_completed_manifest = True
        w._durable_status_output_lines.append("old-status")
        w._durable_status_poll_active = True
        w._keyword_candidate_generation = 2
        w._keyword_candidate_selection = object()
        w._revision_proposal_stage_result = {"staged": True}
        w._doctor_check_completed = True
        w._doctor_run_identity = "old-project"
        w._command_dispatcher().buffer_for(CommandKind.DOCTOR).stdout_lines.append("old-doc")

        self.assertTrue(w._switch_game_root("C:/Games/Next/work"))

        for page in pages.values():
            page.reset_project.assert_called_once_with()
        self.assertEqual(w._split_status_entries, [])
        self.assertIsNone(w._completed_manifest_snapshot)
        self.assertFalse(w._viewing_completed_manifest)
        self.assertEqual(w._durable_status_output_lines, [])
        self.assertFalse(w._durable_status_poll_active)
        self.assertEqual(w._keyword_candidate_generation, 3)
        self.assertIsNone(w._keyword_candidate_selection)
        self.assertIsNone(w._revision_proposal_stage_result)
        self.assertFalse(w._doctor_check_completed)
        self.assertIsNone(w._doctor_run_identity)
        self.assertEqual(w._doctor_stop_reason, "discarded")
        self.assertEqual(
            w._command_dispatcher().buffer_for(CommandKind.DOCTOR).stdout_lines,
            [],
        )
        w._doctor_timeout_timer.stop.assert_called_once_with()
        w._bootstrap_progress_eta_timer.stop.assert_called_once_with()

    def test_mode_sessions_removed_and_switch_game_root_delegates_reset(self) -> None:
        app_path = Path(__file__).resolve().parents[3] / "gui_qt" / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"), filename=str(app_path))

        mode_session_refs = [
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "_mode_sessions"
        ]
        self.assertEqual(mode_session_refs, [])

        switch_fn = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_switch_game_root"
        )
        called_attrs = {
            node.func.attr
            for node in ast.walk(switch_fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertIn("reset_all_projects", called_attrs)
        self.assertNotIn("reset_project", called_attrs)


if __name__ == "__main__":
    unittest.main()
