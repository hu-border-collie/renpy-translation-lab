"""P1 unified progress migration tests for primary translation workflows."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication

    from gui_qt.app import MainWindow
    from gui_qt.work_modes import WorkMode
    from gui_qt.workbench.context_library_page import ContextLibraryPage
    from gui_qt.workbench.keywords_page import KeywordsPage
    from gui_qt.workbench.sync_translation_page import SyncTranslationPage
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    MainWindow = None  # type: ignore[assignment,misc]
    WorkMode = None  # type: ignore[assignment,misc]
    ContextLibraryPage = None  # type: ignore[assignment,misc]
    KeywordsPage = None  # type: ignore[assignment,misc]
    SyncTranslationPage = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from foundation import cli_contract
from gui_qt.reports.bootstrap_report import (
    bootstrap_progress_snapshot,
    create_bootstrap_progress_state,
    update_bootstrap_progress_from_line,
)
from gui_qt.reports.keyword_report import (
    sync_keyword_progress_from_manifest,
    sync_keyword_progress_snapshot,
)
from gui_qt.reports.progress_display import (
    format_progress_bar_text,
    format_progress_fact_lines,
    progress_visual_state,
)
from gui_qt.reports.workflow_progress import (
    WorkflowProgressState,
    create_workflow_progress_state,
    update_workflow_progress_from_line,
)
from gui_qt.workflows.sync_translation_workflow import (
    SyncTranslationWorkflow,
    durable_sync_progress_snapshot,
)
from tests.fixtures.progress_events import (
    DURABLE_SYNC_CANCEL_REQUESTED_SNAPSHOT,
    DURABLE_SYNC_CANCELLED_SNAPSHOT,
    DURABLE_SYNC_COMPLETED_SNAPSHOT,
    DURABLE_SYNC_FAILED_SNAPSHOT,
    DURABLE_SYNC_PARTIAL_SNAPSHOT,
    DURABLE_SYNC_PREPARING_SNAPSHOT,
    DURABLE_SYNC_RUNNING_SNAPSHOT,
    DURABLE_SYNC_WAITING_SNAPSHOT,
    MV_BOOTSTRAP_STDERR_SEQUENCE,
    RENPY_SOURCE_INDEX_STDERR_SEQUENCE,
    RESUMED_KEYWORD_STDERR_SEQUENCE,
    SYNC_KEYWORD_COMPLETED_MANIFEST,
    SYNC_KEYWORD_INTERRUPTED_MANIFEST,
    SYNC_KEYWORD_PARTIAL_MANIFEST,
)
from tests.support import gui_test_support


class _FakeRunner:
    def __init__(self, *, active: bool = True) -> None:
        self._active = active
        self.kill_calls = 0
        self.stop_requested = False

    def is_active(self) -> bool:
        return self._active

    def kill(self) -> None:
        self.kill_calls += 1
        self.stop_requested = True


class P1SyncKeywordsAdapterTests(unittest.TestCase):
    def test_live_waiting_and_stopping_transitions_preserve_counts_without_eta(self) -> None:
        project_key = os.path.join("fixture-game", "work")
        state = create_workflow_progress_state("sync_keywords")
        assert state is not None
        self.assertEqual(state.status, "preparing")

        # Replay resumed keyword stderr lines up through the waiting line.
        waiting_state = state
        for line in RESUMED_KEYWORD_STDERR_SEQUENCE[:4]:
            waiting_state = update_workflow_progress_from_line(line, waiting_state)
        assert waiting_state is not None
        self.assertEqual(waiting_state.status, "waiting")
        self.assertEqual((waiting_state.current, waiting_state.total), (0, 113))

        wait_snap = sync_keyword_progress_snapshot(
            waiting_state,
            project_key=project_key,
            run_id="kw-manifest.json",
        )
        assert wait_snap is not None
        self.assertEqual(wait_snap.status, "waiting")
        self.assertEqual(progress_visual_state(wait_snap), "waiting")
        self.assertIsNotNone(wait_snap.primary)
        self.assertEqual((wait_snap.primary.current, wait_snap.primary.total), (0, 113))
        self.assertNotIn("约剩", format_progress_bar_text(wait_snap))

        # Advancing pending unit resets status back to running.
        running_state = update_workflow_progress_from_line(
            "Sync keyword progress: 1/113 pending blocks processed.",
            waiting_state,
        )
        assert running_state is not None
        self.assertEqual(running_state.status, "running")
        self.assertEqual((running_state.current, running_state.total), (1, 113))

        stopping_snap = sync_keyword_progress_snapshot(
            WorkflowProgressState(
                kind="sync_keywords",
                current=running_state.current,
                total=running_state.total,
                label=f"{running_state.label} · 约剩 12 秒",
                facts=running_state.facts,
                visible=True,
                status="running",
            ),
            project_key=project_key,
            run_id="kw-manifest.json",
            stopping=True,
        )
        assert stopping_snap is not None
        self.assertEqual(stopping_snap.status, "stopping")
        self.assertEqual(progress_visual_state(stopping_snap), "stopping")
        stop_text = format_progress_bar_text(stopping_snap)
        self.assertIn("正在停止", stop_text)
        self.assertNotIn("约剩", stop_text)

    def test_manifest_restore_distinguishes_partial_interrupted_and_completed(self) -> None:
        partial_state = sync_keyword_progress_from_manifest(SYNC_KEYWORD_PARTIAL_MANIFEST)
        self.assertEqual(partial_state.status, "partial")
        partial_snap = sync_keyword_progress_snapshot(partial_state)
        assert partial_snap is not None
        self.assertEqual(partial_snap.status, "partial")
        self.assertEqual(progress_visual_state(partial_snap), "partial")

        interrupted_state = sync_keyword_progress_from_manifest(SYNC_KEYWORD_INTERRUPTED_MANIFEST)
        self.assertEqual(interrupted_state.status, "paused_resumable")
        interrupted_snap = sync_keyword_progress_snapshot(interrupted_state)
        assert interrupted_snap is not None
        self.assertEqual(progress_visual_state(interrupted_snap), "paused")
        self.assertEqual((interrupted_state.current, interrupted_state.total), (20, 113))

        completed_state = sync_keyword_progress_from_manifest(SYNC_KEYWORD_COMPLETED_MANIFEST)
        self.assertEqual(completed_state.status, "completed")
        completed_snap = sync_keyword_progress_snapshot(completed_state)
        assert completed_snap is not None
        self.assertEqual(progress_visual_state(completed_snap), "completed")


class P1DurableSyncAdapterTests(unittest.TestCase):
    def test_durable_sync_lifecycle_mapping_and_unknown_rendering(self) -> None:
        project_key = os.path.join("fixture-game", "work")

        prep = durable_sync_progress_snapshot(
            DURABLE_SYNC_PREPARING_SNAPSHOT,
            project_key=project_key,
        )
        assert prep is not None
        self.assertEqual(prep.status, "preparing")
        self.assertTrue(prep.indeterminate)
        self.assertIsNone(prep.primary)
        self.assertIsNone(prep.eta_seconds)
        prep_text = format_progress_bar_text(prep)
        self.assertNotIn("0/0", prep_text)
        self.assertIn("有效进度：未知", "\n".join(format_progress_fact_lines(prep)))

        running = durable_sync_progress_snapshot(
            DURABLE_SYNC_RUNNING_SNAPSHOT,
            project_key=project_key,
        )
        assert running is not None
        self.assertEqual(running.status, "running")
        self.assertFalse(running.indeterminate)
        assert running.primary is not None
        self.assertEqual((running.primary.current, running.primary.total), (40, 100))
        self.assertIsNone(running.eta_seconds)
        self.assertIn("已完成请求：4/10 请求", "\n".join(format_progress_fact_lines(running)))

        waiting = durable_sync_progress_snapshot(
            DURABLE_SYNC_WAITING_SNAPSHOT,
            project_key=project_key,
        )
        assert waiting is not None
        self.assertEqual(waiting.status, "waiting")
        self.assertEqual(progress_visual_state(waiting), "waiting")

        cancel_req = durable_sync_progress_snapshot(
            DURABLE_SYNC_CANCEL_REQUESTED_SNAPSHOT,
            project_key=project_key,
        )
        assert cancel_req is not None
        self.assertEqual(cancel_req.status, "stopping")
        self.assertEqual(progress_visual_state(cancel_req), "stopping")

        partial = durable_sync_progress_snapshot(
            DURABLE_SYNC_PARTIAL_SNAPSHOT,
            project_key=project_key,
        )
        assert partial is not None
        self.assertEqual(partial.status, "partial")
        self.assertEqual(progress_visual_state(partial), "partial")
        partial_facts = "\n".join(format_progress_fact_lines(partial))
        self.assertIn("结果未知请求（可能已计费，重试需显式确认）：2", partial_facts)
        self.assertIn("未解决条目：12 条", partial_facts)

        cancelled = durable_sync_progress_snapshot(
            DURABLE_SYNC_CANCELLED_SNAPSHOT,
            project_key=project_key,
        )
        assert cancelled is not None
        self.assertEqual(cancelled.status, "partial")
        self.assertEqual(progress_visual_state(cancelled), "partial")
        paused = durable_sync_progress_snapshot(
            dict(DURABLE_SYNC_PARTIAL_SNAPSHOT, run_status="paused"), project_key=project_key,
        )
        self.assertEqual(paused.status, "paused_resumable")

        completed = durable_sync_progress_snapshot(
            DURABLE_SYNC_COMPLETED_SNAPSHOT,
            project_key=project_key,
        )
        assert completed is not None
        self.assertEqual(completed.status, "completed")
        self.assertEqual(progress_visual_state(completed), "completed")

        failed = durable_sync_progress_snapshot(
            DURABLE_SYNC_FAILED_SNAPSHOT,
            project_key=project_key,
        )
        assert failed is not None
        self.assertEqual(failed.status, "failed")
        self.assertEqual(progress_visual_state(failed), "failed")

        # Terminal states win over stopping=True.
        terminal_while_stopping = durable_sync_progress_snapshot(
            DURABLE_SYNC_CANCELLED_SNAPSHOT,
            project_key=project_key,
            stopping=True,
        )
        assert terminal_while_stopping is not None
        self.assertEqual(terminal_while_stopping.status, "partial")


class P1BootstrapAdapterTests(unittest.TestCase):
    def test_renpy_source_index_eta_and_stopping_suppression(self) -> None:
        project_key = os.path.join("fixture-game", "work")
        state = create_bootstrap_progress_state("source_index")
        for line in RENPY_SOURCE_INDEX_STDERR_SEQUENCE[:-1]:
            state = update_bootstrap_progress_from_line(line, state)

        running_snap = bootstrap_progress_snapshot(
            state,
            remaining_seconds=18,
            project_key=project_key,
        )
        assert running_snap is not None
        self.assertEqual(running_snap.status, "running")
        self.assertFalse(running_snap.indeterminate)
        assert running_snap.primary is not None
        self.assertEqual((running_snap.primary.current, running_snap.primary.total), (25, 40))
        self.assertIn("约剩 18 秒", format_progress_bar_text(running_snap))

        stopping_snap = bootstrap_progress_snapshot(
            state,
            remaining_seconds=18,
            project_key=project_key,
            stopping=True,
        )
        assert stopping_snap is not None
        self.assertEqual(stopping_snap.status, "stopping")
        stop_text = format_progress_bar_text(stopping_snap)
        self.assertIn("25/40", stop_text)
        self.assertIn("正在停止", stop_text)
        self.assertNotIn("约剩", stop_text)

        done_state = update_bootstrap_progress_from_line(
            RENPY_SOURCE_INDEX_STDERR_SEQUENCE[-1],
            state,
        )
        done_snap = bootstrap_progress_snapshot(
            done_state,
            remaining_seconds=5,
            project_key=project_key,
        )
        assert done_snap is not None
        self.assertEqual(done_snap.status, "completed")
        self.assertNotIn("约剩", format_progress_bar_text(done_snap))

    def test_mv_bootstrap_separates_checkpoint_durability_from_published_store(self) -> None:
        state = create_bootstrap_progress_state("source_index")
        for line in MV_BOOTSTRAP_STDERR_SEQUENCE[:-1]:
            state = update_bootstrap_progress_from_line(line, state)

        in_progress = bootstrap_progress_snapshot(state, project_key="mv-proj")
        assert in_progress is not None
        self.assertTrue(in_progress.indeterminate)
        self.assertIsNone(in_progress.primary)
        self.assertEqual(in_progress.status, "running")
        self.assertIn(
            "已保存向量进度：16 片段（可续建）",
            "\n".join(format_progress_fact_lines(in_progress)),
        )

        done_state = update_bootstrap_progress_from_line(
            MV_BOOTSTRAP_STDERR_SEQUENCE[-1],
            state,
        )
        done_snap = bootstrap_progress_snapshot(done_state, project_key="mv-proj")
        assert done_snap is not None
        self.assertEqual(done_snap.status, "completed")
        self.assertFalse(done_snap.indeterminate)
        assert done_snap.primary is not None
        self.assertEqual((done_snap.primary.current, done_snap.primary.total), (20, 20))

    def test_rag_bootstrap_delegates_to_workflow_progress_and_stopping(self) -> None:
        state = create_bootstrap_progress_state("rag")
        wf_state = create_workflow_progress_state("rag_bootstrap")
        for line in (
            "RAG scan progress: 20 records scanned from 2 files, 10 pending.",
            "RAG update progress: 4/10 records.",
        ):
            wf_state = update_workflow_progress_from_line(line, wf_state, now=1.0)

        snap = bootstrap_progress_snapshot(
            state,
            workflow_progress=wf_state,
            project_key="rag-proj",
        )
        assert snap is not None
        self.assertEqual(snap.identity.task_kind, "bootstrap_rag")
        self.assertEqual(snap.status, "running")
        assert snap.primary is not None
        self.assertEqual((snap.primary.current, snap.primary.total), (4, 10))

        stopping_snap = bootstrap_progress_snapshot(
            state,
            workflow_progress=wf_state,
            project_key="rag-proj",
            stopping=True,
        )
        assert stopping_snap is not None
        self.assertEqual(stopping_snap.status, "stopping")
        self.assertIn("正在停止", format_progress_bar_text(stopping_snap))


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class P1TaskPageWidgetsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        cls._app = app if app is not None else QApplication([])

    def test_keywords_page_renders_waiting_partial_and_stopping_states(self) -> None:
        page = KeywordsPage()
        partial_snap = sync_keyword_progress_snapshot(
            sync_keyword_progress_from_manifest(SYNC_KEYWORD_PARTIAL_MANIFEST)
        )
        page.set_workflow_progress(partial_snap)
        self.assertFalse(page.status_section.progress_bar.isHidden())
        self.assertEqual(
            page.status_section.progress_bar.property("progressState"),
            "partial",
        )
        self.assertEqual(page.status_section.progress_bar.value(), 113)
        self.assertEqual(page.status_section.progress_bar.maximum(), 113)

        page.deleteLater()

    def test_sync_translation_page_preserves_progress_across_status_updates(self) -> None:
        page = SyncTranslationPage()
        page.set_run_preparing(project_key="proj", run_id="run-fixture-01")
        self.assertEqual(
            page.status_section.progress_bar.property("progressState"),
            "preparing",
        )
        self.assertEqual(page.status_section.progress_bar.maximum(), 0)

        page.set_run_snapshot(DURABLE_SYNC_RUNNING_SNAPSHOT, project_key="proj")
        self.assertEqual(
            page.status_section.progress_bar.property("progressState"),
            "running",
        )
        self.assertEqual(page.status_section.progress_bar.value(), 40)
        self.assertEqual(page.status_section.progress_bar.maximum(), 100)

        page.mark_stopping(project_key="proj")
        self.assertEqual(
            page.status_section.progress_bar.property("progressState"),
            "stopping",
        )

        page.set_run_snapshot(DURABLE_SYNC_PARTIAL_SNAPSHOT, project_key="proj")
        # Simulates workflow finish / page restore applying status after snapshot.
        page.set_workflow_status("warning", "部分完成", "存在失败或未知请求")
        self.assertFalse(page.status_section.progress_bar.isHidden())
        self.assertEqual(
            page.status_section.progress_bar.property("progressState"),
            "partial",
        )
        self.assertEqual(page.status_section.progress_bar.value(), 88)

        page.set_workflow_status("stale", "已过期", "材料已变化")
        self.assertTrue(page.status_section.progress_bar.isHidden())

        page.set_run_snapshot(DURABLE_SYNC_RUNNING_SNAPSHOT, project_key="proj")
        self.assertFalse(page.status_section.progress_bar.isHidden())

        # Preparing a brand-new run after a finished run must drop the old
        # run's cached snapshot so an early stop shows stopping, not completed.
        page.set_run_snapshot(DURABLE_SYNC_COMPLETED_SNAPSHOT, project_key="proj")
        self.assertEqual(
            page.status_section.progress_bar.property("progressState"),
            "completed",
        )
        page.set_run_preparing(project_key="proj", run_id="")
        page.mark_stopping(project_key="proj")
        self.assertEqual(
            page.status_section.progress_bar.property("progressState"),
            "stopping",
        )
        self.assertEqual(page.status_section.progress_bar.maximum(), 0)
        assert page._run_progress is not None
        self.assertEqual(page._run_progress.identity.run_id, "")

        page.reset_project()
        self.assertTrue(page.status_section.progress_bar.isHidden())
        page.deleteLater()

    def test_context_library_page_renders_stopping_heading_and_badge(self) -> None:
        page = ContextLibraryPage()
        state = create_bootstrap_progress_state("source_index")
        for line in RENPY_SOURCE_INDEX_STDERR_SEQUENCE[:-1]:
            state = update_bootstrap_progress_from_line(line, state)
        snap = bootstrap_progress_snapshot(
            state,
            remaining_seconds=12,
            project_key="proj",
            stopping=True,
        )
        page.set_bootstrap_progress(snap, kind="source_index")
        self.assertFalse(page.bootstrap_status_section.isHidden())
        self.assertEqual(
            page.bootstrap_status_section.status_badge.property("status"),
            "warning",
        )
        self.assertIn(
            "正在停止原文索引预建",
            page.bootstrap_status_section.status_badge.text(),
        )
        self.assertEqual(
            page.bootstrap_status_section.progress_bar.property("progressState"),
            "stopping",
        )
        self.assertNotIn("约剩", page.bootstrap_status_section.message_label.text())
        page.deleteLater()


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class P1MainWindowIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        cls._app = app if app is not None else QApplication([])

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._project_dir = Path(self._tmp.name) / "game_a"
        self._other_dir = Path(self._tmp.name) / "game_b"
        self._project_dir.mkdir(parents=True, exist_ok=True)
        self._other_dir.mkdir(parents=True, exist_ok=True)
        self.window = MainWindow()

    def tearDown(self) -> None:
        gui_test_support.close_main_window(self.window)
        self.window.deleteLater()
        self._tmp.cleanup()

    def test_durable_status_poll_rejects_stale_run_and_cross_project(self) -> None:
        self.window._set_work_mode(
            WorkMode.SYNC_TRANSLATION,
            refresh_manifest_writeback=False,
        )
        with mock.patch.object(
            self.window.state, "get_game_root", return_value=self._project_dir
        ):
            self.window._durable_status_poll_active = True
            self.window._durable_status_run_id = "run-fixture-01"
            self.window._durable_status_project_key = str(self._project_dir)

            # Matching project + run updates the progress bar.
            payload = cli_contract.success_envelope(
                "sync-status",
                status="running",
                result=DURABLE_SYNC_RUNNING_SNAPSHOT,
                artifacts={"run_dir": str(self._project_dir / "sync_runs" / "r1")},
            )
            self.window._durable_status_output_lines = [json.dumps(payload, ensure_ascii=False)]
            self.window._on_durable_status_finished(0)
            bar = self.window.sync_translation_page.status_section.progress_bar
            self.assertFalse(bar.isHidden())
            self.assertEqual(bar.value(), 40)
            self.assertEqual(bar.property("progressState"), "running")

            # Stale poll from another project must be ignored.
            self.window._durable_status_project_key = str(self._other_dir)
            stale_snap = dict(DURABLE_SYNC_COMPLETED_SNAPSHOT)
            stale_payload = cli_contract.success_envelope(
                "sync-status",
                status="completed",
                result=stale_snap,
            )
            self.window._durable_status_output_lines = [
                json.dumps(stale_payload, ensure_ascii=False)
            ]
            self.window._on_durable_status_finished(0)
            self.assertEqual(bar.value(), 40)
            self.assertEqual(bar.property("progressState"), "running")

            # Stale poll for a different run_id must also be ignored.
            self.window._durable_status_project_key = str(self._project_dir)
            other_run = dict(DURABLE_SYNC_COMPLETED_SNAPSHOT, run_id="run-old-99")
            other_payload = cli_contract.success_envelope(
                "sync-status",
                status="completed",
                result=other_run,
            )
            self.window._durable_status_output_lines = [
                json.dumps(other_payload, ensure_ascii=False)
            ]
            self.window._on_durable_status_finished(0)
            self.assertEqual(bar.value(), 40)

    def test_on_kill_sets_stopping_state_across_all_three_p1_flows(self) -> None:
        # 1. Durable sync stopping via MainWindow._on_kill
        self.window._set_work_mode(
            WorkMode.SYNC_TRANSLATION,
            refresh_manifest_writeback=False,
        )
        fake_runner = _FakeRunner()
        self.window.runner = fake_runner
        with mock.patch.object(
            self.window.state, "get_game_root", return_value=self._project_dir
        ):
            self.window._active_command = "translation_workflow"
            self.window._workflow = SyncTranslationWorkflow.resume_run("run-fixture-01")
            self.window.sync_translation_page.set_run_snapshot(
                DURABLE_SYNC_RUNNING_SNAPSHOT,
                project_key=str(self._project_dir),
            )
            self.window._on_kill()
            bar = self.window.sync_translation_page.status_section.progress_bar
            self.assertEqual(bar.property("progressState"), "stopping")
            self.assertEqual(bar.value(), 40)
            self.assertEqual(fake_runner.kill_calls, 1)

        # 2. Sync keywords stopping via MainWindow._on_kill
        self.window._set_work_mode(
            WorkMode.SYNC_KEYWORD_EXTRACTION,
            refresh_manifest_writeback=False,
        )
        fake_runner_kw = _FakeRunner()
        self.window.runner = fake_runner_kw
        kw_state = create_workflow_progress_state("sync_keywords")
        for line in RESUMED_KEYWORD_STDERR_SEQUENCE[:7]:
            kw_state = update_workflow_progress_from_line(line, kw_state)
        with mock.patch.object(
            self.window.state, "get_game_root", return_value=self._project_dir
        ):
            self.window._active_command = "translation_workflow"
            self.window._workflow = mock.Mock(manifest_path="kw.json")
            self.window._workflow_progress = kw_state
            self.window._progress_stopping = False
            self.window._on_kill()
            kw_bar = self.window.keywords_page.status_section.progress_bar
            self.assertEqual(kw_bar.property("progressState"), "stopping")
            self.assertEqual((kw_bar.value(), kw_bar.maximum()), (1, 113))
            self.assertIn("正在停止", self.window.keywords_page.status_section.progress_label.text())

        # 3. Bootstrap source index stopping via MainWindow._on_kill
        self.window._set_work_mode(
            WorkMode.BOOTSTRAP_SOURCE_INDEX,
            refresh_manifest_writeback=False,
        )
        fake_runner_bs = _FakeRunner()
        self.window.runner = fake_runner_bs
        bs_state = create_bootstrap_progress_state("source_index")
        for line in RENPY_SOURCE_INDEX_STDERR_SEQUENCE[:-1]:
            bs_state = update_bootstrap_progress_from_line(line, bs_state)
        with mock.patch.object(
            self.window.state, "get_game_root", return_value=self._project_dir
        ):
            self.window._active_command = "bootstrap_source_index"
            self.window._bootstrap_progress = bs_state
            self.window._progress_stopping = False
            self.window._on_kill()
            bs_section = self.window.context_library_page.bootstrap_status_section
            self.assertEqual(bs_section.progress_bar.property("progressState"), "stopping")
            self.assertEqual((bs_section.progress_bar.value(), bs_section.progress_bar.maximum()), (25, 40))
            self.assertIn("正在停止", bs_section.message_label.text())

    def test_sync_keyword_interrupt_restores_paused_progress_without_wiping_summary(
        self,
    ) -> None:
        self.window._set_work_mode(
            WorkMode.SYNC_KEYWORD_EXTRACTION,
            refresh_manifest_writeback=False,
        )
        kw_state = create_workflow_progress_state("sync_keywords")
        for line in RESUMED_KEYWORD_STDERR_SEQUENCE[:7]:
            kw_state = update_workflow_progress_from_line(line, kw_state)
        manifest_path = self._project_dir / "kw_manifest.json"
        manifest_path.write_text(
            json.dumps(SYNC_KEYWORD_INTERRUPTED_MANIFEST, ensure_ascii=False),
            encoding="utf-8",
        )
        with (
            mock.patch.object(
                self.window.state, "get_game_root", return_value=self._project_dir
            ),
            mock.patch.object(
                self.window.state,
                "get_latest_manifest_path_for_mode",
                return_value=manifest_path,
            ),
            mock.patch.object(
                self.window.state,
                "load_resume_manifest",
                return_value=SYNC_KEYWORD_PARTIAL_MANIFEST,
            ),
        ):
            # When live resumed queue progress exists (1/113), interrupting the
            # run must keep those live counts instead of falling back to the
            # previous attempt's 113/113 SYNC_PARTIAL manifest on disk.
            self.window._restore_sync_keyword_progress_after_interrupt(
                kw_state,
                manifest_path=str(manifest_path),
                update_status="stopped",
            )
            kw_bar = self.window.keywords_page.status_section.progress_bar
            self.assertFalse(kw_bar.isHidden())
            self.assertEqual(kw_bar.property("progressState"), "paused")
            self.assertEqual((kw_bar.value(), kw_bar.maximum()), (1, 113))

        with (
            mock.patch.object(
                self.window.state, "get_game_root", return_value=self._project_dir
            ),
            mock.patch.object(
                self.window.state,
                "get_latest_manifest_path_for_mode",
                return_value=manifest_path,
            ),
            mock.patch.object(
                self.window.state,
                "load_resume_manifest",
                return_value=SYNC_KEYWORD_INTERRUPTED_MANIFEST,
            ),
        ):
            # Without live queue progress, fall back to the persisted manifest.
            self.window._restore_sync_keyword_progress_after_interrupt(
                None,
                manifest_path=str(manifest_path),
                update_status="stopped",
            )
            kw_bar = self.window.keywords_page.status_section.progress_bar
            self.assertFalse(kw_bar.isHidden())
            self.assertEqual(kw_bar.property("progressState"), "paused")
            self.assertEqual((kw_bar.value(), kw_bar.maximum()), (20, 113))
