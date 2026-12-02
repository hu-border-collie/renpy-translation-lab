"""P2 unified progress migration tests across remaining workflows and widgets."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication, QLabel, QProgressBar

    from gui_qt.app import MainWindow
    from gui_qt.dialogs.workspace_setup_dialog import WorkspaceSetupDialog
    from gui_qt.widgets.games_registry_panel import GamesRegistryPanel
    from gui_qt.work_modes import WorkMode
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    QLabel = None  # type: ignore[assignment,misc]
    QProgressBar = None  # type: ignore[assignment,misc]
    MainWindow = None  # type: ignore[assignment,misc]
    WorkspaceSetupDialog = None  # type: ignore[assignment,misc]
    GamesRegistryPanel = None  # type: ignore[assignment,misc]
    WorkMode = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from gui_qt.appearance.theme_helpers import load_theme_stylesheet
from gui_qt.reports.manifest_resume_summary import build_manifest_workflow_display
from gui_qt.reports.p2_progress_adapters import (
    batch_remote_waiting_snapshot,
    install_task_progress_snapshot,
    registry_task_progress_snapshot,
    sdk_install_progress_snapshot,
    workflow_progress_snapshot,
)
from gui_qt.reports.progress_display import (
    format_progress_bar_text,
    format_progress_fact_lines,
    progress_visual_state,
)
from gui_qt.reports.workflow_progress import (
    create_workflow_progress_state,
    update_workflow_progress_from_line,
)
from gui_qt.user_copy import PROGRESS_DISPLAY_COPY
from gui_qt.widgets.progress_renderer import apply_progress_to_widgets
from gui_qt.work_modes import work_mode_spec
from tests.fixtures.progress_events import (
    PROJECT_ANALYSIS_STDERR_SEQUENCE,
    REGISTRY_TASK_PROGRESS_EVENTS,
    SDK_INSTALL_PROGRESS_EVENTS,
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


class P2ProgressAdaptersTests(unittest.TestCase):
    def test_sdk_install_stages_download_hundred_percent_is_not_completed(self) -> None:
        prep = sdk_install_progress_snapshot(phase="preparing", target="sdk_dir")
        self.assertEqual(prep.status, "preparing")
        self.assertTrue(prep.indeterminate)
        assert prep.stage is not None
        self.assertEqual((prep.stage.index, prep.stage.total), (1, 2))

        dl_full = sdk_install_progress_snapshot(
            phase="download", current=100, total=100, target="sdk_dir"
        )
        self.assertEqual(dl_full.status, "running")
        self.assertNotEqual(progress_visual_state(dl_full), "completed")
        dl_text = format_progress_bar_text(dl_full)
        self.assertIn("阶段 1/2", dl_text)
        self.assertIn("下载 SDK", dl_text)

        extract = sdk_install_progress_snapshot(
            phase="extract", current=3, total=10, target="sdk_dir"
        )
        self.assertEqual(extract.status, "running")
        assert extract.stage is not None
        self.assertEqual((extract.stage.index, extract.stage.total), (2, 2))
        ex_text = format_progress_bar_text(extract)
        self.assertIn("阶段 2/2", ex_text)
        self.assertIn("3/10 项", ex_text)

        stopped = sdk_install_progress_snapshot(
            phase="extract", current=3, total=10, target="sdk_dir", stopping=True
        )
        self.assertEqual(stopped.status, "stopping")
        self.assertEqual(progress_visual_state(stopped), "stopping")

    def test_registry_and_install_adapters_handle_unknown_totals_and_stopping(self) -> None:
        prep = registry_task_progress_snapshot(
            operation="refresh", workspace_root=os.path.join("ws")
        )
        self.assertEqual(prep.status, "preparing")
        self.assertTrue(prep.indeterminate)
        self.assertNotIn("0/0", format_progress_bar_text(prep))

        cur, tot, name = REGISTRY_TASK_PROGRESS_EVENTS[1]
        active = registry_task_progress_snapshot(
            operation="ingest",
            current=cur,
            total=tot,
            item_name=name,
            workspace_root=os.path.join("ws"),
        )
        self.assertEqual(active.status, "running")
        self.assertFalse(active.indeterminate)
        self.assertEqual(active.identity.task_kind, "games_registry_ingest")

        stopped = registry_task_progress_snapshot(
            operation="ingest",
            current=cur,
            total=tot,
            item_name=name,
            stopping=True,
        )
        self.assertEqual(stopped.status, "stopping")
        self.assertIn("正在停止", format_progress_bar_text(stopped))

        font_stop = install_task_progress_snapshot(
            task_kind="font_install",
            label=PROGRESS_DISPLAY_COPY["install_font_stopping"],
            stopping=True,
        )
        self.assertEqual(font_stop.status, "stopping")
        self.assertTrue(font_stop.indeterminate)
        self.assertIsNone(font_stop.eta_seconds)

    def test_project_analysis_and_revision_workflow_adapters(self) -> None:
        state = create_workflow_progress_state("project_analysis")
        assert state is not None
        self.assertEqual(state.status, "preparing")

        unknown_tot = update_workflow_progress_from_line(
            PROJECT_ANALYSIS_STDERR_SEQUENCE[0],
            state,
            now=1.0,
        )
        assert unknown_tot is not None
        self.assertTrue(unknown_tot.indeterminate)
        self.assertEqual(unknown_tot.status, "preparing")

        mid = update_workflow_progress_from_line(
            PROJECT_ANALYSIS_STDERR_SEQUENCE[1],
            unknown_tot,
            now=2.0,
        )
        assert mid is not None
        self.assertEqual((mid.current, mid.total), (2, 4))
        self.assertEqual(mid.status, "running")
        mid_snap = workflow_progress_snapshot(mid, project_key="proj", run_id="pa")
        assert mid_snap is not None
        self.assertIn("2/4", format_progress_bar_text(mid_snap))
        self.assertIn("已复用本地响应：1 条", "\n".join(format_progress_fact_lines(mid_snap)))

        stop_snap = workflow_progress_snapshot(mid, project_key="proj", stopping=True)
        assert stop_snap is not None
        self.assertEqual(stop_snap.status, "stopping")
        self.assertIn("正在停止", format_progress_bar_text(stop_snap))
        self.assertNotIn("约剩", format_progress_bar_text(stop_snap))

        done = update_workflow_progress_from_line(
            PROJECT_ANALYSIS_STDERR_SEQUENCE[2],
            mid,
            now=4.0,
        )
        assert done is not None
        done_snap = workflow_progress_snapshot(done, project_key="proj")
        assert done_snap is not None
        self.assertEqual(done_snap.status, "completed")

        rev = create_workflow_progress_state("sync_revision")
        rev = update_workflow_progress_from_line(
            "Sync revision saved: 3/8 requests; resumed=1.", rev
        )
        rev_snap = workflow_progress_snapshot(rev, project_key="proj")
        assert rev_snap is not None
        self.assertEqual(rev_snap.status, "running")
        self.assertEqual(rev_snap.identity.task_kind, "sync_revision")

    def test_batch_remote_waiting_snapshot_never_fabricates_percent_or_eta(self) -> None:
        snap = batch_remote_waiting_snapshot(
            task_kind="batch_translation",
            job_state="JOB_STATE_RUNNING",
            run_id="manifest.json",
        )
        self.assertEqual(snap.status, "waiting")
        self.assertTrue(snap.indeterminate)
        self.assertIsNone(snap.primary)
        self.assertIsNone(snap.eta_seconds)
        self.assertNotIn("%", format_progress_bar_text(snap))
        self.assertNotIn("约剩", format_progress_bar_text(snap))

        display = build_manifest_workflow_display(
            work_mode_spec(WorkMode.BATCH_TRANSLATION),
            "manifest.json",
            {"job_state": "JOB_STATE_RUNNING", "summary": {}},
        )
        self.assertEqual(display.status, "waiting")
        self.assertIsNotNone(display.progress)
        self.assertEqual(progress_visual_state(display.progress), "waiting")


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class P2UnifiedStylingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        cls._app = app if app is not None else QApplication([])

    def test_theme_qss_contains_unified_progress_selector_for_dark_and_light(self) -> None:
        resources_dir = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"
        for theme in ("dark", "light"):
            qss = load_theme_stylesheet(resources_dir, theme)
            self.assertIn('QProgressBar[unifiedProgress="true"]', qss, msg=theme)
            self.assertIn(
                'QProgressBar[unifiedProgress="true"][progressState="stopping"]::chunk',
                qss,
                msg=theme,
            )
            self.assertNotIn("${", qss, msg=theme)

    def test_renderer_sets_unified_property_and_tolerates_minimal_fake_bar(self) -> None:
        bar = QProgressBar()
        lbl = QLabel()
        snap = install_task_progress_snapshot(
            task_kind="font_install",
            label=PROGRESS_DISPLAY_COPY["install_font_stopping"],
            stopping=True,
        )
        apply_progress_to_widgets(bar, snap, label_widget=lbl)
        self.assertIs(bar.property("unifiedProgress"), True)
        self.assertEqual(bar.property("progressState"), "stopping")
        bar.deleteLater()
        lbl.deleteLater()

        class _MinimalFake:
            def __init__(self) -> None:
                self.visible = False
                self.text = ""

            def setVisible(self, visible: bool) -> None:
                self.visible = visible

            def setText(self, text: str) -> None:
                self.text = text

        fake = _MinimalFake()
        apply_progress_to_widgets(fake, snap)
        self.assertTrue(fake.visible)


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class P2WidgetIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        cls._app = app if app is not None else QApplication([])

    def test_workspace_sdk_progress_uses_unified_stages_and_stopping_state(self) -> None:
        dialog = WorkspaceSetupDialog(None)
        worker = mock.Mock()
        worker.isRunning.return_value = True
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sdk"
            dialog._sdk_target_dir = str(target)
            dialog._sdk_last_progress_args = SDK_INSTALL_PROGRESS_EVENTS[0]

            for phase, cur, tot in SDK_INSTALL_PROGRESS_EVENTS[1:]:
                dialog._on_sdk_progress(phase, cur, tot)

            self.assertIs(dialog._sdk_progress.property("unifiedProgress"), True)
            self.assertEqual(dialog._sdk_progress.property("progressState"), "running")
            self.assertIn("阶段 2/2", dialog._sdk_progress.format())
            self.assertEqual((dialog._sdk_progress.value(), dialog._sdk_progress.maximum()), (3, 10))

            dialog._sdk_worker = worker
            dialog._request_sdk_worker_stop("reject")
            self.assertEqual(dialog._sdk_progress.property("progressState"), "stopping")
        dialog.deleteLater()

    def test_games_registry_panel_progress_and_stop_ignore_late_ticks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            panel = GamesRegistryPanel(
                None,
                workspace_root=Path(tmp),
                auto_discover_on_show=False,
            )
            worker = mock.Mock()
            worker.isRunning.return_value = True
            panel._refresh_worker = worker
            panel._active_registry_operation = "refresh"
            panel._set_refresh_busy(True)
            self.assertIs(panel._progress_bar.property("unifiedProgress"), True)
            self.assertEqual(panel._progress_bar.property("progressState"), "preparing")

            panel._on_refresh_progress(2, 5, "Game_Beta")
            self.assertEqual(panel._progress_bar.property("progressState"), "running")
            self.assertEqual((panel._progress_bar.value(), panel._progress_bar.maximum()), (2, 5))

            panel._on_stop_refresh()
            self.assertEqual(panel._progress_bar.property("progressState"), "stopping")
            # Late queued tick must not revert stopping state.
            panel._on_refresh_progress(3, 5, "Game_Gamma")
            self.assertEqual(panel._progress_bar.property("progressState"), "stopping")
            self.assertEqual(panel._progress_bar.value(), 2)

            panel._refresh_worker = None
            panel._set_refresh_busy(False)
            self.assertTrue(panel._progress_bar.isHidden())
            panel.deleteLater()

    def test_settings_litellm_and_mainwindow_install_bars_set_unified_properties(self) -> None:
        win = MainWindow()
        try:
            win._settings_coordinator.ensure_page("litellm")
            win._settings_coordinator.ensure_page("appearance")
            page = win._litellm_page()
            assert page is not None
            win._litellm_install_running = mock.Mock(return_value=True)
            with mock.patch("gui_qt.settings.litellm_page.importlib.util.find_spec", return_value=None):
                page.load({"sync_backend": "litellm"})
                page._on_sync_backend_changed(0)
            self.assertFalse(page.litellm_install_progress.isHidden())
            self.assertIs(page.litellm_install_progress.property("unifiedProgress"), True)
            self.assertEqual(page.litellm_install_progress.property("progressState"), "running")

            font_worker = mock.Mock()
            font_worker.isRunning.return_value = True
            win._font_install_worker = font_worker
            self.assertTrue(win._request_cancel_font_install(font_worker))
            self.assertIs(win.font_install_progress.property("unifiedProgress"), True)
            self.assertEqual(win.font_install_progress.property("progressState"), "stopping")

            # Batch remote waiting + project analysis stopping via MainWindow._on_kill
            win._set_work_mode(WorkMode.BATCH_TRANSLATION, refresh_manifest_writeback=False)
            win._apply_batch_remote_waiting_progress(WorkMode.BATCH_TRANSLATION, manifest_path="m.json")
            self.assertFalse(win.workflow_progress_bar.isHidden())
            self.assertEqual(win.workflow_progress_bar.property("progressState"), "waiting")
            self.assertEqual(win.workflow_progress_bar.maximum(), 0)

            win._set_work_mode(WorkMode.PROJECT_ANALYSIS, refresh_manifest_writeback=False)
            fake_runner = _FakeRunner()
            win.runner = fake_runner
            pa_state = create_workflow_progress_state("project_analysis")
            pa_state = update_workflow_progress_from_line(PROJECT_ANALYSIS_STDERR_SEQUENCE[1], pa_state, now=2.0)
            win._active_command = "project_analysis_workflow"
            win._workflow_progress = pa_state
            win._progress_stopping = False
            win._on_kill()
            pa_bar = win.context_library_page.bootstrap_status_section.progress_bar
            self.assertEqual(pa_bar.property("progressState"), "stopping")
            self.assertEqual((pa_bar.value(), pa_bar.maximum()), (2, 4))
        finally:
            gui_test_support.close_main_window(win)
            win.deleteLater()
