"""GUI tests for P5 project-list queue selection, creation dialog, and Task Center (#721)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from execution import project_run_config as prc
from execution.queue_contracts import AttemptStatus, QueueMode
from execution.queue_worker import QueueService

try:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QPushButton

    from gui_qt.app import MainWindow
    from gui_qt.dialogs.queue_create_dialog import QueueCreateDialog
    from gui_qt.widgets.games_registry_panel import GamesRegistryPanel
    from gui_qt.widgets.games_registry_view import (
        REGISTRY_TRANSLATION_FILTER_UNFINISHED,
        RegistryRow,
        filter_and_sort_registry_rows,
        is_row_queue_eligible_renpy,
        is_row_unfinished,
        registry_translation_filter_options,
    )
    from gui_qt.widgets.queue_task_center import QueueTaskCenterPanel
except ImportError as exc:
    MainWindow = None  # type: ignore[assignment,misc]
    QApplication = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support


def _seed_renpy_project(project_root: Path, *, text: str = "Hello.") -> Path:
    orig_game = project_root / "original" / "game"
    orig_game.mkdir(parents=True, exist_ok=True)
    (orig_game / "options.rpy").write_text('define config.version = "1.0.0"\n', encoding="utf-8")
    (orig_game / "script.rpy").write_text(f'label start:\n    "{text}"\n', encoding="utf-8")
    work_game = project_root / "work" / "game"
    work_game.mkdir(parents=True, exist_ok=True)
    (work_game / "options.rpy").write_text('define config.version = "1.0.0"\n', encoding="utf-8")
    tl_dir = work_game / "tl" / "schinese"
    tl_dir.mkdir(parents=True, exist_ok=True)
    (tl_dir / "script.rpy").write_text(
        f'translate schinese start_0001:\n    # "{text}"\n    ""\n',
        encoding="utf-8",
    )
    return project_root


def _make_row(
    project_id: str,
    *,
    engine: str = "renpy",
    in_renpy_pipeline: bool = True,
    translation_status: str = "待翻译",
    work_dir: str = "",
) -> RegistryRow:
    return RegistryRow(
        project_id=project_id,
        name=project_id,
        path=project_id,
        version="1.0.0",
        layout_status="就绪",
        play_status="待确认",
        translation_status=translation_status,
        notes="",
        engine=engine,
        in_renpy_pipeline=in_renpy_pipeline,
        work_dir=work_dir or f"/tmp/{project_id}/work",
    )


def _create_temp_job(
    tmp_root: Path,
    db_path: Path,
    *,
    names: tuple[str, ...] = ("Game_A", "Game_B"),
    mode: QueueMode = QueueMode.PREPARE_AND_TRANSLATE,
    options: dict | None = None,
) -> tuple[QueueService, dict]:
    iso_root = tmp_root / "iso"
    rc_paths: list[Path] = []
    for name in names:
        proj = _seed_renpy_project(tmp_root / name, text=f"Line {name}.")
        cfg = prc.resolve_project_run_config(project_root=proj, isolation_root=iso_root)
        rc_path = tmp_root / f"{name}.run_config.json"
        prc.write_project_run_config(cfg, rc_path)
        rc_paths.append(rc_path)
    service = QueueService(db_path=db_path)
    snapshot = service.create_job(mode=mode, run_config_paths=rc_paths, options=options)
    return service, snapshot


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class GuiQueueManagementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        cls._app = app if app is not None else QApplication([])

    def test_registry_view_unfinished_filter_and_renpy_eligibility(self) -> None:
        rows = [
            _make_row("r1", translation_status="待翻译"),
            _make_row("r2", translation_status="已完成"),
            _make_row("r3", translation_status="已完成（6.7 增量）"),
            _make_row("mv", engine="rpgmaker_mv", in_renpy_pipeline=False, translation_status="待翻译"),
            _make_row("skip", engine="renpy", in_renpy_pipeline=False, translation_status="待翻译"),
        ]
        self.assertIn(REGISTRY_TRANSLATION_FILTER_UNFINISHED, registry_translation_filter_options())
        self.assertTrue(is_row_unfinished(rows[0]))
        self.assertFalse(is_row_unfinished(rows[1]))
        self.assertFalse(is_row_unfinished(rows[2]))
        self.assertTrue(is_row_queue_eligible_renpy(rows[0]))
        self.assertFalse(is_row_queue_eligible_renpy(rows[3]))
        self.assertFalse(is_row_queue_eligible_renpy(rows[4]))

        filtered = filter_and_sort_registry_rows(
            rows,
            translation_filter=REGISTRY_TRANSLATION_FILTER_UNFINISHED,
        )
        self.assertEqual([r.project_id for r in filtered], ["mv", "r1", "skip"])

    def test_games_registry_panel_multiselect_select_all_renpy_and_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            for name in ("Game_One", "Game_Two", "Game_Done", "Game_MV"):
                (workspace / name / "work").mkdir(parents=True)
            (workspace / "games_registry.json").write_text(
                json.dumps(
                    {
                        "projects": [
                            {"id": "p1", "name": "One", "path": "Game_One", "engine": "renpy", "translation_status": "待翻译"},
                            {"id": "p2", "name": "Two", "path": "Game_Two", "engine": "renpy", "translation_status": "翻译中"},
                            {"id": "p3", "name": "Done", "path": "Game_Done", "engine": "renpy", "translation_status": "已完成"},
                            {"id": "p4", "name": "MV", "path": "Game_MV", "engine": "rpgmaker_mv", "in_renpy_pipeline": False, "translation_status": "待翻译"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            opened: list[str] = []
            panel = GamesRegistryPanel(
                None,
                workspace_root=workspace,
                queue_db_path=workspace / "queue.sqlite3",
                on_open_task_center=opened.append,
                auto_discover_on_show=False,
            )
            try:
                panel.set_workspace_root(workspace)
                self._app.processEvents()
                # Tab chain: skipping NoFocus labels, sort_combo leads directly to table.
                nxt = panel._sort_combo.nextInFocusChain()
                while nxt is not None and nxt.focusPolicy() == Qt.FocusPolicy.NoFocus:
                    nxt = nxt.nextInFocusChain()
                self.assertIs(nxt, panel._table)

                panel._select_all_renpy_rows()
                selected_ids = [r.project_id for r in panel.selected_rows()]
                self.assertEqual(sorted(selected_ids), ["p1", "p2", "p3"])
                self.assertTrue(panel._enqueue_btn.isEnabled())
                self.assertFalse(panel._switch_btn.isEnabled())
                self.assertFalse(panel._save_fields_btn.isEnabled())
                self.assertFalse(panel._edit_group.isVisible())

                # Unfinished toggle syncs bidirectionally with combo.
                panel._unfinished_only_btn.setChecked(True)
                self._app.processEvents()
                self.assertEqual(
                    panel._translation_filter_combo.currentData(),
                    REGISTRY_TRANSLATION_FILTER_UNFINISHED,
                )
                self.assertEqual(
                    sorted(r.project_id for r in panel._filtered_rows),
                    ["p1", "p2", "p4"],
                )
                panel._translation_filter_combo.setCurrentText("全部")
                self._app.processEvents()
                self.assertFalse(panel._unfinished_only_btn.isChecked())

                panel._clear_table_selection()
                self.assertEqual(panel.selected_rows(), [])
                self.assertFalse(panel._enqueue_btn.isEnabled())
            finally:
                panel.deleteLater()

    def test_queue_create_dialog_modes_validation_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "queue.sqlite3"
            proj_a = _seed_renpy_project(root / "Game_A", text="Alpha.")
            proj_b = _seed_renpy_project(root / "Game_B", text="Beta.")
            rows = [
                _make_row("a", work_dir=str(proj_a / "work")),
                _make_row("b", work_dir=str(proj_b / "work")),
            ]

            dlg = QueueCreateDialog(
                rows,
                queue_db_path=db_path,
                available_profiles=("fast-profile",),
            )
            try:
                self.assertTrue(dlg._local_only_checkbox.isChecked())
                self.assertFalse(dlg._start_immediately_cb.isChecked())

                # Invalid budgets rejected.
                with mock.patch("gui_qt.dialogs.queue_create_dialog.message_box_warning") as warn:
                    for bad in ("0", "-2.5", "not-a-number"):
                        dlg._budget_edit.setText(bad)
                        dlg._on_submit()
                    self.assertEqual(warn.call_count, 3)
                    self.assertEqual(dlg.created_job_id, "")

                # Valid budget + model override + prepare_and_translate.
                dlg._budget_edit.setText("3.5")
                dlg._model_combo.setCurrentText("fast-profile")
                dlg._on_submit()
                self.assertTrue(dlg.created_job_id)
                self.assertEqual(dlg.created_snapshot["options"]["model_override"], "fast-profile")
                self.assertAlmostEqual(dlg.created_snapshot["options"]["budget_usd"], 3.5)
                self.assertTrue(dlg.created_snapshot["options"]["prepare"]["local_only"])
                self.assertEqual(dlg.created_snapshot["status"], "pending")
            finally:
                dlg.deleteLater()

            # check_only requires explicit non-latest bound_run_id per row.
            dlg_chk = QueueCreateDialog(rows, queue_db_path=db_path)
            try:
                idx = dlg_chk._mode_combo.findData(QueueMode.CHECK_ONLY.value)
                dlg_chk._mode_combo.setCurrentIndex(idx)
                self.assertFalse(dlg_chk._table.isColumnHidden(3))
                self.assertFalse(dlg_chk._prepare_group.isEnabled())
                with mock.patch("gui_qt.dialogs.queue_create_dialog.message_box_warning") as warn:
                    dlg_chk._table.item(0, 3).setText("latest")
                    dlg_chk._table.item(1, 3).setText("sync-run-002")
                    dlg_chk._on_submit()
                    self.assertEqual(warn.call_count, 1)
                    self.assertEqual(dlg_chk.created_job_id, "")

                dlg_chk._table.item(0, 3).setText("sync-run-001")
                dlg_chk._on_submit()
                self.assertTrue(dlg_chk.created_job_id)
                self.assertEqual(dlg_chk.created_snapshot["mode"], "check_only")
            finally:
                dlg_chk.deleteLater()

    def test_task_center_lazy_load_cli_parity_no_writeback_and_actions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "queue" / "queue.sqlite3"

            # Zero SQLite file created on __init__!
            cold_panel = QueueTaskCenterPanel(None, queue_db_path=db_path)
            try:
                self.assertFalse(db_path.exists())
                cold_panel.refresh_jobs()
                self.assertFalse(db_path.exists())
            finally:
                cold_panel.request_shutdown()
                cold_panel.deleteLater()

            # Seed persisted job with unknown cost and two pending items.
            service, created = _create_temp_job(
                root,
                db_path,
                names=("Game_First", "Game_Second"),
                options={"budget_usd": 4.0},
            )
            job_id = created["job_id"]
            item_1, item_2 = created["items"]

            # Write a sample log file on worker.log.
            (db_path.parent / "worker.log").write_text("line-1\nline-2\n", encoding="utf-8")

            # Re-open a fresh Task Center instance (simulates GUI restart reconnect).
            panel = QueueTaskCenterPanel(None, queue_db_path=db_path)
            try:
                panel.select_job(job_id)
                self._app.processEvents()
                self.assertEqual(panel.current_job_id(), job_id)
                self.assertEqual(panel._actual_cost_label.text(), "未知")
                self.assertEqual(panel._estimated_cost_label.text(), "未知")
                self.assertEqual(panel._budget_label.text(), "$4.0000")
                self.assertIn("line-2", panel._log_view.toPlainText())

                # Zero writeback buttons anywhere in Task Center.
                button_texts = " ".join(
                    b.text() for b in panel.findChildren(QPushButton)
                ).lower()
                for forbidden in ("apply", "work-apply", "写回"):
                    self.assertNotIn(forbidden, button_texts)

                # Parity between CLI QueueService.status allowed_actions & GUI buttons (pending).
                cli_status = service.status(job_id)
                for key, btn in panel._job_action_buttons.items():
                    self.assertEqual(btn.isEnabled(), bool(cli_status["allowed_actions"][key]), key)

                # Reorder: move item_1 down -> item_2 first.
                panel._items_table.selectRow(0)
                panel._run_item_action("move_down")
                self.assertEqual(service.status(job_id)["items"][0]["item_id"], item_2["item_id"])

                # Pause -> verify parity.
                panel._run_job_action("pause")
                cli_paused = service.status(job_id)
                self.assertEqual(cli_paused["status"], "paused")
                for key, btn in panel._job_action_buttons.items():
                    self.assertEqual(btn.isEnabled(), bool(cli_paused["allowed_actions"][key]), key)

                # Simulate a failed item and verify retry parity.
                service.resume_job(job_id)
                service.store.mark_job_running(job_id)
                claim = service.store.claim_next_stage(job_id, "test-worker")
                assert claim is not None
                service.store.complete_attempt(
                    claim["attempt_id"],
                    status=AttemptStatus.FAILED,
                    error_code="TEST_FAIL",
                    error_message="boom",
                )
                service.store.skip_item(job_id, item_1["item_id"], reason="skip")
                panel.refresh_jobs(select_job_id=job_id)
                cli_err = service.status(job_id)
                for key, btn in panel._job_action_buttons.items():
                    self.assertEqual(btn.isEnabled(), bool(cli_err["allowed_actions"][key]), key)

                # Retry failed item via Task Center -> item goes back to pending.
                panel._run_job_action("retry_failed")
                self.assertEqual(service.status(job_id)["counts"]["pending"], 1)

                # Stop -> verify parity.
                panel._run_job_action("stop")
                cli_stopped = service.status(job_id)
                self.assertEqual(cli_stopped["status"], "stopped")
                for key, btn in panel._job_action_buttons.items():
                    self.assertEqual(btn.isEnabled(), bool(cli_stopped["allowed_actions"][key]), key)
            finally:
                panel.request_shutdown()
                panel.deleteLater()

    def test_task_center_pause_banner_category_breakdown_and_unknown_retry_confirm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "queue" / "queue.sqlite3"
            service, created = _create_temp_job(
                root,
                db_path,
                names=("Game_P6_A", "Game_P6_B"),
                options={"budget_usd": 2.0},
            )
            job_id = created["job_id"]
            item_1 = created["items"][0]
            service.store.mark_job_running(job_id)
            claim = service.store.claim_next_stage(job_id, "w-p6")
            assert claim is not None
            service.store.settle_attempt_budget(
                job_id,
                item_1["item_id"],
                claim["stage_name"],
                claim["attempt_id"],
                [{"category": "translation", "status": "outcome_unknown", "evidence": {"run_id": "run-x", "error_code": "TIMEOUT"}}],
            )
            service.store.complete_attempt(
                claim["attempt_id"],
                status=AttemptStatus.OUTCOME_UNKNOWN,
                run_id="run-x",
                error_code="QUEUE_TRANSLATE_OUTCOME_UNKNOWN",
                error_message="timeout",
            )
            service.store.request_pause(
                job_id,
                reason="存在未确认的结果未知请求",
                pause_code="QUEUE_PAUSED_OUTCOME_UNKNOWN",
            )

            panel = QueueTaskCenterPanel(None, queue_db_path=db_path)
            try:
                panel.select_job(job_id)
                self._app.processEvents()
                self.assertFalse(panel._pause_banner.isHidden())
                self.assertIn("结果未知", panel._pause_banner.text())
                self.assertEqual(panel._remaining_budget_label.text(), "未知（无法保证）")
                self.assertIn("正文翻译", panel._category_breakdown_label.text())
                self.assertIn("Embedding", panel._category_breakdown_label.text())

                # User declines confirmation -> item stays blocked.
                panel._items_table.selectRow(0)
                with mock.patch("gui_qt.widgets.queue_task_center.message_box_question", return_value=False) as q:
                    panel._run_item_action("retry")
                    self.assertEqual(q.call_count, 1)
                self.assertEqual(service.status(job_id)["items"][0]["status"], "blocked")

                # User confirms -> retries with ack_unknown_billing=True.
                with mock.patch("gui_qt.widgets.queue_task_center.message_box_question", return_value=True) as q:
                    panel._run_item_action("retry")
                    self.assertEqual(q.call_count, 1)
                self.assertEqual(service.status(job_id)["items"][0]["status"], "pending")
            finally:
                panel.request_shutdown()
                panel.deleteLater()

    def test_mainwindow_queue_route_independent_of_game_switch(self) -> None:
        import translator_runtime as runtime

        prev_base_dir = runtime.BASE_DIR
        window = MainWindow()
        prev_game_root = window.state._game_root
        prev_config_path = window.state.config_path
        prev_redirect = window.state._game_root_redirect_from
        try:
            self.assertTrue(hasattr(window, "header_queue_btn"))
            self.assertTrue(hasattr(window, "_queue_task_center"))
            self.assertEqual(len(window._shell_nav_rows), 5)
            window.header_queue_btn.click()
            self._app.processEvents()
            self.assertEqual(window._current_shell_route(), "queue")
            self.assertTrue(window.header_queue_btn.isChecked())
            self.assertFalse(window.header_log_btn.isChecked())

            # Switching current game state does not reset queue route or panel object.
            panel_before = window._queue_task_center
            with tempfile.TemporaryDirectory() as tmp:
                window.state.config_path = Path(tmp) / "translator_config.json"
                fake_game = Path(tmp) / "Game_X"
                fake_game.mkdir()
                window.state.set_game_root(fake_game)
                self._app.processEvents()
            self.assertIs(window._queue_task_center, panel_before)
            self.assertEqual(window._current_shell_route(), "queue")
        finally:
            window.state.config_path = prev_config_path
            window.state._game_root = prev_game_root
            window.state._game_root_redirect_from = prev_redirect
            runtime.BASE_DIR = prev_base_dir
            gui_test_support.close_main_window(window)
            window.deleteLater()


if __name__ == "__main__":
    unittest.main()
