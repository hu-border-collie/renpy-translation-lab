"""Contracts for the unified application shell introduced by the v3 redesign."""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

try:
    from PySide6.QtCore import QPoint, QSize, Qt, QVariantAnimation
    from PySide6.QtWidgets import QApplication

    from gui_qt.app import MainWindow
    from gui_qt.appearance.motion import PageEntranceEffect
    from gui_qt.reports.check_report import WritebackSummary
    from gui_qt.widgets.shell_nav_delegate import ShellNavItemDelegate
except ImportError as exc:
    MainWindow = None  # type: ignore[assignment,misc]
    PageEntranceEffect = None  # type: ignore[assignment,misc]
    WritebackSummary = None  # type: ignore[assignment,misc]
    QApplication = None  # type: ignore[assignment,misc]
    Qt = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from gui_qt.work_modes import WORKBENCH_NAV_ORDER, WorkMode, WorkbenchNavItem
from tests.support import gui_test_support


def _workbench_route(item: WorkbenchNavItem) -> str:
    return f"workbench:{item.value}"


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class GuiShellNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        cls._app = app or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()

    def tearDown(self) -> None:
        gui_test_support.close_main_window(self.window)
        self.window.deleteLater()

    def _route_item(self, route: str):
        item = self.window._shell_route_item(route)
        self.assertIsNotNone(item, route)
        return item

    def _all_routes(self) -> list[str]:
        return [route for _nav, _row, route in self.window._all_shell_nav_routes()]

    def test_single_primary_sidebar_and_default_batch_route(self) -> None:
        batch_route = _workbench_route(WorkbenchNavItem.TRANSLATION)

        self.assertFalse(self.window.shell_nav.isHidden())
        self.assertTrue(self.window.tab_widget.tabBar().isHidden())
        self.assertTrue(self.window.workbench_nav.isHidden())
        # Settings categories remain a horizontal page-local selector.
        self.assertFalse(self.window.settings_nav.isHidden())
        self.assertEqual(len(self.window._shell_nav_rows), 5)
        self.assertIn("settings", self.window._shell_footer_rows)
        self.assertFalse(self.window.shell_nav_footer.isHidden())
        self.assertEqual(self.window._current_shell_route(), batch_route)
        self.assertEqual(self.window.statusBar().currentMessage(), "")
        self.assertTrue(self.window.statusBar().isHidden())
        self.assertEqual(self.window.safety_status_label.text(), "写回门禁 · 尚未检查")
        self.assertIs(
            self.window.safety_status_label.parentWidget(),
            self.window.statusBar(),
        )
        self.assertEqual(
            self.window.shell_nav.currentRow(),
            self.window._shell_nav_rows[batch_route],
        )
        # Task routes show the compact identity bar (#298).
        self.assertFalse(self.window.global_project_bar.isHidden())
        self.assertIs(
            self.window.global_project_bar.parentWidget(),
            self.window.workbench_primary,
        )

        self.assertEqual(self.window.app_sidebar.width(), 224)
        self.assertFalse(self.window.windowIcon().isNull())
        self.assertFalse(self.window.sidebar_brand_icon.pixmap().isNull())
        self.assertEqual(
            self.window.sidebar_brand_icon.accessibleName(),
            "Ren'Py Translation Lab 应用图标",
        )
        self.assertFalse(self.window.sidebar_collapse_btn.icon().isNull())
        self.assertIn("Ctrl+B", self.window.sidebar_collapse_btn.toolTip())
        self.assertFalse(self.window.global_project_bar.isHidden())
        self.assertEqual(self.window.global_project_bar_label.text(), "当前项目")
        self.assertEqual(self.window.shell_nav.iconSize(), QSize(20, 20))
        self.assertIsInstance(self.window.shell_nav.itemDelegate(), ShellNavItemDelegate)
        for route in self._all_routes():
            item = self._route_item(route)
            self.assertFalse(item.icon().isNull(), route)
            self.assertTrue(item.text(), route)

        # Fluent icons cover both sidebar destinations and primary/header actions.
        self.assertFalse(self.window.header_log_btn.icon().isNull())
        self.assertFalse(self.window.batch_translation_page.buttons["start"].icon().isNull())
        self.assertFalse(self.window.save_config_btn.icon().isNull())

        self.window._activate_shell_route("project_prepare")
        self.assertFalse(self.window.global_project_bar.isHidden())

    def test_routes_reuse_existing_workbench_settings_and_diagnostics(self) -> None:
        keywords_route = _workbench_route(WorkbenchNavItem.KEYWORDS)
        self.window._activate_shell_route(keywords_route)
        self.assertEqual(self.window._work_mode, WorkMode.KEYWORD_EXTRACTION)
        self.assertIs(
            self.window.workbench_stack.currentWidget(),
            self.window.keywords_page,
        )

        self.window._activate_shell_route("settings")
        self.assertIs(self.window.tab_widget.currentWidget(), self.window._config_tab)
        context_row = self.window._settings_nav_rows["context"]
        self.window.settings_nav.setCurrentRow(context_row)
        self.assertEqual(self.window.settings_stack.currentIndex(), context_row)
        self.assertEqual(self.window._current_shell_route(), "settings")

        self.window._activate_shell_route("diagnostics")
        self.assertIs(
            self.window.tab_widget.currentWidget(),
            self.window._diagnostics_tab,
        )
        self.assertEqual(self.window._current_shell_route(), "diagnostics")
        self.assertTrue(self.window.header_log_btn.isChecked())

        self.window._activate_shell_route(keywords_route)
        self.assertIs(
            self.window.workbench_stack.currentWidget(),
            self.window.keywords_page,
        )

    def test_repeated_header_log_click_keeps_diagnostics_selected(self) -> None:
        self.window._activate_shell_route("diagnostics")
        self.assertTrue(self.window.header_log_btn.isChecked())

        self.window.header_log_btn.click()

        self.assertEqual(self.window._current_shell_route(), "diagnostics")
        self.assertTrue(self.window.header_log_btn.isChecked())

    def test_safe_non_writeback_result_does_not_claim_apply_is_available(self) -> None:
        self.window._set_writeback_summary(
            WritebackSummary(
                status="safe",
                heading="关键词报告已生成",
                message="报告已生成，不需要写回。",
                facts=[],
                findings=[],
                can_apply=False,
            )
        )

        badge_text = self.window.safety_status_label.text()
        self.assertIn("无需写回", badge_text)
        self.assertNotIn("可安全写回", badge_text)

    def test_programmatic_navigation_keeps_shell_selection_in_sync(self) -> None:
        revision_route = _workbench_route(WorkbenchNavItem.REVISION)

        self.window._focus_settings_section("litellm")
        self.assertEqual(self.window._current_shell_route(), "settings")
        self.assertEqual(
            self.window.shell_nav.currentRow(),
            -1,
        )
        self.assertEqual(
            self.window.shell_nav_footer.currentRow(),
            self.window._shell_footer_rows["settings"],
        )

        self.window._set_work_mode(
            WorkMode.REVISION,
            refresh_manifest_writeback=False,
        )
        # Mode changes do not silently pull the user out of settings.
        self.assertEqual(self.window._current_shell_route(), "settings")
        self.window._focus_workbench_main_tab()
        self.assertEqual(self.window._current_shell_route(), revision_route)
        self.assertEqual(
            self.window.shell_nav.currentRow(),
            self.window._shell_nav_rows[revision_route],
        )

        self.window._expand_diagnostics_log(switch_tab=True)
        self.assertEqual(self.window._current_shell_route(), "diagnostics")
        self.assertEqual(self.window.shell_nav.currentRow(), -1)
        self.assertEqual(self.window.shell_nav_footer.currentRow(), -1)

    def test_tab_focus_does_not_navigate_and_arrows_transfer_focus(self) -> None:
        from PySide6.QtTest import QTest

        self.window.show()
        self._app.processEvents()
        nav = self.window.shell_nav
        footer = self.window.shell_nav_footer
        route = self.window._current_shell_route()
        footer.setFocus(Qt.FocusReason.TabFocusReason)
        self.assertEqual(self.window._current_shell_route(), route)
        QTest.keyClick(footer, Qt.Key.Key_Return)
        self.assertEqual(self.window._current_shell_route(), "settings")
        nav.setFocus(Qt.FocusReason.BacktabFocusReason)
        self.assertEqual(self.window._current_shell_route(), "settings")
        footer.setFocus()
        QTest.keyClick(footer, Qt.Key.Key_Up)
        self.assertTrue(nav.hasFocus())
        self.assertEqual(self.window._current_shell_route(), self._all_routes()[-2])
        QTest.keyClick(nav, Qt.Key.Key_Down)
        self.assertTrue(footer.hasFocus())
        self.assertEqual(self.window._current_shell_route(), "settings")

    def test_status_bar_only_shows_while_a_message_is_active(self) -> None:
        bar = self.window.statusBar()
        bar.showMessage("下载中…")
        self.assertFalse(bar.isHidden())
        bar.clearMessage()
        self.assertTrue(bar.isHidden())

    def test_running_lock_preserves_diagnostics_and_active_task_access(self) -> None:
        batch_route = _workbench_route(WorkbenchNavItem.TRANSLATION)
        self.window._activate_shell_route(batch_route)
        self.window._set_task_running(True)

        self.assertTrue(
            bool(self._route_item(batch_route).flags() & Qt.ItemFlag.ItemIsEnabled)
        )
        for nav_item in WORKBENCH_NAV_ORDER:
            route = _workbench_route(nav_item)
            if route == batch_route:
                continue
            self.assertFalse(
                bool(self._route_item(route).flags() & Qt.ItemFlag.ItemIsEnabled),
                route,
            )
        self.assertTrue(
            bool(
                self._route_item("project_prepare").flags()
                & Qt.ItemFlag.ItemIsEnabled
            )
        )
        self.assertTrue(
            bool(self._route_item("settings").flags() & Qt.ItemFlag.ItemIsEnabled)
        )

        self.window._move_shell_nav(forward=True)
        self.assertEqual(self.window._current_shell_route(), "settings")
        self.window._move_shell_nav(forward=False)
        self.assertEqual(self.window._current_shell_route(), batch_route)
        self.window._activate_shell_route("settings")
        self.assertEqual(self.window._current_shell_route(), "settings")
        self.window._expand_diagnostics_log(switch_tab=True)
        self.assertEqual(self.window._current_shell_route(), "diagnostics")
        self.window._activate_shell_route(batch_route)
        self.assertEqual(self.window._current_shell_route(), batch_route)

        self.window._set_task_running(False)
        for route in self._all_routes():
            self.assertTrue(
                bool(self._route_item(route).flags() & Qt.ItemFlag.ItemIsEnabled),
                route,
            )

    def test_doctor_launch_uses_unified_project_environment_route(self) -> None:
        self.window.runner.run = MagicMock(return_value=True)
        self.window.state.get_game_root = lambda: Path("C:/DemoGame/work")
        self.window._confirm_unsaved_config_before_workflow = lambda: True
        self.window._activate_shell_route("project_prepare")

        self.window._on_run_doctor()

        self.assertEqual(self.window._current_shell_route(), "project_prepare")
        self.assertTrue(self.window.workbench_stack.isHidden())
        self.window.runner.run.assert_called_once()
        self.assertEqual(self.window.runner.run.call_args.args[1][0], "doctor")
        self.window._on_finished(-1)

    def test_doctor_running_allows_shell_page_navigation(self) -> None:
        """Environment check must not trap the user on 项目与环境."""
        self.window.runner.run = MagicMock(return_value=True)
        self.window.state.get_game_root = lambda: Path("C:/DemoGame/work")
        self.window._confirm_unsaved_config_before_workflow = lambda: True
        self.window._activate_shell_route("project_prepare")

        self.window._on_run_doctor()
        self.assertEqual(self.window._active_command, "doctor")
        self.assertTrue(self.window._task_running)
        self.assertFalse(self.window._context_switching_locked())

        for route in self._all_routes():
            self.assertTrue(
                bool(self._route_item(route).flags() & Qt.ItemFlag.ItemIsEnabled),
                route,
            )

        keywords_route = _workbench_route(WorkbenchNavItem.KEYWORDS)
        settings_route = "settings"
        batch_route = _workbench_route(WorkbenchNavItem.TRANSLATION)

        self.window._activate_shell_route(keywords_route)
        self.assertEqual(self.window._current_shell_route(), keywords_route)
        self.assertFalse(self.window.workbench_stack.isHidden())

        self.window._activate_shell_route(settings_route)
        self.assertEqual(self.window._current_shell_route(), settings_route)

        self.window._activate_shell_route(batch_route)
        self.assertEqual(self.window._current_shell_route(), batch_route)

        self.window._activate_shell_route("project_prepare")
        self.assertEqual(self.window._current_shell_route(), "project_prepare")
        self.assertTrue(self.window.workbench_stack.isHidden())

        # Global cancel remains available; project-bar doctor becomes red "停止检查".
        self.assertTrue(self.window.kill_btn.isEnabled())
        self.assertTrue(self.window.doctor_btn.isEnabled())
        self.assertEqual(self.window.doctor_btn.text(), "停止检查")
        self.assertEqual(self.window.doctor_btn.objectName(), "doctor_stop_btn")
        self.assertEqual(self.window.header_task_status_label.text(), "环境检查中")
        self.assertFalse(self.window.translate_btn.isEnabled())
        # Task pages must not pretend they own the doctor job.
        self.assertFalse(self.window._task_page_running_chrome())
        self.assertFalse(self.window.batch_translation_page.buttons["stop"].isEnabled())
        self.assertFalse(self.window.keywords_page.stop_btn.isEnabled())
        self.assertFalse(self.window.sync_translation_page.stop_btn.isEnabled())
        self.assertFalse(self.window.revision_page.stop_btn.isEnabled())
        self.assertFalse(self.window.context_library_page.stop_btn.isEnabled())

        self.window._on_finished(-1)
        self.assertEqual(self.window.doctor_btn.text(), "环境检查")
        self.assertEqual(self.window.doctor_btn.objectName(), "secondary_btn")

    def test_doctor_running_uses_soft_work_mode_switch(self) -> None:
        """Page switches during doctor must not reload manifests from disk."""
        self.window.runner.run = MagicMock(return_value=True)
        self.window.state.get_game_root = lambda: Path("C:/DemoGame/work")
        self.window._confirm_unsaved_config_before_workflow = lambda: True
        self.window._activate_shell_route("project_prepare")
        self.window._on_run_doctor()

        keywords_route = _workbench_route(WorkbenchNavItem.KEYWORDS)
        with patch.object(self.window, "_set_work_mode") as set_mode:
            self.window._activate_shell_route(keywords_route)
            set_mode.assert_called()
            kwargs = set_mode.call_args.kwargs
            self.assertFalse(kwargs.get("refresh_manifest_writeback", True))

        self.window._on_finished(-1)

    def test_doctor_stop_control_stays_on_project_bar(self) -> None:
        """Cancel environment check from 项目与环境, not via foreign page stop buttons."""
        self.window.runner.run = MagicMock(return_value=True)
        self.window.state.get_game_root = lambda: Path("C:/DemoGame/work")
        self.window._confirm_unsaved_config_before_workflow = lambda: True
        self.window._activate_shell_route("project_prepare")
        self.window._on_run_doctor()

        batch_route = _workbench_route(WorkbenchNavItem.TRANSLATION)
        self.window._activate_shell_route(batch_route)
        # Idle-style chrome: start remains visible (disabled), stop is not armed.
        start = self.window.batch_translation_page.buttons["start"]
        stop = self.window.batch_translation_page.buttons["stop"]
        self.assertFalse(start.isHidden())
        self.assertFalse(start.isEnabled())
        self.assertFalse(stop.isEnabled())

        self.window._activate_shell_route("project_prepare")
        self.assertEqual(self.window.doctor_btn.text(), "停止检查")
        with patch.object(self.window, "_on_kill") as on_kill:
            self.window.doctor_btn.click()
            on_kill.assert_called_once_with()

        self.window._on_finished(-1)

    def test_generate_template_uses_project_bar_cancel(self) -> None:
        self.window.state.get_game_root = lambda: Path("C:/DemoGame/work")
        self.window._confirm_unsaved_config_before_workflow = lambda: True
        self.window.runner.run = MagicMock()

        self.window._on_generate_template()

        self.assertEqual(self.window._active_command, "generate_template")
        self.assertEqual(self.window._current_shell_route(), "project_prepare")
        self.assertEqual(self.window.doctor_btn.text(), "停止生成")
        self.assertEqual(self.window.doctor_btn.objectName(), "doctor_stop_btn")
        self.assertTrue(self.window.doctor_btn.isEnabled())
        self.assertEqual(self.window.header_task_status_label.text(), "生成模板中")
        self.assertEqual(self.window.kill_btn.text(), "停止生成")
        with patch.object(self.window, "_on_kill") as on_kill:
            self.window.doctor_btn.click()
            on_kill.assert_called_once_with()

        self.window.runner.finished.emit(-1)
        self.assertEqual(self.window.doctor_btn.text(), "环境检查")
        self.assertEqual(self.window.kill_btn.text(), "停止")

    def test_bootstrap_launch_preserves_and_can_return_to_project_route(self) -> None:
        self.window.state.get_game_root = lambda: Path("C:/DemoGame/work")
        self.window._confirm_unsaved_config_before_workflow = lambda: True
        self.window.runner.run = MagicMock(return_value=True)

        self.window._on_bootstrap_work()

        self.assertEqual(self.window._current_shell_route(), "project_prepare")
        self.assertEqual(self.window.workbench_status_tabs.currentIndex(), 0)
        project_item = self._route_item("project_prepare")
        self.assertTrue(bool(project_item.flags() & Qt.ItemFlag.ItemIsEnabled))
        # Visible cancel on project bar (legacy kill lives on a hidden panel).
        self.assertEqual(self.window.bootstrap_work_btn.text(), "停止准备")
        self.assertEqual(self.window.bootstrap_work_btn.objectName(), "bootstrap_stop_btn")
        self.assertTrue(self.window.bootstrap_work_btn.isEnabled())
        self.assertEqual(self.window.header_task_status_label.text(), "准备工作目录中")
        self.window._activate_shell_route("settings")
        self.window._activate_shell_route("project_prepare")
        self.assertEqual(self.window._current_shell_route(), "project_prepare")
        self.assertEqual(self.window.workbench_status_tabs.currentIndex(), 0)
        self.window.runner.run.assert_called_once()
        self.window.runner.finished.emit(1)
        self.assertEqual(self.window.bootstrap_work_btn.text(), "准备工作目录")
        self.assertEqual(self.window.bootstrap_work_btn.objectName(), "secondary_btn")
        for route in self._all_routes():
            self.assertTrue(
                bool(self._route_item(route).flags() & Qt.ItemFlag.ItemIsEnabled),
                route,
            )

    def test_route_owns_environment_progress_and_optional_writeback_tabs(self) -> None:
        batch_route = _workbench_route(WorkbenchNavItem.TRANSLATION)
        self.window._activate_shell_route(batch_route)
        tab_bar = self.window.workbench_status_tabs.tabBar()

        # Idle/start actions live in the task page; the shared card appears
        # only after batch progress or persisted result state exists.
        self.assertTrue(self.window.workbench_status_card.isHidden())
        self.assertTrue(self.window.workbench_status_tabs.isHidden())
        self.window._workflow = MagicMock(manifest_path="")
        self.window.batch_translation_page.set_project_ready(True)
        self.window._sync_workbench_status_surface(batch_route)
        self.window.workbench_status_tabs.setCurrentIndex(2)

        self.assertFalse(self.window.workbench_status_card.isHidden())
        self.assertFalse(self.window.workbench_status_tabs.isHidden())
        self.assertFalse(tab_bar.isTabVisible(0))
        self.assertTrue(tab_bar.isTabVisible(1))
        self.assertTrue(tab_bar.isTabVisible(2))
        # Batch keeps the shared card, with the compact identity bar above.
        self.assertFalse(self.window.global_project_bar.isHidden())
        self.assertFalse(hasattr(self.window, "workbench_status_toggle_btn"))
        self.assertFalse(hasattr(self.window, "workbench_status_header"))

        self.window._activate_shell_route("project_prepare")
        self.assertFalse(self.window.workbench_status_card.isHidden())
        self.assertFalse(self.window.workbench_status_tabs.isHidden())
        self.assertTrue(tab_bar.isTabVisible(0))
        self.assertFalse(tab_bar.isTabVisible(1))
        self.assertFalse(tab_bar.isTabVisible(2))
        self.assertFalse(self.window.global_project_bar.isHidden())
        self.assertEqual(self.window.workbench_status_tabs.currentIndex(), 0)

        self.window._activate_shell_route(batch_route)
        self.assertFalse(self.window.workbench_status_card.isHidden())
        self.assertFalse(self.window.workbench_status_tabs.isHidden())
        self.assertFalse(tab_bar.isTabVisible(0))
        self.assertTrue(tab_bar.isTabVisible(1))
        self.assertTrue(tab_bar.isTabVisible(2))
        self.assertEqual(self.window.workbench_status_tabs.currentIndex(), 2)

    def test_workflow_empty_cta_navigates_to_project_prepare(self) -> None:
        """Task-page empty CTA must open 项目与环境, not a hidden status tab."""
        batch_route = _workbench_route(WorkbenchNavItem.TRANSLATION)
        self.window._activate_shell_route(batch_route)
        self.window.state.get_game_root = lambda: None  # type: ignore[method-assign]
        self.window._workflow = None
        self.window._writeback_manifest_path = ""
        self.window._sync_workbench_empty_states()

        page = self.window.batch_translation_page
        empty = page.empty_state
        self.assertIs(page.page_stack.currentWidget(), empty)
        self.assertFalse(empty.isHidden())
        btn = empty._action_btn
        self.assertIsNotNone(btn)
        assert btn is not None
        self.assertEqual(btn.text(), "去环境检查")

        btn.click()
        self._app.processEvents()

        self.assertEqual(self.window._current_shell_route(), "project_prepare")
        self.assertEqual(self.window.workbench_status_tabs.currentIndex(), 0)
        self.assertTrue(self.window.workbench_status_tabs.tabBar().isTabVisible(0))
        self.assertTrue(self.window.workbench_stack.isHidden())
        self.assertFalse(self.window.global_project_bar.isHidden())

    def test_project_route_does_not_pollute_task_status_sessions(self) -> None:
        batch_route = _workbench_route(WorkbenchNavItem.TRANSLATION)
        keyword_route = _workbench_route(WorkbenchNavItem.KEYWORDS)
        self.window._activate_shell_route(batch_route)
        self.window.workbench_status_tabs.setCurrentIndex(2)

        self.window._activate_shell_route("project_prepare")
        self.assertEqual(self.window.workbench_status_tabs.currentIndex(), 0)

        self.window._activate_shell_route(keyword_route)
        batch_session = self.window._task_controllers().session_for(
            WorkMode.BATCH_TRANSLATION
        )
        self.assertIsNotNone(batch_session)
        assert batch_session is not None
        self.assertEqual(batch_session.stage_index, 2)
        self.window._activate_shell_route(batch_route)
        self.assertEqual(self.window.workbench_status_tabs.currentIndex(), 2)

    def test_project_switch_resets_saved_task_status_behind_special_route(self) -> None:
        batch_route = _workbench_route(WorkbenchNavItem.TRANSLATION)
        self.window._activate_shell_route(batch_route)
        self.window.workbench_status_tabs.setCurrentIndex(2)
        self.window._activate_shell_route("project_prepare")

        with (
            patch.object(
                self.window.state,
                "set_game_root",
                return_value=(Path("C:/Games/Example/work"), False),
            ),
            patch.object(self.window.runner, "is_running", return_value=False),
            patch.object(self.window, "_load_config_to_ui"),
            patch.object(self.window, "_refresh_diagnostics_context"),
            patch.object(self.window, "_invalidate_manifest_caches"),
            patch.object(self.window, "_apply_work_mode_ui"),
        ):
            self.assertTrue(
                self.window._switch_game_root("C:/Games/Example/work")
            )

        self.assertEqual(self.window._current_shell_route(), "project_prepare")
        self.assertEqual(self.window.workbench_status_tabs.currentIndex(), 0)
        self.assertEqual(self.window._shell_task_status_index, 1)
        batch_session = self.window._task_controllers().session_for(
            WorkMode.BATCH_TRANSLATION
        )
        self.assertIsNotNone(batch_session)
        assert batch_session is not None
        self.assertEqual(batch_session.stage_index, 1)
        self.window._activate_shell_route(batch_route)
        self.assertEqual(self.window.workbench_status_tabs.currentIndex(), 1)

    def test_sidebar_collapse_toggle_and_ctrl_b_shortcut(self) -> None:
        self.window.show()
        self._app.processEvents()

        self.assertFalse(self.window._sidebar_compact)
        self.assertFalse(self.window._shell_nav_delegate.is_compact())
        self.assertEqual(self.window.app_sidebar.width(), 224)
        self.assertFalse(self.window.sidebar_brand_title.isHidden())
        self.assertFalse(self.window.sidebar_brand_subtitle.isHidden())
        self.assertEqual(self.window.sidebar_collapse_btn.toolTip(), "收起侧边栏 (Ctrl+B)")

        btn_pos_before = self.window.sidebar_collapse_btn.pos()
        brand_pos_before = self.window.sidebar_brand_icon.mapTo(
            self.window.app_sidebar, QPoint(0, 0)
        )
        route_tops_before = {
            route: self.window.shell_nav.visualItemRect(self._route_item(route)).top()
            for route in self.window._shell_nav_rows
        }

        self.window.sidebar_collapse_btn.click()
        self.window._finish_sidebar_animation()
        self._app.processEvents()

        self.assertTrue(self.window._sidebar_compact)
        self.assertTrue(self.window._shell_nav_delegate.is_compact())
        self.assertEqual(self.window.app_sidebar.width(), 56)
        self.assertTrue(self.window.sidebar_brand_title.isHidden())
        self.assertTrue(self.window.sidebar_brand_subtitle.isHidden())
        self.assertEqual(self.window.sidebar_collapse_btn.toolTip(), "展开侧边栏 (Ctrl+B)")

        # Fixed margins & fixed-height brand row lock icons horizontally and vertically.
        self.assertEqual(self.window.sidebar_collapse_btn.pos(), btn_pos_before)
        self.assertEqual(
            self.window.sidebar_brand_icon.mapTo(self.window.app_sidebar, QPoint(0, 0)),
            brand_pos_before,
        )
        for route, expected_top in route_tops_before.items():
            self.assertEqual(
                self.window.shell_nav.visualItemRect(self._route_item(route)).top(),
                expected_top,
                route,
            )

        # Compact icon rail still switches routes cleanly and keeps tooltips.
        settings_item = self._route_item("settings")
        self.assertTrue(settings_item.toolTip())
        self.assertFalse(settings_item.icon().isNull())
        self.assertGreater(
            self.window.shell_nav_footer.y(),
            self.window.shell_nav.y(),
        )
        self.window._select_shell_nav_route("settings")
        self.assertEqual(self.window._current_shell_route(), "settings")

        # Ctrl+B restores expanded state.
        self.window._toggle_sidebar_shortcut.activated.emit()
        self.window._finish_sidebar_animation()
        self._app.processEvents()
        self.assertFalse(self.window._sidebar_compact)
        self.assertEqual(self.window.app_sidebar.width(), 224)
        self.assertFalse(self.window.sidebar_brand_title.isHidden())
        self.assertEqual(self.window.sidebar_collapse_btn.pos(), btn_pos_before)
        self.assertEqual(
            self.window.sidebar_brand_icon.mapTo(self.window.app_sidebar, QPoint(0, 0)),
            brand_pos_before,
        )

    def test_sidebar_auto_compact_under_breakpoint_and_manual_override_wins(self) -> None:
        self.window.show()
        self.window.resize(1280, 800)
        self._app.processEvents()
        self.assertFalse(self.window._sidebar_compact)
        self.assertEqual(self.window.app_sidebar.width(), 224)

        # Narrow viewport (< 1008px) auto-collapses to 56px icon rail.
        self.window.resize(960, 640)
        self._app.processEvents()
        self.assertTrue(self.window._sidebar_compact)
        self.assertEqual(self.window.app_sidebar.width(), 56)

        # Widening back (>= 1008px) auto-expands when no manual override exists.
        self.window.resize(1280, 800)
        self._app.processEvents()
        self.assertFalse(self.window._sidebar_compact)
        self.assertEqual(self.window.app_sidebar.width(), 224)

        # Manual collapse persists across subsequent window resizes.
        self.window.sidebar_collapse_btn.click()
        self.window._finish_sidebar_animation()
        self._app.processEvents()
        self.assertTrue(self.window._sidebar_compact)
        self.window.resize(1400, 900)
        self._app.processEvents()
        self.assertTrue(self.window._sidebar_compact)
        self.assertEqual(self.window.app_sidebar.width(), 56)

        # Manual expand also persists across narrow resizes.
        self.window.sidebar_collapse_btn.click()
        self.window._finish_sidebar_animation()
        self._app.processEvents()
        self.assertFalse(self.window._sidebar_compact)
        self.window.resize(980, 640)
        self._app.processEvents()
        self.assertFalse(self.window._sidebar_compact)
        self.assertEqual(self.window.app_sidebar.width(), 224)

    def test_sidebar_toggle_animation_interpolates_and_reverses_cleanly(self) -> None:
        self.window.show()
        self._app.processEvents()

        self.window._set_sidebar_compact(True, user_initiated=True, animate=True)
        anim = self.window._sidebar_anim
        self.assertIsNotNone(anim)
        assert anim is not None
        self.assertEqual(anim.state(), QVariantAnimation.State.Running)
        anim.setCurrentTime(anim.duration() // 2)
        self._app.processEvents()
        mid_width = self.window.app_sidebar.width()
        self.assertGreater(mid_width, 56)
        self.assertLess(mid_width, 224)

        # Reversing mid-flight stops the running animation cleanly and finishes at 224px.
        self.window._set_sidebar_compact(False, user_initiated=True, animate=True)
        self.assertIsNotNone(self.window._sidebar_anim)
        self.assertFalse(self.window._sidebar_brand_text.isHidden())
        self.window._finish_sidebar_animation()
        self._app.processEvents()
        self.assertIsNone(self.window._sidebar_anim)
        self.assertEqual(self.window.app_sidebar.width(), 224)
        self.assertFalse(self.window.sidebar_brand_title.isHidden())
        self.assertFalse(self.window.sidebar_brand_subtitle.isHidden())

    def test_page_entrance_transitions_target_routes_and_clean_up_effects(self) -> None:
        batch_route = _workbench_route(WorkbenchNavItem.TRANSLATION)
        self.assertFalse(self.window._page_transition.is_running)
        self.assertEqual(self.window._last_shell_route, batch_route)

        self.window.show()
        self._app.processEvents()

        with patch("gui_qt.appearance.motion.system_animations_enabled", return_value=True):
            self.window._activate_shell_route("settings")
            self.assertTrue(self.window._page_transition.is_running)
            self.assertIs(self.window._page_transition.active_target, self.window._config_tab)
            self.assertIsInstance(self.window._config_tab.graphicsEffect(), PageEntranceEffect)

            # While on Settings, switching sections animates settings_stack.
            self.window._finish_page_transition()
            self.assertIsNone(self.window._config_tab.graphicsEffect())
            self.window._focus_settings_section("models")
            self.assertTrue(self.window._page_transition.is_running)
            self.assertIs(self.window._page_transition.active_target, self.window.settings_stack)

            # Switching to Diagnostics settles the previous stack effect cleanly.
            self.window._activate_shell_route("diagnostics")
            self.assertIsNone(self.window.settings_stack.graphicsEffect())
            self.assertIs(self.window._page_transition.active_target, self.window._diagnostics_tab)

            # Re-clicking the already active diagnostics header button does not re-trigger.
            self.window._finish_page_transition()
            self.window.header_log_btn.click()
            self.assertFalse(self.window._page_transition.is_running)

            # Returning to workbench from diagnostics animates the outer workbench tab.
            self.window._activate_shell_route(_workbench_route(WorkbenchNavItem.KEYWORDS))
            self.assertIsNone(self.window._diagnostics_tab.graphicsEffect())
            self.assertIs(self.window._page_transition.active_target, self.window._workbench_tab)

            # Jumping directly from workbench into a specific settings section keeps
            # the outer _config_tab entrance instead of cancelling it with settings_stack.
            self.window._finish_page_transition()
            self.window._focus_settings_section("appearance")
            self.assertIs(self.window._page_transition.active_target, self.window._config_tab)
            self.assertIsNone(self.window.settings_stack.graphicsEffect())

            # In-workbench task and prepare transitions target workbench_body /
            # workbench_primary so shared header and status cards stay aligned.
            self.window._activate_shell_route(_workbench_route(WorkbenchNavItem.KEYWORDS))
            self.window._finish_page_transition()
            self.window._activate_shell_route(_workbench_route(WorkbenchNavItem.REVISION))
            self.assertIs(self.window._page_transition.active_target, self.window.workbench_body)
            self.window._activate_shell_route("project_prepare")
            self.assertIsNone(self.window.workbench_body.graphicsEffect())
            self.assertIs(self.window._page_transition.active_target, self.window.workbench_primary)
            self.window._finish_page_transition()
            self.window._activate_shell_route(_workbench_route(WorkbenchNavItem.TRANSLATION))
            self.assertIs(self.window._page_transition.active_target, self.window.workbench_primary)

            self.window._finish_page_transition()
            for widget in (
                self.window._config_tab,
                self.window._diagnostics_tab,
                self.window._workbench_tab,
                self.window.settings_stack,
                self.window.workbench_primary,
                self.window.workbench_body,
                self.window.workbench_stack,
                self.window.workbench_status_tabs,
            ):
                self.assertIsNone(widget.graphicsEffect())

    def test_first_visit_settings_replays_entrance_after_lazy_build(self) -> None:
        self.assertNotIn("workspace", self.window._settings_pages_built)
        self.window.show()
        self._app.processEvents()

        with patch("gui_qt.appearance.motion.system_animations_enabled", return_value=True):
            self.window._activate_shell_route("settings")
            self.assertTrue(self.window._page_transition.is_running)
            self.assertIs(self.window._page_transition.active_target, self.window._config_tab)
            self.assertTrue(self.window._pending_config_tab_entrance_replay)

            # Deferred tab-enter builds the default section and replays _config_tab entrance.
            self._app.processEvents()
            self.assertIn("workspace", self.window._settings_pages_built)
            self.assertFalse(self.window._pending_config_tab_entrance_replay)
            self.assertTrue(self.window._page_transition.is_running)
            self.assertIs(self.window._page_transition.active_target, self.window._config_tab)

            # Second visit finds the page already built and does not schedule replay.
            self.window._finish_page_transition()
            self.window._activate_shell_route(_workbench_route(WorkbenchNavItem.TRANSLATION))
            self.window._finish_page_transition()
            self.window._activate_shell_route("settings")
            self.assertFalse(self.window._pending_config_tab_entrance_replay)
            self.window._finish_page_transition()
            self._app.processEvents()
            self.assertFalse(self.window._page_transition.is_running)

    def test_focus_settings_section_from_workbench_builds_before_single_entrance(self) -> None:
        self.assertNotIn("appearance", self.window._settings_pages_built)
        self.window.show()
        self._app.processEvents()

        with patch("gui_qt.appearance.motion.system_animations_enabled", return_value=True):
            self.window._focus_settings_section("appearance")
            self.assertIn("appearance", self.window._settings_pages_built)
            self.assertTrue(self.window._page_transition.is_running)
            self.assertIs(self.window._page_transition.active_target, self.window._config_tab)
            self.assertIsNone(self.window.settings_stack.graphicsEffect())
            self.assertFalse(self.window._pending_config_tab_entrance_replay)
            self.window._finish_page_transition()

    def test_work_mode_switch_within_translation_animates_workbench_body(self) -> None:
        self.window.show()
        self._app.processEvents()

        with patch("gui_qt.appearance.motion.system_animations_enabled", return_value=True):
            self.assertEqual(self.window._current_work_mode(), WorkMode.BATCH_TRANSLATION)
            self.window._set_work_mode(
                WorkMode.SYNC_TRANSLATION,
                refresh_manifest_writeback=False,
            )
            self.assertTrue(self.window._page_transition.is_running)
            self.assertIs(self.window._page_transition.active_target, self.window.workbench_body)

            self.window._finish_page_transition()
            self.window._set_work_mode(
                WorkMode.BATCH_TRANSLATION,
                refresh_manifest_writeback=False,
                reset_session=True,
            )
            self.assertFalse(self.window._page_transition.is_running)

    def test_workbench_status_tabs_animate_without_overriding_outer_route(self) -> None:
        self.window.show()
        self._app.processEvents()
        self.window._workflow = MagicMock(manifest_path="")
        self.window.batch_translation_page.set_project_ready(True)
        self.window._sync_workbench_status_surface(_workbench_route(WorkbenchNavItem.TRANSLATION))

        with patch("gui_qt.appearance.motion.system_animations_enabled", return_value=True):
            self.window.workbench_status_tabs.setCurrentIndex(2)
            self.assertTrue(self.window._page_transition.is_running)
            self.assertIs(
                self.window._page_transition.active_target,
                self.window.workbench_status_tabs.widget(2),
            )

            self.window._finish_page_transition()
            self.window._activate_shell_route(_workbench_route(WorkbenchNavItem.KEYWORDS))
            self.window._finish_page_transition()
            self.window._activate_shell_route(_workbench_route(WorkbenchNavItem.REVISION))
            self.assertIs(self.window._page_transition.active_target, self.window.workbench_body)
            # Outer workbench transition must not be replaced by status tab callbacks.
            self.window._on_workbench_status_tab_changed(1)
            self.assertIs(self.window._page_transition.active_target, self.window.workbench_body)
            self.window._finish_page_transition()

    def test_diagnostics_inner_tabs_animate_without_overriding_outer_route(self) -> None:
        self.window.show()
        self._app.processEvents()

        with patch("gui_qt.appearance.motion.system_animations_enabled", return_value=True):
            self.window._activate_shell_route("diagnostics")
            self.assertIs(self.window._page_transition.active_target, self.window._diagnostics_tab)

            # While outer diagnostics entrance is running, inner tab sync keeps it intact.
            self.window.diagnostics_inner_tabs.setCurrentIndex(1)
            self.assertIs(self.window._page_transition.active_target, self.window._diagnostics_tab)

            self.window._finish_page_transition()
            self.window.diagnostics_inner_tabs.setCurrentIndex(2)
            self.assertTrue(self.window._page_transition.is_running)
            self.assertIs(
                self.window._page_transition.active_target,
                self.window.diagnostics_inner_tabs.widget(2),
            )
            self.window._finish_page_transition()

    def test_profiles_section_tabs_animate_without_overriding_outer_transitions(self) -> None:
        self.window.show()
        self._app.processEvents()

        with patch("gui_qt.appearance.motion.system_animations_enabled", return_value=True):
            self.window._activate_shell_route("settings")
            self.window._finish_page_transition()
            self.window._focus_settings_section("profiles")
            page = self.window._profiles_page()
            self.assertIsNotNone(page)
            assert page is not None
            page._on_create_section()
            self.assertIs(self.window._page_transition.active_target, self.window.settings_stack)

            # While settings_stack transition is running, inner sub-tab keeps it intact.
            page.section_tabs.setCurrentIndex(1)
            self.assertIs(self.window._page_transition.active_target, self.window.settings_stack)

            self.window._finish_page_transition()
            page.section_tabs.setCurrentIndex(2)
            self.assertTrue(self.window._page_transition.is_running)
            self.assertIs(self.window._page_transition.active_target, page._sections[2])
            self.window._finish_page_transition()


if __name__ == "__main__":
    unittest.main()
