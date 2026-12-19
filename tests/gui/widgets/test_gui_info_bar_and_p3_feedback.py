"""Fluent Design P3 feedback component tests (#606)."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_qt.appearance.theme_helpers import load_theme_stylesheet
from gui_qt.reports.check_report import (
    WritebackSummary,
    build_writeback_info_bar_state,
    summarize_manifest_writeback,
)
from gui_qt.reports.doctor_report import DoctorSummary
from gui_qt.user_copy import WRITEBACK_INFO_BAR_COPY

try:
    from PySide6.QtGui import QImage
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QSignalSpy, QTest
    from PySide6.QtWidgets import QApplication, QProgressBar, QScrollArea, QTextEdit

    from gui_qt.app import MainWindow
    from gui_qt.widgets.info_bar import InfoBar, normalize_info_bar_tone
    from gui_qt.widgets.wizard_timeline import WizardTimeline
    from gui_qt.work_modes import WorkMode
except ImportError as exc:
    QImage = None  # type: ignore[assignment,misc]
    QApplication = None  # type: ignore[assignment,misc]
    QProgressBar = None  # type: ignore[assignment,misc]
    MainWindow = None  # type: ignore[assignment,misc]
    InfoBar = None  # type: ignore[assignment,misc]
    normalize_info_bar_tone = None  # type: ignore[assignment,misc]
    WizardTimeline = None  # type: ignore[assignment,misc]
    WorkMode = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support


class WritebackInfoBarPresentationTests(unittest.TestCase):
    def test_idle_running_and_applied_states_hide_info_bar(self) -> None:
        self.assertFalse(build_writeback_info_bar_state(None).visible)
        for status in ("idle", "running", "waiting", "applied", "exported", "no-op"):
            with self.subTest(status=status):
                state = build_writeback_info_bar_state(
                    WritebackSummary(
                        status=status,
                        heading="状态",
                        message="描述",
                        facts=[],
                        findings=[],
                        can_apply=False,
                    )
                )
                self.assertFalse(state.visible)

    def test_allow_without_warnings_renders_success_banner(self) -> None:
        state = build_writeback_info_bar_state(
            WritebackSummary(
                status="safe",
                heading="可以写回翻译",
                message="检查结果为可写回。",
                facts=[],
                findings=[],
                can_apply=True,
                manifest_path="m.json",
            )
        )
        self.assertTrue(state.visible)
        self.assertEqual(state.tone, "success")
        self.assertEqual(state.title, WRITEBACK_INFO_BAR_COPY["allow_title"])
        self.assertEqual(state.action_label, "")
        self.assertEqual(state.action_kind, "")

    def test_allow_with_quality_warnings_renders_warning_banner_and_action(self) -> None:
        state = build_writeback_info_bar_state(
            WritebackSummary(
                status="safe",
                heading="可以写回翻译（有质量报警）",
                message="存在质量报警。",
                facts=[],
                findings=["[质量报警] glossary_miss: 3"],
                can_apply=True,
                manifest_path="m.json",
            ),
            manifest={
                "last_check_summary": {
                    "quality_gate": {
                        "decision": "needs_review",
                        "warning_count": 3,
                        "blocker_count": 0,
                    }
                }
            },
        )
        self.assertTrue(state.visible)
        self.assertEqual(state.tone, "warning")
        self.assertEqual(
            state.title,
            WRITEBACK_INFO_BAR_COPY["allow_with_warnings_title"],
        )
        self.assertIn("3 条译文质量报警", state.message)
        self.assertEqual(state.action_label, WRITEBACK_INFO_BAR_COPY["view_quality_action"])
        self.assertEqual(state.action_kind, "open_check_issues")

    def test_blocked_or_stale_renders_danger_banner_with_recheck_prompt(self) -> None:
        blocker_state = build_writeback_info_bar_state(
            WritebackSummary(
                status="block",
                heading="质量规则阻断写回",
                message="存在 blocker 质量规则，当前不能写回。",
                facts=[],
                findings=[],
                can_apply=False,
                manifest_path="m.json",
            ),
            manifest={
                "last_check_summary": {
                    "quality_gate": {
                        "decision": "block",
                        "warning_count": 1,
                        "blocker_count": 2,
                    }
                }
            },
        )
        self.assertTrue(blocker_state.visible)
        self.assertEqual(blocker_state.tone, "danger")
        self.assertEqual(
            blocker_state.title,
            WRITEBACK_INFO_BAR_COPY["quality_blocker_title"],
        )
        self.assertIn("重新检查", blocker_state.message)
        self.assertEqual(blocker_state.action_kind, "recheck")

        stale_state = build_writeback_info_bar_state(
            WritebackSummary(
                status="stale",
                heading="检查结果已过期",
                message="结果已过期。",
                facts=[],
                findings=[],
                can_apply=False,
                manifest_path="m.json",
            )
        )
        self.assertTrue(stale_state.visible)
        self.assertEqual(stale_state.tone, "danger")
        self.assertEqual(stale_state.title, WRITEBACK_INFO_BAR_COPY["stale_title"])
        self.assertIn("重新检查", stale_state.message)


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class InfoBarWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_tones_compatibility_and_actions(self) -> None:
        self.assertEqual(normalize_info_bar_tone("error"), "danger")
        self.assertEqual(normalize_info_bar_tone("unknown_tone"), "info")

        bar = InfoBar("详情正文", title="标题", tone="info", action_text="查看", closable=True)
        try:
            self.assertIs(bar.property("infoBar"), True)
            self.assertEqual(bar.tone(), "info")
            self.assertEqual(bar.icon_label.text(), "i")
            self.assertEqual(bar.text(), "标题\n详情正文")
            self.assertTrue(bar.wordWrap())
            self.assertFalse(bar.action_button.isHidden())
            self.assertFalse(bar.close_button.isHidden())
            self.assertGreaterEqual(bar.minimumHeight(), 48)
            self.assertEqual(bar.close_button.width(), 32)
            self.assertEqual(bar.close_button.height(), 32)
            self.assertEqual(bar.close_button.text(), "")
            self.assertTrue(bar.close_button.accessibleName())

            bar.set_tone("success")
            self.assertEqual(bar.property("tone"), "success")
            self.assertEqual(bar.icon_label.text(), "✓")

            bar.set_tone("error")
            self.assertEqual(bar.property("tone"), "danger")
            self.assertEqual(bar.icon_label.text(), "×")

            actions: list[str] = []
            closed: list[str] = []
            bar.action_clicked.connect(lambda: actions.append("clicked"))
            bar.closed.connect(lambda: closed.append("closed"))
            bar.action_button.click()
            bar.close_button.click()
            self.assertEqual(actions, ["clicked"])
            self.assertEqual(closed, ["closed"])
            self.assertTrue(bar.isHidden())
        finally:
            bar.deleteLater()

    def test_qss_defines_info_bar_and_slim_fluent_progress_rules(self) -> None:
        resources_dir = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"
        for theme in ("light", "dark"):
            css = load_theme_stylesheet(resources_dir, theme)
            self.assertNotIn("${", css)
            self.assertIn('QFrame[infoBar="true"][tone="success"]', css)
            self.assertIn("QLabel#info_bar_icon", css)
            self.assertIn("QProgressBar#task_status_progress", css)
            self.assertIn("min-height: 4px;", css)
            self.assertIn("QLabel#toast_icon[toastStyle=\"error\"]", css)

    def test_wizard_timeline_paints_cleanly_in_light_and_dark(self) -> None:
        timeline = WizardTimeline()
        timeline.resize(480, 72)
        timeline.set_steps([("a", "准备"), ("b", "运行"), ("c", "完成")])
        timeline.set_current_step("b", "running")
        try:
            for theme in ("light", "dark"):
                timeline._theme_preference = theme  # type: ignore[attr-defined]
                image = QImage(480, 72, QImage.Format.Format_ARGB32)
                image.fill(0)
                timeline.render(image)
                self.assertEqual((image.width(), image.height()), (480, 72))
        finally:
            timeline.deleteLater()


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class MainWindowWritebackInfoBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def _batch_warning_window(self, width: int, height: int, *, long_details: bool = False) -> MainWindow:
        resources = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        manifest = {
            "_manifest_path": str(root / "manifest.json"),
            "job_state": "JOB_STATE_SUCCEEDED",
            "last_check_summary": {
                "safety_level": "safe",
                "pending_files": 3,
                "pending_lines": 120,
                "writeback_gate": {"decision": "allow", "can_apply": True},
                "quality_gate": {"decision": "needs_review", "warning_count": 2},
                "quality_reason_counts": {"glossary_miss": 2},
            },
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        summary = summarize_manifest_writeback(manifest)
        self.assertIsNotNone(summary)
        if long_details:
            records = [f"检查记录 {i}" for i in range(40)]
            summary = replace(summary, facts=summary.facts + records)
        win = MainWindow(bootstrap_config={})
        self.addCleanup(win.deleteLater)
        self.addCleanup(gui_test_support.close_main_window, win)
        win.setStyleSheet(load_theme_stylesheet(resources, "light"))
        win.resize(width, height)
        win.show()
        self._app.processEvents()
        self.enterContext(mock.patch.object(win.state, "get_game_root", return_value=root))
        win._refresh_project_label()
        win._activate_shell_route("workbench:translation")
        win._set_work_mode(WorkMode.BATCH_TRANSLATION, refresh_manifest_writeback=False)
        win._doctor_check_completed = True
        win._set_doctor_summary(DoctorSummary(
            status="ready", heading="项目检查通过", message="可以翻译。",
            facts=[], findings=[], mode="existing_tl_only",
        ))
        win._set_writeback_summary(summary)
        win._sync_workbench_status_surface()
        return win

    def _assert_writeback_actions_visible(self, win: MainWindow) -> None:
        for widget in (
            win.apply_btn, win.export_writeback_btn, win.writeback_issues_toggle_btn,
            win.writeback_info_bar.action_button, win.writeback_key_facts,
        ):
            self.assertTrue(widget.isVisible())
            self.assertEqual(widget.visibleRegion().boundingRect(), widget.rect(), widget.objectName())

    def test_batch_warning_and_writeback_actions_fit_result_viewport(self) -> None:
        win = self._batch_warning_window(1280, 800)
        scroll = win.findChild(QScrollArea, "workbench_content_scroll")
        for width, height in ((1280, 800), (960, 640), (1600, 900)):
            with self.subTest(width=width, height=height):
                win.resize(width, height)
                win._finish_sidebar_animation()
                win._focus_workbench_status_tab(1)
                scroll.verticalScrollBar().setValue(0)
                win._focus_workbench_status_tab(2)
                win._finish_page_transition()
                for _ in range(8):
                    self._app.processEvents()
                self.assertEqual(win.writeback_info_bar.tone(), "warning")
                self.assertTrue(win.writeback_status_label.isHidden())
                self.assertTrue(win.writeback_details.isVisible())
                self.assertIn("3 个文件，约 120 处译文行", win.writeback_key_facts.text())
                self.assertIn("未确认 2", win.writeback_key_facts.text())
                self.assertTrue(win.apply_btn.isEnabled())
                self._assert_writeback_actions_visible(win)

    def test_writeback_summary_precedes_apply_in_keyboard_order(self) -> None:
        win = self._batch_warning_window(960, 640, long_details=True)
        win.activateWindow()
        win._finish_sidebar_animation()
        win._focus_workbench_status_tab(2)
        win._finish_page_transition()
        for _ in range(8):
            self._app.processEvents()

        action = win.writeback_info_bar.action_button
        action.setFocus()
        QTest.keyClick(action, Qt.Key.Key_Tab)
        details = self._app.focusWidget()
        self.assertIsInstance(details, QTextEdit)
        self.assertTrue(details.isReadOnly())
        self.assertTrue(details.accessibleName())
        self.assertIn("3 个文件", details.accessibleDescription())
        self.assertIn("未确认 2", details.accessibleDescription())
        self.assertEqual(details.visibleRegion().boundingRect(), details.rect())
        self.assertIn("可交付", details.toPlainText())
        self.assertIn("manifest.json", details.toPlainText())
        self.assertNotIn("将影响", details.toPlainText())
        self.assertNotIn("未确认", details.toPlainText())
        self.assertIn("将影响", "\n".join(win._current_writeback_summary().facts))

        bar = details.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        QTest.keyClick(details, Qt.Key.Key_PageDown)
        self.assertGreater(bar.value(), 0)
        QTest.keyClick(details, Qt.Key.Key_PageUp)
        self.assertEqual(bar.value(), 0)
        QTest.keyClick(details, Qt.Key.Key_Down)
        self.assertGreater(bar.value(), 0)
        self._assert_writeback_actions_visible(win)
        self.assertTrue(win.writeback_key_facts.isVisible())
        QTest.keyClick(details, Qt.Key.Key_Tab)
        self.assertIs(self._app.focusWidget(), win.apply_btn)
        QTest.keyClick(win.apply_btn, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
        self.assertIs(self._app.focusWidget(), details)
        QTest.keyClick(details, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
        self.assertIs(self._app.focusWidget(), action)

    def test_writeback_summary_replaces_old_scope_and_scroll_position(self) -> None:
        win = self._batch_warning_window(960, 640, long_details=True)
        win._focus_workbench_status_tab(2)
        for _ in range(8):
            self._app.processEvents()
        details = win.writeback_details
        bar = details.verticalScrollBar()
        bar.setValue(bar.maximum())
        self.assertGreater(bar.value(), 0)
        win._set_writeback_summary(WritebackSummary(
            status="block", heading="检查未通过", message="源文件已变化。",
            facts=[f"文件 {i}" for i in range(30)], findings=[], can_apply=False,
        ))
        self._app.processEvents()
        self.assertTrue(win.writeback_key_facts.isHidden())
        self.assertNotIn("3 个文件", details.accessibleDescription())
        self.assertEqual(bar.value(), 0)
        self.assertIn("文件 29", details.toPlainText())
        self.assertNotIn("源文件已变化", details.toPlainText())
        self.assertNotIn("manifest.json", details.toPlainText())
        self.assertFalse(win.apply_btn.isEnabled())

    def test_rapid_result_switch_keeps_actions_visible_after_reflow(self) -> None:
        for animate in (True, False):
            with self.subTest(animate=animate), mock.patch(
                "gui_qt.appearance.motion.system_animations_enabled", return_value=animate,
            ):
                win = self._batch_warning_window(960, 640)
                win._finish_sidebar_animation()
                win._focus_workbench_status_tab(1)
                win._focus_workbench_status_tab(2)
                self.assertEqual(win._page_transition.is_running, animate)
                animation = win._page_transition.active_animation
                if animate:
                    animation.pause()
                for _ in range(8):
                    self._app.processEvents()
                # Reproduce one extra row above the tabs after the first scroll,
                # independently of local font metrics and timer scheduling.
                bar = win.global_project_bar
                bar.setMinimumHeight(bar.height() + win.apply_btn.height())
                if animate:
                    finished = QSignalSpy(animation.finished)
                    animation.resume()
                    self.assertTrue(finished.wait(3000))
                for _ in range(8):
                    self._app.processEvents()
                self._assert_writeback_actions_visible(win)

                scroll = win._workbench_content_scroll.verticalScrollBar()
                scroll.setValue(0)
                bar.setMinimumHeight(bar.height() + win.apply_btn.height())
                for _ in range(8):
                    self._app.processEvents()
                self.assertEqual(scroll.value(), 0)

    def test_writeback_info_bar_reflects_check_states_without_altering_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_file = Path(tmpdir) / "manifest.json"
            manifest_file.write_text(
                (
                    '{"job_state": "JOB_STATE_SUCCEEDED", "last_check_summary": {'
                    '"safety_level": "safe", "writeback_gate": {"decision": "allow"}, '
                    '"quality_gate": {"decision": "needs_review", "warning_count": 2, "blocker_count": 0}'
                    "}}"
                ),
                encoding="utf-8",
            )

            win = MainWindow()
            try:
                win._set_work_mode(WorkMode.BATCH_TRANSLATION, refresh_manifest_writeback=False)

                # 1. Idle hides InfoBar
                self.assertTrue(win.writeback_info_bar.isHidden())

                # 2. Allow without warnings -> success InfoBar + apply_btn enabled
                win._set_writeback_summary(
                    WritebackSummary(
                        status="safe",
                        heading="可以写回翻译",
                        message="可写回。",
                        facts=[],
                        findings=[],
                        can_apply=True,
                        manifest_path=str(manifest_file),
                    )
                )
                self.assertFalse(win.writeback_info_bar.isHidden())
                self.assertEqual(win.writeback_info_bar.property("tone"), "warning")
                self.assertTrue(win.apply_btn.isEnabled())

                # Verify clean allow when manifest has 0 quality warnings
                manifest_clean = Path(tmpdir) / "clean.json"
                manifest_clean.write_text(
                    '{"job_state": "JOB_STATE_SUCCEEDED", "last_check_summary": {"safety_level": "safe"}}',
                    encoding="utf-8",
                )
                win._set_writeback_summary(
                    WritebackSummary(
                        status="safe",
                        heading="可以写回翻译",
                        message="可写回。",
                        facts=[],
                        findings=[],
                        can_apply=True,
                        manifest_path=str(manifest_clean),
                    )
                )
                self.assertEqual(win.writeback_info_bar.property("tone"), "success")
                self.assertTrue(win.writeback_info_bar.action_button.isHidden())
                self.assertTrue(win.apply_btn.isEnabled())

                # 3. Allow with quality warnings -> warning InfoBar + action triggers _open_check_issues
                win._set_writeback_summary(
                    WritebackSummary(
                        status="safe",
                        heading="可以写回翻译（有质量报警）",
                        message="有质量报警。",
                        facts=[],
                        findings=["[质量报警] glossary_miss: 2"],
                        can_apply=True,
                        manifest_path=str(manifest_file),
                    )
                )
                self.assertFalse(win.writeback_info_bar.isHidden())
                self.assertEqual(win.writeback_info_bar.property("tone"), "warning")
                self.assertTrue(win.apply_btn.isEnabled())
                self.assertFalse(win.writeback_info_bar.action_button.isHidden())
                with mock.patch.object(win, "_open_check_issues") as open_issues:
                    win.writeback_info_bar.action_button.click()
                open_issues.assert_called_once()

                # 4. Blocked -> danger InfoBar + apply_btn disabled + recheck wired
                win._set_writeback_summary(
                    WritebackSummary(
                        status="block",
                        heading="质量规则阻断写回",
                        message="被阻断。",
                        facts=[],
                        findings=[],
                        can_apply=False,
                        manifest_path=str(manifest_file),
                    )
                )
                self.assertFalse(win.writeback_info_bar.isHidden())
                self.assertEqual(win.writeback_info_bar.property("tone"), "danger")
                self.assertTrue(win.writeback_status_label.isHidden())
                self.assertTrue(win.writeback_details.isHidden())
                self.assertIn("被阻断。", win.writeback_info_bar.text())
                self.assertFalse(win.apply_btn.isEnabled())
                self.assertFalse(win.writeback_info_bar.action_button.isHidden())
                with mock.patch.object(win, "_on_recheck_writeback") as recheck_mock:
                    win.writeback_info_bar.action_button.click()
                recheck_mock.assert_called_once()

                # Leaving a blocked result must restore the normal status and body.
                win._set_writeback_summary(WritebackSummary(
                    status="applied", heading="翻译已写回", message="该任务已经写回过。",
                    facts=[], findings=[], can_apply=False, manifest_path=str(manifest_file),
                ))
                self.assertTrue(win.writeback_info_bar.isHidden())
                self.assertFalse(win.writeback_status_label.isHidden())
                self.assertFalse(win.writeback_details.isHidden())
                self.assertEqual(win.writeback_details.toPlainText(), "该任务已经写回过。")
                self.assertFalse(win.apply_btn.isEnabled())
            finally:
                gui_test_support.close_main_window(win)
                win.deleteLater()
                self._app.processEvents()


if __name__ == "__main__":
    unittest.main()
