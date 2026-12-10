"""Tests for explicit TaskState ownership and widget-free enablement (#588)."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

from gui_qt.command_dispatch import CommandKind
from gui_qt.reports.check_report import WritebackSummary
from gui_qt.task_state import ShortcutStates, TaskState
from gui_qt.user_copy import KEYWORD_CANDIDATE_COPY
from gui_qt.work_modes import WorkMode
from tests.support import gui_test_support

try:
    from PySide6.QtWidgets import QApplication

    from gui_qt.app import MainWindow
except ImportError as exc:
    MainWindow = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


class _MockButton:
    """Minimal stand-in that tracks setEnabled without exposing isEnabled()."""

    def __init__(self, label: str = "") -> None:
        self.enabled: bool | None = None
        self.visible: bool | None = None
        self._text = label

    def setEnabled(self, value: bool) -> None:
        self.enabled = bool(value)

    def setVisible(self, value: bool) -> None:
        self.visible = bool(value)

    def setText(self, value: str) -> None:
        self._text = value

    def text(self) -> str:
        return self._text


class TaskStateUnitTests(unittest.TestCase):
    def test_defaults_and_running_transitions(self) -> None:
        state = TaskState()
        self.assertFalse(state.running)
        self.assertEqual(state.active_command, "")
        self.assertFalse(state.can_stop)
        self.assertTrue(state.can_doctor)
        self.assertTrue(state.can_save_config)
        self.assertFalse(state.context_switching_locked)
        self.assertFalse(state.page_running_chrome)
        self.assertEqual(
            state.shortcut_states(),
            ShortcutStates(doctor=True, translate=False, kill=False, save_config=True),
        )

        state.running = True
        state.active_command = CommandKind.TRANSLATION_WORKFLOW
        state.can_start = False
        state.can_save_config = False
        self.assertTrue(state.can_stop)
        self.assertFalse(state.can_doctor)
        self.assertTrue(state.context_switching_locked)
        self.assertTrue(state.page_running_chrome)
        self.assertEqual(
            state.shortcut_states(),
            ShortcutStates(doctor=False, translate=False, kill=True, save_config=False),
        )

    def test_doctor_and_template_active_allow_cancel_without_locking_nav(self) -> None:
        state = TaskState(running=True, active_command=CommandKind.DOCTOR, can_start=True)
        self.assertTrue(state.is_doctor_active)
        self.assertFalse(state.context_switching_locked)
        self.assertFalse(state.page_running_chrome)
        self.assertTrue(state.can_doctor)
        self.assertTrue(state.shortcut_states().doctor)

        template = TaskState(running=True, active_command=CommandKind.GENERATE_TEMPLATE)
        self.assertTrue(template.is_generate_template_active)
        self.assertTrue(template.can_doctor)
        self.assertTrue(template.context_switching_locked)

    def test_bootstrap_work_enablement_respects_active_and_engine_gates(self) -> None:
        idle = TaskState(running=False)
        self.assertTrue(idle.can_bootstrap_work(engine_allows_prepare=True, mv_setup_available=False))
        self.assertFalse(idle.can_bootstrap_work(engine_allows_prepare=False, mv_setup_available=False))
        self.assertTrue(idle.can_bootstrap_work(engine_allows_prepare=False, mv_setup_available=True))

        busy_other = TaskState(running=True, active_command=CommandKind.TRANSLATION_WORKFLOW)
        self.assertFalse(busy_other.can_bootstrap_work(engine_allows_prepare=True, mv_setup_available=True))

        busy_self = TaskState(running=True, active_command=CommandKind.BOOTSTRAP_WORK)
        self.assertTrue(busy_self.can_bootstrap_work(engine_allows_prepare=False, mv_setup_available=False))

    def test_writeback_info_bar_and_reset_project_actions(self) -> None:
        state = TaskState(
            running=False,
            can_start=True,
            can_resume=True,
            can_probe=True,
            can_split=True,
            split_submit_visible=True,
            split_submit_enabled=True,
            can_save_config=False,
            can_open_check_issues=True,
            can_recheck=True,
        )
        self.assertTrue(state.writeback_info_bar_action_enabled("open_check_issues"))
        self.assertTrue(state.writeback_info_bar_action_enabled("recheck"))
        self.assertFalse(state.writeback_info_bar_action_enabled("recheck", running=True))
        self.assertFalse(state.writeback_info_bar_action_enabled("unknown"))

        state.running = True
        self.assertFalse(state.writeback_info_bar_action_enabled("open_check_issues"))

        state.reset_project_actions()
        self.assertFalse(state.can_resume)
        self.assertFalse(state.can_probe)
        self.assertFalse(state.can_split)
        self.assertFalse(state.split_submit_visible)
        self.assertFalse(state.split_submit_enabled)
        self.assertFalse(state.can_open_check_issues)
        self.assertFalse(state.can_recheck)
        # Running slot, active command, can_start, and settings save gate stay owned separately.
        self.assertTrue(state.running)
        self.assertTrue(state.can_start)
        self.assertFalse(state.can_save_config)


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class MainWindowTaskStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def _new_stub(self) -> MainWindow:
        return MainWindow.__new__(MainWindow)

    def test_descriptors_share_single_task_state_without_duplicate_fields(self) -> None:
        win = self._new_stub()
        self.assertFalse(win._task_running)
        self.assertEqual(win._active_command, "")
        self.assertNotIn("_task_running", win.__dict__)
        self.assertNotIn("_active_command", win.__dict__)

        win._task_running = True
        win._active_command = CommandKind.DOCTOR
        self.assertTrue(win._task_state().running)
        self.assertEqual(win._task_state().active_command, CommandKind.DOCTOR)
        self.assertNotIn("_task_running", win.__dict__)
        self.assertNotIn("_active_command", win.__dict__)

    def test_shortcuts_and_save_shortcut_derive_from_task_state_not_widget_enabled(self) -> None:
        win = self._new_stub()
        win._doctor_shortcut = _MockButton()
        win._translate_shortcut = _MockButton()
        win._kill_shortcut = _MockButton()
        win._save_config_shortcut = _MockButton()
        # Even real QPushButtons with inverted enabled state must never be consulted.
        win.save_config_btn = mock.Mock()
        win.save_config_btn.isEnabled.side_effect = AssertionError("must not read widget.isEnabled")
        win._config_tab = object()
        win.tab_widget = SimpleNamespace(currentWidget=lambda: win._config_tab)
        win._on_save_config = mock.Mock()

        win._task_state().running = False
        win._task_state().can_start = True
        win._task_state().can_save_config = False
        win._sync_task_shortcuts()

        self.assertTrue(win._doctor_shortcut.enabled)
        self.assertTrue(win._translate_shortcut.enabled)
        self.assertFalse(win._kill_shortcut.enabled)
        self.assertFalse(win._save_config_shortcut.enabled)

        win._shortcut_save_config()
        win._on_save_config.assert_not_called()

        win._task_state().can_save_config = True
        win._shortcut_save_config()
        win._on_save_config.assert_called_once_with()

    def test_page_controls_and_batch_state_derive_from_task_state(self) -> None:
        win = self._new_stub()
        win.translate_btn = _MockButton("开始翻译")
        win.resume_btn = _MockButton("继续翻译")
        win.split_submit_btn = _MockButton("提交剩余包")
        win.kill_btn = _MockButton("停止")
        win.probe_btn = _MockButton("试跑样本请求")
        win.split_btn = _MockButton("拆分翻译包")
        win._active_project_engine = lambda: "renpy"

        task_state = win._task_state()
        task_state.running = True
        task_state.active_command = CommandKind.TRANSLATION_WORKFLOW
        task_state.can_start = False
        task_state.can_resume = False
        task_state.split_submit_visible = True
        task_state.split_submit_enabled = False
        task_state.can_probe = False
        task_state.can_split = True

        batch_state = win._batch_translation_action_state()
        self.assertTrue(batch_state.running)
        self.assertEqual(batch_state.controls["start"], (True, False, "开始翻译"))
        self.assertEqual(batch_state.controls["resume"], (True, False, "继续翻译"))
        self.assertEqual(batch_state.controls["stop"][1], True)
        self.assertEqual(batch_state.controls["split_submit"], (True, False, "提交剩余包"))
        self.assertEqual(batch_state.controls["probe"], (True, False, "试跑样本请求"))
        self.assertEqual(batch_state.controls["split"], (True, True, "拆分翻译包"))

        # Sync page reads TaskState.can_start instead of translate_btn.isEnabled().
        sync_page = mock.Mock()
        sync_page.stop_btn = _MockButton("停止")
        win.sync_translation_page = sync_page
        win._translate_button_label = lambda: "开始同步翻译"
        task_state.can_start = True
        win._sync_sync_translation_page_controls()
        sync_page.set_start_enabled.assert_called_once_with(True)

        # Keywords & revision pages read TaskState.can_start / can_resume.
        win._current_work_mode = lambda: WorkMode.KEYWORD_EXTRACTION
        win._resolve_keyword_merge_candidates_path = lambda: ""
        win._resolve_keyword_merge_glossary_path = lambda: ""
        win._keyword_candidate_open_state = lambda **_kw: (False, "")
        win._keyword_candidate_info_text = lambda: ""
        win._refresh_active_workbench_page = lambda _spec: None
        kw_page = mock.Mock()
        kw_page.start_btn = _MockButton(KEYWORD_CANDIDATE_COPY["sugarcube_start"])
        kw_page.mode_label = _MockButton()
        kw_page.mode_combo = _MockButton()
        kw_page.stop_btn = _MockButton("停止")
        win.keywords_page = kw_page
        task_state.can_resume = True
        win._sync_keywords_page_controls(running=False)
        self.assertTrue(kw_page.set_controls.call_args.kwargs["start_enabled"])
        self.assertTrue(kw_page.set_controls.call_args.kwargs["resume_enabled"])

    def test_writeback_info_bar_uses_task_state_not_button_is_enabled(self) -> None:
        win = self._new_stub()
        win.state = None
        info_bar = mock.Mock()
        win.writeback_info_bar = info_bar
        win.check_issues_btn = mock.Mock()
        win.check_issues_btn.isEnabled.side_effect = AssertionError("must not read button")
        win.recheck_btn = mock.Mock()
        win.recheck_btn.isEnabled.side_effect = AssertionError("must not read button")

        win._task_state().can_recheck = True
        summary = WritebackSummary(
            status="stale",
            heading="需要先重新检查",
            message="请先重新检查",
            facts=[],
            findings=[],
            can_apply=False,
            manifest_path="",
        )
        with mock.patch(
            "gui_qt.app.build_writeback_info_bar_state",
            return_value=SimpleNamespace(
                visible=True,
                action_kind="recheck",
                action_label="重新检查",
                message="请重新检查",
                title="需要重新检查",
                tone="warning",
            ),
        ):
            win._update_writeback_info_bar(summary, running=False)

        self.assertTrue(info_bar.set_content.call_args.kwargs["action_enabled"])
        self.assertEqual(info_bar.set_content.call_args.kwargs["action_text"], "重新检查")

    def test_real_main_window_lifecycle_and_switch_game_root_reset(self) -> None:
        win = MainWindow()
        win.show()
        self._app.processEvents()
        try:
            task_state = win._task_state()
            task_state.can_resume = True
            task_state.can_probe = True
            task_state.can_split = True
            task_state.split_submit_visible = True
            task_state.split_submit_enabled = True
            task_state.can_open_check_issues = True
            task_state.can_recheck = True

            # Doctor run sets running without locking workbench nav or disabling doctor stop.
            win._active_command = CommandKind.DOCTOR
            win._set_task_running(True)
            self.assertTrue(task_state.running)
            self.assertTrue(task_state.is_doctor_active)
            self.assertFalse(task_state.context_switching_locked)
            self.assertTrue(task_state.can_doctor)
            self.assertTrue(win._doctor_shortcut.isEnabled())
            self.assertTrue(win._kill_shortcut.isEnabled())
            self.assertFalse(win._translate_shortcut.isEnabled())
            self.assertTrue(win.workbench_nav.isEnabled())

            # Switching to a regular translation job locks workbench nav and disables doctor.
            win._active_command = CommandKind.TRANSLATION_WORKFLOW
            win._set_task_running(True)
            self.assertTrue(task_state.context_switching_locked)
            self.assertFalse(task_state.can_doctor)
            self.assertFalse(win._doctor_shortcut.isEnabled())
            self.assertFalse(win.workbench_nav.isEnabled())

            win._active_command = ""
            win._set_task_running(False)
            self.assertFalse(task_state.running)
            self.assertFalse(task_state.can_stop)
            self.assertTrue(task_state.can_doctor)
            self.assertTrue(win._doctor_shortcut.isEnabled())
            self.assertFalse(win._kill_shortcut.isEnabled())

            # reset_project_actions clears stale action enablement on project switch.
            task_state.can_resume = True
            task_state.can_probe = True
            task_state.can_recheck = True
            task_state.reset_project_actions()
            self.assertFalse(task_state.can_resume)
            self.assertFalse(task_state.can_probe)
            self.assertFalse(task_state.can_recheck)
        finally:
            win.close()
            self._app.processEvents()

    def test_app_py_has_no_is_enabled_reads_or_direct_init_flags(self) -> None:
        app_path = Path(__file__).resolve().parents[3] / "gui_qt" / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"))

        is_enabled_calls: list[int] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "isEnabled"
            ):
                is_enabled_calls.append(node.lineno)
        self.assertEqual(
            is_enabled_calls,
            [],
            f"gui_qt/app.py must derive state from TaskState rather than .isEnabled() (lines {is_enabled_calls})",
        )

        main_window_cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow"
        )
        init_fn = next(
            node for node in main_window_cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        direct_assigns: list[str] = []
        for node in ast.walk(init_fn):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            for target in targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                    and target.attr in {"_task_running", "_active_command"}
                ):
                    direct_assigns.append(f"{target.attr}@{target.lineno}")
        self.assertEqual(
            direct_assigns,
            [],
            f"MainWindow.__init__ should initialize _task_state_instance once: {direct_assigns}",
        )
