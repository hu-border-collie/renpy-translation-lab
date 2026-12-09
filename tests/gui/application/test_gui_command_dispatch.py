from __future__ import annotations

import ast
import unittest
from enum import StrEnum
from pathlib import Path
from unittest import mock

from gui_qt.command_dispatch import (
    CommandDispatcher,
    CommandKind,
    CommandOutputBuffer,
    CommandSpec,
)
from gui_qt.workbench_session import WorkbenchModeSession

try:
    from gui_qt.app import MainWindow
except ImportError as exc:
    MainWindow = None  # type: ignore[assignment]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


LEGACY_PER_COMMAND_BUFFERS = frozenset(
    {
        "_workflow_step_output_lines",
        "_apply_output_lines",
        "_recheck_output_lines",
        "_probe_output_lines",
        "_profile_probe_output_lines",
        "_profile_models_output_lines",
        "_translate_preflight_output_lines",
        "_sugarcube_batch_output_lines",
        "_sugarcube_keyword_output_lines",
        "_compare_variants_output_lines",
        "_split_output_lines",
        "_repair_output_lines",
        "_apply_revision_output_lines",
        "_apply_revision_stdout_lines",
        "_bootstrap_output_lines",
        "_work_bootstrap_output_lines",
        "_template_generation_output_lines",
        "_doctor_stdout_lines",
        "_build_retry_output_lines",
    }
)


class CommandDispatchUnitTests(unittest.TestCase):
    def test_command_kind_is_strenum_and_parses_safely(self) -> None:
        self.assertTrue(issubclass(CommandKind, StrEnum))
        self.assertEqual(CommandKind.DOCTOR, "doctor")
        self.assertIs(CommandKind.parse(CommandKind.DOCTOR), CommandKind.DOCTOR)
        self.assertIs(CommandKind.parse("doctor"), CommandKind.DOCTOR)
        self.assertIsNone(CommandKind.parse(""))
        self.assertIsNone(CommandKind.parse(None))
        self.assertIsNone(CommandKind.parse("existing"))

    def test_duplicate_registration_raises(self) -> None:
        with self.assertRaises(ValueError):
            CommandDispatcher(
                (
                    CommandSpec(kind=CommandKind.PROBE),
                    CommandSpec(kind=CommandKind.PROBE),
                )
            )

    def test_channel_isolation_error_routing_and_lifecycle_hooks(self) -> None:
        seen_lines: list[str] = []
        flushes: list[str] = []
        errors: list[str] = []
        shutdowns: list[str] = []
        finished: list[tuple[int, str, str]] = []

        dispatcher = CommandDispatcher(
            (
                CommandSpec(
                    kind=CommandKind.APPLY_REVISION,
                    capture_stdout=True,
                    capture_lines=True,
                    error_channel="lines",
                    on_line=seen_lines.append,
                    on_flush_progress=lambda: flushes.append("apply_revision"),
                    on_error=errors.append,
                    on_shutdown=lambda: shutdowns.append("apply_revision"),
                    on_finished=lambda code, buf: finished.append(
                        (code, buf.stdout_text(), buf.lines_text())
                    ),
                ),
                CommandSpec(
                    kind=CommandKind.APPLY,
                    capture_stdout=True,
                    error_channel="stdout",
                    on_finished=lambda code, buf: finished.append(
                        (code, buf.stdout_text(), buf.lines_text())
                    ),
                ),
            )
        )

        self.assertEqual(dispatcher.begin("apply_revision"), CommandKind.APPLY_REVISION)
        self.assertTrue(dispatcher.handle_stdout_line(CommandKind.APPLY_REVISION, '{"ok":true}'))
        self.assertTrue(dispatcher.handle_line(CommandKind.APPLY_REVISION, "log line"))
        self.assertTrue(dispatcher.flush_progress(CommandKind.APPLY_REVISION))
        self.assertTrue(dispatcher.handle_error(CommandKind.APPLY_REVISION, "err line"))
        self.assertTrue(dispatcher.handle_shutdown(CommandKind.APPLY_REVISION))
        self.assertTrue(dispatcher.handle_finished(CommandKind.APPLY_REVISION, 0))

        self.assertEqual(seen_lines, ["log line"])
        self.assertEqual(flushes, ["apply_revision"])
        self.assertEqual(errors, ["err line"])
        self.assertEqual(shutdowns, ["apply_revision"])
        self.assertEqual(finished, [(0, '{"ok":true}', "log line\nerr line")])

        # APPLY ignores merged lines and routes errors to stdout.
        self.assertFalse(dispatcher.handle_line(CommandKind.APPLY, "ignored"))
        self.assertTrue(dispatcher.handle_stdout_line(CommandKind.APPLY, "out1"))
        self.assertTrue(dispatcher.handle_error(CommandKind.APPLY, "err1"))
        self.assertEqual(dispatcher.buffer_for(CommandKind.APPLY).stdout_text(), "out1\nerr1")
        self.assertEqual(dispatcher.buffer_for(CommandKind.APPLY).lines_text(), "")

        dispatcher.clear_all_buffers()
        self.assertEqual(dispatcher.buffer_for(CommandKind.APPLY_REVISION).stdout_lines, [])
        self.assertEqual(dispatcher.buffer_for(CommandKind.APPLY_REVISION).lines, [])
        self.assertEqual(dispatcher.buffer_for(CommandKind.APPLY).stdout_lines, [])

    def test_unknown_command_is_noop_for_callbacks_and_raises_for_buffer(self) -> None:
        dispatcher = CommandDispatcher((CommandSpec(kind=CommandKind.DOCTOR),))
        self.assertIsNone(dispatcher.begin("existing"))
        self.assertFalse(dispatcher.handle_stdout_line("existing", "x"))
        self.assertFalse(dispatcher.handle_line("existing", "x"))
        self.assertFalse(dispatcher.flush_progress("existing"))
        self.assertFalse(dispatcher.handle_error("existing", "x"))
        self.assertFalse(dispatcher.handle_shutdown("existing"))
        self.assertFalse(dispatcher.handle_finished("existing", 0))
        self.assertEqual(dispatcher.stop_label("existing"), "停止")
        self.assertEqual(dispatcher.shell_status("existing"), "任务运行中")
        with self.assertRaises(ValueError):
            dispatcher.buffer_for("unknown")

    def test_buffer_take_helpers_drain_lines(self) -> None:
        buf = CommandOutputBuffer(stdout_lines=["a", "b"], lines=["x", "y"])
        self.assertEqual(buf.take_stdout_text(), "a\nb")
        self.assertEqual(buf.stdout_lines, [])
        self.assertEqual(buf.take_lines_text(), "x\ny")
        self.assertEqual(buf.lines, [])


@unittest.skipIf(MainWindow is None, f"GUI dependencies are unavailable: {IMPORT_ERROR}")
class MainWindowCommandDispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.window = MainWindow.__new__(MainWindow)

    def test_mainwindow_registers_every_command_kind(self) -> None:
        dispatcher = self.window._command_dispatcher()
        self.assertEqual(dispatcher.registered_kinds(), frozenset(CommandKind))

    def test_restoring_mode_session_keeps_doctor_buffer_isolated(self) -> None:
        self.window._active_command = CommandKind.DOCTOR
        self.window._on_cli_stdout_line_ready('{"command":"doctor","ok":true}')

        session = WorkbenchModeSession(workflow_step_output_lines=["step-line-1"])
        self.window._restore_mode_session(session)

        dispatcher = self.window._command_dispatcher()
        self.assertEqual(
            dispatcher.buffer_for(CommandKind.TRANSLATION_WORKFLOW).stdout_lines,
            ["step-line-1"],
        )
        self.assertEqual(
            dispatcher.buffer_for(CommandKind.DOCTOR).stdout_lines,
            ['{"command":"doctor","ok":true}'],
        )

    def test_rejected_start_while_active_preserves_active_command_and_buffer(self) -> None:
        dispatcher = self.window._command_dispatcher()
        self.window._active_command = CommandKind.DOCTOR
        dispatcher.buffer_for(CommandKind.DOCTOR).stdout_lines.append("keep-me")
        self.window._shutdown_requested = False
        self.window._shutdown_confirmation_active = False
        self.window._cli_runner_is_active = lambda: True
        self.window.runner = mock.Mock()
        self.window.runner.run.return_value = False

        started = self.window._start_cli_command(
            CommandKind.PROBE,
            Path("gemini_translate_batch.py"),
            ["probe"],
        )

        self.assertFalse(started)
        self.assertEqual(self.window._active_command, CommandKind.DOCTOR)
        self.assertEqual(
            dispatcher.buffer_for(CommandKind.DOCTOR).stdout_lines,
            ["keep-me"],
        )

    def test_legacy_per_command_buffer_attributes_removed_from_app_source(self) -> None:
        app_path = Path(__file__).resolve().parents[3] / "gui_qt" / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"), filename=str(app_path))
        found: set[str] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and node.attr in LEGACY_PER_COMMAND_BUFFERS
            ):
                found.add(node.attr)
        self.assertEqual(found, set())


if __name__ == "__main__":
    unittest.main()
