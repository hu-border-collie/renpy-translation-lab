"""Regression guards for MainWindow descriptor/scalar hygiene and runner capability (#588 Step 5)."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

from tests.support import gui_test_support

try:
    from PySide6.QtWidgets import QApplication

    from gui_qt.app import MainWindow
    from gui_qt.runtime.cli_runner import CliRunner
except ImportError as exc:
    MainWindow = None  # type: ignore[assignment,misc]
    CliRunner = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


_SCALAR_LIFECYCLE_DEFAULTS = frozenset(
    {
        "_shutdown_requested",
        "_shutdown_confirmation_active",
        "_loading_config_to_ui",
        "_defer_shell_route_transition",
        "_workflow",
    }
)


@gui_test_support.skip_unless_gui(MainWindow is None or CliRunner is None, IMPORT_ERROR)
class MainWindowHygieneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_durable_status_polling_uses_explicit_runner_capability(self) -> None:
        win = MainWindow.__new__(MainWindow)
        win.runner = CliRunner()
        try:
            self.assertTrue(win._durable_status_polling_supported())
            win._shutdown_requested = True
            self.assertFalse(win._durable_status_polling_supported())
        finally:
            win.runner.deleteLater()

        win._shutdown_requested = False
        win.runner = mock.Mock()
        self.assertFalse(win._durable_status_polling_supported())

        win.runner = SimpleNamespace()
        self.assertFalse(win._durable_status_polling_supported())

        win.runner = SimpleNamespace(supports_durable_status_polling=True)
        self.assertTrue(win._durable_status_polling_supported())

    def test_app_py_has_no_clirunner_isinstance_or_redundant_descriptor_getattr(self) -> None:
        app_path = Path(__file__).resolve().parents[3] / "gui_qt" / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"))

        main_window_cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow"
        )
        descriptor_attrs: set[str] = set()
        for item in main_window_cls.body:
            if isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        descriptor_attrs.add(target.id)
        protected_attrs = descriptor_attrs | _SCALAR_LIFECYCLE_DEFAULTS
        self.assertGreaterEqual(len(descriptor_attrs), 41)

        clirunner_isinstance_lines: list[int] = []
        redundant_attr_lines: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if (
                    node.func.id == "isinstance"
                    and len(node.args) == 2
                    and isinstance(node.args[1], ast.Name)
                    and node.args[1].id == "CliRunner"
                ):
                    clirunner_isinstance_lines.append(node.lineno)
                elif (
                    node.func.id in {"getattr", "hasattr"}
                    and len(node.args) >= 2
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id == "self"
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                    and node.args[1].value in protected_attrs
                ):
                    redundant_attr_lines.append(
                        f"{node.func.id}(self, {node.args[1].value!r})@{node.lineno}"
                    )

        self.assertEqual(
            clirunner_isinstance_lines,
            [],
            f"Use explicit runner capability flag instead of isinstance(..., CliRunner): {clirunner_isinstance_lines}",
        )
        self.assertEqual(
            redundant_attr_lines,
            [],
            f"gui_qt/app.py must read guaranteed descriptors/defaults directly: {redundant_attr_lines}",
        )
