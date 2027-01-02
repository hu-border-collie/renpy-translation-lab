"""MV preparation gathers material choices without adopting a scope or review."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tests.support import gui_test_support
from tests.support.mv_project import make_mv_project

try:
    from PySide6.QtWidgets import QApplication, QDialog
    from gui_qt.dialogs.mv_project_setup_dialog import MvProjectSetupDialog
except ImportError as exc:
    MvProjectSetupDialog, IMPORT_ERROR = None, exc
else:
    IMPORT_ERROR = None


@gui_test_support.skip_unless_gui(MvProjectSetupDialog is None, IMPORT_ERROR)
class MvProjectSetupDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_save_keeps_full_game_scope_and_only_returns_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            file, config, _ = make_mv_project(Path(temporary))
            before = file.read_bytes()
            dialog = MvProjectSetupDialog(
                config=config, config_file=file, target_root=config["game_root"]
            )
            self.addCleanup(dialog.deleteLater)
            self.assertTrue(dialog.target_edit.isReadOnly())
            self.assertEqual(dialog.setup["scope"], "full_project")
            dialog._on_save()
            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
            result = dialog.result_config()
            self.assertEqual(result.get("include_files"), config.get("include_files"))
            self.assertEqual(
                result["rpgmaker_mv"].get("occurrence_scope_file"),
                config["rpgmaker_mv"].get("occurrence_scope_file"),
            )
            self.assertFalse(result["prepare"]["enabled"])
            self.assertEqual(file.read_bytes(), before)

    def test_missing_window_and_same_source_cannot_finish_setup(self):
        with tempfile.TemporaryDirectory() as temporary:
            file, config, _ = make_mv_project(Path(temporary))
            dialog = MvProjectSetupDialog(
                config=config, config_file=file, target_root=config["game_root"]
            )
            self.addCleanup(dialog.deleteLater)
            dialog.window_edit.setText("missing-window.json")
            dialog._on_save()
            self.assertIsNone(dialog.result_config())
            self.assertTrue(dialog.error_label.text())
            dialog.window_edit.setText(config["rpgmaker_mv"]["support_window_file"])
            dialog.source_edit.setText(config["game_root"])
            dialog._on_save()
            self.assertIsNone(dialog.result_config())
            self.assertIn("independent", dialog.error_label.text())
            self.assertEqual(json.loads(file.read_text(encoding="utf-8")), config)

    def test_compatibility_inspect_export_and_draft_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            file, config, _ = make_mv_project(root)
            export_dir = root / "compat-export"
            original_window = config["rpgmaker_mv"]["support_window_file"]
            window_bytes = Path(original_window).read_bytes()

            dialog = MvProjectSetupDialog(
                config=config, config_file=file, target_root=config["game_root"]
            )
            self.addCleanup(dialog.deleteLater)

            report = dialog.inspect_compatibility()
            self.assertIsNotNone(report)
            self.assertEqual(report["compatibility_status"], "verified")
            self.assertIn("已核对", dialog.compat_summary_label.text())
            self.assertIn(report["content_root"], dialog.compat_details_view.toPlainText())

            artifacts = dialog.export_compatibility_package(export_dir)
            self.assertIsNotNone(artifacts)
            draft_path = artifacts["draft_path"]
            self.assertTrue(Path(draft_path).is_file())
            # Exporting never replaces the approved window input automatically.
            self.assertEqual(dialog.window_edit.text().strip(), original_window)

            # Selecting the draft explicitly must fail save validation.
            dialog.window_edit.setText(draft_path)
            dialog._on_save()
            self.assertIsNone(dialog.result_config())
            self.assertIn("cannot be used directly", dialog.error_label.text())
            self.assertEqual(Path(original_window).read_bytes(), window_bytes)

    def test_relative_export_path_protection_ignores_different_cwd(self):
        # P1-1: relative source/target paths resolve against config_file.parent, not CWD.
        import os

        with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryDirectory() as other_cwd:
            root = Path(temporary).resolve()
            file, config, _ = make_mv_project(root)
            rel_config = json.loads(json.dumps(config))
            rel_config["game_root"] = "target"
            rel_config["rpgmaker_mv"]["source_root"] = "source"
            rel_config["rpgmaker_mv"]["support_window_file"] = "approved-window.json"
            file.write_text(json.dumps(rel_config), encoding="utf-8")

            target_export = root / "target" / "compat-leak"
            old_cwd = os.getcwd()
            try:
                os.chdir(other_cwd)
                dialog = MvProjectSetupDialog(
                    config=rel_config, config_file=file, target_root="target"
                )
                self.addCleanup(dialog.deleteLater)
                result = dialog.export_compatibility_package(target_export)
            finally:
                os.chdir(old_cwd)

            self.assertIsNone(result)
            self.assertFalse(target_export.exists())
            self.assertIn("independent", dialog.error_label.text())
