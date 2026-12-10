import unittest
from pathlib import Path
from unittest import mock

from tests.support import gui_test_support

try:
    from PySide6.QtWidgets import QApplication

    from gui_qt.app import MainWindow
except ImportError as exc:
    MainWindow = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class GuiWorkflowGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()

    def tearDown(self):
        gui_test_support.close_main_window(self.window)
        self.window.deleteLater()
        self._app.processEvents()

    def test_confirm_unsaved_config_before_workflow_cancel_returns_false(self):
        self.window._settings_coordinator.set_baseline({"api_key_count": 1})
        message_box = mock.Mock()
        save_btn, discard_btn, cancel_btn = object(), object(), object()
        message_box.addButton.side_effect = [save_btn, discard_btn, cancel_btn]
        message_box.clickedButton.return_value = cancel_btn
        with (
            mock.patch.object(
                self.window,
                "_current_config_ui_snapshot",
                return_value={"api_key_count": 2},
            ),
            mock.patch("gui_qt.app.QMessageBox", return_value=message_box),
        ):
            allowed = self.window._confirm_unsaved_config_before_workflow()

        self.assertFalse(allowed)

    def test_update_keyword_merge_btn_disabled_when_not_ready(self):
        with (
            mock.patch.object(self.window, "_resolve_keyword_merge_candidates_path", return_value=""),
            mock.patch.object(self.window, "_resolve_keyword_merge_glossary_path", return_value=""),
        ):
            self.window._update_keyword_merge_btn_enabled()

        self.assertFalse(self.window.keyword_merge_btn.isEnabled())

    def test_switch_game_root_invalidates_manifest_caches(self):
        invalidate_calls: list[Path | None] = []

        with (
            mock.patch.object(
                self.window.state,
                "set_game_root",
                return_value=(Path("C:/Games/Example/work"), False),
            ),
            mock.patch.object(self.window, "_load_config_to_ui"),
            mock.patch.object(self.window, "_apply_work_mode_ui"),
            mock.patch.object(self.window, "_refresh_diagnostics_context"),
            mock.patch.object(
                self.window,
                "_invalidate_manifest_caches",
                side_effect=lambda manifest_path=None: invalidate_calls.append(manifest_path),
            ),
        ):
            self.assertTrue(self.window._switch_game_root("C:/Games/Example/work"))

        self.assertEqual(invalidate_calls, [None])


if __name__ == "__main__":
    unittest.main()