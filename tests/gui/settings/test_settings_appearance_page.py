"""Independent construction tests for the #202 Phase D Appearance Settings page."""
from __future__ import annotations

import unittest

from gui_qt.settings.page_contract import SettingsIssue, SettingsPage
from gui_qt.appearance.theme_helpers import (
    ACCENT_DEFAULT,
    ACCENT_SYSTEM,
    BACKDROP_DEFAULT,
    BACKDROP_MICA,
    THEME_DARK,
    THEME_SYSTEM,
)

try:
    from PySide6.QtWidgets import QApplication
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
    AppearanceSettingsPage = None  # type: ignore[misc,assignment]
else:
    IMPORT_ERROR = None
    from gui_qt.settings.appearance_page import AppearanceSettingsPage

from tests.support import gui_test_support


@gui_test_support.skip_unless_gui(AppearanceSettingsPage is None, IMPORT_ERROR)
class AppearanceSettingsPageContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.page = AppearanceSettingsPage()

    def tearDown(self) -> None:
        self.page.widget.deleteLater()
        self._app.processEvents()

    def test_page_satisfies_settings_protocol(self) -> None:
        self.assertIsInstance(self.page, SettingsPage)
        self.assertEqual(self.page.page_key, "appearance")
        self.assertEqual(self.page.nav_label, "外观")
        self.assertEqual(self.page.config_keys, frozenset({"theme", "accent", "backdrop"}))
        self.assertIn("preview_theme", self.page.immediate_action_ids)
        self.assertIn("preview_accent", self.page.immediate_action_ids)
        self.assertIn("preview_backdrop", self.page.immediate_action_ids)
        self.assertIn("download_fonts", self.page.immediate_action_ids)

    def test_load_collect_round_trip_theme(self) -> None:
        self.page.load({"theme": THEME_DARK, "accent": ACCENT_SYSTEM, "backdrop": BACKDROP_MICA})
        collected = self.page.collect()
        self.assertEqual(collected["theme"], THEME_DARK)
        self.assertEqual(collected["accent"], ACCENT_SYSTEM)
        self.assertEqual(collected["backdrop"], BACKDROP_MICA)
        self.assertEqual(set(collected), set(self.page.config_keys))

    def test_reset_restores_last_loaded_baseline(self) -> None:
        self.page.load({"theme": THEME_DARK, "accent": ACCENT_SYSTEM, "backdrop": BACKDROP_MICA})
        self.page.theme_combo.setCurrentIndex(
            self.page.theme_combo.findData(THEME_SYSTEM)
        )
        self.page.accent_combo.setCurrentIndex(
            self.page.accent_combo.findData(ACCENT_DEFAULT)
        )
        self.page.backdrop_combo.setCurrentIndex(
            self.page.backdrop_combo.findData(BACKDROP_DEFAULT)
        )
        self.page.reset()
        self.assertEqual(self.page.collect()["theme"], THEME_DARK)
        self.assertEqual(self.page.collect()["accent"], ACCENT_SYSTEM)
        self.assertEqual(self.page.collect()["backdrop"], BACKDROP_MICA)

    def test_reset_emits_theme_preview_for_host(self) -> None:
        calls: list[str] = []
        accent_calls: list[str] = []
        backdrop_calls: list[str] = []
        page = AppearanceSettingsPage(
            on_theme_preview=lambda preference: calls.append(preference),
            on_accent_preview=lambda preference: accent_calls.append(preference),
            on_backdrop_preview=lambda preference: backdrop_calls.append(preference),
        )
        try:
            page.load(
                {
                    "theme": THEME_SYSTEM,
                    "accent": ACCENT_DEFAULT,
                    "backdrop": BACKDROP_DEFAULT,
                }
            )
            page.theme_combo.setCurrentIndex(page.theme_combo.findData(THEME_DARK))
            page.accent_combo.setCurrentIndex(page.accent_combo.findData(ACCENT_SYSTEM))
            page.backdrop_combo.setCurrentIndex(page.backdrop_combo.findData(BACKDROP_MICA))
            self.assertEqual(calls, [THEME_DARK])
            self.assertEqual(accent_calls, [ACCENT_SYSTEM])
            self.assertEqual(backdrop_calls, [BACKDROP_MICA])
            page.reset()
            self.assertEqual(page.collect()["theme"], THEME_SYSTEM)
            self.assertEqual(page.collect()["accent"], ACCENT_DEFAULT)
            self.assertEqual(page.collect()["backdrop"], BACKDROP_DEFAULT)
            self.assertEqual(calls, [THEME_DARK, THEME_SYSTEM])
            self.assertEqual(accent_calls, [ACCENT_SYSTEM, ACCENT_DEFAULT])
            self.assertEqual(backdrop_calls, [BACKDROP_MICA, BACKDROP_DEFAULT])
        finally:
            page.widget.deleteLater()
            self._app.processEvents()

    def test_restore_does_not_replace_baseline(self) -> None:
        self.page.load(
            {"theme": THEME_DARK, "accent": ACCENT_DEFAULT, "backdrop": BACKDROP_DEFAULT}
        )
        self.page.load(
            {"theme": THEME_SYSTEM, "accent": ACCENT_SYSTEM, "backdrop": BACKDROP_MICA},
            restore=True,
        )
        self.assertEqual(self.page.collect()["theme"], THEME_SYSTEM)
        self.assertEqual(self.page.collect()["accent"], ACCENT_SYSTEM)
        self.assertEqual(self.page.collect()["backdrop"], BACKDROP_MICA)
        self.page.reset()
        self.assertEqual(self.page.collect()["theme"], THEME_DARK)
        self.assertEqual(self.page.collect()["accent"], ACCENT_DEFAULT)
        self.assertEqual(self.page.collect()["backdrop"], BACKDROP_DEFAULT)

    def test_focus_issue_targets_theme_combo(self) -> None:
        issue = SettingsIssue("appearance", "theme", "invalid")
        self.assertTrue(self.page.focus_issue(issue))
        accent_issue = SettingsIssue("appearance", "accent", "invalid")
        self.assertTrue(self.page.focus_issue(accent_issue))
        backdrop_issue = SettingsIssue("appearance", "backdrop", "invalid")
        self.assertTrue(self.page.focus_issue(backdrop_issue))

    def test_set_task_running_disables_theme_keeps_cancel_download(self) -> None:
        self.assertTrue(self.page.theme_combo.isEnabled())
        self.assertTrue(self.page.accent_combo.isEnabled())
        self.assertTrue(self.page.backdrop_combo.isEnabled())
        self.page.set_task_running(True)
        self.assertFalse(self.page.theme_combo.isEnabled())
        self.assertFalse(self.page.accent_combo.isEnabled())
        self.assertFalse(self.page.backdrop_combo.isEnabled())
        self.assertFalse(self.page.download_fonts_btn.isEnabled())
        busy_page = AppearanceSettingsPage(is_font_install_running=lambda: True)
        try:
            busy_page.set_task_running(True)
            self.assertTrue(busy_page.download_fonts_btn.isEnabled())
        finally:
            busy_page.widget.deleteLater()
            self._app.processEvents()
        self.page.set_task_running(False)
        self.assertTrue(self.page.theme_combo.isEnabled())
        self.assertTrue(self.page.accent_combo.isEnabled())
        self.assertTrue(self.page.backdrop_combo.isEnabled())

    def test_theme_preview_uses_host_callback(self) -> None:
        calls: list[str] = []
        page = AppearanceSettingsPage(
            on_theme_preview=lambda preference: calls.append(preference)
        )
        try:
            page.theme_combo.setCurrentIndex(page.theme_combo.findData(THEME_DARK))
            self.assertEqual(calls, [THEME_DARK])
            page.load({"theme": THEME_SYSTEM})
            self.assertEqual(calls, [THEME_DARK])
        finally:
            page.widget.deleteLater()
            self._app.processEvents()

    def test_download_fonts_uses_host_callback(self) -> None:
        calls: list[str] = []
        page = AppearanceSettingsPage(
            on_download_fonts=lambda: calls.append("download")
        )
        try:
            page.download_fonts_btn.click()
            self.assertEqual(calls, ["download"])
        finally:
            page.widget.deleteLater()
            self._app.processEvents()


if __name__ == "__main__":
    unittest.main()
