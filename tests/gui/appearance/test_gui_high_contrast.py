"""Tests for Windows High Contrast detection and theme/backdrop fallback."""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication, QWidget

    from gui_qt.appearance.backdrop import apply_window_backdrop
    from gui_qt.appearance.high_contrast import is_windows_high_contrast
    from gui_qt.appearance.theme import (
        apply_theme,
        clear_theme_caches,
        is_high_contrast_theme_active,
    )
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support

_RESOURCES_DIR = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"


class HighContrastDetectionTests(unittest.TestCase):
    def test_non_windows_and_headless_platforms_return_false(self) -> None:
        self.assertFalse(is_windows_high_contrast(os_name="posix", platform_name="xcb"))
        self.assertFalse(is_windows_high_contrast(os_name="nt", platform_name="offscreen"))
        self.assertFalse(is_windows_high_contrast(os_name="nt", platform_name="minimal"))

    def test_explicit_query_fn_matrix(self) -> None:
        self.assertTrue(is_windows_high_contrast(query_fn=lambda: True))
        self.assertFalse(is_windows_high_contrast(query_fn=lambda: False))


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class HighContrastThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        self._app.setStyleSheet("")
        clear_theme_caches()

    def test_apply_theme_skips_full_qss_and_disables_mica_in_high_contrast(self) -> None:
        apply_theme(self._app, _RESOURCES_DIR, "light", high_contrast=True)
        self.assertTrue(is_high_contrast_theme_active())
        self.assertNotIn("QMainWindow", self._app.styleSheet())
        self.assertNotIn("#005FB8", self._app.styleSheet())

        widget = QWidget()
        with mock.patch("gui_qt.appearance.backdrop._dwm_set_int_attribute") as dwm_mock:
            active = apply_window_backdrop(
                widget,
                "mica",
                effective_theme="light",
                supported=True,
                build_number=22621,
            )
        self.assertFalse(active)
        dwm_mock.assert_not_called()
        widget.deleteLater()

    def test_apply_theme_restores_full_qss_when_high_contrast_off(self) -> None:
        apply_theme(self._app, _RESOURCES_DIR, "light", high_contrast=False)
        self.assertFalse(is_high_contrast_theme_active())
        self.assertIn("QMainWindow", self._app.styleSheet())


if __name__ == "__main__":
    unittest.main()
