"""Contracts for optional Windows 11 Mica backdrop and config helpers."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gui_qt.appearance import backdrop as backdrop_mod
from gui_qt.appearance.theme_helpers import (
    BACKDROP_DEFAULT,
    BACKDROP_MICA,
    THEME_DARK,
    THEME_LIGHT,
    normalize_backdrop_preference,
    read_gui_backdrop_from_config,
    write_gui_backdrop_to_config,
)

try:
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication, QFrame, QWidget

    from gui_qt.app import MainWindow
    from gui_qt.appearance.theme import clear_theme_caches
except ImportError as exc:
    QPalette = None  # type: ignore[assignment,misc]
    QApplication = None  # type: ignore[assignment,misc]
    QFrame = None  # type: ignore[assignment,misc]
    QWidget = None  # type: ignore[assignment,misc]
    MainWindow = None  # type: ignore[assignment,misc]
    clear_theme_caches = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support


class BackdropConfigAndSupportTests(unittest.TestCase):
    def test_backdrop_config_helpers_round_trip(self) -> None:
        self.assertEqual(normalize_backdrop_preference("MICA"), BACKDROP_MICA)
        self.assertEqual(normalize_backdrop_preference(" default "), BACKDROP_DEFAULT)
        self.assertEqual(normalize_backdrop_preference("acrylic"), BACKDROP_DEFAULT)
        self.assertEqual(normalize_backdrop_preference(None), BACKDROP_DEFAULT)

        self.assertEqual(read_gui_backdrop_from_config({}), BACKDROP_DEFAULT)
        cfg: dict[str, object] = {"gui": {"theme": "dark", "accent": "system"}}
        write_gui_backdrop_to_config(cfg, "Mica")
        self.assertEqual(
            cfg["gui"],
            {"theme": "dark", "accent": "system", "backdrop": BACKDROP_MICA},
        )
        self.assertEqual(read_gui_backdrop_from_config(cfg), BACKDROP_MICA)

    def test_supports_windows_mica_matrix(self) -> None:
        self.assertTrue(
            backdrop_mod.supports_windows_mica(
                platform_name="windows",
                os_name="nt",
                build_number=22621,
            )
        )
        self.assertTrue(
            backdrop_mod.supports_windows_mica(
                platform_name="windows",
                os_name="nt",
                build_number=22000,
            )
        )
        self.assertFalse(
            backdrop_mod.supports_windows_mica(
                platform_name="windows",
                os_name="nt",
                build_number=19045,
            )
        )
        self.assertFalse(
            backdrop_mod.supports_windows_mica(
                platform_name="cocoa",
                os_name="posix",
                build_number=22621,
            )
        )
        self.assertFalse(
            backdrop_mod.supports_windows_mica(
                platform_name="xcb",
                os_name="posix",
                build_number=22621,
            )
        )
        self.assertFalse(
            backdrop_mod.supports_windows_mica(
                platform_name="offscreen",
                os_name="nt",
                build_number=26300,
            )
        )
        self.assertFalse(
            backdrop_mod.supports_windows_mica(
                platform_name="minimal",
                os_name="nt",
                build_number=26300,
            )
        )
        self.assertEqual(
            backdrop_mod.windows_build_number(
                os_name="nt",
                version_info=SimpleNamespace(build=26300),
            ),
            26300,
        )
        self.assertIsNone(
            backdrop_mod.windows_build_number(
                os_name="posix",
                version_info=SimpleNamespace(build=26300),
            )
        )


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class BackdropQtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._original_palette = QPalette(self._app.palette())
        self._original_stylesheet = self._app.styleSheet()

    def tearDown(self) -> None:
        clear_theme_caches()
        self._app.setStyleSheet(self._original_stylesheet)
        self._app.setPalette(self._original_palette)
        self._app.processEvents()

    def test_apply_window_backdrop_win11_22621_and_reset_to_default(self) -> None:
        win = QWidget()
        chrome = QFrame(win)
        attr_calls: list[tuple[int, int]] = []
        margin_calls: list[int] = []

        def fake_set_attr(_hwnd: int, attr: int, val: int) -> int:
            attr_calls.append((attr, val))
            return 0

        def fake_extend(_hwnd: int, margin: int) -> int:
            margin_calls.append(margin)
            return 0

        try:
            with (
                patch.object(backdrop_mod, "_dwm_set_int_attribute", side_effect=fake_set_attr),
                patch.object(backdrop_mod, "_dwm_extend_frame", side_effect=fake_extend),
            ):
                active = backdrop_mod.apply_window_backdrop(
                    win,
                    BACKDROP_MICA,
                    effective_theme=THEME_DARK,
                    chrome_widgets=(chrome,),
                    supported=True,
                    build_number=22621,
                )
                self.assertTrue(active)
                self.assertTrue(win.property("micaActive"))
                self.assertTrue(chrome.property("micaActive"))
                self.assertIn((backdrop_mod.DWMWA_USE_IMMERSIVE_DARK_MODE, 1), attr_calls)
                self.assertIn(
                    (backdrop_mod.DWMWA_SYSTEMBACKDROP_TYPE, backdrop_mod.DWMSBT_MAINWINDOW),
                    attr_calls,
                )
                self.assertEqual(margin_calls, [-1])

                attr_calls.clear()
                margin_calls.clear()
                active = backdrop_mod.apply_window_backdrop(
                    win,
                    BACKDROP_DEFAULT,
                    effective_theme=THEME_LIGHT,
                    chrome_widgets=(chrome,),
                    supported=True,
                    build_number=22621,
                )
                self.assertFalse(active)
                self.assertFalse(win.property("micaActive"))
                self.assertFalse(chrome.property("micaActive"))
                self.assertIn((backdrop_mod.DWMWA_USE_IMMERSIVE_DARK_MODE, 0), attr_calls)
                self.assertIn(
                    (backdrop_mod.DWMWA_SYSTEMBACKDROP_TYPE, backdrop_mod.DWMSBT_NONE),
                    attr_calls,
                )
                self.assertEqual(margin_calls, [0])
        finally:
            win.close()
            win.deleteLater()
            self._app.processEvents()

    def test_apply_window_backdrop_build_22000_fallback_and_error_rollback(self) -> None:
        win = QWidget()
        attr_calls: list[tuple[int, int]] = []
        margin_calls: list[int] = []

        def fake_set_attr(_hwnd: int, attr: int, val: int) -> int:
            attr_calls.append((attr, val))
            return 0

        def fake_extend(_hwnd: int, margin: int) -> int:
            margin_calls.append(margin)
            return 0

        try:
            with (
                patch.object(backdrop_mod, "_dwm_set_int_attribute", side_effect=fake_set_attr),
                patch.object(backdrop_mod, "_dwm_extend_frame", side_effect=fake_extend),
            ):
                active = backdrop_mod.apply_window_backdrop(
                    win,
                    BACKDROP_MICA,
                    effective_theme=THEME_LIGHT,
                    supported=True,
                    build_number=22000,
                )
                self.assertTrue(active)
                self.assertIn((backdrop_mod.DWMWA_MICA_EFFECT, 1), attr_calls)

            # Non-zero DWM HRESULT rolls back extended margins and micaActive.
            margin_calls.clear()
            with (
                patch.object(
                    backdrop_mod,
                    "_dwm_set_int_attribute",
                    side_effect=lambda _h, attr, _v: 0 if attr == backdrop_mod.DWMWA_USE_IMMERSIVE_DARK_MODE else -1,
                ),
                patch.object(backdrop_mod, "_dwm_extend_frame", side_effect=fake_extend),
            ):
                active = backdrop_mod.apply_window_backdrop(
                    win,
                    BACKDROP_MICA,
                    effective_theme=THEME_DARK,
                    supported=True,
                    build_number=22621,
                )
                self.assertFalse(active)
                self.assertFalse(win.property("micaActive"))
                self.assertEqual(margin_calls, [-1, 0])

            # Unsupported host skips DWM and clears micaActive.
            with (
                patch.object(backdrop_mod, "_dwm_set_int_attribute") as set_attr_mock,
                patch.object(backdrop_mod, "_dwm_extend_frame") as extend_mock,
            ):
                active = backdrop_mod.apply_window_backdrop(
                    win,
                    BACKDROP_MICA,
                    effective_theme=THEME_DARK,
                    supported=False,
                    build_number=19045,
                )
                self.assertFalse(active)
                self.assertFalse(win.property("micaActive"))
                set_attr_mock.assert_not_called()
                extend_mock.assert_not_called()
        finally:
            win.close()
            win.deleteLater()
            self._app.processEvents()

    def test_main_window_syncs_mica_and_theme_dark_attribute(self) -> None:
        assert MainWindow is not None
        resources_dir = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"
        attr_calls: list[tuple[int, int]] = []
        margin_calls: list[int] = []

        def fake_set_attr(_hwnd: int, attr: int, val: int) -> int:
            attr_calls.append((attr, val))
            return 0

        def fake_extend(_hwnd: int, margin: int) -> int:
            margin_calls.append(margin)
            return 0

        window = MainWindow(
            qt_app=self._app,
            resources_dir=resources_dir,
            bootstrap_config={"gui": {"theme": "light", "backdrop": "default"}},
        )
        try:
            with (
                patch.object(backdrop_mod, "supports_windows_mica", return_value=True),
                patch.object(backdrop_mod, "windows_build_number", return_value=22621),
                patch.object(backdrop_mod, "_dwm_set_int_attribute", side_effect=fake_set_attr),
                patch.object(backdrop_mod, "_dwm_extend_frame", side_effect=fake_extend),
            ):
                window._set_theme_preference(THEME_LIGHT, persist=False)
                window._set_backdrop_preference(BACKDROP_MICA, persist=False)
                self.assertTrue(window._mica_active)
                self.assertTrue(window.property("micaActive"))
                self.assertTrue(window.app_sidebar.property("micaActive"))
                self.assertTrue(window._page_header.property("micaActive"))
                self.assertIn((backdrop_mod.DWMWA_USE_IMMERSIVE_DARK_MODE, 0), attr_calls)
                self.assertIn(
                    (backdrop_mod.DWMWA_SYSTEMBACKDROP_TYPE, backdrop_mod.DWMSBT_MAINWINDOW),
                    attr_calls,
                )

                attr_calls.clear()
                window._set_theme_preference(THEME_DARK, persist=False)
                self.assertTrue(window._mica_active)
                self.assertIn((backdrop_mod.DWMWA_USE_IMMERSIVE_DARK_MODE, 1), attr_calls)

                window._set_backdrop_preference(BACKDROP_DEFAULT, persist=False)
                self.assertFalse(window._mica_active)
                self.assertFalse(window.property("micaActive"))
                self.assertFalse(window.app_sidebar.property("micaActive"))
                self.assertIn(0, margin_calls)
        finally:
            gui_test_support.close_main_window(window)
            window.deleteLater()
            self._app.processEvents()


if __name__ == "__main__":
    unittest.main()
