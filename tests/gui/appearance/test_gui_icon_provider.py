"""Tests for the vendored, theme-aware Fluent UI System Icons provider."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

try:
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QColor, QIcon
    from PySide6.QtWidgets import QApplication, QPushButton

    from gui_qt.appearance.icon_provider import (
        FLUENT_ICON_NAMES,
        fluent_icon,
        set_fluent_button_icon,
        set_tabler_button_icon,
        tabler_icon,
    )
    from gui_qt.appearance.theme_tokens import DARK_TOKENS, LIGHT_TOKENS
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support

_HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")


def _opaque_colors(icon: QIcon, mode: QIcon.Mode, *, size: int = 18) -> set[str]:
    image = icon.pixmap(size, size, mode).toImage()
    return {
        image.pixelColor(x, y).name()
        for x in range(image.width())
        for y in range(image.height())
        if image.pixelColor(x, y).alpha() > 0
    }


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class GuiIconProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        cls._app = app or QApplication([])
        cls._resources = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"

    def test_vendored_fluent_svgs_and_license_meet_contract(self) -> None:
        icons_root = self._resources / "icons"
        fluent_dir = icons_root / "fluent"
        self.assertFalse((icons_root / "tabler").exists())
        license_path = fluent_dir / "LICENSE"
        self.assertTrue(license_path.is_file())
        self.assertIn("MIT License", license_path.read_text(encoding="utf-8"))

        svg_files = sorted(fluent_dir.glob("*.svg"))
        self.assertEqual(len(svg_files), len(FLUENT_ICON_NAMES))
        for svg_path in svg_files:
            with self.subTest(svg=svg_path.name):
                raw = svg_path.read_text(encoding="utf-8")
                self.assertIn("currentColor", raw)
                self.assertIsNone(_HEX_COLOR_RE.search(raw))

    def test_all_logical_fluent_icons_render_in_light_and_dark_themes(self) -> None:
        for icon_name in FLUENT_ICON_NAMES:
            with self.subTest(icon=icon_name):
                light = fluent_icon(self._resources, icon_name, dark=False)
                dark = fluent_icon(self._resources, icon_name, dark=True)
                self.assertFalse(light.isNull())
                self.assertFalse(dark.isNull())
                self.assertFalse(light.pixmap(20, 20, QIcon.Mode.Normal).isNull())
                self.assertFalse(dark.pixmap(20, 20, QIcon.Mode.Disabled).isNull())
                self.assertNotEqual(
                    light.pixmap(20, 20).cacheKey(),
                    dark.pixmap(20, 20).cacheKey(),
                )

    def test_button_helper_and_legacy_aliases_apply_consistent_size(self) -> None:
        button = QPushButton("开始翻译")
        set_fluent_button_icon(
            button,
            self._resources,
            "language",
            dark=False,
            role="on_accent",
        )
        self.assertFalse(button.icon().isNull())
        self.assertEqual(button.iconSize(), QSize(18, 18))

        legacy_button = QPushButton("保存")
        set_tabler_button_icon(
            legacy_button,
            self._resources,
            "device-floppy",
            dark=True,
            role="on_accent",
        )
        self.assertFalse(legacy_button.icon().isNull())
        self.assertEqual(legacy_button.iconSize(), QSize(18, 18))
        self.assertFalse(tabler_icon(self._resources, "settings", dark=False).isNull())

    def test_missing_icon_fails_softly(self) -> None:
        icon = fluent_icon(self._resources, "does-not-exist", dark=False)
        self.assertTrue(icon.isNull())

    def test_unknown_role_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fluent_icon(self._resources, "language", dark=False, role="unknown")

    def test_semantic_and_nav_icon_roles_use_expected_tokens(self) -> None:
        expected_semantic = QColor(DARK_TOKENS["fg_on_semantic"]).name()
        expected_accent = QColor(DARK_TOKENS["fg_on_accent"]).name()
        for role, icon_name, expected in (
            ("danger", "player-stop", expected_semantic),
            ("success", "file-import", expected_semantic),
            ("on_accent", "language", expected_accent),
        ):
            with self.subTest(role=role):
                icon = fluent_icon(self._resources, icon_name, dark=True, role=role)
                opaque = _opaque_colors(icon, QIcon.Mode.Normal)
                self.assertIn(expected, opaque)
                if role in {"danger", "success"}:
                    self.assertNotIn(expected_accent, opaque)

        dark_nav = fluent_icon(self._resources, "settings", dark=True, role="nav", size=20)
        self.assertIn(
            QColor(DARK_TOKENS["fg_body"]).name(),
            _opaque_colors(dark_nav, QIcon.Mode.Normal, size=20),
        )
        self.assertIn(
            QColor(DARK_TOKENS["fg_primary"]).name(),
            _opaque_colors(dark_nav, QIcon.Mode.Selected, size=20),
        )
        self.assertIn(
            QColor(DARK_TOKENS["fg_disabled"]).name(),
            _opaque_colors(dark_nav, QIcon.Mode.Disabled, size=20),
        )

        light_nav = fluent_icon(self._resources, "settings", dark=False, role="nav", size=20)
        self.assertIn(
            QColor(LIGHT_TOKENS["fg_body"]).name(),
            _opaque_colors(light_nav, QIcon.Mode.Normal, size=20),
        )
        self.assertIn(
            QColor(LIGHT_TOKENS["fg_disabled"]).name(),
            _opaque_colors(light_nav, QIcon.Mode.Disabled, size=20),
        )

    def test_dynamic_dpr_rendering_matches_requested_scale(self) -> None:
        for dpr in (1.0, 1.5, 2.0, 3.0):
            with self.subTest(dpr=dpr):
                icon = fluent_icon(
                    self._resources,
                    "settings",
                    dark=False,
                    role="nav",
                    size=20,
                    dpr=dpr,
                )
                expected_px = round(20 * dpr)
                pixmap = icon.pixmap(QSize(20, 20), dpr, QIcon.Mode.Normal)
                self.assertEqual(pixmap.width(), expected_px)
                self.assertEqual(pixmap.height(), expected_px)
                self.assertAlmostEqual(pixmap.devicePixelRatio(), dpr, places=2)


if __name__ == "__main__":
    unittest.main()
