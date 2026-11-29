"""Tests for the vendored, theme-aware Tabler icon provider."""
from __future__ import annotations

from pathlib import Path
import unittest

try:
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QColor, QIcon
    from PySide6.QtWidgets import QApplication, QPushButton

    from gui_qt.appearance.icon_provider import set_tabler_button_icon, tabler_icon
    from gui_qt.appearance.theme_tokens import DARK_TOKENS
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class GuiIconProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        cls._app = app or QApplication([])
        cls._resources = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"

    def test_vendored_icon_renders_in_light_and_dark_themes(self) -> None:
        light = tabler_icon(self._resources, "language", dark=False)
        dark = tabler_icon(self._resources, "language", dark=True)

        self.assertFalse(light.isNull())
        self.assertFalse(dark.isNull())
        self.assertFalse(light.pixmap(18, 18, QIcon.Mode.Normal).isNull())
        self.assertFalse(dark.pixmap(18, 18, QIcon.Mode.Disabled).isNull())
        self.assertNotEqual(
            light.pixmap(18, 18).cacheKey(),
            dark.pixmap(18, 18).cacheKey(),
        )

    def test_button_helper_sets_consistent_icon_size(self) -> None:
        button = QPushButton("开始翻译")

        set_tabler_button_icon(
            button,
            self._resources,
            "language",
            dark=False,
            role="on_accent",
        )

        self.assertFalse(button.icon().isNull())
        self.assertEqual(button.iconSize(), QSize(18, 18))

    def test_missing_icon_fails_softly(self) -> None:
        icon = tabler_icon(self._resources, "does-not-exist", dark=False)

        self.assertTrue(icon.isNull())

    def test_unknown_role_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            tabler_icon(self._resources, "language", dark=False, role="unknown")

    def test_semantic_icon_roles_stay_light_in_dark_theme(self) -> None:
        expected_semantic = QColor(DARK_TOKENS["fg_on_semantic"]).name()
        expected_accent = QColor(DARK_TOKENS["fg_on_accent"]).name()
        for role, icon_name, expected in (
            ("danger", "player-stop", expected_semantic),
            ("success", "file-import", expected_semantic),
            ("on_accent", "language", expected_accent),
        ):
            with self.subTest(role=role):
                icon = tabler_icon(self._resources, icon_name, dark=True, role=role)
                image = icon.pixmap(18, 18, QIcon.Mode.Normal).toImage()
                opaque_colors = {
                    image.pixelColor(x, y).name()
                    for x in range(image.width())
                    for y in range(image.height())
                    if image.pixelColor(x, y).alpha() > 0
                }
                self.assertIn(expected, opaque_colors)
                if role in {"danger", "success"}:
                    self.assertNotIn(expected_accent, opaque_colors)


if __name__ == "__main__":
    unittest.main()
