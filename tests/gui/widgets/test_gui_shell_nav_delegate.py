"""Tests for the Fluent NavigationView delegate on shell_nav."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import QRect, QSize, Qt
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtWidgets import QApplication, QFrame, QListWidget, QListWidgetItem, QStyleOptionViewItem

    from gui_qt.appearance.icon_provider import fluent_icon
    from gui_qt.appearance.theme_helpers import load_theme_stylesheet
    from gui_qt.appearance.theme_tokens import DARK_TOKENS, LIGHT_TOKENS
    from gui_qt.widgets.shell_nav_delegate import ShellNavItemDelegate
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support

_RESOURCES_DIR = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"


def _colors_in_image(image: QImage) -> set[str]:
    colors: set[str] = set()
    for y in range(image.height()):
        for x in range(image.width()):
            color = image.pixelColor(x, y)
            if color.alpha() > 0:
                colors.add(color.name())
    return colors


def _themed_sidebar(width: int, theme_name: str) -> QFrame:
    sidebar = QFrame()
    sidebar.setObjectName("app_sidebar")
    sidebar.setFixedSize(width, 300)
    sidebar._theme_preference = theme_name  # type: ignore[attr-defined]
    # Qt repolishes all widgets when the application stylesheet changes.
    # Keep it local to the fixture to avoid the native crash seen in Linux CI.
    sidebar.setStyleSheet(load_theme_stylesheet(_RESOURCES_DIR, theme_name))
    return sidebar


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class GuiShellNavDelegateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_indicator_geometry_and_size_hints(self) -> None:
        rect = ShellNavItemDelegate.indicator_rect(QRect(0, 100, 196, 36))
        self.assertEqual(rect.width(), 3.0)
        self.assertEqual(rect.height(), 16.0)
        self.assertEqual(rect.left(), 3.0)
        self.assertEqual(rect.top(), 110.0)

        nav = QListWidget()
        delegate = ShellNavItemDelegate(nav)
        nav.setItemDelegate(delegate)

        first_section = QListWidgetItem("WORKFLOW")
        first_section.setFlags(Qt.ItemFlag.NoItemFlags)
        route = QListWidgetItem("Translate")
        route.setData(Qt.ItemDataRole.UserRole, "workbench:translation")
        second_section = QListWidgetItem("ASSETS")
        second_section.setFlags(Qt.ItemFlag.NoItemFlags)
        locked_route = QListWidgetItem("Settings")
        locked_route.setData(Qt.ItemDataRole.UserRole, "settings")
        locked_route.setFlags(Qt.ItemFlag.ItemIsSelectable)

        for item in (first_section, route, second_section, locked_route):
            nav.addItem(item)

        option = QStyleOptionViewItem()
        self.assertTrue(delegate.is_section_index(nav.indexFromItem(first_section)))
        self.assertFalse(delegate.is_section_index(nav.indexFromItem(route)))
        self.assertFalse(delegate.is_section_index(nav.indexFromItem(locked_route)))

        self.assertEqual(
            delegate.sizeHint(option, nav.indexFromItem(first_section)).height(),
            ShellNavItemDelegate.FIRST_SECTION_HEIGHT,
        )
        self.assertEqual(
            delegate.sizeHint(option, nav.indexFromItem(second_section)).height(),
            ShellNavItemDelegate.SECTION_HEIGHT,
        )
        self.assertEqual(
            delegate.sizeHint(option, nav.indexFromItem(route)).height(),
            ShellNavItemDelegate.ROUTE_ITEM_HEIGHT,
        )
        self.assertEqual(
            ShellNavItemDelegate.FIRST_SECTION_HEIGHT,
            ShellNavItemDelegate.COMPACT_FIRST_SECTION_HEIGHT,
        )
        self.assertEqual(
            ShellNavItemDelegate.SECTION_HEIGHT,
            ShellNavItemDelegate.COMPACT_SECTION_HEIGHT,
        )

        expanded_icon_rect = ShellNavItemDelegate.icon_rect(QRect(0, 52, 208, 36))
        compact_icon_rect = ShellNavItemDelegate.icon_rect(QRect(0, 52, 40, 36))
        self.assertEqual(expanded_icon_rect, compact_icon_rect)

        self.assertEqual(ShellNavItemDelegate.text_opacity_for_width(40), 0.0)
        mid_opacity = ShellNavItemDelegate.text_opacity_for_width(88)
        self.assertGreater(mid_opacity, 0.0)
        self.assertLess(mid_opacity, 1.0)
        self.assertEqual(ShellNavItemDelegate.text_opacity_for_width(208), 1.0)
        nav.deleteLater()

    def test_paints_active_indicator_pill_and_section_headers_across_themes(self) -> None:
        for theme_name, tokens in (("light", LIGHT_TOKENS), ("dark", DARK_TOKENS)):
            with self.subTest(theme=theme_name):
                dark = theme_name == "dark"
                sidebar = _themed_sidebar(224, theme_name)

                nav = QListWidget(sidebar)
                nav.setObjectName("shell_nav")
                nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                nav.setFrameShape(QFrame.Shape.NoFrame)
                nav.setSpacing(1)
                nav.setIconSize(QSize(20, 20))
                nav.setItemDelegate(ShellNavItemDelegate(nav))
                nav.setGeometry(14, 16, 196, 260)

                section = QListWidgetItem("WORKFLOW")
                section.setFlags(Qt.ItemFlag.NoItemFlags)
                selected_item = QListWidgetItem("Translate")
                selected_item.setData(Qt.ItemDataRole.UserRole, "workbench:translation")
                selected_item.setIcon(
                    fluent_icon(_RESOURCES_DIR, "language", dark=dark, role="nav", size=20)
                )
                idle_item = QListWidgetItem("Settings")
                idle_item.setData(Qt.ItemDataRole.UserRole, "settings")
                idle_item.setIcon(
                    fluent_icon(_RESOURCES_DIR, "settings", dark=dark, role="nav", size=20)
                )

                nav.addItem(section)
                nav.addItem(selected_item)
                nav.addItem(idle_item)
                nav.setCurrentItem(selected_item)

                sidebar.show()
                self._app.processEvents()

                indicator_color = QColor(tokens["nav_indicator"]).name()
                section_text_color = QColor(tokens["fg_secondary"]).name()

                selected_rect = nav.visualItemRect(selected_item)
                self.assertLessEqual(selected_rect.height(), 40)
                selected_indicator_box = ShellNavItemDelegate.indicator_rect(
                    selected_rect
                ).toAlignedRect()
                selected_colors = _colors_in_image(
                    nav.viewport().grab(selected_indicator_box).toImage()
                )
                self.assertIn(indicator_color, selected_colors)

                idle_rect = nav.visualItemRect(idle_item)
                idle_indicator_box = ShellNavItemDelegate.indicator_rect(
                    idle_rect
                ).toAlignedRect()
                idle_colors = _colors_in_image(
                    nav.viewport().grab(idle_indicator_box).toImage()
                )
                self.assertNotIn(indicator_color, idle_colors)

                section_rect = nav.visualItemRect(section)
                section_colors = _colors_in_image(
                    nav.viewport().grab(section_rect).toImage()
                )
                self.assertIn(section_text_color, section_colors)
                self.assertNotIn(indicator_color, section_colors)

                sidebar.close()
                sidebar.deleteLater()
                self._app.processEvents()

    def test_compact_mode_size_hints_and_pixel_rendering(self) -> None:
        for theme_name, tokens in (("light", LIGHT_TOKENS), ("dark", DARK_TOKENS)):
            with self.subTest(theme=theme_name):
                dark = theme_name == "dark"
                sidebar = _themed_sidebar(56, theme_name)

                nav = QListWidget(sidebar)
                nav.setObjectName("shell_nav")
                nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                nav.setFrameShape(QFrame.Shape.NoFrame)
                nav.setSpacing(1)
                nav.setIconSize(QSize(20, 20))
                delegate = ShellNavItemDelegate(nav)
                delegate.set_compact(True)
                self.assertTrue(delegate.is_compact())
                nav.setItemDelegate(delegate)
                nav.setGeometry(8, 12, 40, 260)

                section_1 = QListWidgetItem("WORKFLOW")
                section_1.setFlags(Qt.ItemFlag.NoItemFlags)
                selected_item = QListWidgetItem("Translate")
                selected_item.setData(Qt.ItemDataRole.UserRole, "workbench:translation")
                selected_item.setIcon(
                    fluent_icon(_RESOURCES_DIR, "language", dark=dark, role="nav", size=20)
                )
                section_2 = QListWidgetItem("SYSTEM")
                section_2.setFlags(Qt.ItemFlag.NoItemFlags)
                idle_item = QListWidgetItem("Settings")
                idle_item.setData(Qt.ItemDataRole.UserRole, "settings")
                idle_item.setIcon(
                    fluent_icon(_RESOURCES_DIR, "settings", dark=dark, role="nav", size=20)
                )

                for item in (section_1, selected_item, section_2, idle_item):
                    nav.addItem(item)
                nav.setCurrentItem(selected_item)

                option = QStyleOptionViewItem()
                self.assertEqual(
                    delegate.sizeHint(option, nav.indexFromItem(section_1)).height(),
                    ShellNavItemDelegate.COMPACT_FIRST_SECTION_HEIGHT,
                )
                self.assertEqual(
                    delegate.sizeHint(option, nav.indexFromItem(section_2)).height(),
                    ShellNavItemDelegate.COMPACT_SECTION_HEIGHT,
                )
                self.assertEqual(
                    delegate.sizeHint(option, nav.indexFromItem(selected_item)),
                    QSize(0, ShellNavItemDelegate.ROUTE_ITEM_HEIGHT),
                )

                sidebar.show()
                self._app.processEvents()

                indicator_color = QColor(tokens["nav_indicator"]).name()
                divider_color = QColor(tokens["border_light"]).name()

                selected_rect = nav.visualItemRect(selected_item)
                selected_box = ShellNavItemDelegate.indicator_rect(
                    selected_rect
                ).toAlignedRect()
                self.assertIn(
                    indicator_color,
                    _colors_in_image(nav.viewport().grab(selected_box).toImage()),
                )

                idle_rect = nav.visualItemRect(idle_item)
                idle_box = ShellNavItemDelegate.indicator_rect(idle_rect).toAlignedRect()
                self.assertNotIn(
                    indicator_color,
                    _colors_in_image(nav.viewport().grab(idle_box).toImage()),
                )

                divider_rect = nav.visualItemRect(section_2)
                divider_colors = _colors_in_image(
                    nav.viewport().grab(divider_rect).toImage()
                )
                self.assertIn(divider_color, divider_colors)
                self.assertNotIn(indicator_color, divider_colors)

                sidebar.close()
                sidebar.deleteLater()
                self._app.processEvents()

    def test_focus_ring_and_regular_selected_weight(self) -> None:
        from PySide6.QtGui import QFont, QPixmap, QPainter
        from PySide6.QtWidgets import QStyle
        from unittest import mock

        for theme_name, tokens in (("light", LIGHT_TOKENS), ("dark", DARK_TOKENS)):
            with self.subTest(theme=theme_name):
                sidebar = _themed_sidebar(224, theme_name)
                nav = QListWidget(sidebar)
                nav.setObjectName("shell_nav")
                delegate = ShellNavItemDelegate(nav)
                nav.setItemDelegate(delegate)
                item = QListWidgetItem("Translate")
                item.setData(Qt.ItemDataRole.UserRole, "workbench:translation")
                nav.addItem(item)

                pixmap = QPixmap(200, 40)
                pixmap.fill(Qt.GlobalColor.transparent)
                painter = QPainter(pixmap)
                option = QStyleOptionViewItem()
                option.widget = nav
                option.rect = QRect(0, 0, 200, 36)
                option.state = (
                    QStyle.StateFlag.State_Enabled
                    | QStyle.StateFlag.State_Selected
                    | QStyle.StateFlag.State_HasFocus
                )
                seen_weights: list[int] = []
                orig_set_font = painter.setFont

                def _capture_font(font: QFont) -> None:
                    seen_weights.append(int(font.weight()))
                    orig_set_font(font)

                with mock.patch.object(painter, "setFont", side_effect=_capture_font):
                    delegate.paint(painter, option, nav.indexFromItem(item))
                painter.end()

                self.assertIn(int(QFont.Weight.Normal), seen_weights)
                self.assertNotIn(int(QFont.Weight.DemiBold), seen_weights)
                focus_hex = QColor(tokens["focus_stroke_outer"]).name()
                self.assertIn(focus_hex, _colors_in_image(pixmap.toImage()))
                sidebar.deleteLater()


if __name__ == "__main__":
    unittest.main()
