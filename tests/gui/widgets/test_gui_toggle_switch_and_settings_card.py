"""Regression tests for WinUI 3 ToggleSwitch, SettingsCard, and SettingsExpander."""
from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QProgressBar

    from gui_qt.widgets.settings_card import SettingsCard, SettingsExpander
    from gui_qt.widgets.toggle_switch import ToggleSwitch
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class ToggleSwitchAndSettingsCardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_toggle_switch_subclasses_checkbox_and_toggles_via_keyboard(self) -> None:
        switch = ToggleSwitch("启用测试选项")
        self.assertIsInstance(switch, QCheckBox)
        self.assertFalse(switch.isChecked())
        switch.show()
        switch.setFocus()
        self._app.processEvents()

        QTest.keyClick(switch, Qt.Key.Key_Space)
        self._app.processEvents()
        self.assertTrue(switch.isChecked())

        pixmap = switch.grab()
        self.assertFalse(pixmap.isNull())
        switch.close()
        switch.deleteLater()

    def test_silent_reload_updates_thumb_without_emitting_toggled(self) -> None:
        from PySide6.QtCore import QSignalBlocker

        switch = ToggleSwitch()
        changes = []
        switch.toggled.connect(changes.append)
        with QSignalBlocker(switch):
            for checked in (True, False):
                switch.setChecked(checked)
                self.assertEqual(switch.thumbPosition, float(checked))
        self.assertEqual(changes, [])
        switch.deleteLater()

    def test_toggle_switch_shows_state_label_when_text_is_empty(self) -> None:
        switch = ToggleSwitch()
        self.assertTrue(switch.show_state_label())
        self.assertGreater(switch.sizeHint().width(), 44)
        self.assertEqual(switch._display_label(), "关")
        switch.setChecked(True)
        self.assertEqual(switch._display_label(), "开")
        switch.deleteLater()

    def test_settings_card_binds_buddy_accessible_name_and_footer(self) -> None:
        combo = QComboBox()
        progress = QProgressBar()
        card = SettingsCard(
            "主题",
            description="选择浅色或深色。",
            control=combo,
            footer=progress,
        )
        self.assertEqual(card.objectName(), "settings_card")
        self.assertIs(card.title_label.buddy(), combo)
        self.assertEqual(combo.accessibleName(), "主题")
        self.assertIs(card.footer_widget, progress)
        card.deleteLater()

    def test_settings_expander_toggles_body_visibility(self) -> None:
        expander = SettingsExpander("高级选项", description="可展开查看细节。", expanded=False)
        self.assertFalse(expander.is_expanded())
        self.assertEqual(expander.property("expanded"), "false")
        self.assertTrue(expander.body.isHidden())

        seen: list[bool] = []
        expander.toggled.connect(seen.append)
        expander.set_expanded(True)
        self.assertTrue(expander.is_expanded())
        self.assertEqual(expander.property("expanded"), "true")
        self.assertFalse(expander.body.isHidden())
        self.assertEqual(seen, [True])
        expander.deleteLater()


if __name__ == "__main__":
    unittest.main()
