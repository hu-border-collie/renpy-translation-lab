"""Render the real controls without relying on installed symbol fonts."""
from __future__ import annotations

from pathlib import Path
import unittest

from tests.support import gui_test_support

try:
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtGui import QColor
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QPushButton, QRadioButton, QStyle, QStyleFactory,
        QStyleOptionButton, QStyleOptionComboBox, QVBoxLayout, QWidget,
    )

    from gui_qt.appearance.status_icons import StatusBadge
    from gui_qt.appearance.theme_helpers import load_theme_stylesheet
    from gui_qt.appearance.theme_tokens import tokens_for_theme
    from gui_qt.widgets.widget_helpers import NoWheelComboBox, set_disclosure_state
except ImportError as exc:
    QApplication = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

_RESOURCES = Path(__file__).resolve().parents[3] / "gui_qt" / "resources"


def _colors(widget, rect):
    image = widget.grab(rect).toImage()
    return [
        image.pixelColor(x, y).name()
        for y in range(image.height()) for x in range(image.width())
    ]


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class FluentIndicatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = QWidget()
        self.addCleanup(self.root.deleteLater)
        self.addCleanup(self.root.close)
        self.root.resize(320, 160)
        self.layout = QVBoxLayout(self.root)

    def _themes(self):
        for style_name in ("Fusion", "windows11"):
            style = QStyleFactory.create(style_name)
            if style is None:
                continue
            style.setParent(self.root)
            self.root.setStyleSheet("")
            for index in range(self.layout.count()):
                self.layout.itemAt(index).widget().setStyle(style)
            for theme in ("light", "dark"):
                self.root.setStyleSheet(load_theme_stylesheet(
                    _RESOURCES, theme, accent_hex="#881798",
                ))
                self.root.show()
                self.app.processEvents()
                yield style_name, theme, tokens_for_theme(theme, accent_hex="#881798")

    def test_combo_arrow_visible_inside_drop_down(self):
        combo = NoWheelComboBox()
        combo.addItems(["Alpha", "Beta"])
        self.layout.addWidget(combo)
        for style, theme, _ in self._themes():
            for editable in (False, True):
                for enabled in (True, False):
                    with self.subTest(style=style, theme=theme, editable=editable, enabled=enabled):
                        combo.setCurrentIndex(0)
                        combo.setEditable(editable)
                        combo.setEnabled(enabled)
                        self.app.processEvents()
                        option = QStyleOptionComboBox()
                        combo.initStyleOption(option)
                        rect = combo.style().subControlRect(
                            QStyle.ComplexControl.CC_ComboBox, option,
                            QStyle.SubControl.SC_ComboBoxArrow, combo,
                        )
                        colors = _colors(combo, rect.adjusted(3, 4, -3, -4))
                        self.assertGreater(len(set(colors)), 2, "blank drop-down button")
                        if enabled:
                            QTest.mouseClick(combo, Qt.MouseButton.LeftButton, pos=rect.center())
                            self.assertTrue(combo.view().isVisible())
                            QTest.keyClick(combo.view(), Qt.Key.Key_Down)
                            QTest.keyClick(combo.view(), Qt.Key.Key_Return)
                            self.assertEqual(combo.currentText(), "Beta")
                            if editable:
                                combo.setEditText("Custom")
                                self.assertEqual(combo.currentText(), "Custom")

    def test_disclosure_arrows_change_direction_and_theme(self):
        button = QPushButton("Details")
        self.layout.addWidget(button)
        set_disclosure_state(button, False)
        images = {}
        for style, theme, _ in self._themes():
            with self.subTest(style=style, theme=theme):
                for expanded in (False, True):
                    set_disclosure_state(button, expanded)
                    image = button.icon().pixmap(12, 12).toImage()
                    self.assertFalse(image.isNull())
                    self.assertEqual(button.text(), "Details")
                    images[theme, expanded] = image
                self.assertNotEqual(images[theme, False], images[theme, True])
                if theme == "dark":
                    self.assertNotEqual(images["light", True], images["dark", True])

    def test_checkbox_marks_and_accent_survive_theme_change(self):
        check = QCheckBox()
        check.setTristate(True)
        self.layout.addWidget(check)
        for style, theme, tokens in self._themes():
            for enabled in (True, False):
                with self.subTest(style=style, theme=theme, enabled=enabled):
                    check.setEnabled(enabled)
                    option = QStyleOptionButton()
                    check.initStyleOption(option)
                    rect = check.style().subElementRect(
                        QStyle.SubElement.SE_CheckBoxIndicator, option, check,
                    ).adjusted(2, 2, -2, -2)
                    pixels = {}
                    for state in Qt.CheckState:
                        check.setCheckState(state)
                        pixels[state] = _colors(check, rect)
                    fg = QColor(tokens["fg_on_accent"]).name()
                    bg = QColor(tokens["accent_primary" if enabled else "fg_disabled"]).name()
                    for state in (Qt.CheckState.Checked, Qt.CheckState.PartiallyChecked):
                        self.assertGreaterEqual(pixels[state].count(fg), 3)
                        self.assertGreaterEqual(pixels[state].count(bg), 10)
                    self.assertNotIn(bg, pixels[Qt.CheckState.Unchecked])
                    self.assertNotEqual(pixels[Qt.CheckState.Checked], pixels[Qt.CheckState.PartiallyChecked])

    def test_status_badge_keeps_plain_heading_and_distinct_marks(self):
        badge = StatusBadge("task_status_badge")
        self.layout.addWidget(badge)
        for style, theme, _ in self._themes():
            marks = set()
            for status in ("ready", "idle", "running", "warning", "waiting", "failed", "unknown"):
                with self.subTest(style=style, theme=theme, status=status):
                    badge.set_status(status, "Status")
                    self.app.processEvents()
                    self.assertEqual(badge.text(), "Status")
                    self.assertEqual(badge.property("status"), status)
                    colors = _colors(badge, QRect(0, 0, 18, badge.height()))
                    self.assertGreater(len(set(colors)), 2)
                    marks.add(tuple(colors))
            self.assertEqual(len(marks), 7)
            badge.set_status("custom", "Other")
            self.assertEqual(badge.contentsMargins().left(), 0)

    def test_radio_button_indicator_uses_accent_and_survives_theme_change(self):
        radio = QRadioButton("Option")
        self.layout.addWidget(radio)
        for style, theme, tokens in self._themes():
            with self.subTest(style=style, theme=theme):
                option = QStyleOptionButton()
                radio.initStyleOption(option)
                rect = radio.style().subElementRect(
                    QStyle.SubElement.SE_RadioButtonIndicator, option, radio,
                )
                radio.setChecked(False)
                self.app.processEvents()
                unchecked = _colors(radio, rect)
                radio.setChecked(True)
                self.app.processEvents()
                checked = _colors(radio, rect)
                accent = QColor(tokens["accent_primary"]).name()
                self.assertIn(accent, checked)
                self.assertNotIn(accent, unchecked)

    def test_qss_contains_batch1_focus_and_control_rules(self):
        qss = (_RESOURCES / "app_template.qss").read_text(encoding="utf-8")
        for snippet in (
            "QPushButton#header_log_btn:focus",
            "QPushButton#info_bar_action_btn:focus",
            "QPushButton#info_bar_close_btn:focus",
            'QPushButton[primary="true"]',
            "QMenu {",
            "QToolTip {",
            "QRadioButton::indicator:checked",
            "QTreeWidget,",
            "QSpinBox::up-arrow,",
            "QLabel#dialog_heading",
            "QLabel#mv_setup_error",
            'QLabel#export_writeback_notice_label[tone="danger"]',
            "QFrame#revision_proposal_result",
        ):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, qss)

    def test_qss_contains_batch2_fluent_controls_and_shell_rules(self):
        qss = (_RESOURCES / "app_template.qss").read_text(encoding="utf-8")
        for snippet in (
            "border-bottom: 2px solid ${accent_primary};",
            "border-top-left-radius: 8px;",
            "QFrame#sidebar_footer_divider",
            "QListWidget#shell_nav_footer",
            "QFrame#dialog_footer_divider",
            "close.svg",
        ):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, qss)
        self.assertNotIn("font-weight: 700;", qss)
        self.assertNotIn("QLabel {\n    color: ${fg_secondary};\n    font-weight: 500;", qss)
        self.assertNotIn("QComboBox:hover {\n    border-color: ${accent_primary_hover};", qss)
