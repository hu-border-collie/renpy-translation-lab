"""Regression tests for the interactive WinUI 3 BreadcrumbBar."""
from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton

    from gui_qt.widgets.breadcrumb_bar import BreadcrumbBar
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class BreadcrumbBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_clickable_parent_emits_route_and_preserves_current_label(self) -> None:
        bar = BreadcrumbBar()
        current_ref = bar.current_label
        clicked: list[str] = []
        bar.item_clicked.connect(clicked.append)

        bar.set_items([("系统", None), ("设置", "settings"), ("外观", None)])
        self.assertIs(bar.current_label, current_ref)
        self.assertEqual(bar.current_label.text(), "外观")
        self.assertEqual(bar.current_label.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertEqual(bar.text(), "系统 / 设置 / 外观")
        self.assertEqual(bar.accessibleName(), "当前位置：系统 / 设置 / 外观")

        buttons = bar.findChildren(QPushButton, "breadcrumb_item_btn")
        self.assertEqual(len(buttons), 1)
        self.assertEqual(buttons[0].text(), "设置")
        buttons[0].click()
        self.assertEqual(clicked, ["settings"])

        chevrons = bar.findChildren(QLabel, "breadcrumb_chevron")
        self.assertEqual(len(chevrons), 2)
        bar.deleteLater()

    def test_replacing_items_keeps_persistent_current_label_alive(self) -> None:
        bar = BreadcrumbBar()
        current_ref = bar.current_label
        bar.set_items([("工作流", None), ("项目与环境", None)])
        bar.set_items([("工作流", "project_prepare"), ("翻译", None)])
        self.assertIs(bar.current_label, current_ref)
        self.assertEqual(current_ref.text(), "翻译")
        bar.deleteLater()


if __name__ == "__main__":
    unittest.main()
