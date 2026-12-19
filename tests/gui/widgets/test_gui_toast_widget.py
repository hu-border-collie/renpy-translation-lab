import unittest
from unittest import mock

try:
    from PySide6.QtWidgets import QApplication, QGraphicsDropShadowEffect, QWidget

    from gui_qt.appearance.theme_helpers import THEME_DARK, THEME_LIGHT
    from gui_qt.appearance.theme_tokens import DARK_TOKENS, LIGHT_TOKENS
    from gui_qt.widgets.toast_widget import ToastNotification, ToastStyle
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    QGraphicsDropShadowEffect = None  # type: ignore[assignment,misc]
    QWidget = None  # type: ignore[assignment,misc]
    ToastNotification = None  # type: ignore[assignment]
    ToastStyle = None  # type: ignore[assignment]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(ToastNotification is None, f"GUI dependencies are unavailable: {IMPORT_ERROR}")
class ToastWidgetTests(unittest.TestCase):
    def test_normalize_message_strips_leading_status_glyphs(self):
        self.assertEqual(
            ToastNotification._normalize_message("✓ 设置已成功保存"),
            "设置已成功保存",
        )
        self.assertEqual(
            ToastNotification._normalize_message("✔设置已成功保存"),
            "设置已成功保存",
        )
        self.assertEqual(
            ToastNotification._normalize_message("⚠ 需要注意"),
            "需要注意",
        )
        self.assertEqual(
            ToastNotification._normalize_message("⚠️ 需要注意"),
            "需要注意",
        )
        self.assertEqual(
            ToastNotification._normalize_message("✘ 失败"),
            "失败",
        )
        self.assertEqual(
            ToastNotification._normalize_message("设置已成功保存"),
            "设置已成功保存",
        )
        self.assertEqual(
            ToastNotification._normalize_message("XML 解析完成"),
            "XML 解析完成",
        )
        # Ordinary punctuation / math prefixes must not be treated as status icons.
        self.assertEqual(
            ToastNotification._normalize_message("!important notice"),
            "!important notice",
        )
        self.assertEqual(
            ToastNotification._normalize_message("× 3 retries"),
            "× 3 retries",
        )
        # Glyph-only input strips to empty (widget still shows the style icon).
        self.assertEqual(
            ToastNotification._normalize_message("✓"),
            "",
        )
        self.assertEqual(
            ToastNotification._normalize_message("✔  "),
            "",
        )

    def test_icon_text_defined_for_all_styles(self):
        from gui_qt.widgets import toast_widget as mod

        for style in ToastStyle:
            self.assertIn(style, mod._ICON_TEXT)
            self.assertTrue(mod._ICON_TEXT[style])

    def test_fluent_flyout_card_uses_drop_shadow_border_and_theme_tokens(self):
        app = QApplication.instance() or QApplication([])
        parent = QWidget()
        parent.resize(480, 320)
        parent._theme_preference = THEME_LIGHT  # type: ignore[attr-defined]
        toast = ToastNotification.show_toast(
            parent,
            "✓ 保存完成",
            ToastStyle.WARNING,
            duration_ms=50,
        )
        try:
            self.assertIsInstance(
                toast._card.graphicsEffect(),
                QGraphicsDropShadowEffect,
            )
            self.assertEqual(toast._card.objectName(), "toast_card")
            self.assertEqual(
                toast._bg_color.name(),
                LIGHT_TOKENS["toast_surface_bg"].lower(),
            )
            self.assertEqual(
                toast._border_color.name(),
                LIGHT_TOKENS["toast_border"].lower(),
            )
            self.assertEqual(
                toast._icon_color.name(),
                LIGHT_TOKENS["toast_warning_bg"].lower(),
            )
            self.assertEqual(toast._icon_label.property("toastStyle"), "warning")
            self.assertEqual(toast._msg_label.text(), "保存完成")

            parent._theme_preference = THEME_DARK  # type: ignore[attr-defined]
            toast.refresh_theme()
            self.assertEqual(
                toast._bg_color.name(),
                DARK_TOKENS["toast_surface_bg"].lower(),
            )
            self.assertEqual(
                toast._border_color.name(),
                DARK_TOKENS["toast_border"].lower(),
            )
            app.processEvents()
        finally:
            toast.close()
            parent.deleteLater()
            app.processEvents()

    def test_reduced_motion_skips_slide_and_fade_animations(self):
        app = QApplication.instance() or QApplication([])
        parent = QWidget()
        parent.resize(480, 320)
        with mock.patch(
            "gui_qt.widgets.toast_widget.system_animations_enabled",
            return_value=False,
        ):
            toast = ToastNotification.show_toast(
                parent,
                "保存完成",
                ToastStyle.SUCCESS,
                duration_ms=500,
            )
            try:
                self.assertIsNone(toast._slide_anim)
                self.assertEqual(toast.pos(), toast._position_at_bottom_center())
                toast._start_fade_out()
                self.assertIsNone(toast._fade_anim)
                self.assertFalse(toast.isVisible())
            finally:
                toast.close()
                parent.deleteLater()
                app.processEvents()

    def test_closing_a_toast_during_entrance_keeps_the_new_stack_position(self):
        app = QApplication.instance() or QApplication([])
        parent = QWidget()
        parent.resize(480, 320)
        with mock.patch("gui_qt.widgets.toast_widget.system_animations_enabled", return_value=True):
            first = ToastNotification.show_toast(parent, "first")
            second = ToastNotification.show_toast(parent, "second")
            try:
                first.close()
                self.assertEqual(second._slide_anim.state(), second._slide_anim.State.Stopped)
                self.assertEqual(second.pos(), second._position_at_bottom_center())
            finally:
                second.close()
                parent.deleteLater()
                app.processEvents()

    def test_concurrent_toasts_stack_and_support_hover_pause_and_click_dismiss(self):
        app = QApplication.instance() or QApplication([])
        parent = QWidget()
        parent.resize(480, 320)
        with mock.patch(
            "gui_qt.widgets.toast_widget.system_animations_enabled",
            return_value=False,
        ):
            first = ToastNotification.show_toast(parent, "第一条", ToastStyle.SUCCESS, duration_ms=5000)
            second = ToastNotification.show_toast(parent, "第二条", ToastStyle.WARNING, duration_ms=5000)
            try:
                self.assertLess(second.y(), first.y())
                self.assertTrue(first._dismiss_timer.isActive())
                from PySide6.QtCore import QEvent, QPointF, Qt
                from PySide6.QtGui import QEnterEvent, QMouseEvent

                first.enterEvent(QEnterEvent(QPointF(10, 10), QPointF(10, 10), QPointF(10, 10)))
                self.assertFalse(first._dismiss_timer.isActive())
                first.leaveEvent(QEvent(QEvent.Type.Leave))
                self.assertTrue(first._dismiss_timer.isActive())

                click = QMouseEvent(
                    QEvent.Type.MouseButtonPress,
                    QPointF(10, 10),
                    QPointF(10, 10),
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                )
                first.mousePressEvent(click)
                self.assertFalse(first.isVisible())
            finally:
                first.close()
                second.close()
                parent.deleteLater()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
