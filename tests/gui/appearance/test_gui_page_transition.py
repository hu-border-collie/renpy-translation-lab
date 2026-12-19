"""Contracts for Fluent page-entrance motion and cross-platform reduced motion."""
from __future__ import annotations

from pathlib import Path
import plistlib
import tempfile
import unittest
from unittest.mock import patch

from gui_qt.appearance import motion as motion_mod

try:
    from PySide6.QtCore import QCoreApplication, QEvent, QVariantAnimation
    from PySide6.QtWidgets import (
        QApplication,
        QDialog,
        QGraphicsOpacityEffect,
        QLabel,
        QStackedWidget,
        QTabWidget,
        QWidget,
    )
except ImportError as exc:
    QCoreApplication = None  # type: ignore[assignment,misc]
    QEvent = None  # type: ignore[assignment,misc]
    QVariantAnimation = None  # type: ignore[assignment,misc]
    QApplication = None  # type: ignore[assignment,misc]
    QDialog = None  # type: ignore[assignment,misc]
    QGraphicsOpacityEffect = None  # type: ignore[assignment,misc]
    QLabel = None  # type: ignore[assignment,misc]
    QStackedWidget = None  # type: ignore[assignment,misc]
    QTabWidget = None  # type: ignore[assignment,misc]
    QWidget = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support


class SystemAnimationsEnabledTests(unittest.TestCase):
    def test_headless_platforms_disable_animations(self) -> None:
        self.assertFalse(motion_mod.system_animations_enabled(platform_name="offscreen"))
        self.assertFalse(motion_mod.system_animations_enabled(platform_name="minimal"))

    def test_windows_spi_client_area_animation_controls_state(self) -> None:
        with (
            patch.object(motion_mod, "QApplication", None),
            patch.object(motion_mod, "_read_windows_client_area_animation", return_value=False),
        ):
            self.assertFalse(
                motion_mod.system_animations_enabled(
                    platform_name="windows",
                    os_name="nt",
                    sys_platform="win32",
                )
            )
        with (
            patch.object(motion_mod, "QApplication", None),
            patch.object(motion_mod, "_read_windows_client_area_animation", return_value=True),
        ):
            self.assertTrue(
                motion_mod.system_animations_enabled(
                    platform_name="windows",
                    os_name="nt",
                    sys_platform="win32",
                )
            )

    def test_macos_reduce_motion_plist_controls_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plist_path = Path(tmpdir) / "com.apple.universalaccess.plist"
            plist_path.write_bytes(plistlib.dumps({"reduceMotion": True}))
            self.assertTrue(motion_mod._read_macos_reduce_motion(plist_path))
            with (
                patch.object(motion_mod, "QApplication", None),
                patch.object(motion_mod, "_read_macos_reduce_motion", return_value=True),
            ):
                self.assertFalse(
                    motion_mod.system_animations_enabled(
                        platform_name="cocoa",
                        os_name="posix",
                        sys_platform="darwin",
                    )
                )

            plist_path.write_bytes(plistlib.dumps({"reduceMotion": False}))
            self.assertFalse(motion_mod._read_macos_reduce_motion(plist_path))
            with (
                patch.object(motion_mod, "QApplication", None),
                patch.object(motion_mod, "_read_macos_reduce_motion", return_value=False),
            ):
                self.assertTrue(
                    motion_mod.system_animations_enabled(
                        platform_name="cocoa",
                        os_name="posix",
                        sys_platform="darwin",
                    )
                )

    def test_linux_gtk_and_kde_settings_disable_animations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Path(tmpdir)
            gtk4 = cfg / "gtk-4.0" / "settings.ini"
            gtk4.parent.mkdir(parents=True)
            gtk4.write_text("[Settings]\ngtk-enable-animations = false\n", encoding="utf-8")
            self.assertTrue(motion_mod._read_linux_animations_disabled(cfg))
            with (
                patch.object(motion_mod, "QApplication", None),
                patch.object(motion_mod, "_read_linux_animations_disabled", return_value=True),
            ):
                self.assertFalse(
                    motion_mod.system_animations_enabled(
                        platform_name="xcb",
                        os_name="posix",
                        sys_platform="linux",
                    )
                )

            gtk4.unlink()
            kdeglobals = cfg / "kdeglobals"
            kdeglobals.write_text("[KDE]\nAnimationDurationFactor=0\n", encoding="utf-8")
            self.assertTrue(motion_mod._read_linux_animations_disabled(cfg))

            kdeglobals.write_text("[KDE]\nAnimationDurationFactor=1\n", encoding="utf-8")
            self.assertFalse(motion_mod._read_linux_animations_disabled(cfg))


class SettingsSurfaceSelectorTests(unittest.TestCase):
    def test_all_settings_pages_have_qss_scroll_surface_selectors(self) -> None:
        from gui_qt.settings.registry import SETTINGS_PAGE_SPEC_OBJECTS

        qss_path = (
            Path(__file__).resolve().parents[3]
            / "gui_qt"
            / "resources"
            / "app_template.qss"
        )
        qss_text = qss_path.read_text(encoding="utf-8")
        for spec in SETTINGS_PAGE_SPEC_OBJECTS:
            for suffix in (
                f"QScrollArea#settings_{spec.key}_scroll",
                f"QWidget#settings_{spec.key}_viewport",
                f"QWidget#settings_{spec.key}_content",
            ):
                with self.subTest(page=spec.key, selector=suffix):
                    self.assertIn(suffix, qss_text)


@gui_test_support.skip_unless_gui(QApplication is None, IMPORT_ERROR)
class PageTransitionControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_play_interpolates_effect_and_detaches_on_finish(self) -> None:
        host = QWidget()
        target = QLabel("Fluent Page Content", host)
        target.resize(240, 48)
        host.resize(260, 80)

        controller = motion_mod.PageTransitionController(host)
        started = controller.play(target, host=host, animate=True)
        self.assertTrue(started)
        self.assertTrue(controller.is_running)

        effect = controller.active_effect
        anim = controller.active_animation
        self.assertIsInstance(effect, motion_mod.PageEntranceEffect)
        self.assertIsInstance(anim, QVariantAnimation)
        assert effect is not None and anim is not None
        self.assertIs(target.graphicsEffect(), effect)
        self.assertEqual(anim.duration(), motion_mod.PAGE_ENTRANCE_DURATION_MS)

        anim.setCurrentTime(anim.duration() // 2)
        self._app.processEvents()
        self.assertGreater(effect.progress, 0.0)
        self.assertLess(effect.progress, 1.0)
        self.assertGreater(effect.opacity, 0.0)
        self.assertLess(effect.opacity, 1.0)
        self.assertGreater(effect.y_offset, 0.0)
        self.assertLess(effect.y_offset, float(motion_mod.PAGE_ENTRANCE_SLIDE_PX))

        grabbed = target.grab()
        self.assertFalse(grabbed.isNull())

        controller.finish()
        self.assertFalse(controller.is_running)
        self.assertIsNone(target.graphicsEffect())

        host.deleteLater()
        self._app.processEvents()

    def test_rapid_switch_detaches_previous_effect_and_preserves_custom_effect(self) -> None:
        host = QWidget()
        first = QWidget(host)
        second = QWidget(host)
        custom = QWidget(host)
        custom_effect = QGraphicsOpacityEffect(custom)
        custom.setGraphicsEffect(custom_effect)

        controller = motion_mod.PageTransitionController(host)
        self.assertTrue(controller.play(first, host=host, animate=True))
        self.assertIsNotNone(first.graphicsEffect())

        # Switching before completion settles the first target cleanly.
        self.assertTrue(controller.play(second, host=host, animate=True))
        self.assertIsNone(first.graphicsEffect())
        self.assertIs(controller.active_target, second)
        self.assertIsNotNone(second.graphicsEffect())

        # Existing non-entrance QGraphicsEffect must never be overwritten.
        self.assertFalse(controller.play(custom, host=host, animate=True))
        self.assertIs(custom.graphicsEffect(), custom_effect)
        self.assertIsNone(second.graphicsEffect())

        host.deleteLater()
        self._app.processEvents()

    def test_should_animate_respects_reduced_motion_and_hidden_host(self) -> None:
        host = QWidget()
        target = QWidget(host)
        controller = motion_mod.PageTransitionController(host)

        with patch.object(motion_mod, "system_animations_enabled", return_value=True):
            # Hidden host must not animate even when system animations are enabled.
            self.assertFalse(controller.should_animate(host))
            self.assertFalse(controller.play(target, host=host))
            self.assertIsNone(target.graphicsEffect())

            host.show()
            self._app.processEvents()
            self.assertTrue(controller.should_animate(host))

        with patch.object(motion_mod, "system_animations_enabled", return_value=False):
            self.assertFalse(controller.should_animate(host))
            self.assertFalse(controller.play(target, host=host))
            self.assertIsNone(target.graphicsEffect())

        host.close()
        host.deleteLater()
        self._app.processEvents()

    def test_target_destruction_mid_flight_stops_cleanly(self) -> None:
        host = QWidget()
        target = QWidget(host)
        controller = motion_mod.PageTransitionController(host)

        self.assertTrue(controller.play(target, host=host, animate=True))
        target.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self._app.processEvents()

        self.assertFalse(controller.is_running)
        self.assertIsNone(controller.active_target)
        # Calling finish/stop afterward must not touch the deleted C++ widget.
        controller.finish()
        controller.stop()

        host.deleteLater()
        self._app.processEvents()

    def test_attach_tab_transition_animates_visible_host_and_stops_on_dialog_finish(
        self,
    ) -> None:
        dialog = QDialog()
        tabs = QTabWidget(dialog)
        first = QLabel("Tab 1", tabs)
        second = QLabel("Tab 2", tabs)
        tabs.addTab(first, "One")
        tabs.addTab(second, "Two")
        controller = motion_mod.attach_tab_transition(tabs, host=dialog)

        with patch.object(motion_mod, "system_animations_enabled", return_value=True):
            # Hidden dialog skips animation.
            tabs.setCurrentIndex(1)
            self.assertFalse(controller.is_running)
            self.assertIsNone(second.graphicsEffect())

            dialog.show()
            self._app.processEvents()

            tabs.setCurrentIndex(0)
            self.assertTrue(controller.is_running)
            self.assertIs(controller.active_target, first)
            self.assertIsInstance(first.graphicsEffect(), motion_mod.PageEntranceEffect)

            # Rapid switch settles the first page before starting the next.
            tabs.setCurrentIndex(1)
            self.assertIsNone(first.graphicsEffect())
            self.assertIs(controller.active_target, second)
            self.assertIsInstance(second.graphicsEffect(), motion_mod.PageEntranceEffect)

        with patch.object(motion_mod, "system_animations_enabled", return_value=False):
            controller.finish()
            tabs.setCurrentIndex(0)
            self.assertFalse(controller.is_running)
            self.assertIsNone(first.graphicsEffect())

        with patch.object(motion_mod, "system_animations_enabled", return_value=True):
            tabs.setCurrentIndex(1)
            self.assertTrue(controller.is_running)
            dialog.accept()
            self._app.processEvents()
            self.assertFalse(controller.is_running)
            self.assertIsNone(second.graphicsEffect())

        dialog.deleteLater()
        self._app.processEvents()

    def test_attach_stack_transition_animates_switched_pages_and_cleans_up(
        self,
    ) -> None:
        dialog = QDialog()
        stack = QStackedWidget(dialog)
        first = QLabel("Page 1", stack)
        second = QLabel("Page 2", stack)
        stack.addWidget(first)
        stack.addWidget(second)
        controller = motion_mod.attach_stack_transition(stack, host=dialog)

        dialog.show()
        self._app.processEvents()

        with patch.object(motion_mod, "system_animations_enabled", return_value=True):
            stack.setCurrentIndex(1)
            self.assertTrue(controller.is_running)
            self.assertIs(controller.active_target, second)
            self.assertIsInstance(second.graphicsEffect(), motion_mod.PageEntranceEffect)

            stack.setCurrentIndex(0)
            self.assertIsNone(second.graphicsEffect())
            self.assertIs(controller.active_target, first)
            self.assertIsInstance(first.graphicsEffect(), motion_mod.PageEntranceEffect)

            dialog.reject()
            self._app.processEvents()
            self.assertFalse(controller.is_running)
            self.assertIsNone(first.graphicsEffect())

        dialog.deleteLater()
        self._app.processEvents()

    def test_resolve_backdrop_color_uses_active_theme_bg_surface(self) -> None:
        from gui_qt.appearance.theme_tokens import DARK_TOKENS, LIGHT_TOKENS

        host = QWidget()
        host._theme_preference = "light"  # type: ignore[attr-defined]
        self.assertEqual(
            motion_mod._resolve_backdrop_color(host).name().upper(),
            LIGHT_TOKENS["bg_surface"].upper(),
        )
        host._theme_preference = "dark"  # type: ignore[attr-defined]
        self.assertEqual(
            motion_mod._resolve_backdrop_color(host).name().upper(),
            DARK_TOKENS["bg_surface"].upper(),
        )
        host.deleteLater()
        self._app.processEvents()


if __name__ == "__main__":
    unittest.main()
