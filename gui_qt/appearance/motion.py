"""Fluent page-entrance motion helpers with cross-platform reduced-motion support."""
from __future__ import annotations

import configparser
from contextlib import suppress
import os
from pathlib import Path
import plistlib
import sys

try:
    from PySide6.QtCore import (
        QEasingCurve,
        QObject,
        QPoint,
        QPointF,
        QRectF,
        QVariantAnimation,
        Qt,
    )
    from PySide6.QtGui import QColor, QPainter, QPalette
    from PySide6.QtWidgets import (
        QApplication,
        QGraphicsEffect,
        QStackedWidget,
        QTabWidget,
        QWidget,
    )
except ImportError:
    QEasingCurve = None  # type: ignore[assignment,misc]
    QObject = None  # type: ignore[assignment,misc]
    QPoint = None  # type: ignore[assignment,misc]
    QPointF = None  # type: ignore[assignment,misc]
    QRectF = None  # type: ignore[assignment,misc]
    QVariantAnimation = None  # type: ignore[assignment,misc]
    Qt = None  # type: ignore[assignment,misc]
    QColor = None  # type: ignore[assignment,misc]
    QPainter = None  # type: ignore[assignment,misc]
    QPalette = None  # type: ignore[assignment,misc]
    QApplication = None  # type: ignore[assignment,misc]
    QGraphicsEffect = None  # type: ignore[assignment,misc]
    QStackedWidget = None  # type: ignore[assignment,misc]
    QTabWidget = None  # type: ignore[assignment,misc]
    QWidget = None  # type: ignore[assignment,misc]


PAGE_ENTRANCE_DURATION_MS = 180
PAGE_ENTRANCE_SLIDE_PX = 12
PAGE_ENTRANCE_START_OPACITY = 0.0
SIDEBAR_TRANSITION_DURATION_MS = 180

_HEADLESS_PLATFORMS = frozenset({"offscreen", "minimal"})
_SPI_GETCLIENTAREAANIMATION = 0x1042


def _read_windows_client_area_animation() -> bool | None:
    """Return Windows SPI_GETCLIENTAREAANIMATION state, or None if unavailable."""
    try:
        import ctypes

        enabled = ctypes.c_int(1)
        if ctypes.windll.user32.SystemParametersInfoW(
            _SPI_GETCLIENTAREAANIMATION,
            0,
            ctypes.byref(enabled),
            0,
        ):
            return bool(enabled.value)
    except Exception:
        return None
    return None


def _read_macos_reduce_motion(plist_path: Path | None = None) -> bool | None:
    """Return macOS Reduce Motion preference from universalaccess plist."""
    path = (
        plist_path
        if plist_path is not None
        else Path.home() / "Library" / "Preferences" / "com.apple.universalaccess.plist"
    )
    try:
        raw = path.read_bytes()
        data = plistlib.loads(raw)
    except (OSError, plistlib.InvalidFileException, ValueError):
        return None
    if isinstance(data, dict) and "reduceMotion" in data:
        return bool(data["reduceMotion"])
    return None


def _parse_ini_value(path: Path, section: str, key: str) -> str | None:
    """Read a single key from an INI-style desktop settings file."""
    parser = configparser.ConfigParser(interpolation=None)
    try:
        read_files = parser.read(path, encoding="utf-8")
    except (OSError, UnicodeDecodeError, configparser.Error):
        return None
    if not read_files or not parser.has_option(section, key):
        return None
    return parser.get(section, key).strip()


def _read_linux_animations_disabled(config_home: Path | None = None) -> bool | None:
    """Return whether Linux desktop settings explicitly disable UI animations."""
    if config_home is not None:
        base = config_home
    else:
        xdg_home = os.environ.get("XDG_CONFIG_HOME", "").strip()
        base = Path(xdg_home) if xdg_home else Path.home() / ".config"

    for gtk_dir in ("gtk-4.0", "gtk-3.0"):
        val = _parse_ini_value(base / gtk_dir / "settings.ini", "Settings", "gtk-enable-animations")
        if val is not None:
            lowered = val.lower()
            if lowered in {"0", "false", "no", "off"}:
                return True
            if lowered in {"1", "true", "yes", "on"}:
                return False

    kde_val = _parse_ini_value(base / "kdeglobals", "KDE", "AnimationDurationFactor")
    if kde_val is not None:
        try:
            return float(kde_val) <= 0.0
        except ValueError:
            return None
    return None


def system_animations_enabled(
    *,
    platform_name: str | None = None,
    os_name: str | None = None,
    sys_platform: str | None = None,
) -> bool:
    """Return whether Fluent UI transitions should run under current OS and Qt settings."""
    eff_platform = platform_name
    qt_app = QApplication.instance() if QApplication is not None else None
    if eff_platform is None and qt_app is not None:
        with suppress(RuntimeError):
            eff_platform = QApplication.platformName()
    if eff_platform in _HEADLESS_PLATFORMS:
        return False

    if qt_app is not None and Qt is not None:
        with suppress(RuntimeError):
            if not QApplication.isEffectEnabled(Qt.UIEffect.UI_General):
                return False

    eff_os_name = os.name if os_name is None else os_name
    eff_sys_platform = sys.platform if sys_platform is None else sys_platform

    if eff_os_name == "nt" and eff_sys_platform.startswith("win"):
        win_enabled = _read_windows_client_area_animation()
        if win_enabled is not None:
            return win_enabled
    elif eff_sys_platform == "darwin":
        reduce_motion = _read_macos_reduce_motion()
        if reduce_motion is not None:
            return not reduce_motion
    elif eff_sys_platform.startswith("linux"):
        linux_disabled = _read_linux_animations_disabled()
        if linux_disabled is not None:
            return not linux_disabled

    return True


if QGraphicsEffect is not None:

    def _resolve_backdrop_color(target: QWidget) -> QColor:
        """Resolve an opaque surface backdrop from theme tokens or widget palette."""
        try:
            from .theme import current_theme_tokens, qcolor_from_token

            tokens = current_theme_tokens(target)
            color = qcolor_from_token(tokens.get("bg_surface", ""))
            if color.isValid():
                return color
        except Exception:
            pass
        return target.palette().color(QPalette.ColorRole.Window)


    class PageEntranceEffect(QGraphicsEffect):
        """Transient opacity + upward-slide effect detached immediately after entrance."""

        def __init__(
            self,
            parent: QObject | None = None,
            *,
            start_opacity: float = PAGE_ENTRANCE_START_OPACITY,
            slide_px: float = PAGE_ENTRANCE_SLIDE_PX,
            backdrop_color: QColor | None = None,
        ) -> None:
            super().__init__(parent)
            self._start_opacity = max(0.0, min(1.0, float(start_opacity)))
            self._slide_px = max(0.0, float(slide_px))
            self._backdrop_color = backdrop_color
            self._progress = 0.0

        @property
        def progress(self) -> float:
            return self._progress

        @property
        def opacity(self) -> float:
            return self._start_opacity + (1.0 - self._start_opacity) * self._progress

        @property
        def y_offset(self) -> float:
            return (1.0 - self._progress) * self._slide_px

        def set_progress(self, progress: float) -> None:
            """Advance normalized transition progress in [0.0, 1.0] and repaint."""
            clamped = max(0.0, min(1.0, float(progress)))
            if clamped == self._progress:
                return
            self._progress = clamped
            self.update()

        def draw(self, painter: QPainter) -> None:  # noqa: N802
            if self._progress >= 1.0:
                self.drawSource(painter)
                return
            offset = QPoint()
            pixmap = self.sourcePixmap(
                Qt.CoordinateSystem.LogicalCoordinates,
                offset,
                QGraphicsEffect.PixmapPadMode.NoPad,
            )
            if pixmap.isNull():
                return
            dpr = pixmap.devicePixelRatio() or 1.0
            clip_rect = QRectF(
                float(offset.x()),
                float(offset.y()),
                pixmap.width() / dpr,
                pixmap.height() / dpr,
            )
            painter.save()
            painter.setClipRect(clip_rect)
            if self._backdrop_color is not None and self._backdrop_color.isValid():
                painter.fillRect(clip_rect, self._backdrop_color)
            painter.setOpacity(self.opacity)
            painter.drawPixmap(QPointF(offset.x(), offset.y() + self.y_offset), pixmap)
            painter.restore()


    class PageTransitionController(QObject):
        """Coordinate non-overlapping Fluent fade-and-rise transitions for switched pages."""

        def __init__(
            self,
            parent: QObject | None = None,
            *,
            duration_ms: int = PAGE_ENTRANCE_DURATION_MS,
            slide_px: float = PAGE_ENTRANCE_SLIDE_PX,
            start_opacity: float = PAGE_ENTRANCE_START_OPACITY,
        ) -> None:
            super().__init__(parent)
            self._duration_ms = max(0, int(duration_ms))
            self._slide_px = max(0.0, float(slide_px))
            self._start_opacity = max(0.0, min(1.0, float(start_opacity)))
            self._anim: QVariantAnimation | None = None
            self._target: QWidget | None = None
            self._effect: PageEntranceEffect | None = None

        @property
        def duration_ms(self) -> int:
            return self._duration_ms

        @duration_ms.setter
        def duration_ms(self, value: int) -> None:
            self._duration_ms = max(0, int(value))

        @property
        def slide_px(self) -> float:
            return self._slide_px

        @property
        def is_running(self) -> bool:
            return self._anim is not None

        @property
        def active_target(self) -> QWidget | None:
            return self._target

        @property
        def active_effect(self) -> PageEntranceEffect | None:
            return self._effect

        @property
        def active_animation(self) -> QVariantAnimation | None:
            return self._anim

        def should_animate(self, host: QWidget | None = None) -> bool:
            """Return whether an entrance transition should run for this host."""
            if self._duration_ms <= 0:
                return False
            if host is not None:
                with suppress(RuntimeError):
                    if not host.isVisible():
                        return False
            return system_animations_enabled()

        def play(
            self,
            target: QWidget | None,
            *,
            host: QWidget | None = None,
            animate: bool | None = None,
            backdrop_color: QColor | None = None,
        ) -> bool:
            """Start a fade+slide entrance on target after settling any prior transition."""
            self.finish()
            if target is None or self._duration_ms <= 0:
                return False
            use_animation = self.should_animate(host) if animate is None else bool(animate)
            if not use_animation:
                return False

            try:
                existing = target.graphicsEffect()
            except RuntimeError:
                return False
            if existing is not None and not isinstance(existing, PageEntranceEffect):
                return False

            resolved_backdrop = (
                backdrop_color
                if backdrop_color is not None
                else _resolve_backdrop_color(target)
            )
            effect = PageEntranceEffect(
                target,
                start_opacity=self._start_opacity,
                slide_px=self._slide_px,
                backdrop_color=resolved_backdrop,
            )
            try:
                target.setGraphicsEffect(effect)
            except RuntimeError:
                return False

            anim = QVariantAnimation(self)
            anim.setDuration(self._duration_ms)
            anim.setStartValue(0.0)
            anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.valueChanged.connect(lambda value, eff=effect: self._on_value(eff, value))
            anim.finished.connect(lambda a=anim: self._on_finished(a))
            with suppress(RuntimeError, TypeError):
                target.destroyed.connect(self._on_target_destroyed)

            self._target = target
            self._effect = effect
            self._anim = anim
            anim.start()
            return True

        def finish(self) -> None:
            """Immediately finish any running entrance and detach its effect."""
            self._clear_transition(stop_anim=True)

        def stop(self) -> None:
            """Stop any running entrance cleanly (e.g. during window teardown)."""
            self._clear_transition(stop_anim=True)

        def _on_value(self, effect: PageEntranceEffect, value: object) -> None:
            if self._effect is not effect:
                return
            with suppress(RuntimeError):
                effect.set_progress(float(value))

        def _on_finished(self, anim: QVariantAnimation) -> None:
            if self._anim is not anim:
                return
            self._clear_transition(stop_anim=False)

        def _on_target_destroyed(self, _obj: object = None) -> None:
            self._target = None
            self._effect = None
            anim = self._anim
            self._anim = None
            if anim is not None:
                with suppress(RuntimeError):
                    anim.stop()

        def _clear_transition(self, *, stop_anim: bool) -> None:
            anim = self._anim
            target = self._target
            effect = self._effect
            self._anim = None
            self._target = None
            self._effect = None

            if stop_anim and anim is not None:
                with suppress(RuntimeError):
                    anim.stop()

            if target is not None:
                with suppress(RuntimeError, TypeError):
                    target.destroyed.disconnect(self._on_target_destroyed)
                with suppress(RuntimeError):
                    if effect is not None and target.graphicsEffect() is effect:
                        target.setGraphicsEffect(None)
                    target.update()


    def _attach_indexed_transition(
        container: QTabWidget | QStackedWidget,
        *,
        host: QWidget | None = None,
        controller: PageTransitionController | None = None,
    ) -> PageTransitionController:
        """Attach a PageTransitionController to a QTabWidget or QStackedWidget."""
        resolved_host = host if host is not None else container
        ctrl = controller if controller is not None else PageTransitionController(resolved_host)

        def _on_changed(index: int) -> None:
            page = container.widget(index)
            if page is not None:
                ctrl.play(page, host=resolved_host)

        container.currentChanged.connect(_on_changed)
        finished_signal = getattr(resolved_host, "finished", None)
        if finished_signal is not None:
            with suppress(RuntimeError, TypeError, AttributeError):
                finished_signal.connect(ctrl.stop)
        return ctrl


    def attach_tab_transition(
        tab_widget: QTabWidget,
        *,
        host: QWidget | None = None,
        controller: PageTransitionController | None = None,
    ) -> PageTransitionController:
        """Play Fluent entrance transitions when switching tabs in *tab_widget*."""
        return _attach_indexed_transition(tab_widget, host=host, controller=controller)


    def attach_stack_transition(
        stack: QStackedWidget,
        *,
        host: QWidget | None = None,
        controller: PageTransitionController | None = None,
    ) -> PageTransitionController:
        """Play Fluent entrance transitions when switching pages in *stack*."""
        return _attach_indexed_transition(stack, host=host, controller=controller)

else:

    class PageEntranceEffect:  # type: ignore[no-redef]
        """Unavailable placeholder when PySide6 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("PySide6 is required for PageEntranceEffect")


    class PageTransitionController:  # type: ignore[no-redef]
        """Unavailable placeholder when PySide6 is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("PySide6 is required for PageTransitionController")


    def attach_tab_transition(  # type: ignore[no-redef]
        *args: object, **kwargs: object
    ) -> PageTransitionController:
        """Unavailable placeholder when PySide6 is not installed."""
        raise RuntimeError("PySide6 is required for attach_tab_transition")


    def attach_stack_transition(  # type: ignore[no-redef]
        *args: object, **kwargs: object
    ) -> PageTransitionController:
        """Unavailable placeholder when PySide6 is not installed."""
        raise RuntimeError("PySide6 is required for attach_stack_transition")
