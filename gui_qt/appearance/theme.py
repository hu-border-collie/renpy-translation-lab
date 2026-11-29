"""Qt integration for applying GUI theme stylesheets."""
from __future__ import annotations

from pathlib import Path
import re

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QWidget

from gui_qt.appearance.font_helpers import GuiFontFamilies, build_font_stylesheet, load_gui_fonts
from gui_qt.appearance.theme_helpers import (
    DEFAULT_THEME_PREFERENCE,
    THEME_DARK,
    THEME_LIGHT,
    THEME_SYSTEM,
    clear_stylesheet_cache,
    load_theme_stylesheet,
    normalize_theme_preference,
    resolve_effective_theme,
)
from gui_qt.appearance.theme_tokens import tokens_for_theme

_FONT_CACHE: dict[str, GuiFontFamilies] = {}
_CURRENT_EFFECTIVE_THEME: str | None = None
_SYNCING_COLOR_SCHEME: bool = False
_REQUESTED_COLOR_SCHEME_OVERRIDE: Qt.ColorScheme | None = None
_RGB_FUNC_RE = re.compile(
    r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)$"
)


def is_syncing_color_scheme() -> bool:
    """Return True while ``apply_theme`` is updating Qt's color scheme."""
    return _SYNCING_COLOR_SCHEME


def _set_app_color_scheme(app: QApplication, scheme: Qt.ColorScheme) -> None:
    """Sync the application color scheme for native titlebar without re-entry."""
    global _SYNCING_COLOR_SCHEME, _REQUESTED_COLOR_SCHEME_OVERRIDE
    hints = app.styleHints()
    if hints is None or not hasattr(hints, "setColorScheme"):
        return
    if _REQUESTED_COLOR_SCHEME_OVERRIDE == scheme:
        return
    _SYNCING_COLOR_SCHEME = True
    try:
        hints.setColorScheme(scheme)
        _REQUESTED_COLOR_SCHEME_OVERRIDE = scheme
    finally:
        _SYNCING_COLOR_SCHEME = False


def clear_theme_caches() -> None:
    """Reset module-level caches; primarily intended for test isolation."""
    global _CURRENT_EFFECTIVE_THEME, _REQUESTED_COLOR_SCHEME_OVERRIDE
    clear_stylesheet_cache()
    _FONT_CACHE.clear()
    _CURRENT_EFFECTIVE_THEME = None
    app = QApplication.instance()
    if isinstance(app, QApplication):
        _set_app_color_scheme(app, Qt.ColorScheme.Unknown)
    _REQUESTED_COLOR_SCHEME_OVERRIDE = None


def system_prefers_dark(app: QApplication) -> bool | None:
    scheme = app.styleHints().colorScheme()
    if scheme == Qt.ColorScheme.Dark:
        return True
    if scheme == Qt.ColorScheme.Light:
        return False
    return None


def cached_gui_fonts(resources_dir: Path) -> GuiFontFamilies:
    cache_key = str(resources_dir.resolve())
    cached = _FONT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    fonts = load_gui_fonts(resources_dir)
    _FONT_CACHE[cache_key] = fonts
    return fonts


def current_effective_theme(widget: QWidget | None = None) -> str:
    """Return the active effective theme name (``'light'`` or ``'dark'``)."""
    current = widget
    while current is not None:
        is_dark = getattr(current, "_effective_theme_is_dark", None)
        if callable(is_dark):
            return THEME_DARK if is_dark() else THEME_LIGHT
        preference = getattr(current, "_theme_preference", None)
        if preference is not None:
            qt_app = getattr(current, "_qt_app", None)
            if qt_app is None:
                app_inst = QApplication.instance()
                qt_app = app_inst if isinstance(app_inst, QApplication) else None
            system_is_dark = system_prefers_dark(qt_app) if qt_app is not None else None
            return resolve_effective_theme(preference, system_is_dark=system_is_dark)
        current = current.parentWidget()

    if _CURRENT_EFFECTIVE_THEME is not None:
        return _CURRENT_EFFECTIVE_THEME

    app = QApplication.instance()
    if isinstance(app, QApplication):
        return resolve_effective_theme(
            DEFAULT_THEME_PREFERENCE,
            system_is_dark=system_prefers_dark(app),
        )
    return THEME_LIGHT


def current_theme_tokens(
    widget: QWidget | None = None,
    *,
    effective_theme: str | None = None,
) -> dict[str, str]:
    """Return the token dict for *effective_theme* or *widget*'s active theme."""
    resolved = effective_theme or current_effective_theme(widget)
    return tokens_for_theme(resolved)


def qcolor_from_token(value: str) -> QColor:
    """Parse a hex or ``rgb(...)`` / ``rgba(...)`` token string into a ``QColor``."""
    cleaned = str(value or "").strip()
    match = _RGB_FUNC_RE.fullmatch(cleaned)
    if match is not None:
        red = max(0, min(255, int(match.group(1))))
        green = max(0, min(255, int(match.group(2))))
        blue = max(0, min(255, int(match.group(3))))
        alpha_raw = match.group(4)
        if alpha_raw is None:
            return QColor(red, green, blue)
        alpha_float = max(0.0, min(1.0, float(alpha_raw)))
        return QColor(red, green, blue, round(alpha_float * 255))
    return QColor(cleaned)


def apply_theme(app: QApplication, resources_dir: Path, preference: str) -> str:
    global _CURRENT_EFFECTIVE_THEME
    normalized = normalize_theme_preference(preference)
    if normalized == THEME_SYSTEM:
        _set_app_color_scheme(app, Qt.ColorScheme.Unknown)
        effective = resolve_effective_theme(
            normalized,
            system_is_dark=system_prefers_dark(app),
        )
    elif normalized == THEME_DARK:
        _set_app_color_scheme(app, Qt.ColorScheme.Dark)
        effective = THEME_DARK
    else:
        _set_app_color_scheme(app, Qt.ColorScheme.Light)
        effective = THEME_LIGHT
    _CURRENT_EFFECTIVE_THEME = effective
    stylesheet = load_theme_stylesheet(resources_dir, effective)
    font_stylesheet = build_font_stylesheet(cached_gui_fonts(resources_dir))
    if font_stylesheet:
        stylesheet = f"{font_stylesheet}\n{stylesheet}"
    if stylesheet:
        app.setStyleSheet(stylesheet)
    else:
        app.setStyleSheet("")
    return effective