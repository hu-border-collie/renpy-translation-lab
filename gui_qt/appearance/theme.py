"""Qt integration for applying GUI theme stylesheets."""
from __future__ import annotations

from pathlib import Path
import re

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from gui_qt.appearance.font_helpers import GuiFontFamilies, build_font_stylesheet, load_gui_fonts
from gui_qt.appearance.high_contrast import is_windows_high_contrast
from gui_qt.appearance.theme_helpers import (
    ACCENT_SYSTEM,
    DEFAULT_ACCENT_PREFERENCE,
    DEFAULT_THEME_PREFERENCE,
    THEME_DARK,
    THEME_LIGHT,
    THEME_SYSTEM,
    clear_stylesheet_cache,
    load_theme_stylesheet,
    normalize_accent_preference,
    normalize_theme_preference,
    resolve_effective_theme,
)
from gui_qt.appearance.theme_tokens import tokens_for_theme

_FONT_CACHE: dict[str, GuiFontFamilies] = {}
_CURRENT_EFFECTIVE_THEME: str | None = None
_CURRENT_ACCENT_HEX: str | None = None
_SYNCING_COLOR_SCHEME: bool = False
_APPLYING_THEME: bool = False
_HIGH_CONTRAST_ACTIVE: bool = False
_REQUESTED_COLOR_SCHEME_OVERRIDE: Qt.ColorScheme | None = None
_RGB_FUNC_RE = re.compile(
    r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)$"
)


def is_syncing_color_scheme() -> bool:
    """Return True while ``apply_theme`` is updating Qt's color scheme."""
    return _SYNCING_COLOR_SCHEME


def is_applying_theme() -> bool:
    """Return True while ``apply_theme`` is installing the app stylesheet."""
    return _APPLYING_THEME


def is_high_contrast_theme_active() -> bool:
    """Return True if the most recent ``apply_theme`` respected High Contrast."""
    return _HIGH_CONTRAST_ACTIVE


def is_high_contrast_active(
    app: QApplication | None = None,
    *,
    high_contrast: bool | None = None,
) -> bool:
    """Resolve whether Windows High Contrast mode should bypass full QSS."""
    del app
    if high_contrast is not None:
        return bool(high_contrast)
    return is_windows_high_contrast()


def system_accent_hex(app: QApplication) -> str | None:
    """Read the OS/platform accent color from Qt's application palette."""
    palette = app.palette()
    role = getattr(QPalette.ColorRole, "Accent", QPalette.ColorRole.Highlight)
    color = palette.color(role)
    if not color.isValid():
        return None
    return color.name().upper()


def resolve_effective_accent_hex(
    app: QApplication | None,
    accent_preference: str,
) -> str | None:
    """Resolve the active system accent hex string when ``gui.accent=system``."""
    if normalize_accent_preference(accent_preference) != ACCENT_SYSTEM or app is None:
        return None
    return system_accent_hex(app)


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
    global _CURRENT_EFFECTIVE_THEME, _CURRENT_ACCENT_HEX, _REQUESTED_COLOR_SCHEME_OVERRIDE, _HIGH_CONTRAST_ACTIVE
    clear_stylesheet_cache()
    _FONT_CACHE.clear()
    _CURRENT_EFFECTIVE_THEME = None
    _CURRENT_ACCENT_HEX = None
    _HIGH_CONTRAST_ACTIVE = False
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
    accent_hex: str | None = None,
) -> dict[str, str]:
    """Return the token dict for *effective_theme* or *widget*'s active theme."""
    resolved = effective_theme or current_effective_theme(widget)
    resolved_accent = accent_hex
    if resolved_accent is None:
        current = widget
        pref: str | None = None
        while current is not None:
            candidate = getattr(current, "_accent_preference", None)
            if isinstance(candidate, str):
                pref = candidate
                break
            current = current.parentWidget()
        if pref is not None:
            app = QApplication.instance()
            resolved_accent = resolve_effective_accent_hex(
                app if isinstance(app, QApplication) else None,
                pref,
            )
        else:
            resolved_accent = _CURRENT_ACCENT_HEX
    return tokens_for_theme(resolved, accent_hex=resolved_accent)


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


def apply_theme(
    app: QApplication,
    resources_dir: Path,
    preference: str,
    *,
    accent_preference: str = DEFAULT_ACCENT_PREFERENCE,
    high_contrast: bool | None = None,
) -> str:
    global _CURRENT_EFFECTIVE_THEME, _CURRENT_ACCENT_HEX, _APPLYING_THEME, _HIGH_CONTRAST_ACTIVE
    normalized = normalize_theme_preference(preference)
    hc = is_high_contrast_active(app, high_contrast=high_contrast)
    if hc:
        normalized = THEME_SYSTEM
    if normalized == THEME_SYSTEM:
        _set_app_color_scheme(app, Qt.ColorScheme.Unknown)
        sys_dark = system_prefers_dark(app)
        if hc and sys_dark is None:
            sys_dark = app.palette().color(QPalette.ColorRole.Window).lightness() < 128
        effective = resolve_effective_theme(
            normalized,
            system_is_dark=sys_dark,
        )
    elif normalized == THEME_DARK:
        _set_app_color_scheme(app, Qt.ColorScheme.Dark)
        effective = THEME_DARK
    else:
        _set_app_color_scheme(app, Qt.ColorScheme.Light)
        effective = THEME_LIGHT
    accent_hex = resolve_effective_accent_hex(app, accent_preference)
    _CURRENT_EFFECTIVE_THEME = effective
    _CURRENT_ACCENT_HEX = accent_hex
    _HIGH_CONTRAST_ACTIVE = hc
    font_stylesheet = build_font_stylesheet(cached_gui_fonts(resources_dir))
    if hc:
        # Preserve OS High Contrast system palette colors; only keep font family rules.
        stylesheet = font_stylesheet
    else:
        stylesheet = load_theme_stylesheet(
            resources_dir,
            effective,
            accent_hex=accent_hex,
        )
        if font_stylesheet:
            # Append so optional font families override fallback declarations in app_template.qss.
            stylesheet = f"{stylesheet}\n{font_stylesheet}"
    _APPLYING_THEME = True
    try:
        if stylesheet:
            app.setStyleSheet(stylesheet)
        else:
            app.setStyleSheet("")
    finally:
        _APPLYING_THEME = False
    return effective