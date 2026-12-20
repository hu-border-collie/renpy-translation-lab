"""Pure helpers for GUI theme preference resolution (no Qt dependency)."""
from __future__ import annotations

from pathlib import Path
from string import Template
from typing import Any

THEME_SYSTEM = "system"
THEME_LIGHT = "light"
THEME_DARK = "dark"

VALID_THEME_PREFERENCES = frozenset({THEME_SYSTEM, THEME_LIGHT, THEME_DARK})
DEFAULT_THEME_PREFERENCE = THEME_SYSTEM

ACCENT_DEFAULT = "default"
ACCENT_SYSTEM = "system"
VALID_ACCENT_PREFERENCES = frozenset({ACCENT_DEFAULT, ACCENT_SYSTEM})
DEFAULT_ACCENT_PREFERENCE = ACCENT_DEFAULT

BACKDROP_DEFAULT = "default"
BACKDROP_MICA = "mica"
VALID_BACKDROP_PREFERENCES = frozenset({BACKDROP_DEFAULT, BACKDROP_MICA})
DEFAULT_BACKDROP_PREFERENCE = BACKDROP_DEFAULT

_TEMPLATE_FILENAME = "app_template.qss"


def normalize_theme_preference(value: Any) -> str:
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in VALID_THEME_PREFERENCES:
            return cleaned
    return DEFAULT_THEME_PREFERENCE


def resolve_effective_theme(preference: Any, *, system_is_dark: bool | None = None) -> str:
    normalized = normalize_theme_preference(preference)
    if normalized == THEME_LIGHT:
        return THEME_LIGHT
    if normalized == THEME_DARK:
        return THEME_DARK
    if system_is_dark is True:
        return THEME_DARK
    return THEME_LIGHT


def theme_stylesheet_filename(effective_theme: str) -> str:
    if effective_theme == THEME_DARK:
        return "app_dark.qss"
    return "app.qss"


def read_gui_theme_from_config(config: dict[str, Any]) -> str:
    gui = config.get("gui")
    if not isinstance(gui, dict):
        return DEFAULT_THEME_PREFERENCE
    return normalize_theme_preference(gui.get("theme"))


def write_gui_theme_to_config(config: dict[str, Any], preference: Any) -> None:
    gui = config.get("gui")
    if not isinstance(gui, dict):
        gui = {}
        config["gui"] = gui
    gui["theme"] = normalize_theme_preference(preference)


def normalize_accent_preference(value: Any) -> str:
    """Normalize the ``gui.accent`` preference to ``default`` or ``system``."""
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in VALID_ACCENT_PREFERENCES:
            return cleaned
    return DEFAULT_ACCENT_PREFERENCE


def read_gui_accent_from_config(config: dict[str, Any]) -> str:
    """Read ``gui.accent`` from *config*, defaulting to ``default``."""
    gui = config.get("gui")
    if not isinstance(gui, dict):
        return DEFAULT_ACCENT_PREFERENCE
    return normalize_accent_preference(gui.get("accent"))


def write_gui_accent_to_config(config: dict[str, Any], preference: Any) -> None:
    """Persist ``gui.accent`` in *config* without clobbering other ``gui`` keys."""
    gui = config.get("gui")
    if not isinstance(gui, dict):
        gui = {}
        config["gui"] = gui
    gui["accent"] = normalize_accent_preference(preference)


def normalize_backdrop_preference(value: Any) -> str:
    """Normalize the ``gui.backdrop`` preference to ``default`` or ``mica``."""
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in VALID_BACKDROP_PREFERENCES:
            return cleaned
    return DEFAULT_BACKDROP_PREFERENCE


def read_gui_backdrop_from_config(config: dict[str, Any]) -> str:
    """Read ``gui.backdrop`` from *config*, defaulting to ``default``."""
    gui = config.get("gui")
    if not isinstance(gui, dict):
        return DEFAULT_BACKDROP_PREFERENCE
    return normalize_backdrop_preference(gui.get("backdrop"))


def write_gui_backdrop_to_config(config: dict[str, Any], preference: Any) -> None:
    """Persist ``gui.backdrop`` in *config* without clobbering other ``gui`` keys."""
    gui = config.get("gui")
    if not isinstance(gui, dict):
        gui = {}
        config["gui"] = gui
    gui["backdrop"] = normalize_backdrop_preference(preference)


_STYLESHEET_CACHE: dict[tuple[str, str, str], str] = {}


def clear_stylesheet_cache() -> None:
    """Reset stylesheet cache; primarily intended for test isolation."""
    _STYLESHEET_CACHE.clear()


def load_theme_stylesheet(
    resources_dir: Path,
    effective_theme: str,
    *,
    accent_hex: str | None = None,
) -> str:
    """Load and render the themed stylesheet.

    Prefers the token-based template (``app_template.qss`` + ``theme_tokens``).
    Falls back to legacy per-theme files (``app.qss`` / ``app_dark.qss``) if the
    template does not exist, ensuring a safe migration path.
    """
    normalized_accent = str(accent_hex or "").strip().upper()
    cache_key = (str(resources_dir.resolve()), effective_theme, normalized_accent)
    cached = _STYLESHEET_CACHE.get(cache_key)
    if cached is not None:
        return cached

    template_path = resources_dir / _TEMPLATE_FILENAME
    if template_path.exists():
        stylesheet = _render_template(
            template_path,
            effective_theme,
            accent_hex=accent_hex,
        )
    else:
        stylesheet = _load_legacy_stylesheet(resources_dir, effective_theme)

    _STYLESHEET_CACHE[cache_key] = stylesheet
    return stylesheet


def _render_template(
    template_path: Path,
    effective_theme: str,
    *,
    accent_hex: str | None = None,
) -> str:
    """Read the QSS template and substitute theme and typography tokens."""
    from gui_qt.appearance.font_helpers import FONT_SIZE_QSS_TOKENS
    from gui_qt.appearance.theme_tokens import tokens_for_theme

    raw = template_path.read_text(encoding="utf-8")
    tokens = tokens_for_theme(effective_theme, accent_hex=accent_hex)
    # Qt resolves relative QSS URLs against the process working directory.
    variant = "dark" if effective_theme == THEME_DARK else "light"
    icons = template_path.resolve().parent / "icons" / "indicators" / variant
    return Template(raw).safe_substitute(
        tokens,
        **FONT_SIZE_QSS_TOKENS,
        indicator_dir=icons.as_posix().replace('"', r'\"'),
    )


def _load_legacy_stylesheet(resources_dir: Path, effective_theme: str) -> str:
    """Fallback: load a pre-baked per-theme QSS file."""
    filename = theme_stylesheet_filename(effective_theme)
    path = resources_dir / filename
    if not path.exists() and effective_theme == "dark":
        path = resources_dir / "app.qss"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")
