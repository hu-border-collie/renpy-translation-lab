"""Optional Windows 11 DWM Mica backdrop helpers (no-op on other platforms).

Titlebar evaluation (#707): ``ExtendsContentIntoTitleBar`` (custom frameless
caption chrome) was intentionally deferred in favor of native Win32 titlebar
plus DWM dark-mode / Mica attributes to preserve Windows 11 Snap Layouts,
system menu behavior, and reliable multi-monitor DPI transitions.
"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
import ctypes
import os
import sys
from typing import Any

from gui_qt.appearance.theme_helpers import (
    BACKDROP_DEFAULT,
    BACKDROP_MICA,
    THEME_DARK,
    normalize_backdrop_preference,
)

try:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QWidget
except ImportError:
    Qt = None  # type: ignore[assignment,misc]
    QApplication = None  # type: ignore[assignment,misc]
    QWidget = None  # type: ignore[assignment,misc]


DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_SYSTEMBACKDROP_TYPE = 38
DWMWA_MICA_EFFECT = 1029
DWMSBT_NONE = 1
DWMSBT_MAINWINDOW = 2
WIN11_INITIAL_BUILD = 22000
WIN11_BACKDROP_TYPE_BUILD = 22621

_HEADLESS_PLATFORMS = frozenset({"offscreen", "minimal"})


class _MARGINS(ctypes.Structure):
    _fields_ = [
        ("cxLeftWidth", ctypes.c_int),
        ("cxRightWidth", ctypes.c_int),
        ("cyTopHeight", ctypes.c_int),
        ("cyBottomHeight", ctypes.c_int),
    ]


def windows_build_number(
    *,
    os_name: str | None = None,
    version_info: Any = None,
) -> int | None:
    """Return the Windows OS build number, or None on non-Windows platforms."""
    eff_os = os.name if os_name is None else os_name
    if eff_os != "nt":
        return None
    ver = version_info
    if ver is None and hasattr(sys, "getwindowsversion"):
        with suppress(Exception):
            ver = sys.getwindowsversion()
    if ver is None:
        return None
    try:
        return int(ver.build)
    except (AttributeError, TypeError, ValueError):
        return None


def supports_windows_mica(
    *,
    platform_name: str | None = None,
    os_name: str | None = None,
    build_number: int | None = None,
) -> bool:
    """Return whether Windows 11 DWM Mica backdrop is supported on this host."""
    eff_platform = platform_name
    if eff_platform is None and QApplication is not None and QApplication.instance() is not None:
        with suppress(RuntimeError):
            eff_platform = QApplication.platformName()
    if eff_platform in _HEADLESS_PLATFORMS:
        return False

    eff_os = os.name if os_name is None else os_name
    if eff_os != "nt":
        return False

    build = build_number if build_number is not None else windows_build_number(os_name=eff_os)
    if build is None or build < WIN11_INITIAL_BUILD:
        return False
    return True


def _dwm_set_int_attribute(hwnd: int, attr: int, value: int) -> int:
    """Invoke DwmSetWindowAttribute with a 32-bit int and return its HRESULT."""
    try:
        from ctypes import wintypes

        dwmapi = ctypes.windll.dwmapi
        c_val = ctypes.c_int(int(value))
        hr = dwmapi.DwmSetWindowAttribute(
            wintypes.HWND(hwnd),
            ctypes.c_uint(attr),
            ctypes.byref(c_val),
            ctypes.sizeof(c_val),
        )
        return int(hr)
    except Exception:
        return -1


def _dwm_extend_frame(hwnd: int, margin: int) -> int:
    """Invoke DwmExtendFrameIntoClientArea uniformly across all edges."""
    try:
        from ctypes import wintypes

        dwmapi = ctypes.windll.dwmapi
        margins = _MARGINS(margin, margin, margin, margin)
        hr = dwmapi.DwmExtendFrameIntoClientArea(
            wintypes.HWND(hwnd),
            ctypes.byref(margins),
        )
        return int(hr)
    except Exception:
        return -1


def _set_mica_property(widgets: Sequence[Any], active: bool) -> None:
    """Sync the QSS ``micaActive`` property and repolish affected chrome widgets."""
    for widget in widgets:
        if widget is None:
            continue
        try:
            if widget.property("micaActive") == active:
                continue
            widget.setProperty("micaActive", active)
            style = widget.style()
            if style is not None:
                style.unpolish(widget)
                style.polish(widget)
            widget.update()
        except RuntimeError:
            continue


def prepare_window_for_backdrop(
    window: QWidget,
    *,
    supported: bool | None = None,
) -> bool:
    """Opt a top-level window into ARGB backing before its native HWND is created."""
    if Qt is None or window is None:
        return False
    is_supported = supports_windows_mica() if supported is None else bool(supported)
    if not is_supported:
        return False
    try:
        window.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    except RuntimeError:
        return False
    return True


def apply_window_backdrop(
    window: QWidget,
    preference: str,
    *,
    effective_theme: str,
    chrome_widgets: Sequence[QWidget] = (),
    supported: bool | None = None,
    build_number: int | None = None,
) -> bool:
    """Apply or clear Windows 11 Mica backdrop and return whether Mica is active."""
    normalized = normalize_backdrop_preference(preference)
    is_supported = (
        supports_windows_mica(build_number=build_number)
        if supported is None
        else bool(supported)
    )
    targets = tuple(w for w in (window, *chrome_widgets) if w is not None)
    try:
        from gui_qt.appearance.theme import is_high_contrast_theme_active

        if is_high_contrast_theme_active():
            if window is None or not window.property("micaActive"):
                _set_mica_property(targets, False)
                return False
            # Remove a previously extended native frame as well as the QSS flag.
            normalized = BACKDROP_DEFAULT
    except ImportError:
        pass
    if not is_supported or window is None:
        _set_mica_property(targets, False)
        return False

    try:
        hwnd = int(window.winId())
    except RuntimeError:
        _set_mica_property(targets, False)
        return False

    build = (
        build_number
        if build_number is not None
        else (windows_build_number() or WIN11_BACKDROP_TYPE_BUILD)
    )
    dark_val = 1 if effective_theme == THEME_DARK else 0
    _dwm_set_int_attribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, dark_val)

    if normalized == BACKDROP_MICA:
        hr_frame = _dwm_extend_frame(hwnd, -1)
        if build >= WIN11_BACKDROP_TYPE_BUILD:
            hr_mica = _dwm_set_int_attribute(
                hwnd,
                DWMWA_SYSTEMBACKDROP_TYPE,
                DWMSBT_MAINWINDOW,
            )
        else:
            hr_mica = _dwm_set_int_attribute(hwnd, DWMWA_MICA_EFFECT, 1)
        if hr_frame == 0 and hr_mica == 0:
            _set_mica_property(targets, True)
            return True
        _dwm_extend_frame(hwnd, 0)
        _set_mica_property(targets, False)
        return False

    if build >= WIN11_BACKDROP_TYPE_BUILD:
        _dwm_set_int_attribute(hwnd, DWMWA_SYSTEMBACKDROP_TYPE, DWMSBT_NONE)
    else:
        _dwm_set_int_attribute(hwnd, DWMWA_MICA_EFFECT, 0)
    _dwm_extend_frame(hwnd, 0)
    _set_mica_property(targets, False)
    return False
