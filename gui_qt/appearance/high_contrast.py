"""Windows High Contrast mode detection (safe no-op on other platforms)."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
import ctypes
import os

try:
    from PySide6.QtWidgets import QApplication
except ImportError:
    QApplication = None  # type: ignore[assignment,misc]

SPI_GETHIGHCONTRAST = 0x0042
HCF_HIGHCONTRASTON = 0x00000001
_HEADLESS_PLATFORMS = frozenset({"offscreen", "minimal"})


class _HIGHCONTRASTW(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint),
        ("dwFlags", ctypes.c_uint),
        ("lpszDefaultScheme", ctypes.c_wchar_p),
    ]


def _query_win32_high_contrast() -> bool:
    """Query ``SPI_GETHIGHCONTRAST`` via ``user32.SystemParametersInfoW``."""
    try:
        hc = _HIGHCONTRASTW()
        hc.cbSize = ctypes.sizeof(_HIGHCONTRASTW)
        ok = ctypes.windll.user32.SystemParametersInfoW(
            ctypes.c_uint(SPI_GETHIGHCONTRAST),
            ctypes.c_uint(hc.cbSize),
            ctypes.byref(hc),
            ctypes.c_uint(0),
        )
        return bool(ok) and bool(hc.dwFlags & HCF_HIGHCONTRASTON)
    except Exception:
        return False


def is_windows_high_contrast(
    *,
    os_name: str | None = None,
    platform_name: str | None = None,
    query_fn: Callable[[], bool] | None = None,
) -> bool:
    """Return True when Windows High Contrast mode is active.

    Returns False on non-Windows platforms and headless Qt platforms unless
    *query_fn* is supplied explicitly for testing.
    """
    if query_fn is not None:
        try:
            return bool(query_fn())
        except Exception:
            return False

    eff_platform = platform_name
    if eff_platform is None and QApplication is not None and QApplication.instance() is not None:
        with suppress(RuntimeError):
            eff_platform = QApplication.platformName()
    if eff_platform in _HEADLESS_PLATFORMS:
        return False

    eff_os = os.name if os_name is None else os_name
    if eff_os != "nt":
        return False

    return _query_win32_high_contrast()
