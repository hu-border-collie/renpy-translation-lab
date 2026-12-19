"""Theme-aware loading for the vendored Fluent UI System Icons."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QAbstractButton, QApplication

from gui_qt.appearance.theme import is_high_contrast_theme_active
from gui_qt.appearance.theme_tokens import DARK_TOKENS, LIGHT_TOKENS


_ICON_SUBDIR = Path("icons") / "fluent"
_FLUENT_ICON_FILES: dict[str, str] = {
    "device-floppy": "save_20_regular",
    "file-import": "document_arrow_right_20_regular",
    "file-text": "document_text_20_regular",
    "folder-cog": "folder_briefcase_20_regular",
    "folder-open": "folder_open_20_regular",
    "language": "translate_20_regular",
    "player-play": "play_20_regular",
    "player-stop": "stop_20_regular",
    "refresh": "arrow_sync_20_regular",
    "stethoscope": "stethoscope_20_regular",
    "tag": "tag_20_regular",
    "edit": "document_edit_20_regular",
    "library": "library_20_regular",
    "navigation": "navigation_20_regular",
    "settings": "settings_20_regular",
}
FLUENT_ICON_NAMES: tuple[str, ...] = tuple(_FLUENT_ICON_FILES)

_ROLE_COLORS: dict[str, tuple[str, str, str]] = {
    "default": ("fg_secondary_btn", "fg_button_disabled", "fg_secondary_btn"),
    "on_accent": ("fg_on_accent", "fg_button_disabled", "fg_on_accent"),
    "danger": ("fg_on_semantic", "fg_danger_disabled", "fg_on_semantic"),
    "success": ("fg_on_semantic", "fg_success_disabled", "fg_on_semantic"),
    "nav": ("fg_body", "fg_disabled", "fg_primary"),
}


@lru_cache(maxsize=64)
def _read_svg_bytes(path_str: str) -> bytes:
    """Read and cache raw SVG bytes from disk."""
    return Path(path_str).read_bytes()


def effective_device_pixel_ratio(
    source: Any = None,
    *,
    dpr: float | None = None,
) -> float:
    """Resolve the display devicePixelRatio for crisp dynamic SVG rendering."""
    if dpr is not None:
        return max(1.0, float(dpr))
    for getter in ("devicePixelRatioF", "devicePixelRatio"):
        fn = getattr(source, getter, None)
        if callable(fn):
            try:
                value = float(fn())
            except (TypeError, ValueError, RuntimeError):
                continue
            if value > 0:
                return max(1.0, value)
    app = QApplication.instance()
    if app is not None:
        try:
            value = float(app.devicePixelRatio())
            if value > 0:
                return max(1.0, value)
        except (TypeError, ValueError, RuntimeError):
            pass
    return 1.0


def _render_svg(
    svg: bytes,
    color: str,
    *,
    size: int,
    dpr: float | None = None,
) -> QPixmap:
    """Render one SVG color variant at the target screen DPR for a crisp Qt icon."""
    colored_svg = svg.replace(b"currentColor", color.encode("ascii"))
    renderer = QSvgRenderer(QByteArray(colored_svg))
    if not renderer.isValid():
        return QPixmap()

    scale = effective_device_pixel_ratio(dpr=dpr)
    pixel_size = max(1, round(size * scale))
    pixmap = QPixmap(pixel_size, pixel_size)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter, QRectF(0, 0, size, size))
    painter.end()
    return pixmap


def fluent_icon(
    resources_dir: Path,
    name: str,
    *,
    dark: bool,
    role: str = "default",
    size: int = 18,
    dpr: float | None = None,
) -> QIcon:
    """Return a theme-colored Fluent icon, or a null icon when unavailable."""
    color_keys = _ROLE_COLORS.get(role)
    if color_keys is None:
        raise ValueError(f"Unknown Fluent icon role: {role}")

    stem = _FLUENT_ICON_FILES.get(name, name)
    source_path = resources_dir / _ICON_SUBDIR / f"{stem}.svg"
    try:
        svg = _read_svg_bytes(str(source_path))
    except OSError:
        return QIcon()

    tokens = DARK_TOKENS if dark else LIGHT_TOKENS
    normal_key, disabled_key, selected_key = color_keys
    normal_hex = QColor(tokens[normal_key]).name()
    disabled_hex = QColor(tokens[disabled_key]).name()
    selected_hex = QColor(tokens[selected_key]).name()
    if is_high_contrast_theme_active():
        palette = QApplication.palette()
        color_role = QPalette.ColorRole.Text if role == "nav" else QPalette.ColorRole.ButtonText
        normal_hex = palette.color(color_role).name()
        disabled_hex = palette.color(QPalette.ColorGroup.Disabled, color_role).name()
        selected_hex = palette.color(QPalette.ColorRole.HighlightedText).name()
    scale = effective_device_pixel_ratio(dpr=dpr)

    icon = QIcon()
    normal = _render_svg(svg, normal_hex, size=size, dpr=scale)
    disabled = _render_svg(svg, disabled_hex, size=size, dpr=scale)
    selected = (
        normal
        if selected_hex == normal_hex
        else _render_svg(svg, selected_hex, size=size, dpr=scale)
    )
    if not normal.isNull():
        icon.addPixmap(normal, QIcon.Mode.Normal, QIcon.State.Off)
        icon.addPixmap(normal, QIcon.Mode.Active, QIcon.State.Off)
        icon.addPixmap(normal, QIcon.Mode.Normal, QIcon.State.On)
    if not selected.isNull():
        icon.addPixmap(selected, QIcon.Mode.Selected, QIcon.State.Off)
        icon.addPixmap(selected, QIcon.Mode.Selected, QIcon.State.On)
    if not disabled.isNull():
        icon.addPixmap(disabled, QIcon.Mode.Disabled, QIcon.State.Off)
        icon.addPixmap(disabled, QIcon.Mode.Disabled, QIcon.State.On)
    return icon


def set_fluent_button_icon(
    button: QAbstractButton,
    resources_dir: Path,
    name: str,
    *,
    dark: bool,
    role: str = "default",
    size: int = 18,
    dpr: float | None = None,
) -> None:
    """Apply one consistently sized Fluent icon to a Qt button."""
    scale = effective_device_pixel_ratio(button, dpr=dpr)
    button.setIcon(
        fluent_icon(resources_dir, name, dark=dark, role=role, size=size, dpr=scale)
    )
    button.setIconSize(QSize(size, size))


def tabler_icon(
    resources_dir: Path,
    name: str,
    *,
    dark: bool,
    role: str = "default",
    size: int = 18,
    dpr: float | None = None,
) -> QIcon:
    """Backward-compatible alias for :func:`fluent_icon`."""
    return fluent_icon(resources_dir, name, dark=dark, role=role, size=size, dpr=dpr)


def set_tabler_button_icon(
    button: QAbstractButton,
    resources_dir: Path,
    name: str,
    *,
    dark: bool,
    role: str = "default",
    size: int = 18,
    dpr: float | None = None,
) -> None:
    """Backward-compatible alias for :func:`set_fluent_button_icon`."""
    set_fluent_button_icon(
        button,
        resources_dir,
        name,
        dark=dark,
        role=role,
        size=size,
        dpr=dpr,
    )
