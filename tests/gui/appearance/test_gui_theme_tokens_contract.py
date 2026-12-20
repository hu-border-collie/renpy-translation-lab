"""Contract and anti-regression tests for GUI theme tokens (#606 P0)."""
from __future__ import annotations

import ast
import os
import re
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_qt.appearance.font_helpers import FONT_SIZE_QSS_TOKENS
from gui_qt.appearance.theme_helpers import ACCENT_SYSTEM
from gui_qt.appearance.theme_tokens import DARK_TOKENS, LIGHT_TOKENS, derive_accent_tokens

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication, QWidget

    from gui_qt.app import MainWindow
    from gui_qt.appearance.theme import (
        apply_theme,
        clear_theme_caches,
        current_effective_theme,
        current_theme_tokens,
        is_syncing_color_scheme,
        qcolor_from_token,
    )
    from gui_qt.widgets.empty_state import EmptyStateWidget
    from gui_qt.widgets.toast_widget import ToastNotification, ToastStyle
    from gui_qt.widgets.wizard_timeline import WizardTimeline
except ImportError as exc:
    QApplication = None  # type: ignore[assignment,misc]
    QColor = None  # type: ignore[assignment,misc]
    QPalette = None  # type: ignore[assignment,misc]
    QWidget = None  # type: ignore[assignment,misc]
    MainWindow = None  # type: ignore[assignment,misc]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

from tests.support import gui_test_support

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GUI_QT_ROOT = _REPO_ROOT / "gui_qt"
_RESOURCES_DIR = _GUI_QT_ROOT / "resources"
_TEMPLATE_PATH = _RESOURCES_DIR / "app_template.qss"

_HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{6}\b")
_OPAQUE_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_RGB_CSS_RE = re.compile(r"rgba?\s*\(", re.IGNORECASE)
_RGBA_PARSE_RE = re.compile(
    r"^rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9.]+)\s*\)$"
)


def _parse_hex(color: str) -> tuple[int, int, int]:
    cleaned = color.lstrip("#")
    return tuple(int(cleaned[idx : idx + 2], 16) for idx in (0, 2, 4))  # type: ignore[return-value]


def _composite_bg(token_value: str, surface_hex: str) -> tuple[int, int, int]:
    if token_value.startswith("#"):
        return _parse_hex(token_value)
    match = _RGBA_PARSE_RE.fullmatch(token_value.strip())
    if match is None:
        raise AssertionError(f"Unsupported background color token: {token_value!r}")
    red, green, blue = int(match.group(1)), int(match.group(2)), int(match.group(3))
    alpha = float(match.group(4))
    base_r, base_g, base_b = _parse_hex(surface_hex)
    return (
        round(red * alpha + base_r * (1.0 - alpha)),
        round(green * alpha + base_g * (1.0 - alpha)),
        round(blue * alpha + base_b * (1.0 - alpha)),
    )


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def _linear(channel: int) -> float:
        value = channel / 255.0
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    red, green, blue = (_linear(c) for c in rgb)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast_ratio(fg_hex: str, bg_value: str, *, surface_hex: str | None = None) -> float:
    fg_rgb = _parse_hex(fg_hex)
    bg_rgb = _composite_bg(bg_value, surface_hex) if surface_hex else _parse_hex(bg_value)
    lighter, darker = sorted(
        (_relative_luminance(fg_rgb), _relative_luminance(bg_rgb)),
        reverse=True,
    )
    return (lighter + 0.05) / (darker + 0.05)


def _docstring_nodes(tree: ast.AST) -> set[ast.AST]:
    nodes: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                nodes.add(node.body[0].value)
    return nodes


class GuiThemeTokensContractTests(unittest.TestCase):
    def test_no_hardcoded_colors_outside_theme_tokens(self) -> None:
        violations: list[str] = []
        for path in sorted(_GUI_QT_ROOT.rglob("*.py")):
            if path.name == "theme_tokens.py":
                continue
            rel = path.relative_to(_REPO_ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            docstrings = _docstring_nodes(tree)

            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if node in docstrings:
                        continue
                    if _HEX_COLOR_RE.search(node.value):
                        violations.append(f"{rel}:{node.lineno}: hex literal {node.value!r}")
                    if path.name != "theme.py" and _RGB_CSS_RE.search(node.value):
                        violations.append(f"{rel}:{node.lineno}: rgb/rgba literal {node.value!r}")
                elif isinstance(node, ast.Call):
                    func = node.func
                    func_name = (
                        func.id
                        if isinstance(func, ast.Name)
                        else (func.attr if isinstance(func, ast.Attribute) else "")
                    )
                    if func_name != "QColor":
                        continue
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if arg.value.lower() != "transparent":
                                violations.append(
                                    f"{rel}:{node.lineno}: QColor({arg.value!r})"
                                )
                        elif isinstance(arg, ast.Constant) and isinstance(arg.value, int):
                            violations.append(
                                f"{rel}:{node.lineno}: QColor integer literal {arg.value!r}"
                            )
                        elif isinstance(arg, ast.Attribute) and "GlobalColor" in ast.unparse(arg):
                            violations.append(
                                f"{rel}:{node.lineno}: QColor({ast.unparse(arg)})"
                            )

        template = _TEMPLATE_PATH.read_text(encoding="utf-8")
        for match in _HEX_COLOR_RE.finditer(template):
            violations.append(f"app_template.qss: hex literal {match.group(0)!r}")
        for match in _RGB_CSS_RE.finditer(template):
            violations.append(f"app_template.qss: rgb/rgba literal {match.group(0)!r}")

        self.assertEqual([], violations, "Hardcoded colors found outside theme_tokens.py")

    def test_light_and_dark_token_keys_match_and_qss_placeholders_exist(self) -> None:
        self.assertEqual(set(LIGHT_TOKENS), set(DARK_TOKENS))
        for theme_name, tokens in (("light", LIGHT_TOKENS), ("dark", DARK_TOKENS)):
            for key, value in tokens.items():
                self.assertIsInstance(value, str, msg=f"{theme_name}.{key}")
                self.assertTrue(value.strip(), msg=f"{theme_name}.{key} is empty")

        template = _TEMPLATE_PATH.read_text(encoding="utf-8")
        placeholders = set(re.findall(r"\$\{([a-zA-Z0-9_]+)\}", template))
        expected_non_color_placeholders = {"indicator_dir", *FONT_SIZE_QSS_TOKENS}
        self.assertEqual(expected_non_color_placeholders, placeholders - set(LIGHT_TOKENS))
        self.assertEqual(expected_non_color_placeholders, placeholders - set(DARK_TOKENS))
        self.assertIsNone(
            re.search(r"font-size:\s*\d+px", template),
            "app_template.qss should use ${font_size_*} tokens instead of raw px values",
        )
        python_text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in _GUI_QT_ROOT.rglob("*.py")
            if path.name != "theme_tokens.py"
        )
        unused_tokens = sorted(
            key
            for key in LIGHT_TOKENS
            if key not in placeholders and key not in python_text
        )
        self.assertEqual([], unused_tokens, "Unused tokens found in theme_tokens.py")

    def test_probe_and_direct_paint_tokens_are_opaque_hex(self) -> None:
        opaque_keys = (
            # Theme surface probe tokens
            "accent_primary",
            "badge_warning_fg",
            "bg_disabled",
            "bg_surface",
            "bg_table",
            "bg_table_header",
            "bg_table_selected_solid",
            "fg_body",
            "fg_disabled",
            "fg_table",
            "fg_table_header",
            "fg_table_selected_solid",
            # Core surfaces & foregrounds
            "bg_window",
            "bg_card",
            "fg_primary",
            "fg_secondary",
            "fg_muted",
            "fg_on_accent",
            # P0 extracted widget / dialog tokens
            "log_error",
            "log_warning",
            "log_success",
            "log_info",
            "log_json_key",
            "diff_add_fg",
            "diff_add_bg",
            "diff_del_fg",
            "diff_del_bg",
            "diff_hunk_fg",
            "timeline_pending_bg",
            "timeline_pending_border",
            "timeline_pending_fg",
            "timeline_active",
            "timeline_active_fg",
            "timeline_success",
            "timeline_success_fg",
            "timeline_failed",
            "timeline_failed_fg",
            "timeline_waiting",
            "timeline_waiting_fg",
            "toast_success_bg",
            "toast_warning_bg",
            "toast_error_bg",
            "bg_split_row_current",
            "fg_split_row_current",
            # P1 Fluent tokens
            "fg_on_semantic",
            "border_control_bottom",
            "border_input_bottom",
            "bg_subtle_hover",
            "bg_subtle_pressed",
            "nav_indicator",
            "focus_stroke_outer",
            "fg_progress",
            "bg_progress",
            "progress_track_bg",
            "gradient_progress_start",
            "progress_success_fill",
            "progress_warning_fill",
            "progress_danger_fill",
            "toast_surface_bg",
            "toast_border",
            "toast_fg",
        )
        for theme_name, tokens in (("light", LIGHT_TOKENS), ("dark", DARK_TOKENS)):
            for key in opaque_keys:
                with self.subTest(theme=theme_name, token=key):
                    self.assertRegex(tokens[key], _OPAQUE_HEX_RE)

    def test_core_token_pairs_meet_contrast_contract(self) -> None:
        for theme_name, tokens in (("light", LIGHT_TOKENS), ("dark", DARK_TOKENS)):
            passing_pairs: list[tuple[str, str, str, str | None]] = [
                ("fg_primary/bg_window", tokens["fg_primary"], tokens["bg_window"], None),
                ("fg_primary/bg_surface", tokens["fg_primary"], tokens["bg_surface"], None),
                ("fg_primary/bg_card", tokens["fg_primary"], tokens["bg_card"], None),
                ("fg_secondary/bg_surface", tokens["fg_secondary"], tokens["bg_surface"], None),
                ("fg_secondary/bg_surface_alt", tokens["fg_secondary"], tokens["bg_surface_alt"], None),
                ("fg_primary/bg_subtle_hover", tokens["fg_primary"], tokens["bg_subtle_hover"], None),
                ("fg_primary/bg_subtle_pressed", tokens["fg_primary"], tokens["bg_subtle_pressed"], None),
                ("fg_secondary/bg_subtle_hover", tokens["fg_secondary"], tokens["bg_subtle_hover"], None),
                ("accent_primary/bg_subtle_pressed", tokens["accent_primary"], tokens["bg_subtle_pressed"], None),
                ("fg_muted/bg_window", tokens["fg_muted"], tokens["bg_window"], None),
                ("fg_muted/bg_surface", tokens["fg_muted"], tokens["bg_surface"], None),
                ("fg_muted/bg_card", tokens["fg_muted"], tokens["bg_card"], None),
                ("fg_disabled/bg_disabled", tokens["fg_disabled"], tokens["bg_disabled"], None),
                ("fg_button/bg_button", tokens["fg_button"], tokens["bg_button"], None),
                ("fg_button_disabled/bg_button_disabled", tokens["fg_button_disabled"], tokens["bg_button_disabled"], None),
                ("fg_secondary_disabled/bg_secondary_disabled", tokens["fg_secondary_disabled"], tokens["bg_secondary_disabled"], None),
                ("fg_on_accent/primary", tokens["fg_on_accent"], tokens["gradient_primary_start"], None),
                ("fg_on_accent/primary_hover", tokens["fg_on_accent"], tokens["gradient_primary_hover_start"], None),
                ("fg_on_accent/primary_pressed", tokens["fg_on_accent"], tokens["gradient_primary_pressed_start"], None),
                ("fg_on_semantic/danger", tokens["fg_on_semantic"], tokens["gradient_danger_start"], None),
                ("fg_on_semantic/success", tokens["fg_on_semantic"], tokens["gradient_success_start"], None),
                ("fg_progress/bg_progress", tokens["fg_progress"], tokens["bg_progress"], None),
                ("fg_progress/gradient_progress_start", tokens["fg_progress"], tokens["gradient_progress_start"], None),
                ("fg_progress/progress_success_fill", tokens["fg_progress"], tokens["progress_success_fill"], None),
                ("fg_progress/progress_warning_fill", tokens["fg_progress"], tokens["progress_warning_fill"], None),
                ("fg_progress/progress_danger_fill", tokens["fg_progress"], tokens["progress_danger_fill"], None),
                ("log_error/bg_log", tokens["log_error"], tokens["bg_log"], None),
                ("log_warning/bg_log", tokens["log_warning"], tokens["bg_log"], None),
                ("log_success/bg_log", tokens["log_success"], tokens["bg_log"], None),
                ("log_info/bg_log", tokens["log_info"], tokens["bg_log"], None),
                ("log_json_key/bg_log", tokens["log_json_key"], tokens["bg_log"], None),
                ("fg_table_selected_solid/bg_table_selected_solid", tokens["fg_table_selected_solid"], tokens["bg_table_selected_solid"], None),
                ("badge_neutral", tokens["badge_neutral_fg"], tokens["badge_neutral_bg"], tokens["bg_surface"]),
                ("badge_success", tokens["badge_success_fg"], tokens["badge_success_bg"], tokens["bg_surface"]),
                ("badge_info", tokens["badge_info_fg"], tokens["badge_info_bg"], tokens["bg_surface"]),
                ("badge_warning", tokens["badge_warning_fg"], tokens["badge_warning_bg"], tokens["bg_surface"]),
                ("badge_danger", tokens["badge_danger_fg"], tokens["badge_danger_bg"], tokens["bg_surface"]),
                ("toast_fg/toast_surface_bg", tokens["toast_fg"], tokens["toast_surface_bg"], None),
                ("fg_on_semantic/toast_success_bg", tokens["fg_on_semantic"], tokens["toast_success_bg"], None),
                ("fg_on_semantic/toast_warning_bg", tokens["fg_on_semantic"], tokens["toast_warning_bg"], None),
                ("fg_on_semantic/toast_error_bg", tokens["fg_on_semantic"], tokens["toast_error_bg"], None),
                ("fg_on_accent/badge_info_fg", tokens["fg_on_accent"], tokens["badge_info_fg"], None),
                ("fg_on_accent/badge_success_fg", tokens["fg_on_accent"], tokens["badge_success_fg"], None),
                ("fg_on_accent/badge_warning_fg", tokens["fg_on_accent"], tokens["badge_warning_fg"], None),
                ("fg_on_accent/badge_danger_fg", tokens["fg_on_accent"], tokens["badge_danger_fg"], None),
                ("fg_on_accent/timeline_active", tokens["fg_on_accent"], tokens["timeline_active"], None),
                ("fg_on_accent/timeline_success", tokens["fg_on_accent"], tokens["timeline_success"], None),
                ("fg_on_accent/timeline_waiting", tokens["fg_on_accent"], tokens["timeline_waiting"], None),
                ("fg_on_accent/timeline_failed", tokens["fg_on_accent"], tokens["timeline_failed"], None),
            ]

            for label, fg, bg, surface in passing_pairs:
                with self.subTest(theme=theme_name, pair=label):
                    self.assertGreaterEqual(
                        _contrast_ratio(fg, bg, surface_hex=surface),
                        4.5,
                    )

            with self.subTest(theme=theme_name, pair="gradient_progress_start/bg_progress"):
                self.assertGreaterEqual(
                    _contrast_ratio(tokens["gradient_progress_start"], tokens["bg_progress"]),
                    3.0,
                )
            for fill_key in (
                "progress_success_fill",
                "progress_warning_fill",
                "progress_danger_fill",
            ):
                with self.subTest(theme=theme_name, pair=f"{fill_key}/bg_progress"):
                    self.assertGreaterEqual(
                        _contrast_ratio(tokens[fill_key], tokens["bg_progress"]),
                        3.0,
                    )
            with self.subTest(theme=theme_name, pair="accent_primary/progress_track_bg"):
                self.assertGreaterEqual(
                    _contrast_ratio(tokens["accent_primary"], tokens["progress_track_bg"]),
                    3.0,
                )
            with self.subTest(theme=theme_name, pair="nav_indicator/bg_subtle_pressed"):
                self.assertGreaterEqual(
                    _contrast_ratio(tokens["nav_indicator"], tokens["bg_subtle_pressed"]),
                    3.0,
                )

        for log_key in (
            "log_error",
            "log_warning",
            "log_success",
            "log_info",
            "log_json_key",
        ):
            with self.subTest(log_key=log_key):
                self.assertEqual(LIGHT_TOKENS[log_key], DARK_TOKENS[log_key])

    def test_derived_system_accents_preserve_contrast_and_fallback_across_hues(self) -> None:
        chromatic_accents = (
            "#881798",  # Windows purple
            "#FF2D55",  # macOS pink
            "#E95420",  # Ubuntu orange
            "#107C10",  # Fluent green
            "#FFFF00",  # Extreme bright yellow
            "#00FFFF",  # Extreme cyan
            "#D13438",  # Crimson red
        )
        preserved_semantic_keys = (
            "badge_success_fg",
            "badge_success_bg",
            "badge_warning_fg",
            "badge_warning_bg",
            "badge_danger_fg",
            "badge_danger_bg",
            "badge_info_fg",
            "badge_info_bg",
            "progress_success_fill",
            "progress_warning_fill",
            "progress_danger_fill",
            "toast_success_bg",
            "toast_warning_bg",
            "toast_error_bg",
        )
        for theme_name, base_tokens in (("light", LIGHT_TOKENS), ("dark", DARK_TOKENS)):
            # Grayscale / invalid inputs safely fall back to Fluent default blue.
            for neutral in ("#000000", "#808080", "#FFFFFF", "not-a-color", ""):
                fallback = derive_accent_tokens(theme_name, neutral)
                self.assertEqual(fallback, base_tokens, msg=f"{theme_name}:{neutral}")

            for seed in chromatic_accents:
                derived = derive_accent_tokens(theme_name, seed)
                self.assertEqual(set(derived), set(base_tokens))
                for key in preserved_semantic_keys:
                    self.assertEqual(derived[key], base_tokens[key], msg=f"{theme_name}:{seed}:{key}")
                for fg_key, bg_key in (
                    ("fg_on_accent", "gradient_primary_start"),
                    ("fg_on_accent", "gradient_primary_hover_start"),
                    ("fg_on_accent", "gradient_primary_pressed_start"),
                    ("accent_primary", "bg_subtle_pressed"),
                    ("fg_progress", "gradient_progress_start"),
                    ("fg_table_selected_solid", "bg_table_selected_solid"),
                    ("fg_on_accent", "timeline_active"),
                ):
                    with self.subTest(theme=theme_name, seed=seed, pair=f"{fg_key}/{bg_key}"):
                        self.assertGreaterEqual(
                            _contrast_ratio(derived[fg_key], derived[bg_key]),
                            4.5,
                        )
                for fg_key, bg_key in (
                    ("gradient_progress_start", "bg_progress"),
                    ("accent_primary", "progress_track_bg"),
                    ("nav_indicator", "bg_subtle_pressed"),
                ):
                    with self.subTest(theme=theme_name, seed=seed, pair=f"{fg_key}/{bg_key}"):
                        self.assertGreaterEqual(
                            _contrast_ratio(derived[fg_key], derived[bg_key]),
                            3.0,
                        )


@gui_test_support.skip_unless_gui(MainWindow is None, IMPORT_ERROR)
class GuiThemeRuntimeHelpersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._original_palette = QPalette(self._app.palette())
        self._original_stylesheet = self._app.styleSheet()
        clear_theme_caches()

    def tearDown(self) -> None:
        clear_theme_caches()
        self._app.setPalette(self._original_palette)
        self._app.setStyleSheet(self._original_stylesheet)
        self._app.processEvents()

    def test_apply_theme_tracks_effective_theme_and_tokens(self) -> None:
        effective = apply_theme(self._app, _RESOURCES_DIR, "dark")
        self.assertEqual(effective, "dark")
        self.assertEqual(current_effective_theme(), "dark")
        self.assertEqual(current_theme_tokens()["bg_window"], DARK_TOKENS["bg_window"])

        effective_light = apply_theme(self._app, _RESOURCES_DIR, "light")
        self.assertEqual(effective_light, "light")
        self.assertEqual(current_effective_theme(), "light")
        self.assertEqual(current_theme_tokens()["bg_window"], LIGHT_TOKENS["bg_window"])

        clear_theme_caches()
        widget = QWidget()
        widget._theme_preference = "dark"  # type: ignore[attr-defined]
        self.assertEqual(current_effective_theme(widget), "dark")
        widget.deleteLater()

    def test_qcolor_from_token_parses_hex_and_rgba(self) -> None:
        solid = qcolor_from_token("#2563eb")
        self.assertEqual(solid.name(), "#2563eb")
        self.assertEqual(solid.alpha(), 255)

        translucent = qcolor_from_token("rgba(148, 163, 184, 0.12)")
        self.assertEqual((translucent.red(), translucent.green(), translucent.blue()), (148, 163, 184))
        self.assertEqual(translucent.alpha(), round(0.12 * 255))

    def test_main_window_apply_theme_refreshes_custom_widgets(self) -> None:
        window = MainWindow(qt_app=self._app, bootstrap_config={})
        try:
            timeline = WizardTimeline(window)
            empty_state = EmptyStateWidget("", "空状态", "描述", parent=window)
            toast = ToastNotification(window, "完成", ToastStyle.SUCCESS)

            window._theme_preference = "dark"
            window._apply_theme()
            self.assertTrue(timeline.is_dark_mode())
            self.assertTrue(toast._is_dark)
            self.assertEqual(current_effective_theme(), "dark")
            self.assertEqual(toast._bg_color.name(), DARK_TOKENS["toast_surface_bg"].lower())
            self.assertEqual(toast._border_color.name(), DARK_TOKENS["toast_border"].lower())
            self.assertEqual(toast._icon_color.name(), DARK_TOKENS["toast_success_bg"].lower())
            self.assertFalse(empty_state.autoFillBackground())

            window._theme_preference = "light"
            window._apply_theme()
            self.assertFalse(timeline.is_dark_mode())
            self.assertFalse(toast._is_dark)
            self.assertEqual(current_effective_theme(), "light")
            self.assertEqual(toast._bg_color.name(), LIGHT_TOKENS["toast_surface_bg"].lower())
            self.assertEqual(toast._border_color.name(), LIGHT_TOKENS["toast_border"].lower())
            self.assertEqual(toast._icon_color.name(), LIGHT_TOKENS["toast_success_bg"].lower())
            toast.close()
        finally:
            gui_test_support.close_main_window(window)
            window.deleteLater()
            self._app.processEvents()

    def test_apply_theme_syncs_color_scheme_and_guards_reentry(self) -> None:
        recorded: list[Qt.ColorScheme] = []
        current_scheme = [Qt.ColorScheme.Unknown]

        class _FakeHints:
            def colorScheme(self) -> Qt.ColorScheme:
                return current_scheme[0]

            def setColorScheme(self, scheme: Qt.ColorScheme) -> None:
                recorded.append(scheme)
                current_scheme[0] = scheme
                self.assertTrue_syncing = is_syncing_color_scheme()

        fake_hints = _FakeHints()
        with mock.patch.object(self._app, "styleHints", return_value=fake_hints):
            apply_theme(self._app, _RESOURCES_DIR, "dark")
            apply_theme(self._app, _RESOURCES_DIR, "light")
            apply_theme(self._app, _RESOURCES_DIR, "system")
            apply_theme(self._app, _RESOURCES_DIR, "dark")
            clear_theme_caches()

            # Explicit override must still be installed when OS already matches.
            current_scheme[0] = Qt.ColorScheme.Light
            apply_theme(self._app, _RESOURCES_DIR, "light")
            apply_theme(self._app, _RESOURCES_DIR, "light")
            clear_theme_caches()

        self.assertEqual(
            recorded,
            [
                Qt.ColorScheme.Dark,
                Qt.ColorScheme.Light,
                Qt.ColorScheme.Unknown,
                Qt.ColorScheme.Dark,
                Qt.ColorScheme.Unknown,
                Qt.ColorScheme.Light,
                Qt.ColorScheme.Unknown,
            ],
        )
        self.assertTrue(getattr(fake_hints, "assertTrue_syncing", False))
        self.assertFalse(is_syncing_color_scheme())

        window = MainWindow(qt_app=self._app, bootstrap_config={})
        try:
            window._theme_preference = "system"
            apply_calls = 0

            def _counting_apply() -> None:
                nonlocal apply_calls
                apply_calls += 1

            window._apply_theme = _counting_apply  # type: ignore[method-assign]
            with mock.patch("gui_qt.app.is_syncing_color_scheme", return_value=True):
                window._on_system_color_scheme_changed(Qt.ColorScheme.Dark)
            self.assertEqual(apply_calls, 0)

            with mock.patch("gui_qt.app.is_syncing_color_scheme", return_value=False):
                window._on_system_color_scheme_changed(Qt.ColorScheme.Dark)
            self.assertEqual(apply_calls, 1)
        finally:
            gui_test_support.close_main_window(window)
            window.deleteLater()
            self._app.processEvents()

    def test_apply_theme_system_accent_reads_palette_and_previews_in_window(self) -> None:
        palette = QPalette(self._app.palette())
        role = getattr(QPalette.ColorRole, "Accent", QPalette.ColorRole.Highlight)
        palette.setColor(role, QColor("#881798"))
        self._app.setPalette(palette)

        apply_theme(
            self._app,
            _RESOURCES_DIR,
            "light",
            accent_preference=ACCENT_SYSTEM,
        )
        derived = current_theme_tokens()
        self.assertNotEqual(derived["accent_primary"], LIGHT_TOKENS["accent_primary"])
        self.assertIn(derived["accent_primary"], self._app.styleSheet())

        window = MainWindow(qt_app=self._app, bootstrap_config={"gui": {"theme": "light", "accent": "default"}})
        try:
            self.assertEqual(window._theme_preference, "light")
            self.assertEqual(window._accent_preference, "default")
            with (
                mock.patch("gui_qt.app.system_prefers_dark", return_value=True),
                mock.patch("gui_qt.appearance.theme.system_prefers_dark", return_value=True),
            ):
                window._set_accent_preference(ACCENT_SYSTEM, persist=False)
                self.assertEqual(window._accent_preference, ACCENT_SYSTEM)
                self.assertEqual(
                    current_theme_tokens(window)["accent_primary"],
                    derived["accent_primary"],
                )
        finally:
            gui_test_support.close_main_window(window)
            window.deleteLater()
            self._app.processEvents()

        dark_window = MainWindow(qt_app=self._app, bootstrap_config={"gui": {"theme": "dark"}})
        try:
            self.assertEqual(dark_window._theme_preference, "dark")
        finally:
            gui_test_support.close_main_window(dark_window)
            dark_window.deleteLater()
            self._app.processEvents()


if __name__ == "__main__":
    unittest.main()
