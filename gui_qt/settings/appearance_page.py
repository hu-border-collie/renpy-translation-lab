"""Independent Appearance Settings page (#202 Phase D / #606 P4a).

Owns the ``theme`` and ``accent`` combos. Both previews run with
``persist=False`` via host callbacks. Font download/install stays on the host
(``FontInstallWorker`` + confirmation), and persistence flows through
MainWindow's single save transaction.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from PySide6.QtCore import QObject
from PySide6.QtWidgets import (
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QWidget,
)

from gui_qt.appearance.theme_helpers import (
    ACCENT_DEFAULT,
    ACCENT_SYSTEM,
    BACKDROP_DEFAULT,
    BACKDROP_MICA,
    THEME_DARK,
    THEME_LIGHT,
    THEME_SYSTEM,
    normalize_accent_preference,
    normalize_backdrop_preference,
    normalize_theme_preference,
)
from gui_qt.widgets.settings_card import SettingsCard
from gui_qt.widgets.widget_helpers import NoWheelComboBox
from .page_chrome import build_settings_scroll_page, limit_short_field
from .page_contract import SettingsIssue, SettingsPageActions
from .registry import SETTINGS_PAGE_SPEC_OBJECTS

APPEARANCE_PAGE_KEY = "appearance"
_APPEARANCE_SPEC = next(
    spec for spec in SETTINGS_PAGE_SPEC_OBJECTS if spec.key == APPEARANCE_PAGE_KEY
)
APPEARANCE_NAV_LABEL = _APPEARANCE_SPEC.nav_label
APPEARANCE_CONFIG_KEYS = _APPEARANCE_SPEC.config_keys
APPEARANCE_IMMEDIATE_ACTION_IDS = _APPEARANCE_SPEC.immediate_action_ids

APPEARANCE_WIDGET_ATTRS: tuple[str, ...] = (
    "theme_combo",
    "accent_combo",
    "backdrop_combo",
    "font_install_status_label",
    "download_fonts_btn",
    "font_install_progress",
)

ThemePreviewCallback = Callable[[str], None]
AccentPreviewCallback = Callable[[str], None]
BackdropPreviewCallback = Callable[[str], None]


class AppearanceSettingsPage(QObject):
    """Settings page for GUI theme/accent/backdrop preview and font install chrome."""

    page_key = APPEARANCE_PAGE_KEY
    nav_label = APPEARANCE_NAV_LABEL
    config_keys = APPEARANCE_CONFIG_KEYS
    immediate_action_ids = APPEARANCE_IMMEDIATE_ACTION_IDS

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        actions: SettingsPageActions | None = None,
        on_theme_preview: ThemePreviewCallback | None = None,
        on_accent_preview: AccentPreviewCallback | None = None,
        on_backdrop_preview: BackdropPreviewCallback | None = None,
        on_download_fonts: Callable[[], None] | None = None,
        is_font_install_running: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(parent)
        self._actions = actions or SettingsPageActions()
        self._on_theme_preview = on_theme_preview
        self._on_accent_preview = on_accent_preview
        self._on_backdrop_preview = on_backdrop_preview
        self._on_download_fonts = on_download_fonts
        self._is_font_install_running = is_font_install_running
        self._loading = False
        self._task_running = False
        self._baseline: dict[str, object] = {}
        self.widget, self.body = self._build_widgets()
        self._baseline = dict(self.collect())

    def set_action_callbacks(self, actions: SettingsPageActions) -> None:
        self._actions = actions

    def attach_widget_aliases(self, host_obj: object) -> None:
        target = getattr(host_obj, "__dict__", None)
        if not isinstance(target, dict):
            return
        for name in APPEARANCE_WIDGET_ATTRS:
            target[name] = getattr(self, name)

    def load(self, snapshot: Mapping[str, object], *, restore: bool = False) -> None:
        previous = self._loading
        self._loading = True
        try:
            if "theme" in snapshot:
                self._set_theme_value(snapshot.get("theme"))
            if "accent" in snapshot:
                self._set_accent_value(snapshot.get("accent"))
            if "backdrop" in snapshot:
                self._set_backdrop_value(snapshot.get("backdrop"))
            if not restore:
                self._baseline = dict(self.collect())
        finally:
            self._loading = previous

    def collect(self) -> dict[str, object]:
        preference = self.theme_combo.currentData()
        if not isinstance(preference, str):
            preference = THEME_SYSTEM
        accent = self.accent_combo.currentData()
        if not isinstance(accent, str):
            accent = ACCENT_DEFAULT
        backdrop = self.backdrop_combo.currentData()
        if not isinstance(backdrop, str):
            backdrop = BACKDROP_DEFAULT
        return {
            "theme": normalize_theme_preference(preference),
            "accent": normalize_accent_preference(accent),
            "backdrop": normalize_backdrop_preference(backdrop),
        }

    def validate(self) -> Sequence[SettingsIssue]:
        return []

    def reset(self) -> None:
        if not self._baseline:
            return
        self.load(self._baseline)
        # load() blocks combo signals, so re-apply the baseline preview on
        # the host (QSS / _theme_preference / _accent_preference / _backdrop_preference).
        self._emit_theme_preview(self.theme_combo.currentIndex())
        self._emit_accent_preview(self.accent_combo.currentIndex())
        self._emit_backdrop_preview(self.backdrop_combo.currentIndex())

    def focus_issue(self, issue: SettingsIssue) -> bool:
        if issue.field_key == "theme":
            self.theme_combo.setFocus()
            return True
        if issue.field_key == "accent":
            self.accent_combo.setFocus()
            return True
        if issue.field_key == "backdrop":
            self.backdrop_combo.setFocus()
            return True
        return False

    def set_task_running(self, running: bool) -> None:
        self._task_running = bool(running)
        idle = not self._task_running
        self.theme_combo.setEnabled(idle)
        self.accent_combo.setEnabled(idle)
        self.backdrop_combo.setEnabled(idle)
        font_busy = bool(
            self._is_font_install_running and self._is_font_install_running()
        )
        self.download_fonts_btn.setEnabled(idle or font_busy)

    def _set_theme_value(self, value: object) -> None:
        theme = normalize_theme_preference(value)
        idx = self.theme_combo.findData(theme)
        if idx >= 0:
            previous = self.theme_combo.blockSignals(True)
            try:
                self.theme_combo.setCurrentIndex(idx)
            finally:
                self.theme_combo.blockSignals(previous)

    def _set_accent_value(self, value: object) -> None:
        accent = normalize_accent_preference(value)
        idx = self.accent_combo.findData(accent)
        if idx >= 0:
            previous = self.accent_combo.blockSignals(True)
            try:
                self.accent_combo.setCurrentIndex(idx)
            finally:
                self.accent_combo.blockSignals(previous)

    def _set_backdrop_value(self, value: object) -> None:
        backdrop = normalize_backdrop_preference(value)
        idx = self.backdrop_combo.findData(backdrop)
        if idx >= 0:
            previous = self.backdrop_combo.blockSignals(True)
            try:
                self.backdrop_combo.setCurrentIndex(idx)
            finally:
                self.backdrop_combo.blockSignals(previous)

    def _emit_theme_preview(self, _index: int) -> None:
        if self._loading:
            return
        preference = self.theme_combo.currentData()
        if not isinstance(preference, str):
            return
        if callable(self._on_theme_preview):
            self._on_theme_preview(preference)

    def _emit_accent_preview(self, _index: int) -> None:
        if self._loading:
            return
        accent = self.accent_combo.currentData()
        if not isinstance(accent, str):
            return
        if callable(self._on_accent_preview):
            self._on_accent_preview(accent)

    def _emit_backdrop_preview(self, _index: int) -> None:
        if self._loading:
            return
        backdrop = self.backdrop_combo.currentData()
        if not isinstance(backdrop, str):
            return
        if callable(self._on_backdrop_preview):
            self._on_backdrop_preview(backdrop)

    def _emit_download_fonts(self) -> None:
        if callable(self._on_download_fonts):
            self._on_download_fonts()

    def _build_widgets(self) -> tuple[QScrollArea, QWidget]:
        page, body, layout = build_settings_scroll_page("settings_appearance")

        appearance_heading = QLabel("外观")
        appearance_heading.setObjectName("settings_section_heading")
        layout.addWidget(appearance_heading)

        self.theme_combo = NoWheelComboBox()
        self.theme_combo.setObjectName("theme_combo")
        self.theme_combo.setMinimumWidth(180)
        limit_short_field(self.theme_combo, compact=True)
        self.theme_combo.addItem("跟随系统", THEME_SYSTEM)
        self.theme_combo.addItem("浅色", THEME_LIGHT)
        self.theme_combo.addItem("深色", THEME_DARK)
        self.theme_combo.currentIndexChanged.connect(self._emit_theme_preview)
        layout.addWidget(
            SettingsCard(
                "主题",
                description="切换界面浅色、深色或跟随系统。",
                control=self.theme_combo,
            )
        )

        self.accent_combo = NoWheelComboBox()
        self.accent_combo.setObjectName("accent_combo")
        self.accent_combo.setMinimumWidth(180)
        limit_short_field(self.accent_combo, compact=True)
        self.accent_combo.addItem("默认蓝（Fluent）", ACCENT_DEFAULT)
        self.accent_combo.addItem("跟随系统", ACCENT_SYSTEM)
        self.accent_combo.currentIndexChanged.connect(self._emit_accent_preview)
        layout.addWidget(
            SettingsCard(
                "强调色",
                description="选择默认蓝或读取系统强调色。",
                control=self.accent_combo,
            )
        )

        self.backdrop_combo = NoWheelComboBox()
        self.backdrop_combo.setObjectName("backdrop_combo")
        self.backdrop_combo.setMinimumWidth(180)
        limit_short_field(self.backdrop_combo, compact=True)
        self.backdrop_combo.addItem("标准背景", BACKDROP_DEFAULT)
        self.backdrop_combo.addItem("Mica 云母（Windows 11）", BACKDROP_MICA)
        self.backdrop_combo.currentIndexChanged.connect(self._emit_backdrop_preview)
        layout.addWidget(
            SettingsCard(
                "窗口背景",
                description="Mica 云母仅在 Windows 11 桌面生效，其他系统自动使用标准背景。",
                control=self.backdrop_combo,
            )
        )

        hint = QLabel(
            "切换主题、强调色或窗口背景会立即预览；点击保存设置后才写入 translator_config.json。"
            "Mica 云母仅在 Windows 11 桌面生效，其他系统自动使用标准背景。"
        )
        hint.setWordWrap(True)
        hint.setObjectName("config_hint_label")
        layout.addWidget(hint)

        fonts_heading = QLabel("推荐字体")
        fonts_heading.setObjectName("settings_section_heading")
        layout.addWidget(fonts_heading)

        self.font_install_status_label = QLabel()
        self.font_install_status_label.setWordWrap(True)
        self.font_install_status_label.setObjectName("config_hint_label")

        self.download_fonts_btn = QPushButton("下载推荐字体")
        self.download_fonts_btn.setObjectName("secondary_btn")
        self.download_fonts_btn.setToolTip(
            "从华为和霞鹜文楷官方来源下载固定版本字体，并执行 SHA-256 校验。"
            "下载中点击可停止。"
        )
        self.download_fonts_btn.clicked.connect(self._emit_download_fonts)

        self.font_install_progress = QProgressBar()
        self.font_install_progress.setObjectName("font_install_progress")
        self.font_install_progress.setRange(0, 0)
        self.font_install_progress.setFormat("正在后台下载并校验推荐字体…")
        self.font_install_progress.setVisible(False)

        layout.addWidget(
            SettingsCard(
                "推荐字体",
                description_widget=self.font_install_status_label,
                control=self.download_fonts_btn,
                footer=self.font_install_progress,
            )
        )
        layout.addStretch(1)
        return page, body
