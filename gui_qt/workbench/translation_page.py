"""Unified translation target selector (#348 P3).

One navigation entry owns the translation workflow. Both execution pages host
this selector, which presents the primary ModelProfile and the
ExecutionStrategy it supports; switching the strategy switches the visible
execution page. The module is presentation only: it never resolves credentials
or decides writeback safety.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..user_copy import READINESS_COPY, TRANSLATION_PREPROCESSING_COPY, TRANSLATION_TARGET_COPY
from gui_qt.widgets.widget_helpers import NoWheelComboBox

_STRATEGY_ORDER = ("sync", "gemini_batch")


def strategy_label(strategy: str) -> str:
    return TRANSLATION_TARGET_COPY["strategy_labels"].get(strategy, strategy)


class TranslationTargetSection(QFrame):
    """Profile/strategy selector shared by both translation executions."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("translation_target_section")
        self._on_select: Callable[[str, str], None] | None = None
        self._on_open_settings: Callable[[], None] | None = None
        self._on_open_context_settings: Callable[[], None] | None = None
        self._entries: dict[str, dict[str, Any]] = {}
        self._updating = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        title = QLabel(TRANSLATION_TARGET_COPY["section_title"])
        title.setObjectName("translation_target_title")
        title_row = QHBoxLayout()
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.open_settings_btn = QPushButton(TRANSLATION_TARGET_COPY["open_settings"])
        self.open_settings_btn.setObjectName("translation_model_settings_btn")
        self.open_settings_btn.setEnabled(False)
        self.open_settings_btn.clicked.connect(self._trigger_open_settings)
        title_row.addWidget(self.open_settings_btn)
        layout.addLayout(title_row)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(8)
        profile_label = QLabel(TRANSLATION_TARGET_COPY["profile_label"])
        row_layout.addWidget(profile_label)
        self.profile_combo = NoWheelComboBox()
        self.profile_combo.setObjectName("translation_profile_combo")
        self.profile_combo.setAccessibleName(
            TRANSLATION_TARGET_COPY["profile_label"].replace("：", "").replace(":", "").strip()
        )
        profile_label.setBuddy(self.profile_combo)
        self.profile_combo.setToolTip(TRANSLATION_TARGET_COPY["profile_tooltip"])
        self.profile_combo.setPlaceholderText(TRANSLATION_TARGET_COPY["unresolved_model"])
        self.profile_combo.setMinimumWidth(200)
        self.profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        row_layout.addWidget(self.profile_combo, 1)
        strategy_label_widget = QLabel(TRANSLATION_TARGET_COPY["strategy_label"])
        row_layout.addWidget(strategy_label_widget)
        self.strategy_combo = NoWheelComboBox()
        self.strategy_combo.setObjectName("translation_strategy_combo")
        self.strategy_combo.setAccessibleName(
            TRANSLATION_TARGET_COPY["strategy_label"].replace("：", "").replace(":", "").strip()
        )
        strategy_label_widget.setBuddy(self.strategy_combo)
        self.strategy_combo.setMinimumWidth(140)
        self.strategy_combo.currentIndexChanged.connect(self._on_strategy_changed)
        row_layout.addWidget(self.strategy_combo, 1)
        layout.addWidget(row)

        self.hint_label = QLabel("")
        self.hint_label.setObjectName("translation_target_hint")
        self.hint_label.setWordWrap(True)
        layout.addWidget(self.hint_label)

        self.readiness_label = QLabel(READINESS_COPY["idle"])
        self.readiness_label.setObjectName("translation_readiness_label")
        self.readiness_label.setWordWrap(True)
        layout.addWidget(self.readiness_label)

        preprocessing_row = QHBoxLayout()
        preprocessing_title = QLabel(TRANSLATION_PREPROCESSING_COPY["title"])
        preprocessing_title.setObjectName("settings_inline_section_label")
        preprocessing_title.setWordWrap(True)
        preprocessing_row.addWidget(preprocessing_title, 1)
        self.context_settings_btn = QPushButton(TRANSLATION_PREPROCESSING_COPY["settings"])
        self.context_settings_btn.setObjectName("translation_context_settings_btn")
        self.context_settings_btn.setEnabled(False)
        self.context_settings_btn.clicked.connect(self._trigger_open_context_settings)
        preprocessing_row.addWidget(self.context_settings_btn)
        layout.addLayout(preprocessing_row)
        self.preprocessing_label = QLabel(TRANSLATION_PREPROCESSING_COPY["no_project"])
        self.preprocessing_label.setObjectName("translation_preprocessing_label")
        self.preprocessing_label.setTextFormat(Qt.TextFormat.PlainText)
        self.preprocessing_label.setWordWrap(True)
        self.preprocessing_label.setToolTip(TRANSLATION_PREPROCESSING_COPY["note"])
        layout.addWidget(self.preprocessing_label)

        self.set_enabled(False)

    # -- external API ---------------------------------------------------

    def set_readiness_summary(self, text: str, *, details: str = "") -> None:
        """Show host-bound evidence without changing selector/action enablement."""
        self.readiness_label.setText(text)
        self.readiness_label.setToolTip(details)

    def set_select_callback(self, callback: Callable[[str, str], None] | None) -> None:
        self._on_select = callback

    def set_preprocessing_summary(self, text: str, *, details: str = "") -> None:
        """Show saved choices separately from readiness and writeback evidence."""
        self.preprocessing_label.setText(text)
        self.preprocessing_label.setToolTip(details)

    def set_open_context_settings_callback(self, callback: Callable[[], None] | None) -> None:
        """Use the host's existing settings navigation and editing protections."""
        self._on_open_context_settings = callback
        self.context_settings_btn.setEnabled(callback is not None)

    def set_open_settings_callback(self, callback: Callable[[], None] | None) -> None:
        """Connect model settings navigation without changing the current target."""
        self._on_open_settings = callback
        self.open_settings_btn.setEnabled(callback is not None)

    def set_target_choices(self, payload: Mapping[str, Any] | None) -> None:
        """Render selector data from ``model_routing_reader`` (or a hint)."""
        payload = dict(payload or {})
        entries = [
            dict(entry)
            for entry in (payload.get("profiles") or [])
            if isinstance(entry, Mapping)
        ]
        self._entries = {
            str(entry.get("id") or ""): entry for entry in entries
        }
        hint = str(payload.get("hint") or "")
        selected_profile = str(payload.get("selected_profile_id") or "")
        selected_strategy = str(payload.get("selected_strategy") or "")

        self._updating = True
        try:
            self.profile_combo.clear()
            for entry in entries:
                profile_id = str(entry.get("id") or "")
                if not profile_id:
                    continue
                label = str(entry.get("label") or profile_id)
                model = str(entry.get("model") or "")
                self.profile_combo.addItem(f"{label}（{model}）", profile_id)
            profile_index = self._index_for(self.profile_combo, selected_profile)
            if profile_index >= 0:
                self.profile_combo.setCurrentIndex(profile_index)
            self._rebuild_strategies(selected_strategy)
        finally:
            self._updating = False

        enabled = bool(entries) and not payload.get("disabled", False)
        self.set_enabled(enabled)
        if not enabled:
            self.hint_label.setText(hint or TRANSLATION_TARGET_COPY["empty_profiles"])
            self.hint_label.setToolTip(self.hint_label.text())
        else:
            self._refresh_hint(hint)

    def set_enabled(self, enabled: bool) -> None:
        self.profile_combo.setEnabled(bool(enabled))
        self.strategy_combo.setEnabled(bool(enabled))

    def current_selection(self) -> tuple[str, str]:
        return (
            str(self.profile_combo.currentData() or ""),
            str(self.strategy_combo.currentData() or ""),
        )

    # -- internals ------------------------------------------------------

    @staticmethod
    def _index_for(combo: QComboBox, value: str) -> int:
        for index in range(combo.count()):
            if str(combo.itemData(index) or "") == value:
                return index
        return -1

    def _entry(self, profile_id: str) -> dict[str, Any]:
        return dict(self._entries.get(profile_id) or {})

    def _rebuild_strategies(self, preferred: str = "") -> None:
        profile_id = str(self.profile_combo.currentData() or "")
        entry = self._entry(profile_id)
        supported = [str(item) for item in entry.get("strategies") or ()]
        unsupported = dict(entry.get("unsupported") or {})
        self.strategy_combo.clear()
        if not entry:
            # An unresolved/legacy selector is not capability evidence.
            if preferred in _STRATEGY_ORDER:
                self.strategy_combo.addItem(strategy_label(preferred), preferred)
            return
        for strategy in _STRATEGY_ORDER:
            is_supported = strategy in supported
            label = strategy_label(strategy)
            if not is_supported:
                reason_code = str(unsupported.get(strategy) or "")
                reason = TRANSLATION_TARGET_COPY["unsupported_reasons"].get(
                    reason_code,
                    reason_code,
                )
                label = (
                    f"{label}（不可用：{reason}）"
                    if reason
                    else f"{label}（不可用）"
                )
            self.strategy_combo.addItem(label, strategy)
            if not is_supported:
                item = self.strategy_combo.model().item(self.strategy_combo.count() - 1)
                if item is not None:
                    item.setEnabled(False)
                    item.setToolTip(reason)
        index = self._index_for(self.strategy_combo, preferred)
        if index < 0:
            for candidate in _STRATEGY_ORDER:
                index = self._index_for(self.strategy_combo, candidate)
                if index >= 0 and candidate in supported:
                    break
        if index >= 0:
            # A disabled entry stays selected so the hint can explain the
            # missing capability; the user can pick a supported strategy.
            self.strategy_combo.setCurrentIndex(index)

    def _refresh_hint(self, prefix: str = "") -> None:
        profile_id, strategy = self.current_selection()
        entry = self._entry(profile_id)
        model = str(entry.get("model") or "")
        supported = entry.get("strategies") or ()
        lines: list[str] = []
        if prefix:
            lines.append(prefix)
        if model and strategy:
            resolved = TRANSLATION_TARGET_COPY["resolved"].format(
                model=model,
                strategy=strategy_label(strategy),
            )
            if strategy not in supported:
                reason = str(
                    (entry.get("unsupported") or {}).get(strategy) or "缺少能力"
                )
                reason = TRANSLATION_TARGET_COPY["unsupported_reasons"].get(
                    reason,
                    reason,
                )
                resolved = (
                    f"{resolved}（"
                    + TRANSLATION_TARGET_COPY["unsupported_hint"].format(
                        strategy=strategy_label(strategy),
                        reason=reason,
                    )
                    + "）"
                )
            lines.append(resolved)
        hint = "；".join(lines)
        self.hint_label.setText(hint)
        self.hint_label.setToolTip(hint)

    def _on_profile_changed(self, _index: int) -> None:
        if self._updating:
            return
        preferred = str(self.strategy_combo.currentData() or "")
        self._updating = True
        try:
            self._rebuild_strategies(preferred)
        finally:
            self._updating = False
        self._emit_selection()

    def _trigger_open_settings(self) -> None:
        if self._on_open_settings is not None:
            self._on_open_settings()

    def _trigger_open_context_settings(self) -> None:
        if self._on_open_context_settings is not None:
            self._on_open_context_settings()

    def _on_strategy_changed(self, _index: int) -> None:
        if self._updating:
            return
        if self.strategy_combo.isEnabled():
            self._emit_selection()
        else:
            self._refresh_hint()

    def _emit_selection(self) -> None:
        profile_id, strategy = self.current_selection()
        if not profile_id or not strategy:
            return
        self._refresh_hint()
        # Always report the visible choice; the host owns runnable checks so
        # an unsupported profile/strategy pair can explain itself instead of
        # silently keeping the previous profile in app state.
        if self._on_select is not None:
            self._on_select(profile_id, strategy)
