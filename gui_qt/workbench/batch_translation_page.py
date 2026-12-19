"""Persistent batch-translation page for the workbench stack (#176 P5)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtWidgets import (
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui_qt.appearance.icon_provider import set_fluent_button_icon
from gui_qt.widgets.empty_state import EmptyStateWidget
from gui_qt.widgets.responsive_layout import FlowButtonBar
from ..user_copy import TASK_PROJECT_GATE_COPY
from ..work_modes import WorkMode
from ..workbench_session import WorkbenchModeSession
from .page_contract import WorkbenchPageActions
from .task_controls import TaskControlSection, TaskPageLayout


ControlState = tuple[bool, bool, str]


@dataclass(frozen=True)
class BatchActionState:
    """Render-only batch action state supplied by the coordinator."""

    controls: Mapping[str, ControlState] = field(default_factory=dict)
    running: bool = False


class BatchTranslationPage(QWidget):
    """Batch task controls; writeback and recovery stay on the writeback tab."""

    supported_modes = (WorkMode.BATCH_TRANSLATION,)
    _main_actions = ("start", "resume", "stop", "probe", "split")
    _split_actions = ("split_submit",)
    _labels = {
        "start": "开始翻译",
        "resume": "继续翻译",
        "stop": "停止",
        "split_submit": "提交剩余包",
        "probe": "试跑样本请求",
        "split": "拆分翻译包",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("batch_translation_page")
        self.setAccessibleName("批量翻译工作台")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._actions = WorkbenchPageActions()
        self._state = BatchActionState()
        self.buttons: dict[str, QPushButton] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.page_stack = QStackedWidget()
        self.page_stack.setObjectName("batch_translation_page_stack")
        outer.addWidget(self.page_stack)

        self.empty_state = EmptyStateWidget(
            "",
            TASK_PROJECT_GATE_COPY["title"],
            TASK_PROJECT_GATE_COPY["batch_body"],
            action_text=TASK_PROJECT_GATE_COPY["action"],
            action_style="primary",
        )
        self.empty_state.setObjectName("batch_translation_empty_state")
        self.empty_state.action_clicked.connect(self._trigger_open_doctor)
        self.page_stack.addWidget(self.empty_state)

        self.content_page = QWidget()
        self.content_page.setObjectName("batch_translation_content")
        self.task_layout = TaskPageLayout(self.content_page)
        self.main_frame = self.task_layout.add_section(
            "翻译任务",
            role="batch_main",
        )
        self.main_bar = self._populate_section(
            self.main_frame,
            self._main_actions,
            min_widths={
                "start": 108,
                "resume": 108,
                "stop": 80,
                "probe": 108,
                "split": 108,
            },
        )

        self.split_frame = self.task_layout.add_section(
            "拆分任务",
            role="batch_split",
            secondary=True,
        )
        self.split_bar = self._populate_section(
            self.split_frame,
            self._split_actions,
            min_widths={"split_submit": 108},
        )
        self.split_frame.setVisible(False)

        self.page_stack.addWidget(self.content_page)
        self.page_stack.setCurrentWidget(self.empty_state)


    def _make_button(self, key: str) -> QPushButton:
        button = QPushButton(self._labels[key])
        button.setObjectName(
            {"start": "translate_btn", "stop": "kill_btn"}.get(
                key, "secondary_btn"
            )
        )
        button.setEnabled(False)
        button.setVisible(False)
        button.clicked.connect(lambda _checked=False, name=key: self._trigger(name))
        self.buttons[key] = button
        return button

    def _populate_section(
        self,
        section: TaskControlSection,
        keys: tuple[str, ...],
        *,
        min_widths: Mapping[str, int] | None = None,
    ) -> FlowButtonBar:
        widths = min_widths or {}
        for key in keys:
            button = self._make_button(key)
            section.add_action(button, min_width=widths.get(key, 88))
        section.finish_setup()
        return section.action_bar

    def preferred_height(self, width: int) -> int:
        """Return content height after responsive action rows have reflowed."""
        return self.task_layout.preferred_height(width)

    def set_action_callbacks(self, actions: WorkbenchPageActions) -> None:
        self._actions = actions

    def set_project_ready(self, ready: bool) -> None:
        """Show the environment-check gate until project prep is done."""
        self._project_ready = bool(ready)
        self.page_stack.setCurrentWidget(
            self.content_page if self._project_ready else self.empty_state
        )

    def is_showing_empty_state(self) -> bool:
        """Return whether the environment-check empty state is currently active."""
        return self.page_stack.currentWidget() is self.empty_state

    def apply_action_icons(self, resources_dir: Path, *, dark: bool) -> None:
        """Apply theme-aware icons to page-local action buttons."""
        for button, name, role in (
            (self.buttons.get("start"), "language", "on_accent"),
            (self.buttons.get("resume"), "player-play", "default"),
            (self.buttons.get("stop"), "player-stop", "danger"),
        ):
            if isinstance(button, QPushButton):
                set_fluent_button_icon(button, resources_dir, name, dark=dark, role=role)

    def _trigger_open_doctor(self) -> None:
        if self._actions.action is not None:
            self._actions.action("open_doctor")

    def activate(self, mode: WorkMode, session: WorkbenchModeSession) -> None:
        if mode not in self.supported_modes:
            raise ValueError(f"Unsupported batch mode: {mode.value}")
        del session

    def set_task_running(self, running: bool) -> None:
        self.set_action_state(
            BatchActionState(controls=self._state.controls, running=running)
        )

    def set_action_state(self, state: BatchActionState) -> None:
        self._state = state
        self._render_controls()

    def set_controls(
        self,
        controls: Mapping[str, ControlState],
        *,
        issues_expanded: bool | None = None,
    ) -> None:
        """Compatibility wrapper for callers moving to :class:`BatchActionState`."""
        del issues_expanded
        self.set_action_state(
            BatchActionState(controls=dict(controls), running=self._state.running)
        )

    def _render_controls(self) -> None:
        controls = self._state.controls
        running = self._state.running
        for key, button in self.buttons.items():
            visible, enabled, label = controls.get(
                key, (False, False, self._labels[key])
            )
            button.setText(label)
            show = bool(visible)
            if running:
                show = key == "stop"
            elif key == "resume":
                # A disabled resume action is dead chrome; reveal it when actionable.
                show = show and bool(enabled)
            button.setVisible(show)
            button.setEnabled(bool(enabled) and not running)

        stop = self.buttons["stop"]
        stop.setVisible(True)
        stop_enabled = controls.get("stop", (True, False, self._labels["stop"]))[1]
        stop.setEnabled(running and bool(stop_enabled))

        split_visible = not self.buttons["split_submit"].isHidden() and not running
        self.split_frame.setVisible(split_visible)

        for bar in (self.main_bar, self.split_bar):
            bar.reflow()
        self.updateGeometry()

    def reset_project(self) -> None:
        self.set_action_state(
            BatchActionState(
                controls={
                    "probe": (True, False, self._labels["probe"]),
                    "split": (True, False, self._labels["split"]),
                }
            )
        )


    def _trigger(self, action: str) -> None:
        if action == "stop":
            if (
                self._state.running
                and self.buttons[action].isEnabled()
                and self._actions.action is not None
            ):
                self._actions.action(action)
            return
        if (
            not self._state.running
            and self.buttons[action].isEnabled()
            and self._actions.action is not None
        ):
            self._actions.action(action)
