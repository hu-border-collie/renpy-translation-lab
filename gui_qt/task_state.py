"""Explicit task execution and action-availability state for MainWindow (#588).

Tracks whether a task slot is running, which ``CommandKind`` owns it, and
derived enablement flags for buttons, page actions, writeback info-bar CTAs,
and keyboard shortcuts. Kept PySide6-free for fast unit testing.
"""
from __future__ import annotations

from dataclasses import dataclass

from .command_dispatch import CommandKind


@dataclass(frozen=True)
class ShortcutStates:
    """Derived enablement flags for MainWindow's global task shortcuts."""

    doctor: bool
    translate: bool
    kill: bool
    save_config: bool


@dataclass
class TaskState:
    """Explicit task slot and action availability state for MainWindow."""

    running: bool = False
    active_command: CommandKind | str = ""
    can_start: bool = False
    can_resume: bool = False
    can_probe: bool = False
    can_split: bool = False
    split_submit_visible: bool = False
    split_submit_enabled: bool = False
    can_save_config: bool = True
    can_open_check_issues: bool = False
    can_recheck: bool = False

    @property
    def can_stop(self) -> bool:
        """Whether the stop action and shortcut should be enabled."""
        return self.running

    @property
    def is_doctor_active(self) -> bool:
        """True while environment check (doctor) owns the global task slot."""
        return self.active_command == CommandKind.DOCTOR

    @property
    def is_bootstrap_work_active(self) -> bool:
        """True while ``bootstrap-work`` owns the global task slot."""
        return self.active_command == CommandKind.BOOTSTRAP_WORK

    @property
    def is_generate_template_active(self) -> bool:
        """True while ``generate-template`` owns the global task slot."""
        return self.active_command == CommandKind.GENERATE_TEMPLATE

    @property
    def context_switching_locked(self) -> bool:
        """Whether a running job should freeze workbench context switching."""
        return self.running and not self.is_doctor_active

    @property
    def page_running_chrome(self) -> bool:
        """Whether task pages should show page-owned stop/running chrome."""
        return self.running and not self.is_doctor_active

    @property
    def can_doctor(self) -> bool:
        """Whether the project-bar doctor control and Ctrl+D shortcut are enabled."""
        return self.is_generate_template_active or self.is_doctor_active or not self.running

    def can_bootstrap_work(
        self,
        *,
        engine_allows_prepare: bool,
        mv_setup_available: bool,
    ) -> bool:
        """Whether the project-bar work-directory prep button should be enabled."""
        if self.is_bootstrap_work_active:
            return True
        if mv_setup_available:
            return not self.running
        if not engine_allows_prepare:
            return False
        return not self.running

    def shortcut_states(self) -> ShortcutStates:
        """Return derived enablement for Ctrl+D / Ctrl+T / Ctrl+K / Ctrl+S."""
        return ShortcutStates(
            doctor=self.can_doctor,
            translate=self.can_start,
            kill=self.can_stop,
            save_config=self.can_save_config,
        )

    def writeback_info_bar_action_enabled(
        self,
        action_kind: str,
        *,
        running: bool | None = None,
    ) -> bool:
        """Return whether a writeback info-bar CTA action should be enabled."""
        effective_running = self.running if running is None else bool(running)
        if effective_running:
            return False
        if action_kind == "open_check_issues":
            return self.can_open_check_issues
        if action_kind == "recheck":
            return self.can_recheck
        return False

    def reset_project_actions(self) -> None:
        """Clear project-scoped action availability after switching projects."""
        self.can_resume = False
        self.can_probe = False
        self.can_split = False
        self.split_submit_visible = False
        self.split_submit_enabled = False
        self.can_open_check_issues = False
        self.can_recheck = False
