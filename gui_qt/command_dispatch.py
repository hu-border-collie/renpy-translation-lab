"""Command dispatch registry and unified output buffers for MainWindow (#588).

Replaces the ad-hoc ``_active_command`` string dispatch chains and per-command
``_*_output_lines`` attributes on ``MainWindow`` with an explicit ``CommandKind``
enum, declarative ``CommandSpec`` entries, and isolated ``CommandOutputBuffer``
storage. Kept PySide6-free so dispatch contracts are fast to unit-test.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal


class CommandKind(StrEnum):
    """Canonical identifiers for MainWindow's runner-backed CLI commands."""

    TRANSLATION_WORKFLOW = "translation_workflow"
    PROJECT_ANALYSIS_WORKFLOW = "project_analysis_workflow"
    APPLY = "apply"
    RECHECK = "recheck"
    DOCTOR = "doctor"
    TRANSLATE_PREFLIGHT = "translate_preflight"
    SYNC_DERIVE_PREVIEW = "sync_derive_preview"
    SUGARCUBE_BATCH = "sugarcube_batch"
    SUGARCUBE_KEYWORDS = "sugarcube_keywords"
    REVIEW_KEYWORDS = "review_keywords"
    SUGARCUBE_MACRO_DRAFT = "sugarcube_macro_draft"
    PROFILE_PROBE = "profile_probe"
    PROFILE_MODELS = "profile_models"
    PROBE = "probe"
    COMPARE_VARIANTS = "compare_variants"
    SPLIT = "split"
    REPAIR = "repair"
    APPLY_REVISION = "apply_revision"
    BUILD_RETRY = "build_retry"
    BOOTSTRAP_RAG = "bootstrap_rag"
    BOOTSTRAP_SOURCE_INDEX = "bootstrap_source_index"
    BOOTSTRAP_WORK = "bootstrap_work"
    GENERATE_TEMPLATE = "generate_template"
    PROJECT_ANALYSIS_BUILD_STRUCTURE = "project_analysis_build_structure"
    PROJECT_ANALYSIS_GENERATE = "project_analysis_generate"
    PROJECT_ANALYSIS_PUBLISH = "project_analysis_publish"
    PROJECT_ANALYSIS_UNPUBLISH = "project_analysis_unpublish"

    @classmethod
    def parse(cls, raw: str | CommandKind | None) -> CommandKind | None:
        """Return a matching ``CommandKind`` or ``None`` for empty/unknown values."""
        if isinstance(raw, cls):
            return raw
        text = str(raw or "").strip()
        if not text:
            return None
        try:
            return cls(text)
        except ValueError:
            return None


@dataclass
class CommandOutputBuffer:
    """Line buffers collected from the CLI runner for one command slot."""

    stdout_lines: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    def clear(self) -> None:
        """Reset both stdout and merged line buffers."""
        self.stdout_lines.clear()
        self.lines.clear()

    def stdout_text(self) -> str:
        """Return collected stdout lines joined with newlines."""
        return "\n".join(self.stdout_lines)

    def lines_text(self) -> str:
        """Return collected merged lines joined with newlines."""
        return "\n".join(self.lines)

    def take_stdout_text(self) -> str:
        """Return collected stdout lines as text and clear ``stdout_lines``."""
        text = "\n".join(self.stdout_lines)
        self.stdout_lines.clear()
        return text

    def take_lines_text(self) -> str:
        """Return collected merged lines as text and clear ``lines``."""
        text = "\n".join(self.lines)
        self.lines.clear()
        return text


@dataclass(frozen=True)
class CommandSpec:
    """Declarative routing, buffering, and UI metadata for a ``CommandKind``."""

    kind: CommandKind
    capture_stdout: bool = False
    capture_lines: bool = False
    error_channel: Literal["stdout", "lines"] | None = None
    buffer_key: CommandKind | None = None
    stop_label: str = "停止"
    shell_status: str = "任务运行中"
    on_line: Callable[[str], None] | None = None
    on_flush_progress: Callable[[], None] | None = None
    on_error: Callable[[str], None] | None = None
    on_shutdown: Callable[[], None] | None = None
    on_finished: Callable[[int, CommandOutputBuffer], None] | None = None


class CommandDispatcher:
    """Registry routing CLI runner callbacks and buffers by ``CommandKind``."""

    def __init__(self, specs: Iterable[CommandSpec]) -> None:
        self._specs: dict[CommandKind, CommandSpec] = {}
        for spec in specs:
            if spec.kind in self._specs:
                raise ValueError(f"Duplicate command registration: {spec.kind}")
            self._specs[spec.kind] = spec
        self._buffers: dict[CommandKind, CommandOutputBuffer] = {}

    def registered_kinds(self) -> frozenset[CommandKind]:
        """Return all registered ``CommandKind`` keys."""
        return frozenset(self._specs)

    def spec_for(self, command: str | CommandKind | None) -> CommandSpec | None:
        """Look up the registered ``CommandSpec`` for *command*, if any."""
        kind = CommandKind.parse(command)
        if kind is None:
            return None
        return self._specs.get(kind)

    def _buffer_slot(self, kind: CommandKind) -> CommandKind:
        spec = self._specs.get(kind)
        if spec is not None and spec.buffer_key is not None:
            return spec.buffer_key
        return kind

    def buffer_for(self, command: str | CommandKind) -> CommandOutputBuffer:
        """Return (creating lazily if needed) the ``CommandOutputBuffer`` for *command*."""
        kind = CommandKind.parse(command)
        if kind is None:
            raise ValueError(f"Unknown command: {command!r}")
        slot = self._buffer_slot(kind)
        buf = self._buffers.get(slot)
        if buf is None:
            buf = CommandOutputBuffer()
            self._buffers[slot] = buf
        return buf

    def clear_buffer(self, command: str | CommandKind) -> None:
        """Clear collected lines for *command*'s buffer slot."""
        kind = CommandKind.parse(command)
        if kind is None:
            raise ValueError(f"Unknown command: {command!r}")
        slot = self._buffer_slot(kind)
        buf = self._buffers.get(slot)
        if buf is not None:
            buf.clear()

    def clear_all_buffers(self) -> None:
        """Clear every allocated command output buffer."""
        for buf in self._buffers.values():
            buf.clear()

    def begin(self, command: str | CommandKind | None) -> CommandKind | None:
        """Parse *command* and clear its buffer when registered before launch."""
        kind = CommandKind.parse(command)
        if kind is None:
            return None
        if kind in self._specs:
            self.clear_buffer(kind)
        return kind

    def handle_stdout_line(self, command: str | CommandKind | None, text: str) -> bool:
        """Append *text* to stdout buffer when *command* captures stdout."""
        spec = self.spec_for(command)
        if spec is None or not spec.capture_stdout:
            return False
        self.buffer_for(spec.kind).stdout_lines.append(text)
        return True

    def handle_line(self, command: str | CommandKind | None, text: str) -> bool:
        """Route a merged output line to *command*'s buffer and ``on_line`` hook."""
        spec = self.spec_for(command)
        if spec is None or (not spec.capture_lines and spec.on_line is None):
            return False
        if spec.capture_lines:
            self.buffer_for(spec.kind).lines.append(text)
        if spec.on_line is not None:
            spec.on_line(text)
        return True

    def flush_progress(self, command: str | CommandKind | None) -> bool:
        """Invoke *command*'s throttled progress UI flush callback if registered."""
        spec = self.spec_for(command)
        if spec is None or spec.on_flush_progress is None:
            return False
        spec.on_flush_progress()
        return True

    def handle_error(self, command: str | CommandKind | None, message: str) -> bool:
        """Route a runner error message to *command*'s error channel and hook."""
        spec = self.spec_for(command)
        if spec is None or (spec.error_channel is None and spec.on_error is None):
            return False
        if spec.error_channel == "stdout":
            self.buffer_for(spec.kind).stdout_lines.append(message)
        elif spec.error_channel == "lines":
            self.buffer_for(spec.kind).lines.append(message)
        if spec.on_error is not None:
            spec.on_error(message)
        return True

    def handle_shutdown(self, command: str | CommandKind | None) -> bool:
        """Run *command*'s shutdown cleanup hook if registered."""
        spec = self.spec_for(command)
        if spec is None or spec.on_shutdown is None:
            return False
        spec.on_shutdown()
        return True

    def handle_finished(
        self,
        command: str | CommandKind | None,
        exit_code: int,
    ) -> bool:
        """Invoke *command*'s completion handler with its ``CommandOutputBuffer``."""
        spec = self.spec_for(command)
        if spec is None or spec.on_finished is None:
            return False
        spec.on_finished(exit_code, self.buffer_for(spec.kind))
        return True

    def stop_label(self, command: str | CommandKind | None) -> str:
        """Return the stop-button label for *command* (defaults to ``停止``)."""
        spec = self.spec_for(command)
        return spec.stop_label if spec is not None else "停止"

    def shell_status(self, command: str | CommandKind | None) -> str:
        """Return the header status text for *command* (defaults to ``任务运行中``)."""
        spec = self.spec_for(command)
        return spec.shell_status if spec is not None else "任务运行中"
