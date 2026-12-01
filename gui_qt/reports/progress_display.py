"""Shared read-only progress display contract for GUI task pages and host shell."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os

from gui_qt.reports.duration_format import format_remaining_duration_zh
from gui_qt.user_copy import PROGRESS_DISPLAY_COPY

PROGRESS_LIFECYCLE_STATUSES = frozenset(
    {
        "idle",
        "preparing",
        "running",
        "waiting",
        "stopping",
        "paused_resumable",
        "completed",
        "partial",
        "failed",
        "stale",
    }
)
ETA_ALLOWED_STATUSES = frozenset({"running"})
PROGRESS_METRIC_CATEGORIES = frozenset(
    {
        "total",
        "saved",
        "reused",
        "valid",
        "failed",
        "incomplete",
        "unknown",
        "coverage",
        "info",
    }
)
_VISUAL_STATE_MAP = {
    "idle": "idle",
    "preparing": "preparing",
    "running": "running",
    "waiting": "waiting",
    "stopping": "stopping",
    "paused_resumable": "paused",
    "completed": "completed",
    "partial": "partial",
    "failed": "failed",
    "stale": "stale",
}


@dataclass(frozen=True)
class ProgressIdentity:
    """Identity binding that prevents stale/late events from overwriting active progress."""

    project_key: str = ""
    task_kind: str = ""
    run_id: str = ""
    attempt_id: str = ""
    stage_key: str = ""


@dataclass(frozen=True)
class ProgressStage:
    """Current workflow stage descriptor and optional stage ordinal."""

    label: str = ""
    index: int | None = None
    total: int | None = None


@dataclass(frozen=True)
class ProgressCounter:
    """Primary bounded or unbounded progress counter with explicit unit."""

    label: str = ""
    current: int | None = None
    total: int | None = None
    unit: str = ""
    show_percent: bool = True


@dataclass(frozen=True)
class ProgressMetric:
    """Secondary semantic counter row where ``None`` renders explicitly as unknown."""

    category: str = "info"
    label: str = ""
    value: int | None = None
    total: int | None = None
    unit: str = ""
    detail: str = ""


@dataclass(frozen=True)
class UnifiedProgressSnapshot:
    """Read-only GUI progress display snapshot shared by task pages and host status area."""

    identity: ProgressIdentity = ProgressIdentity()
    status: str = "running"
    visible: bool = True
    stage: ProgressStage | None = None
    primary: ProgressCounter | None = None
    indeterminate: bool = False
    metrics: tuple[ProgressMetric, ...] = ()
    current_item: str = ""
    waiting_detail: str = ""
    next_action_hint: str = ""
    eta_seconds: int | None = None
    source: str = ""
    updated_at: float | None = None
    raw_label: str = ""
    extra_facts: tuple[str, ...] = ()


def _normalize_project_key(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return os.path.normcase(os.path.normpath(text))


def _format_unit_suffix(unit: str) -> str:
    unit_text = str(unit or "").strip()
    if not unit_text:
        return ""
    if unit_text.startswith("%"):
        return unit_text
    return f" {unit_text}"


def matches_progress_identity(
    expected: ProgressIdentity | None,
    actual: ProgressIdentity | None,
) -> bool:
    """Return whether ``actual`` satisfies every non-empty binding field in ``expected``."""
    if expected is None:
        return True
    if actual is None:
        return False

    expected_project = _normalize_project_key(expected.project_key)
    if expected_project and _normalize_project_key(actual.project_key) != expected_project:
        return False

    for field in ("task_kind", "run_id", "attempt_id", "stage_key"):
        exp_val = str(getattr(expected, field, "") or "").strip()
        if exp_val and str(getattr(actual, field, "") or "").strip() != exp_val:
            return False
    return True


def is_indeterminate_progress(snapshot: UnifiedProgressSnapshot) -> bool:
    """Return whether the progress bar should render as busy/indeterminate."""
    if snapshot.indeterminate:
        return True
    primary = snapshot.primary
    if primary is None or primary.total is None or primary.total <= 0:
        return True
    return False


def progress_bar_range_and_value(snapshot: UnifiedProgressSnapshot) -> tuple[int, int, int]:
    """Compute ``(minimum, maximum, value)`` for ``QProgressBar``."""
    if is_indeterminate_progress(snapshot):
        return (0, 0, 0)
    assert snapshot.primary is not None and snapshot.primary.total is not None
    total = max(int(snapshot.primary.total), 1)
    raw_current = snapshot.primary.current
    current = 0 if raw_current is None else min(max(int(raw_current), 0), total)
    return (0, total, current)


def progress_visual_state(snapshot: UnifiedProgressSnapshot) -> str:
    """Map lifecycle status onto the QSS ``progressState`` property."""
    status = str(snapshot.status or "").strip()
    return _VISUAL_STATE_MAP.get(status, "running")


def _format_stage_text(stage: ProgressStage | None) -> str:
    if stage is None:
        return ""
    parts: list[str] = []
    if (
        stage.index is not None
        and stage.total is not None
        and stage.index > 0
        and stage.total > 0
    ):
        parts.append(
            PROGRESS_DISPLAY_COPY["stage_prefix"].format(
                index=int(stage.index),
                total=int(stage.total),
            )
        )
    label = str(stage.label or "").strip()
    if label:
        parts.append(label)
    return " · ".join(parts)


def format_progress_bar_text(snapshot: UnifiedProgressSnapshot) -> str:
    """Build single-source progress bar summary text without fabricated percentages."""
    if snapshot.raw_label:
        return str(snapshot.raw_label)

    stage_text = _format_stage_text(snapshot.stage)
    primary = snapshot.primary
    primary_text = ""

    if primary is not None:
        unit_suffix = _format_unit_suffix(primary.unit)
        label_prefix = f"{primary.label.strip()} " if str(primary.label or "").strip() else ""
        if primary.total is not None and primary.total > 0:
            total = int(primary.total)
            if primary.current is None:
                primary_text = (
                    f"{label_prefix}{PROGRESS_DISPLAY_COPY['unknown_value']}/{total}{unit_suffix}"
                )
            else:
                clamped = min(max(int(primary.current), 0), total)
                primary_text = f"{label_prefix}{clamped}/{total}{unit_suffix}"
                if primary.show_percent:
                    percent = 100.0 * clamped / total
                    primary_text = f"{primary_text}（{percent:.1f}%）"
        elif primary.current is not None and primary.current > 0:
            primary_text = PROGRESS_DISPLAY_COPY["scanning_unknown_total"].format(
                count=int(primary.current),
                unit=unit_suffix,
            )
        elif str(primary.label or "").strip():
            primary_text = str(primary.label).strip()

    if stage_text and primary_text:
        text = f"{stage_text} · {primary_text}"
    else:
        text = primary_text or stage_text or PROGRESS_DISPLAY_COPY["default_busy_label"]

    if (
        snapshot.status in ETA_ALLOWED_STATUSES
        and not is_indeterminate_progress(snapshot)
        and snapshot.eta_seconds is not None
        and snapshot.eta_seconds > 0
    ):
        text = (
            f"{text}{PROGRESS_DISPLAY_COPY['eta_separator']}"
            f"{format_remaining_duration_zh(int(snapshot.eta_seconds))}"
        )
    return text


def format_progress_accessible_name(snapshot: UnifiedProgressSnapshot) -> str:
    """Return an accessible label containing task/status context, unit, and value."""
    bar_text = format_progress_bar_text(snapshot)
    if snapshot.raw_label:
        return bar_text
    status_labels = PROGRESS_DISPLAY_COPY["status_labels"]
    status_text = status_labels.get(str(snapshot.status or "").strip(), "")
    if status_text and not bar_text.startswith(status_text):
        return f"{status_text}：{bar_text}"
    return bar_text


def format_progress_metric_line(metric: ProgressMetric) -> str:
    """Format one secondary metric row, preserving ``None`` as explicit ``未知``."""
    label = str(metric.label or "").strip() or PROGRESS_DISPLAY_COPY["unknown_value"]
    unit_suffix = _format_unit_suffix(metric.unit)
    value_text = (
        PROGRESS_DISPLAY_COPY["unknown_value"]
        if metric.value is None
        else f"{int(metric.value)}"
    )
    if metric.total is not None:
        line = f"{label}：{value_text}/{int(metric.total)}{unit_suffix}"
    else:
        line = f"{label}：{value_text}{unit_suffix}"
    detail = str(metric.detail or "").strip()
    if detail:
        line = f"{line}（{detail}）"
    return line


def format_progress_fact_lines(
    snapshot: UnifiedProgressSnapshot,
    *,
    base_facts: Sequence[str] = (),
) -> list[str]:
    """Assemble deduplicated fact lines in canonical Section 3 order."""
    lines: list[str] = []

    def _add(line: str) -> None:
        text = str(line or "").strip()
        if text and text not in lines:
            lines.append(text)

    for fact in base_facts:
        _add(fact)
    for metric in snapshot.metrics:
        _add(format_progress_metric_line(metric))
    for fact in snapshot.extra_facts:
        _add(fact)
    waiting = str(snapshot.waiting_detail or "").strip()
    if waiting:
        _add(PROGRESS_DISPLAY_COPY["waiting_prefix"].format(detail=waiting))
    current_item = str(snapshot.current_item or "").strip()
    if current_item:
        _add(PROGRESS_DISPLAY_COPY["current_item_prefix"].format(item=current_item))
    next_hint = str(snapshot.next_action_hint or "").strip()
    if next_hint:
        _add(PROGRESS_DISPLAY_COPY["next_action_prefix"].format(hint=next_hint))
    return lines


def coerce_progress_snapshot(state: object | None) -> UnifiedProgressSnapshot | None:
    """Adapt legacy ``WorkflowProgressState`` or duck-typed objects into ``UnifiedProgressSnapshot``."""
    if state is None:
        return None
    if isinstance(state, UnifiedProgressSnapshot):
        return state

    visible = bool(getattr(state, "visible", False))
    indeterminate = bool(getattr(state, "indeterminate", False))
    total = int(getattr(state, "total", 0) or 0)
    current = int(getattr(state, "current", 0) or 0)
    label = str(getattr(state, "label", "") or "")
    kind = str(getattr(state, "kind", "") or "")
    raw_facts = getattr(state, "facts", ()) or ()
    extra_facts = tuple(str(x).strip() for x in raw_facts if str(x).strip())
    raw_status = str(getattr(state, "status", "") or "").strip()
    status = (
        raw_status
        if raw_status in PROGRESS_LIFECYCLE_STATUSES
        else ("preparing" if indeterminate or total <= 0 else "running")
    )
    remaining = getattr(state, "remaining_seconds", None)
    eta_seconds = int(remaining) if isinstance(remaining, int) else None

    counter = (
        ProgressCounter(current=current, total=total, show_percent=False)
        if total > 0 or current > 0
        else None
    )
    return UnifiedProgressSnapshot(
        identity=ProgressIdentity(task_kind=kind),
        status=status,
        visible=visible,
        primary=counter,
        indeterminate=indeterminate or total <= 0,
        eta_seconds=eta_seconds,
        raw_label=label,
        extra_facts=extra_facts,
    )
