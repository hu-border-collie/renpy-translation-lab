"""Read-only progress display adapters for remaining P2 GUI workflows and panels."""
from __future__ import annotations

from gui_qt.reports.progress_display import (
    ProgressCounter,
    ProgressIdentity,
    ProgressStage,
    UnifiedProgressSnapshot,
)
from gui_qt.reports.workflow_progress import (
    WorkflowProgressState,
    strip_progress_eta_suffix,
)
from gui_qt.user_copy import PROGRESS_DISPLAY_COPY, job_state_label


def sdk_install_progress_snapshot(
    *,
    phase: str,
    current: int = 0,
    total: int = 0,
    target: str = "",
    stopping: bool = False,
) -> UnifiedProgressSnapshot:
    """Build a staged snapshot for workspace Ren'Py SDK download and extraction."""
    normalized_phase = str(phase or "").strip()
    identity = ProgressIdentity(
        project_key=str(target or ""),
        task_kind="sdk_install",
        stage_key=normalized_phase,
    )
    status = (
        "stopping"
        if stopping
        else ("preparing" if normalized_phase == "preparing" else "running")
    )
    if normalized_phase == "preparing":
        return UnifiedProgressSnapshot(
            identity=identity,
            status=status,
            visible=True,
            stage=ProgressStage(
                label=PROGRESS_DISPLAY_COPY["sdk_download_stage"],
                index=1,
                total=2,
            ),
            primary=None,
            indeterminate=True,
            eta_seconds=None,
            raw_label=(
                PROGRESS_DISPLAY_COPY["sdk_stopping"]
                if stopping
                else PROGRESS_DISPLAY_COPY["sdk_preparing"]
            ),
            source="sdk_install",
        )
    if normalized_phase == "download":
        stage = ProgressStage(
            label=PROGRESS_DISPLAY_COPY["sdk_download_stage"],
            index=1,
            total=2,
        )
        if total > 0:
            percent = min(100, max(0, int(100 * current / total)))
            return UnifiedProgressSnapshot(
                identity=identity,
                status=status,
                visible=True,
                stage=stage,
                primary=ProgressCounter(
                    label="下载",
                    current=percent,
                    total=100,
                    unit="%",
                    show_percent=False,
                ),
                indeterminate=False,
                eta_seconds=None,
                source="sdk_install",
            )
        return UnifiedProgressSnapshot(
            identity=identity,
            status=status,
            visible=True,
            stage=stage,
            primary=None,
            indeterminate=True,
            eta_seconds=None,
            source="sdk_install",
        )
    if normalized_phase == "extract":
        stage = ProgressStage(
            label=PROGRESS_DISPLAY_COPY["sdk_extract_stage"],
            index=2,
            total=2,
        )
        if total > 0:
            clamped = min(max(int(current), 0), int(total))
            return UnifiedProgressSnapshot(
                identity=identity,
                status=status,
                visible=True,
                stage=stage,
                primary=ProgressCounter(
                    label="文件",
                    current=clamped,
                    total=int(total),
                    unit="项",
                    show_percent=True,
                ),
                indeterminate=False,
                eta_seconds=None,
                source="sdk_install",
            )
        return UnifiedProgressSnapshot(
            identity=identity,
            status=status,
            visible=True,
            stage=stage,
            primary=None,
            indeterminate=True,
            eta_seconds=None,
            source="sdk_install",
        )
    return UnifiedProgressSnapshot(
        identity=identity,
        status=status,
        visible=True,
        stage=ProgressStage(label=PROGRESS_DISPLAY_COPY["sdk_download_stage"]),
        primary=None,
        indeterminate=True,
        eta_seconds=None,
        raw_label=(PROGRESS_DISPLAY_COPY["sdk_stopping"] if stopping else ""),
        source="sdk_install",
    )


def registry_task_progress_snapshot(
    *,
    operation: str,
    current: int = 0,
    total: int = 0,
    item_name: str = "",
    workspace_root: str = "",
    stopping: bool = False,
) -> UnifiedProgressSnapshot:
    """Build a unified snapshot for project registry refresh or ingest scans."""
    op = "ingest" if operation == "ingest" else "refresh"
    stage_label = (
        PROGRESS_DISPLAY_COPY["registry_ingest_stage"]
        if op == "ingest"
        else PROGRESS_DISPLAY_COPY["registry_refresh_stage"]
    )
    prep_label = (
        PROGRESS_DISPLAY_COPY["registry_ingest_preparing"]
        if op == "ingest"
        else PROGRESS_DISPLAY_COPY["registry_refresh_preparing"]
    )
    identity = ProgressIdentity(
        project_key=str(workspace_root or ""),
        task_kind=f"games_registry_{op}",
    )
    cleaned_item = str(item_name or "").strip()
    if total <= 0:
        return UnifiedProgressSnapshot(
            identity=identity,
            status="stopping" if stopping else "preparing",
            visible=True,
            stage=ProgressStage(label=stage_label),
            primary=None,
            indeterminate=True,
            current_item=cleaned_item,
            eta_seconds=None,
            raw_label=(
                PROGRESS_DISPLAY_COPY["registry_stopping"] if stopping else prep_label
            ),
            source="games_registry",
        )
    bounded_total = int(total)
    clamped = min(max(int(current), 0), bounded_total)
    if stopping:
        raw_label = f"{clamped}/{bounded_total} · {PROGRESS_DISPLAY_COPY['stopping_suffix']}"
    elif cleaned_item:
        raw_label = f"{clamped}/{bounded_total} — {cleaned_item}"
    else:
        raw_label = f"{stage_label} {clamped}/{bounded_total}"
    return UnifiedProgressSnapshot(
        identity=identity,
        status="stopping" if stopping else "running",
        visible=True,
        stage=ProgressStage(label=stage_label),
        primary=ProgressCounter(
            label=stage_label,
            current=clamped,
            total=bounded_total,
            unit="项",
            show_percent=False,
        ),
        indeterminate=False,
        current_item=cleaned_item,
        eta_seconds=None,
        raw_label=raw_label,
        source="games_registry",
    )


def install_task_progress_snapshot(
    *,
    task_kind: str,
    label: str,
    status: str = "running",
    stopping: bool = False,
) -> UnifiedProgressSnapshot:
    """Build an honest busy-mode snapshot for background font/extension/LiteLLM installs."""
    effective_status = "stopping" if stopping else (str(status or "").strip() or "running")
    raw_label = str(label or "").strip() or PROGRESS_DISPLAY_COPY["default_busy_label"]
    return UnifiedProgressSnapshot(
        identity=ProgressIdentity(task_kind=str(task_kind or "").strip()),
        status=effective_status,
        visible=True,
        primary=None,
        indeterminate=True,
        eta_seconds=None,
        raw_label=raw_label,
        source="settings_install",
    )


def workflow_progress_snapshot(
    state: WorkflowProgressState | None,
    *,
    project_key: str = "",
    run_id: str = "",
    stopping: bool = False,
) -> UnifiedProgressSnapshot | None:
    """Adapt non-keyword ``WorkflowProgressState`` instances into ``UnifiedProgressSnapshot``."""
    if state is None or not state.visible:
        return None
    if stopping:
        status = "stopping"
    elif state.status:
        status = state.status
    else:
        status = "preparing" if state.indeterminate or state.total <= 0 else "running"

    base_label = str(state.label or "").strip()
    if stopping or status != "running":
        base_label = strip_progress_eta_suffix(base_label)
    if stopping:
        raw_label = (
            f"{base_label} · {PROGRESS_DISPLAY_COPY['stopping_suffix']}"
            if base_label
            else PROGRESS_DISPLAY_COPY["stopping_label"]
        )
    else:
        raw_label = base_label

    indeterminate = bool(state.indeterminate or state.total <= 0)
    primary = (
        ProgressCounter(current=state.current, total=state.total)
        if not indeterminate
        else None
    )
    return UnifiedProgressSnapshot(
        identity=ProgressIdentity(
            project_key=str(project_key or ""),
            task_kind=str(state.kind or ""),
            run_id=str(run_id or ""),
        ),
        status=status,
        visible=True,
        primary=primary,
        indeterminate=indeterminate,
        eta_seconds=None,
        raw_label=raw_label,
        extra_facts=tuple(state.facts),
        source=f"workflow_{state.kind}",
    )


def batch_remote_waiting_snapshot(
    *,
    task_kind: str,
    job_state: str = "",
    stage_label: str = "",
    project_key: str = "",
    run_id: str = "",
    waiting_detail: str = "",
    next_action_hint: str = "",
) -> UnifiedProgressSnapshot:
    """Build an honest waiting snapshot for remote Batch jobs without fabricated % or ETA."""
    detail = str(waiting_detail or "").strip()
    if not detail:
        detail = (
            job_state_label(job_state)
            if str(job_state or "").strip()
            else PROGRESS_DISPLAY_COPY["batch_remote_waiting_detail"]
        )
    return UnifiedProgressSnapshot(
        identity=ProgressIdentity(
            project_key=str(project_key or ""),
            task_kind=str(task_kind or ""),
            run_id=str(run_id or ""),
            stage_key="remote",
        ),
        status="waiting",
        visible=True,
        stage=ProgressStage(
            label=str(stage_label or "").strip()
            or PROGRESS_DISPLAY_COPY["batch_remote_waiting_stage"]
        ),
        primary=None,
        indeterminate=True,
        waiting_detail=detail,
        next_action_hint=str(next_action_hint or "").strip()
        or PROGRESS_DISPLAY_COPY["batch_remote_waiting_next"],
        eta_seconds=None,
        source="batch_remote_waiting",
    )


_SYNC_PLAN_STAGE_INFO = {
    "loading": ("sync_plan_stage_loading", 1),
    "loaded": ("sync_plan_stage_loading", 1),
    "querying": ("sync_plan_stage_querying", 2),
    "retrieving": ("sync_plan_stage_retrieving", 3),
    "freezing": ("sync_plan_stage_freezing", 4),
    "frozen": ("sync_plan_stage_frozen", 4),
}


def sync_plan_preparation_progress_snapshot(
    state: WorkflowProgressState | None,
    *,
    project_key: str = "",
    run_id: str = "",
    stopping: bool = False,
) -> UnifiedProgressSnapshot | None:
    """Adapt 4-stage Sync plan preparation progress into ``UnifiedProgressSnapshot``."""
    if state is None or not state.visible:
        return None
    phase = str(state.plan_phase or "").strip()
    stage_key, stage_index = _SYNC_PLAN_STAGE_INFO.get(
        phase, ("sync_plan_stage_loading", 1)
    )
    stage_label = PROGRESS_DISPLAY_COPY[stage_key]
    status = "stopping" if stopping else (str(state.status or "").strip() or "preparing")
    indeterminate = bool(state.indeterminate or state.total <= 0)
    primary = (
        ProgressCounter(
            label=stage_label,
            current=state.current,
            total=state.total,
            unit="组",
            show_percent=True,
        )
        if not indeterminate
        else None
    )
    base_label = str(state.label or "").strip()
    if stopping:
        base_label = strip_progress_eta_suffix(base_label)
        raw_label = (
            f"{base_label} · {PROGRESS_DISPLAY_COPY['stopping_suffix']}"
            if base_label
            else PROGRESS_DISPLAY_COPY["stopping_label"]
        )
    else:
        raw_label = base_label
    return UnifiedProgressSnapshot(
        identity=ProgressIdentity(
            project_key=str(project_key or ""),
            task_kind="sync_translation",
            run_id=str(run_id or ""),
            stage_key=phase or "loading",
        ),
        status=status,
        visible=True,
        stage=ProgressStage(label=stage_label, index=stage_index, total=4),
        primary=primary,
        indeterminate=indeterminate,
        current_item=str(state.current_file or "").strip(),
        eta_seconds=None,
        raw_label=raw_label,
        extra_facts=tuple(state.facts),
        source="workflow_sync_plan_preparation",
    )
