"""User-facing summaries for GUI bootstrap-rag / bootstrap-source-index commands."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, replace

from gui_qt.reports.duration_format import format_remaining_duration_zh
from gui_qt.reports.progress_display import (
    ProgressCounter,
    ProgressIdentity,
    UnifiedProgressSnapshot,
)
from gui_qt.reports.summary_helpers import extend_facts_with_notices
from gui_qt.reports.workflow_progress import WorkflowProgressState, strip_progress_eta_suffix
from gui_qt.user_copy import (
    BOOTSTRAP_PROGRESS_COPY,
    MV_PREPARATION_COPY,
    PROGRESS_DISPLAY_COPY,
    format_bootstrap_fact,
)
from gui_qt.user_copy import BOOTSTRAP_FAILURE_COPY, BOOTSTRAP_FAILURE_REASONS, BOOTSTRAP_FAILURE_STAGES
from typing import Any


@dataclass(frozen=True)
class BootstrapSummary:
    kind: str
    status: str
    heading: str
    message: str
    facts: list[str]
    findings: list[str]
    confirmation_token: str = ""


@dataclass(frozen=True)
class BootstrapProgressState:
    """Track MV checkpoint durability separately from published store records."""

    kind: str = "source_index"
    phase: str = "starting"
    total_segments: int = 0
    stored_segments: int = 0
    embedding_total: int = 0
    embedding_done: int = 0
    reused_embeddings: int = 0
    checkpointed_embeddings: int = 0
    resumed_embeddings: int = 0


_SOURCE_INDEX_PRE_RUN_TOTAL_RE = re.compile(
    r"- Total segments scanned from files:\s*(\d+)"
)
_SOURCE_INDEX_PRE_RUN_PENDING_RE = re.compile(
    r"- New/updated segments \(need embeddings\):\s*(\d+)"
)
_SOURCE_INDEX_PRE_RUN_REUSED_RE = re.compile(
    r"- Unchanged segments \(reusing embeddings\):\s*(\d+)"
)
_SOURCE_INDEX_REUSED_WRITTEN_RE = re.compile(
    r"Reused embeddings written:\s*(\d+)"
)
_SOURCE_INDEX_EMBEDDING_TOTAL_RE = re.compile(
    r"Generating embeddings for\s*(\d+)\s*segments"
)
_SOURCE_INDEX_EMBEDDING_PROGRESS_RE = re.compile(
    r"Source index embedding progress:\s*(\d+)/(\d+)\s*scanned,\s*(\d+)\s*embedded,\s*(\d+)\s*stored"
)
_CHECKPOINT_PREFIX = r"(?:MV context|Source index)"
_CHECKPOINT_PREPARATION_RE = re.compile(
    _CHECKPOINT_PREFIX + r" preparation:\s*(\d+) segments,\s*(\d+) reused,\s*(\d+) pending\."
)
_MV_EMBEDDING_BATCH_RE = re.compile(r"MV context embedding (?:request|batch):\s*\d+-\d+/(\d+)")
_CHECKPOINT_EMBEDDING_PROGRESS_RE = re.compile(_CHECKPOINT_PREFIX + r" embedding progress:\s*(\d+)/(\d+)$")
_CHECKPOINT_PROGRESS_RE = re.compile(_CHECKPOINT_PREFIX + r" checkpoint progress:\s*(\d+)/(\d+) saved,\s*(\d+) resumed\.")
_CHECKPOINT_PREPARATION_COMPLETE_RE = re.compile(_CHECKPOINT_PREFIX + r" preparation complete:\s*(\d+) segments\.")


RAG_SUMMARY_HEADER = "RAG bootstrap summary:"
SOURCE_INDEX_SUMMARY_HEADER = "Source Index bootstrap final summary:"


def coerce_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    return default


def read_batch_context_flags(
    config: dict[str, Any],
    game_root: str | None = None,
) -> dict[str, bool]:
    """Effective batch context flags (global defaults + per-project overrides)."""
    from engine_adapters.project_config import project_engine
    from foundation.project_context_settings import resolve_batch_context_flags

    flags = resolve_batch_context_flags(config, game_root)
    engine_input = (
        config
        if "engine" in config or not game_root
        else {**config, "game_root": game_root}
    )
    try:
        engine = project_engine(engine_input)
    except (ValueError, TypeError):
        engine = "renpy"
    if engine == 'rpgmaker_mv':
        from execution.mv_preprocessing import context_execution
        try:
            batch = context_execution(config) == 'gemini_batch'
        except ValueError:
            flags.update(rag_enabled=False, source_index_enabled=False)
            batch = False
        flags['mv_batch_context'] = batch
        if not batch:
            sync = config.get('sync') or {}
            flags.update(rag_enabled=coerce_bool((sync.get('rag') or {}).get('enabled')),
                         source_index_enabled=bool(flags.get('sync_source_index_enabled')))
        flags.update(project_analysis_enabled=False, project_analysis_inject_enabled=False)
    elif engine == 'sugarcube':
        flags.update(
            rag_enabled=False,
            source_index_enabled=False,
            sync_source_index_enabled=False,
            project_analysis_enabled=False,
            project_analysis_inject_enabled=False,
            sync_project_analysis_inject_enabled=False,
        )
    return flags


def _parse_summary_values(output: str, header: str) -> dict[str, str]:
    values: dict[str, str] = {}
    in_section = False
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == header:
            in_section = True
            continue
        if in_section and line.startswith("- "):
            match = re.match(r"-\s*([a-z_]+):\s*(.*)$", line)
            if match:
                values[match.group(1)] = match.group(2).strip()
            continue
        if in_section and not line.startswith("- "):
            break
    return values


def _parse_int_field(values: dict[str, str], key: str, default: int = 0) -> int:
    raw = values.get(key, "")
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _format_fact_values(values: dict[str, str], keys: tuple[str, ...]) -> list[str]:
    facts: list[str] = []
    for key in keys:
        if key in values:
            facts.append(format_bootstrap_fact(key, values[key]))
    return facts


def idle_bootstrap_summary() -> BootstrapSummary:
    return BootstrapSummary(
        kind="",
        status="idle",
        heading="尚未预建上下文库",
        message="如果项目已有部分译文，可先预建记忆库；如果译文很少，可预建原文索引。",
        facts=[],
        findings=[],
    )


def create_bootstrap_progress_state(kind: str) -> BootstrapProgressState:
    return BootstrapProgressState(kind=kind or "source_index")


def update_bootstrap_progress_from_line(
    line: str,
    state: BootstrapProgressState,
) -> BootstrapProgressState:
    if state.kind not in {"source_index", "rag"}:
        return state

    text = line.strip()
    if not text:
        return state

    match = _CHECKPOINT_PREPARATION_RE.search(text)
    if match:
        pending = int(match.group(3))
        return replace(state, phase="mv_embedding" if pending else "mv_validating",
                       total_segments=int(match.group(1)), reused_embeddings=int(match.group(2)),
                       embedding_total=pending)

    match = _MV_EMBEDDING_BATCH_RE.search(text)
    if match:
        return replace(state, phase="mv_embedding", embedding_total=int(match.group(1)))

    match = _CHECKPOINT_EMBEDDING_PROGRESS_RE.search(text)
    if match:
        return replace(state, phase="mv_embedding", embedding_done=int(match.group(1)),
                       embedding_total=int(match.group(2)))

    match = _CHECKPOINT_PROGRESS_RE.search(text)
    if match:
        return replace(state, checkpointed_embeddings=int(match.group(1)),
                       total_segments=int(match.group(2)), resumed_embeddings=int(match.group(3)))

    if text in {"MV context validation started.", "Source index validation started."}:
        return replace(state, phase="mv_validating")
    if text in {"MV context persistence started.", "Source index persistence started."}:
        return replace(state, phase="mv_persisting")

    match = _CHECKPOINT_PREPARATION_COMPLETE_RE.search(text)
    if match:
        total = int(match.group(1))
        return replace(state, phase="done", total_segments=total, stored_segments=total)

    match = _SOURCE_INDEX_PRE_RUN_TOTAL_RE.search(text)
    if match:
        return replace(state, total_segments=int(match.group(1)))

    match = _SOURCE_INDEX_PRE_RUN_PENDING_RE.search(text)
    if match:
        return replace(state, embedding_total=int(match.group(1)))

    match = _SOURCE_INDEX_PRE_RUN_REUSED_RE.search(text)
    if match:
        return replace(state, phase="reusing", reused_embeddings=int(match.group(1)))

    match = _SOURCE_INDEX_REUSED_WRITTEN_RE.search(text)
    if match:
        stored = int(match.group(1))
        return replace(
            state,
            phase="embedding",
            stored_segments=stored,
            reused_embeddings=max(state.reused_embeddings, stored),
        )

    match = _SOURCE_INDEX_EMBEDDING_TOTAL_RE.search(text)
    if match:
        return replace(state, phase="embedding", embedding_total=int(match.group(1)))

    match = _SOURCE_INDEX_EMBEDDING_PROGRESS_RE.search(text)
    if match:
        return replace(
            state,
            phase="embedding",
            embedding_total=int(match.group(2)),
            embedding_done=int(match.group(3)),
            stored_segments=int(match.group(4)),
        )

    if text.startswith("Pruning ") and "stale segments" in text:
        return replace(state, phase="pruning")

    if text.startswith("Sync complete."):
        total = state.total_segments
        stored = state.stored_segments
        if total > 0 and stored < total:
            stored = total
        return replace(state, phase="done", stored_segments=stored)

    return state


_BOOTSTRAP_ETA_MIN_ELAPSED_SECONDS = 3.0
_BOOTSTRAP_ETA_MIN_PROGRESS_SEGMENTS = 16


@dataclass
class BootstrapProgressTracker:
    started_at: float | None = None
    last_stored_segments: int = 0
    last_sample_at: float | None = None
    seconds_per_segment: float | None = None

    def reset(self) -> None:
        self.started_at = None
        self.last_stored_segments = 0
        self.last_sample_at = None
        self.seconds_per_segment = None

    def observe(
        self,
        state: BootstrapProgressState,
        now: float | None = None,
    ) -> None:
        if state.kind != "source_index" or state.total_segments <= 0:
            return
        if now is None:
            now = time.monotonic()

        stored = max(state.stored_segments, 0)
        if self.started_at is None:
            if stored <= 0:
                return
            self.started_at = now
            self.last_stored_segments = stored
            self.last_sample_at = now
            return

        if stored <= self.last_stored_segments:
            return

        delta_stored = stored - self.last_stored_segments
        delta_time = now - self.last_sample_at
        if delta_stored <= 0 or delta_time <= 0:
            return

        sample_rate = delta_time / delta_stored
        if self.seconds_per_segment is None:
            self.seconds_per_segment = sample_rate
        else:
            self.seconds_per_segment = (
                self.seconds_per_segment * 0.6 + sample_rate * 0.4
            )
        self.last_stored_segments = stored
        self.last_sample_at = now

    def estimate_remaining_seconds(
        self,
        state: BootstrapProgressState,
        now: float | None = None,
    ) -> int | None:
        if state.kind != "source_index" or state.total_segments <= 0:
            return None
        if now is None:
            now = time.monotonic()

        stored = min(max(state.stored_segments, 0), state.total_segments)
        remaining_segments = state.total_segments - stored
        if remaining_segments <= 0:
            return 0

        used_fallback_rate = False
        seconds_per_segment = self.seconds_per_segment
        if seconds_per_segment is None and self.started_at is not None:
            elapsed = now - self.started_at
            if (
                stored >= _BOOTSTRAP_ETA_MIN_PROGRESS_SEGMENTS
                and elapsed >= _BOOTSTRAP_ETA_MIN_ELAPSED_SECONDS
            ):
                seconds_per_segment = elapsed / stored
                used_fallback_rate = True

        if seconds_per_segment is None:
            return None

        estimate = remaining_segments * seconds_per_segment
        if not used_fallback_rate and self.last_sample_at is not None:
            estimate -= now - self.last_sample_at
        return max(0, int(estimate + 0.5))


def create_bootstrap_progress_tracker() -> BootstrapProgressTracker:
    return BootstrapProgressTracker()


def format_bootstrap_progress_bar_label(
    state: BootstrapProgressState,
    remaining_seconds: int | None = None,
) -> str:
    if state.phase.startswith("mv_"):
        key = "mv_history_embedding" if state.kind == "rag" and state.phase == "mv_embedding" else state.phase
        return BOOTSTRAP_PROGRESS_COPY[key].format(done=state.embedding_done, total=state.embedding_total)
    if state.total_segments <= 0 and state.stored_segments <= 0:
        return BOOTSTRAP_PROGRESS_COPY["empty_done" if state.phase == "done" else "scanning"]

    total = max(state.total_segments, 1)
    stored = min(max(state.stored_segments, 0), total)
    percent = (stored * 100) // total
    label = f"{percent}%（{stored}/{total}）"
    if (
        remaining_seconds is not None
        and remaining_seconds > 0
        and stored < total
    ):
        label += f" · {format_remaining_duration_zh(remaining_seconds)}"
    return label


def format_bootstrap_progress_facts(state: BootstrapProgressState) -> list[str]:
    if state.kind not in {"source_index", "rag"}:
        return []

    facts: list[str] = []
    if state.phase.startswith("mv_"):
        key = "mv_history_total" if state.kind == "rag" else "mv_total"
        facts.append(BOOTSTRAP_PROGRESS_COPY[key].format(total=state.total_segments))
        facts.append(BOOTSTRAP_PROGRESS_COPY['mv_checkpointed'].format(saved=state.checkpointed_embeddings))
        if state.resumed_embeddings:
            facts.append(BOOTSTRAP_PROGRESS_COPY['mv_resumed'].format(resumed=state.resumed_embeddings))
    elif state.total_segments > 0:
        percent = (state.stored_segments * 100) // state.total_segments
        facts.append(
            f"入库进度：{state.stored_segments}/{state.total_segments} 片段（{percent}%）"
        )
    if state.embedding_total > 0:
        key = "mv_vector_progress" if state.phase.startswith("mv_") else "vector_progress"
        facts.append(BOOTSTRAP_PROGRESS_COPY[key].format(done=state.embedding_done, total=state.embedding_total))
    if state.reused_embeddings > 0 and (
        state.phase.startswith("mv_")
        or (state.embedding_total <= 0 and state.phase in {"reusing", "embedding", "starting"})
    ):
        facts.append(f"已复用向量：{state.reused_embeddings} 片段")

    if state.phase == "pruning":
        facts.append("正在清理失效片段…")
    return facts


def bootstrap_progress_snapshot(
    state: BootstrapProgressState | None,
    *,
    workflow_progress: WorkflowProgressState | None = None,
    remaining_seconds: int | None = None,
    project_key: str = "",
    stopping: bool = False,
) -> UnifiedProgressSnapshot | None:
    """Build a unified snapshot for source-index or RAG bootstrap progress."""
    if state is None:
        return None
    task_kind = "bootstrap_rag" if state.kind == "rag" else "bootstrap_source_index"
    identity = ProgressIdentity(project_key=project_key, task_kind=task_kind)

    if state.kind == "rag" and not (state.phase.startswith("mv_") or state.phase == "done"):
        if workflow_progress is not None and workflow_progress.visible:
            status = (
                "stopping"
                if stopping
                else (
                    workflow_progress.status
                    or ("preparing" if workflow_progress.indeterminate else "running")
                )
            )
            base_label = str(workflow_progress.label or "").strip()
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
            primary = (
                None
                if (workflow_progress.indeterminate or workflow_progress.total <= 0)
                else ProgressCounter(
                    current=workflow_progress.current,
                    total=workflow_progress.total,
                )
            )
            return UnifiedProgressSnapshot(
                identity=identity,
                status=status,
                visible=True,
                primary=primary,
                indeterminate=bool(workflow_progress.indeterminate),
                eta_seconds=None,
                raw_label=raw_label,
                extra_facts=tuple(workflow_progress.facts),
                source="bootstrap_rag_stdout",
            )
        return UnifiedProgressSnapshot(
            identity=identity,
            status="stopping" if stopping else "preparing",
            visible=True,
            indeterminate=True,
            raw_label=(
                PROGRESS_DISPLAY_COPY["stopping_label"]
                if stopping
                else PROGRESS_DISPLAY_COPY["default_busy_label"]
            ),
            source="bootstrap_rag",
        )

    facts = tuple(format_bootstrap_progress_facts(state))
    if stopping:
        status = "stopping"
    elif state.phase == "done":
        status = "completed"
    elif state.phase in {"starting", "mv_preparing"}:
        status = "preparing"
    else:
        status = "running"

    if state.phase.startswith("mv_") or (
        state.total_segments <= 0 and state.stored_segments <= 0
    ):
        base_label = str(format_bootstrap_progress_bar_label(state) or "").strip()
        raw_label = (
            (
                f"{base_label} · {PROGRESS_DISPLAY_COPY['stopping_suffix']}"
                if base_label
                else PROGRESS_DISPLAY_COPY["stopping_label"]
            )
            if stopping
            else base_label
        )
        return UnifiedProgressSnapshot(
            identity=identity,
            status=status,
            visible=True,
            primary=None,
            indeterminate=True,
            eta_seconds=None,
            raw_label=raw_label,
            extra_facts=facts,
            source="bootstrap_progress",
        )

    total = max(int(state.total_segments), 1)
    current = min(max(int(state.stored_segments), 0), total)
    effective_remaining = remaining_seconds if status == "running" else None
    base_label = str(
        format_bootstrap_progress_bar_label(state, effective_remaining) or ""
    ).strip()
    raw_label = (
        (
            f"{base_label} · {PROGRESS_DISPLAY_COPY['stopping_suffix']}"
            if base_label
            else PROGRESS_DISPLAY_COPY["stopping_label"]
        )
        if stopping
        else base_label
    )
    return UnifiedProgressSnapshot(
        identity=identity,
        status=status,
        visible=True,
        primary=ProgressCounter(current=current, total=total, unit="片段"),
        indeterminate=False,
        eta_seconds=None,
        raw_label=raw_label,
        extra_facts=facts,
        source="bootstrap_progress",
    )


def running_bootstrap_summary(kind: str) -> BootstrapSummary:
    if kind == "source_index":
        return BootstrapSummary(
            kind=kind,
            status="running",
            heading="正在预建原文索引",
            message="正在扫描翻译模板原文并生成向量索引，请稍候。",
            facts=[],
            findings=[],
        )
    return BootstrapSummary(
        kind=kind or "rag",
        status="running",
        heading="正在预建记忆库",
        message="正在扫描已有译文并更新记忆库，请稍候。",
        facts=[],
        findings=[],
    )


def stale_bootstrap_summary() -> BootstrapSummary:
    return BootstrapSummary(
        kind="",
        status="stale",
        heading="预建状态已过期",
        message="项目或配置已切换，请针对当前项目重新运行预建库。",
        facts=[],
        findings=[],
    )


def _bootstrap_failure_findings(values):
    findings = []
    stage = values.get('failure_stage')
    if stage:
        findings.append(format_bootstrap_fact('failure_stage',
            BOOTSTRAP_FAILURE_STAGES.get(stage, BOOTSTRAP_FAILURE_COPY['unknown_value'])))
    findings.extend(_format_fact_values(values, ('error_category', 'exception_type', 'exception_chain',
        'http_status', 'provider_status', 'os_errno', 'os_winerror', 'attempt_count',
        'phase_elapsed_seconds', 'elapsed_seconds')))
    if stage == 'embedding_request' and not values.get('http_status'):
        findings.append(BOOTSTRAP_FAILURE_COPY['http_unknown'])
    if all(values.get(key, '').isdigit() for key in ('batch_start', 'batch_end', 'batch_total')):
        findings.append(BOOTSTRAP_FAILURE_COPY['batch'].format(
            start=values['batch_start'], end=values['batch_end'], total=values['batch_total']))
    if values.get('traceback_location'):
        findings.append(format_bootstrap_fact('traceback_location',
            values['traceback_location'].split(' > ')[-1]))
    retryable = values.get('retryable', '').lower()
    if retryable in {'true', 'false'}:
        findings.append(BOOTSTRAP_FAILURE_COPY['retryable_' + retryable])
    if values.get('diagnostic_persistence_failed', '').lower() == 'true':
        findings.append(BOOTSTRAP_FAILURE_COPY['diagnostic_persistence_failed'])
    return findings


def _pending_bootstrap_summary(values, kind, facts, findings):
    unknown = values.get("status") == "outcome_unknown"
    token = values.get("confirmation_token", "") if unknown else ""
    if "prepared" in values and values.get("failure_stage"):
        findings.extend(_bootstrap_failure_findings(values))
    return BootstrapSummary(
        kind=kind,
        status="warning",
        heading=BOOTSTRAP_PROGRESS_COPY["batch_history_pending" if kind == "rag" else "source_index_pending"],
        message=BOOTSTRAP_PROGRESS_COPY["batch_history_unknown" if unknown else "batch_history_resume_hint"],
        facts=extend_facts_with_notices(facts, findings),
        findings=findings,
        confirmation_token=token if re.fullmatch(r"[0-9a-f]{64}", token) else "",
    )


def _mv_preparation_summary(values, kind, exit_code):
    if 'prepared' not in values:
        return None
    facts = _format_fact_values(values, ('store_dir', 'scanned', 'embedded', 'reused_embeddings',
                                       'resumed_embeddings', 'checkpointed_embeddings', 'upserted'))
    if values.get('status') in {'outcome_unknown', 'resume_required'}:
        findings = [values['error']] if values.get('error') else []
        return _pending_bootstrap_summary(values, kind, facts, findings)
    name = '历史记忆库' if kind == 'rag' else '原文索引'
    ready = values.get('prepared') == 'True' and values.get('status') == 'ready' and exit_code == 0
    failed = exit_code != 0 or values.get('status') == 'failed'
    message_key = ('empty' if _parse_int_field(values, 'scanned') == 0 else 'ready') if ready else (
        'failed' if failed else values.get('reason') or values.get('status') or 'missing')
    if failed and (_parse_int_field(values, 'checkpointed_embeddings') or 0) > 0:
        message_key = 'failed_resumable'
    message = MV_PREPARATION_COPY.get(message_key, MV_PREPARATION_COPY['missing'])
    findings = _bootstrap_failure_findings(values) if failed else []
    if failed:
        recovery_error = values.get('error')
        if recovery_error in {'saved_response_invalid', 'outstanding_dispatch_scope_changed'}:
            message = MV_PREPARATION_COPY[recovery_error]
            if values.get('receipt_name'):
                findings.append(BOOTSTRAP_PROGRESS_COPY['saved_receipt'].format(name=values['receipt_name']))
        else:
            reason = BOOTSTRAP_FAILURE_REASONS.get(values.get('error_category'), BOOTSTRAP_FAILURE_COPY['unknown'])
            message = reason + message
    return BootstrapSummary(kind, 'ready' if ready else ('failed' if failed else 'warning'),
        f"MV {name}{'已准备' if ready else '尚未准备'}",
        message, extend_facts_with_notices(facts, findings), findings)


def summarize_rag_bootstrap_output(output: str, exit_code: int) -> BootstrapSummary:
    if "RAG is disabled" in output:
        return BootstrapSummary(
            kind="rag",
            status="warning",
            heading="记忆库未启用",
            message=(
                "请先在「设置 · 上下文」启用记忆库并保存设置，"
                "再到左侧「上下文库」运行预建记忆库。"
            ),
            facts=[],
            findings=[],
        )

    values = _parse_summary_values(output, RAG_SUMMARY_HEADER)
    status = values.get("status")
    if status not in {"outcome_unknown", "resume_required"}:
        preparation = _mv_preparation_summary(values, 'rag', exit_code)
        if preparation is not None:
            return preparation
    facts = _format_fact_values(
        values,
        (
            "store_dir",
            "scan_scope",
            "files_scanned",
            "scanned",
            "embedded",
            "resumed_embeddings",
            "checkpointed_embeddings",
            "upserted",
            "history_records_before",
            "history_records_after",
            "external_seed_records",
        ),
    )
    findings: list[str] = []
    if values.get("error"):
        findings.append(values["error"])

    if status in {"outcome_unknown", "resume_required"}:
        return _pending_bootstrap_summary(values, "rag", facts, findings)

    resume_hint = (
        BOOTSTRAP_PROGRESS_COPY["batch_history_resume_hint"]
        if _parse_int_field(values, "checkpointed_embeddings") > 0 else ""
    )
    if exit_code != 0:
        return BootstrapSummary(
            kind="rag",
            status="failed",
            heading="预建记忆库失败",
            message=resume_hint or "预建记忆库未成功完成，请查看诊断日志。",
            facts=extend_facts_with_notices(facts, findings),
            findings=findings,
        )

    if values.get("error"):
        return BootstrapSummary(
            kind="rag",
            status="failed",
            heading="预建记忆库失败",
            message=resume_hint or "预建过程中出现错误，请查看诊断日志。",
            facts=extend_facts_with_notices(facts, findings),
            findings=findings,
        )

    scanned = _parse_int_field(values, "scanned")
    upserted = _parse_int_field(values, "upserted")
    embedded = _parse_int_field(values, "embedded")
    external_seed_records = _parse_int_field(values, "external_seed_records")
    if scanned == 0 and external_seed_records == 0:
        return BootstrapSummary(
            kind="rag",
            status="warning",
            heading="预建记忆库完成（无新记录）",
            message="未扫描到可写入的译文记录。若项目尚无译文，可先翻译一部分。",
            facts=extend_facts_with_notices(facts, findings),
            findings=findings,
        )

    if upserted > 0 or embedded > 0 or external_seed_records > 0:
        return BootstrapSummary(
            kind="rag",
            status="ready",
            heading="预建记忆库完成",
            message="记忆库已刷新，可以开始翻译任务。",
            facts=extend_facts_with_notices(facts, findings),
            findings=findings,
        )

    return BootstrapSummary(
        kind="rag",
        status="ready",
        heading="预建记忆库完成",
        message="预建流程已完成；如需更新记忆库，可在译文变更后再次运行。",
        facts=extend_facts_with_notices(facts, findings),
        findings=findings,
    )


def summarize_source_index_bootstrap_output(output: str, exit_code: int) -> BootstrapSummary:
    values = _parse_summary_values(output, SOURCE_INDEX_SUMMARY_HEADER)
    if values.get('scan_scope') != 'renpy_source_segments':
        preparation = _mv_preparation_summary(values, 'source_index', exit_code)
        if preparation is not None:
            return preparation
    facts = _format_fact_values(
        values,
        (
            "store_dir",
            "files_scanned",
            "scanned",
            "embedded",
            "upserted",
            "reused_embeddings",
            "resumed_embeddings",
            "checkpointed_embeddings",
            "stale_count",
            "pruned",
            "history_records_before",
            "history_records_after",
        ),
    )
    findings: list[str] = []
    if values.get("error"):
        findings.append(values["error"])

    if values.get("status") in {"outcome_unknown", "resume_required"}:
        return _pending_bootstrap_summary(values, "source_index", facts, findings)

    message = {
        "saved_response_invalid": MV_PREPARATION_COPY["saved_response_invalid"],
        "outstanding_dispatch_scope_changed": MV_PREPARATION_COPY["outstanding_dispatch_scope_changed"],
        "source_index_material_changed": BOOTSTRAP_PROGRESS_COPY["source_index_material_changed"],
    }.get(values.get("error"))
    if values.get("failure_stage"):
        findings.extend(_bootstrap_failure_findings(values))
    if values.get("receipt_name"):
        findings.append(BOOTSTRAP_PROGRESS_COPY["saved_receipt"].format(name=values["receipt_name"]))

    if exit_code != 0:
        return BootstrapSummary(
            kind="source_index",
            status="failed",
            heading="原文索引预建失败",
            message=message or "预建原文索引未成功完成，请查看诊断日志。",
            facts=extend_facts_with_notices(facts, findings),
            findings=findings,
        )

    if values.get("error"):
        return BootstrapSummary(
            kind="source_index",
            status="failed",
            heading="原文索引预建失败",
            message=message or "预建过程中出现错误，请查看诊断日志。",
            facts=extend_facts_with_notices(facts, findings),
            findings=findings,
        )

    scanned = _parse_int_field(values, "scanned")
    upserted = _parse_int_field(values, "upserted")
    embedded = _parse_int_field(values, "embedded")
    if scanned == 0:
        return BootstrapSummary(
            kind="source_index",
            status="warning",
            heading="原文索引预建完成（无新记录）",
            message="未扫描到可索引的原文片段。请确认翻译模板已生成且项目路径正确。",
            facts=extend_facts_with_notices(facts, findings),
            findings=findings,
        )

    if upserted > 0 or embedded > 0:
        return BootstrapSummary(
            kind="source_index",
            status="ready",
            heading="原文索引预建完成",
            message="原文索引已刷新，后续翻译时可检索相关剧情原文。",
            facts=extend_facts_with_notices(facts, findings),
            findings=findings,
        )

    return BootstrapSummary(
        kind="source_index",
        status="ready",
        heading="原文索引预建完成",
        message="索引库已是最新状态，无需新增向量。",
        facts=extend_facts_with_notices(facts, findings),
        findings=findings,
    )
