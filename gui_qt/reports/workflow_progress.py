"""Parse CLI progress lines into compact GUI progress-bar state."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, replace

from gui_qt.reports.duration_format import format_remaining_duration_zh
from gui_qt.user_copy import (
    PROGRESS_DISPLAY_COPY,
    PROJECT_ANALYSIS_COPY,
    SYNC_KEYWORD_COPY,
    SYNC_REVISION_COPY,
)


@dataclass(frozen=True)
class WorkflowProgressState:
    kind: str
    current: int = 0
    total: int = 0
    label: str = ""
    facts: tuple[str, ...] = ()
    visible: bool = False
    indeterminate: bool = False
    current_file: str = ""
    file_done: int = 0
    file_total: int = 0
    current_file_done: int = 0
    current_file_total: int = 0
    started_at: float | None = None
    last_sample_at: float | None = None
    last_sample_current: int = 0
    seconds_per_unit: float | None = None
    remaining_seconds: int | None = None
    keyword_request_index: int = 0
    keyword_saved_records: int = 0
    keyword_loaded_records: int = 0
    keyword_task_total: int = 0
    keyword_restored_records: int = 0
    keyword_queue_known: bool = False
    keyword_queue_failed: int = 0
    keyword_queue_incomplete: int = 0
    status: str = ""
    plan_phase: str = ""
    plan_load_seconds: float = 0.0
    plan_query_seconds: float = 0.0
    plan_retrieve_seconds: float = 0.0
    plan_freeze_seconds: float = 0.0
    plan_total_seconds: float = 0.0
    plan_source_loads: int = 0
    plan_history_loads: int = 0
    plan_hits_total: int = 0


_ETA_SUFFIX_RE = re.compile(r"\s*·\s*(?:约剩\s+\S.*|即将完成)$")


def strip_progress_eta_suffix(label: str) -> str:
    """Remove any formatted trailing ETA segment from a progress label."""
    return _ETA_SUFFIX_RE.sub("", str(label or "")).strip()


_SOURCE_INDEX_BUILD_TOTAL_RE = re.compile(
    r"Source index retrieval for build:\s*(\d+)\s*chunks to query\."
)
_SOURCE_INDEX_BUILD_PROGRESS_RE = re.compile(
    r"Source index retrieval progress:\s*(\d+)/(\d+)\s*chunks,\s*file=(.*?),\s*chunk=(.+)\."
)
_SOURCE_INDEX_BUILD_COMPLETE_RE = re.compile(
    r"Source index retrieval complete:\s*(\d+)/(\d+)\s*chunks queried\."
)
_SYNC_REQUEST_PROGRESS_RE = re.compile(r"^\[(\d+)/(\d+)\]\s+(.+?)\s*$")
_REVISION_SAVED_RE = re.compile(r"^Sync revision saved: (\d+)/(\d+) requests; resumed=(\d+)\.$")
_KEYWORD_SAVED_RE = re.compile(r"^Sync keyword saved: (\d+)/(\d+) requests; resumed=(\d+)\.$")
_KEYWORD_PHASE_RE = re.compile(r"^Sync keyword phase: (validating|waiting)\s+(.+)$")
_KEYWORD_QUEUE_RE = re.compile(
    r"^Sync keyword queue: total=(\d+); reused=(\d+); pending=(\d+); "
    r"failed=(\d+); incomplete=(\d+)\.$"
)
_KEYWORD_PENDING_PROGRESS_RE = re.compile(
    r"^Sync keyword progress: (\d+)/(\d+) pending blocks processed\.$"
)
_SYNC_FILES_TOTAL_RE = re.compile(r"Found\s+(\d+)\s+files\.")
_SYNC_PROCESSING_FILE_RE = re.compile(r"Processing:\s*(.+?)\s*$")
_SYNC_FOUND_LINES_RE = re.compile(r"Found\s+(\d+)\s+lines to translate\.")
_SYNC_TRANSLATED_ITEMS_RE = re.compile(r"Translated\s+(\d+)/(\d+)\s+items\.")
_SYNC_DONE_FILE_RE = re.compile(r"Done with\s+(.+)\.")
_RAG_SCAN_RE = re.compile(
    r"RAG scan progress:\s*(\d+)\s*records scanned from\s*(\d+)\s*files,\s*(\d+)\s*pending\."
)
_RAG_EMBED_RE = re.compile(
    r"RAG update progress:\s*(\d+)/(\d+)\s*records\."
)
_SYNC_PLAN_LOADING_RE = re.compile(
    r"^Sync plan phase: loading store=(source|history)$"
)
_SYNC_PLAN_LOADED_RE = re.compile(
    r"^Sync plan phase: loaded store=(source|history) status=(\S+) records=(\d+) elapsed=([\d.]+)s loads=(\d+)$"
)
_SYNC_PLAN_QUERYING_RE = re.compile(
    r"^Sync plan phase: querying chunk=(\d+)/(\d+) file=(.*)$"
)
_SYNC_PLAN_RETRIEVING_RE = re.compile(
    r"^Sync plan phase: retrieving chunk=(\d+)/(\d+) file=(.*?) query_elapsed=([\d.]+)s retrieve_elapsed=([\d.]+)s hits=(\d+)$"
)
_SYNC_PLAN_FREEZING_RE = re.compile(
    r"^Sync plan phase: freezing chunks=(\d+)$"
)
_SYNC_PLAN_FROZEN_RE = re.compile(
    r"^Sync plan phase: frozen chunks=(\d+) load=([\d.]+)s query=([\d.]+)s retrieve=([\d.]+)s freeze=([\d.]+)s total=([\d.]+)s source_loads=(\d+) history_loads=(\d+)$"
)
_WORK_COPY_TOTAL_RE = re.compile(r"Work bootstrap copy progress:\s*0/(\d+)\s*files\.")
_WORK_COPY_PROGRESS_RE = re.compile(
    r"Work bootstrap copy progress:\s*(\d+)/(\d+)\s*files,\s*file=(.+)\."
)
_PROJECT_ANALYSIS_PROGRESS_PREFIX = "PROJECT_ANALYSIS_PROGRESS "
_PROJECT_ANALYSIS_STAGE_LABELS = {
    "label": "场景摘要",
    "route": "路线摘要",
    "brief": "项目摘要",
    "complete": "全部完成",
}
_WORKFLOW_ETA_MIN_ELAPSED_SECONDS = 5.0
_WORKFLOW_ETA_MIN_PROGRESS_UNITS = 2


def create_workflow_progress_state(kind: str) -> WorkflowProgressState | None:
    if kind == "sync_keywords":
        return WorkflowProgressState(
            kind=kind,
            label=SYNC_KEYWORD_COPY['scanning'],
            visible=True,
            indeterminate=True,
            status="preparing",
        )
    if kind == "work_bootstrap":
        return WorkflowProgressState(
            kind=kind,
            label="正在统计文件…",
            visible=True,
            indeterminate=True,
            status="preparing",
        )
    if kind == "project_analysis":
        return WorkflowProgressState(
            kind=kind,
            label=PROGRESS_DISPLAY_COPY["project_analysis_preparing"],
            visible=True,
            indeterminate=True,
            status="preparing",
        )
    if kind in {
        "source_index_build",
        "sync_translation",
        "sync_plan_preparation",
        "sync_requests",
        "sync_revision",
        "rag_bootstrap",
    }:
        return WorkflowProgressState(kind=kind)
    return None


def update_workflow_progress_from_line(
    line: str,
    state: WorkflowProgressState | None,
    *,
    now: float | None = None,
) -> WorkflowProgressState | None:
    text = line.strip()
    if state is None or not text:
        return state
    if state.kind == "source_index_build":
        return _with_progress_timing(state, _update_source_index_build_progress(text, state), now=now)
    if state.kind == "sync_translation":
        return _with_progress_timing(state, _update_sync_translation_progress(text, state), now=now)
    if state.kind == "sync_plan_preparation":
        updated = _update_sync_plan_preparation_progress(text, state)
        if updated is state:
            return state
        if updated.indeterminate or updated.plan_phase not in {"querying", "retrieving"}:
            return updated
        return _with_progress_timing(state, updated, now=now)
    if state.kind == "sync_requests":
        return _with_progress_timing(state, _update_sync_request_progress(text, state), now=now)
    if state.kind == "sync_revision":
        match = _REVISION_SAVED_RE.fullmatch(text)
        if match:
            saved, total, resumed = map(int, match.groups())
            return replace(
                state,
                current=saved,
                total=total,
                visible=True,
                status="running",
                label=SYNC_REVISION_COPY['saved'].format(current=saved, total=total),
                facts=(SYNC_REVISION_COPY['resumed'].format(count=resumed),),
            )
        return state
    if state.kind == "project_analysis":
        return _with_progress_timing(state, _update_project_analysis_progress(text, state), now=now)
    if state.kind == "sync_keywords":
        return _update_keyword_progress(text, state)
    if state.kind == "rag_bootstrap":
        return _with_progress_timing(state, _update_rag_bootstrap_progress(text, state), now=now)
    if state.kind == "work_bootstrap":
        return _with_progress_timing(state, _update_work_bootstrap_progress(text, state), now=now)
    return state


def _update_source_index_build_progress(
    text: str,
    state: WorkflowProgressState,
) -> WorkflowProgressState:
    match = _SOURCE_INDEX_BUILD_TOTAL_RE.search(text)
    if match:
        total = int(match.group(1))
        return replace(
            state,
            current=0,
            total=total,
            label=f"检索原文索引 0/{total}",
            facts=("正在为批量包检索相关原文…",),
            visible=True,
            status="running",
        )

    match = _SOURCE_INDEX_BUILD_PROGRESS_RE.search(text)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        file_name = match.group(3).strip()
        chunk = match.group(4).strip()
        return replace(
            state,
            current=current,
            total=total,
            label=f"检索原文索引 {current}/{total}",
            facts=(f"当前文件：{file_name}", f"当前分块：{chunk}"),
            visible=True,
            status="running",
        )

    match = _SOURCE_INDEX_BUILD_COMPLETE_RE.search(text)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        return replace(
            state,
            current=current,
            total=total,
            label=f"检索原文索引 {current}/{total}",
            facts=("原文索引检索完成。",),
            visible=True,
            status="completed",
        )
    return state


def _update_project_analysis_progress(
    text: str,
    state: WorkflowProgressState,
) -> WorkflowProgressState:
    if not text.startswith(_PROJECT_ANALYSIS_PROGRESS_PREFIX):
        return state
    try:
        event = json.loads(text[len(_PROJECT_ANALYSIS_PROGRESS_PREFIX) :])
    except json.JSONDecodeError:
        return state
    if not isinstance(event, dict):
        return state
    stage = str(event.get("stage") or "").strip()
    stage_label = _PROJECT_ANALYSIS_STAGE_LABELS.get(stage, "生成中")
    try:
        total = max(0, int(event.get("total") or 0))
    except (TypeError, ValueError):
        total = 0
    try:
        completed = max(0, int(event.get("completed") or 0))
    except (TypeError, ValueError):
        completed = 0
    try:
        resumed = max(0, int(event.get("resumed_responses") or 0))
    except (TypeError, ValueError):
        resumed = 0

    facts: tuple[str, ...] = ()
    if resumed > 0:
        facts = (PROJECT_ANALYSIS_COPY["resumed_responses"].format(count=resumed),)

    if total <= 0:
        return replace(
            state,
            current=0,
            total=0,
            label=f"{stage_label}…",
            facts=facts,
            visible=True,
            indeterminate=True,
            status="preparing",
        )
    current = min(completed, total)
    return replace(
        state,
        current=current,
        total=total,
        label=f"{stage_label} {current}/{total}",
        facts=facts,
        visible=True,
        indeterminate=False,
        status="completed" if stage == "complete" else "running",
    )


def _update_keyword_progress(text: str, state: WorkflowProgressState) -> WorkflowProgressState:
    match = _KEYWORD_QUEUE_RE.match(text)
    if match:
        total, reused, pending, failed, incomplete = map(int, match.groups())
        updated = replace(
            state, current=0, total=pending, visible=True, indeterminate=pending == 0,
            keyword_queue_known=True, keyword_task_total=total,
            keyword_restored_records=reused, keyword_queue_failed=failed,
            keyword_queue_incomplete=incomplete,
            label=_keyword_pending_label(0, pending),
            status="preparing" if pending == 0 else "running",
        )
        return replace(updated, facts=_keyword_record_facts(updated))
    match = _KEYWORD_PENDING_PROGRESS_RE.match(text)
    if match and state.keyword_queue_known:
        current, total = map(int, match.groups())
        if total != state.total:
            return state
        current = min(max(current, state.current), total)
        updated = replace(
            state,
            current=current,
            label=_keyword_pending_label(current, total),
            status="running",
        )
        return replace(updated, facts=_keyword_record_facts(updated))
    match = _KEYWORD_SAVED_RE.match(text)
    if match:
        saved, total, loaded = map(int, match.groups())
        if state.keyword_queue_known:
            updated = replace(
                state,
                keyword_saved_records=saved,
                keyword_loaded_records=loaded,
                status="running",
            )
            return replace(updated, facts=_keyword_record_facts(updated))
        # Historical rows include failures. Advance this pass only when the
        # active request has finished and its replacement record is durable.
        current = min(state.keyword_request_index, total)
        updated = replace(
            state, current=current, total=total, visible=True, indeterminate=False,
            keyword_saved_records=saved, keyword_loaded_records=loaded,
            label=SYNC_KEYWORD_COPY['processed'].format(current=current, total=total),
            status="running",
        )
        return replace(updated, facts=_keyword_record_facts(updated))
    match = _SYNC_REQUEST_PROGRESS_RE.match(text)
    if match:
        index, total, key = match.groups()
        updated = replace(
            state, keyword_request_index=int(index), total=int(total),
            visible=True, indeterminate=False,
            label=(_keyword_pending_label(state.current, state.total) if state.keyword_queue_known
                   else SYNC_KEYWORD_COPY['processed'].format(current=state.current, total=total)),
            status="running",
        )
        return replace(updated, facts=(
            *_keyword_record_facts(updated), SYNC_KEYWORD_COPY['current_request'].format(key=key),
        ))
    match = _KEYWORD_PHASE_RE.match(text)
    if match:
        phase, key = match.groups()
        if phase == "waiting":
            return replace(
                state,
                status="waiting",
                remaining_seconds=None,
                label=strip_progress_eta_suffix(state.label),
                facts=(*_keyword_record_facts(state), f"{SYNC_KEYWORD_COPY[phase]}：{key}"),
            )
        return replace(
            state,
            status="running",
            facts=(*_keyword_record_facts(state), f"{SYNC_KEYWORD_COPY[phase]}：{key}"),
        )
    return state


def _keyword_pending_label(current: int, total: int) -> str:
    if not total:
        return SYNC_KEYWORD_COPY['exporting_restored']
    return SYNC_KEYWORD_COPY['pending_processed'].format(
        current=current, total=total, percent=100 * current / total)


def _keyword_record_facts(state: WorkflowProgressState) -> tuple[str, ...]:
    facts: list[str] = []
    total = state.keyword_task_total if state.keyword_queue_known else state.total
    if state.keyword_queue_known:
        facts.extend((
            SYNC_KEYWORD_COPY['task_total'].format(count=total),
            SYNC_KEYWORD_COPY['restored_valid'].format(count=state.keyword_restored_records),
            SYNC_KEYWORD_COPY['queue_composition'].format(
                failed=state.keyword_queue_failed, incomplete=state.keyword_queue_incomplete,
                missing=max(0, state.total - state.keyword_queue_failed - state.keyword_queue_incomplete)),
        ))
    if total:
        facts.append(SYNC_KEYWORD_COPY['saved_records'].format(
            current=state.keyword_saved_records, total=total))
    if state.keyword_loaded_records:
        facts.append(SYNC_KEYWORD_COPY['resumed'].format(count=state.keyword_loaded_records))
    return tuple(facts)


def _update_sync_request_progress(
    text: str,
    state: WorkflowProgressState,
) -> WorkflowProgressState:
    match = _SYNC_REQUEST_PROGRESS_RE.search(text)
    if not match:
        return state
    current = int(match.group(1))
    total = int(match.group(2))
    key = match.group(3).strip()
    return replace(
        state,
        current=current,
        total=total,
        label=f"请求 {current}/{total}",
        facts=(f"当前请求：{key}",),
        visible=True,
    )


def _update_sync_translation_progress(
    text: str,
    state: WorkflowProgressState,
) -> WorkflowProgressState:
    match = _SYNC_FILES_TOTAL_RE.search(text)
    if match:
        file_total = int(match.group(1))
        if file_total <= 0:
            return replace(state, visible=False)
        return replace(
            state,
            current=0,
            total=file_total,
            label=f"文件 0/{file_total}",
            facts=(),
            visible=True,
            file_done=0,
            file_total=file_total,
            current_file="",
            current_file_done=0,
            current_file_total=0,
        )

    match = _SYNC_PROCESSING_FILE_RE.search(text)
    if match:
        current_file = match.group(1).strip()
        return replace(
            state,
            current=state.file_done,
            total=max(state.file_total, 1),
            label=f"正在处理 {current_file}",
            facts=(f"文件：{_current_file_index(state)}/{state.file_total}",)
            if state.file_total
            else (),
            visible=True,
            current_file=current_file,
            current_file_done=0,
            current_file_total=0,
        )

    match = _SYNC_FOUND_LINES_RE.search(text)
    if match:
        total = int(match.group(1))
        return replace(
            state,
            current=0,
            total=max(total, 1),
            label=f"{state.current_file or '当前文件'} 0/{total}",
            facts=(f"文件：{_current_file_index(state)}/{state.file_total}",)
            if state.file_total
            else (),
            visible=total > 0,
            current_file_done=0,
            current_file_total=total,
        )

    match = _SYNC_TRANSLATED_ITEMS_RE.search(text)
    if match:
        translated = int(match.group(1))
        total = state.current_file_total or int(match.group(2))
        current_done = min(total, state.current_file_done + max(translated, 0))
        return replace(
            state,
            current=current_done,
            total=max(total, 1),
            label=f"{state.current_file or '当前文件'} {current_done}/{total}",
            facts=(f"文件：{_current_file_index(state)}/{state.file_total}",)
            if state.file_total
            else (),
            visible=True,
            current_file_done=current_done,
            current_file_total=total,
        )

    match = _SYNC_DONE_FILE_RE.search(text)
    if match:
        file_done = min(
            state.file_total or state.file_done + 1,
            state.file_done + 1,
        )
        label = (
            f"文件 {file_done}/{state.file_total}"
            if state.file_total
            else f"已完成 {file_done} 个文件"
        )
        return replace(
            state,
            current=file_done,
            total=max(state.file_total, 1),
            label=label,
            facts=(),
            visible=True,
            file_done=file_done,
            current_file="",
            current_file_done=0,
            current_file_total=0,
        )

    if "No new lines to translate." in text and state.current_file:
        file_done = min(
            state.file_total or state.file_done + 1,
            state.file_done + 1,
        )
        label = (
            f"文件 {file_done}/{state.file_total}"
            if state.file_total
            else f"已完成 {file_done} 个文件"
        )
        return replace(
            state,
            current=file_done,
            total=max(state.file_total, 1),
            label=label,
            facts=(f"无新增内容：{state.current_file}",),
            visible=True,
            file_done=file_done,
            current_file="",
            current_file_done=0,
            current_file_total=0,
        )

    return state


def _sync_plan_store_label(store_kind: str) -> str:
    return "历史记忆库" if store_kind == "history" else "原文索引"


def _sync_plan_facts(
    state: WorkflowProgressState,
    *,
    extra: tuple[str, ...] = (),
) -> tuple[str, ...]:
    facts: list[str] = list(extra)
    if (
        state.plan_load_seconds
        or state.plan_query_seconds
        or state.plan_retrieve_seconds
        or state.plan_freeze_seconds
        or state.plan_total_seconds
    ):
        facts.append(
            f"阶段耗时：加载 {state.plan_load_seconds:.2f}s · "
            f"查询 {state.plan_query_seconds:.2f}s · "
            f"检索 {state.plan_retrieve_seconds:.2f}s · "
            f"冻结 {state.plan_freeze_seconds:.2f}s"
        )
    if state.plan_source_loads or state.plan_history_loads:
        facts.append(
            f"索引加载：原文 {state.plan_source_loads} 次 / 历史 {state.plan_history_loads} 次"
        )
    if state.plan_hits_total:
        facts.append(f"累计命中：{state.plan_hits_total} 条")
    return tuple(facts)


def _update_sync_plan_preparation_progress(
    text: str,
    state: WorkflowProgressState,
) -> WorkflowProgressState:
    match = _SYNC_PLAN_LOADING_RE.match(text)
    if match:
        store_label = _sync_plan_store_label(match.group(1))
        return replace(
            state,
            plan_phase="loading",
            current=0,
            total=0,
            indeterminate=True,
            visible=True,
            status="preparing",
            label=f"正在加载{store_label}…",
            facts=_sync_plan_facts(state, extra=(f"正在校验并加载{store_label}",)),
        )

    match = _SYNC_PLAN_LOADED_RE.match(text)
    if match:
        store_kind = match.group(1)
        store_status = match.group(2)
        records = int(match.group(3))
        elapsed = float(match.group(4))
        loads = int(match.group(5))
        store_label = _sync_plan_store_label(store_kind)
        source_loads = loads if store_kind == "source" else state.plan_source_loads
        history_loads = loads if store_kind == "history" else state.plan_history_loads
        updated = replace(
            state,
            plan_phase="loaded",
            current=0,
            total=0,
            indeterminate=True,
            visible=True,
            status="preparing",
            plan_load_seconds=state.plan_load_seconds + elapsed,
            plan_source_loads=source_loads,
            plan_history_loads=history_loads,
            label=f"{store_label}已就绪（{records} 条，{elapsed:.2f}s）"
            if store_status == "ready"
            else f"{store_label}状态：{store_status}",
        )
        return replace(
            updated,
            facts=_sync_plan_facts(
                updated,
                extra=(f"{store_label}：{store_status}（{records} 条，加载 {loads} 次）",),
            ),
        )

    match = _SYNC_PLAN_QUERYING_RE.match(text)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        file_name = match.group(3).strip()
        updated = replace(
            state,
            plan_phase="querying",
            current=max(0, min(current - 1, total)),
            total=total,
            indeterminate=total <= 0,
            visible=True,
            status="running",
            current_file=file_name,
            label=f"查询向量 {current}/{total}",
        )
        extra = (f"当前文件：{file_name}",) if file_name else ()
        return replace(updated, facts=_sync_plan_facts(updated, extra=extra))

    match = _SYNC_PLAN_RETRIEVING_RE.match(text)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        file_name = match.group(3).strip()
        query_elapsed = float(match.group(4))
        retrieve_elapsed = float(match.group(5))
        hits = int(match.group(6))
        updated = replace(
            state,
            plan_phase="retrieving",
            current=max(0, min(current, total)),
            total=total,
            indeterminate=total <= 0,
            visible=True,
            status="running",
            current_file=file_name,
            plan_query_seconds=state.plan_query_seconds + query_elapsed,
            plan_retrieve_seconds=state.plan_retrieve_seconds + retrieve_elapsed,
            plan_hits_total=state.plan_hits_total + hits,
            label=f"检索上下文 {current}/{total}",
        )
        extra = (f"当前文件：{file_name}",) if file_name else ()
        return replace(updated, facts=_sync_plan_facts(updated, extra=extra))

    match = _SYNC_PLAN_FREEZING_RE.match(text)
    if match:
        chunks = int(match.group(1))
        return replace(
            state,
            plan_phase="freezing",
            current=chunks,
            total=chunks,
            indeterminate=True,
            visible=True,
            status="preparing",
            label=f"正在校验并冻结计划（{chunks} 组）…",
            facts=_sync_plan_facts(state),
        )

    match = _SYNC_PLAN_FROZEN_RE.match(text)
    if match:
        chunks = int(match.group(1))
        load_s = float(match.group(2))
        query_s = float(match.group(3))
        retrieve_s = float(match.group(4))
        freeze_s = float(match.group(5))
        total_s = float(match.group(6))
        source_loads = int(match.group(7))
        history_loads = int(match.group(8))
        updated = replace(
            state,
            plan_phase="frozen",
            current=chunks,
            total=chunks,
            indeterminate=chunks <= 0,
            visible=True,
            status="preparing",
            plan_load_seconds=load_s,
            plan_query_seconds=query_s,
            plan_retrieve_seconds=retrieve_s,
            plan_freeze_seconds=freeze_s,
            plan_total_seconds=total_s,
            plan_source_loads=source_loads,
            plan_history_loads=history_loads,
            label=f"计划已冻结（{chunks} 组，耗时 {total_s:.2f}s）",
        )
        return replace(
            updated,
            facts=_sync_plan_facts(updated, extra=(f"总准备耗时：{total_s:.2f}s",)),
        )

    return state


def _update_rag_bootstrap_progress(
    text: str,
    state: WorkflowProgressState,
) -> WorkflowProgressState:
    match = _RAG_SCAN_RE.search(text)
    if match:
        scanned = int(match.group(1))
        files = int(match.group(2))
        pending = int(match.group(3))
        if pending <= 0:
            return replace(
                state,
                current=scanned,
                total=max(scanned, 1),
                label="记忆库无需更新",
                facts=(f"扫描记录：{scanned}", f"扫描文件：{files}"),
                visible=True,
            )
        return replace(
            state,
            current=0,
            total=pending,
            label=f"记忆库待写入 0/{pending}",
            facts=(f"扫描记录：{scanned}", f"扫描文件：{files}"),
            visible=True,
        )

    match = _RAG_EMBED_RE.search(text)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        return replace(
            state,
            current=current,
            total=max(total, 1),
            label=f"更新记忆库 {current}/{total}",
            facts=state.facts,
            visible=True,
        )
    return state


def _update_work_bootstrap_progress(
    text: str,
    state: WorkflowProgressState,
) -> WorkflowProgressState:
    match = _WORK_COPY_TOTAL_RE.search(text)
    if match:
        total = int(match.group(1))
        return replace(
            state,
            current=0,
            total=max(total, 1),
            label=f"复制文件 0/{total}",
            visible=total > 0,
            indeterminate=False,
        )

    match = _WORK_COPY_PROGRESS_RE.search(text)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        file_name = match.group(3).strip()
        return replace(
            state,
            current=current,
            total=max(total, 1),
            label=f"复制文件 {current}/{total}",
            facts=(f"当前文件：{file_name}",),
            visible=True,
            indeterminate=False,
            status="running",
        )
    return state


def _with_progress_timing(
    previous: WorkflowProgressState,
    updated: WorkflowProgressState,
    *,
    now: float | None = None,
) -> WorkflowProgressState:
    if updated is previous:
        return updated
    if not updated.visible or updated.indeterminate or updated.total <= 0:
        return replace(
            updated,
            started_at=None,
            last_sample_at=None,
            last_sample_current=updated.current,
            seconds_per_unit=None,
            remaining_seconds=None,
        )

    if now is None:
        now = time.monotonic()

    current = min(max(updated.current, 0), max(updated.total, 1))
    total = max(updated.total, 1)
    same_series = (
        previous.visible
        and not previous.indeterminate
        and previous.total == updated.total
        and previous.current <= current
    )
    started_at = previous.started_at if same_series and previous.started_at is not None else now
    last_sample_at = previous.last_sample_at if same_series else None
    last_sample_current = previous.last_sample_current if same_series else 0
    seconds_per_unit = previous.seconds_per_unit if same_series else None

    if current <= 0:
        return replace(
            updated,
            started_at=started_at,
            last_sample_at=None,
            last_sample_current=0,
            seconds_per_unit=None,
            remaining_seconds=None,
        )

    if current >= total:
        return replace(
            updated,
            started_at=started_at,
            last_sample_at=now,
            last_sample_current=current,
            remaining_seconds=0,
        )

    delta_units = current - last_sample_current
    if last_sample_at is not None and delta_units > 0:
        delta_seconds = now - last_sample_at
        if delta_seconds > 0:
            sample_rate = delta_seconds / delta_units
            seconds_per_unit = (
                sample_rate
                if seconds_per_unit is None
                else seconds_per_unit * 0.6 + sample_rate * 0.4
            )
        last_sample_at = now
        last_sample_current = current
    elif last_sample_at is None:
        last_sample_at = now
        last_sample_current = current

    elapsed = now - started_at if started_at is not None else 0
    if (
        seconds_per_unit is None
        and current >= _WORKFLOW_ETA_MIN_PROGRESS_UNITS
        and elapsed >= _WORKFLOW_ETA_MIN_ELAPSED_SECONDS
    ):
        seconds_per_unit = elapsed / current

    remaining_seconds = None
    label = updated.label
    if updated.status not in {"", "running"}:
        return replace(
            updated,
            label=strip_progress_eta_suffix(label),
            started_at=started_at,
            last_sample_at=last_sample_at,
            last_sample_current=last_sample_current,
            seconds_per_unit=seconds_per_unit,
            remaining_seconds=None,
        )
    if seconds_per_unit is not None:
        remaining_seconds = max(0, int((total - current) * seconds_per_unit + 0.5))
        if remaining_seconds > 0:
            label = f"{label} · {format_remaining_duration_zh(remaining_seconds)}"

    return replace(
        updated,
        label=label,
        started_at=started_at,
        last_sample_at=last_sample_at,
        last_sample_current=last_sample_current,
        seconds_per_unit=seconds_per_unit,
        remaining_seconds=remaining_seconds,
    )


def _current_file_index(state: WorkflowProgressState) -> int:
    if state.file_total <= 0:
        return 0
    return min(state.file_total, state.file_done + 1)
