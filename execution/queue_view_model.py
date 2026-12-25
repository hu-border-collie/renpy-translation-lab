"""Pure Qt-free view model for queue status, metrics, costs, and allowed actions (#721).

Shared identically by ``QueueService.status()`` (CLI ``queue-status --output json``)
and the GUI Task Center so labels, separated metric buckets, unknown-cost formatting,
and available actions stay strictly consistent across CLI and GUI.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from execution.queue_contracts import (
    TERMINAL_JOB_STATUSES,
    ItemStatus,
    JobStatus,
    QueueMode,
    StageStatus,
)

UNKNOWN_LABEL = "未知"

MODE_LABELS: dict[str, str] = {
    QueueMode.PREPARE_ONLY.value: "仅预处理",
    QueueMode.TRANSLATE_ONLY.value: "仅翻译",
    QueueMode.PREPARE_AND_TRANSLATE.value: "预处理 + 翻译",
    QueueMode.CHECK_ONLY.value: "仅检查",
}

JOB_STATUS_LABELS: dict[str, str] = {
    JobStatus.PENDING.value: "待启动",
    JobStatus.RUNNING.value: "运行中",
    JobStatus.PAUSE_REQUESTED.value: "正在暂停",
    JobStatus.PAUSED.value: "已暂停",
    JobStatus.STOP_REQUESTED.value: "正在停止",
    JobStatus.STOPPED.value: "已停止",
    JobStatus.COMPLETED.value: "已完成",
    JobStatus.COMPLETED_WITH_ERRORS.value: "完成（含错误）",
    JobStatus.FAILED.value: "失败",
}

ITEM_STATUS_LABELS: dict[str, str] = {
    ItemStatus.PENDING.value: "待执行",
    ItemStatus.RUNNING.value: "执行中",
    ItemStatus.SUCCEEDED.value: "成功",
    ItemStatus.FAILED.value: "失败",
    ItemStatus.BLOCKED.value: "已阻断",
    ItemStatus.SKIPPED.value: "已跳过",
    ItemStatus.STOPPED.value: "已停止",
}

STAGE_STATUS_LABELS: dict[str, str] = {
    StageStatus.PENDING.value: "待执行",
    StageStatus.RUNNING.value: "执行中",
    StageStatus.SUCCEEDED.value: "成功",
    StageStatus.FAILED.value: "失败",
    StageStatus.BLOCKED.value: "已阻断",
    StageStatus.SKIPPED.value: "已跳过",
    StageStatus.STOPPED.value: "已停止",
}

STAGE_NAME_LABELS: dict[str, str] = {
    "prepare": "预处理",
    "translate": "翻译",
    "check": "检查",
}

ACTION_LABELS: dict[str, str] = {
    "start": "启动",
    "pause": "暂停",
    "resume": "继续",
    "stop": "停止",
    "retry_failed": "重试失败项",
    "move_up": "上移",
    "move_down": "下移",
    "skip": "跳过此项",
    "retry": "重试此项",
}

_TERMINAL_JOB_VALUES = frozenset(s.value for s in TERMINAL_JOB_STATUSES)
_RETRYABLE_ITEM_VALUES = frozenset({ItemStatus.FAILED.value, ItemStatus.BLOCKED.value})
_SKIPPABLE_ITEM_VALUES = frozenset(
    {ItemStatus.PENDING.value, ItemStatus.FAILED.value, ItemStatus.BLOCKED.value}
)


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_dict(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def format_cost_value(
    value: float | None,
    *,
    currency: str = "USD",
    unknown_label: str = UNKNOWN_LABEL,
) -> str:
    """Format a known monetary cost; never render unknown (``None``) as zero."""
    parsed = _as_float(value)
    if parsed is None:
        return unknown_label
    cur = str(currency or "USD").strip().upper()
    if cur == "USD":
        return f"${parsed:.4f}"
    return f"{parsed:.4f} {cur}"


def format_cost_range(
    min_usd: float | None,
    max_usd: float | None,
    *,
    currency: str = "USD",
    unknown_label: str = UNKNOWN_LABEL,
) -> str:
    """Format an estimated cost or range; never render unknown values as zero."""
    lo = _as_float(min_usd)
    hi = _as_float(max_usd)
    if lo is None and hi is None:
        return unknown_label
    if lo is None:
        return format_cost_value(hi, currency=currency, unknown_label=unknown_label)
    if hi is None or abs(hi - lo) < 1e-9:
        return format_cost_value(lo, currency=currency, unknown_label=unknown_label)
    if lo > hi:
        lo, hi = hi, lo
    return (
        f"{format_cost_value(lo, currency=currency, unknown_label=unknown_label)}"
        f"–{format_cost_value(hi, currency=currency, unknown_label=unknown_label)}"
    )


def format_count_value(value: int | None, *, unknown_label: str = "—") -> str:
    """Format a nullable integer counter without conflating unknown with zero."""
    parsed = _as_int(value)
    return unknown_label if parsed is None else str(parsed)


def mode_label(mode: str) -> str:
    raw = str(mode or "").strip()
    return MODE_LABELS.get(raw, raw or UNKNOWN_LABEL)


def job_status_label(status: str) -> str:
    raw = str(status or "").strip()
    return JOB_STATUS_LABELS.get(raw, raw or UNKNOWN_LABEL)


def item_status_label(status: str) -> str:
    raw = str(status or "").strip()
    return ITEM_STATUS_LABELS.get(raw, raw or UNKNOWN_LABEL)


def stage_status_label(status: str) -> str:
    raw = str(status or "").strip()
    return STAGE_STATUS_LABELS.get(raw, raw or UNKNOWN_LABEL)


def stage_name_label(stage_name: str) -> str:
    raw = str(stage_name or "").strip()
    return STAGE_NAME_LABELS.get(raw, raw or UNKNOWN_LABEL)


def allowed_job_actions(snapshot: Mapping[str, Any]) -> dict[str, bool]:
    """Compute available job-level queue actions matching ``QueueStore`` rules."""
    status = str(snapshot.get("status") or "").strip()
    items = snapshot.get("items") if isinstance(snapshot.get("items"), Sequence) else ()
    has_retryable = any(
        isinstance(it, Mapping) and str(it.get("status") or "") in _RETRYABLE_ITEM_VALUES
        for it in items
    )
    if not items and isinstance(snapshot.get("counts"), Mapping):
        counts = snapshot["counts"]
        has_retryable = int(counts.get("failed") or 0) + int(counts.get("blocked") or 0) > 0
    is_terminal = status in _TERMINAL_JOB_VALUES
    return {
        "start": status == JobStatus.PENDING.value,
        "pause": status in {JobStatus.PENDING.value, JobStatus.RUNNING.value},
        "resume": status in {JobStatus.PAUSED.value, JobStatus.PAUSE_REQUESTED.value},
        "stop": (not is_terminal) and status != JobStatus.STOP_REQUESTED.value,
        "retry_failed": (
            status not in {JobStatus.STOPPED.value, JobStatus.STOP_REQUESTED.value}
            and has_retryable
        ),
    }


def allowed_item_actions(
    snapshot: Mapping[str, Any],
    item: Mapping[str, Any],
) -> dict[str, bool]:
    """Compute available item-level queue actions matching ``QueueStore`` rules."""
    job_status = str(snapshot.get("status") or "").strip()
    item_status = str(item.get("status") or "").strip()
    item_id = str(item.get("item_id") or "").strip()
    items = snapshot.get("items") if isinstance(snapshot.get("items"), Sequence) else ()
    pending_ids = [
        str(it.get("item_id") or "").strip()
        for it in items
        if isinstance(it, Mapping) and str(it.get("status") or "") == ItemStatus.PENDING.value
    ]
    can_reorder = (
        job_status not in _TERMINAL_JOB_VALUES
        and item_status == ItemStatus.PENDING.value
        and item_id in pending_ids
    )
    pending_index = pending_ids.index(item_id) if can_reorder else -1
    return {
        "move_up": can_reorder and pending_index > 0,
        "move_down": can_reorder and 0 <= pending_index < len(pending_ids) - 1,
        "skip": item_status in _SKIPPABLE_ITEM_VALUES,
        "retry": (
            job_status not in {JobStatus.STOPPED.value, JobStatus.STOP_REQUESTED.value}
            and item_status in _RETRYABLE_ITEM_VALUES
        ),
    }


def _extract_stage_map(item: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    stages = item.get("stages") if isinstance(item.get("stages"), Sequence) else ()
    out: dict[str, Mapping[str, Any]] = {}
    for st in stages:
        if isinstance(st, Mapping):
            name = str(st.get("stage_name") or "").strip()
            if name:
                out[name] = st
    return out


def _check_conclusion_label(check_conclusion: Mapping[str, Any]) -> str:
    check_status = str(check_conclusion.get("check_status") or "").strip().lower()
    gate = _as_dict(check_conclusion.get("writeback_gate"))
    decision = str(gate.get("decision") or "").strip().lower()
    if not check_status and not decision:
        return "未检查"
    if check_status == "unknown" and not decision:
        return "未检查"
    status_text = {
        "passed": "通过",
        "ok": "通过",
        "allow": "通过",
        "warn": "通过（有告警）",
        "warning": "通过（有告警）",
        "blocked": "阻断",
        "failed": "失败",
        "error": "失败",
    }.get(check_status, check_status or "已检查")
    if decision == "allow":
        return f"{status_text} · 允许写回（未执行）"
    if decision == "deny":
        return f"{status_text} · 禁止写回"
    return status_text


def summarize_item_metrics(
    item: Mapping[str, Any],
    *,
    job_snapshot: Mapping[str, Any] | None = None,
    job_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build separated display metrics and allowed actions for one queue item."""
    snap = job_snapshot if isinstance(job_snapshot, Mapping) else {}
    opts = job_options if isinstance(job_options, Mapping) else _as_dict(snap.get("options"))
    stages = _extract_stage_map(item)
    prep_res = _as_dict(_as_dict(stages.get("prepare")).get("result"))
    tx_res = _as_dict(_as_dict(stages.get("translate")).get("result"))
    chk_res = _as_dict(_as_dict(stages.get("check")).get("result"))

    # Valid translations (prefer item-level aggregated view, then check/translate stage).
    vt = _as_dict(item.get("valid_translations"))
    if not vt:
        vt = _as_dict(chk_res.get("valid_translations")) or _as_dict(tx_res.get("valid_translations"))
    cc = _as_dict(item.get("check_conclusion")) or _as_dict(chk_res.get("check_conclusion"))
    qw = _as_dict(item.get("quality_warnings")) or _as_dict(chk_res.get("quality_warnings"))

    progress = _as_dict(tx_res.get("progress"))
    prog_items = _as_dict(progress.get("items"))
    prog_usage = _as_dict(progress.get("usage"))
    tx_action = str(tx_res.get("action") or "").strip()

    accepted_items = _as_int(vt.get("accepted_items"))
    if accepted_items is None:
        accepted_items = _as_int(prog_items.get("accepted"))
    expected_items = _as_int(vt.get("expected_items"))
    if expected_items is None:
        expected_items = _as_int(prog_items.get("expected"))
    unresolved_items = _as_int(vt.get("unresolved_items"))
    if unresolved_items is None:
        unresolved_items = _as_int(prog_items.get("unresolved"))
    unknown_items = _as_int(vt.get("outcome_unknown_items"))

    # Separate this-round processed vs history reused.
    this_round_processed: int | None = None
    history_reused: int | None = None
    if tx_res:
        if tx_action.startswith("adopted_existing_"):
            this_round_processed = 0
            history_reused = accepted_items if accepted_items is not None else 0
        elif tx_action == "skipped_no_pending_work":
            this_round_processed = 0
            history_reused = 0
        elif tx_action in {"started_new_run", "resumed_existing_run"} or bool(
            tx_res.get("model_calls_dispatched")
        ):
            this_round_processed = accepted_items
            history_reused = 0
        elif tx_action.startswith("blocked_"):
            this_round_processed = 0
            history_reused = 0

    prep_reuse = _as_dict(prep_res.get("artifact_reuse"))
    reused_steps = prep_reuse.get("reused_steps")
    prepare_reused_steps = len(reused_steps) if isinstance(reused_steps, Sequence) and not isinstance(reused_steps, (str, bytes)) else 0

    # Valid results (separate from check conclusion).
    valid_results: int | None = None
    if vt:
        vc = _as_int(vt.get("valid_count"))
        valid_results = vc if vc is not None else accepted_items

    # Failed count (separate from unfinished).
    failed_count: int | None = None
    if vt:
        fc = _as_int(vt.get("failed_count"))
        if fc is not None:
            failed_count = fc
    if failed_count is None and str(item.get("status") or "") in {ItemStatus.FAILED.value, ItemStatus.BLOCKED.value}:
        failed_count = 1 if (not vt) else 0

    # Unfinished count (unresolved + outcome_unknown).
    unfinished_count: int | None = None
    if unresolved_items is not None or unknown_items is not None:
        unfinished_count = (unresolved_items or 0) + (unknown_items or 0)
    elif str(item.get("status") or "") in {ItemStatus.PENDING.value, ItemStatus.RUNNING.value}:
        if expected_items is not None and accepted_items is not None:
            unfinished_count = max(0, expected_items - accepted_items)

    # Costs: strictly separate actual vs estimate; never coerce None -> 0.0.
    cost_est = _as_dict(tx_res.get("cost_estimate")) or _as_dict(prep_res.get("cost_estimate"))
    currency = str(
        prog_usage.get("currency")
        or cost_est.get("currency")
        or opts.get("currency")
        or "USD"
    ).strip().upper() or "USD"

    actual_cost_usd = _as_float(prog_usage.get("actual_cost"))
    est_single = _as_float(prog_usage.get("estimated_cost"))
    est_min_usd = _as_float(cost_est.get("estimated_cost_min"))
    if est_min_usd is None:
        est_min_usd = _as_float(cost_est.get("min_cost_usd"))
    if est_min_usd is None:
        est_min_usd = est_single
    est_max_usd = _as_float(cost_est.get("estimated_cost_max"))
    if est_max_usd is None:
        est_max_usd = _as_float(cost_est.get("max_cost_usd"))
    if est_max_usd is None:
        est_max_usd = est_single

    billing_unknown_attempts = _as_int(prog_usage.get("billing_unknown_attempts")) or 0
    item_status = str(item.get("status") or "")
    current_stage = str(item.get("current_stage") or "")
    gate = _as_dict(cc.get("writeback_gate"))
    gate_decision = str(gate.get("decision") or "").strip().lower()
    check_status = str(cc.get("check_status") or "").strip().lower()
    q_total = _as_int(qw.get("quality_findings_count")) or 0
    q_warn = _as_int(qw.get("warning_count")) or 0
    q_block = _as_int(qw.get("blocker_count")) or 0

    return {
        "item_id": str(item.get("item_id") or ""),
        "position": int(item.get("position") or 0),
        "project_id": str(item.get("project_id") or ""),
        "project_key": str(item.get("project_key") or ""),
        "project_name": str(item.get("project_name") or item.get("project_id") or item.get("project_key") or ""),
        "project_root": str(item.get("project_root") or ""),
        "status": item_status,
        "status_label": item_status_label(item_status),
        "current_stage": current_stage,
        "current_stage_label": stage_name_label(current_stage),
        "readiness": str(item.get("readiness") or ""),
        "readiness_reason": str(item.get("readiness_reason") or ""),
        "active_run_id": str(item.get("active_run_id") or item.get("bound_run_id") or ""),
        "error_code": str(item.get("error_code") or ""),
        "error_message": str(item.get("error_message") or item.get("skip_reason") or ""),
        "this_round_processed": this_round_processed,
        "history_reused": history_reused,
        "prepare_reused_steps": prepare_reused_steps,
        "valid_results": valid_results,
        "failed_count": failed_count,
        "unfinished_count": unfinished_count,
        "expected_items": expected_items,
        "accepted_items": accepted_items,
        "check_conclusion": {
            "check_status": check_status,
            "writeback_gate_decision": gate_decision,
            "label": _check_conclusion_label(cc),
            "structural_blocker_count": _as_int(cc.get("structural_blocker_count")) or 0,
            "quality_findings_count": q_total,
            "quality_warning_count": q_warn,
            "quality_blocker_count": q_block,
            "writeback_executed": False,
        },
        "actual_cost_usd": actual_cost_usd,
        "actual_cost_display": format_cost_value(actual_cost_usd, currency=currency),
        "estimated_cost_min_usd": est_min_usd,
        "estimated_cost_max_usd": est_max_usd,
        "estimated_cost_display": format_cost_range(est_min_usd, est_max_usd, currency=currency),
        "currency": currency,
        "billing_unknown_attempts": billing_unknown_attempts,
        "total_tokens": _as_int(prog_usage.get("total_tokens")),
        "unacknowledged_outcome_unknown": list(item.get("unacknowledged_outcome_unknown") or ()),
        "has_unacknowledged_outcome_unknown": bool(item.get("unacknowledged_outcome_unknown")),
        "allowed_actions": allowed_item_actions(snap, item) if snap else {},
        "has_writeback_action": False,
    }


def _sum_optional_ints(values: Sequence[int | None]) -> tuple[int | None, bool]:
    known = [v for v in values if v is not None]
    if not known:
        return None, len(values) > 0
    return sum(known), len(known) < len(values)


def _sum_optional_floats(values: Sequence[float | None]) -> tuple[float | None, bool]:
    known = [v for v in values if v is not None]
    if not known:
        return None, len(values) > 0
    return sum(known), len(known) < len(values)


def summarize_job_overview(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregate a queue job snapshot into GUI/CLI-shared overview metrics & actions."""
    options = _as_dict(snapshot.get("options"))
    raw_items = snapshot.get("items") if isinstance(snapshot.get("items"), Sequence) else ()
    item_summaries = [
        summarize_item_metrics(it, job_snapshot=snapshot, job_options=options)
        for it in raw_items
        if isinstance(it, Mapping)
    ]

    this_round_total, this_round_incomplete = _sum_optional_ints(
        [it["this_round_processed"] for it in item_summaries]
    )
    history_reused_total, history_reused_incomplete = _sum_optional_ints(
        [it["history_reused"] for it in item_summaries]
    )
    valid_total, valid_incomplete = _sum_optional_ints(
        [it["valid_results"] for it in item_summaries]
    )
    failed_total, failed_incomplete = _sum_optional_ints(
        [it["failed_count"] for it in item_summaries]
    )
    unfinished_total, unfinished_incomplete = _sum_optional_ints(
        [it["unfinished_count"] for it in item_summaries]
    )

    actual_cost_total, actual_cost_incomplete = _sum_optional_floats(
        [it["actual_cost_usd"] for it in item_summaries]
    )
    est_min_total, est_min_incomplete = _sum_optional_floats(
        [it["estimated_cost_min_usd"] for it in item_summaries]
    )
    est_max_total, est_max_incomplete = _sum_optional_floats(
        [it["estimated_cost_max_usd"] for it in item_summaries]
    )

    currencies = {it["currency"] for it in item_summaries if it.get("currency")}
    currency = next(iter(currencies)) if len(currencies) == 1 else "USD"
    budget_usd = _as_float(options.get("budget_usd"))
    if budget_usd is not None and budget_usd <= 0:
        budget_usd = None

    checked_count = 0
    gate_allow_count = 0
    gate_deny_count = 0
    unchecked_count = 0
    quality_warnings_total = 0
    for it in item_summaries:
        cc = it["check_conclusion"]
        quality_warnings_total += int(cc.get("quality_warning_count") or 0)
        if cc.get("writeback_gate_decision") == "allow":
            checked_count += 1
            gate_allow_count += 1
        elif cc.get("writeback_gate_decision") == "deny":
            checked_count += 1
            gate_deny_count += 1
        elif cc.get("check_status") and cc.get("check_status") != "unknown":
            checked_count += 1
        else:
            unchecked_count += 1

    model_override = str(options.get("model_override") or "").strip()
    mode = str(snapshot.get("mode") or "").strip()
    status = str(snapshot.get("status") or "").strip()

    from execution.queue_policy import (
        BILLING_CATEGORY_LABELS,
        BILLING_CATEGORY_ORDER,
        PAUSE_CODE_LABELS,
    )

    ledger = _as_dict(snapshot.get("budget"))
    ledger_actual = _as_float(ledger.get("actual_usd"))
    ledger_reserved = _as_float(ledger.get("reserved_usd"))
    ledger_est_min = _as_float(ledger.get("estimated_min_usd"))
    ledger_est_max = _as_float(ledger.get("estimated_max_usd"))
    unknown_cost_entries = _as_int(ledger.get("unknown_cost_entries")) or 0
    unknown_outcome_entries = _as_int(ledger.get("unknown_outcome_entries")) or 0

    if ledger:
        currency = str(ledger.get("currency") or currency).strip().upper() or currency
        if ledger.get("actual_known_entries") or ledger_actual is not None:
            actual_cost_total = ledger_actual
            actual_cost_incomplete = unknown_cost_entries > 0 or unknown_outcome_entries > 0
        elif unknown_cost_entries > 0 or unknown_outcome_entries > 0:
            actual_cost_total = None
            actual_cost_incomplete = True
        if ledger_est_min is not None or ledger_est_max is not None:
            est_min_total = ledger_est_min
            est_max_total = ledger_est_max
            est_min_incomplete = False
            est_max_incomplete = False

    reserved_cost_usd = ledger_reserved if ledger_reserved is not None else 0.0
    remaining_budget_usd = _as_float(ledger.get("remaining_budget_usd")) if ledger else None
    if budget_usd is not None and not ledger and not actual_cost_incomplete and unknown_outcome_entries == 0:
        if actual_cost_total is not None:
            remaining_budget_usd = budget_usd - (actual_cost_total + reserved_cost_usd)

    actual_display = format_cost_value(actual_cost_total, currency=currency)
    if actual_cost_total is not None and actual_cost_incomplete:
        actual_display = f"{actual_display}（部分未知）"
    est_display = format_cost_range(est_min_total, est_max_total, currency=currency)
    if (est_min_total is not None or est_max_total is not None) and (est_min_incomplete or est_max_incomplete):
        est_display = f"{est_display}（部分未知）"
    reserved_display = format_cost_value(reserved_cost_usd, currency=currency)
    if budget_usd is None:
        remaining_display = "未设置"
    elif unknown_cost_entries > 0 or unknown_outcome_entries > 0 or remaining_budget_usd is None:
        remaining_display = "未知（无法保证）"
    else:
        remaining_display = format_cost_value(remaining_budget_usd, currency=currency)

    raw_by_cat = _as_dict(ledger.get("by_category"))
    by_category: dict[str, dict[str, Any]] = {}
    for cat_key in BILLING_CATEGORY_ORDER:
        cat_raw = _as_dict(raw_by_cat.get(cat_key))
        cat_cur = str(cat_raw.get("currency") or currency).strip().upper() or currency
        cat_act = _as_float(cat_raw.get("actual_usd"))
        cat_resv = _as_float(cat_raw.get("reserved_usd")) or 0.0
        cat_emin = _as_float(cat_raw.get("estimated_min_usd"))
        cat_emax = _as_float(cat_raw.get("estimated_max_usd"))
        by_category[cat_key] = {
            "category": cat_key,
            "label": BILLING_CATEGORY_LABELS.get(cat_key, cat_key),
            "actual_usd": cat_act,
            "actual_display": format_cost_value(cat_act, currency=cat_cur),
            "reserved_usd": cat_resv,
            "reserved_display": format_cost_value(cat_resv, currency=cat_cur),
            "estimated_min_usd": cat_emin,
            "estimated_max_usd": cat_emax,
            "estimated_display": format_cost_range(cat_emin, cat_emax, currency=cat_cur),
            "unknown_cost_entries": _as_int(cat_raw.get("unknown_cost_entries")) or 0,
            "unknown_outcome_entries": _as_int(cat_raw.get("unknown_outcome_entries")) or 0,
        }

    pause_code = str(snapshot.get("pause_code") or "").strip()
    if not pause_code and status in {JobStatus.PAUSED.value, JobStatus.PAUSE_REQUESTED.value}:
        pause_code = str(snapshot.get("error_code") or "").strip()
    pause_reason = str(snapshot.get("pause_reason") or "").strip()
    pause_label = PAUSE_CODE_LABELS.get(pause_code, pause_code)
    has_unacked_unknown = any(bool(it.get("has_unacknowledged_outcome_unknown")) for it in item_summaries)

    return {
        "job_id": str(snapshot.get("job_id") or ""),
        "mode": mode,
        "mode_label": mode_label(mode),
        "status": status,
        "status_label": job_status_label(status),
        "pause_code": pause_code,
        "pause_label": pause_label,
        "pause_reason": pause_reason,
        "has_unacknowledged_outcome_unknown": has_unacked_unknown,
        "model_override": model_override,
        "budget_usd": budget_usd,
        "budget_display": (
            format_cost_value(budget_usd, currency=currency)
            if budget_usd is not None
            else "未设置"
        ),
        "currency": currency,
        "budget_summary": {
            "budget_usd": budget_usd,
            "budget_display": (
                format_cost_value(budget_usd, currency=currency)
                if budget_usd is not None
                else "未设置"
            ),
            "actual_cost_usd": actual_cost_total,
            "actual_cost_display": actual_display,
            "reserved_cost_usd": reserved_cost_usd,
            "reserved_cost_display": reserved_display,
            "remaining_budget_usd": remaining_budget_usd,
            "remaining_budget_display": remaining_display,
            "estimated_cost_display": est_display,
            "unknown_cost_entries": unknown_cost_entries,
            "unknown_outcome_entries": unknown_outcome_entries,
            "by_category": by_category,
            "currency": currency,
        },
        "counts": dict(_as_dict(snapshot.get("counts"))),
        "totals": {
            "this_round_processed": this_round_total,
            "this_round_incomplete": this_round_incomplete,
            "history_reused": history_reused_total,
            "history_reused_incomplete": history_reused_incomplete,
            "valid_results": valid_total,
            "valid_incomplete": valid_incomplete,
            "failed_count": failed_total,
            "failed_incomplete": failed_incomplete,
            "unfinished_count": unfinished_total,
            "unfinished_incomplete": unfinished_incomplete,
            "actual_cost_usd": actual_cost_total,
            "actual_cost_incomplete": actual_cost_incomplete,
            "actual_cost_display": actual_display,
            "reserved_cost_usd": reserved_cost_usd,
            "reserved_cost_display": reserved_display,
            "remaining_budget_usd": remaining_budget_usd,
            "remaining_budget_display": remaining_display,
            "estimated_cost_min_usd": est_min_total,
            "estimated_cost_max_usd": est_max_total,
            "estimated_cost_incomplete": est_min_incomplete or est_max_incomplete,
            "estimated_cost_display": est_display,
            "prepare_reused_steps": sum(it["prepare_reused_steps"] for it in item_summaries),
            "billing_unknown_attempts": sum(it["billing_unknown_attempts"] for it in item_summaries),
        },
        "check_summary": {
            "checked_count": checked_count,
            "gate_allow_count": gate_allow_count,
            "gate_deny_count": gate_deny_count,
            "unchecked_count": unchecked_count,
            "quality_warnings_total": quality_warnings_total,
            "label": (
                f"已检查 {checked_count}（允许写回 {gate_allow_count} / 禁止 {gate_deny_count}）· 未检查 {unchecked_count}"
            ),
        },
        "allowed_actions": allowed_job_actions(snapshot),
        "items": item_summaries,
        "has_writeback_action": False,
    }
