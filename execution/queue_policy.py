"""Pure unified budget, billing-risk, and failure-recovery policy for the queue (#722, P6).

Zero Qt, zero SQLite, zero subprocess imports. Shared identically by the
worker pre-dispatch gate, recovery reconciliation, CLI output, and GUI Task Center.

Core invariants:
- Covers all four billing categories: ``translation``, ``keywords``,
  ``project_analysis``, and ``embedding``.
- Estimates never masquerade as actual spend (``actual_usd`` stays ``None``
  whenever provider usage/cost telemetry is absent).
- Unknown pricing, unknown prior spend, or unacknowledged ``outcome_unknown``
  attempts pause further billable dispatch whenever a job budget is active.
- Transient network / rate-limit errors retry with bounded exponential backoff
  **only** when safe (no unconfirmed billable dispatch).
- Insufficient balance / quota / budget exhaustion pauses the entire queue.
- Single-project prepare failures or snapshot mismatches isolate and continue.
- ``outcome_unknown`` always preserves evidence and requires explicit confirmation
  before re-dispatch.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Mapping, Sequence

from execution.queue_contracts import AttemptStatus

DEFAULT_MAX_SAFE_RETRIES = 2
DEFAULT_BACKOFF_BASE_SECONDS = 2.0
DEFAULT_BACKOFF_CAP_SECONDS = 30.0


class BillingCategory(str, Enum):
    """Distinct billable workload categories tracked by the queue ledger."""

    TRANSLATION = "translation"
    KEYWORDS = "keywords"
    PROJECT_ANALYSIS = "project_analysis"
    EMBEDDING = "embedding"


BILLING_CATEGORY_ORDER: tuple[str, ...] = (
    BillingCategory.TRANSLATION.value,
    BillingCategory.KEYWORDS.value,
    BillingCategory.PROJECT_ANALYSIS.value,
    BillingCategory.EMBEDDING.value,
)

BILLING_CATEGORY_LABELS: dict[str, str] = {
    BillingCategory.TRANSLATION.value: "正文翻译",
    BillingCategory.KEYWORDS.value: "术语提取",
    BillingCategory.PROJECT_ANALYSIS.value: "项目分析",
    BillingCategory.EMBEDDING.value: "Embedding",
}


def category_for_prepare_step(step_name: str) -> BillingCategory | None:
    """Map a P3 prepare step name to its queue billing category, or ``None`` if offline."""
    clean = str(step_name or "").strip().lower()
    if clean == "glossary_keywords":
        return BillingCategory.KEYWORDS
    if clean == "project_analysis_generate":
        return BillingCategory.PROJECT_ANALYSIS
    if clean in {"source_index", "rag"}:
        return BillingCategory.EMBEDDING
    return None


class QueuePauseCode(str, Enum):
    """Machine-readable queue-wide pause reasons."""

    BUDGET_EXCEEDED = "QUEUE_PAUSED_BUDGET_EXCEEDED"
    PRICING_UNKNOWN = "QUEUE_PAUSED_PRICING_UNKNOWN"
    COST_UNKNOWN = "QUEUE_PAUSED_COST_UNKNOWN"
    INSUFFICIENT_BALANCE = "QUEUE_PAUSED_INSUFFICIENT_BALANCE"
    OUTCOME_UNKNOWN = "QUEUE_PAUSED_OUTCOME_UNKNOWN"
    MANUAL = "QUEUE_PAUSED_MANUAL"


PAUSE_CODE_LABELS: dict[str, str] = {
    QueuePauseCode.BUDGET_EXCEEDED.value: "预算不足（含在途预留）",
    QueuePauseCode.PRICING_UNKNOWN.value: "价格未知，无法保证预算",
    QueuePauseCode.COST_UNKNOWN.value: "既有费用未知，无法保证剩余预算",
    QueuePauseCode.INSUFFICIENT_BALANCE.value: "账户余额或配额不足",
    QueuePauseCode.OUTCOME_UNKNOWN.value: "存在未确认的结果未知请求",
    QueuePauseCode.MANUAL.value: "已手动暂停",
}


class RecoveryDisposition(str, Enum):
    """Unified classification of a non-succeeded stage attempt."""

    ISOLATE_AND_CONTINUE = "isolate_and_continue"
    SAFE_RETRY_BACKOFF = "safe_retry_backoff"
    PAUSE_ALL_BUDGET_OR_BALANCE = "pause_all_budget_or_balance"
    BLOCK_OUTCOME_UNKNOWN = "block_outcome_unknown"


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_dict(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _positive_budget(options: Mapping[str, Any] | None) -> float | None:
    val = _as_float(_as_dict(options).get("budget_usd"))
    if val is None or val <= 0:
        return None
    return val


@dataclass(frozen=True)
class QueueRetryPolicy:
    """Bounded retry/backoff parameters for safe transient errors."""

    max_safe_retries: int = DEFAULT_MAX_SAFE_RETRIES
    backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS
    backoff_cap_seconds: float = DEFAULT_BACKOFF_CAP_SECONDS

    @classmethod
    def from_options(cls, options: Mapping[str, Any] | None) -> "QueueRetryPolicy":
        raw = _as_dict(_as_dict(options).get("retry_policy"))
        max_retries = _as_int(raw.get("max_safe_retries"))
        base = _as_float(raw.get("backoff_base_seconds"))
        cap = _as_float(raw.get("backoff_cap_seconds"))
        resolved_max = DEFAULT_MAX_SAFE_RETRIES if max_retries is None else max(0, max_retries)
        resolved_base = DEFAULT_BACKOFF_BASE_SECONDS if base is None else max(0.0, base)
        resolved_cap = DEFAULT_BACKOFF_CAP_SECONDS if cap is None else max(resolved_base, cap)
        return cls(
            max_safe_retries=resolved_max,
            backoff_base_seconds=resolved_base,
            backoff_cap_seconds=resolved_cap,
        )

    def backoff_delay(self, attempt_ordinal: int) -> float:
        exp = max(int(attempt_ordinal) - 1, 0)
        return min(self.backoff_cap_seconds, self.backoff_base_seconds * (2.0 ** exp))


@dataclass(frozen=True)
class DispatchBudgetDecision:
    """Decision returned by the pre-dispatch queue budget gate."""

    allow: bool
    reserve_usd: float = 0.0
    pause_code: str = ""
    pause_reason: str = ""
    remaining_budget_usd: float | None = None
    estimated_min_usd: float | None = None
    estimated_max_usd: float | None = None
    pricing_status: str = "unknown"
    category: str = ""


@dataclass(frozen=True)
class FailureClassification:
    """Recovery disposition for a failed/blocked/unknown stage attempt."""

    disposition: RecoveryDisposition
    pause_code: str = ""
    reason: str = ""
    backoff_seconds: float = 0.0


def _extract_cost_estimate_bounds(cost_est: Mapping[str, Any]) -> tuple[float | None, float | None, str, str]:
    """Return ``(min_usd, max_usd, pricing_status, currency)`` from a cost estimate dict."""
    if not cost_est:
        return None, None, "unknown", "USD"
    currency = str(cost_est.get("currency") or "USD").strip().upper() or "USD"
    raw_status = str(cost_est.get("status") or "").strip().lower()
    est_min = _as_float(cost_est.get("estimated_cost_min"))
    if est_min is None:
        est_min = _as_float(cost_est.get("min_cost_usd"))
    est_max = _as_float(cost_est.get("estimated_cost_max"))
    if est_max is None:
        est_max = _as_float(cost_est.get("max_cost_usd"))
    if raw_status == "unknown":
        return None, None, "unknown", currency
    if est_max is not None and est_max >= 0:
        lo = est_min if (est_min is not None and est_min >= 0) else est_max
        return lo, est_max, "known", currency
    return None, None, "unknown", currency


def _prepare_stage_billable_categories(job_options: Mapping[str, Any]) -> list[BillingCategory]:
    prep = _as_dict(job_options.get("prepare"))
    if prep.get("local_only") is not False:
        return []
    cats: list[BillingCategory] = []
    if prep.get("enable_keywords"):
        cats.append(BillingCategory.KEYWORDS)
    if prep.get("enable_project_analysis"):
        cats.append(BillingCategory.PROJECT_ANALYSIS)
    if prep.get("enable_source_index") or prep.get("enable_rag"):
        cats.append(BillingCategory.EMBEDDING)
    return cats


def _find_prepare_result(item_snapshot: Mapping[str, Any]) -> Mapping[str, Any]:
    stages = item_snapshot.get("stages")
    if not isinstance(stages, Sequence) or isinstance(stages, (str, bytes)):
        return {}
    for st in stages:
        if isinstance(st, Mapping) and str(st.get("stage_name") or "") == "prepare":
            return _as_dict(st.get("result"))
    return {}


def estimate_stage_dispatch(
    claim: Mapping[str, Any],
    item_snapshot: Mapping[str, Any] | None = None,
    *,
    job_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate billability and cost bounds before dispatching a stage attempt."""
    stage_name = str(claim.get("stage_name") or "").strip().lower()
    opts = job_options if isinstance(job_options, Mapping) else _as_dict(claim.get("options"))
    item = item_snapshot if isinstance(item_snapshot, Mapping) else {}
    stage_estimates = _as_dict(opts.get("stage_estimates"))
    explicit_stage = _as_dict(stage_estimates.get(stage_name))

    if stage_name == "check":
        return {
            "billable": False,
            "category": "",
            "categories": [],
            "pricing_status": "not_billable",
            "estimated_min_usd": 0.0,
            "estimated_max_usd": 0.0,
            "currency": "USD",
        }

    if stage_name == "prepare":
        cats = _prepare_stage_billable_categories(opts)
        if not cats:
            return {
                "billable": False,
                "category": "",
                "categories": [],
                "pricing_status": "not_billable",
                "estimated_min_usd": 0.0,
                "estimated_max_usd": 0.0,
                "currency": "USD",
            }
        # Combine explicit per-category estimates if provided.
        cat_estimates = _as_dict(opts.get("category_estimates"))
        total_min = 0.0
        total_max = 0.0
        all_known = True
        currency = "USD"
        for cat in cats:
            raw_cat = _as_dict(cat_estimates.get(cat.value))
            lo, hi, status, cur = _extract_cost_estimate_bounds(raw_cat)
            currency = cur or currency
            if status != "known" or hi is None:
                all_known = False
                break
            total_min += lo if lo is not None else hi
            total_max += hi
        if not all_known and explicit_stage:
            lo, hi, status, cur = _extract_cost_estimate_bounds(explicit_stage)
            if status == "known" and hi is not None:
                return {
                    "billable": True,
                    "category": cats[0].value,
                    "categories": [c.value for c in cats],
                    "pricing_status": "known",
                    "estimated_min_usd": lo if lo is not None else hi,
                    "estimated_max_usd": hi,
                    "currency": cur,
                }
        return {
            "billable": True,
            "category": cats[0].value,
            "categories": [c.value for c in cats],
            "pricing_status": "known" if all_known else "unknown",
            "estimated_min_usd": total_min if all_known else None,
            "estimated_max_usd": total_max if all_known else None,
            "currency": currency,
        }

    if stage_name == "translate":
        # Prefer explicit item/job override, then prepare preflight cost_estimate.
        item_estimates = _as_dict(opts.get("item_estimates"))
        item_key = str(claim.get("project_id") or claim.get("project_key") or claim.get("item_id") or "")
        prep_res = _find_prepare_result(item)
        preflight = _as_dict(prep_res.get("preflight"))
        billing_sum = _as_dict(prep_res.get("billing_summary"))
        candidates = (
            _as_dict(item_estimates.get(item_key)),
            explicit_stage,
            _as_dict(preflight.get("cost")),
            _as_dict(preflight.get("cost_estimate")),
            _as_dict(billing_sum.get("translation_estimate")),
            _as_dict(prep_res.get("cost_estimate")),
        )
        for cand in candidates:
            if not cand:
                continue
            lo, hi, status, cur = _extract_cost_estimate_bounds(cand)
            if status == "known" and hi is not None:
                return {
                    "billable": True,
                    "category": BillingCategory.TRANSLATION.value,
                    "categories": [BillingCategory.TRANSLATION.value],
                    "pricing_status": "known",
                    "estimated_min_usd": lo if lo is not None else hi,
                    "estimated_max_usd": hi,
                    "currency": cur,
                }
            if str(cand.get("status") or "").strip().lower() == "unknown":
                return {
                    "billable": True,
                    "category": BillingCategory.TRANSLATION.value,
                    "categories": [BillingCategory.TRANSLATION.value],
                    "pricing_status": "unknown",
                    "estimated_min_usd": None,
                    "estimated_max_usd": None,
                    "currency": cur,
                }
        return {
            "billable": True,
            "category": BillingCategory.TRANSLATION.value,
            "categories": [BillingCategory.TRANSLATION.value],
            "pricing_status": "unknown",
            "estimated_min_usd": None,
            "estimated_max_usd": None,
            "currency": "USD",
        }

    return {
        "billable": False,
        "category": "",
        "categories": [],
        "pricing_status": "not_billable",
        "estimated_min_usd": 0.0,
        "estimated_max_usd": 0.0,
        "currency": "USD",
    }


def evaluate_dispatch_budget(
    *,
    budget_usd: float | None,
    ledger_summary: Mapping[str, Any] | None,
    stage_estimate: Mapping[str, Any],
) -> DispatchBudgetDecision:
    """Gate whether the next stage attempt may be dispatched under the job budget."""
    category = str(stage_estimate.get("category") or "")
    est_min = _as_float(stage_estimate.get("estimated_min_usd"))
    est_max = _as_float(stage_estimate.get("estimated_max_usd"))
    pricing_status = str(stage_estimate.get("pricing_status") or "unknown")
    billable = bool(stage_estimate.get("billable"))

    if not billable:
        return DispatchBudgetDecision(
            allow=True,
            reserve_usd=0.0,
            remaining_budget_usd=None if budget_usd is None else _as_float(_as_dict(ledger_summary).get("remaining_budget_usd")),
            estimated_min_usd=0.0,
            estimated_max_usd=0.0,
            pricing_status="not_billable",
            category=category,
        )

    ledger = _as_dict(ledger_summary)
    unknown_outcome = _as_int(ledger.get("unknown_outcome_entries")) or 0
    unknown_cost = _as_int(ledger.get("unknown_cost_entries")) or 0
    actual_usd = _as_float(ledger.get("actual_usd")) or 0.0
    reserved_usd = _as_float(ledger.get("reserved_usd")) or 0.0

    # No budget configured: allow dispatch and reserve known estimate if available.
    if budget_usd is None or budget_usd <= 0:
        return DispatchBudgetDecision(
            allow=True,
            reserve_usd=est_max if (pricing_status == "known" and est_max is not None and est_max > 0) else 0.0,
            remaining_budget_usd=None,
            estimated_min_usd=est_min,
            estimated_max_usd=est_max,
            pricing_status=pricing_status,
            category=category,
        )

    if unknown_outcome > 0:
        return DispatchBudgetDecision(
            allow=False,
            reserve_usd=0.0,
            pause_code=QueuePauseCode.OUTCOME_UNKNOWN.value,
            pause_reason=(
                f"队列存在 {unknown_outcome} 条未确认的结果未知计费记录，"
                "无法保证预算上限；请核对证据并确认后再继续。"
            ),
            remaining_budget_usd=None,
            estimated_min_usd=est_min,
            estimated_max_usd=est_max,
            pricing_status=pricing_status,
            category=category,
        )

    if unknown_cost > 0:
        return DispatchBudgetDecision(
            allow=False,
            reserve_usd=0.0,
            pause_code=QueuePauseCode.COST_UNKNOWN.value,
            pause_reason=(
                f"队列存在 {unknown_cost} 条已执行但费用未知的记录，"
                "无法保证剩余预算；请先核对实际费用后再继续。"
            ),
            remaining_budget_usd=None,
            estimated_min_usd=est_min,
            estimated_max_usd=est_max,
            pricing_status=pricing_status,
            category=category,
        )

    remaining = float(budget_usd) - (actual_usd + reserved_usd)
    if (
        pricing_status != "known" or est_max is None
        or str(stage_estimate.get("currency") or "USD").upper() != "USD"
    ):
        return DispatchBudgetDecision(
            allow=False,
            reserve_usd=0.0,
            pause_code=QueuePauseCode.PRICING_UNKNOWN.value,
            pause_reason=(
                f"阶段（{BILLING_CATEGORY_LABELS.get(category, category or '未知类别')}）价格或估算未知，"
                "无法保证不超出预算上限；已暂停全部后续计费派发。"
            ),
            remaining_budget_usd=remaining,
            estimated_min_usd=est_min,
            estimated_max_usd=est_max,
            pricing_status="unknown",
            category=category,
        )

    if est_max > remaining + 1e-9:
        return DispatchBudgetDecision(
            allow=False,
            reserve_usd=0.0,
            pause_code=QueuePauseCode.BUDGET_EXCEEDED.value,
            pause_reason=(
                f"剩余预算 ${max(remaining, 0.0):.4f} 不足以覆盖本次预留上限 ${est_max:.4f}"
                f"（预算上限 ${float(budget_usd):.4f}，已发生 ${actual_usd:.4f}，在途预留 ${reserved_usd:.4f}）；"
                "已暂停全队列。"
            ),
            remaining_budget_usd=remaining,
            estimated_min_usd=est_min,
            estimated_max_usd=est_max,
            pricing_status="known",
            category=category,
        )

    return DispatchBudgetDecision(
        allow=True,
        reserve_usd=max(0.0, est_max),
        remaining_budget_usd=remaining,
        estimated_min_usd=est_min,
        estimated_max_usd=est_max,
        pricing_status="known",
        category=category,
    )


_INSUFFICIENT_BALANCE_CODES = frozenset(
    {
        "INSUFFICIENT_BALANCE",
        "QUOTA_EXHAUSTED",
        "PAYMENT_REQUIRED",
        "BILLING_DISABLED",
        "BUDGET_EXCEEDED",
        "SYNC_BUDGET_EXCEEDED",
        "SYNC_RUN_BUDGET_EXHAUSTED",
        "QUEUE_PAUSED_BUDGET_EXCEEDED",
        "QUEUE_PAUSED_INSUFFICIENT_BALANCE",
        "HTTP_402",
    }
)

_SAFE_RETRYABLE_CODES = frozenset(
    {
        "NETWORK_ERROR",
        "RATE_LIMITED",
        "HTTP_429",
        "TRANSIENT_HTTP_5XX",
        "SYNC_TRANSIENT_NETWORK",
        "RETRYABLE_RATE_LIMIT",
        "CONNECTION_RESET",
        "QUEUE_WORKER_BUSY",
    }
)


def classify_stage_failure(
    *,
    stage_name: str,
    attempt_status: AttemptStatus | str,
    error_code: str = "",
    error_message: str = "",
    result: Mapping[str, Any] | None = None,
    attempt_ordinal: int = 1,
    retry_policy: QueueRetryPolicy | None = None,
) -> FailureClassification:
    """Classify a non-succeeded stage attempt into the unified P6 recovery disposition."""
    status_val = attempt_status.value if isinstance(attempt_status, AttemptStatus) else str(attempt_status or "")
    code_up = str(error_code or "").strip().upper()
    msg_low = str(error_message or "").strip().lower()
    res = _as_dict(result)
    policy = retry_policy or QueueRetryPolicy()

    # 1. outcome_unknown must NEVER auto-retry; preserve evidence and require ack.
    if status_val == AttemptStatus.OUTCOME_UNKNOWN.value or "OUTCOME_UNKNOWN" in code_up:
        return FailureClassification(
            disposition=RecoveryDisposition.BLOCK_OUTCOME_UNKNOWN,
            pause_code=QueuePauseCode.OUTCOME_UNKNOWN.value,
            reason=error_message or f"阶段 {stage_name} 结果未知，已保留证据并阻止自动重发。",
        )

    # 2. Insufficient balance / quota / budget exhaustion pauses the entire queue.
    if (
        code_up in _INSUFFICIENT_BALANCE_CODES
        or "insufficient_balance" in msg_low
        or "insufficient balance" in msg_low
        or "payment required" in msg_low
        or "quota exhausted" in msg_low
        or "余额不足" in msg_low
    ):
        is_budget = "BUDGET" in code_up
        pcode = QueuePauseCode.BUDGET_EXCEEDED.value if is_budget else QueuePauseCode.INSUFFICIENT_BALANCE.value
        return FailureClassification(
            disposition=RecoveryDisposition.PAUSE_ALL_BUDGET_OR_BALANCE,
            pause_code=pcode,
            reason=error_message or PAUSE_CODE_LABELS[pcode],
        )

    # 3. Safe transient network / rate-limit retry with bounded exponential backoff.
    dispatched = res.get("model_calls_dispatched")
    explicit_safe = res.get("safe_to_retry")
    safe_for_retry = (explicit_safe is True) or (dispatched is not True)
    if code_up in _SAFE_RETRYABLE_CODES and safe_for_retry:
        if int(attempt_ordinal) <= policy.max_safe_retries:
            delay = policy.backoff_delay(attempt_ordinal)
            return FailureClassification(
                disposition=RecoveryDisposition.SAFE_RETRY_BACKOFF,
                reason=f"遇到可安全重试的瞬态错误 ({code_up})，第 {attempt_ordinal}/{policy.max_safe_retries} 次退避 {delay:.2f}s。",
                backoff_seconds=delay,
            )
        return FailureClassification(
            disposition=RecoveryDisposition.ISOLATE_AND_CONTINUE,
            reason=f"可安全重试错误 ({code_up}) 已达上限 ({policy.max_safe_retries})，隔离该项目并继续其余项目。",
        )

    # 4. Single-project prepare/snapshot/config/other failures isolate and continue.
    return FailureClassification(
        disposition=RecoveryDisposition.ISOLATE_AND_CONTINUE,
        reason=error_message or f"阶段 {stage_name} 失败（{code_up or status_val}），隔离该项目并继续其余项目。",
    )


def extract_attempt_cost_records(
    stage_name: str,
    attempt_id: str,
    result: Mapping[str, Any] | None,
    *,
    attempt_status: AttemptStatus | str,
    error_code: str = "",
    error_message: str = "",
    log_path: str = "",
    child_pid: int | None = None,
    stage_estimate: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract idempotent per-category ledger settlement records from a stage outcome.

    Never fills missing ``actual_usd`` from an estimate.
    """
    sname = str(stage_name or "").strip().lower()
    status_val = attempt_status.value if isinstance(attempt_status, AttemptStatus) else str(attempt_status or "")
    res = _as_dict(result)
    est = _as_dict(stage_estimate)
    evidence_base: dict[str, Any] = {
        "attempt_id": str(attempt_id),
        "stage_name": sname,
        "run_id": str(res.get("run_id") or ""),
        "error_code": str(error_code or res.get("error_code") or ""),
        "error_message": str(error_message or res.get("error_message") or ""),
        "log_path": str(log_path or ""),
    }
    if child_pid is not None:
        evidence_base["child_pid"] = int(child_pid)

    if sname == "check":
        return []

    records: list[dict[str, Any]] = []
    if sname == "prepare":
        steps = res.get("steps")
        if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
            by_cat: dict[str, dict[str, Any]] = {}
            for step in steps:
                if not isinstance(step, Mapping):
                    continue
                cat_enum = category_for_prepare_step(str(step.get("name") or ""))
                if cat_enum is None or str(step.get("status") or "") != "executed":
                    continue
                cat = cat_enum.value
                details = _as_dict(step.get("details"))
                cost = _as_dict(details.get("cost"))
                entry = by_cat.setdefault(
                    cat,
                    {
                        "category": cat,
                        "actual_usd": None,
                        "actual_known": False,
                        "unknown_actual": False,
                        "estimated_min_usd": None,
                        "estimated_max_usd": None,
                        "input_tokens": None,
                        "output_tokens": None,
                        "total_tokens": None,
                        "currency": str(cost.get("currency") or "USD").strip().upper() or "USD",
                        "pricing_status": "unknown",
                    },
                )
                act = _as_float(cost.get("actual_usd"))
                if act is None:
                    act = _as_float(cost.get("actual_cost"))
                if act is not None:
                    entry["actual_usd"] = (entry["actual_usd"] or 0.0) + act
                    entry["actual_known"] = True
                else:
                    entry["unknown_actual"] = True
                e_min = _as_float(cost.get("estimated_cost_min"))
                if e_min is None:
                    e_min = _as_float(cost.get("estimated_min_usd"))
                e_max = _as_float(cost.get("estimated_cost_max"))
                if e_max is None:
                    e_max = _as_float(cost.get("estimated_max_usd"))
                if e_min is not None:
                    entry["estimated_min_usd"] = (entry["estimated_min_usd"] or 0.0) + e_min
                if e_max is not None:
                    entry["estimated_max_usd"] = (entry["estimated_max_usd"] or 0.0) + e_max
                    entry["pricing_status"] = "known"
                for tk in ("input_tokens", "output_tokens", "total_tokens"):
                    tv = _as_int(cost.get(tk))
                    if tv is not None:
                        entry[tk] = (entry[tk] or 0) + tv
            for cat, entry in by_cat.items():
                if status_val == AttemptStatus.OUTCOME_UNKNOWN.value:
                    rec_status = "outcome_unknown"
                    actual_val = None
                elif entry["actual_known"] and not entry["unknown_actual"]:
                    rec_status = "settled"
                    actual_val = entry["actual_usd"]
                else:
                    rec_status = "unknown_cost"
                    actual_val = entry["actual_usd"] if entry["actual_known"] else None
                records.append(
                    {
                        "category": cat,
                        "status": rec_status,
                        "currency": entry["currency"],
                        "estimated_min_usd": entry["estimated_min_usd"],
                        "estimated_max_usd": entry["estimated_max_usd"],
                        "reserved_usd": 0.0,
                        "actual_usd": actual_val,
                        "input_tokens": entry["input_tokens"],
                        "output_tokens": entry["output_tokens"],
                        "total_tokens": entry["total_tokens"],
                        "pricing_status": entry["pricing_status"],
                        "evidence": evidence_base,
                    }
                )
        return records

    if sname == "translate":
        progress = _as_dict(res.get("progress"))
        usage = _as_dict(progress.get("usage"))
        bill = _as_dict(res.get("billing_summary"))
        cost_est = _as_dict(res.get("cost_estimate"))
        dispatched = res.get("model_calls_dispatched")
        action = str(res.get("action") or "").strip()

        lo, hi, p_status, currency = _extract_cost_estimate_bounds(cost_est)
        if lo is None:
            lo = _as_float(est.get("estimated_min_usd"))
        if hi is None:
            hi = _as_float(est.get("estimated_max_usd"))
        if p_status == "unknown" and str(est.get("pricing_status") or "") == "known":
            p_status = "known"
        if usage.get("currency"):
            currency = str(usage["currency"]).strip().upper() or currency

        actual_usd = _as_float(usage.get("actual_cost"))
        if actual_usd is None:
            actual_usd = _as_float(bill.get("actual_usd"))
        if usage.get("estimated_cost") is not None and hi is None:
            est_single = _as_float(usage.get("estimated_cost"))
            if est_single is not None:
                lo = est_single
                hi = est_single
                p_status = "known"

        billing_unknown_attempts = _as_int(usage.get("billing_unknown_attempts")) or 0
        if (
            status_val == AttemptStatus.OUTCOME_UNKNOWN.value
            or billing_unknown_attempts > 0
            or "OUTCOME_UNKNOWN" in str(error_code or "").upper()
        ):
            rec_status = "outcome_unknown"
        elif usage.get("missing_cost_attempts"):
            rec_status = "unknown_cost"
        elif action in {"skipped_no_pending_work"} or (
            dispatched is False
            and not action.startswith("adopted_existing_")
            and actual_usd is None
            and status_val in {AttemptStatus.SUCCEEDED.value, AttemptStatus.BLOCKED.value, AttemptStatus.FAILED.value}
        ):
            rec_status = "released"
        elif action.startswith("adopted_existing_") and actual_usd is None:
            # Adopted historical run without cost telemetry: do NOT fabricate $0.
            rec_status = "unknown_cost"
        elif actual_usd is not None:
            rec_status = "settled"
        else:
            rec_status = "unknown_cost"

        records.append(
            {
                "category": BillingCategory.TRANSLATION.value,
                "status": rec_status,
                "currency": currency,
                "estimated_min_usd": lo,
                "estimated_max_usd": hi,
                "reserved_usd": _as_float(usage.get("missing_cost_reserved")) or 0.0,
                "actual_usd": actual_usd,
                "input_tokens": _as_int(usage.get("input_tokens")) or _as_int(bill.get("input_tokens")),
                "output_tokens": _as_int(usage.get("output_tokens")) or _as_int(bill.get("output_tokens")),
                "total_tokens": _as_int(usage.get("total_tokens")) or _as_int(bill.get("total_tokens")),
                "pricing_status": p_status,
                "evidence": evidence_base,
            }
        )
        return records

    return records


@dataclass(frozen=True)
class QueuePreflightPolicyDecision:
    """Queue-specific readiness and pre-dispatch permission decision."""

    status: str
    allow_dispatch: bool
    action: str
    error_code: str
    error_message: str
    readiness_reason: str
    warnings: tuple[str, ...] = ()
    cost_estimate: dict[str, Any] | None = None
    pending_items: int = 0
    coverage_completion: str = "unknown"


def _preflight_payload(preflight: Any) -> dict[str, Any]:
    if preflight is None:
        return {}
    to_payload = getattr(preflight, "to_payload", None)
    if callable(to_payload):
        raw = to_payload()
        return dict(raw) if isinstance(raw, Mapping) else {}
    return dict(preflight) if isinstance(preflight, Mapping) else {}


def _preflight_cost_estimate(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = payload.get("cost") or payload.get("cost_estimate")
    return dict(raw) if isinstance(raw, Mapping) else None


def evaluate_queue_prepare_preflight(
    preflight: Any,
    *,
    local_only: bool,
    require_credentials: bool,
    fallback_error_code: str = "PREPARE_PREFLIGHT_FAILED",
) -> QueuePreflightPolicyDecision:
    """Apply queue-prepare permission rules to a shared preflight result.

    ``local_only=True`` without ``require_credentials`` defers
    ``CREDENTIAL_UNAVAILABLE`` as a warning while keeping all other blocking
    risks and unconfirmed zero-pending coverage hard-blocked.
    """
    payload = _preflight_payload(preflight)
    counts = _as_dict(payload.get("counts"))
    coverage = _as_dict(payload.get("coverage"))
    risks = list(payload.get("risks") or ())
    pending_items = int(counts.get("pending_items") or 0)
    coverage_completion = str(coverage.get("completion") or "unknown")
    cost_estimate = _preflight_cost_estimate(payload)
    warnings: list[str] = []

    if pending_items == 0:
        if coverage_completion == "confirmed":
            return QueuePreflightPolicyDecision(
                status="no_translation_needed",
                allow_dispatch=False,
                action="no_translation_needed",
                error_code="",
                error_message="",
                readiness_reason="NO_PENDING_WORK",
                cost_estimate=cost_estimate,
                pending_items=pending_items,
                coverage_completion=coverage_completion,
            )
        msg = "Zero pending items but coverage is not confirmed."
        return QueuePreflightPolicyDecision(
            status="blocked",
            allow_dispatch=False,
            action="blocked_coverage_unconfirmed",
            error_code="COVERAGE_UNCONFIRMED",
            error_message=msg,
            readiness_reason=msg,
            cost_estimate=cost_estimate,
            pending_items=pending_items,
            coverage_completion=coverage_completion,
        )

    blocking_risks: list[dict[str, str]] = []
    for risk in risks:
        if not isinstance(risk, Mapping):
            continue
        if str(risk.get("severity") or "").lower() != "error":
            continue
        rcode = str(risk.get("code") or "")
        rmsg = str(risk.get("message") or "")
        if rcode == "CREDENTIAL_UNAVAILABLE" and local_only and not require_credentials:
            warnings.append(f"Deferred credential check in local-only mode: {rmsg}")
            continue
        blocking_risks.append({"code": rcode, "message": rmsg})

    if blocking_risks:
        err_code = blocking_risks[0]["code"] or fallback_error_code
        err_msg = blocking_risks[0]["message"] or "Preflight reported blocking error."
        return QueuePreflightPolicyDecision(
            status="blocked",
            allow_dispatch=False,
            action="blocked_preflight_error",
            error_code=err_code,
            error_message=err_msg,
            readiness_reason=err_msg,
            warnings=tuple(warnings),
            cost_estimate=cost_estimate,
            pending_items=pending_items,
            coverage_completion=coverage_completion,
        )

    return QueuePreflightPolicyDecision(
        status="ready",
        allow_dispatch=True,
        action="ready",
        error_code="",
        error_message="",
        readiness_reason="PENDING_ITEMS_READY",
        warnings=tuple(warnings),
        cost_estimate=cost_estimate,
        pending_items=pending_items,
        coverage_completion=coverage_completion,
    )


def evaluate_queue_translate_preflight(
    preflight: Any,
    *,
    has_scoped_templates: bool,
) -> QueuePreflightPolicyDecision:
    """Apply queue-translate dispatch permission rules to a shared preflight result.

    Missing scoped templates, unconfirmed zero-pending coverage, and every
    error-level preflight risk block dispatch unconditionally.
    """
    payload = _preflight_payload(preflight)
    counts = _as_dict(payload.get("counts"))
    coverage = _as_dict(payload.get("coverage"))
    risks = list(payload.get("risks") or ())
    pending_items = int(counts.get("pending_items") or 0)
    coverage_completion = str(coverage.get("completion") or "unknown")
    cost_estimate = _preflight_cost_estimate(payload)

    if pending_items == 0:
        if not has_scoped_templates:
            return QueuePreflightPolicyDecision(
                status="blocked",
                allow_dispatch=False,
                action="blocked_missing_template",
                error_code="QUEUE_TEMPLATE_MISSING",
                error_message="当前翻译范围内没有目标模板，请先核对语言、文件筛选和预处理设置。",
                readiness_reason="",
                cost_estimate=cost_estimate,
                pending_items=pending_items,
                coverage_completion=coverage_completion,
            )
        if coverage_completion == "confirmed":
            return QueuePreflightPolicyDecision(
                status="no_translation_needed",
                allow_dispatch=False,
                action="skipped_no_pending_work",
                error_code="",
                error_message="",
                readiness_reason="NO_PENDING_WORK",
                cost_estimate=cost_estimate,
                pending_items=pending_items,
                coverage_completion=coverage_completion,
            )
        msg = "Zero pending items but coverage is not confirmed."
        return QueuePreflightPolicyDecision(
            status="blocked",
            allow_dispatch=False,
            action="blocked_coverage_unconfirmed",
            error_code="COVERAGE_UNCONFIRMED",
            error_message=msg,
            readiness_reason=msg,
            cost_estimate=cost_estimate,
            pending_items=pending_items,
            coverage_completion=coverage_completion,
        )

    for risk in risks:
        if isinstance(risk, Mapping) and str(risk.get("severity") or "").lower() == "error":
            err_msg = str(risk.get("message") or "Preflight reported blocking error.")
            return QueuePreflightPolicyDecision(
                status="blocked",
                allow_dispatch=False,
                action="blocked_preflight_error",
                error_code=str(risk.get("code") or "PREFLIGHT_BLOCKED"),
                error_message=err_msg,
                readiness_reason=str(risk.get("message") or ""),
                cost_estimate=cost_estimate,
                pending_items=pending_items,
                coverage_completion=coverage_completion,
            )

    return QueuePreflightPolicyDecision(
        status="ready",
        allow_dispatch=True,
        action="ready",
        error_code="",
        error_message="",
        readiness_reason="PENDING_ITEMS_READY",
        cost_estimate=cost_estimate,
        pending_items=pending_items,
        coverage_completion=coverage_completion,
    )
