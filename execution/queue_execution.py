"""Serial Durable Sync execution, resumable recovery, and bound-run check (#720).

Implements P4 of Epic #716 for isolated Ren'Py projects without ever writing
model translations back to game scripts. Reuses P1 (``ProjectRunConfig``),
``sync-start``, ``sync-status``, ``sync-resume``, and ``check``.

Key invariants:
- Every queue translation attempt uses a deterministic ``client_token``
  (``queue:<job_id>:<item_id>``) so ``run_id`` is stably derived and discoverable
  even if the worker crashes after persisting the durable Sync store and before
  writing ``result.json`` or ``run_id.json``.
- Before starting any new run, ``run_project_translate`` inspects any matching
  durable Sync run on disk; completed runs are adopted, clean resumable runs
  continue via ``sync-resume``, and ``in_flight`` / ``outcome_unknown`` runs
  fail closed without re-dispatching provider calls.
- ``check_only`` and ``run_project_check`` require an explicit durable Sync
  ``run_id`` and strictly forbid implicit ``latest`` selection.
- Check performs zero model calls and zero writeback; ``original/game`` and
  ``work/game/tl/<lang>`` are verified byte-for-byte unchanged even when
  ``writeback_gate.decision == "allow"``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

from execution import project_run_config as prc
from execution import queue_prepare
from execution import sync_run_contracts
from execution.queue_contracts import QueueError, QueueErrorCode
from execution.sync_run_service import SyncRunService

QUEUE_EXECUTION_SCHEMA_VERSION = 1

# Stable error codes for P4 translate & check outcomes.
QUEUE_TRANSLATE_PARTIAL_FAILURE = "QUEUE_TRANSLATE_PARTIAL_FAILURE"
QUEUE_TRANSLATE_RUN_FAILED = "QUEUE_TRANSLATE_RUN_FAILED"
QUEUE_TRANSLATE_OUTCOME_UNKNOWN = QueueErrorCode.QUEUE_TRANSLATE_OUTCOME_UNKNOWN.value
QUEUE_TRANSLATE_FRESHNESS_MISMATCH = "SYNC_RUN_FRESHNESS_MISMATCH"
QUEUE_CHECK_RUN_ID_REQUIRED = QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED.value
QUEUE_CHECK_IMPLICIT_LATEST_FORBIDDEN = "QUEUE_CHECK_IMPLICIT_LATEST_FORBIDDEN"
QUEUE_CHECK_WRITEBACK_VIOLATION = "QUEUE_CHECK_WRITEBACK_VIOLATION"
QUEUE_CHECK_FAILED = "QUEUE_CHECK_FAILED"

_IMPLICIT_LATEST_TOKENS = frozenset({"latest", "--latest"})


class QueueCostReservations:
    """Price each frozen Sync request, including retries and split descendants."""

    def __init__(self, model, pricing, limit):
        self.model = model
        self.pricing = pricing
        self.limit = limit

    def preflight(self, request):
        from providers import batch_cost_estimate

        max_output = int((request.get("generation_config") or {}).get("max_output_tokens") or 0)
        if max_output <= 0:
            return {}
        cost = batch_cost_estimate.estimate_requests_cost(
            self.model,
            request_texts=[str(request.get("system_instruction") or "") + str(request.get("user_prompt") or "")],
            max_output_tokens_per_request=max_output,
            pricing_config=self.pricing,
            strategy="sync",
        )
        if cost["status"] != "known" or cost["currency"].upper() != "USD":
            return {}
        return {"estimated_cost": cost["estimated_cost_max"], "queue_limit_usd": self.limit}

    def __call__(self, store):
        return self.preflight


def size_queue_policy(
    service: SyncRunService,
    request_count: int,
    *,
    resolved_policy=None,
):
    """Give each planned root its bounded retry allowance without raising user caps."""
    from execution.sync_retry_policy import (
        DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
        DEFAULT_MAX_ELAPSED_SECONDS,
        DEFAULT_MAX_IN_FLIGHT,
        DEFAULT_MAX_TOTAL_ATTEMPTS_PER_RUN,
    )
    from execution.sync_run_budget import (
        ResolvedBudgetField,
        ResolvedSyncRunPolicy,
        apply_queue_auto_sizing,
    )

    if resolved_policy is None:
        policy = service.default_policy
        timeout_val = float(policy.attempt_timeout_seconds)
        elapsed_val = float(policy.max_elapsed_seconds)
        fields = {
            "max_total_attempts_per_run": ResolvedBudgetField(
                default=DEFAULT_MAX_TOTAL_ATTEMPTS_PER_RUN,
                effective=policy.max_total_attempts_per_run,
                source="default" if policy.max_total_attempts_per_run == DEFAULT_MAX_TOTAL_ATTEMPTS_PER_RUN else "config",
                user_configured=policy.max_total_attempts_per_run != DEFAULT_MAX_TOTAL_ATTEMPTS_PER_RUN,
            ),
            "max_elapsed_seconds": ResolvedBudgetField(
                default=int(DEFAULT_MAX_ELAPSED_SECONDS),
                effective=int(elapsed_val) if elapsed_val.is_integer() else elapsed_val,
                source="default" if elapsed_val == DEFAULT_MAX_ELAPSED_SECONDS else "config",
                user_configured=elapsed_val != DEFAULT_MAX_ELAPSED_SECONDS,
            ),
            "max_in_flight": ResolvedBudgetField(
                default=DEFAULT_MAX_IN_FLIGHT,
                effective=policy.max_in_flight,
                source="default" if policy.max_in_flight == DEFAULT_MAX_IN_FLIGHT else "config",
                user_configured=policy.max_in_flight != DEFAULT_MAX_IN_FLIGHT,
            ),
            "attempt_timeout_seconds": ResolvedBudgetField(
                default=int(DEFAULT_ATTEMPT_TIMEOUT_SECONDS),
                effective=int(timeout_val) if timeout_val.is_integer() else timeout_val,
                source="default" if timeout_val == DEFAULT_ATTEMPT_TIMEOUT_SECONDS else "config",
                user_configured=timeout_val != DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
            ),
        }
        resolved_policy = ResolvedSyncRunPolicy(policy=policy, fields=fields)

    sized = apply_queue_auto_sizing(resolved_policy, dispatch_requests=request_count)
    service.default_policy = sized.policy
    return sized


def bind_queue_budget(service, plan, remaining_usd):
    """Freeze a new run's caps and reattach per-request pricing on queue resume."""
    from dataclasses import replace
    import math

    limit = float(remaining_usd)
    if not math.isfinite(limit) or limit <= 0:
        raise sync_run_contracts.SyncRunError(
            sync_run_contracts.ErrorCode.SYNC_RUN_BUDGET_EXHAUSTED, "No queue budget remaining."
        )
    payload = plan.to_dict() if hasattr(plan, "to_dict") else plan
    profile = payload["model_profile_snapshot"]
    service.reservation_factory = QueueCostReservations(
        profile.get("model") or profile.get("model_name"), service.pricing_config, limit,
    )
    service.default_policy = replace(service.default_policy, max_estimated_cost=limit, max_actual_cost=limit)


def build_queue_client_token(job_id: str, item_id: str) -> str:
    """Return the deterministic Durable Sync client token for one queue item."""
    return f"queue:{str(job_id).strip()}:{str(item_id).strip()}"


def validate_explicit_run_id(run_id: str) -> str:
    """Validate an explicit Durable Sync run ID and reject empty or implicit ``latest``."""
    raw = str(run_id or "").strip()
    if not raw:
        raise QueueError(
            QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED,
            "An explicit durable Sync run_id is required; implicit latest selection is forbidden.",
            suggested_action="pass_bound_run_id",
        )
    if raw.lower() in _IMPLICIT_LATEST_TOKENS:
        raise QueueError(
            QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED,
            f"Implicit '{raw}' run selection is forbidden in queue execution; specify an explicit run_id.",
            suggested_action="pass_bound_run_id",
            details={"reason_code": QUEUE_CHECK_IMPLICIT_LATEST_FORBIDDEN, "run_id": raw},
        )
    if not sync_run_contracts.validate_run_id(raw):
        raise QueueError(
            QueueErrorCode.QUEUE_INVALID_ARGUMENT,
            f"Invalid durable Sync run_id format: {raw!r}.",
            suggested_action="verify_durable_sync_run_id",
            details={"run_id": raw},
        )
    return raw


def _verify_paths_unchanged(
    before: Mapping[str, str],
    after: Mapping[str, str],
) -> list[str]:
    changed: list[str] = []
    for rel, digest in before.items():
        if after.get(rel) != digest:
            changed.append(rel)
    for rel in after:
        if rel not in before:
            changed.append(rel)
    return sorted(changed)


def inspect_durable_sync_run(
    sync_runs_dir: Path | str,
    *,
    run_id: str = "",
    client_token: str = "",
    status_fn: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Look up an existing durable Sync run strictly by explicit ID or ``client_token``.

    Never calls ``find_latest_run()``. Returns ``{run_id, state_db_exists, snapshot}``
    if a matching durable SQLite store exists on disk, else ``None``.
    """
    root = Path(sync_runs_dir)
    candidates: list[str] = []
    explicit = str(run_id or "").strip()
    if explicit and explicit.lower() not in _IMPLICIT_LATEST_TOKENS and sync_run_contracts.validate_run_id(explicit):
        candidates.append(explicit)
    token = str(client_token or "").strip()
    if token:
        derived = sync_run_contracts.build_run_id(token)
        if derived not in candidates:
            candidates.append(derived)

    for candidate in candidates:
        state_db = root / candidate / "state.sqlite3"
        if not state_db.is_file():
            continue
        if status_fn is not None:
            snapshot = dict(status_fn(candidate) or {})
        else:
            snapshot = dict(SyncRunService(root).status(candidate) or {})
        return {
            "run_id": candidate,
            "state_db_exists": True,
            "state_db_path": str(state_db),
            "snapshot": snapshot,
        }
    return None


def extract_valid_translations_summary(
    snapshot: Mapping[str, Any] | None = None,
    check_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize valid translation counts from a Durable Sync snapshot and/or check summary."""
    snap = snapshot if isinstance(snapshot, Mapping) else {}
    progress = snap.get("progress") if isinstance(snap.get("progress"), Mapping) else {}
    items = progress.get("items") if isinstance(progress.get("items"), Mapping) else {}
    reqs = progress.get("requests") if isinstance(progress.get("requests"), Mapping) else {}
    chk = check_summary if isinstance(check_summary, Mapping) else {}

    accepted_items = int(items.get("accepted") or 0)
    expected_items = int(items.get("expected") or 0)
    unresolved_items = int(items.get("unresolved") or 0)
    outcome_unknown_items = int(items.get("outcome_unknown") or reqs.get("outcome_unknown") or 0)

    valid_count = int(chk.get("valid_count") or chk.get("ok_count") or accepted_items)
    failed_count = int(chk.get("failed_count") or chk.get("error_count") or 0)
    files_checked = int(chk.get("files_checked") or chk.get("checked_files") or 0)

    return {
        "accepted_items": accepted_items,
        "expected_items": expected_items,
        "unresolved_items": unresolved_items,
        "outcome_unknown_items": outcome_unknown_items,
        "valid_count": valid_count,
        "failed_count": failed_count,
        "files_checked": files_checked,
    }


def _count_quality_findings(checked_manifest: Mapping[str, Any], quality_gate: Mapping[str, Any]) -> tuple[int, int, int, int]:
    check_summary = (
        checked_manifest.get("last_check_summary")
        if isinstance(checked_manifest.get("last_check_summary"), Mapping)
        else {}
    )
    total = int(
        check_summary.get("quality_findings_count")
        or quality_gate.get("finding_count")
        or quality_gate.get("total_findings")
        or 0
    )
    warnings = int(
        quality_gate.get("warning_count")
        or check_summary.get("quality_warning_count")
        or 0
    )
    blockers = int(
        quality_gate.get("blocker_count")
        or check_summary.get("quality_blocker_count")
        or 0
    )
    acknowledged = int(
        quality_gate.get("acknowledged_count")
        or check_summary.get("quality_acknowledged_count")
        or 0
    )
    return total, warnings, blockers, acknowledged


def extract_check_report_sections(
    checked_manifest: Mapping[str, Any],
    *,
    run_id: str,
    run_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Split a checked durable Sync result into valid translations, check conclusion, and quality warnings."""
    check_summary = (
        checked_manifest.get("last_check_summary")
        if isinstance(checked_manifest.get("last_check_summary"), Mapping)
        else {}
    )
    writeback_gate = (
        dict(check_summary.get("writeback_gate"))
        if isinstance(check_summary.get("writeback_gate"), Mapping)
        else {"decision": "deny", "can_apply": False}
    )
    quality_gate = (
        dict(check_summary.get("quality_gate"))
        if isinstance(check_summary.get("quality_gate"), Mapping)
        else {}
    )
    valid_translations = extract_valid_translations_summary(run_snapshot, check_summary)
    q_total, q_warnings, q_blockers, q_acked = _count_quality_findings(checked_manifest, quality_gate)
    reason_counts = (
        dict(check_summary.get("quality_reason_counts"))
        if isinstance(check_summary.get("quality_reason_counts"), Mapping)
        else {}
    )
    structural_blockers = int(
        check_summary.get("structural_blocker_count")
        or check_summary.get("blocker_count")
        or 0
    )
    check_conclusion = {
        "run_id": str(run_id),
        "check_status": str(check_summary.get("check_status") or "unknown"),
        "safety_level": str(check_summary.get("safety_level") or ""),
        "writeback_gate": writeback_gate,
        "structural_blocker_count": structural_blockers,
        "check_report_path": str(checked_manifest.get("last_check_report_path") or ""),
        "writeback_executed": False,
    }
    quality_warnings = {
        "quality_gate": quality_gate,
        "quality_findings_count": q_total,
        "warning_count": q_warnings,
        "blocker_count": q_blockers,
        "acknowledged_count": q_acked,
        "reason_counts": reason_counts,
        "quality_findings_path": str(checked_manifest.get("last_quality_findings_path") or ""),
    }
    return {
        "valid_translations": valid_translations,
        "check_conclusion": check_conclusion,
        "quality_warnings": quality_warnings,
    }


def _classify_sync_snapshot(
    snapshot: Mapping[str, Any],
    *,
    client_token: str,
    action: str,
    model_calls_dispatched: bool,
    run_id_fallback: str = "",
) -> dict[str, Any]:
    run_id = str(snapshot.get("run_id") or run_id_fallback or "").strip()
    run_status = str(snapshot.get("run_status") or "unknown").strip().lower()
    progress = snapshot.get("progress") if isinstance(snapshot.get("progress"), Mapping) else {}
    reqs = progress.get("requests") if isinstance(progress.get("requests"), Mapping) else {}
    outcome_unknown_reqs = int(reqs.get("outcome_unknown") or 0)
    in_flight_reqs = int(reqs.get("in_flight") or 0)
    valid_translations = extract_valid_translations_summary(snapshot)

    error_code = ""
    error_message = ""
    if outcome_unknown_reqs > 0:
        status = "outcome_unknown"
        error_code = QUEUE_TRANSLATE_OUTCOME_UNKNOWN
        error_message = (
            f"Durable Sync run '{run_id}' has {outcome_unknown_reqs} request(s) with unknown outcome; "
            "refusing automatic re-dispatch."
        )
    elif in_flight_reqs > 0 and run_status in {"planned", "running"}:
        status = "outcome_unknown"
        error_code = QUEUE_TRANSLATE_OUTCOME_UNKNOWN
        error_message = (
            f"Durable Sync run '{run_id}' has {in_flight_reqs} in-flight request(s); "
            "refusing automatic re-dispatch."
        )
    elif snapshot.get("queue_cost_stop"):
        status = "blocked"
        error_code = "SYNC_RUN_BUDGET_EXHAUSTED"
        error_message = "剩余预算不足以派发下一次正文请求，已保留本次运行结果。"
    elif run_status == "completed":
        status = "completed"
    elif run_status == "completed_with_errors":
        status = "partial_failure"
        error_code = QUEUE_TRANSLATE_PARTIAL_FAILURE
        error_message = (
            f"Durable Sync run '{run_id}' completed with errors "
            f"(accepted={valid_translations['accepted_items']}/{valid_translations['expected_items']}, "
            f"unresolved={valid_translations['unresolved_items']}). "
            "运行已终止，重试只会接回原结果。请先核对失败原因与费用，再用同一项目配置执行 "
            f"sync-derive {run_id} 复用有效结果并补译剩余项。"
        )
    else:
        status = "failed"
        error_code = QUEUE_TRANSLATE_RUN_FAILED
        error_message = f"Durable Sync run '{run_id}' ended in status '{run_status}'."

    return {
        "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
        "status": status,
        "run_id": run_id,
        "run_status": run_status,
        "client_token": client_token,
        "action": action,
        "error_code": error_code,
        "error_message": error_message,
        "model_calls_dispatched": bool(model_calls_dispatched),
        "writeback_executed": False,
        "valid_translations": valid_translations,
        "progress": dict(progress),
    }


def _read_run_id_file(path_str: str) -> str:
    raw_path = str(path_str or "").strip()
    if not raw_path:
        return ""
    path = Path(raw_path)
    if not path.is_file():
        return ""
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, Mapping):
            return str(payload.get("run_id") or "").strip()
    except (OSError, json.JSONDecodeError, UnicodeError):
        return ""
    return ""


def _execute_translate_in_scope(
    run_config: prc.ProjectRunConfig,
    *,
    client_token: str,
    existing_run_id: str,
    run_id_file: str,
    profile: str = "",
    preflight_fn: Callable[[], Mapping[str, Any]] | None,
    status_fn: Callable[[str], Mapping[str, Any]] | None,
    start_fn: Callable[[str, str], Mapping[str, Any]] | None,
    resume_fn: Callable[[str], Mapping[str, Any]] | None,
) -> dict[str, Any]:
    sync_runs_dir = Path(str(run_config.isolation_paths["sync_runs_dir"]))
    orig_dir_str = str(run_config.project.get("original_game_dir") or "")
    orig_dir = Path(orig_dir_str) if orig_dir_str else None
    tl_dir = Path(str(run_config.tl_scope["tl_dir"]))
    orig_before = queue_prepare.hash_directory_files(orig_dir) if orig_dir and orig_dir.is_dir() else {}
    tl_before = queue_prepare.hash_directory_files(tl_dir) if tl_dir.is_dir() else {}

    token = str(client_token or "").strip()
    resolved_existing = str(existing_run_id or "").strip() or _read_run_id_file(run_id_file)

    # 1. Always inspect existing durable Sync run FIRST before starting or resuming.
    found = inspect_durable_sync_run(
        sync_runs_dir,
        run_id=resolved_existing,
        client_token=token,
        status_fn=status_fn,
    )
    if found is not None:
        found_run_id = str(found["run_id"])
        snapshot = dict(found["snapshot"] or {})
        freshness = snapshot.get("freshness") if isinstance(snapshot.get("freshness"), Mapping) else {}
        if freshness.get("resume_allowed") is False:
            reasons = list(freshness.get("reasons") or ())
            return {
                "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
                "status": "blocked",
                "run_id": found_run_id,
                "run_status": str(snapshot.get("run_status") or ""),
                "client_token": token,
                "action": "blocked_freshness_mismatch",
                "error_code": QUEUE_TRANSLATE_FRESHNESS_MISMATCH,
                "error_message": (
                    f"Existing durable Sync run '{found_run_id}' cannot be resumed because "
                    f"project/config/profile changed: {', '.join(str(r) for r in reasons) or 'freshness mismatch'}."
                ),
                "model_calls_dispatched": False,
                "writeback_executed": False,
                "valid_translations": extract_valid_translations_summary(snapshot),
            }

        progress = snapshot.get("progress") if isinstance(snapshot.get("progress"), Mapping) else {}
        reqs = progress.get("requests") if isinstance(progress.get("requests"), Mapping) else {}
        outcome_unknown_reqs = int(reqs.get("outcome_unknown") or 0)
        in_flight_reqs = int(reqs.get("in_flight") or 0)
        run_status = str(snapshot.get("run_status") or "").strip().lower()

        if outcome_unknown_reqs > 0:
            return _classify_sync_snapshot(
                snapshot,
                client_token=token,
                action="blocked_outcome_unknown",
                model_calls_dispatched=False,
                run_id_fallback=found_run_id,
            )
        if run_status == "completed":
            return _classify_sync_snapshot(
                snapshot,
                client_token=token,
                action="adopted_existing_completed",
                model_calls_dispatched=False,
                run_id_fallback=found_run_id,
            )
        if run_status == "completed_with_errors":
            return _classify_sync_snapshot(
                snapshot,
                client_token=token,
                action="adopted_existing_partial_failure",
                model_calls_dispatched=False,
                run_id_fallback=found_run_id,
            )
        if run_status in {"failed", "cancelled"}:
            return _classify_sync_snapshot(
                snapshot,
                client_token=token,
                action="adopted_existing_terminal_failure",
                model_calls_dispatched=False,
                run_id_fallback=found_run_id,
            )
        if in_flight_reqs > 0:
            return _classify_sync_snapshot(
                snapshot,
                client_token=token,
                action="blocked_inflight_unknown",
                model_calls_dispatched=False,
                run_id_fallback=found_run_id,
            )

        # Clean resumable run: continue via sync-resume without creating a new run.
        try:
            if resume_fn is not None:
                resumed = dict(resume_fn(found_run_id) or {})
            else:
                import gemini_translate_batch as batch

                from providers.model_routing_reader import primary_profile_override

                with primary_profile_override(profile):
                    resumed = dict(
                        batch.run_durable_sync_command(SimpleNamespace(
                            command="sync-resume", run=found_run_id,
                            queue_limit=os.getenv("REN_QUEUE_REMAINING_USD"),
                        )) or {}
                    )
        except Exception as exc:
            err_code = str(
                getattr(exc, "code_name", None)
                or getattr(getattr(exc, "code", None), "value", None)
                or QUEUE_TRANSLATE_RUN_FAILED
            )
            status = (
                "outcome_unknown"
                if "OUTCOME_UNKNOWN" in err_code
                else ("blocked" if "FRESHNESS" in err_code or "MISMATCH" in err_code or "BLOCK" in err_code else "failed")
            )
            return {
                "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
                "status": status,
                "run_id": found_run_id,
                "client_token": token,
                "action": "resume_failed",
                "error_code": err_code,
                "error_message": str(exc),
                "model_calls_dispatched": False,
                "writeback_executed": False,
                "valid_translations": extract_valid_translations_summary(snapshot),
            }
        result = _classify_sync_snapshot(
            resumed,
            client_token=token,
            action="resumed_existing_run",
            model_calls_dispatched=True,
            run_id_fallback=found_run_id,
        )
    else:
        # 2. No existing run on disk: verify snapshot & readiness before starting.
        try:
            prc.verify_project_run_config(run_config)
        except prc.ProjectRunConfigError as exc:
            return {
                "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
                "status": "blocked",
                "run_id": "",
                "client_token": token,
                "action": "blocked_snapshot_changed",
                "error_code": exc.code,
                "error_message": str(exc),
                "model_calls_dispatched": False,
                "writeback_executed": False,
                "valid_translations": extract_valid_translations_summary(),
            }

        try:
            if preflight_fn is not None:
                preflight = dict(preflight_fn() or {})
            else:
                import gemini_translate_batch as batch

                preflight = dict(
                    batch.run_translate_preflight(
                        SimpleNamespace(strategy="sync", profile=str(profile or ""), queue_run=True)
                    ) or {}
                )
        except Exception as exc:
            return {
                "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
                "status": "blocked",
                "run_id": "",
                "client_token": token,
                "action": "blocked_preflight_failed",
                "error_code": "PREPARE_PREFLIGHT_FAILED",
                "error_message": str(exc),
                "model_calls_dispatched": False,
                "writeback_executed": False,
                "valid_translations": extract_valid_translations_summary(),
            }

        counts = dict(preflight.get("counts") or {})
        coverage = dict(preflight.get("coverage") or {})
        risks = list(preflight.get("risks") or ())
        pending_items = int(counts.get("pending_items") or 0)
        coverage_completion = str(coverage.get("completion") or "unknown")

        if pending_items == 0:
            if not queue_prepare.list_tl_rpy_files(
                tl_dir,
                include_files=run_config.tl_scope.get("include_files") or (),
                include_prefixes=run_config.tl_scope.get("include_prefixes") or (),
            ):
                return {
                    "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
                    "status": "blocked",
                    "readiness": "blocked",
                    "run_id": "",
                    "client_token": token,
                    "action": "blocked_missing_template",
                    "error_code": "QUEUE_TEMPLATE_MISSING",
                    "error_message": "当前翻译范围内没有目标模板，请先核对语言、文件筛选和预处理设置。",
                    "model_calls_dispatched": False,
                    "writeback_executed": False,
                    "valid_translations": extract_valid_translations_summary(),
                }
            if coverage_completion == "confirmed":
                return {
                    "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
                    "status": "no_translation_needed",
                    "readiness": "no_translation_needed",
                    "readiness_reason": "NO_PENDING_WORK",
                    "run_id": "",
                    "client_token": token,
                    "action": "skipped_no_pending_work",
                    "error_code": "",
                    "error_message": "",
                    "model_calls_dispatched": False,
                    "writeback_executed": False,
                    "valid_translations": extract_valid_translations_summary(),
                }
            return {
                "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
                "status": "blocked",
                "readiness": "blocked",
                "readiness_reason": "Zero pending items but coverage is not confirmed.",
                "run_id": "",
                "client_token": token,
                "action": "blocked_coverage_unconfirmed",
                "error_code": "COVERAGE_UNCONFIRMED",
                "error_message": "Zero pending items but coverage is not confirmed.",
                "model_calls_dispatched": False,
                "writeback_executed": False,
                "valid_translations": extract_valid_translations_summary(),
            }

        for risk in risks:
            if isinstance(risk, Mapping) and str(risk.get("severity") or "").lower() == "error":
                return {
                    "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
                    "status": "blocked",
                    "readiness": "blocked",
                    "readiness_reason": str(risk.get("message") or ""),
                    "run_id": "",
                    "client_token": token,
                    "action": "blocked_preflight_error",
                    "error_code": str(risk.get("code") or "PREFLIGHT_BLOCKED"),
                    "error_message": str(risk.get("message") or "Preflight reported blocking error."),
                    "model_calls_dispatched": False,
                    "writeback_executed": False,
                    "valid_translations": extract_valid_translations_summary(),
                }

        try:
            if start_fn is not None:
                started = dict(start_fn(token, run_id_file) or {})
            else:
                import gemini_translate_batch as batch

                started = dict(
                    batch.run_durable_sync_command(
                        SimpleNamespace(
                            command="sync-start",
                            queue_run=True,
                            queue_limit=os.getenv("REN_QUEUE_REMAINING_USD"),
                            client_token=token,
                            run_id_file=run_id_file,
                            profile=str(profile or ""),
                            retry_unknown_embedding="",
                        )
                    )
                    or {}
                )
        except Exception as exc:
            err_code = str(
                getattr(exc, "code_name", None)
                or getattr(getattr(exc, "code", None), "value", None)
                or QUEUE_TRANSLATE_RUN_FAILED
            )
            discovered_run_id = _read_run_id_file(run_id_file)
            if not discovered_run_id and token:
                candidate = sync_run_contracts.build_run_id(token)
                if (sync_runs_dir / candidate / "state.sqlite3").is_file():
                    discovered_run_id = candidate
            status = (
                "outcome_unknown"
                if "OUTCOME_UNKNOWN" in err_code
                else ("blocked" if "FRESHNESS" in err_code or "MISMATCH" in err_code or "BLOCK" in err_code else "failed")
            )
            return {
                "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
                "status": status,
                "run_id": discovered_run_id,
                "client_token": token,
                "action": "start_failed",
                "error_code": err_code,
                "error_message": str(exc),
                "model_calls_dispatched": bool(discovered_run_id),
                "writeback_executed": False,
                "valid_translations": extract_valid_translations_summary(),
            }

        result = _classify_sync_snapshot(
            started,
            client_token=token,
            action="started_new_run",
            model_calls_dispatched=True,
            run_id_fallback=_read_run_id_file(run_id_file),
        )
        estimate = preflight.get("cost") or preflight.get("cost_estimate")
        if isinstance(estimate, Mapping):
            result["cost_estimate"] = dict(estimate)

    # Attach separated translation billing summary (never equates estimate to actual).
    _prog_usage = (
        result.get("progress", {}).get("usage")
        if isinstance(result.get("progress"), Mapping)
        and isinstance(result.get("progress", {}).get("usage"), Mapping)
        else {}
    )
    _cost_est = result.get("cost_estimate") if isinstance(result.get("cost_estimate"), Mapping) else {}
    _actual_val = _prog_usage.get("actual_cost")
    _est_min = _cost_est.get("estimated_cost_min")
    _est_max = _cost_est.get("estimated_cost_max")
    if _est_min is None and _prog_usage.get("estimated_cost") is not None:
        _est_min = _prog_usage.get("estimated_cost")
    if _est_max is None and _prog_usage.get("estimated_cost") is not None:
        _est_max = _prog_usage.get("estimated_cost")
    result["billing_summary"] = {
        "category": "translation",
        "actual_usd": _actual_val if isinstance(_actual_val, (int, float)) and not isinstance(_actual_val, bool) else None,
        "estimated_min_usd": _est_min if isinstance(_est_min, (int, float)) and not isinstance(_est_min, bool) else None,
        "estimated_max_usd": _est_max if isinstance(_est_max, (int, float)) and not isinstance(_est_max, bool) else None,
        "total_tokens": _prog_usage.get("total_tokens"),
        "pricing_status": str(_cost_est.get("status") or ("known" if _est_max is not None else "unknown")),
        "billing_unknown": bool(
            _prog_usage.get("billing_unknown_attempts")
            or _prog_usage.get("missing_cost_attempts")
            or (_actual_val is None and result.get("model_calls_dispatched"))
        ),
        "currency": str(_prog_usage.get("currency") or _cost_est.get("currency") or "USD").upper(),
    }

    # 3. Verify zero writeback to original/game and work/game/tl/<lang>.
    orig_mutated = _verify_paths_unchanged(
        orig_before,
        queue_prepare.hash_directory_files(orig_dir) if orig_dir and orig_dir.is_dir() else {},
    )
    tl_mutated = _verify_paths_unchanged(
        tl_before,
        queue_prepare.hash_directory_files(tl_dir) if tl_dir.is_dir() else {},
    )
    if orig_mutated or tl_mutated:
        result["status"] = "blocked"
        result["error_code"] = QUEUE_CHECK_WRITEBACK_VIOLATION
        result["error_message"] = (
            f"Unexpected script mutation during queue-translate "
            f"(original={orig_mutated}, tl={tl_mutated})."
        )
    return result


def run_project_translate(
    run_config: prc.ProjectRunConfig,
    *,
    client_token: str = "",
    existing_run_id: str = "",
    run_id_file: str = "",
    profile: str = "",
    preflight_fn: Callable[[], Mapping[str, Any]] | None = None,
    status_fn: Callable[[str], Mapping[str, Any]] | None = None,
    start_fn: Callable[[str, str], Mapping[str, Any]] | None = None,
    resume_fn: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run P4 Durable Sync translation (or resume/adopt existing run) without writeback."""
    import translator_runtime as legacy

    if getattr(legacy, "_ISOLATED_PROJECT_RUN_ACTIVE", False):
        return _execute_translate_in_scope(
            run_config,
            client_token=client_token,
            existing_run_id=existing_run_id,
            run_id_file=run_id_file,
            profile=profile,
            preflight_fn=preflight_fn,
            status_fn=status_fn,
            start_fn=start_fn,
            resume_fn=resume_fn,
        )

    import gemini_translate_batch as batch

    with batch._isolated_project_execution_scope(run_config):
        legacy.load_translator_settings(persist_corrected_game_root=False)
        legacy.load_glossary()
        batch.load_batch_settings(tolerate_routing_errors=True)
        return _execute_translate_in_scope(
            run_config,
            client_token=client_token,
            existing_run_id=existing_run_id,
            run_id_file=run_id_file,
            profile=profile,
            preflight_fn=preflight_fn,
            status_fn=status_fn,
            start_fn=start_fn,
            resume_fn=resume_fn,
        )


def _execute_check_in_scope(
    run_config: prc.ProjectRunConfig,
    *,
    run_id: str,
    check_fn: Callable[[str], Mapping[str, Any]] | None,
    status_fn: Callable[[str], Mapping[str, Any]] | None,
) -> dict[str, Any]:
    validated_run_id = validate_explicit_run_id(run_id)
    sync_runs_dir = Path(str(run_config.isolation_paths["sync_runs_dir"]))
    orig_dir_str = str(run_config.project.get("original_game_dir") or "")
    orig_dir = Path(orig_dir_str) if orig_dir_str else None
    tl_dir = Path(str(run_config.tl_scope["tl_dir"]))
    orig_before = queue_prepare.hash_directory_files(orig_dir) if orig_dir and orig_dir.is_dir() else {}
    tl_before = queue_prepare.hash_directory_files(tl_dir) if tl_dir.is_dir() else {}

    run_snapshot: dict[str, Any] = {}
    try:
        if status_fn is not None:
            run_snapshot = dict(status_fn(validated_run_id) or {})
        else:
            run_snapshot = dict(SyncRunService(sync_runs_dir).status(validated_run_id) or {})
    except Exception as exc:
        return {
            "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
            "status": "blocked",
            "run_id": validated_run_id,
            "error_code": str(getattr(exc, "code_name", None) or getattr(getattr(exc, "code", None), "value", None) or QUEUE_CHECK_FAILED),
            "error_message": str(exc),
            "model_calls_dispatched": False,
            "writeback_executed": False,
            "valid_translations": extract_valid_translations_summary(),
            "check_conclusion": {},
            "quality_warnings": {},
            "artifacts": {},
        }

    try:
        if check_fn is not None:
            checked_manifest = dict(check_fn(validated_run_id) or {})
        else:
            import gemini_translate_batch as batch

            checked_manifest = dict(batch.check_results(validated_run_id) or {})
    except Exception as exc:
        err_code = str(
            getattr(exc, "code_name", None)
            or getattr(getattr(exc, "code", None), "value", None)
            or QUEUE_CHECK_FAILED
        )
        return {
            "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
            "status": "blocked",
            "run_id": validated_run_id,
            "error_code": err_code,
            "error_message": str(exc),
            "model_calls_dispatched": False,
            "writeback_executed": False,
            "valid_translations": extract_valid_translations_summary(run_snapshot),
            "check_conclusion": {},
            "quality_warnings": {},
            "artifacts": {},
        }

    orig_mutated = _verify_paths_unchanged(
        orig_before,
        queue_prepare.hash_directory_files(orig_dir) if orig_dir and orig_dir.is_dir() else {},
    )
    tl_mutated = _verify_paths_unchanged(
        tl_before,
        queue_prepare.hash_directory_files(tl_dir) if tl_dir.is_dir() else {},
    )
    sections = extract_check_report_sections(
        checked_manifest,
        run_id=validated_run_id,
        run_snapshot=run_snapshot,
    )
    if orig_mutated or tl_mutated:
        return {
            "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
            "status": "blocked",
            "run_id": validated_run_id,
            "error_code": QUEUE_CHECK_WRITEBACK_VIOLATION,
            "error_message": (
                f"Unexpected file mutation during queue-check "
                f"(original={orig_mutated}, tl={tl_mutated})."
            ),
            "model_calls_dispatched": False,
            "writeback_executed": False,
            **sections,
            "artifacts": {},
        }

    artifacts = {
        key: val
        for key, val in (
            ("manifest", str(checked_manifest.get("_manifest_path") or "")),
            ("check_report", str(checked_manifest.get("last_check_report_path") or "")),
            ("quality_findings", str(checked_manifest.get("last_quality_findings_path") or "")),
            ("preview_html", str(checked_manifest.get("preview_html") or "")),
        )
        if val
    }
    return {
        "schema_version": QUEUE_EXECUTION_SCHEMA_VERSION,
        "status": "checked",
        "run_id": validated_run_id,
        "error_code": "",
        "error_message": "",
        "model_calls_dispatched": False,
        "writeback_executed": False,
        **sections,
        "artifacts": artifacts,
    }


def run_project_check(
    run_config: prc.ProjectRunConfig,
    *,
    run_id: str,
    check_fn: Callable[[str], Mapping[str, Any]] | None = None,
    status_fn: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run bound-run P4 check with zero model calls and zero writeback."""
    validated_run_id = validate_explicit_run_id(run_id)
    import translator_runtime as legacy

    if getattr(legacy, "_ISOLATED_PROJECT_RUN_ACTIVE", False):
        return _execute_check_in_scope(
            run_config,
            run_id=validated_run_id,
            check_fn=check_fn,
            status_fn=status_fn,
        )

    import gemini_translate_batch as batch

    with batch._isolated_project_execution_scope(run_config):
        legacy.load_translator_settings(persist_corrected_game_root=False)
        legacy.load_glossary()
        batch.load_batch_settings(tolerate_routing_errors=True)
        return _execute_check_in_scope(
            run_config,
            run_id=validated_run_id,
            check_fn=check_fn,
            status_fn=status_fn,
        )
