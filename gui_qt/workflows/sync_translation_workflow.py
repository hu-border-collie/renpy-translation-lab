"""Durable Sync run workflow state for the GUI (#348 P3).

The workbench never reads ``state.sqlite3`` itself. Every step invokes the
existing ``gemini_translate_batch.py`` machine interface and renders the
schema-v1 envelope returned by #347's service layer. Closing the local worker
never cancels a run: recovery is an explicit ``sync-status`` / ``sync-resume``
action, while an irreversible ``sync-cancel`` is a separate user action.
"""
from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any

from foundation import cli_contract

from gui_qt.reports.progress_display import (
    ProgressCounter,
    ProgressIdentity,
    ProgressMetric,
    ProgressStage,
    UnifiedProgressSnapshot,
)
from gui_qt.workflows.batch_workflow_support import machine_output_args
from gui_qt.workflows.translation_workflow import WorkflowStep, WorkflowUpdate
from gui_qt.user_copy import (
    DURABLE_SYNC_RUN_COPY,
    PROGRESS_DISPLAY_COPY,
    SYNC_TRANSLATION_STEP_COPY,
    format_quality_gate_fact,
    format_safety_fact,
)

DURABLE_SYNC_SCRIPT = "gemini_translate_batch.py"

#: Run statuses whose persisted results may be checked and previewed.
CHECKABLE_RUN_STATUSES = frozenset({"completed", "completed_with_errors"})

#: Run statuses that stop the durable executor.
TERMINAL_RUN_STATUSES = frozenset(
    {"completed", "completed_with_errors", "failed", "cancelled"}
)

STEP_COPY: dict[str, tuple[str, str]] = SYNC_TRANSLATION_STEP_COPY


def parse_machine_envelope(output: str) -> dict[str, Any] | None:
    """Return the schema-v1 envelope contained in command stdout, if valid."""
    try:
        return cli_contract.parse_result_envelope(output)
    except ValueError:
        return None


def _as_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def snapshot_of(envelope: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the durable run snapshot carried by a machine envelope."""
    if not isinstance(envelope, Mapping) or not envelope.get("ok"):
        return {}
    return _as_mapping(envelope.get("result"))


def run_status_of(snapshot: Mapping[str, Any] | None) -> str:
    return str((snapshot or {}).get("run_status") or "").strip()


def _opt_non_neg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def durable_sync_progress_snapshot(
    snapshot: Mapping[str, Any] | None,
    *,
    project_key: str = "",
    run_dir: str = "",
    stopping: bool = False,
) -> UnifiedProgressSnapshot | None:
    """Build a read-only ``UnifiedProgressSnapshot`` from a durable Sync public snapshot."""
    del run_dir
    if not isinstance(snapshot, Mapping) or not snapshot:
        return None

    run_id = str(snapshot.get("run_id") or "").strip()
    run_status = run_status_of(snapshot)
    progress = _as_mapping(snapshot.get("progress"))
    items = _as_mapping(progress.get("items"))
    requests = _as_mapping(progress.get("requests"))
    cancellation = _as_mapping(snapshot.get("cancellation"))
    cancel_requested = bool(cancellation.get("requested"))
    next_action = str(snapshot.get("next_action") or "").strip()

    expected = _opt_non_neg_int(items.get("expected"))
    accepted = _opt_non_neg_int(items.get("accepted"))
    unresolved = _opt_non_neg_int(items.get("unresolved"))
    req_total = _opt_non_neg_int(requests.get("total"))
    req_succeeded = _opt_non_neg_int(requests.get("succeeded"))
    retryable_failed = _opt_non_neg_int(requests.get("retryable_failed"))
    terminal_failed = _opt_non_neg_int(requests.get("terminal_failed"))
    outcome_unknown = _opt_non_neg_int(requests.get("outcome_unknown"))

    has_known_total = (expected is not None and expected > 0) or (
        req_total is not None and req_total > 0
    )

    if run_status == "completed":
        status = "completed"
    elif run_status == "completed_with_errors":
        status = "partial"
    elif run_status == "failed":
        status = "failed"
    elif run_status == "pause_requested":
        status = "waiting"
    elif run_status == "cancelled":
        status = "partial"
    elif run_status == "paused":
        status = "paused_resumable"
    elif stopping or cancel_requested:
        status = "stopping"
    elif run_status in {"created", "preparing", "planning", "queued"}:
        status = "preparing"
    elif run_status in {"waiting", "backoff", "rate_limited"}:
        status = "waiting"
    elif run_status in {"running", "in_progress", "resuming"}:
        status = "running" if has_known_total else "preparing"
    else:
        status = "running" if has_known_total else "preparing"

    if expected is not None and expected > 0:
        primary: ProgressCounter | None = ProgressCounter(
            label=PROGRESS_DISPLAY_COPY["durable_items_label"],
            current=accepted if accepted is not None else 0,
            total=expected,
            unit="条",
            show_percent=True,
        )
        indeterminate = False
    elif req_total is not None and req_total > 0:
        primary = ProgressCounter(
            label=PROGRESS_DISPLAY_COPY["durable_requests_label"],
            current=req_succeeded if req_succeeded is not None else 0,
            total=req_total,
            unit="请求",
            show_percent=True,
        )
        indeterminate = False
    else:
        primary = None
        indeterminate = status not in {"completed", "partial", "failed", "paused_resumable"}

    metrics: list[ProgressMetric] = []
    if primary is None:
        metrics.append(
            ProgressMetric(
                category="unknown",
                label=PROGRESS_DISPLAY_COPY["durable_effective_progress_label"],
                value=None,
            )
        )
    elif (expected is not None and expected > 0) and (req_total is not None and req_total > 0):
        metrics.append(
            ProgressMetric(
                category="valid",
                label=PROGRESS_DISPLAY_COPY["durable_requests_label"],
                value=req_succeeded,
                total=req_total,
                unit="请求",
            )
        )
    if unresolved is not None and unresolved > 0:
        metrics.append(
            ProgressMetric(
                category="incomplete",
                label=PROGRESS_DISPLAY_COPY["durable_unresolved_label"],
                value=unresolved,
                unit="条",
            )
        )
    if retryable_failed is not None and retryable_failed > 0:
        metrics.append(
            ProgressMetric(
                category="failed",
                label=PROGRESS_DISPLAY_COPY["durable_retryable_failed_label"],
                value=retryable_failed,
            )
        )
    if terminal_failed is not None and terminal_failed > 0:
        metrics.append(
            ProgressMetric(
                category="failed",
                label=PROGRESS_DISPLAY_COPY["durable_terminal_failed_label"],
                value=terminal_failed,
            )
        )
    if outcome_unknown is not None and outcome_unknown > 0:
        metrics.append(
            ProgressMetric(
                category="unknown",
                label=DURABLE_SYNC_RUN_COPY["outcome_unknown_fact"],
                value=outcome_unknown,
            )
        )

    stage_label = (
        PROGRESS_DISPLAY_COPY["status_labels"]["stopping"]
        if status == "stopping"
        else DURABLE_SYNC_RUN_COPY["status_labels"].get(
            run_status,
            run_status or DURABLE_SYNC_RUN_COPY["status_unknown"],
        )
    )
    next_action_hint = (
        DURABLE_SYNC_RUN_COPY["next_action_labels"].get(next_action, next_action)
        if next_action
        else ""
    )
    return UnifiedProgressSnapshot(
        identity=ProgressIdentity(
            project_key=project_key,
            task_kind="sync_translation",
            run_id=run_id,
        ),
        status=status,
        visible=True,
        stage=ProgressStage(label=stage_label),
        primary=primary,
        indeterminate=indeterminate,
        metrics=tuple(metrics),
        next_action_hint=next_action_hint,
        eta_seconds=None,
        source="durable_sync_snapshot",
    )


def durable_sync_facts(
    snapshot: Mapping[str, Any] | None,
    *,
    run_dir: str = "",
) -> list[str]:
    """Render the public snapshot fields the GUI is allowed to show."""
    snapshot = _as_mapping(snapshot)
    if not snapshot:
        return []
    progress = _as_mapping(snapshot.get("progress"))
    requests = _as_mapping(progress.get("requests"))
    items = _as_mapping(progress.get("items"))
    usage = _as_mapping(progress.get("usage"))
    from execution.sync_response_failure import failure_lines

    facts: list[str] = []
    run_id = str(snapshot.get("run_id") or "").strip()
    if run_id:
        facts.append(f"{DURABLE_SYNC_RUN_COPY['run_label']}：{run_id}")
    if run_dir:
        facts.append(f"{DURABLE_SYNC_RUN_COPY['run_dir_label']}：{run_dir}")
    status_label = DURABLE_SYNC_RUN_COPY["status_labels"].get(
        run_status_of(snapshot),
        run_status_of(snapshot) or DURABLE_SYNC_RUN_COPY["status_unknown"],
    )
    facts.append(f"{DURABLE_SYNC_RUN_COPY['status_label']}：{status_label}")
    budget = _as_mapping(snapshot.get("budget_usage"))
    if budget and (snapshot.get("dispatch_control") or {}).get("supported"):
        facts.append(DURABLE_SYNC_RUN_COPY["budget_usage"].format(**budget))
    queries = _as_mapping(snapshot.get("query_preparation"))
    if queries:
        facts.append(DURABLE_SYNC_RUN_COPY["query_preparation_fact"].format(
            saved=queries.get("saved_queries", 0),
            reused=queries.get("reused_queries", 0),
            new=queries.get("new_queries", 0),
        ))
    plan_prep = _as_mapping(snapshot.get("plan_preparation"))
    plan_stages = _as_mapping(plan_prep.get("stages"))
    if plan_stages:
        loading = _as_mapping(plan_stages.get("loading"))
        querying = _as_mapping(plan_stages.get("querying"))
        retrieving = _as_mapping(plan_stages.get("retrieving"))
        freezing = _as_mapping(plan_stages.get("freezing"))
        facts.append(DURABLE_SYNC_RUN_COPY["plan_preparation_fact"].format(
            total=float(plan_prep.get("total_elapsed_seconds") or 0.0),
            load=float(loading.get("elapsed_seconds") or 0.0),
            query=float(querying.get("elapsed_seconds") or 0.0),
            retrieve=float(retrieving.get("elapsed_seconds") or 0.0),
            freeze=float(freezing.get("elapsed_seconds") or 0.0),
            source_loads=_as_int(loading.get("source_loads")),
            history_loads=_as_int(loading.get("history_loads")),
        ))
    frozen_profile = _as_mapping(snapshot.get("frozen_profile"))
    provider = str(frozen_profile.get("provider") or "").strip()
    model = str(frozen_profile.get("model") or "").strip()
    if provider or model:
        unknown = DURABLE_SYNC_RUN_COPY["status_unknown"]
        facts.append(
            DURABLE_SYNC_RUN_COPY["model_fact"].format(
                provider=provider or unknown,
                model=model or unknown,
            )
        )
    expected = _as_int(items.get("expected"))
    accepted = _as_int(items.get("accepted"))
    unresolved = _as_int(items.get("unresolved"))
    if expected or accepted or unresolved:
        facts.append(
            f"条目：已接受 {accepted}/{expected}，未解决 {unresolved}"
        )
    total = _as_int(requests.get("total"))
    if total:
        succeeded = _as_int(requests.get("succeeded"))
        pending = _as_int(requests.get("pending"))
        in_flight = _as_int(requests.get("in_flight"))
        facts.append(
            f"请求：完成 {succeeded}/{total}，等待 {pending}，进行中 {in_flight}"
        )
    policy_info = _as_mapping(snapshot.get("policy"))
    if policy_info:
        defaults = _as_mapping(policy_info.get("defaults"))
        policy_bits: list[str] = []
        if policy_info.get("max_total_attempts_per_run") is not None:
            default_att = defaults.get("max_total_attempts_per_run")
            suffix = f"（默认 {default_att}）" if default_att is not None else ""
            policy_bits.append(f"尝试上限 {policy_info['max_total_attempts_per_run']} 次{suffix}")
        if policy_info.get("max_elapsed_seconds") is not None:
            default_time = defaults.get("max_elapsed_seconds")
            suffix = f"（默认 {default_time} 秒）" if default_time is not None else ""
            policy_bits.append(f"整轮时限 {policy_info['max_elapsed_seconds']} 秒{suffix}")
        if policy_info.get("attempt_timeout_seconds") is not None:
            policy_bits.append(f"单次请求超时 {policy_info['attempt_timeout_seconds']} 秒")
        if policy_info.get("max_in_flight") is not None:
            policy_bits.append(f"并发 {policy_info['max_in_flight']}")
        if policy_bits:
            label = "生效预算：" if snapshot.get("policy_history") else "冻结预算："
            facts.append(label + "，".join(policy_bits))
    budget_stop_reason = str(snapshot.get("budget_stop_reason") or "").strip()
    if budget_stop_reason:
        labels = DURABLE_SYNC_RUN_COPY.get("budget_stop_reason_labels") or {}
        label = labels.get(budget_stop_reason, budget_stop_reason)
        facts.append(f"预算停止原因：{label}（{budget_stop_reason}）")
    run_budget = _as_mapping(snapshot.get("run_budget"))
    if run_budget:
        from execution.sync_run_budget import format_run_budget_detail_lines

        facts.extend(format_run_budget_detail_lines(run_budget))
    retryable_failed = _as_int(requests.get("retryable_failed"))
    terminal_failed = _as_int(requests.get("terminal_failed"))
    if retryable_failed:
        facts.append(f"可重试失败请求：{retryable_failed}")
    if terminal_failed:
        facts.append(f"无法解决请求：{terminal_failed}")
    outcome_unknown = _as_int(requests.get("outcome_unknown"))
    if outcome_unknown:
        facts.append(
            f"{DURABLE_SYNC_RUN_COPY['outcome_unknown_fact']}：{outcome_unknown}"
        )
    cancellation = _as_mapping(snapshot.get("cancellation"))
    if cancellation.get("requested"):
        facts.append(DURABLE_SYNC_RUN_COPY["cancel_requested_fact"])
    tokens = usage.get("total_tokens")
    if tokens is not None:
        facts.append(f"已知 Token：{_as_int(tokens)}")
    estimated = usage.get("estimated_cost")
    if estimated is not None:
        facts.append(f"预估成本：{estimated}")
    actual = usage.get("actual_cost")
    if actual is not None:
        facts.append(f"已知成本：{actual}")
    derive_reuse = _as_mapping(snapshot.get("derive_reuse"))
    reuse_summary = _as_mapping(derive_reuse.get("summary"))
    if reuse_summary:
        facts.append(
            DURABLE_SYNC_RUN_COPY["derive_reuse_fact"].format(
                reused_items=_as_int(reuse_summary.get("reusable_translation_items")),
                total_items=_as_int(reuse_summary.get("total_items")),
                reused_chunks=_as_int(reuse_summary.get("reusable_retrieval_chunks")),
                re_retrieve_chunks=_as_int(reuse_summary.get("re_retrieve_chunks")),
            )
        )
    next_action = str(snapshot.get("next_action") or "").strip()
    facts.extend(failure_lines(snapshot))
    if next_action:
        label = DURABLE_SYNC_RUN_COPY["next_action_labels"].get(
            next_action, next_action
        )
        facts.append(f"{DURABLE_SYNC_RUN_COPY['next_action_label']}：{label}")
    return facts


class SyncTranslationWorkflow:
    """Plan one durable Sync run across explicit, user-visible machine steps."""

    def __init__(
        self,
        pending_steps: list[str] | tuple[str, ...] = (),
        *,
        operation: str = "",
        run_id: str = "",
        profile_id: str = "",
        retry_unknown: bool = False,
        exclude_unknown: bool = False,
        history_recovery_pending: bool = False,
        allow_segmented_run: bool = False,
        reuse_accepted_on_model_change: bool = False,
        reuse_frozen_context: bool = True,
    ) -> None:
        self.manifest_path = ""
        self.run_id = str(run_id or "")
        self.created_run_id = ""
        self.profile_id = str(profile_id or "").strip()
        self.run_dir = ""
        self.run_snapshot: dict[str, Any] | None = None
        self.preview_ready = False
        self.check_already_applied = False
        self.history_recovery_pending = history_recovery_pending
        #: Path of the checked manifest that bound the writeable preview.
        self.check_manifest = ""
        self.preview_html = ""
        self.operation = str(operation or "")
        self._retry_unknown = bool(retry_unknown)
        self._exclude_unknown = bool(exclude_unknown)
        self._allow_segmented_run = bool(allow_segmented_run)
        self._reuse_accepted_on_model_change = bool(reuse_accepted_on_model_change)
        self._reuse_frozen_context = bool(reuse_frozen_context)
        self.segmented_run_budget: dict[str, Any] | None = None
        self._segmented_retry_step = ""
        self.query_confirmation_token = ""
        self._query_retry_token = ""
        self.rag_confirmation_token = ""
        self._rag_retry_token = ""
        self._pending_steps = list(pending_steps)
        self.resume_args: list[str] = []

    # -- constructors -------------------------------------------------

    @classmethod
    def start_new(
        cls,
        profile_id: str = "",
        *,
        allow_segmented_run: bool = False,
    ) -> "SyncTranslationWorkflow":
        """Start a fresh durable run and check its results when terminal."""
        return cls(
            ["sync-start"],
            operation="start",
            profile_id=profile_id,
            allow_segmented_run=allow_segmented_run,
        )

    @classmethod
    def query_latest(cls) -> "SyncTranslationWorkflow":
        """Query the latest durable run without resuming or spending quota."""
        return cls(["sync-status"], operation="query")

    @classmethod
    def resume_latest(cls) -> "SyncTranslationWorkflow":
        """Query the latest run, then resume or check it when appropriate."""
        return cls(["sync-status"], operation="resume")

    @classmethod
    def resume_run(cls, run_id: str) -> "SyncTranslationWorkflow":
        return cls(["sync-resume"], operation="resume", run_id=run_id)

    @classmethod
    def cancel_run(cls, run_id: str) -> "SyncTranslationWorkflow":
        return cls(["sync-cancel"], operation="cancel", run_id=run_id)

    @classmethod
    def derive_run(
        cls,
        run_id: str,
        *,
        profile_id: str = "",
        retry_unknown: bool = False,
        exclude_unknown: bool = False,
        allow_segmented_run: bool = False,
        reuse_accepted_on_model_change: bool = False,
        reuse_frozen_context: bool = True,
    ) -> "SyncTranslationWorkflow":
        return cls(
            ["sync-derive"],
            operation="derive",
            run_id=run_id,
            profile_id=profile_id,
            retry_unknown=retry_unknown,
            exclude_unknown=exclude_unknown,
            allow_segmented_run=allow_segmented_run,
            reuse_accepted_on_model_change=reuse_accepted_on_model_change,
            reuse_frozen_context=reuse_frozen_context,
        )

    @classmethod
    def check_run(cls, run_id: str) -> "SyncTranslationWorkflow":
        return cls(["check"], operation="check", run_id=run_id)

    @classmethod
    def apply_run(cls, run_id: str, *, history_recovery_pending: bool = False) -> "SyncTranslationWorkflow":
        return cls(
            ["apply"], operation="apply", run_id=run_id,
            history_recovery_pending=history_recovery_pending,
        )

    # -- step planning -------------------------------------------------

    def current_step(self) -> WorkflowStep | None:
        if not self._pending_steps:
            return None
        key = self._pending_steps[0]
        heading, message = STEP_COPY.get(key, ("正在运行同步任务", ""))
        if key == "apply" and self.history_recovery_pending:
            heading = DURABLE_SYNC_RUN_COPY["rag_recovery_running"]
            message = DURABLE_SYNC_RUN_COPY["rag_recovery_running_message"]
        return WorkflowStep(
            key=key,
            args=self._step_args(key),
            heading=heading,
            message=message,
            script_basename=DURABLE_SYNC_SCRIPT,
        )

    def derive_preview_args(self) -> list[str]:
        """Preview the same profile and reuse choices that will be dispatched."""
        args = self._step_args("sync-derive")
        args.insert(2, "--preview")
        return args

    def _step_args(self, key: str) -> list[str]:
        if key == "sync-start":
            args = ["sync-start"]
            if self.profile_id:
                args.extend(["--profile", self.profile_id])
            if self._query_retry_token:
                args.extend(["--retry-unknown-embedding", self._query_retry_token])
            if self._allow_segmented_run:
                args.append("--allow-segmented-run")
        elif key == "sync-status":
            args = ["sync-status", "--run-id", self.run_id] if self.run_id else [
                "sync-status",
                "--latest",
            ]
        elif key == "sync-resume":
            args = ["sync-resume", self.run_id, *self.resume_args]
        elif key == "sync-cancel":
            args = ["sync-cancel", self.run_id]
        elif key == "sync-derive":
            args = ["sync-derive", self.run_id]
            if self.profile_id:
                args.extend(["--profile", self.profile_id])
            if self._reuse_accepted_on_model_change:
                args.append("--reuse-accepted-on-model-change")
            if not self._reuse_frozen_context:
                args.append("--no-reuse-frozen-context")
            if self._exclude_unknown:
                args.append("--exclude-unknown")
            elif self._retry_unknown:
                args.extend(["--retry-unknown", "--ack-duplicate-billing-risk"])
            if self._allow_segmented_run:
                args.append("--allow-segmented-run")
        elif key == "check":
            args = ["check", self.run_id]
        elif key == "apply":
            args = ["apply", self.run_id]
            if self._rag_retry_token:
                args.extend(["--retry-unknown-rag", self._rag_retry_token])
        else:  # pragma: no cover - constructors own the step vocabulary
            raise ValueError(f"Unknown durable Sync step: {key}")
        return machine_output_args(args)

    # -- step completion -----------------------------------------------

    def complete_current_step(self, exit_code: int, output: str) -> WorkflowUpdate:
        if not self._pending_steps:
            return WorkflowUpdate(
                status="failed",
                heading=DURABLE_SYNC_RUN_COPY["anomaly_heading"],
                message=DURABLE_SYNC_RUN_COPY["anomaly_message"],
                facts=[],
            )
        key = self._pending_steps.pop(0)
        if key == "apply":
            self._rag_retry_token = ""
            self.rag_confirmation_token = ""
        envelope = parse_machine_envelope(output)
        if envelope is None:
            return self._interrupted_update(key, exit_code, output)
        if not envelope.get("ok"):
            return self._error_update(key, envelope)
        handler = getattr(self, f"_complete_{key.replace('-', '_')}")
        return handler(envelope)

    def _interrupted_update(
        self,
        key: str,
        exit_code: int,
        output: str,
    ) -> WorkflowUpdate:
        self._pending_steps.clear()
        facts = [f"退出码：{exit_code}"] if exit_code else []
        if output.strip():
            facts.append(DURABLE_SYNC_RUN_COPY["log_hint_fact"])
        if key in {"sync-start", "sync-derive"} and self.created_run_id:
            self.run_id = self.created_run_id
            self.operation = "recover"
            self._pending_steps.append("sync-status")
            return WorkflowUpdate(
                status="waiting",
                heading=DURABLE_SYNC_RUN_COPY["interrupted_locate_heading"],
                message=DURABLE_SYNC_RUN_COPY["interrupted_locate_message"],
                facts=facts,
                should_continue=True,
                timeline_step_key="sync-status",
            )
        message_key = {
            "sync-start": "plan_preparation_interrupted",
            "sync-resume": "worker_stopped_message",
        }.get(key, "command_interrupted_message")
        return WorkflowUpdate(
            status="failed",
            heading=DURABLE_SYNC_RUN_COPY["interrupted_heading"],
            message=DURABLE_SYNC_RUN_COPY[message_key],
            facts=facts,
        )

    def _error_update(
        self,
        key: str,
        envelope: Mapping[str, Any],
    ) -> WorkflowUpdate:
        self._pending_steps.clear()
        error = _as_mapping(envelope.get("error"))
        code = str(error.get("code") or "").strip()
        if key == "sync-start" and code == "SYNC_PLAN_QUERY_OUTCOME_UNKNOWN":
            token = _as_mapping(error.get("details")).get("confirmation_token")
            if isinstance(token, str) and re.fullmatch(r"[0-9a-f]{64}", token):
                self.query_confirmation_token = token
        details = _as_mapping(error.get("details"))
        if key in {"sync-start", "sync-derive"} and code == "SYNC_RUN_BUDGET_EXHAUSTED":
            if details.get("segmented_execution_supported"):
                self.segmented_run_budget = dict(details)
                self._segmented_retry_step = key
        message = DURABLE_SYNC_RUN_COPY["error_messages"].get(code)
        if code == "SYNC_RUN_BUDGET_EXHAUSTED" and str(error.get("message") or "").strip():
            message = str(error.get("message")).strip()
        if not message:
            message = DURABLE_SYNC_RUN_COPY["error_fallback"].format(code=code or "UNKNOWN")
        facts = [f"错误码：{code}"] if code else []
        if code == "SYNC_RUN_BUDGET_EXHAUSTED" and details:
            from execution.sync_run_budget import format_run_budget_detail_lines

            facts.extend(format_run_budget_detail_lines(details))
        if key == "sync-status" and code == "SYNC_RUN_NOT_FOUND":
            return WorkflowUpdate(
                status="warning",
                heading=DURABLE_SYNC_RUN_COPY["no_run_heading"],
                message=message,
                facts=facts,
            )
        return WorkflowUpdate(
            status="failed",
            heading=DURABLE_SYNC_RUN_COPY["failed_heading"],
            message=message,
            facts=facts,
        )

    def confirm_segmented_run(self) -> WorkflowUpdate:
        """Queue one segmented retry after explicit user confirmation."""
        if not self.segmented_run_budget or not self._segmented_retry_step:
            raise ValueError("No segmented run confirmation is pending.")
        step_key = self._segmented_retry_step
        self.segmented_run_budget = None
        self._segmented_retry_step = ""
        self._allow_segmented_run = True
        self._pending_steps.append(step_key)
        return WorkflowUpdate(
            status="running",
            heading=DURABLE_SYNC_RUN_COPY["segmented_retry_heading"],
            message=DURABLE_SYNC_RUN_COPY["segmented_retry_continue"],
            facts=[],
            should_continue=True,
            timeline_step_key=step_key,
        )

    def confirm_query_retry(self) -> WorkflowUpdate:
        """Queue one retry after the workbench confirms the billing risk."""
        if not self.query_confirmation_token:
            raise ValueError("No query retry is pending.")
        self._query_retry_token = self.query_confirmation_token
        self.query_confirmation_token = ""
        self._pending_steps.append("sync-start")
        return WorkflowUpdate(
            status="running",
            heading=DURABLE_SYNC_RUN_COPY["query_retry_heading"],
            message=DURABLE_SYNC_RUN_COPY["query_retry_continue"],
            facts=[],
            should_continue=True,
            timeline_step_key="sync-start",
        )

    def confirm_rag_retry(self) -> WorkflowUpdate:
        """Queue only the history batch covered by the user's confirmation."""
        if not self.rag_confirmation_token:
            raise ValueError("No history retry is pending.")
        self._rag_retry_token = self.rag_confirmation_token
        self.rag_confirmation_token = ""
        self._pending_steps.append("apply")
        return WorkflowUpdate(
            status="running",
            heading=DURABLE_SYNC_RUN_COPY["rag_recovery_running"],
            message=DURABLE_SYNC_RUN_COPY["rag_recovery_running_message"],
            facts=[],
            should_continue=True,
            timeline_step_key="apply",
        )

    def _record_snapshot(self, envelope: Mapping[str, Any]) -> dict[str, Any]:
        snapshot = snapshot_of(envelope)
        self.run_snapshot = snapshot
        run_id = str(snapshot.get("run_id") or "").strip()
        if run_id:
            self.run_id = run_id
        artifacts = _as_mapping(envelope.get("artifacts"))
        run_dir = str(artifacts.get("run_dir") or "").strip()
        if run_dir:
            self.run_dir = run_dir
        return snapshot

    def _queue_check_after_run(self) -> None:
        if "check" not in self._pending_steps:
            self._pending_steps.insert(0, "check")

    def _complete_sync_start(self, envelope: Mapping[str, Any]) -> WorkflowUpdate:
        return self._complete_run_step(envelope, heading_key="started")

    def _complete_sync_resume(self, envelope: Mapping[str, Any]) -> WorkflowUpdate:
        return self._complete_run_step(envelope, heading_key="resumed")

    def _complete_run_step(
        self,
        envelope: Mapping[str, Any],
        *,
        heading_key: str,
    ) -> WorkflowUpdate:
        snapshot = self._record_snapshot(envelope)
        status = run_status_of(snapshot)
        facts = durable_sync_facts(snapshot, run_dir=self.run_dir)
        if status in CHECKABLE_RUN_STATUSES:
            self._queue_check_after_run()
            return WorkflowUpdate(
                status="running",
                heading=DURABLE_SYNC_RUN_COPY["terminal_heading"],
                message=DURABLE_SYNC_RUN_COPY["terminal_message"],
                facts=facts,
                should_continue=True,
                timeline_step_key="check",
            )
        if status == "cancelled":
            return WorkflowUpdate(
                status="warning",
                heading=DURABLE_SYNC_RUN_COPY["cancelled_heading"],
                message=DURABLE_SYNC_RUN_COPY["cancelled_message"],
                facts=facts,
                timeline_step_key="sync-cancel",
            )
        if status == "failed":
            return WorkflowUpdate(
                status="failed",
                heading=DURABLE_SYNC_RUN_COPY["failed_heading"],
                message=DURABLE_SYNC_RUN_COPY["run_failed_message"],
                facts=facts,
            )
        if status in {"pause_requested", "paused"}:
            return WorkflowUpdate(
                status="waiting", heading=DURABLE_SYNC_RUN_COPY["status_labels"][status],
                message=DURABLE_SYNC_RUN_COPY[status], facts=facts,
            )
        if status == "cancel_requested":
            return WorkflowUpdate(
                status="waiting",
                heading=DURABLE_SYNC_RUN_COPY["cancel_wait_heading"],
                message=DURABLE_SYNC_RUN_COPY["cancel_wait_message"],
                facts=facts,
            )
        return WorkflowUpdate(
            status="waiting",
            heading=DURABLE_SYNC_RUN_COPY[heading_key],
            message=DURABLE_SYNC_RUN_COPY["run_pending_message"],
            facts=facts,
        )

    def _complete_sync_status(self, envelope: Mapping[str, Any]) -> WorkflowUpdate:
        snapshot = self._record_snapshot(envelope)
        facts = durable_sync_facts(snapshot, run_dir=self.run_dir)
        next_action = str(snapshot.get("next_action") or "").strip()
        status = run_status_of(snapshot)
        if self.operation == "recover":
            if next_action == "derive":
                message = DURABLE_SYNC_RUN_COPY["recover_located_derive_message"]
            elif status in TERMINAL_RUN_STATUSES:
                message = DURABLE_SYNC_RUN_COPY["recover_located_terminal_message"]
            else:
                message = DURABLE_SYNC_RUN_COPY["recover_located_message"]
            return WorkflowUpdate(
                status="warning",
                heading=DURABLE_SYNC_RUN_COPY["recover_located_heading"],
                message=message,
                facts=facts,
            )
        if self.operation == "resume":
            if next_action == "resume":
                self._pending_steps.insert(0, "sync-resume")
                if "check" not in self._pending_steps:
                    self._pending_steps.insert(1, "check")
                return WorkflowUpdate(
                    status="running",
                    heading=DURABLE_SYNC_RUN_COPY["recover_heading"],
                    message=DURABLE_SYNC_RUN_COPY["recover_message"],
                    facts=facts,
                    should_continue=True,
                    timeline_step_key="sync-resume",
                )
            if next_action == "check":
                self._queue_check_after_run()
                return WorkflowUpdate(
                    status="running",
                    heading=DURABLE_SYNC_RUN_COPY["terminal_heading"],
                    message=DURABLE_SYNC_RUN_COPY["terminal_message"],
                    facts=facts,
                    should_continue=True,
                    timeline_step_key="check",
                )
        if status in CHECKABLE_RUN_STATUSES and next_action == "check":
            return WorkflowUpdate(
                status="done",
                heading=DURABLE_SYNC_RUN_COPY["completed_heading"],
                message=DURABLE_SYNC_RUN_COPY["completed_message"],
                facts=facts,
            )
        if next_action == "derive":
            return WorkflowUpdate(
                status="warning",
                heading=DURABLE_SYNC_RUN_COPY["derive_heading"],
                message=DURABLE_SYNC_RUN_COPY["derive_message"],
                facts=facts,
            )
        if next_action == "wait_pause":
            return WorkflowUpdate(
                status="waiting", heading=DURABLE_SYNC_RUN_COPY["status_labels"]["pause_requested"],
                message=DURABLE_SYNC_RUN_COPY["pause_requested"], facts=facts,
            )
        if next_action == "wait_cancel":
            return WorkflowUpdate(
                status="waiting",
                heading=DURABLE_SYNC_RUN_COPY["cancel_wait_heading"],
                message=DURABLE_SYNC_RUN_COPY["cancel_wait_message"],
                facts=facts,
            )
        return WorkflowUpdate(
            status="waiting",
            heading=DURABLE_SYNC_RUN_COPY["pending_heading"],
            message=DURABLE_SYNC_RUN_COPY["pending_message"],
            facts=facts,
        )

    def _complete_sync_cancel(self, envelope: Mapping[str, Any]) -> WorkflowUpdate:
        snapshot = self._record_snapshot(envelope)
        facts = durable_sync_facts(snapshot, run_dir=self.run_dir)
        status = run_status_of(snapshot)
        if status == "cancelled":
            return WorkflowUpdate(
                status="warning",
                heading=DURABLE_SYNC_RUN_COPY["cancelled_heading"],
                message=DURABLE_SYNC_RUN_COPY["cancel_done_message"],
                facts=facts,
            )
        if status in {"pause_requested", "paused"}:
            return WorkflowUpdate(
                status="waiting", heading=DURABLE_SYNC_RUN_COPY["status_labels"][status],
                message=DURABLE_SYNC_RUN_COPY[status], facts=facts,
            )
        if status == "cancel_requested":
            return WorkflowUpdate(
                status="waiting",
                heading=DURABLE_SYNC_RUN_COPY["cancel_wait_heading"],
                message=DURABLE_SYNC_RUN_COPY["cancel_wait_message"],
                facts=facts,
                timeline_step_key="sync-cancel",
            )
        if status in CHECKABLE_RUN_STATUSES:
            return WorkflowUpdate(
                status="warning",
                heading=DURABLE_SYNC_RUN_COPY["cancel_missed_heading"],
                message=DURABLE_SYNC_RUN_COPY["cancel_missed_message"],
                facts=facts,
            )
        return WorkflowUpdate(
            status="waiting",
            heading=DURABLE_SYNC_RUN_COPY["cancel_wait_heading"],
            message=DURABLE_SYNC_RUN_COPY["cancel_unknown_message"],
            facts=facts,
        )

    def _complete_sync_derive(self, envelope: Mapping[str, Any]) -> WorkflowUpdate:
        snapshot = self._record_snapshot(envelope)
        facts = durable_sync_facts(snapshot, run_dir=self.run_dir)
        status = run_status_of(snapshot)
        if status in CHECKABLE_RUN_STATUSES:
            self._queue_check_after_run()
            return WorkflowUpdate(
                status="running",
                heading=DURABLE_SYNC_RUN_COPY["derived_heading"],
                message=DURABLE_SYNC_RUN_COPY["derived_message"],
                facts=facts,
                should_continue=True,
                timeline_step_key="check",
            )
        return WorkflowUpdate(
            status="waiting",
            heading=DURABLE_SYNC_RUN_COPY["derived_heading"],
            message=DURABLE_SYNC_RUN_COPY["run_pending_message"],
            facts=facts,
        )

    def _complete_check(self, envelope: Mapping[str, Any]) -> WorkflowUpdate:
        result = _as_mapping(envelope.get("result"))
        check = _as_mapping(result.get("check"))
        gate = _as_mapping(check.get("writeback_gate"))
        decision = str(gate.get("decision") or "").strip()
        safety = str(check.get("safety_level") or "")
        quality_gate = _as_mapping(check.get("quality_gate"))
        check_status = str(check.get("check_status") or envelope.get("status") or "")
        artifacts = _as_mapping(envelope.get("artifacts"))
        self.check_manifest = str(artifacts.get("manifest") or "").strip()
        self.preview_html = str(artifacts.get("preview_html") or "").strip()
        facts = []
        if safety:
            facts.append(format_safety_fact(safety, prefix="结构检查"))
        if quality_gate:
            facts.append(format_quality_gate_fact(quality_gate))
        if self.run_id:
            facts.append(f"{DURABLE_SYNC_RUN_COPY['run_label']}：{self.run_id}")
        if self.check_manifest:
            facts.append(f"{DURABLE_SYNC_RUN_COPY['check_manifest_label']}：{self.check_manifest}")
        self.check_already_applied = check_status == "already_applied"
        if self.check_already_applied:
            return WorkflowUpdate(
                status="done",
                heading=DURABLE_SYNC_RUN_COPY["already_applied_heading"],
                message=DURABLE_SYNC_RUN_COPY["check_already_applied_message"],
                facts=facts,
            )
        self.history_recovery_pending = check.get("history_recovery_pending") is True
        if self.history_recovery_pending:
            return WorkflowUpdate(
                status="warning",
                heading=DURABLE_SYNC_RUN_COPY["rag_pending_heading"],
                message=DURABLE_SYNC_RUN_COPY["rag_recovery_message"],
                facts=facts,
            )
        self.preview_ready = decision == "allow"
        if self.preview_ready:
            status = "warning" if check_status == "ready_with_warnings" else "done"
            return WorkflowUpdate(
                status=status,
                heading=DURABLE_SYNC_RUN_COPY["check_ready_heading"],
                message=DURABLE_SYNC_RUN_COPY["check_ready_message"],
                facts=facts,
            )
        reason = str(gate.get("reason") or gate.get("message") or "").strip()
        message = DURABLE_SYNC_RUN_COPY["check_blocked_message"]
        if reason:
            message = f"{message}（{reason}）"
        return WorkflowUpdate(
            status="warning",
            heading=DURABLE_SYNC_RUN_COPY["check_blocked_heading"],
            message=message,
            facts=facts,
        )

    def _complete_apply(self, envelope: Mapping[str, Any]) -> WorkflowUpdate:
        result = _as_mapping(envelope.get("result"))
        apply_result = _as_mapping(result.get("apply"))
        rag_recovery = _as_mapping(apply_result.get("rag_recovery"))
        last_result = str(apply_result.get("last_apply_result") or "").strip()
        applied_files = apply_result.get("applied_files")
        facts: list[str] = []
        if isinstance(applied_files, list):
            facts.append(f"已写回文件：{len(applied_files)} 个")
        if last_result:
            facts.append(f"写回结果：{last_result}")
        resumed = int(rag_recovery.get("resumed_embeddings") or 0)
        if resumed:
            facts.append(DURABLE_SYNC_RUN_COPY["rag_resumed_fact"].format(count=resumed))
        heading = (
            DURABLE_SYNC_RUN_COPY["already_applied_heading"]
            if last_result == "already_applied"
            else DURABLE_SYNC_RUN_COPY["applied_heading"]
        )
        message = (
            DURABLE_SYNC_RUN_COPY["already_applied_message"]
            if last_result == "already_applied"
            else DURABLE_SYNC_RUN_COPY["applied_message"]
        )
        self.preview_ready = False
        if _as_int(rag_recovery.get("pending_files")) > 0:
            message_key = "rag_recovery_message" if self.history_recovery_pending else "rag_pending_message"
            self.history_recovery_pending = True
            unknown = _as_int(rag_recovery.get("unknown_batches"))
            if unknown:
                token = rag_recovery.get("confirmation_token")
                if isinstance(token, str) and re.fullmatch(r"[0-9a-f]{64}", token):
                    self.rag_confirmation_token = token
                facts.append(DURABLE_SYNC_RUN_COPY["rag_unknown_fact"].format(count=unknown))
                message_key = "rag_unknown_message"
            return WorkflowUpdate(
                status="warning",
                heading=DURABLE_SYNC_RUN_COPY["rag_pending_heading"],
                message=DURABLE_SYNC_RUN_COPY[message_key],
                facts=facts,
            )
        return WorkflowUpdate(
            status="done",
            heading=heading,
            message=message,
            facts=facts,
        )
