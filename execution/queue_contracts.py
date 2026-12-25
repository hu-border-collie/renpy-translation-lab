"""Pure contracts for the persistent Ren'Py background queue (issue #718, P2).

This module defines the stable enums, error codes, mode-to-stage mapping,
ID generators, and non-writeback validation rules shared by the SQLite store,
background worker, CLI, and future GUI task center (#721). It performs no I/O.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import json
from typing import Any, Mapping, Sequence
import uuid

from foundation import cli_contract

QUEUE_SCHEMA_VERSION = 2
QUEUE_JOB_PREFIX = "queue-job-v1-"
QUEUE_ITEM_PREFIX = "queue-item-"
QUEUE_ATTEMPT_PREFIX = "queue-attempt-"
DEFAULT_WORKER_LEASE_KEY = "global"

VALID_STAGE_NAMES = ("prepare", "translate", "check")
FORBIDDEN_STAGE_NAMES = frozenset(
    {
        "apply",
        "apply_revisions",
        "work_apply",
        "work_preview",
        "sync_revisions",
        "repair",
    }
)


class QueueMode(str, Enum):
    """Supported multi-project queue modes from Epic #716."""

    PREPARE_ONLY = "prepare_only"
    TRANSLATE_ONLY = "translate_only"
    PREPARE_AND_TRANSLATE = "prepare_and_translate"
    CHECK_ONLY = "check_only"


MODE_STAGES: dict[QueueMode, tuple[str, ...]] = {
    QueueMode.PREPARE_ONLY: ("prepare",),
    QueueMode.TRANSLATE_ONLY: ("translate", "check"),
    QueueMode.PREPARE_AND_TRANSLATE: ("prepare", "translate", "check"),
    QueueMode.CHECK_ONLY: ("check",),
}


class JobStatus(str, Enum):
    """Queue job lifecycle."""

    PENDING = "pending"
    RUNNING = "running"
    PAUSE_REQUESTED = "pause_requested"
    PAUSED = "paused"
    STOP_REQUESTED = "stop_requested"
    STOPPED = "stopped"
    COMPLETED = "completed"
    COMPLETED_WITH_ERRORS = "completed_with_errors"
    FAILED = "failed"


class ItemStatus(str, Enum):
    """Per-project item lifecycle within a queue job."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"
    STOPPED = "stopped"


class StageStatus(str, Enum):
    """Per-stage lifecycle within a queue item."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"
    STOPPED = "stopped"


class AttemptStatus(str, Enum):
    """Individual execution attempt lifecycle for a stage."""

    CLAIMED = "claimed"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    INTERRUPTED = "interrupted"
    OUTCOME_UNKNOWN = "outcome_unknown"
    CANCELLED = "cancelled"


TERMINAL_JOB_STATUSES = frozenset(
    {
        JobStatus.STOPPED,
        JobStatus.COMPLETED,
        JobStatus.COMPLETED_WITH_ERRORS,
        JobStatus.FAILED,
    }
)
RUNNABLE_ITEM_STATUSES = frozenset({ItemStatus.PENDING, ItemStatus.RUNNING})
RETRYABLE_ITEM_STATUSES = frozenset({ItemStatus.FAILED, ItemStatus.BLOCKED})
INFLIGHT_ATTEMPT_STATUSES = frozenset({AttemptStatus.CLAIMED, AttemptStatus.RUNNING})
TERMINAL_STAGE_OK_STATUSES = frozenset({StageStatus.SUCCEEDED, StageStatus.SKIPPED})
RESETTABLE_STAGE_STATUSES = frozenset(
    {StageStatus.FAILED, StageStatus.BLOCKED, StageStatus.STOPPED}
)


class QueueErrorCode(str, Enum):
    """Stable machine-readable error codes for queue operations."""

    QUEUE_JOB_NOT_FOUND = "QUEUE_JOB_NOT_FOUND"
    QUEUE_ITEM_NOT_FOUND = "QUEUE_ITEM_NOT_FOUND"
    QUEUE_INVALID_TRANSITION = "QUEUE_INVALID_TRANSITION"
    QUEUE_WORKER_BUSY = "QUEUE_WORKER_BUSY"
    QUEUE_STORAGE_ERROR = "QUEUE_STORAGE_ERROR"
    QUEUE_SCHEMA_UNSUPPORTED = "QUEUE_SCHEMA_UNSUPPORTED"
    QUEUE_WRITEBACK_FORBIDDEN = "QUEUE_WRITEBACK_FORBIDDEN"
    QUEUE_INVALID_ARGUMENT = "QUEUE_INVALID_ARGUMENT"
    QUEUE_REORDER_INVALID = "QUEUE_REORDER_INVALID"
    QUEUE_ATTEMPT_OUTCOME_UNKNOWN = "QUEUE_ATTEMPT_OUTCOME_UNKNOWN"
    QUEUE_CHECK_RUN_ID_REQUIRED = "QUEUE_CHECK_RUN_ID_REQUIRED"
    QUEUE_TRANSLATE_OUTCOME_UNKNOWN = "QUEUE_TRANSLATE_OUTCOME_UNKNOWN"
    QUEUE_OUTCOME_UNKNOWN_ACK_REQUIRED = "QUEUE_OUTCOME_UNKNOWN_ACK_REQUIRED"
    QUEUE_BUDGET_PAUSED = "QUEUE_BUDGET_PAUSED"


_DEFAULT_EXIT_CODES: dict[QueueErrorCode, int] = {
    QueueErrorCode.QUEUE_JOB_NOT_FOUND: cli_contract.EXIT_INVALID_STATE,
    QueueErrorCode.QUEUE_ITEM_NOT_FOUND: cli_contract.EXIT_INVALID_STATE,
    QueueErrorCode.QUEUE_INVALID_TRANSITION: cli_contract.EXIT_INVALID_STATE,
    QueueErrorCode.QUEUE_WORKER_BUSY: cli_contract.EXIT_RETRYABLE,
    QueueErrorCode.QUEUE_STORAGE_ERROR: cli_contract.EXIT_INVALID_STATE,
    QueueErrorCode.QUEUE_SCHEMA_UNSUPPORTED: cli_contract.EXIT_INVALID_STATE,
    QueueErrorCode.QUEUE_WRITEBACK_FORBIDDEN: cli_contract.EXIT_BLOCKED,
    QueueErrorCode.QUEUE_INVALID_ARGUMENT: cli_contract.EXIT_USAGE,
    QueueErrorCode.QUEUE_REORDER_INVALID: cli_contract.EXIT_INVALID_STATE,
    QueueErrorCode.QUEUE_ATTEMPT_OUTCOME_UNKNOWN: cli_contract.EXIT_BLOCKED,
    QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED: cli_contract.EXIT_USAGE,
    QueueErrorCode.QUEUE_TRANSLATE_OUTCOME_UNKNOWN: cli_contract.EXIT_BLOCKED,
    QueueErrorCode.QUEUE_OUTCOME_UNKNOWN_ACK_REQUIRED: cli_contract.EXIT_BLOCKED,
    QueueErrorCode.QUEUE_BUDGET_PAUSED: cli_contract.EXIT_BLOCKED,
}

_DEFAULT_ACTIONS: dict[QueueErrorCode, str] = {
    QueueErrorCode.QUEUE_JOB_NOT_FOUND: "verify_queue_job_id",
    QueueErrorCode.QUEUE_ITEM_NOT_FOUND: "verify_queue_item_id",
    QueueErrorCode.QUEUE_INVALID_TRANSITION: "inspect_queue_status",
    QueueErrorCode.QUEUE_WORKER_BUSY: "retry_later",
    QueueErrorCode.QUEUE_STORAGE_ERROR: "inspect_queue_database",
    QueueErrorCode.QUEUE_SCHEMA_UNSUPPORTED: "upgrade_tool",
    QueueErrorCode.QUEUE_WRITEBACK_FORBIDDEN: "use_check_only_workflow",
    QueueErrorCode.QUEUE_INVALID_ARGUMENT: "fix_queue_arguments",
    QueueErrorCode.QUEUE_REORDER_INVALID: "inspect_pending_items",
    QueueErrorCode.QUEUE_ATTEMPT_OUTCOME_UNKNOWN: "inspect_attempt_artifacts",
    QueueErrorCode.QUEUE_CHECK_RUN_ID_REQUIRED: "pass_bound_run_id",
    QueueErrorCode.QUEUE_TRANSLATE_OUTCOME_UNKNOWN: "inspect_durable_sync_run",
    QueueErrorCode.QUEUE_OUTCOME_UNKNOWN_ACK_REQUIRED: "confirm_outcome_unknown_before_retry",
    QueueErrorCode.QUEUE_BUDGET_PAUSED: "review_queue_budget_and_pause_reason",
}


class QueueError(RuntimeError):
    """Structured error raised by queue contracts, store, worker, or service."""

    def __init__(
        self,
        code: QueueErrorCode | str,
        message: str,
        *,
        retryable: bool | None = None,
        suggested_action: str | None = None,
        semantic_exit_code: int | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        resolved_code = QueueErrorCode(code)
        super().__init__(str(message))
        self.code = resolved_code
        self.retryable = (
            (resolved_code is QueueErrorCode.QUEUE_WORKER_BUSY)
            if retryable is None
            else bool(retryable)
        )
        self.suggested_action = suggested_action or _DEFAULT_ACTIONS[resolved_code]
        self.semantic_exit_code = (
            _DEFAULT_EXIT_CODES[resolved_code]
            if semantic_exit_code is None
            else int(semantic_exit_code)
        )
        self.details = dict(details or {})

    def to_machine_error(self) -> cli_contract.MachineContractError:
        """Convert this error into the shared CLI machine-contract refusal."""
        return cli_contract.MachineContractError(
            str(self),
            code_name=self.code.value,
            suggested_action=self.suggested_action,
            semantic_exit_code=self.semantic_exit_code,
            retryable=self.retryable,
            details=self.details,
        )


def utcnow_iso() -> str:
    """Return an ISO-8601 UTC timestamp with microsecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def canonical_json(payload: Any) -> str:
    """Serialize *payload* into stable canonical JSON."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def build_job_id() -> str:
    """Generate a unique queue job identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{QUEUE_JOB_PREFIX}{stamp}-{uuid.uuid4().hex[:12]}"


def build_item_id() -> str:
    """Generate a unique queue item identifier."""
    return f"{QUEUE_ITEM_PREFIX}{uuid.uuid4().hex[:12]}"


def build_attempt_id() -> str:
    """Generate a unique stage attempt identifier."""
    return f"{QUEUE_ATTEMPT_PREFIX}{uuid.uuid4().hex[:16]}"


def normalize_mode(mode: QueueMode | str) -> QueueMode:
    """Validate and coerce a queue mode value."""
    try:
        return mode if isinstance(mode, QueueMode) else QueueMode(str(mode or "").strip())
    except ValueError as exc:
        valid = ", ".join(item.value for item in QueueMode)
        raise QueueError(
            QueueErrorCode.QUEUE_INVALID_ARGUMENT,
            f"Unsupported queue mode {mode!r}; expected one of: {valid}.",
            details={"mode": str(mode)},
        ) from exc


def validate_stages(stages: Sequence[str]) -> tuple[str, ...]:
    """Validate an ordered stage list and reject forbidden writeback stages."""
    if not stages:
        raise QueueError(
            QueueErrorCode.QUEUE_INVALID_ARGUMENT,
            "Queue item requires at least one stage.",
        )
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in stages:
        name = str(raw or "").strip().lower().replace("-", "_")
        if name in FORBIDDEN_STAGE_NAMES:
            raise QueueError(
                QueueErrorCode.QUEUE_WRITEBACK_FORBIDDEN,
                f"Writeback stage '{name}' is forbidden in queue execution (#716).",
                details={"stage": name},
            )
        if name not in VALID_STAGE_NAMES:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                f"Unsupported queue stage '{name}'; expected one of: {', '.join(VALID_STAGE_NAMES)}.",
                details={"stage": name},
            )
        if name in seen:
            raise QueueError(
                QueueErrorCode.QUEUE_INVALID_ARGUMENT,
                f"Duplicate queue stage '{name}'.",
                details={"stage": name},
            )
        seen.add(name)
        normalized.append(name)
    return tuple(normalized)


def stages_for_mode(mode: QueueMode | str) -> tuple[str, ...]:
    """Return the canonical ordered stages for *mode*."""
    resolved = normalize_mode(mode)
    return MODE_STAGES[resolved]
