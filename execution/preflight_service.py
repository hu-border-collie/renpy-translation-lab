"""Shared translation preflight application service (Issue #761 tranche 1).

Provides typed inputs, typed outputs, structured errors, and read-only
preflight evaluation shared by CLI (``gemini_translate_batch.py``) and Queue
(``execution/queue_prepare.py``, ``execution/queue_execution.py``).

Invariants:
- Zero imports of ``gemini_translate_batch``, ``gemini_translate``,
  ``translator_runtime``, ``extract_relations``, or ``gui_qt``.
- Strictly read-only: performs no provider calls, no embedding calls, no
  prepare execution, and no writeback.
- Preserves schema v1 payload compatibility (``cost``, ``coverage``,
  ``quality_summary``, ``risks``, ``run_budget``, etc.).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
import json
import os
from pathlib import Path
import sys
from typing import Any

from engine_adapters.coverage import (
    default_coverage_review_path,
    evaluate_coverage_completion,
    evaluate_coverage_gate,
    load_review_record,
)
from foundation import cli_contract
from foundation.atomic_io import file_sha256
from foundation.project_asset_paths import canonical_abs_path
from providers import batch_cost_estimate
from providers import model_profile
from providers.model_routing_reader import (
    active_primary_profile_override,
    primary_profile_override,
)
from quality_review import quality_report_export

PREFLIGHT_SCHEMA_VERSION = 1
PREFLIGHT_PLAN_CONTRACT = "shared_translation_plan"
VALID_PREFLIGHT_STRATEGIES = frozenset({"", "sync", "gemini_batch"})
MANIFEST_MODE_TRANSLATION = "translation"


class PreflightErrorCode(str, Enum):
    """Stable structured error codes for the shared preflight service."""

    INVALID_STRATEGY = "PREFLIGHT_INVALID_STRATEGY"
    INVALID_ARGUMENT = "PREFLIGHT_INVALID_ARGUMENT"
    UNSUPPORTED_CONTEXT = "PREFLIGHT_UNSUPPORTED_CONTEXT"
    CONTEXT_LOAD_FAILED = "PREFLIGHT_CONTEXT_LOAD_FAILED"
    EVALUATION_FAILED = "PREFLIGHT_EVALUATION_FAILED"


class PreflightError(ValueError):
    """Structured error raised by :mod:`execution.preflight_service`."""

    def __init__(
        self,
        code: PreflightErrorCode,
        message: str,
        *,
        suggested_action: str = "inspect_preflight_inputs",
        semantic_exit_code: int = cli_contract.EXIT_BLOCKED,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(str(message))
        self.code = code
        self.code_name = code.value
        self.suggested_action = str(suggested_action)
        self.semantic_exit_code = int(semantic_exit_code)
        self.details = dict(details or {})

    def to_machine_error(self) -> cli_contract.MachineContractError:
        """Convert this error into the CLI machine-contract refusal."""
        return cli_contract.MachineContractError(
            str(self),
            code_name=self.code_name,
            suggested_action=self.suggested_action,
            semantic_exit_code=self.semantic_exit_code,
            details=self.details,
        )


@dataclass(frozen=True)
class PreflightRisk:
    """Single risk entry emitted by translation preflight."""

    code: str
    severity: str
    message: str

    @property
    def is_blocking(self) -> bool:
        return self.severity == "error"

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }


def _preflight_risk(code: str, severity: str, message: str) -> PreflightRisk:
    return PreflightRisk(
        code=str(code),
        severity=str(severity),
        message=str(message),
    )


def _coerce_non_negative_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool):
        raise PreflightError(
            PreflightErrorCode.INVALID_ARGUMENT,
            f"Preflight field '{field_name}' must be an integer >= 0, got bool.",
            suggested_action="fix_preflight_arguments",
            semantic_exit_code=cli_contract.EXIT_USAGE,
            details={"field": field_name, "value": value},
        )
    try:
        parsed = int(value or 0)
    except (TypeError, ValueError) as exc:
        raise PreflightError(
            PreflightErrorCode.INVALID_ARGUMENT,
            f"Preflight field '{field_name}' must be an integer >= 0, got {value!r}.",
            suggested_action="fix_preflight_arguments",
            semantic_exit_code=cli_contract.EXIT_USAGE,
            details={"field": field_name, "value": value},
        ) from exc
    if parsed < 0:
        raise PreflightError(
            PreflightErrorCode.INVALID_ARGUMENT,
            f"Preflight field '{field_name}' must be >= 0, got {parsed}.",
            suggested_action="fix_preflight_arguments",
            semantic_exit_code=cli_contract.EXIT_USAGE,
            details={"field": field_name, "value": parsed},
        )
    return parsed


@dataclass(frozen=True)
class PreflightRequest:
    """Validated, caller-agnostic input contract for translation preflight."""

    strategy: str = ""
    profile: str = ""
    derive_from_run_id: str = ""
    max_total_attempts: int = 0
    max_elapsed_seconds: int = 0
    max_in_flight: int = 0
    attempt_timeout_seconds: float | None = None
    allow_segmented_run: bool = False
    queue_run: bool = False
    reuse_accepted_on_model_change: bool = False
    reuse_frozen_context: bool = True
    sugarcube_batch: bool = False

    def __post_init__(self) -> None:
        strategy = str(self.strategy or "").strip()
        if strategy not in VALID_PREFLIGHT_STRATEGIES:
            raise PreflightError(
                PreflightErrorCode.INVALID_STRATEGY,
                (
                    f"Unsupported preflight strategy {strategy!r}; "
                    f"expected one of {sorted(VALID_PREFLIGHT_STRATEGIES)}."
                ),
                suggested_action="choose_valid_strategy",
                semantic_exit_code=cli_contract.EXIT_USAGE,
                details={"strategy": strategy},
            )
        object.__setattr__(self, "strategy", strategy)
        object.__setattr__(self, "profile", str(self.profile or "").strip())
        object.__setattr__(
            self, "derive_from_run_id", str(self.derive_from_run_id or "").strip()
        )
        object.__setattr__(
            self,
            "max_total_attempts",
            _coerce_non_negative_int(
                self.max_total_attempts, field_name="max_total_attempts"
            ),
        )
        object.__setattr__(
            self,
            "max_elapsed_seconds",
            _coerce_non_negative_int(
                self.max_elapsed_seconds, field_name="max_elapsed_seconds"
            ),
        )
        object.__setattr__(
            self,
            "max_in_flight",
            _coerce_non_negative_int(self.max_in_flight, field_name="max_in_flight"),
        )
        if self.attempt_timeout_seconds is not None:
            if isinstance(self.attempt_timeout_seconds, bool):
                raise PreflightError(
                    PreflightErrorCode.INVALID_ARGUMENT,
                    "Preflight field 'attempt_timeout_seconds' must be numeric.",
                    suggested_action="fix_preflight_arguments",
                    semantic_exit_code=cli_contract.EXIT_USAGE,
                    details={"field": "attempt_timeout_seconds"},
                )
            try:
                timeout_val = float(self.attempt_timeout_seconds)
            except (TypeError, ValueError) as exc:
                raise PreflightError(
                    PreflightErrorCode.INVALID_ARGUMENT,
                    (
                        "Preflight field 'attempt_timeout_seconds' must be numeric, "
                        f"got {self.attempt_timeout_seconds!r}."
                    ),
                    suggested_action="fix_preflight_arguments",
                    semantic_exit_code=cli_contract.EXIT_USAGE,
                    details={"field": "attempt_timeout_seconds"},
                ) from exc
            object.__setattr__(self, "attempt_timeout_seconds", timeout_val)

    @classmethod
    def from_cli_args(
        cls,
        args: Any,
        *,
        sugarcube_batch: bool = False,
        attempt_timeout_seconds: float | None = None,
    ) -> "PreflightRequest":
        """Build a validated :class:`PreflightRequest` from CLI argparse output."""
        return cls(
            strategy=str(getattr(args, "strategy", "") or "").strip(),
            profile=str(getattr(args, "profile", "") or "").strip(),
            derive_from_run_id=str(getattr(args, "derive_from", "") or "").strip(),
            max_total_attempts=getattr(args, "max_total_attempts", 0) or 0,
            max_elapsed_seconds=getattr(args, "max_elapsed_seconds", 0) or 0,
            max_in_flight=getattr(args, "max_in_flight", 0) or 0,
            attempt_timeout_seconds=attempt_timeout_seconds,
            allow_segmented_run=bool(getattr(args, "allow_segmented_run", False)),
            queue_run=bool(getattr(args, "queue_run", False)),
            reuse_accepted_on_model_change=bool(
                getattr(args, "reuse_accepted_on_model_change", False)
            ),
            reuse_frozen_context=not bool(
                getattr(args, "no_reuse_frozen_context", False)
            ),
            sugarcube_batch=bool(sugarcube_batch),
        )


@dataclass(frozen=True)
class PreflightContextSnapshot:
    """Explicit snapshot of local project/plan state consumed by preflight evaluation."""

    engine: str
    strategy: str
    plan_build: Any
    routing_plan: Any
    adapter_snapshot: Any
    pending_jobs: tuple[Mapping[str, Any], ...]
    config: Mapping[str, Any]
    model_routing_section: Mapping[str, Any] | None = None
    base_dir: str = ""
    tl_dir: str = ""
    target_language: str = ""
    chunk_max_items: int = 0
    chunk_max_chars: int = 0
    max_output_tokens: int = 0
    context_sources: Mapping[str, Any] = field(default_factory=dict)
    prep_enabled: bool = False
    sync_runs_dir: str = ""
    latest_manifest_file: str = ""
    isolated_project: Mapping[str, Any] | None = None
    captures: Sequence[Mapping[str, Any]] = ()
    config_snapshot: Mapping[str, Any] = field(default_factory=dict)
    retrieval_dependencies: Mapping[str, Any] = field(default_factory=dict)
    validate_reused_translation: Callable[..., Any] | None = None
    retrieval_enabled: bool = False
    resolve_analysis_text: Callable[..., Any] | None = None
    mv_context_preparation: Mapping[str, Any] | None = None
    sugarcube_run_budget: Mapping[str, Any] | None = None
    sugarcube_budget_risk: Mapping[str, Any] | None = None
    sugarcube_macro_file_status: str = ""
    sugarcube_macro_warning: str = ""
    sugarcube_offline_batch: Any = None


@dataclass(frozen=True)
class PreflightResult:
    """Immutable result produced by the shared translation preflight service."""

    schema_version: int
    status: str
    strategy: str
    plan_contract: str
    profile: dict[str, Any]
    project: dict[str, Any]
    counts: dict[str, Any]
    chunk_policy: dict[str, Any]
    source_snapshot: dict[str, Any]
    context_sources: dict[str, Any]
    cost: dict[str, Any]
    coverage: dict[str, Any]
    quality_summary: dict[str, Any]
    credential_available: bool | None
    risks: tuple[PreflightRisk, ...]
    environment: dict[str, Any]
    run_budget: dict[str, Any] | None = None
    mv_event_reuse: dict[str, Any] | None = None
    context_preparation: dict[str, Any] | None = None
    glossary: dict[str, Any] | None = None
    macro_setting: dict[str, Any] | None = None
    priority_context: dict[str, Any] | None = None
    offline_batch: dict[str, Any] | None = None
    isolated_project: dict[str, Any] | None = None

    @property
    def is_ready(self) -> bool:
        return self.status == "ready"

    @property
    def blocking_risks(self) -> tuple[PreflightRisk, ...]:
        return tuple(risk for risk in self.risks if risk.is_blocking)

    @property
    def pending_items(self) -> int:
        return int(self.counts.get("pending_items") or 0)

    @property
    def coverage_completion(self) -> str:
        return str(self.coverage.get("completion") or "unknown")

    def to_payload(self) -> dict[str, Any]:
        """Serialize into the backward-compatible schema v1 preflight dict."""
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "status": self.status,
            "strategy": self.strategy,
            "plan_contract": self.plan_contract,
            "profile": dict(self.profile),
            "project": dict(self.project),
            "counts": dict(self.counts),
            "chunk_policy": dict(self.chunk_policy),
            "source_snapshot": dict(self.source_snapshot),
            "context_sources": dict(self.context_sources),
            "cost": dict(self.cost),
            "coverage": dict(self.coverage),
            "quality_summary": dict(self.quality_summary),
            "credential_available": self.credential_available,
            "risks": [risk.to_dict() for risk in self.risks],
            "environment": dict(self.environment),
        }
        if self.mv_event_reuse is not None:
            payload["mv_event_reuse"] = dict(self.mv_event_reuse)
        if self.context_preparation is not None:
            payload["context_preparation"] = dict(self.context_preparation)
        if self.run_budget is not None:
            payload["run_budget"] = dict(self.run_budget)
        elif self.project.get("engine") == "sugarcube" or self.offline_batch is not None:
            payload["run_budget"] = None
        if self.glossary is not None:
            payload["glossary"] = dict(self.glossary)
        if self.macro_setting is not None:
            payload["macro_setting"] = dict(self.macro_setting)
        if self.priority_context is not None:
            payload["priority_context"] = dict(self.priority_context)
        if self.offline_batch is not None:
            payload["offline_batch"] = dict(self.offline_batch)
        if self.isolated_project is not None:
            payload["isolated_project"] = dict(self.isolated_project)
        return payload


def resolve_preflight_strategy(
    *,
    requested_strategy: str = "",
    model_routing_section: Mapping[str, Any] | None = None,
    engine: str = "renpy",
    sugarcube_batch: bool = False,
) -> str:
    """Resolve the effective execution strategy using the shared precedence rules."""
    clean_engine = str(engine or "renpy").strip().lower() or "renpy"
    if sugarcube_batch or clean_engine == "sugarcube":
        return "gemini_batch" if sugarcube_batch else "sync"
    strategy = str(requested_strategy or "").strip()
    if strategy and strategy not in VALID_PREFLIGHT_STRATEGIES:
        raise PreflightError(
            PreflightErrorCode.INVALID_STRATEGY,
            (
                f"Unsupported preflight strategy {strategy!r}; "
                f"expected one of {sorted(VALID_PREFLIGHT_STRATEGIES)}."
            ),
            suggested_action="choose_valid_strategy",
            semantic_exit_code=cli_contract.EXIT_USAGE,
            details={"strategy": strategy},
        )
    if not strategy and isinstance(model_routing_section, Mapping):
        defaults = model_routing_section.get("defaults")
        if isinstance(defaults, Mapping):
            strategy = str(defaults.get("execution_strategy") or "").strip()
    return strategy or ("sync" if clean_engine == "rpgmaker_mv" else "gemini_batch")


def _same_project_path(left: Any, right: Any) -> bool:
    left_text = str(left or "").strip()
    right_text = str(right or "").strip()
    if not left_text or not right_text:
        return False
    try:
        return os.path.normcase(canonical_abs_path(left_text)) == os.path.normcase(
            canonical_abs_path(right_text)
        )
    except (OSError, ValueError):
        return False


def _empty_quality_summary(
    status: str,
    reason: str = "",
    *,
    manifest_path: str = "",
    source: str | None = None,
) -> dict[str, Any]:
    if source is None:
        source = "latest_manifest" if manifest_path else "none"
    return {
        "status": status,
        "source": source,
        "manifest_path": manifest_path,
        "report_path": "",
        "finding_count": 0,
        "severity_counts": {"info": 0, "low": 0, "medium": 0, "high": 0},
        "reason_counts": {},
        "generated_at": "",
        "matched_by": [],
        "reason": reason,
    }


def _quality_summary_from_findings(
    findings: Sequence[Mapping[str, Any]],
    *,
    source: str,
    manifest_path: str,
    report_path: str,
    generated_at: str,
    matched_by: Sequence[str],
) -> dict[str, Any]:
    severity_counts = {"info": 0, "low": 0, "medium": 0, "high": 0}
    reason_counts: dict[str, int] = {}
    for finding in findings:
        severity = str(finding.get("severity") or "info").strip().lower()
        severity_counts[severity] = severity_counts.get(severity, 0) + 1
        reason_code = str(finding.get("reason_code") or "").strip()
        if reason_code:
            reason_counts[reason_code] = reason_counts.get(reason_code, 0) + 1
    return {
        "status": "available",
        "source": source,
        "manifest_path": str(manifest_path or ""),
        "report_path": str(report_path or ""),
        "finding_count": len(findings),
        "severity_counts": severity_counts,
        "reason_counts": reason_counts,
        "generated_at": str(generated_at or ""),
        "matched_by": list(matched_by),
        "reason": "",
    }


def load_coverage_review_for_dir(base_dir: str = "") -> tuple[Any, str, str]:
    """Return ``(record, path, error)`` for a project's coverage review file."""
    path = default_coverage_review_path(str(base_dir or ""))
    if not path or not os.path.isfile(path):
        return None, path, ""
    try:
        return load_review_record(path), path, ""
    except ValueError as exc:
        return None, path, str(exc)


def summarize_preflight_coverage(
    adapter_snapshot: Any,
    *,
    base_dir: str = "",
    review_loader: Callable[..., tuple[Any, str, str]] | None = None,
    gate_evaluator: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Return the #488 S1 coverage summary for the current preflight scan.

    Reuses the same read-only adapter snapshot as the zero-pending gate; a
    missing report or inventory degrades to ``unknown`` instead of inventing a
    completion claim.
    """
    report = getattr(adapter_snapshot, "report", None)
    if report is None:
        return {
            "status": "unknown",
            "confirmed": False,
            "completion": "unknown",
            "coverage_digest": "",
            "candidate_count": 0,
            "classification_counts": {},
            "reason_counts": {},
            "unknown_count": 0,
            "parse_error_count": 0,
            "unsupported_count": 0,
            "reasons": ["coverage.evidence_missing"],
            "gate": None,
            "review_status": "unknown",
            "scope": "current_scan",
        }
    assessment = evaluate_coverage_completion(report)
    counts = dict(assessment.classification_counts or {})
    summary: dict[str, Any] = {
        "status": str(assessment.coverage_status or "unknown"),
        "confirmed": False,
        "completion": assessment.completion,
        "coverage_digest": assessment.coverage_digest,
        "candidate_count": int(getattr(report, "candidate_count", 0) or 0),
        "classification_counts": counts,
        "reason_counts": dict(getattr(report, "reason_counts", {}) or {}),
        "unknown_count": int(counts.get("unknown") or 0),
        "parse_error_count": int(counts.get("parse_error") or 0),
        "unsupported_count": int(counts.get("unsupported") or 0),
        "reasons": list(assessment.reasons),
        "gate": None,
        "review_status": "unknown",
        "scope": "current_scan",
    }
    inventory = getattr(adapter_snapshot, "inventory", None)
    if inventory is None:
        return summary
    if review_loader is not None:
        review_record, review_path, review_error = review_loader()
    else:
        review_record, review_path, review_error = load_coverage_review_for_dir(base_dir)
    evaluator = gate_evaluator or evaluate_coverage_gate
    gate = evaluator(
        report,
        inventory,
        review_record=review_record,
        review_path=review_path,
        review_error=review_error,
    )
    gate_payload = gate.to_dict()
    summary["confirmed"] = bool(gate.confirmed)
    summary["gate"] = gate_payload
    summary["review_status"] = str(gate_payload.get("review_status") or "unknown")
    return summary


def _read_latest_manifest_cursor(latest_manifest_file: str) -> str:
    path_str = str(latest_manifest_file or "").strip()
    if not path_str:
        return ""
    try:
        return Path(path_str).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _default_manifest_loader(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Manifest root must be a JSON object: {path}")
    return data


def _summarize_latest_manifest_quality(
    *,
    plan_fingerprint: str,
    base_dir: str,
    tl_dir: str,
    latest_manifest_file: str = "",
    manifest_loader: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    cursor = _read_latest_manifest_cursor(latest_manifest_file)
    if not cursor or not os.path.isfile(cursor):
        return _empty_quality_summary("not_available", "latest_manifest_missing")
    loader = manifest_loader or _default_manifest_loader
    try:
        manifest = loader(cursor)
    except (Exception, SystemExit):
        return _empty_quality_summary(
            "unknown", "manifest_unreadable", manifest_path=cursor
        )
    if str(manifest.get("mode") or "") != MANIFEST_MODE_TRANSLATION:
        return _empty_quality_summary("stale", "mode_mismatch", manifest_path=cursor)
    if not (
        _same_project_path(manifest.get("base_dir"), base_dir)
        and _same_project_path(manifest.get("tl_dir"), tl_dir)
    ):
        return _empty_quality_summary("stale", "project_mismatch", manifest_path=cursor)
    plan = manifest.get("translation_plan")
    plan = dict(plan) if isinstance(plan, Mapping) else {}
    manifest_fingerprint = str(plan.get("plan_fingerprint") or "")
    expected_fingerprint = str(plan_fingerprint or "")
    if (
        not expected_fingerprint
        or not manifest_fingerprint
        or manifest_fingerprint != expected_fingerprint
    ):
        return _empty_quality_summary("stale", "plan_mismatch", manifest_path=cursor)
    report_path = str(manifest.get("last_quality_findings_path") or "")
    if not report_path or not os.path.isfile(report_path):
        return _empty_quality_summary("stale", "report_missing", manifest_path=cursor)
    check_summary = manifest.get("last_check_summary")
    expected_digest = ""
    if isinstance(check_summary, Mapping):
        expected_digest = str(check_summary.get("quality_findings_sha256") or "")
    if expected_digest:
        try:
            if file_sha256(report_path) != expected_digest:
                return _empty_quality_summary(
                    "stale", "report_digest_mismatch", manifest_path=cursor
                )
        except OSError:
            return _empty_quality_summary(
                "unknown", "report_unreadable", manifest_path=cursor
            )
    try:
        findings = quality_report_export.load_quality_findings(report_path)
    except Exception:
        return _empty_quality_summary(
            "unknown", "report_unreadable", manifest_path=cursor
        )
    return _quality_summary_from_findings(
        findings,
        source="latest_manifest",
        manifest_path=cursor,
        report_path=report_path,
        generated_at=str(
            manifest.get("last_check_at") or manifest.get("created_at") or ""
        ),
        matched_by=["project", "plan_fingerprint"],
    )


def _summarize_durable_sync_quality(
    *,
    plan_fingerprint: str,
    base_dir: str,
    tl_dir: str,
    sync_runs_dir: str = "",
) -> dict[str, Any]:
    from execution import sync_translation_preview
    from execution.sync_run_contracts import ErrorCode, SyncRunError
    from execution.sync_run_service import find_latest_run
    from execution.sync_run_store import SyncRunStore

    root = str(sync_runs_dir or "").strip()
    if not root:
        return _empty_quality_summary("not_available", "durable_sync_run_missing")
    try:
        run_id = find_latest_run(root)
    except SyncRunError as exc:
        if exc.code is ErrorCode.SYNC_RUN_NOT_FOUND:
            return _empty_quality_summary("not_available", "durable_sync_run_missing")
        return _empty_quality_summary("unknown", "durable_sync_store_unreadable")
    except Exception:
        return _empty_quality_summary("unknown", "durable_sync_store_unreadable")

    try:
        store = SyncRunStore(root, run_id)
        row = store.get_artifact(kind="preview_manifest")
    except (Exception, SystemExit):
        return _empty_quality_summary("unknown", "durable_sync_store_unreadable")
    if row is None:
        return _empty_quality_summary("not_available", "durable_sync_check_not_run")
    try:
        preview_path = store.resolve_artifact_path(
            str(row.get("relative_path") or "")
        )
    except Exception:
        return _empty_quality_summary(
            "unknown",
            "preview_manifest_unreadable",
            source="durable_sync_preview",
        )
    try:
        preview_matches = (
            preview_path.is_file()
            and file_sha256(preview_path) == str(row.get("sha256") or "")
        )
    except OSError:
        return _empty_quality_summary(
            "unknown",
            "preview_manifest_unreadable",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    if not preview_matches:
        return _empty_quality_summary(
            "stale",
            "preview_manifest_mismatch",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    try:
        manifest = sync_translation_preview.load_sync_preview(str(preview_path))
    except Exception:
        return _empty_quality_summary(
            "unknown",
            "preview_manifest_unreadable",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    if not (
        _same_project_path(manifest.get("project_root"), base_dir)
        and _same_project_path(manifest.get("tl_dir"), tl_dir)
    ):
        return _empty_quality_summary(
            "stale",
            "project_mismatch",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    plan = manifest.get("translation_plan")
    plan = dict(plan) if isinstance(plan, Mapping) else {}
    manifest_fingerprint = str(
        manifest.get("plan_fingerprint") or plan.get("plan_fingerprint") or ""
    )
    expected_fingerprint = str(plan_fingerprint or "")
    if (
        not expected_fingerprint
        or not manifest_fingerprint
        or manifest_fingerprint != expected_fingerprint
    ):
        return _empty_quality_summary(
            "stale",
            "plan_mismatch",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    package_dir = Path(str(manifest.get("_manifest_path") or preview_path)).parent
    raw_report_path = str(manifest.get("last_quality_findings_path") or "")
    if not raw_report_path:
        return _empty_quality_summary(
            "stale",
            "report_missing",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    try:
        report_path = sync_translation_preview.resolve_preview_artifact_path(
            package_dir, raw_report_path
        )
    except (OSError, ValueError):
        return _empty_quality_summary(
            "unknown",
            "preview_manifest_unreadable",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    if not report_path.is_file():
        return _empty_quality_summary(
            "stale",
            "report_missing",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    expected_digest = str(manifest.get("quality_findings_sha256") or "")
    if not expected_digest:
        return _empty_quality_summary(
            "stale",
            "report_digest_missing",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    try:
        digest_matches = file_sha256(report_path) == expected_digest
    except OSError:
        return _empty_quality_summary(
            "unknown",
            "report_unreadable",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    if not digest_matches:
        return _empty_quality_summary(
            "stale",
            "report_digest_mismatch",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    try:
        findings = quality_report_export.load_quality_findings(str(report_path))
    except Exception:
        return _empty_quality_summary(
            "unknown",
            "report_unreadable",
            manifest_path=str(preview_path),
            source="durable_sync_preview",
        )
    return _quality_summary_from_findings(
        findings,
        source="durable_sync_preview",
        manifest_path=str(preview_path),
        report_path=str(report_path),
        generated_at=str(manifest.get("created_at") or ""),
        matched_by=["project", "plan_fingerprint"],
    )


def summarize_preflight_quality(
    *,
    plan_fingerprint: str,
    base_dir: str,
    tl_dir: str,
    strategy: str = "gemini_batch",
    sync_runs_dir: str = "",
    latest_manifest_file: str = "",
    manifest_loader: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize an existing, identity-matched quality report (#488 S1/S1.5).

    Batch reads the latest translated manifest; durable Sync reads the checked
    preview artifact bound to the latest run. Both sources only report
    ``available`` when the report belongs to the same project and the same
    translation plan fingerprint; a latest pointer or file timestamp alone is
    never treated as a match.
    """
    strategy_value = str(strategy or "")
    if strategy_value == model_profile.ExecutionStrategy.GEMINI_BATCH.value:
        return _summarize_latest_manifest_quality(
            plan_fingerprint=plan_fingerprint,
            base_dir=base_dir,
            tl_dir=tl_dir,
            latest_manifest_file=latest_manifest_file,
            manifest_loader=manifest_loader,
        )
    if strategy_value == model_profile.ExecutionStrategy.SYNC.value:
        return _summarize_durable_sync_quality(
            plan_fingerprint=plan_fingerprint,
            base_dir=base_dir,
            tl_dir=tl_dir,
            sync_runs_dir=sync_runs_dir,
        )
    return _empty_quality_summary(
        "not_available", "quality_source_not_supported_for_strategy"
    )


def evaluate_durable_sync_budget(
    *,
    config: Mapping[str, Any],
    engine: str,
    requests: Sequence[Any],
    profile_model: str = "",
    profile_provider: str = "",
    sync_runs_dir: str | Path | None = None,
    max_total_attempts_override: int = 0,
    max_elapsed_seconds_override: int = 0,
    max_in_flight_override: int = 0,
    attempt_timeout_seconds_override: float | None = None,
    allow_segmented_run: bool = False,
    queue_run: bool = False,
    queue_limit: float | str | None = None,
    derive_from_run_id: str = "",
    reuse_validator: Callable[..., Any] | None = None,
    reuse_request_matcher: Callable[..., Any] | None = None,
    retry_unknown: bool = False,
    match_by_id_only: bool = False,
    reuse_summary_override: Any = None,
) -> Any:
    """Evaluate durable Sync run budget using the shared policy/latency/reuse core."""
    from execution import sync_run_budget as srb
    from execution.sync_run_store import SyncRunStore

    max_cost = None
    if queue_limit is not None and str(queue_limit).strip() != "":
        max_cost = float(queue_limit)

    resolved_policy = srb.resolve_sync_run_policy(
        config,
        engine=engine,
        max_total_attempts_override=(max_total_attempts_override or None),
        max_elapsed_seconds_override=(max_elapsed_seconds_override or None),
        max_in_flight_override=(max_in_flight_override or None),
        attempt_timeout_seconds_override=attempt_timeout_seconds_override,
        max_estimated_cost=max_cost,
        max_actual_cost=max_cost,
    )

    req_list = list(requests or ())
    total_plan_requests = len(req_list)
    total_plan_items = sum(
        len(
            list(
                req.expected_ids
                if hasattr(req, "expected_ids")
                else (req.get("expected_ids") or ())
            )
        )
        for req in req_list
    )

    reuse_summary = reuse_summary_override
    run_kind = (
        "derive"
        if (str(derive_from_run_id or "").strip() or reuse_summary is not None)
        else "initial"
    )
    source_id = str(derive_from_run_id or "").strip()
    if reuse_summary is None and source_id and sync_runs_dir:
        run_kind = "derive"
        from execution.sync_run_service import validate_derive_source

        source_store = SyncRunStore(sync_runs_dir, source_id)
        validate_derive_source(source_store)
        if reuse_validator is not None:
            reuse_summary = srb.summarize_derive_reuse(
                source_store,
                req_list,
                reuse_validator=reuse_validator,
                reuse_request_matcher=reuse_request_matcher,
                retry_unknown=bool(retry_unknown),
                match_by_id_only=bool(match_by_id_only),
            )

    dispatch_requests = (
        reuse_summary.dispatch_requests
        if reuse_summary is not None
        else total_plan_requests
    )
    if queue_run:
        resolved_policy = srb.apply_queue_auto_sizing(
            resolved_policy,
            dispatch_requests=dispatch_requests,
        )

    latency = srb.collect_historical_attempt_latencies(
        sync_runs_dir,
        model=profile_model,
        provider=profile_provider,
    )
    return srb.evaluate_sync_run_budget(
        resolved_policy=resolved_policy,
        total_plan_requests=total_plan_requests,
        total_plan_items=total_plan_items,
        engine=engine,
        run_kind=run_kind,
        execution_mode="queue" if queue_run else "direct",
        reuse_summary=reuse_summary,
        latency=latency,
        allow_segmented_run=bool(allow_segmented_run),
    )


def build_sync_context_snapshot(
    context: Any,
    *,
    engine: str,
    strategy: str,
    config: Mapping[str, Any],
    model_routing_section: Mapping[str, Any] | None = None,
    plan_build: Any = None,
    routing_plan: Any = None,
    base_dir: str = "",
    tl_dir: str = "",
    target_language: str = "",
    chunk_max_items: int = 0,
    chunk_max_chars: int = 0,
    max_output_tokens: int = 0,
    context_sources: Mapping[str, Any] | None = None,
    prep_enabled: bool = False,
    sync_runs_dir: str = "",
    latest_manifest_file: str = "",
    isolated_project: Mapping[str, Any] | None = None,
    retrieval_enabled: bool = False,
    resolve_analysis_text: Callable[..., Any] | None = None,
    mv_context_preparation: Mapping[str, Any] | None = None,
) -> PreflightContextSnapshot:
    """Adapt a Sync or SugarCube execution context into a :class:`PreflightContextSnapshot`."""
    resolved_plan_build = (
        plan_build if plan_build is not None else getattr(context, "plan_build", None)
    )
    resolved_routing_plan = (
        routing_plan if routing_plan is not None else getattr(context, "routing_plan", None)
    )
    pending_jobs = tuple(getattr(context, "pending_jobs", None) or ())
    captures = tuple(getattr(context, "captures", None) or ())
    config_snapshot = dict(getattr(context, "config_snapshot", None) or {})
    retrieval_dependencies = dict(
        getattr(context, "retrieval_dependencies", None) or {}
    )
    validator = getattr(context, "validate_reused_translation", None)
    if not callable(validator):
        validator = None
    return PreflightContextSnapshot(
        engine=str(engine or "renpy"),
        strategy=str(strategy or "sync"),
        plan_build=resolved_plan_build,
        routing_plan=resolved_routing_plan,
        adapter_snapshot=getattr(context, "adapter_snapshot", None),
        pending_jobs=pending_jobs,
        config=dict(config or {}),
        model_routing_section=(
            dict(model_routing_section)
            if isinstance(model_routing_section, Mapping)
            else None
        ),
        base_dir=str(base_dir or ""),
        tl_dir=str(tl_dir or ""),
        target_language=str(target_language or ""),
        chunk_max_items=int(chunk_max_items or 0),
        chunk_max_chars=int(chunk_max_chars or 0),
        max_output_tokens=int(max_output_tokens or 0),
        context_sources=dict(context_sources or {}),
        prep_enabled=bool(prep_enabled),
        sync_runs_dir=str(sync_runs_dir or ""),
        latest_manifest_file=str(latest_manifest_file or ""),
        isolated_project=(
            dict(isolated_project) if isinstance(isolated_project, Mapping) else None
        ),
        captures=captures,
        config_snapshot=config_snapshot,
        retrieval_dependencies=retrieval_dependencies,
        validate_reused_translation=validator,
        retrieval_enabled=bool(retrieval_enabled),
        resolve_analysis_text=resolve_analysis_text,
        mv_context_preparation=(
            dict(mv_context_preparation)
            if isinstance(mv_context_preparation, Mapping)
            else None
        ),
        sugarcube_run_budget=getattr(context, "run_budget", None),
        sugarcube_budget_risk=getattr(context, "budget_risk", None),
        sugarcube_macro_file_status=str(getattr(context, "macro_file_status", "") or ""),
        sugarcube_macro_warning=str(getattr(context, "macro_warning", "") or ""),
        sugarcube_offline_batch=getattr(context, "offline_batch", None),
    )


def evaluate_translate_preflight(
    request: PreflightRequest,
    snapshot: PreflightContextSnapshot,
    *,
    credential_loader: Callable[[Mapping[str, Any]], str] | None = None,
    coverage_review_loader: Callable[..., tuple[Any, str, str]] | None = None,
    coverage_gate_evaluator: Callable[..., Any] | None = None,
    manifest_loader: Callable[[str], Mapping[str, Any]] | None = None,
) -> PreflightResult:
    """Evaluate the shared translation preflight decision without provider calls or I/O side effects."""
    engine = str(snapshot.engine or "renpy").strip().lower() or "renpy"
    mv_mode = engine == "rpgmaker_mv"
    sugarcube_batch = bool(request.sugarcube_batch)
    sugarcube_mode = sugarcube_batch or engine == "sugarcube"
    strategy = str(snapshot.strategy or "").strip() or resolve_preflight_strategy(
        requested_strategy=request.strategy,
        model_routing_section=snapshot.model_routing_section,
        engine=engine,
        sugarcube_batch=sugarcube_batch,
    )

    plan_build = snapshot.plan_build
    plan = plan_build.plan
    routing_plan = snapshot.routing_plan
    route = routing_plan.routes[model_profile.STAGE_TRANSLATION]
    profile = model_profile.profile_for_route(routing_plan, route)
    requests = list(plan_build.requests or ())
    adapter_snapshot = snapshot.adapter_snapshot
    documents = list(adapter_snapshot.project.source_documents)
    pending_items = sum(len(list(req.expected_ids or ())) for req in requests)
    source_identity = getattr(plan, "source_identity", None)
    identity_dict = (
        source_identity.to_dict()
        if source_identity is not None and hasattr(source_identity, "to_dict")
        else dict(source_identity or {})
    )

    section = snapshot.model_routing_section
    provider_entry: dict[str, Any] | None = None
    if isinstance(section, Mapping):
        raw_profile = (section.get("profiles") or {}).get(route.profile_id)
        if isinstance(raw_profile, Mapping):
            raw_provider = (section.get("providers") or {}).get(
                raw_profile.get("provider_id")
            )
            if isinstance(raw_provider, Mapping):
                provider_entry = dict(raw_provider)
    if not isinstance(provider_entry, dict):
        provider_entry = {
            "adapter": profile.adapter,
            "provider": profile.provider,
            "credential_ref": profile.credential_ref.to_manifest_dict(),
        }

    api_key = ""
    if not sugarcube_batch:
        if credential_loader is not None:
            loader = credential_loader
        else:
            from providers import model_capability_probe

            loader = model_capability_probe.default_credential_loader
        try:
            api_key = str(loader(provider_entry) or "").strip()
        except Exception:
            api_key = ""
    needs_key = (
        not sugarcube_batch
        and profile.credential_ref.kind != model_profile.CREDENTIAL_KIND_NONE
    )

    capabilities = routing_plan.capabilities.get(route.profile_id)
    context_budget = getattr(capabilities, "context_budget_tokens", None)

    config = dict(snapshot.config or {})
    coverage_summary = summarize_preflight_coverage(
        adapter_snapshot,
        base_dir=snapshot.base_dir,
        review_loader=coverage_review_loader,
        gate_evaluator=coverage_gate_evaluator,
    )
    if sugarcube_batch:
        from execution.sugarcube_batch_offline import estimate_batch_cost

        cost_summary = estimate_batch_cost(
            snapshot.sugarcube_offline_batch, profile.model, config
        )
    else:
        request_texts = [
            str(getattr(req, "system_instruction", "") or "")
            + str(getattr(req, "user_prompt", "") or "")
            for req in requests
        ]
        preflight_max_output_tokens = int(snapshot.max_output_tokens or 0)
        if preflight_max_output_tokens <= 0 and requests:
            first_generation = getattr(requests[0], "generation_config", None)
            if isinstance(first_generation, Mapping):
                preflight_max_output_tokens = int(
                    first_generation.get("max_output_tokens") or 0
                )
        cost_summary = batch_cost_estimate.estimate_requests_cost(
            profile.model,
            request_texts=request_texts,
            max_output_tokens_per_request=preflight_max_output_tokens,
            pricing_config=batch_cost_estimate.load_pricing_config(config),
            translator_config=config,
            strategy=strategy,
        )

    quality_summary = summarize_preflight_quality(
        plan_fingerprint=str(getattr(plan, "plan_fingerprint", "") or ""),
        base_dir=snapshot.base_dir,
        tl_dir=snapshot.tl_dir,
        strategy=strategy,
        sync_runs_dir=snapshot.sync_runs_dir,
        latest_manifest_file=snapshot.latest_manifest_file,
        manifest_loader=manifest_loader,
    )
    context_sources = dict(snapshot.context_sources or {})

    risks: list[PreflightRisk] = []
    run_budget_payload: dict[str, Any] | None = None
    if sugarcube_mode and not sugarcube_batch:
        run_budget_payload = (
            dict(snapshot.sugarcube_run_budget)
            if isinstance(snapshot.sugarcube_run_budget, Mapping)
            else None
        )
    elif not sugarcube_mode and strategy == model_profile.ExecutionStrategy.SYNC.value:
        reuse_summary_override = None
        derive_from_run_id = request.derive_from_run_id
        if derive_from_run_id and snapshot.validate_reused_translation is not None:
            from execution import sync_run_budget as _srb
            from execution.sync_derive_reuse import (
                analyze_derive_reuse,
                load_verified_derive_source,
            )
            from execution.sync_run_store import SyncRunStore

            verified_src = load_verified_derive_source(
                SyncRunStore(snapshot.sync_runs_dir, derive_from_run_id)
            )
            resolved_pol = _srb.resolve_sync_run_policy(
                config,
                engine=("rpgmaker_mv" if mv_mode else "renpy"),
                max_total_attempts_override=(request.max_total_attempts or None),
                max_elapsed_seconds_override=(request.max_elapsed_seconds or None),
                max_in_flight_override=(request.max_in_flight or None),
                attempt_timeout_seconds_override=request.attempt_timeout_seconds,
            )
            reuse_plan = analyze_derive_reuse(
                verified_src,
                plan_build,
                list(snapshot.captures or ()),
                current_config_snapshot=dict(snapshot.config_snapshot or {}),
                current_retrieval_dependencies=dict(
                    snapshot.retrieval_dependencies or {}
                ),
                current_policy=resolved_pol.policy.to_dict(),
                reuse_validator=snapshot.validate_reused_translation,
                reuse_accepted_on_model_change=bool(
                    request.reuse_accepted_on_model_change
                ),
                reuse_frozen_context=bool(request.reuse_frozen_context),
                retrieval_enabled=bool(snapshot.retrieval_enabled),
                resolve_analysis_text=snapshot.resolve_analysis_text,
            )
            reuse_summary_override = reuse_plan.to_derive_reuse_summary()

        budget_eval = evaluate_durable_sync_budget(
            config=config,
            engine=("rpgmaker_mv" if mv_mode else "renpy"),
            requests=requests,
            profile_model=str(profile.model or ""),
            profile_provider=str(profile.provider or ""),
            sync_runs_dir=snapshot.sync_runs_dir or None,
            max_total_attempts_override=request.max_total_attempts,
            max_elapsed_seconds_override=request.max_elapsed_seconds,
            max_in_flight_override=request.max_in_flight,
            attempt_timeout_seconds_override=request.attempt_timeout_seconds,
            allow_segmented_run=request.allow_segmented_run,
            queue_run=request.queue_run,
            derive_from_run_id=derive_from_run_id,
            reuse_validator=(
                snapshot.validate_reused_translation
                if derive_from_run_id
                and reuse_summary_override is None
                and snapshot.validate_reused_translation is not None
                else None
            ),
            match_by_id_only=bool(
                derive_from_run_id
                and reuse_summary_override is None
                and snapshot.retrieval_enabled
            ),
            reuse_summary_override=reuse_summary_override,
        )
        run_budget_payload = budget_eval.to_dict()
        for risk in budget_eval.risks:
            risks.append(
                _preflight_risk(
                    risk.get("code", "") if isinstance(risk, Mapping) else "",
                    risk.get("severity", "") if isinstance(risk, Mapping) else "",
                    risk.get("message", "") if isinstance(risk, Mapping) else "",
                )
            )

    glossary_payload: dict[str, Any] | None = None
    macro_payload: dict[str, Any] | None = None
    priority_context_payload: dict[str, Any] | None = None
    offline_batch_payload: dict[str, Any] | None = None

    if sugarcube_mode:
        from execution.sugarcube_sync import glossary_preflight, macro_setting_preflight

        sc_settings = adapter_snapshot.settings
        glossary_payload = glossary_preflight(plan, sc_settings.glossary_input_budget)
        macro_payload = macro_setting_preflight(
            plan,
            sc_settings.macro_setting_input_budget,
            snapshot.sugarcube_macro_file_status,
        )
        if macro_payload["over_budget_requests"]:
            risks.append(
                _preflight_risk(
                    "SUGARCUBE_MACRO_SETTING_OVER_BUDGET",
                    "warning",
                    (
                        f"宏设定整体需要 {macro_payload['required_units_per_request']} 个输入估算单位，"
                        f"超过每请求上限 {macro_payload['budget_per_request']}（超出 {macro_payload['over_budget_units']} 单位），已整段跳过。"
                        "请精简文件或调整 sugarcube.macro_setting_input_budget。"
                    ),
                )
            )
        if macro_payload["over_input_requests"]:
            risks.append(
                _preflight_risk(
                    "SUGARCUBE_MACRO_SETTING_INPUT_LIMIT",
                    "warning",
                    f"{macro_payload['over_input_requests']} 个请求在保留必要上下文后装不下整段宏设定，已跳过。",
                )
            )
        if snapshot.sugarcube_macro_warning:
            risks.append(
                _preflight_risk(
                    "SUGARCUBE_MACRO_SETTING_UNAVAILABLE",
                    "warning",
                    snapshot.sugarcube_macro_warning,
                )
            )
        if not sugarcube_batch and isinstance(snapshot.sugarcube_budget_risk, Mapping):
            risks.append(
                _preflight_risk(
                    snapshot.sugarcube_budget_risk.get("code", ""),
                    snapshot.sugarcube_budget_risk.get("severity", ""),
                    snapshot.sugarcube_budget_risk.get("message", ""),
                )
            )
        if adapter_snapshot.relocation_error:
            risks.append(
                _preflight_risk(
                    "SUGARCUBE_RELATIVE_RESOURCES",
                    "error",
                    adapter_snapshot.relocation_error,
                )
            )
        if adapter_snapshot.review_error:
            risks.append(
                _preflight_risk(
                    "SUGARCUBE_SCOPE_REVIEW_REQUIRED",
                    "error",
                    "请先完成并导入当前 HTML 的覆盖审阅。",
                )
            )
        if sc_settings.output_html.exists():
            risks.append(
                _preflight_risk(
                    "SUGARCUBE_OUTPUT_EXISTS",
                    "error",
                    "译版输出路径已存在，请选择新的输出路径。",
                )
            )
        priority_context_payload = {
            key: glossary_payload[key] + macro_payload[key]
            for key in (
                "estimated_units",
                "cross_passage_rows_evicted",
                "same_passage_rows_evicted",
            )
        }
        if sugarcube_batch and snapshot.sugarcube_offline_batch is not None:
            offline_batch_payload = snapshot.sugarcube_offline_batch.summary()

    if strategy == model_profile.ExecutionStrategy.GEMINI_BATCH.value:
        if profile.adapter != model_profile.ADAPTER_GEMINI:
            risks.append(
                _preflight_risk(
                    "STRATEGY_NOT_SUPPORTED",
                    "error",
                    "所选 ModelProfile 不是 Gemini 直连，无法使用 Gemini Batch。",
                )
            )
    if needs_key and not api_key:
        batch_strategy = strategy == model_profile.ExecutionStrategy.GEMINI_BATCH.value
        risks.append(
            _preflight_risk(
                "CREDENTIAL_UNAVAILABLE",
                "warning" if batch_strategy else "error",
                (
                    "未找到该 ModelProfile 的可用凭据；Gemini Batch 构建本身不需要凭据，"
                    "但提交/执行前必须先在安全存储或环境变量中配置。"
                    if batch_strategy
                    else "未找到该 ModelProfile 的可用凭据；请先在安全存储或环境变量中配置。"
                ),
            )
        )
    if context_budget is None:
        risks.append(
            _preflight_risk(
                "CONTEXT_BUDGET_UNKNOWN",
                "warning",
                (
                    "该模型未声明 context_budget_tokens。SugarCube 使用计划中的估算窗口。"
                    if sugarcube_mode
                    else "该模型未声明 context_budget_tokens，无法预估上下文/输出上限；"
                    "必要时调小 sync.chunk_size / sync.max_source_chars。"
                ),
            )
        )

    retrieval_enabled = any(
        bool(context_sources.get(feature))
        for feature in ("rag", "source_index", "story_memory", "project_analysis_brief")
    )
    embedding_retrieval_enabled = any(
        bool(context_sources.get(feature)) for feature in ("rag", "source_index")
    )
    if (
        isinstance(section, Mapping)
        and embedding_retrieval_enabled
        and not str(getattr(profile, "embedding_profile_id", "") or "").strip()
    ):
        risks.append(
            _preflight_risk(
                "EMBEDDING_PROFILE_UNAVAILABLE",
                "error",
                "已启用 RAG / Source Index，但当前 ModelProfile 未绑定 embedding profile；"
                "请先绑定一个 embedding profile，或关闭对应检索功能。",
            )
        )
    if retrieval_enabled:
        risks.append(
            _preflight_risk(
                "RETRIEVAL_PREFLIGHT_SKIPPED",
                "info",
                "预检不调用 embedding/检索存储；实际运行时会在首个模型请求前物化上下文。",
            )
        )
    if snapshot.prep_enabled and not (mv_mode or sugarcube_mode):
        risks.append(
            _preflight_risk(
                "PREPARE_PREFLIGHT_SKIPPED",
                "info",
                "预检不执行 prepare 步骤；文件/条目/chunk 计数基于当前 TL 模板，"
                "实际运行可能在 prepare 后变化。",
            )
        )

    if not requests:
        if mv_mode:
            risks.append(
                _preflight_risk(
                    "MV_SCOPE_NO_PENDING",
                    "info",
                    "当前 MV 已审阅叙事范围没有待译条目；这不表示全游戏覆盖或原生验收完成。",
                )
            )
        elif coverage_summary["completion"] == "unconfirmed":
            risks.append(
                _preflight_risk(
                    "COVERAGE_UNCONFIRMED",
                    "error",
                    "当前范围没有待翻译条目，但文本覆盖未确认（"
                    + ", ".join(coverage_summary["reasons"])
                    + "）；不能报告为翻译完成。请先运行 doctor 查看 coverage 分类与 reason。",
                )
            )
        elif coverage_summary["completion"] != "confirmed":
            risks.append(
                _preflight_risk(
                    "COVERAGE_EVIDENCE_MISSING",
                    "warning",
                    "无法取得 coverage 证据，不能确认“零待译”是否完整；请先运行 doctor 并重试。",
                )
            )
        else:
            risks.append(
                _preflight_risk(
                    "NO_PENDING_WORK",
                    "info",
                    "当前范围没有待翻译条目。",
                )
            )

    mv_event_reuse: dict[str, Any] | None = None
    context_preparation: dict[str, Any] | None = None
    if mv_mode:
        reuse_summary = getattr(adapter_snapshot, "reuse_summary", None)
        if reuse_summary:
            mv_event_reuse = dict(reuse_summary)
        if isinstance(snapshot.mv_context_preparation, Mapping):
            context_preparation = dict(snapshot.mv_context_preparation)
            for name in ("source_index", "history"):
                state = context_preparation.get(name)
                if isinstance(state, Mapping) and state.get("enabled") and not state.get("prepared"):
                    risks.append(
                        _preflight_risk(
                            "MV_CONTEXT_NOT_PREPARED",
                            "warning",
                            f"MV {name}: {state.get('status')} ({state.get('reason')}); 本次将降级为空检索上下文。",
                        )
                    )

    status = "blocked" if any(risk.is_blocking for risk in risks) else "ready"
    project_payload: dict[str, Any] = {
        **(
            {
                "engine": "sugarcube",
                "source_html": str(adapter_snapshot.settings.source_html),
                "output_html": str(adapter_snapshot.settings.output_html),
                "runtime_acceptance": "unverified",
            }
            if sugarcube_mode
            else {}
        ),
        **(
            {
                "engine": "rpgmaker_mv",
                "source_root": adapter_snapshot.project.project_root,
                "support_window_digest": adapter_snapshot.project.support_window_digest,
                "runtime_acceptance": "unverified",
            }
            if mv_mode
            else {}
        ),
        "root": str(snapshot.base_dir or ""),
        "tl_dir": str(snapshot.tl_dir or ""),
        "target_language": str(snapshot.target_language or ""),
        "file_count": len(documents),
    }
    return PreflightResult(
        schema_version=PREFLIGHT_SCHEMA_VERSION,
        status=status,
        strategy=strategy,
        plan_contract=PREFLIGHT_PLAN_CONTRACT,
        profile={
            "id": profile.id,
            "label": profile.label,
            "model": profile.model,
            "adapter": profile.adapter,
            "provider": profile.provider,
        },
        project=project_payload,
        counts={
            "files_with_pending": len(list(snapshot.pending_jobs or ())),
            "pending_items": pending_items,
            "chunks": len(list(plan.chunks or ())),
        },
        chunk_policy={
            "max_items": int(snapshot.chunk_max_items or 0),
            "max_chars": int(snapshot.chunk_max_chars or 0),
        },
        source_snapshot={
            "engine": str(identity_dict.get("engine") or ""),
            "adapter_version": str(identity_dict.get("adapter_version") or ""),
            "project_identity_digest": str(
                identity_dict.get("project_identity_digest") or ""
            ),
            "source_snapshot_fingerprint": str(
                identity_dict.get("source_snapshot_fingerprint") or ""
            ),
            "file_count": len(dict(identity_dict.get("file_digests") or {})),
        },
        context_sources=context_sources,
        cost=cost_summary,
        coverage=coverage_summary,
        quality_summary=quality_summary,
        credential_available=(
            None if sugarcube_batch else bool(api_key) if needs_key else True
        ),
        risks=tuple(risks),
        environment={
            "python": str(sys.version.split()[0]),
            "platform": os.name,
        },
        run_budget=run_budget_payload,
        mv_event_reuse=mv_event_reuse,
        context_preparation=context_preparation,
        glossary=glossary_payload,
        macro_setting=macro_payload,
        priority_context=priority_context_payload,
        offline_batch=offline_batch_payload,
        isolated_project=(
            dict(snapshot.isolated_project)
            if isinstance(snapshot.isolated_project, Mapping)
            else None
        ),
    )


def run_translate_preflight(
    request: PreflightRequest,
    *,
    context_loader: Callable[[PreflightRequest], PreflightContextSnapshot],
    credential_loader: Callable[[Mapping[str, Any]], str] | None = None,
    coverage_review_loader: Callable[..., tuple[Any, str, str]] | None = None,
    coverage_gate_evaluator: Callable[..., Any] | None = None,
    manifest_loader: Callable[[str], Mapping[str, Any]] | None = None,
) -> PreflightResult:
    """Execute preflight under the requested profile override without touching CLI modules."""
    profile_id = request.profile
    if not profile_id or active_primary_profile_override() == profile_id:
        snapshot = context_loader(request)
        return evaluate_translate_preflight(
            request,
            snapshot,
            credential_loader=credential_loader,
            coverage_review_loader=coverage_review_loader,
            coverage_gate_evaluator=coverage_gate_evaluator,
            manifest_loader=manifest_loader,
        )
    with primary_profile_override(profile_id):
        snapshot = context_loader(request)
        return evaluate_translate_preflight(
            request,
            snapshot,
            credential_loader=credential_loader,
            coverage_review_loader=coverage_review_loader,
            coverage_gate_evaluator=coverage_gate_evaluator,
            manifest_loader=manifest_loader,
        )
