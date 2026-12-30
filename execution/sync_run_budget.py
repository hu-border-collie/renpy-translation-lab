# -*- coding: utf-8 -*-
"""Shared durable Sync run budget resolution, estimation, and preflight checks (#745).

Used by Ren'Py, RPG Maker MV, SugarCube, ``sync-derive``, queue execution,
``translate-preflight``, and the GUI so every entry point evaluates the same
minimum request count, retry headroom, concurrency-aware duration estimate,
default/override provenance, and blocking/segmented decisions before any paid
retrieval or body dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from execution import sync_run_contracts as contracts
from execution.sync_concurrency import validate_concurrency_limit
from execution.sync_retry_policy import (
    DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
    DEFAULT_MAX_ELAPSED_SECONDS,
    DEFAULT_MAX_IN_FLIGHT,
    DEFAULT_MAX_TOTAL_ATTEMPTS_PER_RUN,
    ExecutorPolicy,
    parse_utc,
)
from providers.sync_model_backend import normalize_sync_timeout_seconds

RUN_BUDGET_SCHEMA_VERSION = 1
RUN_BUDGET_MAX_VALUE = 2**31 - 1
MIN_LATENCY_CONFIDENT_SAMPLES = 5
FALLBACK_SECONDS_PER_REQUEST_MIN = 5.0
FALLBACK_SECONDS_PER_REQUEST_DEFAULT = 20.0
FALLBACK_SECONDS_PER_REQUEST_MAX = 45.0
_MAX_VALID_LATENCY_SAMPLE_SECONDS = 3600.0

SEGMENTABLE_BUDGET_RISK_CODES = frozenset({
    'SYNC_RUN_ATTEMPT_BUDGET_INSUFFICIENT',
    'SYNC_RUN_TIME_BUDGET_INSUFFICIENT',
    'SUGARCUBE_RUN_ATTEMPT_LIMIT',
})

BUDGET_STOP_REASON_CODES = frozenset({
    contracts.REASON_RUN_POLICY_ATTEMPTS,
    contracts.REASON_RUN_BUDGET_EXHAUSTED_TIME,
    contracts.REASON_RUN_BUDGET_EXHAUSTED_COST,
})


def validate_positive_budget_int(
    value: Any,
    *,
    field_name: str,
    minimum: int = 1,
    maximum: int = RUN_BUDGET_MAX_VALUE,
) -> int:
    """Validate an integer budget value, rejecting booleans and non-integers."""
    if isinstance(value, bool) or type(value) is not int:
        raise ValueError(f'{field_name} must be an integer from {minimum} to {maximum}.')
    if not minimum <= value <= maximum:
        raise ValueError(f'{field_name} must be an integer from {minimum} to {maximum}.')
    return value


def parse_optional_sync_budget_int(
    raw: Any,
    *,
    field_name: str,
    maximum: int = RUN_BUDGET_MAX_VALUE,
) -> int | None:
    """Parse an optional budget cap where ``None`` or ``0`` means inherit default."""
    if raw is None or (raw == 0 and not isinstance(raw, bool)):
        return None
    return validate_positive_budget_int(
        raw,
        field_name=field_name,
        minimum=1,
        maximum=maximum,
    )


@dataclass(frozen=True)
class ResolvedBudgetField:
    """One resolved runtime policy field with its default and override provenance."""

    default: int | float | None
    effective: int | float | None
    source: str
    user_configured: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            'default': self.default,
            'effective': self.effective,
            'source': self.source,
            'user_configured': self.user_configured,
        }


@dataclass(frozen=True)
class ResolvedSyncRunPolicy:
    """An ``ExecutorPolicy`` paired with per-field default and override provenance."""

    policy: ExecutorPolicy
    fields: dict[str, ResolvedBudgetField]

    def defaults_dict(self) -> dict[str, Any]:
        return {name: field.default for name, field in self.fields.items()}

    def override_sources_dict(self) -> dict[str, str]:
        return {name: field.source for name, field in self.fields.items()}

    def frozen_dict(self) -> dict[str, Any]:
        return {name: field.effective for name, field in self.fields.items()}


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _resolve_int_budget_field(
    *,
    name: str,
    default: int,
    cli_override: Any,
    cli_flag: str,
    engine: str,
    engine_section: Mapping[str, Any],
    sync_section: Mapping[str, Any],
) -> ResolvedBudgetField:
    if cli_override is not None and not (cli_override == 0 and not isinstance(cli_override, bool)):
        value = validate_positive_budget_int(cli_override, field_name=cli_flag)
        return ResolvedBudgetField(
            default=default,
            effective=value,
            source=f'cli:{cli_flag}',
            user_configured=True,
        )

    if engine == 'sugarcube' and name in engine_section:
        value = validate_positive_budget_int(
            engine_section[name],
            field_name=f'sugarcube.{name}',
        )
        return ResolvedBudgetField(
            default=default,
            effective=value,
            source=f'config:sugarcube.{name}',
            user_configured=True,
        )

    if engine == 'rpgmaker_mv' and name in engine_section:
        parsed = parse_optional_sync_budget_int(
            engine_section[name],
            field_name=f'rpgmaker_mv.{name}',
        )
        if parsed is not None:
            return ResolvedBudgetField(
                default=default,
                effective=parsed,
                source=f'config:rpgmaker_mv.{name}',
                user_configured=True,
            )

    if name in sync_section:
        parsed = parse_optional_sync_budget_int(
            sync_section[name],
            field_name=f'sync.{name}',
        )
        if parsed is not None:
            return ResolvedBudgetField(
                default=default,
                effective=parsed,
                source=f'config:sync.{name}',
                user_configured=True,
            )

    return ResolvedBudgetField(
        default=default,
        effective=default,
        source='default',
        user_configured=False,
    )


def resolve_sync_run_policy(
    config: Mapping[str, Any] | None,
    *,
    engine: str = 'renpy',
    max_total_attempts_override: int | None = None,
    max_elapsed_seconds_override: int | None = None,
    max_in_flight_override: int | None = None,
    attempt_timeout_seconds_override: float | None = None,
    max_estimated_cost: float | None = None,
    max_actual_cost: float | None = None,
) -> ResolvedSyncRunPolicy:
    """Resolve effective durable Sync policy with explicit override provenance.

    Precedence for run-level attempt and elapsed caps:
    1. Explicit CLI flag
    2. Engine section (``sugarcube.*`` or optional ``rpgmaker_mv.*``)
    3. Shared ``sync.*``
    4. Built-in default (100 attempts / 3600 seconds)

    Single-request timeout (``attempt_timeout_seconds``) is tracked separately
    from ``max_elapsed_seconds`` so callers never conflate them.
    """
    cfg = _as_mapping(config)
    normalized_engine = str(engine or 'renpy').strip() or 'renpy'
    sync_section = _as_mapping(cfg.get('sync'))
    engine_section = _as_mapping(
        cfg.get('sugarcube')
        if normalized_engine == 'sugarcube'
        else cfg.get('rpgmaker_mv')
        if normalized_engine == 'rpgmaker_mv'
        else {}
    )

    attempts_field = _resolve_int_budget_field(
        name='max_total_attempts_per_run',
        default=DEFAULT_MAX_TOTAL_ATTEMPTS_PER_RUN,
        cli_override=max_total_attempts_override,
        cli_flag='--max-total-attempts',
        engine=normalized_engine,
        engine_section=engine_section,
        sync_section=sync_section,
    )
    elapsed_field = _resolve_int_budget_field(
        name='max_elapsed_seconds',
        default=int(DEFAULT_MAX_ELAPSED_SECONDS),
        cli_override=max_elapsed_seconds_override,
        cli_flag='--max-elapsed-seconds',
        engine=normalized_engine,
        engine_section=engine_section,
        sync_section=sync_section,
    )

    if max_in_flight_override is not None and not (
        max_in_flight_override == 0 and not isinstance(max_in_flight_override, bool)
    ):
        if normalized_engine == 'sugarcube':
            concurrency_value = validate_positive_budget_int(
                max_in_flight_override,
                field_name='--max-in-flight',
            )
        else:
            concurrency_value = validate_concurrency_limit(
                max_in_flight_override,
                field_name='--max-in-flight',
            )
        concurrency_field = ResolvedBudgetField(
            default=DEFAULT_MAX_IN_FLIGHT,
            effective=concurrency_value,
            source='cli:--max-in-flight',
            user_configured=True,
        )
    elif normalized_engine == 'sugarcube' and 'max_in_flight' in engine_section:
        concurrency_value = validate_positive_budget_int(
            engine_section['max_in_flight'],
            field_name='sugarcube.max_in_flight',
        )
        concurrency_field = ResolvedBudgetField(
            default=DEFAULT_MAX_IN_FLIGHT,
            effective=concurrency_value,
            source='config:sugarcube.max_in_flight',
            user_configured=True,
        )
    elif normalized_engine == 'rpgmaker_mv' and 'max_in_flight' in engine_section:
        concurrency_value = validate_concurrency_limit(
            engine_section['max_in_flight'],
            field_name='rpgmaker_mv.max_in_flight',
        )
        concurrency_field = ResolvedBudgetField(
            default=DEFAULT_MAX_IN_FLIGHT,
            effective=concurrency_value,
            source='config:rpgmaker_mv.max_in_flight',
            user_configured=True,
        )
    else:
        concurrency_field = ResolvedBudgetField(
            default=DEFAULT_MAX_IN_FLIGHT,
            effective=DEFAULT_MAX_IN_FLIGHT,
            source='default',
            user_configured=False,
        )

    default_timeout = float(DEFAULT_ATTEMPT_TIMEOUT_SECONDS)
    if attempt_timeout_seconds_override is not None:
        effective_timeout = float(
            normalize_sync_timeout_seconds(
                attempt_timeout_seconds_override,
                int(default_timeout),
            )
        )
        timeout_source = 'config:sync.timeout_seconds' if 'timeout_seconds' in sync_section else 'default'
        timeout_user_configured = 'timeout_seconds' in sync_section
    elif 'timeout_seconds' in sync_section:
        effective_timeout = float(
            normalize_sync_timeout_seconds(
                sync_section.get('timeout_seconds'),
                int(default_timeout),
            )
        )
        timeout_source = 'config:sync.timeout_seconds'
        timeout_user_configured = True
    else:
        effective_timeout = default_timeout
        timeout_source = 'default'
        timeout_user_configured = False
    timeout_field = ResolvedBudgetField(
        default=int(default_timeout),
        effective=int(effective_timeout) if effective_timeout.is_integer() else effective_timeout,
        source=timeout_source,
        user_configured=timeout_user_configured,
    )

    policy_mapping: dict[str, Any] = {
        'max_total_attempts_per_run': int(attempts_field.effective or DEFAULT_MAX_TOTAL_ATTEMPTS_PER_RUN),
        'max_elapsed_seconds': float(elapsed_field.effective or DEFAULT_MAX_ELAPSED_SECONDS),
        'max_in_flight': int(concurrency_field.effective or DEFAULT_MAX_IN_FLIGHT),
        'attempt_timeout_seconds': float(effective_timeout),
    }
    fields: dict[str, ResolvedBudgetField] = {
        'max_total_attempts_per_run': attempts_field,
        'max_elapsed_seconds': elapsed_field,
        'max_in_flight': concurrency_field,
        'attempt_timeout_seconds': timeout_field,
    }
    if max_estimated_cost is not None:
        policy_mapping['max_estimated_cost'] = float(max_estimated_cost)
        fields['max_estimated_cost'] = ResolvedBudgetField(
            default=None,
            effective=float(max_estimated_cost),
            source='queue_limit',
            user_configured=True,
        )
    if max_actual_cost is not None:
        policy_mapping['max_actual_cost'] = float(max_actual_cost)
        fields['max_actual_cost'] = ResolvedBudgetField(
            default=None,
            effective=float(max_actual_cost),
            source='queue_limit',
            user_configured=True,
        )
    return ResolvedSyncRunPolicy(
        policy=ExecutorPolicy.from_mapping(policy_mapping),
        fields=fields,
    )


def apply_queue_auto_sizing(
    resolved: ResolvedSyncRunPolicy,
    *,
    dispatch_requests: int,
) -> ResolvedSyncRunPolicy:
    """Scale unconfigured queue attempt/time allowances without raising user caps.

    User-configured attempt, wall-time, or cost caps are never expanded.
    """
    count = max(0, int(dispatch_requests))
    policy = resolved.policy
    fields = dict(resolved.fields)
    new_attempts = policy.max_total_attempts_per_run
    new_elapsed = policy.max_elapsed_seconds

    attempts_field = fields['max_total_attempts_per_run']
    if not attempts_field.user_configured and count > 0:
        sized_attempts = max(
            int(attempts_field.default or DEFAULT_MAX_TOTAL_ATTEMPTS_PER_RUN),
            count * policy.max_attempts_per_root,
        )
        new_attempts = sized_attempts
        fields['max_total_attempts_per_run'] = ResolvedBudgetField(
            default=attempts_field.default,
            effective=sized_attempts,
            source='queue_auto',
            user_configured=False,
        )

    elapsed_field = fields['max_elapsed_seconds']
    if not elapsed_field.user_configured and count > 0:
        waves = math.ceil(count / max(1, policy.max_in_flight))
        sized_elapsed = max(
            int(elapsed_field.default or DEFAULT_MAX_ELAPSED_SECONDS),
            int(math.ceil(waves * policy.attempt_timeout_seconds)),
        )
        new_elapsed = float(sized_elapsed)
        fields['max_elapsed_seconds'] = ResolvedBudgetField(
            default=elapsed_field.default,
            effective=sized_elapsed,
            source='queue_auto',
            user_configured=False,
        )

    updated_policy = replace(
        policy,
        max_total_attempts_per_run=new_attempts,
        max_elapsed_seconds=new_elapsed,
    )
    return ResolvedSyncRunPolicy(policy=updated_policy, fields=fields)


@dataclass(frozen=True)
class HistoricalLatencySummary:
    """Observed succeeded-attempt latency statistics from recent durable runs."""

    sample_count: int = 0
    sample_scope: str = 'none'
    min_seconds: float | None = None
    median_seconds: float | None = None
    p90_seconds: float | None = None
    mean_seconds: float | None = None
    confident: bool = False
    uncertainty_reason: str = 'no_historical_samples'

    def to_dict(self) -> dict[str, Any]:
        return {
            'sample_count': self.sample_count,
            'sample_scope': self.sample_scope,
            'min_seconds': round(self.min_seconds, 2) if self.min_seconds is not None else None,
            'median_seconds': round(self.median_seconds, 2) if self.median_seconds is not None else None,
            'p90_seconds': round(self.p90_seconds, 2) if self.p90_seconds is not None else None,
            'mean_seconds': round(self.mean_seconds, 2) if self.mean_seconds is not None else None,
            'confident': self.confident,
            'uncertainty_reason': self.uncertainty_reason,
        }


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * max(0.0, min(1.0, q))
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return sorted_values[low]
    weight = pos - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _summarize_latency_samples(
    samples: Sequence[float],
    *,
    scope: str,
) -> HistoricalLatencySummary:
    ordered = sorted(float(x) for x in samples if 0.0 < float(x) <= _MAX_VALID_LATENCY_SAMPLE_SECONDS)
    if not ordered:
        return HistoricalLatencySummary()
    count = len(ordered)
    confident = scope == 'same_model' and count >= MIN_LATENCY_CONFIDENT_SAMPLES
    return HistoricalLatencySummary(
        sample_count=count,
        sample_scope=scope,
        min_seconds=ordered[0],
        median_seconds=_percentile(ordered, 0.5),
        p90_seconds=_percentile(ordered, 0.9),
        mean_seconds=sum(ordered) / count,
        confident=confident,
        uncertainty_reason=(
            'project_fallback' if scope == 'project_fallback'
            else '' if confident else 'insufficient_historical_samples'
        ),
    )


def collect_historical_attempt_latencies(
    sync_runs_dir: str | Path | None,
    *,
    model: str = '',
    provider: str = '',
    max_runs: int = 10,
    max_samples: int = 200,
) -> HistoricalLatencySummary:
    """Scan recent valid durable runs read-only for succeeded attempt latencies.

    Prefers samples matching ``model`` (and ``provider`` when given); falls back
    to project-wide samples when fewer than ``MIN_LATENCY_CONFIDENT_SAMPLES``
    same-model samples exist.
    """
    if not sync_runs_dir:
        return HistoricalLatencySummary()
    root = Path(sync_runs_dir)
    if not root.is_dir():
        return HistoricalLatencySummary()

    from execution.sync_run_store import SyncRunStore

    candidates: list[tuple[str, str]] = []
    for entry in root.iterdir():
        if not entry.is_dir() or not contracts.validate_run_id(entry.name):
            continue
        if not (entry / 'state.sqlite3').is_file():
            continue
        try:
            store = SyncRunStore(root, entry.name)
            run = store.get_run()
            candidates.append((str(run.get('created_at') or ''), entry.name))
        except Exception:
            continue

    candidates.sort(reverse=True)
    target_model = str(model or '').strip()
    target_provider = str(provider or '').strip()
    same_model_samples: list[float] = []
    project_samples: list[float] = []

    for _created_at, run_id in candidates[: max(1, int(max_runs))]:
        if len(same_model_samples) >= max_samples and len(project_samples) >= max_samples:
            break
        try:
            store = SyncRunStore(root, run_id)
            with store._conn() as conn:
                rows = conn.execute(
                    'SELECT model, provider, dispatch_time, finish_time '
                    'FROM attempts '
                    'WHERE run_id = ? AND status = ? '
                    'AND dispatch_time IS NOT NULL AND finish_time IS NOT NULL '
                    'ORDER BY created_at DESC LIMIT ?',
                    (run_id, contracts.AttemptStatus.SUCCEEDED.value, max_samples),
                ).fetchall()
        except Exception:
            continue
        for row in rows:
            try:
                dt = (parse_utc(str(row['finish_time'])) - parse_utc(str(row['dispatch_time']))).total_seconds()
            except Exception:
                continue
            if not (0.0 < dt <= _MAX_VALID_LATENCY_SAMPLE_SECONDS):
                continue
            if len(project_samples) < max_samples:
                project_samples.append(dt)
            row_model = str(row['model'] or '').strip()
            row_provider = str(row['provider'] or '').strip()
            if (
                target_model
                and row_model == target_model
                and (not target_provider or row_provider == target_provider)
                and len(same_model_samples) < max_samples
            ):
                same_model_samples.append(dt)

    if len(same_model_samples) >= MIN_LATENCY_CONFIDENT_SAMPLES:
        return _summarize_latency_samples(same_model_samples, scope='same_model')
    if len(project_samples) >= MIN_LATENCY_CONFIDENT_SAMPLES:
        return _summarize_latency_samples(project_samples, scope='project_fallback')
    if same_model_samples:
        return _summarize_latency_samples(same_model_samples, scope='same_model')
    if project_samples:
        return _summarize_latency_samples(project_samples, scope='project_fallback')
    return HistoricalLatencySummary()


@dataclass(frozen=True)
class DeriveReuseSummary:
    """Read-only projection of work reused from a terminal run during ``sync-derive``."""

    source_run_id: str
    total_plan_requests: int
    reused_complete_requests: int
    reused_partial_requests: int
    dispatch_requests: int
    total_plan_items: int
    reused_items: int
    pending_dispatch_items: int
    exact_payload_matched: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            'source_run_id': self.source_run_id,
            'total_plan_requests': self.total_plan_requests,
            'reused_complete_requests': self.reused_complete_requests,
            'reused_partial_requests': self.reused_partial_requests,
            'dispatch_requests': self.dispatch_requests,
            'total_plan_items': self.total_plan_items,
            'reused_items': self.reused_items,
            'pending_dispatch_items': self.pending_dispatch_items,
            'exact_payload_matched': self.exact_payload_matched,
        }


def _request_payload_dict(request: Any) -> dict[str, Any]:
    if hasattr(request, 'to_dict'):
        return dict(request.to_dict())
    return dict(request)


def summarize_derive_reuse(
    source_store,
    requests: Sequence[Any],
    *,
    reuse_validator: Callable[[str, Any], bool],
    reuse_request_matcher: Callable[[Mapping[str, Any], Mapping[str, Any]], bool] | None = None,
    retry_unknown: bool = False,
    match_by_id_only: bool = False,
) -> DeriveReuseSummary:
    """Estimate reusable vs. pending dispatch counts for a derived run.

    Uses the same winner eligibility rules as ``SyncRunService._seed_reusable_results``.
    When ``match_by_id_only=True`` (pre-retrieval pass), roots are matched by
    ``request_id`` and ``expected_ids`` before RAG/Source Index blocks are materialized.
    """
    req_dicts = [_request_payload_dict(req) for req in requests]
    total_plan_requests = len(req_dicts)
    total_plan_items = sum(len(list(req.get('expected_ids') or ())) for req in req_dicts)

    retry_unknown_ids: set[str] = set()
    if retry_unknown:
        with source_store._conn() as conn:
            rows = conn.execute(
                'SELECT expected_ids_json FROM requests WHERE run_id = ? AND status = ?',
                (source_store.run_id, contracts.RequestStatus.OUTCOME_UNKNOWN.value),
            ).fetchall()
            for row in rows:
                retry_unknown_ids.update(json.loads(row['expected_ids_json'] or '[]'))

    reused_complete_requests = 0
    reused_partial_requests = 0
    reused_items = 0

    with source_store._conn() as conn:
        source_roots = {
            str(row['request_id']): row
            for row in conn.execute(
                'SELECT * FROM requests WHERE run_id = ? AND parent_request_id IS NULL',
                (source_store.run_id,),
            ).fetchall()
        }
        for current in req_dicts:
            request_id = str(current.get('request_id') or '')
            source_root = source_roots.get(request_id)
            if source_root is None:
                continue
            expected_ids = [str(item_id) for item_id in (current.get('expected_ids') or ())]
            if match_by_id_only:
                saved_expected = [
                    str(item_id) for item_id in json.loads(source_root['expected_ids_json'] or '[]')
                ]
                if saved_expected != expected_ids:
                    continue
            else:
                saved_payload = str(source_root['payload_json'])
                if saved_payload != contracts.canonical_json(current):
                    if reuse_request_matcher is None or not reuse_request_matcher(
                        json.loads(saved_payload),
                        current,
                    ):
                        continue

            winners = conn.execute(
                'SELECT item_results.* FROM item_results JOIN requests '
                'ON requests.run_id = item_results.run_id '
                'AND requests.request_id = item_results.winner_request_id '
                'WHERE item_results.run_id = ? AND requests.root_request_id = ?',
                (source_store.run_id, request_id),
            ).fetchall()
            from execution.sync_derive_reuse import verify_winner_translation_payload

            reusable_for_root: set[str] = set()
            expected_set = set(expected_ids)
            for winner in winners:
                item_id = str(winner['item_id'])
                if item_id not in expected_set or item_id in retry_unknown_ids:
                    continue
                attempt_id = winner['winner_attempt_id']
                attempt_status = None
                if attempt_id:
                    attempt = conn.execute(
                        'SELECT status FROM attempts WHERE attempt_id = ?',
                        (attempt_id,),
                    ).fetchone()
                    attempt_status = str(attempt['status']) if attempt is not None else None
                valid, translation, _recorded_digest, _invalid_reason = (
                    verify_winner_translation_payload(winner, attempt_status=attempt_status)
                )
                if not valid:
                    continue
                if not reuse_validator(item_id, translation):
                    continue
                reusable_for_root.add(item_id)

            if not reusable_for_root:
                continue
            reused_items += len(reusable_for_root)
            if len(reusable_for_root) >= len(expected_ids):
                reused_complete_requests += 1
            else:
                reused_partial_requests += 1

    dispatch_requests = max(0, total_plan_requests - reused_complete_requests)
    pending_dispatch_items = max(0, total_plan_items - reused_items)
    return DeriveReuseSummary(
        source_run_id=str(source_store.run_id),
        total_plan_requests=total_plan_requests,
        reused_complete_requests=reused_complete_requests,
        reused_partial_requests=reused_partial_requests,
        dispatch_requests=dispatch_requests,
        total_plan_items=total_plan_items,
        reused_items=reused_items,
        pending_dispatch_items=pending_dispatch_items,
        exact_payload_matched=not match_by_id_only,
    )


def _round_up_minutes(seconds: float) -> int:
    if seconds <= 0:
        return 60
    return int(math.ceil(seconds / 60.0) * 60)


def _risk_entry(code: str, severity: str, message: str) -> dict[str, str]:
    return {'code': code, 'severity': severity, 'message': message}


@dataclass(frozen=True)
class SyncRunBudgetEvaluation:
    """Shared budget preflight decision consumed by CLI, queue, and GUI."""

    payload: dict[str, Any]
    risks: tuple[dict[str, str], ...]
    blocked: bool
    blocking_reasons: tuple[str, ...]
    resolved_policy: ResolvedSyncRunPolicy

    @property
    def primary_blocking_risk(self) -> dict[str, str] | None:
        for risk in self.risks:
            if risk.get('severity') == 'error':
                return risk
        return None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.payload)


def evaluate_sync_run_budget(
    *,
    resolved_policy: ResolvedSyncRunPolicy,
    total_plan_requests: int,
    total_plan_items: int | None = None,
    engine: str = 'renpy',
    run_kind: str = 'initial',
    execution_mode: str = 'direct',
    reuse_summary: DeriveReuseSummary | None = None,
    latency: HistoricalLatencySummary | None = None,
    allow_segmented_run: bool = False,
) -> SyncRunBudgetEvaluation:
    """Evaluate request, retry, concurrency, and wall-time feasibility for a run."""
    policy = resolved_policy.policy
    normalized_engine = str(engine or 'renpy').strip() or 'renpy'
    total_reqs = max(0, int(total_plan_requests))
    total_items = total_reqs if total_plan_items is None else max(0, int(total_plan_items))

    if reuse_summary is not None:
        reused_complete_requests = reuse_summary.reused_complete_requests
        reused_partial_requests = reuse_summary.reused_partial_requests
        dispatch_requests = reuse_summary.dispatch_requests
        reused_items = reuse_summary.reused_items
        pending_dispatch_items = reuse_summary.pending_dispatch_items
        source_run_id = reuse_summary.source_run_id
    else:
        reused_complete_requests = 0
        reused_partial_requests = 0
        dispatch_requests = total_reqs
        reused_items = 0
        pending_dispatch_items = total_items
        source_run_id = ''

    minimum_requests = dispatch_requests
    attempt_limit = int(policy.max_total_attempts_per_run)
    max_elapsed_seconds = int(math.ceil(float(policy.max_elapsed_seconds)))
    attempt_timeout_seconds = float(policy.attempt_timeout_seconds)
    max_in_flight = int(policy.max_in_flight)

    retry_headroom = max(0, attempt_limit - minimum_requests)
    attempt_deficit = max(0, minimum_requests - attempt_limit)
    # Reserve 10% retry/split headroom (rounded up) for non-empty plans.
    recommended_retry_reserve = (minimum_requests + 9) // 10 if minimum_requests > 0 else 0
    recommended_minimum_attempts = minimum_requests + recommended_retry_reserve

    lat = latency if latency is not None else HistoricalLatencySummary()
    waves_minimum = math.ceil(minimum_requests / max(1, max_in_flight)) if minimum_requests > 0 else 0
    waves_recommended = (
        math.ceil(recommended_minimum_attempts / max(1, max_in_flight))
        if recommended_minimum_attempts > 0
        else 0
    )

    if lat.confident and lat.median_seconds is not None:
        per_req_min = float(lat.min_seconds or lat.median_seconds)
        per_req_est = float(lat.median_seconds)
        per_req_max = max(float(lat.p90_seconds or lat.median_seconds), per_req_est)
        uncertain = False
        uncertainty_reason = ''
        estimate_basis = f'historical_{lat.sample_scope}'
    elif lat.sample_count > 0 and lat.median_seconds is not None:
        per_req_min = float(lat.min_seconds or lat.median_seconds)
        per_req_est = float(lat.median_seconds)
        per_req_max = max(
            float(lat.p90_seconds or lat.median_seconds),
            per_req_est,
            FALLBACK_SECONDS_PER_REQUEST_MAX,
        )
        uncertain = True
        uncertainty_reason = lat.uncertainty_reason or 'insufficient_historical_samples'
        estimate_basis = f'limited_historical_{lat.sample_scope}'
    else:
        per_req_min = FALLBACK_SECONDS_PER_REQUEST_MIN
        per_req_est = FALLBACK_SECONDS_PER_REQUEST_DEFAULT
        per_req_max = FALLBACK_SECONDS_PER_REQUEST_MAX
        uncertain = True
        uncertainty_reason = 'no_historical_samples'
        estimate_basis = 'conservative_fallback'

    estimated_min_seconds = int(math.ceil(waves_minimum * per_req_min))
    estimated_seconds = int(math.ceil(waves_minimum * per_req_est))
    estimated_max_seconds = int(math.ceil(waves_recommended * per_req_max))
    recommended_elapsed_seconds = (
        _round_up_minutes(max(float(estimated_max_seconds), attempt_timeout_seconds))
        if minimum_requests > 0
        else max_elapsed_seconds
    )

    time_estimate = {
        'basis': estimate_basis,
        'confident': not uncertain,
        'uncertain': uncertain,
        'uncertainty_reason': uncertainty_reason,
        'sample_count': lat.sample_count,
        'sample_scope': lat.sample_scope,
        'per_request_min_seconds': round(per_req_min, 2),
        'per_request_seconds': round(per_req_est, 2),
        'per_request_max_seconds': round(per_req_max, 2),
        'waves_minimum': waves_minimum,
        'waves_recommended': waves_recommended,
        'estimated_min_seconds': estimated_min_seconds,
        'estimated_seconds': estimated_seconds,
        'estimated_max_seconds': estimated_max_seconds,
        'recommended_elapsed_seconds': recommended_elapsed_seconds,
        'max_in_flight': max_in_flight,
    }

    config_key = (
        'sugarcube.max_total_attempts_per_run'
        if normalized_engine == 'sugarcube'
        else 'sync.max_total_attempts_per_run'
    )
    elapsed_config_key = (
        'sugarcube.max_elapsed_seconds'
        if normalized_engine == 'sugarcube'
        else 'sync.max_elapsed_seconds'
    )

    risks: list[dict[str, str]] = []
    blocking_reasons: list[str] = []
    segmented_supported = False
    kind_label = '补译派生' if run_kind == 'derive' else '初次运行'

    if minimum_requests > 0:
        if attempt_limit < minimum_requests:
            segmented_supported = True
            severity = 'warning' if allow_segmented_run else 'error'
            if severity == 'error':
                blocking_reasons.append('attempt_budget_insufficient')
            reuse_note = (
                f'（已排除完全复用的 {reused_complete_requests} 个请求，保留部分复用待补译 {reused_partial_requests} 个）'
                if reuse_summary is not None and (reused_complete_requests or reused_partial_requests)
                else ''
            )
            if normalized_engine == 'sugarcube':
                code = 'SUGARCUBE_RUN_ATTEMPT_LIMIT'
                msg = (
                    f'{minimum_requests} 个初始请求超过运行上限（{attempt_limit} 次）{reuse_note}。'
                    f'建议将 {config_key} 至少设为 {recommended_minimum_attempts}，'
                    '为重试和拆分后的请求留出余量。'
                )
            else:
                code = 'SYNC_RUN_ATTEMPT_BUDGET_INSUFFICIENT'
                msg = (
                    f'{kind_label}至少需要 {minimum_requests} 次请求{reuse_note}，'
                    f'超过当前尝试上限 {attempt_limit} 次（缺口 {attempt_deficit} 次）。'
                    f'建议将 {config_key} 至少设为 {recommended_minimum_attempts}（含 10% 重试/拆分余量），'
                    '或显式传入 --allow-segmented-run 分段执行后使用 sync-derive 续译。'
                )
            if allow_segmented_run:
                msg += '（已明确选择分段执行，不会自动扩大上限。）'
            risks.append(_risk_entry(code, severity, msg))
        elif attempt_limit == minimum_requests:
            if normalized_engine == 'sugarcube':
                code = 'SUGARCUBE_RUN_ATTEMPT_LIMIT'
                msg = (
                    f'{minimum_requests} 个初始请求刚好用满运行上限，没有重试余量（{attempt_limit} 次）。'
                    f'建议将 {config_key} 至少设为 {recommended_minimum_attempts}，'
                    '为重试和拆分后的请求留出余量。'
                )
            else:
                code = 'SYNC_RUN_ATTEMPT_NO_HEADROOM'
                msg = (
                    f'{kind_label}需要 {minimum_requests} 次请求，刚好用满尝试上限 {attempt_limit} 次，'
                    f'没有重试或拆分余量。建议将 {config_key} 至少设为 {recommended_minimum_attempts}。'
                )
            risks.append(_risk_entry(code, 'warning', msg))
        elif normalized_engine != 'sugarcube' and retry_headroom < recommended_retry_reserve:
            risks.append(_risk_entry(
                'SYNC_RUN_ATTEMPT_LOW_HEADROOM',
                'warning',
                f'当前重试/拆分余量为 {retry_headroom} 次，低于建议余量 {recommended_retry_reserve} 次。'
                f'建议将 {config_key} 设为 {recommended_minimum_attempts}。',
            ))

        time_risk_emitted = False
        if not uncertain and estimated_seconds > max_elapsed_seconds:
            segmented_supported = True
            time_risk_emitted = True
            severity = 'warning' if allow_segmented_run else 'error'
            if severity == 'error':
                blocking_reasons.append('time_budget_insufficient')
            msg = (
                f'按并发 {max_in_flight} 与历史延迟（中位数 {per_req_est:.1f}s，样本 {lat.sample_count}）估算，'
                f'{kind_label}预计耗时约 {format_duration_human(estimated_seconds)}，'
                f'超过整轮运行时限 {format_duration_human(max_elapsed_seconds)}'
                f'（单次请求超时为 {format_duration_human(attempt_timeout_seconds)}）。'
                f'建议将 {elapsed_config_key} 设为 {recommended_elapsed_seconds} 秒'
                f'（约 {format_duration_human(recommended_elapsed_seconds)}）或提高并发上限，'
                '或显式传入 --allow-segmented-run 分段执行。'
            )
            if allow_segmented_run:
                msg += '（已明确选择分段执行，不会自动扩大上限。）'
            risks.append(_risk_entry('SYNC_RUN_TIME_BUDGET_INSUFFICIENT', severity, msg))
        elif uncertain and estimated_seconds > max_elapsed_seconds:
            time_risk_emitted = True
            reason_text = (
                '当前无历史延迟样本'
                if uncertainty_reason == 'no_historical_samples'
                else '当前模型与提供方的样本不足，仅参考项目历史耗时'
                if uncertainty_reason == 'project_fallback'
                else f'历史延迟样本不足（{lat.sample_count}/{MIN_LATENCY_CONFIDENT_SAMPLES}）'
            )
            risks.append(_risk_entry(
                'SYNC_RUN_TIME_BUDGET_RISK',
                'warning',
                f'{reason_text}，耗时估算存在不确定性。按并发 {max_in_flight} 保守估算'
                f'约 {format_duration_human(estimated_seconds)}'
                f'（范围 {format_duration_human(estimated_min_seconds)}–{format_duration_human(estimated_max_seconds)}），'
                f'可能超过整轮运行时限 {format_duration_human(max_elapsed_seconds)}。'
                f'建议将 {elapsed_config_key} 设为 {recommended_elapsed_seconds} 秒'
                '或提前做好分段续译准备。',
            ))

        if not time_risk_emitted and max_elapsed_seconds < attempt_timeout_seconds:
            risks.append(_risk_entry(
                'SYNC_RUN_TIME_BELOW_SINGLE_TIMEOUT',
                'warning',
                f'整轮运行时限 {format_duration_human(max_elapsed_seconds)} 短于单次请求超时 '
                f'{format_duration_human(attempt_timeout_seconds)}；单次请求尚未超时前整轮可能已到期停止。',
            ))

    # Retrieval can change a prompt without changing its ID. Keep the
    # optimistic minimum visible, but guard the no-reuse case before billing.
    provisional = bool(reuse_summary and not reuse_summary.exact_payload_matched and reused_items)
    if provisional:
        full_seconds = math.ceil(math.ceil(total_reqs / max_in_flight) * per_req_est)
        needs_consent = not blocking_reasons and (
            total_reqs > attempt_limit or (not uncertain and full_seconds > max_elapsed_seconds)
        )
        if needs_consent:
            segmented_supported = True
            if not allow_segmented_run:
                blocking_reasons.append('conditional_reuse_budget')
        risks.append(_risk_entry(
            'SYNC_RUN_REUSE_UNCONFIRMED',
            'error' if needs_consent and not allow_segmented_run else 'warning',
            f'检索前仅按 ID 预计可复用 {reused_items} 条。检索后将核对完整请求和译文。'
            f'若无法复用，首轮需要 {total_reqs} 次请求，预计耗时约 {format_duration_human(full_seconds)}。'
            + ('请调整预算或显式传入 --allow-segmented-run 分段执行。'
               if needs_consent and not allow_segmented_run else ''),
        ))

    blocked = bool(blocking_reasons)
    decision = (
        'block'
        if blocked
        else 'segmented'
        if segmented_supported and allow_segmented_run
        else 'warn'
        if any(r['severity'] == 'warning' for r in risks)
        else 'allow'
    )

    payload: dict[str, Any] = {
        'schema_version': RUN_BUDGET_SCHEMA_VERSION,
        'engine': normalized_engine,
        'run_kind': run_kind,
        'execution_mode': execution_mode,
        'source_run_id': source_run_id,
        'initial_requests': minimum_requests,
        'minimum_requests': minimum_requests,
        'total_plan_requests': total_reqs,
        'reuse_provisional': provisional,
        'reused_complete_requests': reused_complete_requests,
        'reused_partial_requests': reused_partial_requests,
        'reused_items': reused_items,
        'pending_dispatch_items': pending_dispatch_items,
        'max_total_attempts_per_run': attempt_limit,
        'retry_headroom': retry_headroom,
        'attempt_deficit': attempt_deficit,
        'recommended_retry_reserve': recommended_retry_reserve,
        'recommended_minimum_attempts': recommended_minimum_attempts,
        'max_elapsed_seconds': max_elapsed_seconds,
        'attempt_timeout_seconds': int(attempt_timeout_seconds) if attempt_timeout_seconds.is_integer() else attempt_timeout_seconds,
        'recommended_elapsed_seconds': recommended_elapsed_seconds,
        'max_in_flight': max_in_flight,
        'defaults': resolved_policy.defaults_dict(),
        'override_sources': resolved_policy.override_sources_dict(),
        'frozen': resolved_policy.frozen_dict(),
        'time_estimate': time_estimate,
        'decision': decision,
        'blocked': blocked,
        'blocking_reasons': list(blocking_reasons),
        'segmented_execution_supported': segmented_supported,
        'segmented_execution_approved': bool(segmented_supported and allow_segmented_run),
        'allow_segmented_run': bool(allow_segmented_run),
    }

    return SyncRunBudgetEvaluation(
        payload=payload,
        risks=tuple(risks),
        blocked=blocked,
        blocking_reasons=tuple(blocking_reasons),
        resolved_policy=resolved_policy,
    )


def format_duration_human(seconds: int | float) -> str:
    """Format seconds into a compact Chinese duration string."""
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours and minutes:
        return f'{hours} 小时 {minutes} 分钟'
    if hours:
        return f'{hours} 小时'
    if minutes and secs:
        return f'{minutes} 分 {secs} 秒'
    if minutes:
        return f'{minutes} 分钟'
    return f'{secs} 秒'


def format_budget_source_label(source: str) -> str:
    """Translate an internal policy override source tag for CLI/GUI display."""
    raw = str(source or '').strip()
    if raw == 'default':
        return '默认'
    if raw == 'queue_auto':
        return '队列自动评估'
    if raw == 'queue_limit':
        return '队列费用上限'
    if raw.startswith('cli:'):
        return f'命令行 {raw[4:]}'
    if raw.startswith('config:'):
        return f'配置 {raw[7:]}'
    return raw or '默认'


def format_run_budget_detail_lines(budget: Mapping[str, Any]) -> list[str]:
    """Render detailed run budget lines distinguishing defaults, sources, frozen caps, and timeouts."""
    if not isinstance(budget, Mapping):
        return []
    lines: list[str] = []
    run_kind = str(budget.get('run_kind') or 'initial')
    execution_mode = str(budget.get('execution_mode') or 'direct')
    mode_label = '队列' if execution_mode == 'queue' else '直启'
    kind_label = '补译派生' if run_kind == 'derive' else '初次运行'
    reused_reqs = int(budget.get('reused_complete_requests') or 0)
    reused_partial = int(budget.get('reused_partial_requests') or 0)
    reused_items = int(budget.get('reused_items') or 0)
    pending_items = budget.get('pending_dispatch_items')
    if run_kind == 'derive' or reused_reqs or reused_partial:
        reuse_parts = [f'类型：{kind_label}（{mode_label}）']
        if budget.get('source_run_id'):
            reuse_parts.append(f"来源 {budget['source_run_id']}")
        if budget.get('reuse_provisional'):
            reuse_parts.append(f"检索前暂估，若无法复用需 {budget['total_plan_requests']} 次请求")
        reuse_parts.append(f'完全复用 {reused_reqs} 个请求')
        if reused_partial:
            reuse_parts.append(f'部分复用 {reused_partial} 个请求')
        if reused_items:
            reuse_parts.append(f'复用 {reused_items} 条')
        if pending_items is not None:
            reuse_parts.append(f'待派发 {int(pending_items)} 条')
        lines.append('运行复用：' + '，'.join(reuse_parts))
    elif 'run_kind' in budget:
        lines.append(f'运行类型：{kind_label}（{mode_label}）')

    defaults = _as_mapping(budget.get('defaults'))
    sources = _as_mapping(budget.get('override_sources'))
    frozen = _as_mapping(budget.get('frozen'))
    if defaults or sources or frozen:
        att_def = defaults.get('max_total_attempts_per_run', 100)
        att_eff = frozen.get('max_total_attempts_per_run', budget.get('max_total_attempts_per_run', 100))
        att_src = format_budget_source_label(str(sources.get('max_total_attempts_per_run') or 'default'))

        time_def = defaults.get('max_elapsed_seconds', 3600)
        time_eff = frozen.get('max_elapsed_seconds', budget.get('max_elapsed_seconds', 3600))
        time_src = format_budget_source_label(str(sources.get('max_elapsed_seconds') or 'default'))

        conc_def = defaults.get('max_in_flight', 1)
        conc_eff = frozen.get('max_in_flight', budget.get('max_in_flight', 1))
        conc_src = format_budget_source_label(str(sources.get('max_in_flight') or 'default'))

        timeout_def = defaults.get('attempt_timeout_seconds', 120)
        timeout_eff = frozen.get('attempt_timeout_seconds', budget.get('attempt_timeout_seconds', 120))
        timeout_src = format_budget_source_label(str(sources.get('attempt_timeout_seconds') or 'default'))

        lines.append(
            f'预算来源：尝试上限 {att_eff} 次（默认 {att_def}，来源：{att_src}）'
            f'；整轮时限 {time_eff} 秒（默认 {time_def}，来源：{time_src}）'
            f'；单次请求超时 {timeout_eff} 秒（默认 {timeout_def}，来源：{timeout_src}）'
            f'；并发 {conc_eff}（默认 {conc_def}，来源：{conc_src}）'
        )
        if 'max_estimated_cost' in frozen or 'max_actual_cost' in frozen:
            cost_val = frozen.get('max_estimated_cost')
            if cost_val is None:
                cost_val = frozen.get('max_actual_cost')
            if cost_val is not None:
                lines.append(f'费用上限：${cost_val}（冻结值，预检不会自动扩大）')
    elif 'attempt_timeout_seconds' in budget:
        lines.append(
            f"时限区分：单次请求超时 {budget['attempt_timeout_seconds']} 秒 / "
            f"整轮运行时限 {budget.get('max_elapsed_seconds', 3600)} 秒"
        )

    time_est = _as_mapping(budget.get('time_estimate'))
    if time_est:
        est_s = time_est.get('estimated_seconds', 0)
        est_min = time_est.get('estimated_min_seconds', est_s)
        est_max = time_est.get('estimated_max_seconds', est_s)
        samples = int(time_est.get('sample_count') or 0)
        conc = int(time_est.get('max_in_flight') or budget.get('max_in_flight') or 1)
        if time_est.get('uncertain'):
            reason = (
                '无历史延迟样本'
                if time_est.get('uncertainty_reason') == 'no_historical_samples'
                else '当前模型与提供方的样本不足，仅参考项目历史耗时'
                if time_est.get('uncertainty_reason') == 'project_fallback'
                else f'历史延迟样本不足（{samples}/{MIN_LATENCY_CONFIDENT_SAMPLES}）'
            )
            lines.append(
                f'耗时估算：约 {format_duration_human(est_s)}'
                f'（范围 {format_duration_human(est_min)}–{format_duration_human(est_max)}，'
                f'并发 {conc}；不确定：{reason}）'
            )
        else:
            lines.append(
                f'耗时估算：约 {format_duration_human(est_s)}'
                f'（范围 {format_duration_human(est_min)}–{format_duration_human(est_max)}，'
                f'并发 {conc}，历史样本 {samples} 次）'
            )

    if budget.get('segmented_execution_approved'):
        lines.append('执行模式：已明确允许分段执行（不会自动扩大上限，耗尽后保留结果并可用 sync-derive 续译）')
    elif budget.get('blocked') and budget.get('recommended_minimum_attempts'):
        lines.append(
            f"建议值：尝试上限至少 {budget['recommended_minimum_attempts']} 次，"
            f"整轮时限约 {budget.get('recommended_elapsed_seconds', budget.get('max_elapsed_seconds', 3600))} 秒"
        )

    return lines


def format_run_budget_lines(budget: Mapping[str, Any]) -> list[str]:
    """Format compact CLI summary lines for any durable Sync engine."""
    if not isinstance(budget, Mapping):
        return []
    head = (
        f"Run budget: {budget.get('initial_requests', 0)} initial requests, "
        f"{budget.get('max_total_attempts_per_run', 0)} total attempts, "
        f"{budget.get('retry_headroom', 0)} spare attempts, "
        f"{budget.get('max_elapsed_seconds', 0)} seconds"
    )
    if 'max_in_flight' in budget:
        head += f", {budget['max_in_flight']} concurrent requests"
    return [head, *format_run_budget_detail_lines(budget)]


def is_only_segmentable_budget_blocked(payload: Mapping[str, Any] | None) -> bool:
    """Return True when every blocking preflight risk is a segmentable run-budget limit."""
    if not isinstance(payload, Mapping):
        return False
    risks = [
        risk
        for risk in (payload.get('risks') or ())
        if isinstance(risk, Mapping) and str(risk.get('severity') or '').lower() == 'error'
    ]
    if not risks:
        return False
    if not all(str(risk.get('code') or '') in SEGMENTABLE_BUDGET_RISK_CODES for risk in risks):
        return False
    budget = _as_mapping(payload.get('run_budget'))
    if not budget:
        return False
    return bool(budget.get('segmented_execution_supported', True))
