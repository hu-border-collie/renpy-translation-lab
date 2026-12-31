# -*- coding: utf-8 -*-
"""Pure service boundary for durable Sync start/resume/status/cancel (#347 P4)."""

from __future__ import annotations

import json
from http.client import HTTPException
from ssl import SSLEOFError
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from foundation.atomic_io import atomic_write_text, file_sha256
from execution.durable_sync_executor import (
    DurableSyncExecutor,
    ProviderFailure,
    ProviderOutcome,
)
from execution.sync_result_export import deliver_usage_outbox, export_run_artifacts
from execution.sync_retry_policy import ExecutorPolicy
from execution.sync_retry_policy import missing_lineage_suffix
from execution import sync_run_contracts as contracts
from execution.sync_run_contracts import (
    ErrorCategory,
    ErrorCode,
    RunStatus,
    SyncRunError,
    build_run_id,
    canonical_json,
    normalize_client_token,
    sha256_hex,
)
from execution.sync_run_store import SyncRunStore
from execution.sync_response_failure import decode_response, finish_reason, receipt_usage


def _notify_run_created(
    callback: Callable[[str], None] | None,
    run_id: str,
) -> None:
    """Announce a durable run before its synchronous execution starts.

    Observers are advisory: a broken log/UI pipe must not abort a run that has
    already been durably created. An explicit CLI refusal (SystemExit) still
    propagates before execution.
    """

    if callback is None:
        return
    try:
        callback(str(run_id))
    except Exception as exc:
        import sys as _sys

        _sys.stderr.write(
            "Warning: durable run-created observer failed: "
            f"{type(exc).__name__}\n"
        )


BackendFactory = Callable[[SyncRunStore], Any]
DerivedBuilderFactory = Callable[[SyncRunStore], Callable]
ReservationFactory = Callable[[SyncRunStore], Callable[[Mapping[str, Any]], Mapping[str, Any]]]
FreshnessReporter = Callable[[SyncRunStore], Mapping[str, Any]]
ReuseValidator = Callable[[str, Any], bool]
ReuseRequestMatcher = Callable[[Mapping[str, Any], Mapping[str, Any]], bool]
RunArtifactProvider = Callable[[SyncRunStore], Sequence[Mapping[str, Any]]]


def _plan_build_payload(plan_build) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    plan = getattr(plan_build, 'plan', None)
    requests = getattr(plan_build, 'requests', None)
    if plan is None and isinstance(plan_build, Mapping):
        plan = plan_build.get('plan')
        requests = plan_build.get('requests')
    if hasattr(plan, 'to_dict'):
        plan = plan.to_dict()
    request_payloads = [
        request.to_dict() if hasattr(request, 'to_dict') else dict(request)
        for request in (requests or [])
    ]
    if not isinstance(plan, Mapping) or requests is None:
        raise ValueError('plan_build requires a plan and request collection')
    return dict(plan), request_payloads


def _profile_digest(plan: Mapping[str, Any]) -> str:
    return sha256_hex(canonical_json(plan.get('model_profile_snapshot') or {}))


def _resume_fingerprint(plan: Mapping[str, Any]) -> str:
    payload = {
        'plan_id': plan.get('plan_id'),
        'plan_fingerprint': plan.get('plan_fingerprint'),
        'source_identity': plan.get('source_identity') or {},
        'config_fingerprint': plan.get('config_fingerprint') or '',
        'model_profile_snapshot': plan.get('model_profile_snapshot') or {},
    }
    return sha256_hex(canonical_json(payload))


def default_freshness_report(_store: SyncRunStore) -> dict[str, Any]:
    return {
        'resume_allowed': True,
        'source': 'fresh',
        'profile': 'fresh',
        'config': 'fresh',
        'reasons': [],
    }


def find_latest_run(root_dir: str | Path) -> str:
    """Select the latest valid durable DB, ignoring legacy preview folders."""
    root = Path(root_dir)
    candidates: list[tuple[str, str]] = []
    if root.is_dir():
        for entry in root.iterdir():
            if not entry.is_dir() or not contracts.validate_run_id(entry.name):
                continue
            if not (entry / 'state.sqlite3').is_file():
                continue
            try:
                store = SyncRunStore(root, entry.name)
                run = store.get_run()
            except (OSError, ValueError, SyncRunError):
                continue
            if str(run.get('run_id') or '') != entry.name:
                continue
            candidates.append((str(run.get('created_at') or ''), entry.name))
    if not candidates:
        raise SyncRunError(
            ErrorCode.SYNC_RUN_NOT_FOUND,
            'no durable Sync run was found',
            safe_details={'root_dir': str(root)},
        )
    candidates.sort(reverse=True)
    latest_time = candidates[0][0]
    latest = [run_id for created_at, run_id in candidates if created_at == latest_time]
    if len(latest) != 1:
        raise SyncRunError(
            ErrorCode.SYNC_RUN_NOT_FOUND,
            'latest durable Sync run is ambiguous',
            safe_details={'candidate_count': len(latest)},
        )
    return latest[0]


def validate_derive_source(source: SyncRunStore) -> None:
    """Check source eligibility before retrieval and again when creating the child."""
    run_id = source.run_id
    violations = source.verify_integrity()
    if violations:
        raise SyncRunError(
            ErrorCode.SYNC_RUN_STORAGE_ERROR,
            'source durable run failed integrity verification',
            safe_details={'run_id': run_id, 'violations': violations[:20]},
        )
    if RunStatus(str(source.get_run()['status'])) not in contracts.RUN_TERMINAL_STATES:
        raise SyncRunError(
            ErrorCode.SYNC_RUN_STORAGE_ERROR,
            'derive requires a terminal source run',
            safe_details={'run_id': run_id},
        )


def validate_unknown_exclusion(
    run_id: str, unknown_ids: set[str] | frozenset[str], current_ids: set[str],
) -> None:
    """Apply the same scoped exclusion check to preview and execution."""
    if current_ids & unknown_ids:
        conflicting_ids = sorted(current_ids & unknown_ids)
        raise SyncRunError(
            ErrorCode.SYNC_RUN_OUTCOME_UNKNOWN,
            'exclude_unknown requires a current scoped plan that omits every unknown ID',
            safe_details={
                'run_id': run_id,
                'unknown_count': len(conflicting_ids),
                'unknown_item_ids': conflicting_ids[:20],
            },
        )


class SyncRunService:
    """GUI/CLI-neutral facade; all methods return JSON-safe snapshots.

    ``default_policy`` applies only when starting or deriving a new run.
    Resume uses the frozen policy plus any committed direct MV limits.
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        backend_factory: BackendFactory | None = None,
        derived_builder_factory: DerivedBuilderFactory | None = None,
        reservation_factory: ReservationFactory | None = None,
        freshness_reporter: FreshnessReporter | None = None,
        game_root: str | Path | None = None,
        pricing_config: Mapping[str, Any] | None = None,
        reuse_validator: ReuseValidator | None = None,
        reuse_request_matcher: ReuseRequestMatcher | None = None,
        reuse_child_builder_factory: DerivedBuilderFactory | None = None,
        run_artifact_provider: RunArtifactProvider | None = None,
        run_artifact_kinds: Sequence[str] = (),
        default_policy: ExecutorPolicy | None = None,
    ):
        self.root_dir = Path(root_dir)
        self.backend_factory = backend_factory
        self.derived_builder_factory = derived_builder_factory
        self.reservation_factory = reservation_factory
        self.freshness_reporter = freshness_reporter or default_freshness_report
        self.game_root = None if game_root is None else Path(game_root)
        self.pricing_config = dict(pricing_config or {})
        self.reuse_validator = reuse_validator or (lambda _item_id, _translation: False)
        self.reuse_request_matcher = reuse_request_matcher
        self.reuse_child_builder_factory = reuse_child_builder_factory or derived_builder_factory
        self.run_artifact_provider = run_artifact_provider
        self.run_artifact_kinds = tuple(
            str(kind).strip() for kind in run_artifact_kinds if str(kind).strip()
        )
        self.default_policy = default_policy

    def start(
        self,
        plan_build,
        *,
        policy: ExecutorPolicy | Mapping[str, Any] | None = None,
        client_token: str | None = None,
        queue_run: bool = False,
        wait_for_backoff: bool = True,
        on_run_created: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        plan, requests = _plan_build_payload(plan_build)
        if not requests:
            raise ValueError('durable Sync start has no pending translation requests')
        selected_policy = self.default_policy if policy is None else policy
        frozen_policy = (
            selected_policy if isinstance(selected_policy, ExecutorPolicy)
            else ExecutorPolicy.from_mapping(selected_policy)
        )
        self._preflight_cost_reservations(requests, frozen_policy)
        normalized_token = normalize_client_token(client_token)
        run_id = build_run_id(normalized_token)
        store, created = SyncRunStore.bootstrap(
            self.root_dir,
            run_id,
            plan=plan,
            requests=requests,
            client_token=normalized_token,
            executor_policy=frozen_policy.to_dict(),
            run_meta={
                'queue_run': queue_run,
                'profile_digest': _profile_digest(plan),
                'config_digest': str(plan.get('config_fingerprint') or ''),
                'resume_compatibility_fingerprint': _resume_fingerprint(plan),
            },
        )
        if created:
            self._ensure_run_artifacts(store)
        _notify_run_created(on_run_created, run_id)
        before = int(store.get_run()['revision'])
        snapshot = self._execute(store, wait_for_backoff=wait_for_backoff)
        snapshot['changed'] = bool(created or int(snapshot['revision']) != before)
        return snapshot

    def pause(self, run_id: str) -> dict[str, Any]:
        """Request a drain, or reconcile orphaned dispatches after lease expiry."""
        import secrets

        store = SyncRunStore(self.root_dir, run_id)
        changed = store.request_pause()
        control = store.dispatch_control()
        if control['state'] == 'pause_requested':
            owner = 'pause-' + secrets.token_hex(16)
            try:
                store.acquire_lease(owner_token=owner, drain_generation=control['generation'])
            except SyncRunError as exc:
                if exc.code is not ErrorCode.SYNC_RUN_BUSY:
                    raise
            else:
                try:
                    for attempt in store.list_active_attempts():
                        if attempt['status'] == 'dispatched':
                            store.mark_outcome_unknown(
                                attempt_id=attempt['attempt_id'], owner_token=owner,
                                reason_code='orphaned_after_lease_takeover',
                            )
                finally:
                    store.release_lease(owner_token=owner)
                if store.get_run()['status'] == RunStatus.CANCELLED.value:
                    # The competing cancel caller saw BUSY. This owner is
                    # responsible for publishing the terminal artifacts.
                    return {**self._postprocess(store), 'changed': True}
                changed = True
        snapshot = self._snapshot(store)
        snapshot['changed'] = changed
        return snapshot

    def resume(
        self,
        run_id: str,
        *,
        policy_overrides: Mapping[str, Any] | None = None,
        paused_limits: Mapping[str, int] | None = None,
        expected_generation: int | None = None,
        wait_for_backoff: bool = True,
    ) -> dict[str, Any]:
        """Resume an explicit run, optionally binding new limits to one paused generation.

        Legacy policy_overrides is still an equality assertion against T0.
        Only paused_limits can change dispatch, never provider or cost policy.
        """
        store = SyncRunStore(self.root_dir, run_id)
        control = store.dispatch_control()
        generation = None
        if control['state'] == 'paused' and store.get_run()['status'] in ('planned', 'running'):
            generation = control['generation']
        if ((paused_limits and generation is None)
                or (expected_generation is not None and generation != expected_generation)):
            raise SyncRunError(ErrorCode.SYNC_RUN_BUSY, 'expected a paused direct MV run')
        if generation is not None and store.verify_integrity():
            raise SyncRunError(ErrorCode.SYNC_RUN_STORAGE_ERROR, 'invalid paused run')
        if policy_overrides:
            stored = ExecutorPolicy.from_mapping(
                json.loads(store.get_run()['policy_json'] or '{}')
            )
            merged = stored.to_dict()
            merged.update(dict(policy_overrides))
            if ExecutorPolicy.from_mapping(merged) != stored:
                raise SyncRunError(
                    ErrorCode.SYNC_RUN_STORAGE_ERROR,
                    'resume policy overrides cannot change a frozen run',
                    safe_details={'run_id': run_id},
                )
        before = int(store.get_run()['revision'])
        run_status = RunStatus(str(store.get_run()['status']))
        if run_status in contracts.RUN_TERMINAL_STATES:
            snapshot = self._postprocess(store)
        else:
            snapshot = self._execute(store, wait_for_backoff=wait_for_backoff,
                                     resume_generation=generation, changes=paused_limits)
        snapshot['changed'] = int(snapshot['revision']) != before
        return snapshot

    def status(self, run_id: str | None = None, *, latest: bool = False) -> dict[str, Any]:
        if bool(run_id) == bool(latest):
            raise ValueError('status requires exactly one of run_id or latest=True')
        selected = find_latest_run(self.root_dir) if latest else str(run_id)
        store = SyncRunStore(self.root_dir, selected)
        snapshot = self._snapshot(store)
        snapshot['changed'] = False
        return snapshot

    def cancel(self, run_id: str, *, reason: str = 'user') -> dict[str, Any]:
        store = SyncRunStore(self.root_dir, run_id)
        changed = store.cancel_intent(reason=reason)
        try:
            run_status = RunStatus(str(store.get_run()['status']))
            if run_status is RunStatus.CANCEL_REQUESTED:
                snapshot = self._execute(store, wait_for_backoff=False)
            else:
                snapshot = self._postprocess(store)
        except SyncRunError as exc:
            if exc.code is not ErrorCode.SYNC_RUN_BUSY:
                raise
            snapshot = self._snapshot(store)
        snapshot['changed'] = changed
        return snapshot

    def derive(
        self,
        run_id: str,
        current_plan_build,
        *,
        policy: ExecutorPolicy | Mapping[str, Any] | None = None,
        reuse_policy: Mapping[str, Any] | None = None,
        reuse_plan: Any | None = None,
        retry_unknown: bool = False,
        ack_duplicate_billing_risk: bool = False,
        exclude_unknown: bool = False,
        wait_for_backoff: bool = True,
        on_run_created: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Create and execute a new run without mutating ``run_id``.

        Normally the complete immutable root request must match. An adapter
        may recognize equivalent roots, but winners must still be authoritative
        and pass the current adapter validator.
        """
        if retry_unknown and exclude_unknown:
            raise ValueError('retry_unknown and exclude_unknown are mutually exclusive')
        if retry_unknown and not ack_duplicate_billing_risk:
            raise ValueError(
                'retry_unknown requires ack_duplicate_billing_risk=True'
            )
        if ack_duplicate_billing_risk and not retry_unknown:
            raise ValueError(
                'ack_duplicate_billing_risk is only valid with retry_unknown'
            )
        source = SyncRunStore(self.root_dir, run_id)
        validate_derive_source(source)
        plan, requests = _plan_build_payload(current_plan_build)
        if not requests:
            raise ValueError('durable Sync derive has no pending translation requests')
        unknown_ids = self._unknown_item_ids(source)
        current_ids = {
            str(item_id)
            for request in requests
            for item_id in request.get('expected_ids') or []
        }
        if unknown_ids and not retry_unknown and not exclude_unknown:
            raise SyncRunError(
                ErrorCode.SYNC_RUN_OUTCOME_UNKNOWN,
                'source run contains outcome-unknown items',
                safe_details={
                    'run_id': run_id,
                    'unknown_count': len(unknown_ids),
                },
            )
        if exclude_unknown:
            validate_unknown_exclusion(run_id, unknown_ids, current_ids)

        selected_policy = self.default_policy if policy is None else policy
        frozen_policy = (
            selected_policy if isinstance(selected_policy, ExecutorPolicy)
            else ExecutorPolicy.from_mapping(selected_policy)
        )
        self._preflight_cost_reservations(requests, frozen_policy)
        derived_run_id = build_run_id()
        derivation = {
            'source_run_id': run_id,
            'reuse_policy': dict(reuse_policy or {}),
            'retry_unknown': bool(retry_unknown),
            'duplicate_billing_risk_acknowledged': bool(
                ack_duplicate_billing_risk
            ),
            'excluded_unknown_ids': (
                sorted(unknown_ids) if exclude_unknown else []
            ),
        }
        if reuse_plan is not None and hasattr(reuse_plan, 'to_snapshot_summary'):
            derivation['reuse_report'] = reuse_plan.to_snapshot_summary()
        target, _created = SyncRunStore.bootstrap(
            self.root_dir,
            derived_run_id,
            plan=plan,
            requests=requests,
            executor_policy=frozen_policy.to_dict(),
            run_meta={
                'profile_digest': _profile_digest(plan),
                'config_digest': str(plan.get('config_fingerprint') or ''),
                'resume_compatibility_fingerprint': _resume_fingerprint(plan),
                'derived_from_run_id': run_id,
                'derivation': derivation,
            },
        )
        self._ensure_run_artifacts(target)
        self._seed_reusable_results(
            source,
            target,
            requests=requests,
            retry_unknown_ids=unknown_ids if retry_unknown else set(),
            policy=frozen_policy,
            reuse_plan=reuse_plan,
        )
        _notify_run_created(on_run_created, derived_run_id)
        snapshot = self._execute(target, wait_for_backoff=wait_for_backoff)
        if reuse_plan is not None and hasattr(reuse_plan, 'to_snapshot_summary'):
            snapshot['derive_reuse'] = reuse_plan.to_snapshot_summary()
        snapshot['changed'] = True
        return snapshot

    @staticmethod
    def _unknown_item_ids(store: SyncRunStore) -> set[str]:
        unknown: set[str] = set()
        with store._conn() as conn:
            rows = conn.execute(
                'SELECT expected_ids_json FROM requests WHERE run_id = ? AND status = ?',
                (store.run_id, contracts.RequestStatus.OUTCOME_UNKNOWN.value),
            ).fetchall()
            for row in rows:
                unknown.update(json.loads(row['expected_ids_json'] or '[]'))
        return unknown

    def _seed_reusable_results(
        self,
        source: SyncRunStore,
        target: SyncRunStore,
        *,
        requests: Sequence[Mapping[str, Any]],
        retry_unknown_ids: set[str],
        policy: ExecutorPolicy,
        reuse_plan: Any | None = None,
    ) -> None:
        if self.reuse_child_builder_factory is None:
            return
        owner = f'derive-seed-{target.run_id[-16:]}'
        target.acquire_lease(owner_token=owner)
        try:
            child_builder = self.reuse_child_builder_factory(target)
            with source._conn() as conn:
                source_roots = {
                    str(row['request_id']): row
                    for row in conn.execute(
                        'SELECT * FROM requests WHERE run_id = ? '
                        'AND parent_request_id IS NULL',
                        (source.run_id,),
                    ).fetchall()
                }
                for current in requests:
                    request_id = str(current['request_id'])
                    expected_ids = list(current.get('expected_ids') or [])
                    allowed_item_ids: set[str] | None = None
                    if reuse_plan is not None:
                        decision = reuse_plan.decision_for_request(request_id, expected_ids)
                        if (
                            decision is None
                            or not decision.translation_reusable
                            or not decision.source_root_request_id
                        ):
                            continue
                        source_root_id = str(decision.source_root_request_id)
                        source_root = source_roots.get(source_root_id)
                        if source_root is None:
                            continue
                        allowed_item_ids = set(decision.reusable_item_ids)
                    else:
                        source_root_id = request_id
                        source_root = source_roots.get(source_root_id)
                        if source_root is None:
                            continue
                        saved_payload = str(source_root['payload_json'])
                        if saved_payload != canonical_json(dict(current)):
                            if self.reuse_request_matcher is None or not self.reuse_request_matcher(
                                json.loads(saved_payload), current,
                            ):
                                continue
                    from execution.sync_derive_reuse import load_winner_rows, verify_winner_translation_payload

                    winners = load_winner_rows(conn, source.run_id, root_request_id=source_root_id)
                    reusable = {}
                    for winner in winners:
                        item_id = str(winner['item_id'])
                        if item_id not in expected_ids or item_id in retry_unknown_ids:
                            continue
                        if allowed_item_ids is not None and item_id not in allowed_item_ids:
                            continue
                        attempt_id = winner['winner_attempt_id']
                        valid, translation, recorded_digest, _invalid_reason = (
                            verify_winner_translation_payload(winner)
                        )
                        if not valid:
                            continue
                        if not self.reuse_validator(item_id, translation):
                            continue
                        raw_diag = winner['validation_diagnostics_json'] or '{}'
                        try:
                            diagnostics = json.loads(raw_diag)
                            if not isinstance(diagnostics, dict):
                                diagnostics = {}
                        except (TypeError, ValueError, json.JSONDecodeError):
                            diagnostics = {}
                        prev_prov = diagnostics.get('reuse_provenance')
                        if isinstance(prev_prov, Mapping) and prev_prov.get('origin_run_id'):
                            provenance = {
                                'origin_run_id': str(prev_prov.get('origin_run_id') or ''),
                                'origin_attempt_id': str(prev_prov.get('origin_attempt_id') or ''),
                                'origin_request_id': str(prev_prov.get('origin_request_id') or ''),
                                'source_run_id': source.run_id,
                                'source_root_request_id': source_root_id,
                                'derivation_depth': int(prev_prov.get('derivation_depth') or 0) + 1,
                            }
                        else:
                            provenance = {
                                'origin_run_id': (
                                    source.run_id
                                    if attempt_id
                                    else str(winner['reused_from_run_id'] or source.run_id)
                                ),
                                'origin_attempt_id': str(
                                    attempt_id or winner['reused_from_attempt_id'] or ''
                                ),
                                'origin_request_id': str(winner['winner_request_id'] or source_root_id),
                                'source_run_id': source.run_id,
                                'source_root_request_id': source_root_id,
                                'derivation_depth': 1,
                            }
                        diagnostics['reuse_provenance'] = provenance
                        reusable[item_id] = {
                            'translation': translation,
                            'translation_digest': recorded_digest,
                            'validation_diagnostics': diagnostics,
                            'source_attempt_id': (
                                attempt_id or winner['reused_from_attempt_id'] or ''
                            ),
                        }
                    if not reusable:
                        continue
                    missing = [item_id for item_id in expected_ids if item_id not in reusable]
                    children = []
                    if missing:
                        reason = target.lineage_budget_reason(
                            request_id=request_id,
                            child_count=1,
                            policy=policy.to_dict(),
                        )
                        if reason:
                            target.stop_run_dispatch(
                                owner_token=owner,
                                reason_code=reason,
                            )
                            raise SyncRunError(
                                ErrorCode.SYNC_RUN_BUDGET_EXHAUSTED,
                                'derived run cannot preserve reusable results within '
                                'the frozen lineage budget',
                                safe_details={
                                    'run_id': target.run_id,
                                    'source_run_id': source.run_id,
                                    'request_id': request_id,
                                    'reason_code': reason,
                                },
                            )
                        children = [
                            child_builder(
                                current,
                                missing,
                                missing_lineage_suffix(missing),
                                contracts.LineageKind.MISSING_IDS,
                            )
                        ]
                    target.seed_reused_results(
                        request_id=request_id,
                        owner_token=owner,
                        source_run_id=source.run_id,
                        reused_items=reusable,
                        derived_requests=children,
                    )
        finally:
            target.release_lease(owner_token=owner)

    def _preflight_cost_reservations(
        self,
        requests: Sequence[Mapping[str, Any]],
        policy: ExecutorPolicy,
    ) -> None:
        if policy.max_estimated_cost is None:
            return
        if self.reservation_factory is None:
            raise SyncRunError(
                ErrorCode.SYNC_RUN_BUDGET_EXHAUSTED,
                'a hard cost cap requires trustworthy per-request pricing',
                safe_details={'reason_code': contracts.REASON_RUN_BUDGET_EXHAUSTED_COST},
            )
        # The real reservation callable is store-bound and cannot exist before
        # T0.  A factory may expose a pure ``preflight`` method for this phase.
        preflight = getattr(self.reservation_factory, 'preflight', None)
        if not callable(preflight):
            raise SyncRunError(
                ErrorCode.SYNC_RUN_BUDGET_EXHAUSTED,
                'cost reservation provider does not support preflight pricing',
                safe_details={'reason_code': contracts.REASON_RUN_BUDGET_EXHAUSTED_COST},
            )
        estimates = [dict(preflight(request) or {}) for request in requests]
        if any(
            SyncRunStore._numeric_cost(
                reservation, 'estimated_cost', 'cost_upper_bound', 'cost'
            ) is None
            for reservation in estimates
        ):
            raise SyncRunError(
                ErrorCode.SYNC_RUN_BUDGET_EXHAUSTED,
                'cost preflight returned an unknown estimate',
                safe_details={'reason_code': contracts.REASON_RUN_BUDGET_EXHAUSTED_COST},
            )

    def _execute(self, store: SyncRunStore, *, wait_for_backoff: bool,
                 resume_generation=None, changes=None) -> dict[str, Any]:
        if RunStatus(str(store.get_run()['status'])) in contracts.RUN_TERMINAL_STATES:
            return self._postprocess(store)
        if self.backend_factory is None or self.derived_builder_factory is None:
            raise SyncRunError(
                ErrorCode.SYNC_RUN_STORAGE_ERROR,
                'durable Sync execution dependencies are not configured',
                safe_details={'run_id': store.run_id},
            )
        report = dict(self.freshness_reporter(store) or {})
        if not bool(report.get('resume_allowed', False)):
            raise SyncRunError(
                ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH,
                'durable Sync freshness check refused model dispatch',
                safe_details={
                    'run_id': store.run_id,
                    'reasons': list(report.get('reasons') or []),
                },
            )
        self._ensure_run_artifacts(store)
        reservation = (
            self.reservation_factory(store)
            if self.reservation_factory is not None
            else None
        )
        plan = store.get_plan()['plan']
        profile = dict(plan.get('model_profile_snapshot') or {})
        executor = DurableSyncExecutor(
            store,
            self.backend_factory(store),
            resume_generation=resume_generation, changes=changes,
            derived_request_builder=self.derived_builder_factory(store),
            reservation_provider=reservation,
            freshness_check=lambda _store: bool(
                self.freshness_reporter(_store).get('resume_allowed', False)
            ),
            provider=str(profile.get('provider') or ''),
            model=str(profile.get('model') or profile.get('model_name') or ''),
            profile_digest=_profile_digest(plan),
        )
        executor.run(wait_for_backoff=wait_for_backoff)
        return self._postprocess(store)

    def _ensure_run_artifacts(self, store: SyncRunStore) -> None:
        if self.run_artifact_provider is None:
            return
        if self.run_artifact_kinds:
            existing = [
                store.get_artifact(kind=kind) for kind in self.run_artifact_kinds
            ]
            if all(row is not None for row in existing):
                for kind, row in zip(self.run_artifact_kinds, existing):
                    path = store.resolve_artifact_path(str(row['relative_path']))
                    if (
                        not path.is_file()
                        or file_sha256(path) != str(row['sha256'])
                    ):
                        raise SyncRunError(
                            ErrorCode.SYNC_RUN_STORAGE_ERROR,
                            'frozen run artifact failed integrity validation',
                            safe_details={'run_id': store.run_id, 'kind': kind},
                        )
                return
        for artifact in self.run_artifact_provider(store) or ():
            kind = str(artifact.get('kind') or '').strip()
            if not kind:
                raise SyncRunError(
                    ErrorCode.SYNC_RUN_STORAGE_ERROR,
                    'run artifact provider returned an invalid artifact',
                    safe_details={'run_id': store.run_id},
                )
            existing = store.get_artifact(kind=kind)
            if existing is not None:
                path = store.resolve_artifact_path(str(existing['relative_path']))
                if (
                    not path.is_file()
                    or file_sha256(path) != str(existing['sha256'])
                ):
                    raise SyncRunError(
                        ErrorCode.SYNC_RUN_STORAGE_ERROR,
                        'frozen run artifact failed integrity validation',
                        safe_details={'run_id': store.run_id, 'kind': kind},
                    )
                continue
            relative_path = str(artifact.get('relative_path') or '').strip()
            content = artifact.get('content')
            if not relative_path or not isinstance(content, str):
                raise SyncRunError(
                    ErrorCode.SYNC_RUN_STORAGE_ERROR,
                    'run artifact provider returned an invalid artifact',
                    safe_details={'run_id': store.run_id},
                )
            path = store.resolve_artifact_path(relative_path)
            atomic_write_text(path, content, newline='\n')
            store.put_artifact(
                kind=kind,
                relative_path=relative_path,
                sha256_digest=file_sha256(path),
                schema_version=int(artifact.get('schema_version') or 1),
            )

    def _postprocess(self, store: SyncRunStore) -> dict[str, Any]:
        status = RunStatus(str(store.get_run()['status']))
        if status in contracts.RUN_TERMINAL_STATES:
            export_run_artifacts(store)
        if self.game_root is not None:
            deliver_usage_outbox(
                store,
                game_root=self.game_root,
                pricing_config=self.pricing_config,
            )
        return self._snapshot(store)

    def _snapshot(self, store: SyncRunStore) -> dict[str, Any]:
        snapshot = store.build_snapshot()
        try:
            policy_payload = json.loads(store.get_run()['policy_json'] or '{}')
            policy_payload.update(snapshot['dispatch_control']['limits'])
            frozen_policy = ExecutorPolicy.from_mapping(policy_payload)
            from execution.sync_retry_policy import (
                DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
                DEFAULT_MAX_ELAPSED_SECONDS,
                DEFAULT_MAX_IN_FLIGHT,
                DEFAULT_MAX_TOTAL_ATTEMPTS_PER_RUN,
            )
            snapshot['policy'] = {
                'max_total_attempts_per_run': frozen_policy.max_total_attempts_per_run,
                'max_elapsed_seconds': (
                    int(frozen_policy.max_elapsed_seconds)
                    if float(frozen_policy.max_elapsed_seconds).is_integer()
                    else frozen_policy.max_elapsed_seconds
                ),
                'attempt_timeout_seconds': (
                    int(frozen_policy.attempt_timeout_seconds)
                    if float(frozen_policy.attempt_timeout_seconds).is_integer()
                    else frozen_policy.attempt_timeout_seconds
                ),
                'max_in_flight': frozen_policy.max_in_flight,
                'max_estimated_cost': frozen_policy.max_estimated_cost,
                'max_actual_cost': frozen_policy.max_actual_cost,
                'defaults': {
                    'max_total_attempts_per_run': DEFAULT_MAX_TOTAL_ATTEMPTS_PER_RUN,
                    'max_elapsed_seconds': int(DEFAULT_MAX_ELAPSED_SECONDS),
                    'attempt_timeout_seconds': int(DEFAULT_ATTEMPT_TIMEOUT_SECONDS),
                    'max_in_flight': DEFAULT_MAX_IN_FLIGHT,
                },
            }
        except (KeyError, TypeError, ValueError):
            pass
        budget_stop_reason = ''
        cost_stopped = False
        for event in store.list_events():
            raw_details = event.get('safe_details_json') or ''
            if not raw_details:
                continue
            try:
                details = json.loads(raw_details)
            except (TypeError, ValueError, json.JSONDecodeError):
                details = {}
            reason_code = str(details.get('reason_code') or '') if isinstance(details, Mapping) else ''
            if reason_code in {
                contracts.REASON_RUN_POLICY_ATTEMPTS,
                contracts.REASON_RUN_BUDGET_EXHAUSTED_TIME,
                contracts.REASON_RUN_BUDGET_EXHAUSTED_COST,
            }:
                budget_stop_reason = reason_code
                if reason_code == contracts.REASON_RUN_BUDGET_EXHAUSTED_COST:
                    cost_stopped = True
            elif contracts.REASON_RUN_BUDGET_EXHAUSTED_COST in raw_details:
                cost_stopped = True
                if not budget_stop_reason:
                    budget_stop_reason = contracts.REASON_RUN_BUDGET_EXHAUSTED_COST
        if budget_stop_reason:
            snapshot['budget_stop_reason'] = budget_stop_reason
        if snapshot["run_status"] == RunStatus.COMPLETED_WITH_ERRORS.value and cost_stopped:
            snapshot["queue_cost_stop"] = True
        snapshot['freshness'] = dict(self.freshness_reporter(store) or {})
        snapshot['artifacts'] = {
            'run_dir': str(store.run_dir),
            'state_db': str(store.db_path),
            **{
                row['kind']: str(store.run_dir / row['relative_path'])
                for row in self._artifact_rows(store)
            },
        }
        return snapshot

    @staticmethod
    def _artifact_rows(store: SyncRunStore) -> list[dict[str, Any]]:
        with store._conn() as conn:
            rows = conn.execute(
                'SELECT * FROM artifacts WHERE run_id = ? ORDER BY kind',
                (store.run_id,),
            ).fetchall()
            return [dict(row) for row in rows]


_BACKEND_CATEGORY_MAP = {
    'authentication': ErrorCategory.AUTHENTICATION,
    'rate_limit': ErrorCategory.RATE_LIMIT,
    'service_unavailable': ErrorCategory.PROVIDER_SERVER,
    'timeout': ErrorCategory.TIMEOUT,
    'invalid_response': ErrorCategory.INVALID_STRUCTURED_RESPONSE,
    'unsupported_capability': ErrorCategory.UNSUPPORTED_CAPABILITY,
    'missing_dependency': ErrorCategory.MISSING_DEPENDENCY,
    'provider_error': ErrorCategory.UNKNOWN_PROVIDER,
}


def _transport_outcome_unknown(exc, category):
    """Distinguish a lost response from an explicit provider server error."""
    if category == 'timeout':
        return True
    metadata = getattr(exc, 'request_metadata', None)
    if isinstance(metadata, Mapping) and metadata.get('reason') == 'transport_error':
        return True
    # LiteLLM wraps transport failures in a sanitized backend error. Inspect
    # the visible exception chain without treating a plain 503
    # (or a TLS certificate check failure) as a lost response.
    cause = exc
    seen = set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, SSLEOFError):
            return True
        if category == 'service_unavailable' and (
            isinstance(cause, (ConnectionError, HTTPException))
            or type(cause).__name__ in {'APIConnectionError', 'ConnectError', 'ReadError', 'RemoteProtocolError'}
            or 'UNEXPECTED_EOF_WHILE_READING' in str(cause).upper()
        ):
            return True
        if cause.__cause__ is not None or cause.__suppress_context__:
            cause = cause.__cause__
        else:
            cause = cause.__context__
    return False


class ProductionSyncBackendAdapter:
    """Convert the shipped one-call Sync backend into executor receipts.

    ``generate_once`` must perform exactly one Provider call.  #347 owns every
    retry outside this adapter.
    """

    def __init__(
        self,
        generate_once: Callable[[Mapping[str, Any], float], Mapping[str, Any]],
        item_resolver: Callable[[Mapping[str, Any], Sequence[str]], Sequence[Mapping]],
        *,
        translation_validator: Callable[[Mapping, str], tuple[bool, str]] | None = None,
    ):
        self.generate_once = generate_once
        self.item_resolver = item_resolver
        self.translation_validator = translation_validator

    def send(self, request, *, attempt, timeout_seconds):
        from providers import sync_model_backend
        from quality_review import translation_core

        result = None
        try:
            result = dict(self.generate_once(request, timeout_seconds) or {})
            parsed = result.get('parsed')
            if parsed is None:
                text = str(result.get('response_text') or '')
                finish = finish_reason(result.get('response_payload'), result.get('finish_reason'))
                parsed, failure = decode_response(text, finish)
                if failure:
                    # Only the safe projection belongs in exported failed attempts.
                    raise ProviderFailure(
                        ErrorCategory.INVALID_STRUCTURED_RESPONSE,
                        'response.' + failure['kind'],
                        response_payload={'finish_reason': finish},
                        contract_diagnostics=failure,
                        usage_metadata=receipt_usage(result),
                        prevent_retry=True,
                    )
            expected_ids = list(request.get('expected_ids') or [])
            target_items = list(self.item_resolver(request, expected_ids))
            actual_ids = [str(item.get('id') or '') for item in target_items]
            if actual_ids != expected_ids:
                raise ValueError('production item resolver changed request identity')
            report = translation_core.validate_model_response(
                parsed,
                mode=translation_core.MODE_TRANSLATION,
                expected_units=target_items,
                allow_legacy=True,
            )
            from quality_review import structure_protection
            report = structure_protection.validate_report(report, request, target_items)
            accepted = {}
            for item in report.items:
                item_id = str(item.get('id') or '')
                translation = str(item.get('translation') or '')
                if not translation.strip():
                    continue
                source = next(target for target in target_items if str(target.get('id')) == item_id)
                if self.translation_validator is not None:
                    valid, _reason = self.translation_validator(source, translation)
                    if not valid:
                        continue
                accepted[item_id] = {'translation': translation}
            if not accepted:
                reason = (
                    report.issues[0].reason_code
                    if report.issues
                    else 'response.zero_valid_items'
                )
                raise ProviderFailure(
                    ErrorCategory.INVALID_STRUCTURED_RESPONSE,
                    reason,
                    response_payload=result.get('response_payload') or {},
                    normalized_payload=report.to_envelope(),
                    contract_diagnostics=report.to_diagnostics(),
                    usage_metadata=result.get('usage_metadata') or {},
                )
            return ProviderOutcome(
                accepted_items=accepted,
                response_payload=result.get('response_payload') or {},
                normalized_payload=report.to_envelope(),
                contract_diagnostics=report.to_diagnostics(),
                usage_metadata=result.get('usage_metadata') or {},
            )
        except ProviderFailure:
            raise
        except Exception as exc:
            category = sync_model_backend.sync_error_category(exc)
            if result is None and _transport_outcome_unknown(exc, category):
                raise ProviderFailure(
                    ErrorCategory.TIMEOUT if category == 'timeout' else ErrorCategory.TRANSPORT,
                    'provider.transport_unknown',
                    outcome_unknown=True,
                ) from exc
            raise ProviderFailure(
                _BACKEND_CATEGORY_MAP.get(category, ErrorCategory.UNKNOWN_PROVIDER),
                f'provider.{category}',
                safe_details={'exception_type': type(exc).__name__},
                retry_after_seconds=getattr(exc, 'retry_after_seconds', None),
            ) from exc

    def cancel(self, *, attempt):
        return False


def build_production_generate_once(routing_plan, route, *, request_runtime=None):
    """Bind the shared provider request to one call per durable attempt."""
    from execution import sync_request

    if request_runtime is None:
        request_runtime = sync_request.runtime_dependencies()

    def generate_once(request: Mapping[str, Any], timeout_seconds: float):
        return sync_request.run_sync_request(
            {
                'contents': request.get('user_prompt') or '',
                'system_instruction': request.get('system_instruction') or '',
                'generation_config': {
                    **dict(request.get('generation_config') or {}),
                    'response_mime_type': 'application/json',
                    'response_json_schema': dict(request.get('response_schema') or {}),
                },
            },
            route,
            plan=routing_plan,
            runtime=request_runtime,
            # A durable attempt must correspond to exactly one Provider
            # invocation. Hidden same-attempt key rotation would make crash
            # recovery and outcome_unknown billing semantics unauditable.
            retry_attempts=1,
            allow_credential_rotation=False,
            timeout_seconds=timeout_seconds,
        )

    return generate_once


def build_production_backend_adapter(
    routing_plan,
    route,
    item_resolver: Callable[[Mapping[str, Any], Sequence[str]], Sequence[Mapping]],
    *,
    request_runtime=None,
    translation_validator: Callable[[Mapping, str], tuple[bool, str]] | None = None,
) -> ProductionSyncBackendAdapter:
    """Bind one-call production execution and the shared response validator."""
    return ProductionSyncBackendAdapter(
        build_production_generate_once(routing_plan, route, request_runtime=request_runtime),
        item_resolver,
        translation_validator=translation_validator,
    )


def build_production_sync_run_service(
    root_dir: str | Path,
    execution_context,
    *,
    request_runtime=None,
    game_root: str | Path | None = None,
    pricing_config: Mapping[str, Any] | None = None,
    reservation_factory: ReservationFactory | None = None,
    max_in_flight: int | None = None,
    default_policy: ExecutorPolicy | None = None,
) -> SyncRunService:
    """Bind a current-project runtime context to the pure service facade.

    Start and derive supply a current plan. Ren'Py resume supplies a context
    already reconciled locally against the frozen plan and root requests.
    Derived rows are checked by :class:`SyncRunStore` as descendants.
    """
    from execution import sync_request

    if request_runtime is None:
        request_runtime = sync_request.runtime_dependencies()
    current_plan, current_requests = _plan_build_payload(
        execution_context.plan_build
    )
    current_request_payloads = {
        str(request.get('request_id') or ''): canonical_json(request)
        for request in current_requests
    }

    def freshness_reporter(store: SyncRunStore) -> dict[str, Any]:
        stored_plan = store.get_plan()['plan']
        source_fresh = canonical_json(
            stored_plan.get('source_identity') or {}
        ) == canonical_json(current_plan.get('source_identity') or {})
        profile_fresh = canonical_json(
            stored_plan.get('model_profile_snapshot') or {}
        ) == canonical_json(current_plan.get('model_profile_snapshot') or {})
        config_fresh = str(stored_plan.get('config_fingerprint') or '') == str(
            current_plan.get('config_fingerprint') or ''
        )
        plan_fresh = str(stored_plan.get('plan_fingerprint') or '') == str(
            current_plan.get('plan_fingerprint') or ''
        )
        stored_roots = {
            str(row['request_id']): str(row['payload_json'])
            for row in store.list_requests()
            if row.get('parent_request_id') is None
        }
        requests_fresh = stored_roots == current_request_payloads
        reasons = []
        if not source_fresh:
            reasons.append('source_snapshot_changed')
        if not profile_fresh:
            reasons.append('model_profile_changed')
        if not config_fresh:
            reasons.append('sync_config_changed')
        if not plan_fresh:
            reasons.append('translation_plan_changed')
        if not requests_fresh:
            reasons.append('root_requests_changed')
        material_checker = getattr(execution_context, 'material_freshness', None)
        material_reasons = list(material_checker() or []) if callable(material_checker) else []
        reasons.extend(material_reasons)
        if material_reasons:
            source_fresh = False
        return {
            'resume_allowed': not reasons,
            'source': 'fresh' if source_fresh else 'stale',
            'profile': 'fresh' if profile_fresh else 'stale',
            'config': 'fresh' if config_fresh else 'stale',
            'reasons': reasons,
        }

    def backend_factory(_store: SyncRunStore):
        return build_production_backend_adapter(
            execution_context.routing_plan,
            execution_context.route,
            execution_context.item_resolver,
            translation_validator=execution_context.validate_translation,
            request_runtime=request_runtime,
        )

    def derived_builder_factory(_store: SyncRunStore):
        from execution.durable_sync_executor import TranslationPlanDerivedRequestBuilder

        return TranslationPlanDerivedRequestBuilder(
            execution_context.item_resolver,
            context_resolver=execution_context.context_resolver,
        )

    def run_artifact_provider(store: SyncRunStore):
        payload = execution_context.durable_targets_payload(run_id=store.run_id)
        artifacts = [{
            'kind': 'targets_json',
            'relative_path': 'targets.json',
            'content': canonical_json(payload) + '\n',
            'schema_version': 1,
        }]
        compat_fn = getattr(execution_context, 'derive_compatibility_payload', None)
        if callable(compat_fn):
            from execution.sync_derive_reuse import (
                DERIVE_COMPATIBILITY_ARTIFACT_KIND,
                DERIVE_COMPATIBILITY_FILENAME,
                DERIVE_COMPATIBILITY_SCHEMA_VERSION,
            )

            compat_payload = compat_fn()
            if isinstance(compat_payload, Mapping):
                artifacts.append({
                    'kind': DERIVE_COMPATIBILITY_ARTIFACT_KIND,
                    'relative_path': DERIVE_COMPATIBILITY_FILENAME,
                    'content': canonical_json(dict(compat_payload)) + '\n',
                    'schema_version': int(
                        compat_payload.get('schema_version') or DERIVE_COMPATIBILITY_SCHEMA_VERSION
                    ),
                })
        return artifacts

    if default_policy is not None:
        from dataclasses import replace as _replace
        resolved_default_policy = default_policy
        if max_in_flight is not None:
            from execution.sync_concurrency import validate_concurrency_limit

            resolved_default_policy = _replace(
                resolved_default_policy,
                max_in_flight=validate_concurrency_limit(
                    max_in_flight,
                    field_name='max_in_flight',
                ),
            )
    else:
        default_policy_payload: dict[str, Any] = {
            'attempt_timeout_seconds': request_runtime.timeout_seconds,
        }
        if max_in_flight is not None:
            from execution.sync_concurrency import validate_concurrency_limit

            default_policy_payload['max_in_flight'] = validate_concurrency_limit(
                max_in_flight,
                field_name='max_in_flight',
            )
        resolved_default_policy = ExecutorPolicy.from_mapping(default_policy_payload)
    return SyncRunService(
        root_dir,
        backend_factory=backend_factory,
        derived_builder_factory=derived_builder_factory,
        reservation_factory=reservation_factory,
        freshness_reporter=freshness_reporter,
        game_root=game_root,
        pricing_config=pricing_config,
        reuse_validator=execution_context.validate_reused_translation,
        run_artifact_provider=run_artifact_provider,
        run_artifact_kinds=('targets_json',),
        default_policy=resolved_default_policy,
    )
