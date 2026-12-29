# -*- coding: utf-8 -*-
"""Unit and integration tests for shared durable Sync run budget evaluation (#745).

Covers:
- 520-group MV direct launch blocking before paid retrieval and body dispatch
- Explicit segmented execution preserving frozen caps and check -> apply gate
- Exact-fit attempt cap (warning without blocking)
- Historical latency collection and concurrency-aware duration estimation
- Standalone wall-time exhaustion and derive recovery after raising config cap
- Split retry (--L / --R) consuming retry headroom cleanly
- Partial and complete reuse during sync-derive and preflight --derive-from
- Queue shared budget auto-sizing without expanding user-configured caps
- MV freshness digest invariance when budget keys change
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from execution import sync_run_budget as srb
from execution.durable_sync_executor import ProviderFailure, ProviderOutcome
from execution.queue_execution import size_queue_policy
from execution.sync_concurrency import strip_mv_concurrency_for_digest
from execution.sync_retry_policy import ExecutorPolicy, format_utc
from execution.sync_run_contracts import (
    ErrorCategory,
    REASON_RUN_BUDGET_EXHAUSTED_TIME,
    REASON_RUN_POLICY_ATTEMPTS,
    RunStatus,
    build_run_id,
)
from execution.sync_run_service import SyncRunService
from execution.sync_run_store import SyncRunStore
from foundation import cli_contract
from tests.execution.test_sync_run_store import make_plan, make_request


def _make_requests(
    count: int,
    *,
    items_per_request: int = 2,
    plan_id: str = 'plan-1111111111111111',
) -> list[dict]:
    requests = []
    for idx in range(count):
        req_id = f'req-{idx + 1:04d}'
        item_ids = [f'{req_id}-item-{k + 1}' for k in range(items_per_request)]
        req = make_request(request_id=req_id, expected_ids=item_ids)
        req['plan_id'] = plan_id
        requests.append(req)
    return requests


def _seed_historical_run(
    root: Path,
    *,
    run_id: str,
    model: str,
    provider: str = 'fake',
    latencies_seconds: list[float],
) -> SyncRunStore:
    plan_id = f'plan-{run_id}'
    requests = _make_requests(len(latencies_seconds), items_per_request=1, plan_id=plan_id)
    plan = make_plan(plan_id=plan_id)
    plan['model_profile_snapshot'] = {'model': model, 'provider': provider}
    store, _ = SyncRunStore.bootstrap(root, run_id, plan=plan, requests=requests)
    base = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    store.acquire_lease(owner_token='seed-owner')
    for idx, dt in enumerate(latencies_seconds):
        req = requests[idx]
        attempt_id = store.prepare_attempt(
            request_id=req['request_id'],
            owner_token='seed-owner',
            provider=provider,
            model=model,
        )
        store.dispatch_attempt(attempt_id=attempt_id, owner_token='seed-owner')
        store.record_success(
            attempt_id=attempt_id,
            owner_token='seed-owner',
            accepted_items={req['expected_ids'][0]: {'translation': '译文'}},
        )
        t0 = base + timedelta(seconds=idx * 100)
        t1 = t0 + timedelta(seconds=dt)
        with store._conn() as conn:
            conn.execute(
                'UPDATE attempts SET dispatch_time = ?, finish_time = ? WHERE attempt_id = ?',
                (format_utc(t0), format_utc(t1), attempt_id),
            )
    store.release_lease(owner_token='seed-owner')
    return store


class _FakeDerivedBuilder:
    def __call__(self, parent_payload, target_ids, suffix, lineage_kind):
        child = dict(parent_payload)
        child['request_id'] = str(parent_payload['request_id']) + suffix
        child['expected_ids'] = list(target_ids)
        child['transport_metadata'] = {
            **dict(parent_payload.get('transport_metadata') or {}),
            'retry_parent_request_id': parent_payload['request_id'],
            'retry_parent_chunk_id': parent_payload.get('chunk_id', 'chunk-1'),
            'retry_lineage_kind': lineage_kind.value,
            'retry_item_ids': list(target_ids),
        }
        return child


class _ScriptedBackend:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict] = []

    def send(self, request, *, attempt, timeout_seconds):
        self.calls.append({'request': dict(request), 'timeout_seconds': timeout_seconds})
        return self.handler(request, len(self.calls))

    def cancel(self, *, attempt):
        return False


class SyncRunBudgetPolicyTests(unittest.TestCase):
    def test_precedence_and_provenance_for_mv_renpy_and_sugarcube(self):
        default_mv = srb.resolve_sync_run_policy({}, engine='rpgmaker_mv')
        self.assertEqual(default_mv.policy.max_total_attempts_per_run, 100)
        self.assertEqual(default_mv.policy.max_elapsed_seconds, 3600.0)
        self.assertEqual(default_mv.policy.attempt_timeout_seconds, 120.0)
        self.assertEqual(default_mv.policy.max_in_flight, 1)
        self.assertEqual(default_mv.fields['max_total_attempts_per_run'].source, 'default')
        self.assertEqual(default_mv.fields['max_elapsed_seconds'].source, 'default')
        self.assertEqual(default_mv.fields['attempt_timeout_seconds'].source, 'default')
        self.assertFalse(default_mv.fields['max_total_attempts_per_run'].user_configured)

        sync_cfg = srb.resolve_sync_run_policy(
            {
                'sync': {
                    'max_total_attempts_per_run': 600,
                    'max_elapsed_seconds': 7200,
                    'timeout_seconds': 90,
                },
                'rpgmaker_mv': {'max_in_flight': 4},
            },
            engine='rpgmaker_mv',
        )
        self.assertEqual(sync_cfg.policy.max_total_attempts_per_run, 600)
        self.assertEqual(sync_cfg.fields['max_total_attempts_per_run'].source, 'config:sync.max_total_attempts_per_run')
        self.assertEqual(sync_cfg.policy.max_elapsed_seconds, 7200.0)
        self.assertEqual(sync_cfg.policy.attempt_timeout_seconds, 90.0)
        self.assertEqual(sync_cfg.fields['attempt_timeout_seconds'].source, 'config:sync.timeout_seconds')
        self.assertEqual(sync_cfg.policy.max_in_flight, 4)
        self.assertEqual(sync_cfg.fields['max_in_flight'].source, 'config:rpgmaker_mv.max_in_flight')

        mv_cli = srb.resolve_sync_run_policy(
            {
                'sync': {'max_total_attempts_per_run': 600, 'max_elapsed_seconds': 7200},
                'rpgmaker_mv': {'max_total_attempts_per_run': 400, 'max_elapsed_seconds': 5000, 'max_in_flight': 2},
            },
            engine='rpgmaker_mv',
            max_total_attempts_override=800,
            max_elapsed_seconds_override=9000,
            max_in_flight_override=6,
        )
        self.assertEqual(mv_cli.policy.max_total_attempts_per_run, 800)
        self.assertEqual(mv_cli.fields['max_total_attempts_per_run'].source, 'cli:--max-total-attempts')
        self.assertEqual(mv_cli.policy.max_elapsed_seconds, 9000.0)
        self.assertEqual(mv_cli.fields['max_elapsed_seconds'].source, 'cli:--max-elapsed-seconds')
        self.assertEqual(mv_cli.policy.max_in_flight, 6)
        self.assertEqual(mv_cli.fields['max_in_flight'].source, 'cli:--max-in-flight')

    def test_zero_in_sync_budget_inherits_default(self):
        resolved = srb.resolve_sync_run_policy(
            {'sync': {'max_total_attempts_per_run': 0, 'max_elapsed_seconds': 0}},
            engine='renpy',
        )
        self.assertEqual(resolved.policy.max_total_attempts_per_run, 100)
        self.assertEqual(resolved.policy.max_elapsed_seconds, 3600.0)
        self.assertFalse(resolved.fields['max_total_attempts_per_run'].user_configured)
        self.assertEqual(resolved.fields['max_total_attempts_per_run'].source, 'default')

    def test_mv_freshness_digest_ignores_runtime_budget_changes(self):
        base = {
            'engine': 'rpgmaker_mv',
            'rpgmaker_mv': {'source_root': 'orig', 'max_in_flight': 1},
            'sync': {'chunk_size': 60},
        }
        updated = {
            'engine': 'rpgmaker_mv',
            'rpgmaker_mv': {
                'source_root': 'orig',
                'max_in_flight': 4,
                'max_total_attempts_per_run': 700,
                'max_elapsed_seconds': 14400,
            },
            'sync': {
                'chunk_size': 60,
                'max_total_attempts_per_run': 600,
                'max_elapsed_seconds': 10800,
            },
        }
        self.assertEqual(
            strip_mv_concurrency_for_digest(base),
            strip_mv_concurrency_for_digest(updated),
        )

    def test_queue_auto_sizing_never_expands_user_caps(self):
        default_resolved = srb.resolve_sync_run_policy({}, engine='renpy')
        sized_default = srb.apply_queue_auto_sizing(default_resolved, dispatch_requests=520)
        self.assertEqual(sized_default.policy.max_total_attempts_per_run, 520 * 8)
        self.assertEqual(sized_default.fields['max_total_attempts_per_run'].source, 'queue_auto')
        self.assertEqual(sized_default.fields['max_elapsed_seconds'].source, 'queue_auto')
        self.assertGreaterEqual(sized_default.policy.max_elapsed_seconds, 520 * 120)

        capped_resolved = srb.resolve_sync_run_policy(
            {
                'sync': {
                    'max_total_attempts_per_run': 200,
                    'max_elapsed_seconds': 1800,
                }
            },
            engine='rpgmaker_mv',
            max_estimated_cost=3.5,
            max_actual_cost=3.5,
        )
        sized_capped = srb.apply_queue_auto_sizing(capped_resolved, dispatch_requests=520)
        self.assertEqual(sized_capped.policy.max_total_attempts_per_run, 200)
        self.assertEqual(sized_capped.policy.max_elapsed_seconds, 1800.0)
        self.assertEqual(sized_capped.policy.max_estimated_cost, 3.5)
        self.assertEqual(sized_capped.policy.max_actual_cost, 3.5)
        self.assertEqual(sized_capped.fields['max_total_attempts_per_run'].source, 'config:sync.max_total_attempts_per_run')

        evaluation = srb.evaluate_sync_run_budget(
            resolved_policy=sized_capped,
            total_plan_requests=520,
            engine='rpgmaker_mv',
            execution_mode='queue',
        )
        self.assertTrue(evaluation.blocked)
        self.assertIn('attempt_budget_insufficient', evaluation.blocking_reasons)

        # Legacy 2-arg size_queue_policy still scales defaults and keeps cost caps intact.
        service = SimpleNamespace(default_policy=ExecutorPolicy(max_estimated_cost=2.0, max_actual_cost=2.0))
        size_queue_policy(service, 101)
        self.assertEqual(service.default_policy.max_total_attempts_per_run, 101 * 8)
        self.assertEqual(service.default_policy.max_estimated_cost, 2.0)


class SyncRunBudgetEvaluationTests(unittest.TestCase):
    def test_520_group_mv_default_budget_blocks_and_explains_uncertainty(self):
        resolved = srb.resolve_sync_run_policy({}, engine='rpgmaker_mv')
        evaluation = srb.evaluate_sync_run_budget(
            resolved_policy=resolved,
            total_plan_requests=520,
            total_plan_items=17535,
            engine='rpgmaker_mv',
        )
        payload = evaluation.to_dict()
        self.assertTrue(evaluation.blocked)
        self.assertEqual(payload['decision'], 'block')
        self.assertEqual(payload['minimum_requests'], 520)
        self.assertEqual(payload['attempt_deficit'], 420)
        self.assertEqual(payload['recommended_minimum_attempts'], 572)
        self.assertEqual(payload['defaults']['max_total_attempts_per_run'], 100)
        self.assertEqual(payload['defaults']['max_elapsed_seconds'], 3600)
        self.assertEqual(payload['override_sources']['max_total_attempts_per_run'], 'default')
        self.assertEqual(payload['frozen']['max_total_attempts_per_run'], 100)
        self.assertEqual(payload['attempt_timeout_seconds'], 120)
        self.assertTrue(payload['time_estimate']['uncertain'])
        self.assertEqual(payload['time_estimate']['uncertainty_reason'], 'no_historical_samples')
        self.assertTrue(payload['segmented_execution_supported'])
        self.assertFalse(payload['segmented_execution_approved'])

        codes = {r['code'] for r in evaluation.risks}
        self.assertIn('SYNC_RUN_ATTEMPT_BUDGET_INSUFFICIENT', codes)
        self.assertIn('SYNC_RUN_TIME_BUDGET_RISK', codes)
        # No auto-expansion of user/default caps.
        self.assertEqual(evaluation.resolved_policy.policy.max_total_attempts_per_run, 100)

        # Explicit opt-in for segmented run downgrades blocking error to warning without raising cap.
        seg_eval = srb.evaluate_sync_run_budget(
            resolved_policy=resolved,
            total_plan_requests=520,
            total_plan_items=17535,
            engine='rpgmaker_mv',
            allow_segmented_run=True,
        )
        self.assertFalse(seg_eval.blocked)
        self.assertEqual(seg_eval.to_dict()['decision'], 'segmented')
        self.assertTrue(seg_eval.to_dict()['segmented_execution_approved'])
        self.assertEqual(seg_eval.resolved_policy.policy.max_total_attempts_per_run, 100)

    def test_exact_fit_attempt_cap_warns_without_blocking(self):
        resolved = srb.resolve_sync_run_policy(
            {'sync': {'max_total_attempts_per_run': 520, 'max_elapsed_seconds': 36000}},
            engine='rpgmaker_mv',
        )
        evaluation = srb.evaluate_sync_run_budget(
            resolved_policy=resolved,
            total_plan_requests=520,
            engine='rpgmaker_mv',
        )
        self.assertFalse(evaluation.blocked)
        self.assertEqual(evaluation.to_dict()['decision'], 'warn')
        self.assertEqual(evaluation.to_dict()['retry_headroom'], 0)
        self.assertEqual(evaluation.to_dict()['recommended_minimum_attempts'], 572)
        self.assertIn('SYNC_RUN_ATTEMPT_NO_HEADROOM', {r['code'] for r in evaluation.risks})

    def test_confident_historical_latency_and_concurrency_control_time_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_historical_run(
                root,
                run_id=build_run_id('hist-1'),
                model='mock-model',
                latencies_seconds=[12.0, 14.0, 15.0, 16.0, 18.0, 20.0],
            )
            lat = srb.collect_historical_attempt_latencies(root, model='mock-model', provider='fake')
            self.assertTrue(lat.confident)
            self.assertEqual(lat.sample_scope, 'same_model')
            self.assertEqual(lat.sample_count, 6)

            serial_policy = srb.resolve_sync_run_policy(
                {'sync': {'max_total_attempts_per_run': 600, 'max_elapsed_seconds': 3600}},
                engine='rpgmaker_mv',
            )
            serial_eval = srb.evaluate_sync_run_budget(
                resolved_policy=serial_policy,
                total_plan_requests=520,
                engine='rpgmaker_mv',
                latency=lat,
            )
            self.assertTrue(serial_eval.blocked)
            self.assertIn('time_budget_insufficient', serial_eval.blocking_reasons)
            self.assertFalse(serial_eval.to_dict()['time_estimate']['uncertain'])
            self.assertEqual(serial_eval.to_dict()['time_estimate']['waves_minimum'], 520)

            parallel_policy = srb.resolve_sync_run_policy(
                {'sync': {'max_total_attempts_per_run': 600, 'max_elapsed_seconds': 3600}, 'rpgmaker_mv': {'max_in_flight': 4}},
                engine='rpgmaker_mv',
            )
            parallel_eval = srb.evaluate_sync_run_budget(
                resolved_policy=parallel_policy,
                total_plan_requests=520,
                engine='rpgmaker_mv',
                latency=lat,
            )
            self.assertFalse(parallel_eval.blocked)
            self.assertEqual(parallel_eval.to_dict()['time_estimate']['waves_minimum'], 130)


class SyncRunBudgetRuntimeIntegrationTests(unittest.TestCase):
    def test_project_history_is_advisory_even_with_five_slow_requests(self):
        import gemini_translate_batch as batch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_historical_run(root, run_id=build_run_id(), model='slow',
                                 provider='other', latencies_seconds=[90] * 5)
            for model, provider in [('fast', 'other'), ('slow', 'new')]:
                evaluation = batch._evaluate_durable_sync_budget(
                    config={}, engine='rpgmaker_mv', requests=_make_requests(50),
                    profile_model=model, profile_provider=provider, sync_runs_dir=root,
                )
                self.assertFalse(evaluation.blocked)
                estimate = evaluation.to_dict()['time_estimate']
                self.assertEqual(estimate['uncertainty_reason'], 'project_fallback')
                self.assertTrue(estimate['uncertain'])
                lines = srb.format_run_budget_detail_lines(evaluation.to_dict())
                self.assertIn('仅参考项目历史耗时', ' '.join(lines))
                self.assertIn('SYNC_RUN_TIME_BUDGET_RISK', [r['code'] for r in evaluation.risks])

    def test_derive_guards_before_embedding(self):
        import gemini_translate_batch as batch
        from execution.sync_run_contracts import SyncRunError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            requests = _make_requests(5)
            plan = SimpleNamespace(plan=make_plan(plan_id=requests[0]['plan_id']), requests=requests)
            service = SyncRunService(
                root, backend_factory=lambda _: _ScriptedBackend(
                    lambda req, _: ProviderOutcome(accepted_items={
                        item: {'translation': '译文'} for item in req['expected_ids']
                    })),
                derived_builder_factory=lambda _: _FakeDerivedBuilder(),
                default_policy=ExecutorPolicy(max_total_attempts_per_run=4),
            )
            source = service.start(plan)
            self.assertEqual(source['progress']['items']['accepted'], 8)
            active = build_run_id()
            _seed_historical_run(root, run_id=active, model='mock', latencies_seconds=[1])
            for req in requests:
                req['user_prompt'] = 'changed reference'
            embed = mock.Mock()

            def prepare(*, pre_retrieval_guard, **kwargs):
                pre_retrieval_guard(plan)
                embed()

            with (
                mock.patch.object(batch.legacy, 'current_project_engine', return_value='rpgmaker_mv'),
                mock.patch.object(batch.legacy, 'sync_plan_retrieval_enabled', return_value=True),
                mock.patch.object(batch, '_read_translator_config_object', return_value={}),
                mock.patch.object(batch, '_durable_sync_root_dir', return_value=str(root)),
                mock.patch.object(batch.legacy, 'prepare_sync_translation_execution_context', side_effect=prepare),
            ):
                with self.assertRaisesRegex(SyncRunError, 'terminal source'):
                    batch._durable_sync_production_service(require_provider=True, derive_from_run_id=active)
                with self.assertRaises(cli_contract.MachineContractError) as ctx:
                    batch._durable_sync_production_service(
                        require_provider=True, derive_from_run_id=source['run_id'],
                        max_total_attempts_override=2,
                    )
                embed.assert_not_called()
                details = ctx.exception.details
                self.assertEqual(details['minimum_requests'], 1)
                self.assertEqual(details['total_plan_requests'], 5)
                self.assertIn('conditional_reuse_budget', details['blocking_reasons'])
                lines = srb.format_run_budget_detail_lines(details)
                self.assertIn('若无法复用需 5 次请求', ' '.join(lines))
            for provisional, segmented, minimum, blocked in (
                (True, True, 1, False), (False, False, 5, True),
            ):
                evaluation = batch._evaluate_durable_sync_budget(
                    config={}, engine='rpgmaker_mv', requests=requests, profile_model='mock',
                    profile_provider='fake', sync_runs_dir=root, derive_from_run_id=source['run_id'],
                    max_total_attempts_override=2, reuse_validator=lambda i, v: bool(v),
                    match_by_id_only=provisional, allow_segmented_run=segmented,
                )
                self.assertEqual(evaluation.blocked, blocked)
                self.assertEqual(evaluation.to_dict()['minimum_requests'], minimum)
                self.assertEqual(evaluation.to_dict()['max_total_attempts_per_run'], 2)

    def test_pre_retrieval_guard_blocks_520_requests_with_zero_paid_calls(self):
        import gemini_translate_batch as batch

        requests_520 = _make_requests(520, items_per_request=2)
        preflight_build = SimpleNamespace(
            plan={'model_profile_snapshot': {'model': 'mock-model', 'provider': 'fake'}},
            requests=requests_520,
        )
        paid_calls = {'embed': 0, 'model': 0}

        def fake_prepare_context(*, pre_retrieval_guard=None, **_kwargs):
            if pre_retrieval_guard is not None:
                pre_retrieval_guard(preflight_build)
            paid_calls['embed'] += 1
            return SimpleNamespace(plan_build=preflight_build)

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / 'sync_runs'
            with (
                mock.patch.object(batch.legacy, 'current_project_engine', return_value='rpgmaker_mv'),
                mock.patch.object(batch, '_read_translator_config_object', return_value={'engine': 'rpgmaker_mv'}),
                mock.patch.object(batch, '_durable_sync_root_dir', return_value=str(runs_dir)),
                mock.patch.object(batch.legacy, 'prepare_sync_translation_execution_context', side_effect=fake_prepare_context),
            ):
                with self.assertRaises(cli_contract.MachineContractError) as ctx:
                    batch._durable_sync_production_service(require_provider=True)

            self.assertEqual(ctx.exception.code_name, 'SYNC_RUN_BUDGET_EXHAUSTED')
            self.assertEqual(ctx.exception.details['minimum_requests'], 520)
            self.assertEqual(ctx.exception.details['max_total_attempts_per_run'], 100)
            self.assertEqual(paid_calls['embed'], 0)
            self.assertEqual(paid_calls['model'], 0)
            self.assertFalse(runs_dir.exists())

    def test_standalone_time_exhaustion_preserves_results_and_derive_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_id = 'plan-time-stop'
            requests = _make_requests(3, items_per_request=2, plan_id=plan_id)
            plan = make_plan(plan_id=plan_id)
            plan_build = SimpleNamespace(plan=plan, requests=requests)

            with mock.patch('execution.sync_run_store.datetime', wraps=datetime) as fake_dt:
                fake_dt.now.side_effect = lambda tz=None: datetime.now(tz)

                def handler(request, call_idx):
                    if call_idx == 1:
                        fake_dt.now.side_effect = lambda tz=None: datetime.now(tz) + timedelta(seconds=5)
                    return ProviderOutcome(
                        accepted_items={item: {'translation': f'译-{item}'} for item in request['expected_ids']}
                    )

                backend = _ScriptedBackend(handler)
                service = SyncRunService(
                    root,
                    backend_factory=lambda _store: backend,
                    derived_builder_factory=lambda _store: _FakeDerivedBuilder(),
                    reuse_validator=lambda _id, val: isinstance(val, str) and bool(val.strip()),
                    default_policy=ExecutorPolicy(max_total_attempts_per_run=10, max_elapsed_seconds=2.0),
                )
                first = service.start(plan_build, client_token='time-stop-1', wait_for_backoff=False)

            self.assertEqual(first['run_status'], RunStatus.COMPLETED_WITH_ERRORS.value)
            self.assertEqual(first['next_action'], 'derive')
            self.assertEqual(first['budget_stop_reason'], REASON_RUN_BUDGET_EXHAUSTED_TIME)
            self.assertEqual(first['progress']['items']['accepted'], 2)
            self.assertEqual(first['policy']['max_elapsed_seconds'], 2)
            self.assertEqual(len(backend.calls), 1)

            # Reuse projection subtracts the 1 completed root from 3 total requests -> 2 left.
            source_store = SyncRunStore(root, first['run_id'])
            reuse = srb.summarize_derive_reuse(
                source_store,
                requests,
                reuse_validator=lambda _id, val: isinstance(val, str) and bool(val.strip()),
            )
            self.assertEqual(reuse.reused_complete_requests, 1)
            self.assertEqual(reuse.dispatch_requests, 2)
            self.assertEqual(reuse.reused_items, 2)
            self.assertEqual(reuse.pending_dispatch_items, 4)

            derive_policy = srb.resolve_sync_run_policy(
                {'sync': {'max_total_attempts_per_run': 2, 'max_elapsed_seconds': 3600}},
                engine='rpgmaker_mv',
            )
            derive_eval = srb.evaluate_sync_run_budget(
                resolved_policy=derive_policy,
                total_plan_requests=3,
                total_plan_items=6,
                engine='rpgmaker_mv',
                run_kind='derive',
                reuse_summary=reuse,
            )
            self.assertFalse(derive_eval.blocked)
            self.assertEqual(derive_eval.to_dict()['minimum_requests'], 2)

            # Completing via derive only calls the 2 remaining roots.
            derive_backend = _ScriptedBackend(
                lambda request, _idx: ProviderOutcome(
                    accepted_items={item: {'translation': f'译-{item}'} for item in request['expected_ids']}
                )
            )
            derive_service = SyncRunService(
                root,
                backend_factory=lambda _store: derive_backend,
                derived_builder_factory=lambda _store: _FakeDerivedBuilder(),
                reuse_validator=lambda _id, val: isinstance(val, str) and bool(val.strip()),
                default_policy=derive_eval.resolved_policy.policy,
            )
            derived = derive_service.derive(first['run_id'], plan_build, wait_for_backoff=False)
            self.assertEqual(derived['run_status'], RunStatus.COMPLETED.value)
            self.assertEqual(derived['progress']['items']['accepted'], 6)
            self.assertEqual(len(derive_backend.calls), 2)

    def test_split_retry_and_partial_reuse_accounted_accurately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_id = 'plan-split-reuse'
            requests = _make_requests(2, items_per_request=4, plan_id=plan_id)
            plan = make_plan(plan_id=plan_id)
            plan_build = SimpleNamespace(plan=plan, requests=requests)

            def handler(request, call_idx):
                if request['request_id'] == 'req-0001':
                    return ProviderOutcome(
                        accepted_items={item: {'translation': f'译-{item}'} for item in request['expected_ids']}
                    )
                if request['request_id'] == 'req-0002':
                    # Force split into --L (2 items) and --R (2 items).
                    raise ProviderFailure(ErrorCategory.INVALID_STRUCTURED_RESPONSE, 'bad_json')
                if request['request_id'].endswith('--L'):
                    return ProviderOutcome(
                        accepted_items={item: {'translation': f'译-{item}'} for item in request['expected_ids']}
                    )
                raise ProviderFailure(ErrorCategory.RATE_LIMIT, 'rate_limit', retry_after_seconds=0)

            backend = _ScriptedBackend(handler)
            service = SyncRunService(
                root,
                backend_factory=lambda _store: backend,
                derived_builder_factory=lambda _store: _FakeDerivedBuilder(),
                reuse_validator=lambda _id, val: isinstance(val, str) and bool(val.strip()),
                # req-1 (1) + req-2 fail (1) + req-2--L ok (1) + req-2--R fail (1) = 4 attempts total.
                default_policy=ExecutorPolicy(max_total_attempts_per_run=4, max_elapsed_seconds=3600.0),
            )
            snap = service.start(plan_build, client_token='split-reuse-1', wait_for_backoff=False)
            self.assertEqual(snap['run_status'], RunStatus.COMPLETED_WITH_ERRORS.value)
            self.assertEqual(snap['budget_stop_reason'], REASON_RUN_POLICY_ATTEMPTS)
            # req-1 (4 items) + req-2--L (2 items) = 6 accepted, 2 remaining.
            self.assertEqual(snap['progress']['items']['accepted'], 6)

            source_store = SyncRunStore(root, snap['run_id'])
            reuse = srb.summarize_derive_reuse(
                source_store,
                requests,
                reuse_validator=lambda _id, val: isinstance(val, str) and bool(val.strip()),
            )
            self.assertEqual(reuse.reused_complete_requests, 1)
            self.assertEqual(reuse.reused_partial_requests, 1)
            self.assertEqual(reuse.dispatch_requests, 1)
            self.assertEqual(reuse.reused_items, 6)
            self.assertEqual(reuse.pending_dispatch_items, 2)

            # A derive run with cap=1 fits the single partially-reused remaining root.
            derive_backend = _ScriptedBackend(
                lambda request, _idx: ProviderOutcome(
                    accepted_items={item: {'translation': f'译-{item}'} for item in request['expected_ids']}
                )
            )
            derive_service = SyncRunService(
                root,
                backend_factory=lambda _store: derive_backend,
                derived_builder_factory=lambda _store: _FakeDerivedBuilder(),
                reuse_validator=lambda _id, val: isinstance(val, str) and bool(val.strip()),
                default_policy=ExecutorPolicy(max_total_attempts_per_run=1, max_elapsed_seconds=3600.0),
            )
            derived = derive_service.derive(snap['run_id'], plan_build, wait_for_backoff=False)
            self.assertEqual(derived['run_status'], RunStatus.COMPLETED.value)
            self.assertEqual(derived['progress']['items']['accepted'], 8)
            self.assertEqual(len(derive_backend.calls), 1)
            self.assertEqual(
                derive_backend.calls[0]['request']['expected_ids'],
                ['req-0002-item-3', 'req-0002-item-4'],
            )

    def test_cli_allow_segmented_run_freezes_cap_and_preflight_derive_from_subtracts_reused(self):
        import gemini_translate_batch as batch

        parser = batch.build_arg_parser()
        start_args = parser.parse_args(['sync-start', '--allow-segmented-run', '--max-total-attempts', '2', '--output', 'json'])
        self.assertTrue(start_args.allow_segmented_run)
        self.assertEqual(start_args.max_total_attempts, 2)

        preflight_args = parser.parse_args([
            'translate-preflight', '--strategy', 'sync',
            '--derive-from', 'sync-run-v1-source',
            '--max-total-attempts', '2',
            '--output', 'json',
        ])
        self.assertEqual(preflight_args.derive_from, 'sync-run-v1-source')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_id = 'plan-cli-segmented'
            requests = _make_requests(4, items_per_request=2, plan_id=plan_id)
            plan = make_plan(plan_id=plan_id)
            plan_build = SimpleNamespace(plan=plan, requests=requests)

            # 1) Start with --allow-segmented-run and cap=2 (never auto-expands).
            backend = _ScriptedBackend(
                lambda request, _idx: ProviderOutcome(
                    accepted_items={item: {'translation': f'译-{item}'} for item in request['expected_ids']}
                )
            )
            service = SyncRunService(
                root,
                backend_factory=lambda _store: backend,
                derived_builder_factory=lambda _store: _FakeDerivedBuilder(),
                reuse_validator=lambda _id, val: isinstance(val, str) and bool(val.strip()),
                default_policy=srb.resolve_sync_run_policy(
                    {'sync': {'max_total_attempts_per_run': 2, 'max_elapsed_seconds': 3600}},
                    engine='rpgmaker_mv',
                ).policy,
            )
            seg_eval = srb.evaluate_sync_run_budget(
                resolved_policy=srb.resolve_sync_run_policy(
                    {'sync': {'max_total_attempts_per_run': 2, 'max_elapsed_seconds': 3600}},
                    engine='rpgmaker_mv',
                ),
                total_plan_requests=4,
                total_plan_items=8,
                engine='rpgmaker_mv',
                allow_segmented_run=True,
            )
            self.assertFalse(seg_eval.blocked)
            self.assertEqual(seg_eval.resolved_policy.policy.max_total_attempts_per_run, 2)

            context = SimpleNamespace(
                plan_build=plan_build,
                budget_evaluation=seg_eval,
                run_budget=seg_eval.to_dict(),
                budget_risk=seg_eval.risks[0],
            )
            with (
                mock.patch.object(batch, '_durable_sync_production_service', return_value=(service, context)),
                mock.patch.object(batch, '_durable_sync_root_dir', return_value=str(root)),
                mock.patch.object(batch, '_print_durable_sync_snapshot'),
                mock.patch.object(batch, '_emit_durable_run_id'),
            ):
                snap = batch.run_durable_sync_command(start_args)

            self.assertEqual(snap['run_status'], RunStatus.COMPLETED_WITH_ERRORS.value)
            self.assertEqual(snap['next_action'], 'derive')
            self.assertEqual(snap['budget_stop_reason'], REASON_RUN_POLICY_ATTEMPTS)
            self.assertEqual(snap['policy']['max_total_attempts_per_run'], 2)
            self.assertEqual(snap['progress']['items']['accepted'], 4)
            self.assertEqual(snap['run_budget']['segmented_execution_approved'], True)
            self.assertEqual(len(backend.calls), 2)

            # 2) Preflight helper for --derive-from subtracts the 2 reused roots -> minimum=2.
            derive_eval = batch._evaluate_durable_sync_budget(
                config={'engine': 'rpgmaker_mv', 'sync': {'max_total_attempts_per_run': 2}},
                engine='rpgmaker_mv',
                requests=requests,
                profile_model='mock-model',
                profile_provider='fake',
                sync_runs_dir=root,
                derive_from_run_id=snap['run_id'],
                reuse_validator=lambda _id, val: isinstance(val, str) and bool(val.strip()),
                match_by_id_only=False,
            )
            self.assertFalse(derive_eval.blocked)
            payload = derive_eval.to_dict()
            self.assertEqual(payload['run_kind'], 'derive')
            self.assertEqual(payload['source_run_id'], snap['run_id'])
            self.assertEqual(payload['reused_complete_requests'], 2)
            self.assertEqual(payload['minimum_requests'], 2)
            self.assertEqual(payload['reused_items'], 4)
            self.assertEqual(payload['pending_dispatch_items'], 4)


if __name__ == '__main__':
    unittest.main()
