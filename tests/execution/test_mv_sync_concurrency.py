"""MV durable Sync concurrency isolation, throttling, and recovery tests (#737)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from engine_adapters.project_config import read_mv_project_config
from engine_adapters.rpgmaker_mv import CORE_FILES
from execution.durable_sync_executor import DurableSyncExecutor, ProviderFailure, ProviderOutcome
from execution.sync_concurrency import strip_mv_concurrency_for_digest
from execution.sync_retry_policy import ExecutorPolicy
from execution.sync_run_contracts import ErrorCategory, RunStatus, SyncRunError, build_run_id
from execution.sync_run_store import SyncRunStore


def _make_plan(plan_id: str = 'plan-1111111111111111') -> dict:
    return {
        'schema_version': 1,
        'plan_id': plan_id,
        'plan_fingerprint': 'b' * 16,
        'source_identity': {'source_snapshot_fingerprint': 'source-1'},
        'config_fingerprint': 'config-1',
        'model_profile_snapshot': {'provider': 'fake', 'model': 'fake-model'},
        'execution_strategy': 'sync',
        'chunk_policy': {},
        'context_policy': {},
        'chunks': [],
        'request_summaries': [],
        'artifacts': {},
    }


def _make_plan_and_requests(*, chunk_count: int = 4, items_per_chunk: int = 1) -> tuple[dict, list[dict]]:
    plan = _make_plan()
    requests: list[dict] = []
    for idx in range(chunk_count):
        req_id = f'req-{idx + 1}'
        expected_ids = [f'item-{idx + 1}-{j + 1}' for j in range(items_per_chunk)]
        requests.append({
            'request_id': req_id,
            'plan_id': plan['plan_id'],
            'chunk_id': f'chunk-{idx + 1}',
            'system_instruction': 'system',
            'user_prompt': 'user',
            'response_schema': {},
            'expected_ids': expected_ids,
            'capability_requirements': {},
            'generation_config': {},
            'transport_metadata': {},
            'context_assembly': {},
            'prompt_fingerprint': f'prompt-{req_id}',
            'request_fingerprint': f'fingerprint-{req_id}',
        })
    return plan, requests


def _make_store(
    root: Path,
    *,
    plan: dict,
    requests: list[dict],
    policy: ExecutorPolicy,
) -> SyncRunStore:
    store, _ = SyncRunStore.bootstrap(
        root,
        build_run_id(),
        plan=plan,
        requests=requests,
        executor_policy=policy.to_dict(),
    )
    return store


def _derived(parent: dict, ids: list[str], suffix: str, lineage_kind) -> dict:
    child = dict(parent)
    child['request_id'] = f"{parent['request_id']}{suffix}"
    child['chunk_id'] = f"{parent['chunk_id']}{suffix}"
    child['expected_ids'] = list(ids)
    child['prompt_fingerprint'] = f"prompt-{child['request_id']}"
    child['request_fingerprint'] = f"fingerprint-{child['request_id']}"
    transport = dict(parent.get('transport_metadata') or {})
    transport.update({
        'retry_parent_request_id': parent['request_id'],
        'retry_parent_chunk_id': parent['chunk_id'],
        'retry_lineage_kind': lineage_kind.value,
        'retry_item_ids': list(ids),
    })
    child['transport_metadata'] = transport
    return child


class _ConcurrentFakeBackend:
    def __init__(self, handler=None):
        self._handler = handler or (
            lambda req, _att, _t: ProviderOutcome(accepted_items=req['expected_ids'])
        )
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def send(self, request, *, attempt, timeout_seconds):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            return self._handler(request, attempt, timeout_seconds)
        finally:
            with self._lock:
                self.active -= 1

    def cancel(self, *, attempt):
        return True


class MvConfigConcurrencyTests(unittest.TestCase):
    def test_mv_max_in_flight_is_independent_of_sugarcube(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'orig'
            tgt = root / 'work'
            src.mkdir()
            tgt.mkdir()
            window = root / 'window.json'
            window.write_text(
                json.dumps({
                    'schema_version': 1,
                    'material_sha256': {path: 'a' * 64 for path in (*CORE_FILES, 'js/plugins.js')},
                    'message_styles': False,
                }),
                encoding='utf-8',
            )
            cfg_file = root / 'translator_config.json'
            base_cfg = {
                'engine': 'rpgmaker_mv',
                'game_root': str(tgt),
                'sugarcube': {'max_in_flight': 8},
                'rpgmaker_mv': {
                    'source_root': str(src),
                    'support_window_file': str(window),
                },
            }
            # Default is 1 (never borrows sugarcube.max_in_flight=8).
            cfg = read_mv_project_config(base_cfg, cfg_file)
            self.assertEqual(cfg.max_in_flight, 1)

            base_cfg['rpgmaker_mv']['max_in_flight'] = 4
            cfg4 = read_mv_project_config(base_cfg, cfg_file)
            self.assertEqual(cfg4.max_in_flight, 4)

            # Digest excludes rpgmaker_mv.max_in_flight so resume freshness is preserved.
            cfg_copy = json.loads(json.dumps(base_cfg))
            cfg_copy['rpgmaker_mv']['max_in_flight'] = 1
            self.assertEqual(
                strip_mv_concurrency_for_digest(base_cfg),
                strip_mv_concurrency_for_digest(cfg_copy),
            )

            for invalid in (0, -2, 33, True, '4'):
                bad_cfg = json.loads(json.dumps(base_cfg))
                bad_cfg['rpgmaker_mv']['max_in_flight'] = invalid
                with self.assertRaises(ValueError):
                    read_mv_project_config(bad_cfg, cfg_file)


class DurableExecutorConcurrencyGateTests(unittest.TestCase):
    def test_executor_respects_concurrency_cap_and_reconciles_with_serial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            plan1, reqs1 = _make_plan_and_requests(chunk_count=4, items_per_chunk=1)
            store_serial = _make_store(
                Path(tmp1),
                plan=plan1,
                requests=reqs1,
                policy=ExecutorPolicy(max_in_flight=1),
            )
            serial_backend = _ConcurrentFakeBackend()
            snap_serial = DurableSyncExecutor(
                store_serial,
                serial_backend,
                derived_request_builder=_derived,
                provider='fake',
                model='fake-model',
            ).run(wait_for_backoff=True)

            plan2, reqs2 = _make_plan_and_requests(chunk_count=4, items_per_chunk=1)
            store_conc = _make_store(
                Path(tmp2),
                plan=plan2,
                requests=reqs2,
                policy=ExecutorPolicy(max_in_flight=3),
            )

            overlap_lock = threading.Lock()
            overlap_active = 0
            overlap_reached = threading.Event()

            def delayed(req, _att, _t):
                nonlocal overlap_active
                with overlap_lock:
                    overlap_active += 1
                    if overlap_active >= 2:
                        overlap_reached.set()
                try:
                    overlap_reached.wait(timeout=2.0)
                    return ProviderOutcome(accepted_items=req['expected_ids'])
                finally:
                    with overlap_lock:
                        overlap_active -= 1

            conc_backend = _ConcurrentFakeBackend(delayed)
            exec_conc = DurableSyncExecutor(
                store_conc,
                conc_backend,
                derived_request_builder=_derived,
                provider='fake',
                model='fake-model',
            )
            snap_conc = exec_conc.run(wait_for_backoff=True)

            self.assertEqual(snap_serial['run_status'], RunStatus.COMPLETED.value)
            self.assertEqual(snap_conc['run_status'], RunStatus.COMPLETED.value)
            self.assertEqual(serial_backend.peak, 1)
            self.assertLessEqual(conc_backend.peak, 3)
            self.assertGreaterEqual(conc_backend.peak, 2)
            self.assertEqual(
                snap_serial['progress']['items'],
                snap_conc['progress']['items'],
            )

    def test_executor_rate_limit_throttles_gate_and_returns_without_spinning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan, reqs = _make_plan_and_requests(chunk_count=4, items_per_chunk=1)
            store = _make_store(
                Path(tmp),
                plan=plan,
                requests=reqs,
                policy=ExecutorPolicy(max_in_flight=4, max_attempts_per_request=2),
            )

            def rate_limit_once(req, _att, _t):
                if req['request_id'] == reqs[0]['request_id']:
                    raise ProviderFailure(
                        ErrorCategory.RATE_LIMIT,
                        'provider.rate_limit',
                        retry_after_seconds=30.0,
                    )
                return ProviderOutcome(accepted_items=req['expected_ids'])

            backend = _ConcurrentFakeBackend(rate_limit_once)
            executor = DurableSyncExecutor(
                store,
                backend,
                derived_request_builder=_derived,
                provider='fake',
                model='fake-model',
            )
            snap = executor.run(wait_for_backoff=False)
            self.assertEqual(executor.concurrency_gate.effective_limit, 1)
            self.assertGreaterEqual(executor.concurrency_gate.snapshot()['rate_limit_events'], 1)
            self.assertEqual(snap['run_status'], RunStatus.RUNNING.value)

    def test_lease_mutex_blocks_second_concurrent_executor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan, reqs = _make_plan_and_requests(chunk_count=2, items_per_chunk=1)
            store1 = _make_store(
                Path(tmp),
                plan=plan,
                requests=reqs,
                policy=ExecutorPolicy(max_in_flight=2),
            )
            store1.acquire_lease(owner_token='owner-1', pid=100, ttl_seconds=60.0)
            store2 = SyncRunStore(Path(tmp), store1.run_id)
            executor2 = DurableSyncExecutor(
                store2,
                _ConcurrentFakeBackend(),
                derived_request_builder=_derived,
                owner_token='owner-2',
                provider='fake',
                model='fake-model',
            )
            with self.assertRaises(SyncRunError):
                executor2.run(wait_for_backoff=False)
            store1.release_lease(owner_token='owner-1')

    def test_frozen_policy_mismatch_is_rejected_on_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan, reqs = _make_plan_and_requests(chunk_count=2, items_per_chunk=1)
            store = _make_store(
                Path(tmp),
                plan=plan,
                requests=reqs,
                policy=ExecutorPolicy(max_in_flight=2),
            )
            with self.assertRaises(SyncRunError):
                DurableSyncExecutor(
                    store,
                    _ConcurrentFakeBackend(),
                    derived_request_builder=_derived,
                    policy=ExecutorPolicy(max_in_flight=4),
                    provider='fake',
                    model='fake-model',
                )


class SyncStartCliConcurrencyWiringTests(unittest.TestCase):
    def test_sync_start_passes_max_in_flight_override_only_when_explicit(self) -> None:
        from types import SimpleNamespace
        from unittest import mock
        import gemini_translate_batch as batch

        parser = batch.build_arg_parser()

        for argv, expected_kwargs in (
            (['sync-start', '--output', 'json'], {}),
            (['sync-start', '--max-in-flight', '3', '--output', 'json'], {'max_in_flight_override': 3}),
        ):
            captured: dict[str, object] = {}

            def fake_service(**kwargs):
                captured.update(kwargs)
                service = mock.Mock()
                service.start.return_value = {'run_id': 'sync-run-v1-demo', 'run_status': 'completed'}
                context = SimpleNamespace(plan_build=SimpleNamespace(requests=[object()]))
                return service, context

            args = parser.parse_args(argv)
            with (
                mock.patch.object(batch, '_durable_sync_production_service', side_effect=fake_service),
                mock.patch.object(batch, '_print_durable_sync_snapshot'),
            ):
                snapshot = batch.run_durable_sync_command(args)

            self.assertEqual(snapshot['run_id'], 'sync-run-v1-demo')
            self.assertIn('require_provider', captured)
            self.assertIn('query_preparation', captured)
            if expected_kwargs:
                self.assertEqual(captured.get('max_in_flight_override'), expected_kwargs['max_in_flight_override'])
            else:
                self.assertNotIn('max_in_flight_override', captured)


if __name__ == '__main__':
    unittest.main()
