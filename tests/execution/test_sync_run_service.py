# -*- coding: utf-8 -*-
"""Service and production backend seam tests for issue #347 P4."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from execution.durable_sync_executor import ProviderFailure, ProviderOutcome
from execution.sync_retry_policy import ExecutorPolicy
from execution.sync_run_contracts import (
    ErrorCategory,
    ErrorCode,
    LineageKind,
    RunStatus,
    SyncRunError,
    build_run_id,
)
from execution.sync_run_service import (
    ProductionSyncBackendAdapter,
    SyncRunService,
    build_production_sync_run_service,
    find_latest_run,
)
from execution.sync_run_store import SyncRunStore


def plan_build():
    plan = {
        'schema_version': 1,
        'plan_id': 'plan-1111111111111111',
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
    request = {
        'request_id': 'req-1',
        'plan_id': plan['plan_id'],
        'chunk_id': 'chunk-1',
        'system_instruction': 'system',
        'user_prompt': 'user',
        'response_schema': {},
        'expected_ids': ['item-1'],
        'capability_requirements': {},
        'generation_config': {},
        'transport_metadata': {},
        'context_assembly': {},
        'prompt_fingerprint': 'prompt-1',
        'request_fingerprint': 'request-1',
    }
    return {'plan': plan, 'requests': [request]}


def child_builder(parent, target_ids, suffix, lineage_kind):
    child = dict(parent)
    child['request_id'] = parent['request_id'] + suffix
    child['chunk_id'] = parent['chunk_id'] + suffix
    child['expected_ids'] = list(target_ids)
    child['prompt_fingerprint'] += suffix
    child['request_fingerprint'] += suffix
    child['transport_metadata'] = {
        'retry_parent_request_id': parent['request_id'],
        'retry_parent_chunk_id': parent['chunk_id'],
        'retry_lineage_kind': lineage_kind.value,
        'retry_item_ids': list(target_ids),
    }
    return child


class Backend:
    def __init__(self):
        self.calls = 0

    def send(self, request, *, attempt, timeout_seconds):
        self.calls += 1
        return ProviderOutcome(
            accepted_items={'item-1': {'translation': '一'}},
            usage_metadata={'total_tokens': 1},
        )

    def cancel(self, *, attempt):
        return True


class ReservationFactory:
    def preflight(self, _request):
        return {'estimated_cost': 0.1}

    def __call__(self, _store):
        return lambda _request: {'estimated_cost': 0.1}


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'sync_runs'
        self.game = Path(self.tmp.name) / 'game'
        self.game.mkdir()
        self.backend = Backend()
        self.fresh = {
            'resume_allowed': True,
            'source': 'fresh',
            'profile': 'fresh',
            'config': 'fresh',
            'reasons': [],
        }
        self.service = SyncRunService(
            self.root,
            backend_factory=lambda _store: self.backend,
            derived_builder_factory=lambda _store: child_builder,
            freshness_reporter=lambda _store: dict(self.fresh),
            game_root=self.game,
            reuse_validator=lambda _item_id, translation: bool(translation),
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _receipt_backend(self, *receipts):
        generate = mock.Mock(side_effect=receipts)
        self.backend = ProductionSyncBackendAdapter(
            generate, lambda _, ids: [{'id': key, 'text': 'Lantern'} for key in ids],
        )
        return generate

    def test_invalid_json_receipts_survive_reopen_without_rebilling(self):
        from providers.model_usage_ledger import UsageLedger

        ledger = UsageLedger(self.game)
        for text, finish, kind, pos in (
            ('{"key":', 'stop', 'invalid_json', 7),
            ('private-marker', 'stop', 'invalid_json', 0),
            ('```json\n{}\n```', 'stop', 'invalid_json', 0),
            ('', 'stop', 'empty_response', None),
            ('[', 'MAX_TOKENS', 'truncated_output', 1),
            ('[', 'length', 'truncated_output', 1),
            ('?', 'private-marker', 'invalid_json', 0),
        ):
            with self.subTest(text=text, finish=finish):
                before = len(ledger.load()['records'])
                generate = self._receipt_backend({
                    'response_text': text,
                    'response_payload': {'finish_reason': finish, 'reasoning': 'private-marker'},
                    'usage_metadata': {'total_tokens': 23, 'debug': 'private-marker'},
                })
                build = plan_build()
                build['requests'][0]['expected_ids'].append('item-2')
                result = self.service.start(build, wait_for_backoff=False)
                run = result['run_id']
                store = SyncRunStore(self.root, run)
                attempt, = store.list_attempts()
                self.assertEqual(attempt['error_category'], 'invalid_structured_response')
                self.assertEqual(attempt['status'], 'terminal_failed')
                self.assertEqual(json.loads(attempt['usage_metadata_json'])['total_tokens'], 23)
                diag = json.loads(attempt['contract_diagnostics_json'])
                self.assertEqual(diag['kind'], kind)
                self.assertEqual(diag['response_chars'], len(text))
                self.assertEqual(diag['parse_position'], pos)
                self.assertEqual(diag['truncated'], True if kind == 'truncated_output' else None)
                self.assertEqual(diag['finish_reason'], 'unknown' if finish == 'private-marker' else finish)
                for snap in (result, self.service.status(run), self.service.resume(run),
                             self.service.resume(run)):
                    self.assertEqual(snap['response_failures'][0]['kind'], kind)
                    self.assertEqual(snap['progress']['usage']['total_tokens'], 23)
                    self.assertEqual(snap['progress']['usage']['known_calls'], 1)
                    self.assertIsNone(snap['progress']['usage']['actual_cost'])
                    self.assertNotIn('private-marker', json.dumps(snap))
                self.assertNotIn('private-marker', Path(result['artifacts']['results_jsonl']).read_text('utf8'))
                self.assertEqual(generate.call_count, 1)
                self.assertEqual(store.list_attempts(), [attempt])
                self.assertEqual(len(ledger.load()['records']), before + 1)

    def test_transport_unknown_never_redispatched(self):
        from providers.sync_model_backend import SyncBackendError

        wrapped = SyncBackendError('service_unavailable', request_metadata={'reason': 'transport_error'})
        for error in (ConnectionResetError('private-marker'), TimeoutError('private-marker'), wrapped):
            generate = self._receipt_backend(error)
            result = self.service.start(plan_build(), wait_for_backoff=False)
            run = result['run_id']
            self.assertEqual(result['response_failures'][0]['kind'], 'transport')
            self.assertEqual(result['progress']['usage']['billing_unknown_attempts'], 1)
            self.assertEqual(self.service.resume(run)['progress']['requests']['outcome_unknown'], 1)
            with self.assertRaises(SyncRunError):
                self.service.derive(run, plan_build())
            self.assertEqual(generate.call_count, 1)

    def test_transport_classifier_distinguishes_wrapped_read_loss_from_server_response(self):
        import ssl
        from execution.sync_run_service import _transport_outcome_unknown

        outer = RuntimeError("sanitized service error")
        outer.__cause__ = RuntimeError("adapter")
        outer.__cause__.__cause__ = ssl.SSLEOFError(8, "EOF")
        self.assertTrue(_transport_outcome_unknown(outer, "service_unavailable"))
        self.assertFalse(_transport_outcome_unknown(RuntimeError("HTTP 503"), "service_unavailable"))
        self.assertFalse(_transport_outcome_unknown(ssl.SSLCertVerificationError(), "provider_error"))

    def test_transport_context_respects_suppression_explicit_cause_and_cycles(self):
        import ssl
        from execution.sync_run_service import _transport_outcome_unknown

        error = RuntimeError("HTTP 503")
        error.__context__ = ssl.SSLEOFError(8, "EOF")
        error.__suppress_context__ = True
        self.assertFalse(_transport_outcome_unknown(error, "service_unavailable"))
        error.__cause__ = ssl.SSLCertVerificationError()
        error.__cause__.__context__ = error
        self.assertFalse(_transport_outcome_unknown(error, "service_unavailable"))

    def test_status_reparses_legacy_json_without_writes(self):
        self._receipt_backend({'response_text': 'bad'})
        run = self.service.start(plan_build())['run_id']
        store = SyncRunStore(self.root, run)
        for payload, expected in (
            ({}, 'unavailable'),
            ({'choices': [{'message': {'content': 'private-marker'}}]}, 'failed'),
            ({'candidates': [{'content': {'parts': [
                {'thought': True, 'text': 'private-marker'}, {'text': '{}'},
            ]}}]}, 'parsed'),
        ):
            with store._tx() as conn:
                conn.execute(
                    "UPDATE attempts SET error_category='unknown_provider', "
                    "error_reason_code='provider.provider_error', error_safe_details_json=?, "
                    "response_payload_json=?, contract_diagnostics_json=NULL",
                    (json.dumps({'exception_type': 'JSONDecodeError'}), json.dumps(payload)),
                )
            before = store.list_attempts()
            snap = self.service.status(run)
            self.assertEqual(snap['response_failures'][0]['reparse'], expected)
            self.assertNotIn('private-marker', json.dumps(snap))
            self.assertFalse(snap['changed'])
            self.assertEqual(store.list_attempts(), before)
            self.assertEqual(snap['progress']['items']['accepted'], 0)

    def test_partial_winner_survives_invalid_compensation_and_budget_stop(self):
        for budget in (1, 2):
            generate = self._receipt_backend(
                {'parsed': {'translations': [{'id': 'item-1', 'translation': '灯'}]},
                 'usage_metadata': {'total_tokens': 5}},
                {'response_text': '[', 'finish_reason': 'stop',
                 'usage_metadata': {'total_tokens': 23, 'actual_cost': 0.3}},
            )
            build = plan_build()
            build['requests'][0]['expected_ids'].append('item-2')
            result = self.service.start(build, policy={'max_total_attempts_per_run': budget})
            self.assertEqual(result['run_status'], 'completed_with_errors')
            snap = self.service.resume(result['run_id'])
            self.assertEqual(snap['progress']['items']['accepted'], 1)
            self.assertEqual(snap['progress']['items']['unresolved'], 1)
            self.assertEqual(generate.call_count, budget)
            if budget == 2:
                self.assertEqual(generate.call_args.args[0]['expected_ids'], ['item-2'])
                self.assertEqual(snap['progress']['usage']['total_tokens'], 28)
                self.assertEqual(snap['progress']['usage']['actual_cost'], 0.3)
            else:
                self.assertEqual(snap['progress']['usage']['total_tokens'], 5)

    def test_invalid_json_cost_stops_next_dispatch(self):
        build = plan_build()
        build['requests'].append(dict(
            build['requests'][0], request_id='req-2', chunk_id='chunk-2',
            request_fingerprint='request-2', expected_ids=['item-2'],
        ))
        generate = self._receipt_backend({
            'response_text': 'unreadable',
            'response_payload': {'usageMetadata': {'totalTokenCount': 23, 'actual_cost': 0.25}},
        })
        self.service.reservation_factory = ReservationFactory()
        snap = self.service.start(build, policy={'max_actual_cost': 0.25, 'max_in_flight': 1})
        self.assertEqual(snap['progress']['usage']['total_tokens'], 23)
        self.assertEqual(snap['progress']['usage']['actual_cost'], 0.25)
        self.assertEqual(snap['budget_stop_reason'], 'run_budget_exhausted.cost')
        self.service.resume(snap['run_id'])
        self.assertEqual(generate.call_count, 1)

    def test_empty_object_keeps_structural_diagnostics(self):
        self._receipt_backend({'response_text': '{}', 'response_payload': {'finish_reason': 'stop'},
                               'usage_metadata': {'total_tokens': 23}})
        snap = self.service.start(plan_build())
        attempt, = SyncRunStore(self.root, snap['run_id']).list_attempts()
        self.assertEqual(attempt['error_category'], 'invalid_structured_response')
        self.assertTrue(json.loads(attempt['contract_diagnostics_json']))
        self.assertEqual(snap['progress']['usage']['total_tokens'], 23)
        self.assertFalse(snap['response_failures'])

    def test_start_materializes_terminal_artifacts_and_status(self):
        snapshot = self.service.start(plan_build())
        self.assertEqual(snapshot['run_status'], RunStatus.COMPLETED.value)
        self.assertTrue(snapshot['changed'])
        self.assertEqual(self.backend.calls, 1)
        self.assertTrue(Path(snapshot['artifacts']['results_jsonl']).is_file())
        status = self.service.status(snapshot['run_id'])
        self.assertFalse(status['changed'])
        self.assertEqual(status['next_action'], 'check')
        self.assertEqual(status['freshness']['source'], 'fresh')
        self.assertEqual(status['frozen_profile']['provider'], 'fake')
        self.assertEqual(status['frozen_profile']['model'], 'fake-model')
        self.assertEqual(status['frozen_profile']['source'], 'plan_snapshot')

    def test_start_reports_run_identity_before_execution(self):
        observed: list[str] = []

        snapshot = self.service.start(
            plan_build(),
            on_run_created=observed.append,
        )

        self.assertEqual(observed, [snapshot['run_id']])
        self.assertTrue(
            SyncRunStore(self.root, observed[0]).get_run()['status']
            in {RunStatus.PLANNED.value, RunStatus.COMPLETED.value}
        )

    def test_run_created_observer_failure_does_not_abort_execution(self):
        snapshot = self.service.start(
            plan_build(),
            on_run_created=lambda _run_id: (_ for _ in ()).throw(
                BrokenPipeError("closed stderr")
            ),
        )

        self.assertEqual(snapshot['run_status'], RunStatus.COMPLETED.value)
        self.assertEqual(self.backend.calls, 1)

    def test_derive_reports_the_new_run_identity(self):
        source = self.service.start(plan_build())
        observed: list[str] = []

        derived = self.service.derive(
            source['run_id'],
            plan_build(),
            on_run_created=observed.append,
        )

        self.assertEqual(observed, [derived['run_id']])
        self.assertNotEqual(derived['run_id'], source['run_id'])

    def test_client_token_reopens_without_second_provider_call(self):
        first = self.service.start(plan_build(), client_token='stable-token')
        second = self.service.start(plan_build(), client_token='stable-token')
        self.assertEqual(first['run_id'], second['run_id'])
        self.assertEqual(self.backend.calls, 1)
        self.assertFalse(second['changed'])

    def test_terminal_token_reopen_does_not_rebuild_frozen_artifact(self):
        live_content = {'value': 'frozen\n'}
        provider_calls = []

        def artifact_provider(_store):
            provider_calls.append(live_content['value'])
            return [{
                'kind': 'targets_json',
                'relative_path': 'targets.json',
                'content': live_content['value'],
                'schema_version': 1,
            }]

        service = SyncRunService(
            self.root,
            backend_factory=lambda _store: self.backend,
            derived_builder_factory=lambda _store: child_builder,
            freshness_reporter=lambda _store: dict(self.fresh),
            run_artifact_provider=artifact_provider,
            run_artifact_kinds=('targets_json',),
        )
        first = service.start(plan_build(), client_token='artifact-token')
        path = Path(first['artifacts']['targets_json'])
        calls_after_first = len(provider_calls)
        live_content['value'] = 'drifted\n'

        second = service.start(plan_build(), client_token='artifact-token')

        self.assertEqual(second['run_id'], first['run_id'])
        self.assertEqual(len(provider_calls), calls_after_first)
        self.assertEqual(path.read_text(encoding='utf-8'), 'frozen\n')

    def test_resume_checks_freshness_before_preserving_frozen_artifact(self):
        live_content = {'value': 'frozen\n'}
        provider_calls = []

        def artifact_provider(_store):
            provider_calls.append(live_content['value'])
            return [{
                'kind': 'targets_json',
                'relative_path': 'targets.json',
                'content': live_content['value'],
                'schema_version': 1,
            }]

        service = SyncRunService(
            self.root,
            backend_factory=lambda _store: self.backend,
            derived_builder_factory=lambda _store: child_builder,
            freshness_reporter=lambda _store: dict(self.fresh),
            run_artifact_provider=artifact_provider,
            run_artifact_kinds=('targets_json',),
        )
        current = plan_build()
        store, _created = SyncRunStore.bootstrap(
            self.root,
            build_run_id(),
            plan=current['plan'],
            requests=current['requests'],
        )
        service._ensure_run_artifacts(store)
        path = store.resolve_artifact_path('targets.json')
        live_content['value'] = 'drifted\n'
        calls_before_resume = len(provider_calls)
        self.fresh['resume_allowed'] = False

        with self.assertRaises(SyncRunError) as raised:
            service.resume(store.run_id)

        self.assertEqual(raised.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
        self.assertEqual(len(provider_calls), calls_before_resume)
        self.assertEqual(path.read_text(encoding='utf-8'), 'frozen\n')

        self.fresh['resume_allowed'] = True
        resumed = service.resume(store.run_id)
        self.assertEqual(resumed['run_status'], RunStatus.COMPLETED.value)
        self.assertEqual(path.read_text(encoding='utf-8'), 'frozen\n')

    def test_missing_token_always_creates_new_run(self):
        first = self.service.start(plan_build())
        second = self.service.start(plan_build(), client_token='   ')
        self.assertNotEqual(first['run_id'], second['run_id'])
        self.assertEqual(self.backend.calls, 2)

    def test_terminal_resume_only_repairs_artifacts(self):
        started = self.service.start(plan_build())
        resumed = self.service.resume(started['run_id'])
        self.assertEqual(resumed['run_status'], RunStatus.COMPLETED.value)
        self.assertEqual(self.backend.calls, 1)
        self.assertFalse(resumed['changed'])

    def test_derive_reuses_strictly_equal_validated_results_without_model_call(self):
        source = self.service.start(plan_build())
        derived = self.service.derive(source['run_id'], plan_build())
        self.assertNotEqual(derived['run_id'], source['run_id'])
        self.assertEqual(derived['run_status'], RunStatus.COMPLETED.value)
        self.assertEqual(self.backend.calls, 1)
        self.assertEqual(derived['progress']['attempts']['total'], 0)
        manifest = Path(derived['artifacts']['run_manifest_json']).read_text(
            encoding='utf-8'
        )
        self.assertIn(source['run_id'], manifest)

    def test_derive_lineage_refusal_never_redispatches_reusable_items(self):
        current = plan_build()
        current['requests'][0]['expected_ids'] = ['item-1', 'item-2']
        source, _created = SyncRunStore.bootstrap(
            self.root,
            build_run_id(),
            plan=current['plan'],
            requests=current['requests'],
        )
        owner = 'source-builder'
        source.acquire_lease(owner_token=owner)
        child = child_builder(
            current['requests'][0],
            ['item-2'],
            '--M-000000000000',
            LineageKind.MISSING_IDS,
        )
        attempt_id = source.prepare_attempt(request_id='req-1', owner_token=owner)
        source.dispatch_attempt(attempt_id=attempt_id, owner_token=owner)
        source.record_success(
            attempt_id=attempt_id,
            owner_token=owner,
            accepted_items={'item-1': {'translation': '一'}},
            derived_requests=[child],
        )
        child_attempt_id = source.prepare_attempt(
            request_id=child['request_id'],
            owner_token=owner,
        )
        source.dispatch_attempt(attempt_id=child_attempt_id, owner_token=owner)
        source.record_failure(
            attempt_id=child_attempt_id,
            owner_token=owner,
            error_category=ErrorCategory.AUTHENTICATION,
            error_reason_code='bad_credential',
        )
        source.finalize_run(owner_token=owner)
        source.release_lease(owner_token=owner)

        with (
            mock.patch.object(
                SyncRunStore,
                'lineage_budget_reason',
                return_value='root.max_derived_requests_exhausted',
            ),
            self.assertRaises(SyncRunError) as raised,
        ):
            self.service.derive(source.run_id, current)

        self.assertEqual(
            raised.exception.code,
            ErrorCode.SYNC_RUN_BUDGET_EXHAUSTED,
        )
        self.assertEqual(self.backend.calls, 0)
        target = SyncRunStore(self.root, raised.exception.safe_details['run_id'])
        self.assertEqual(target.get_run()['status'], RunStatus.FAILED.value)
        self.assertEqual(target.list_attempts(), [])

    def test_exclude_unknown_conflict_is_structured(self):
        current = plan_build()
        source, _created = SyncRunStore.bootstrap(
            self.root,
            build_run_id(),
            plan=current['plan'],
            requests=current['requests'],
        )
        owner = 'unknown-builder'
        source.acquire_lease(owner_token=owner)
        attempt_id = source.prepare_attempt(request_id='req-1', owner_token=owner)
        source.dispatch_attempt(attempt_id=attempt_id, owner_token=owner)
        source.mark_outcome_unknown(attempt_id=attempt_id, owner_token=owner)
        source.finalize_run(owner_token=owner)
        source.release_lease(owner_token=owner)

        with self.assertRaises(SyncRunError) as raised:
            self.service.derive(
                source.run_id,
                current,
                exclude_unknown=True,
            )

        self.assertEqual(
            raised.exception.code,
            ErrorCode.SYNC_RUN_OUTCOME_UNKNOWN,
        )
        self.assertEqual(raised.exception.safe_details['unknown_count'], 1)
        self.assertEqual(self.backend.calls, 0)

    def test_latest_ignores_legacy_preview_directory(self):
        started = self.service.start(plan_build())
        legacy = self.root / '20260826T120000.000000Z'
        legacy.mkdir(parents=True)
        (legacy / 'preview.json').write_text('{}', encoding='utf-8')
        self.assertEqual(find_latest_run(self.root), started['run_id'])
        latest = self.service.status(latest=True)
        self.assertEqual(latest['run_id'], started['run_id'])

    def test_freshness_refusal_happens_before_provider_call(self):
        self.fresh.update({
            'resume_allowed': False,
            'source': 'stale',
            'reasons': ['source_snapshot_changed'],
        })
        with self.assertRaises(SyncRunError) as ctx:
            self.service.start(plan_build())
        self.assertEqual(ctx.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
        self.assertEqual(self.backend.calls, 0)

    def test_queue_reserves_next_request_against_reported_spend(self):
        from execution.queue_execution import bind_queue_budget

        build = plan_build()
        build["plan"]["model_profile_snapshot"]["model"] = "gemini-3.1-flash-lite"
        first = build["requests"][0]
        first["generation_config"]["max_output_tokens"] = 24576
        build["requests"].append(dict(first, request_id="req-2", chunk_id="chunk-2",
                                      request_fingerprint="request-2", expected_ids=["item-2"]))
        self.service.default_policy = ExecutorPolicy.from_mapping({"max_in_flight": 1})
        from providers import batch_cost_estimate
        self.service.pricing_config = batch_cost_estimate.load_pricing_config({})
        bind_queue_budget(self.service, build["plan"], 1)
        with mock.patch.object(self.backend, "send", return_value=ProviderOutcome(
            accepted_items={"item-1": {"translation": "一"}}, usage_metadata={"actual_cost": 0.99},
        )) as send:
            snap = self.service.start(build)
        self.assertEqual(send.call_count, 1)
        self.assertTrue(snap["queue_cost_stop"])
        self.assertEqual(snap["progress"]["usage"]["actual_cost"], 0.99)

    def test_hard_cost_cap_requires_preflight_pricing(self):
        with self.assertRaises(SyncRunError) as ctx:
            self.service.start(
                plan_build(),
                policy=ExecutorPolicy.from_mapping({'max_estimated_cost': 1.0}),
            )
        self.assertEqual(ctx.exception.code, ErrorCode.SYNC_RUN_BUDGET_EXHAUSTED)
        self.assertEqual(list(self.root.glob('sync-run-v1-*')), [])

    def test_cost_preflight_factory_allows_run(self):
        service = SyncRunService(
            self.root,
            backend_factory=lambda _store: self.backend,
            derived_builder_factory=lambda _store: child_builder,
            reservation_factory=ReservationFactory(),
            freshness_reporter=lambda _store: dict(self.fresh),
        )
        result = service.start(
            plan_build(),
            policy=ExecutorPolicy.from_mapping({'max_estimated_cost': 1.0}),
        )
        self.assertEqual(result['run_status'], RunStatus.COMPLETED.value)


class ProductionBackendAdapterTests(unittest.TestCase):
    def test_one_call_result_is_validated_into_provider_outcome(self):
        calls = []

        def generate(request, timeout):
            calls.append((request['request_id'], timeout))
            return {
                'response_payload': {'id': 'response-1'},
                'parsed': {'translations': [
                    {'id': 'item-1', 'translation': '一'},
                    {'id': 'item-2', 'translation': '二'},
                ]},
                'usage_metadata': {'total_tokens': 3},
            }

        items = {
            'item-1': {'id': 'item-1', 'text': 'one'},
            'item-2': {'id': 'item-2', 'text': 'two'},
        }
        adapter = ProductionSyncBackendAdapter(
            generate,
            lambda _request, ids: [items[item_id] for item_id in ids],
        )
        request = plan_build()['requests'][0] | {'expected_ids': ['item-1', 'item-2']}
        result = adapter.send(request, attempt={}, timeout_seconds=30)
        self.assertEqual(calls, [('req-1', 30)])
        self.assertEqual(set(result.accepted_items), {'item-1', 'item-2'})
        self.assertEqual(result.normalized_payload['translations'][0]['id'], 'item-1')

    def test_empty_translation_is_never_accepted_as_success(self):
        adapter = ProductionSyncBackendAdapter(
            lambda _request, _timeout: {
                'parsed': {
                    'translations': [
                        {'id': 'item-1', 'translation': '   '}
                    ]
                }
            },
            lambda _request, _ids: [{'id': 'item-1', 'text': 'one'}],
            translation_validator=lambda _item, _translation: (True, 'OK'),
        )
        request = plan_build()['requests'][0]

        with self.assertRaises(ProviderFailure) as raised:
            adapter.send(request, attempt={}, timeout_seconds=30)

        self.assertEqual(
            raised.exception.category,
            ErrorCategory.INVALID_STRUCTURED_RESPONSE,
        )
        self.assertEqual(
            raised.exception.reason_code,
            'result_empty_translation',
        )

    def test_production_service_freezes_offline_targets_before_dispatch(self):
        class Context:
            plan_build = plan_build()
            routing_plan = object()
            route = object()

            @staticmethod
            def item_resolver(_request, ids):
                return [{'id': item_id, 'text': 'one'} for item_id in ids]

            @staticmethod
            def context_resolver(_request):
                return {}

            @staticmethod
            def validate_translation(_item, _translation):
                return True, 'OK'

            @staticmethod
            def validate_reused_translation(_item_id, payload):
                return bool(payload)

            @staticmethod
            def durable_targets_payload(*, run_id=''):
                return {
                    'schema_version': 1,
                    'run_id': run_id,
                    'plan_id': 'plan-1111111111111111',
                    'plan_fingerprint': 'b' * 16,
                    'files': {},
                    'chunks': [],
                }

        with tempfile.TemporaryDirectory() as tmp:
            service = build_production_sync_run_service(
                Path(tmp) / 'runs',
                Context(),
            )
            response = {
                'parsed': {
                    'translations': [{'id': 'item-1', 'translation': '一'}]
                },
                'usage_metadata': {'total_tokens': 1},
            }
            with mock.patch(
                'execution.sync_request.run_sync_request',
                return_value=response,
            ) as generate:
                snapshot = service.start(Context.plan_build)

            generate.assert_called_once()
            self.assertEqual(generate.call_args.kwargs['retry_attempts'], 1)
            self.assertFalse(
                generate.call_args.kwargs['allow_credential_rotation']
            )
            target_path = Path(snapshot['artifacts']['targets_json'])
            self.assertTrue(target_path.is_file())
            self.assertIn(snapshot['run_id'], target_path.read_text(encoding='utf-8'))
            self.assertEqual(snapshot['freshness']['source'], 'fresh')


if __name__ == '__main__':
    unittest.main()
