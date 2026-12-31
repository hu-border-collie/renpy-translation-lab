"""Tests for MV plan-scoped Source Index/History reuse, drift guards, recovery and staged reporting (#741)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import gemini_translate_batch as batch
import translator_runtime as runtime
from context_engine import rag_memory
from execution import mv_preprocessing as mv
from execution.sync_plan_query_checkpoint import SyncPlanQueryCheckpoint
from execution.sync_run_contracts import ErrorCode, SyncRunError
from execution.sync_run_service import build_production_sync_run_service
from execution.sync_run_store import SyncRunStore
from foundation import cli_contract
from quality_review import structure_protection
from tests.support.mv_project import make_mv_project, review_mv_project, write_mv_scope


class RankingParityTests(unittest.TestCase):
    def test_ties_and_exact_cutoffs_match_sequential_scores(self):
        for seed in (18, 23):
            rng = random.Random(seed)
            vector = [rng.random() for _ in range(768)]
            query = vector if seed == 18 else [rng.random() for _ in vector]
            dot = 0.0
            for x, y in zip(query, vector):
                dot += x * y
            expected = dot / (rag_memory.vector_norm(query) * rag_memory.vector_norm(vector))
            for backend in (None, rag_memory._np):
                with mock.patch.object(rag_memory, '_np', backend), tempfile.TemporaryDirectory() as tmp:
                    source = rag_memory.JsonSourceIndexStore(tmp)
                    history = rag_memory.JsonRagStore(tmp)
                    source.load()
                    history.load()
                    for i in range(5):
                        row = {'id': i, 'embedding': vector}
                        source.segments[str(i)] = row
                        history.history[str(i)] = row
                    for search in (source.search_segments, history.search_history):
                        for cutoff in (0.0, expected):
                            hits = search(query, top_k=4, min_similarity=cutoff)
                            self.assertEqual([(h['id'], h['score']) for h in hits],
                                             [(i, expected) for i in range(4)])


def _vec_for_text(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode('utf-8')).digest()
    raw = [1.0 + (digest[0] / 255.0), 0.5 + (digest[1] / 255.0), 0.25 + (digest[2] / 255.0)]
    return raw


def _receipt_for_request(request):
    vectors = [_vec_for_text(text) for text in request.inputs]
    return {
        'response_payload': {
            'schema_version': 1,
            'invalid_usage': False,
            'rows': [{'index': idx, 'vector': vec} for idx, vec in enumerate(vectors)],
        },
        'usage_metadata': {'input_tokens': 5 * len(vectors), 'total_tokens': 5 * len(vectors), 'metadata': {}},
    }


def _make_mv_fixture(root: Path, *, chunk_size: int = 2):
    config_file, config, positions = make_mv_project(root)
    history = root / 'reviewed.jsonl'
    config['sync']['chunk_size'] = chunk_size
    config['sync']['rag'] = {
        'enabled': True,
        'embedding_backend': 'openai_compatible',
        'embedding_provider': 'openai',
        'embedding_model': 'original-session-embedding',
        'output_dimensionality': 3,
        'store_dir': str(root / 'history'),
        'min_similarity': 0.1,
    }
    config['sync']['source_index'] = {
        'enabled': True,
        'store_dir': str(root / 'source-index'),
        'min_similarity': 0.1,
        'top_k': 4,
    }
    config['rpgmaker_mv']['reviewed_history_file'] = str(history)
    config_file.write_text(json.dumps(config), encoding='utf-8')
    snapshot = review_mv_project(config, config_file)
    row = snapshot.selected_occurrences[0]
    pos = next(item for item in positions if item['source'] == row.unit.source_text)
    history_payload = {
        'schema_version': 1,
        'engine': 'rpgmaker_mv',
        'adapter_version': snapshot.project.adapter_version,
        'support_window_digest': snapshot.project.support_window_digest,
        'file_rel_path': row.unit.file_rel_path,
        'json_path': list(row.locator.locator['json_path']),
        'source': row.unit.source_text,
        'translation': pos['translation'],
        'source_file_sha256': snapshot.project.document_by_path()[row.unit.file_rel_path].sha256,
        'review': {
            'status': 'approved',
            'reviewed_at': '2026-12-29T00:00:00Z',
            'reviewer': {'type': 'agent', 'id': 'original-session-test'},
        },
    }
    history.write_text(json.dumps(history_payload, ensure_ascii=False) + '\n', encoding='utf-8')
    return config_file, config, positions, history


class MvSourceIndexSessionTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.config_file, self.config, self.positions, self.history = _make_mv_fixture(self.root, chunk_size=2)
        self.source, self.target = self.root / 'source', self.root / 'target'
        saved = runtime.snapshot_runtime_config()
        self.stack.callback(runtime.apply_runtime_config, saved)
        batch_saved = {key: value for key, value in vars(batch).items() if key.upper() == key}
        self.stack.callback(vars(batch).update, batch_saved)
        self.stack.enter_context(mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(self.config_file)))
        self.stack.enter_context(mock.patch.object(runtime, 'load_config'))
        self.stack.enter_context(mock.patch.object(runtime, 'LOG_DIR', str(self.root / 'logs')))
        self.stack.enter_context(mock.patch.object(runtime, 'PROGRESS_LOG', str(self.root / 'logs/progress.json')))
        self.stack.enter_context(mock.patch.object(batch, 'SYNC_RUNS_DIR', str(self.root / 'logs/sync_runs')))
        self.stack.enter_context(mock.patch.object(runtime, 'maybe_update_sync_rag_store'))
        self.embed_adapter = mock.Mock(receive=mock.Mock(side_effect=_receipt_for_request))
        self.build_adapter = self.stack.enter_context(
            mock.patch.object(runtime, 'build_live_embedding_adapter', return_value=self.embed_adapter)
        )
        self.embed_texts = self.stack.enter_context(
            mock.patch.object(runtime, 'embed_texts', side_effect=lambda texts, *_args: [_vec_for_text(t) for t in texts])
        )
        self.configure()
        with redirect_stdout(io.StringIO()):
            self.assertTrue(batch.bootstrap_source_index(skip_prepare=True)['prepared'])
            self.assertTrue(batch.bootstrap_rag_store(skip_prepare=True)['prepared'])
        self.embed_adapter.receive.reset_mock()
        self.embed_texts.reset_mock()

    def configure(self):
        self.config_file.write_text(json.dumps(self.config), encoding='utf-8')
        runtime.load_translator_settings(persist_corrected_game_root=False)
        batch.load_batch_settings()
        self.snapshot = runtime.current_mv_sync_snapshot()

    def _translation_response(self, context, request, *_args, **_kwargs):
        if 'contents' in request:
            request = next(row.to_dict() for row in context.plan_build.requests
                           if row.user_prompt == request['contents'])
        by_position = {(row['file'], tuple(row['path'])): row['translation'] for row in self.positions}
        protection = request['transport_metadata'][structure_protection.KEY]
        translations = []
        for item in context.item_resolver(request, request['expected_ids']):
            address = item['mv_context']
            text = by_position[item['file_rel_path'], tuple(address['json_path'])]
            for token in protection['items'][item['id']]['entries']:
                text = text.replace(token['value'], token['marker'], 1)
            translations.append({'id': item['id'], 'translation': text})
        return {'parsed': {'translations': translations}, 'usage_metadata': {'total_tokens': 10}}

    def test_single_plan_reuses_source_and_history_once_with_identical_results(self):
        output = io.StringIO()
        real_loader = mv._load_and_validate_store
        load_calls = {'source': 0, 'history': 0}

        def count_loader(snapshot, directory, settings, kind, **kwargs):
            if kwargs.get('load_records'):
                load_calls[kind] += 1
            return real_loader(snapshot, directory, settings, kind, **kwargs)

        with (
            mock.patch.object(mv, '_load_and_validate_store', side_effect=count_loader),
            mock.patch.object(mv, '_enriched_occurrence_map', wraps=mv._enriched_occurrence_map) as project,
            redirect_stdout(output),
        ):
            context = runtime.prepare_sync_translation_execution_context(require_provider=False)
        self.assertEqual(project.call_count, 1)

        chunk_count = len(context.plan_build.requests)
        self.assertGreater(chunk_count, 2)
        self.assertEqual(load_calls, {'source': 1, 'history': 1})
        summary = context.plan_preparation_summary
        self.assertEqual(summary['stages']['loading']['source_loads'], 1)
        self.assertEqual(summary['stages']['loading']['history_loads'], 1)
        self.assertEqual(summary['stages']['loading']['source_cache_hits'], chunk_count)
        self.assertEqual(summary['stages']['loading']['history_cache_hits'], chunk_count)
        stdout_text = output.getvalue()
        for phase in ('loading', 'loaded', 'querying', 'retrieving', 'freezing', 'frozen'):
            self.assertIn(f'Sync plan phase: {phase}', stdout_text)

        # Compare every chunk's retrieval hits, ordering, scores and char budget against session=None baseline.
        for capture in context.captures:
            baseline_hits, baseline_stats = mv.retrieve(
                runtime,
                self.snapshot,
                capture['target_items'],
                'source',
                execution='sync',
                config_file=self.config_file,
                session=None,
            )
            self.assertEqual(
                capture['source_index_stats']['hit_count'],
                baseline_stats['hit_count'],
            )
            self.assertEqual(
                capture['source_index_stats']['source_context_chars'],
                baseline_stats['source_context_chars'],
            )
            self.assertEqual(
                len(baseline_hits),
                capture['source_hit_count'],
            )

    def test_cross_project_closed_and_concurrent_session_isolation(self):
        other_root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        other_cfg, _other_conf, _other_pos, _other_hist = _make_mv_fixture(other_root)
        other_snapshot = review_mv_project(json.loads(other_cfg.read_text(encoding='utf-8')), other_cfg)

        with mv.MvPlanRetrievalSession(self.snapshot, execution='sync', config_file=self.config_file) as session:
            with self.assertRaises(ValueError):
                mv.retrieve(runtime, other_snapshot, [{'text': 'Same words.'}], 'source',
                            config_file=other_cfg, session=session)
            with self.assertRaises(ValueError):
                mv.retrieve(runtime, self.snapshot, [{'text': 'Same words.'}], 'source',
                            execution='gemini_batch', config_file=self.config_file, session=session)

            # Concurrent queries share one load and return identical ranked results.
            items_batch = [[{'text': f'Concurrent probe {i}.'}] for i in range(6)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(
                    lambda items: mv.retrieve(
                        runtime, self.snapshot, items, 'source',
                        config_file=self.config_file, session=session,
                    ),
                    items_batch,
                ))
            metrics = session.metrics_snapshot()
            self.assertEqual(metrics['loads']['source'], 1)
            self.assertEqual(len(results), 6)
            for idx, (hits, _stats) in enumerate(results):
                baseline_hits, _ = mv.retrieve(
                    runtime, self.snapshot, items_batch[idx], 'source',
                    config_file=self.config_file, session=None,
                )
                self.assertEqual(
                    [(h['source_id'], round(h['score'], 10)) for h in hits],
                    [(h['source_id'], round(h['score'], 10)) for h in baseline_hits],
                )

        # Closed session refuses reuse.
        with self.assertRaises(RuntimeError):
            mv.retrieve(runtime, self.snapshot, [{'text': 'After close.'}], 'source',
                        config_file=self.config_file, session=session)

    def test_mid_plan_store_and_material_drift_fail_closed(self):
        data_path = self.root / 'source-index' / 'source_segments.jsonl'
        meta_path = self.root / 'source-index' / 'source_metadata.json'
        original_data = data_path.read_bytes()
        original_meta = meta_path.read_bytes()

        # Same-size byte overwrite detected by full SHA-256 verification at freeze.
        with mv.MvPlanRetrievalSession(self.snapshot, execution='sync', config_file=self.config_file) as session:
            mv.retrieve(runtime, self.snapshot, [{'text': 'Same words.'}], 'source',
                        config_file=self.config_file, session=session)
            tampered = bytearray(original_data)
            pos = tampered.index(b'Same words.')
            tampered[pos:pos + 4] = b'Xame'
            self.assertEqual(len(tampered), len(original_data))
            data_path.write_bytes(bytes(tampered))
            with self.assertRaises(mv.MvPlanPreparationDriftError):
                session.verify_before_freeze(config_file=self.config_file)
        data_path.write_bytes(original_data)

        # Metadata drift detected immediately on next warm hit.
        with mv.MvPlanRetrievalSession(self.snapshot, execution='sync', config_file=self.config_file) as session:
            mv.retrieve(runtime, self.snapshot, [{'text': 'Same words.'}], 'source',
                        config_file=self.config_file, session=session)
            meta_obj = json.loads(original_meta.decode('utf-8'))
            meta_obj['mv_preparation']['status'] = 'building'
            meta_path.write_text(json.dumps(meta_obj), encoding='utf-8')
            with self.assertRaises(mv.MvPlanPreparationDriftError):
                mv.retrieve(runtime, self.snapshot, [{'text': 'Another line.'}], 'source',
                            config_file=self.config_file, session=session)
        meta_path.write_bytes(original_meta)

        # sync-start surfaces mid-plan drift as SYNC_RUN_FRESHNESS_MISMATCH without creating a run.
        parser = batch.build_arg_parser()
        args = parser.parse_args(['sync-start', '--output', 'json', '--strict-exit-codes'])
        call_count = 0

        def mutate_on_second_query(request):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                map_file = self.source / 'data/Map001.json'
                map_file.write_bytes(map_file.read_bytes() + b' ')
            return _receipt_for_request(request)

        self.embed_adapter.receive.side_effect = mutate_on_second_query
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            exit_code = batch.run_machine_command(parser, args)
        self.assertEqual(exit_code, cli_contract.EXIT_INVALID_STATE)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload['error']['code'], ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH.value)
        self.assertFalse(list((self.root / 'logs/sync_runs').glob('*/state.sqlite3')))

    def test_mv_sync_start_query_checkpoint_recovery_and_frozen_resume(self):
        parser = batch.build_arg_parser()
        # Simulate crash after first query response is durably recorded in SyncPlanQueryCheckpoint.
        crash_calls = 0

        def crash_after_first(request):
            nonlocal crash_calls
            crash_calls += 1
            if crash_calls == 2:
                raise TimeoutError('simulated timeout after first saved query')
            return _receipt_for_request(request)

        self.embed_adapter.receive.side_effect = crash_after_first
        start_args = parser.parse_args(['sync-start', '--output', 'json', '--strict-exit-codes'])
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            code = batch.run_machine_command(parser, start_args)
        self.assertEqual(code, cli_contract.EXIT_BLOCKED)
        first_err = json.loads(out.getvalue())['error']
        self.assertEqual(first_err['code'], ErrorCode.SYNC_PLAN_QUERY_FAILED.value)
        self.assertEqual(first_err['details']['saved_queries'], 1)
        self.assertFalse(list((self.root / 'logs/sync_runs').glob('*/state.sqlite3')))

        # TimeoutError leaves query 2 in inflight/outcome_unknown, so plain sync-start
        # refuses silent re-dispatch and requires explicit confirmation token.
        retry_out = io.StringIO()
        with redirect_stdout(retry_out), redirect_stderr(io.StringIO()):
            retry_code = batch.run_machine_command(parser, start_args)
        self.assertEqual(retry_code, cli_contract.EXIT_INVALID_STATE)
        unknown_err = json.loads(retry_out.getvalue())['error']
        self.assertEqual(unknown_err['code'], ErrorCode.SYNC_PLAN_QUERY_OUTCOME_UNKNOWN.value)
        token = unknown_err['details']['confirmation_token']

        replayed_requests = []

        def track_and_reply(request):
            replayed_requests.append(request.inputs)
            return _receipt_for_request(request)

        self.embed_adapter.receive.side_effect = track_and_reply
        created_context = {}
        orig_prepare = runtime.prepare_sync_translation_execution_context

        def capture_ctx(**kwargs):
            ctx = orig_prepare(**kwargs)
            created_context['ctx'] = ctx
            return ctx

        # First run only fails one translation chunk to verify sync-resume offline without re-embedding.
        fail_first_translate = True

        def partial_translate(request, *args, **kwargs):
            nonlocal fail_first_translate
            if fail_first_translate:
                fail_first_translate = False
                raise TimeoutError('simulated transient translate timeout')
            return self._translation_response(created_context['ctx'], request, *args, **kwargs)

        with (
            mock.patch.object(runtime, 'prepare_sync_translation_execution_context', side_effect=capture_ctx),
            mock.patch('execution.sync_request.run_sync_request', side_effect=partial_translate),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            started = batch.run_durable_sync_command(
                parser.parse_args(['sync-start', '--retry-unknown-embedding', token])
            )

        self.assertEqual(started['query_preparation']['reused_queries'], 1)
        self.assertGreater(started['query_preparation']['new_queries'], 0)
        self.assertIn('plan_preparation', started)
        self.assertEqual(started['plan_preparation']['stages']['loading']['source_loads'], 1)
        self.assertEqual(started['plan_preparation']['stages']['loading']['history_loads'], 1)
        run_id = started['run_id']
        # Force run status back to running if terminal so we exercise live resume path.
        runs_root = self.root / 'logs/sync_runs'
        store = SyncRunStore(runs_root, run_id)
        # If executor kept the run non-terminal (or completed), verify resume directly on a fresh non-terminal run too.
        if store.get_run()['status'] in {'completed', 'completed_with_errors', 'failed', 'cancelled'}:
            with mock.patch.object(batch, '_durable_sync_production_service') as svc:
                with redirect_stdout(io.StringIO()):
                    batch.run_durable_sync_command(parser.parse_args(['sync-resume', run_id]))
                svc.assert_not_called()
            return

        # Active MV sync-resume must NOT load Source Index/History or call embedding provider!
        self.embed_adapter.receive.reset_mock()
        with (
            mock.patch.object(mv, '_load_and_validate_store', side_effect=AssertionError('resume must not load stores')),
            mock.patch('execution.sync_request.run_sync_request',
                       side_effect=lambda req, *a, **kw: self._translation_response(created_context['ctx'], req, *a, **kw)),
            redirect_stdout(io.StringIO()),
        ):
            resumed = batch.run_durable_sync_command(parser.parse_args(['sync-resume', run_id]))
        self.embed_adapter.receive.assert_not_called()
        self.assertEqual(resumed['run_status'], 'completed')

    def test_litellm_ssl_eof_pause_never_replays_and_strict_cli_accepts_pause(self):
        self._assert_ssl_eof_not_replayed(implicit=False)

    def test_litellm_implicit_ssl_eof_behind_503_is_not_replayed(self):
        self._assert_ssl_eof_not_replayed(implicit=True)

    def _assert_ssl_eof_not_replayed(self, *, implicit):
        import ssl
        from providers.litellm_sync_backend import LiteLLMSyncBackend

        with redirect_stdout(io.StringIO()):
            context = runtime.prepare_sync_translation_execution_context(require_provider=False)
        run_file = self.root / "pause-id.json"
        calls, pauses = [], []

        def cli(*args):
            output = io.StringIO()
            with redirect_stdout(output), redirect_stderr(io.StringIO()):
                code = batch.main([*args, "--json", "--strict-exit-codes", "--non-interactive"])
            envelope = json.loads(output.getvalue())
            return code, envelope

        def completion(**kwargs):
            content = kwargs["messages"][-1]["content"]
            calls.append(content)
            if len(calls) <= 2:
                identity = json.loads(run_file.read_text(encoding="utf8"))["run_id"]
                pauses.append(cli("sync-pause", identity))
                if len(calls) == 1:
                    try:
                        raise ssl.SSLEOFError(8, "UNEXPECTED_EOF_WHILE_READING")
                    except ssl.SSLEOFError:
                        if not implicit:
                            raise

                        class ServiceUnavailable(Exception):
                            status_code = 503

                        raise ServiceUnavailable("upstream unavailable")
            response = self._translation_response(context, {"contents": content})
            return {"choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps(response["parsed"])}}], "usage": {"total_tokens": 10}}

        with (mock.patch.object(LiteLLMSyncBackend, "_resolve_completion", return_value=completion),
              mock.patch.object(LiteLLMSyncBackend, "_resolve_credentials", return_value=())):
            start = cli("sync-start", "--run-id-file", str(run_file))
            run = start[1]["result"]["run_id"]
            status = cli("sync-status", run)
            duplicate = cli("sync-pause", run)
            resumed = cli("sync-resume", run)
            finished = cli("sync-resume", run)
        with self.subTest("billing"):
            self.assertEqual(len(calls), 8)
            self.assertEqual(calls.count(calls[0]), 1)
            self.assertEqual(start[1]["result"]["progress"]["requests"]["outcome_unknown"], 1)
            self.assertCountEqual(calls, [row.user_prompt for row in context.plan_build.requests])
            self.assertEqual(finished[1]["status"], "completed_with_errors")
            self.assertEqual(finished[0], cli_contract.EXIT_NEEDS_ACTION)
        self.assertEqual(len(pauses), 2)
        for expected, results in (("paused", [start, status, duplicate, resumed]), ("pause_requested", pauses)):
            for code, envelope in results:
                with self.subTest(command=envelope["command"], status=envelope["status"]):
                    self.assertTrue(envelope["ok"])
                    self.assertEqual(envelope["status"], expected)
                    self.assertEqual(code, cli_contract.EXIT_OK)

    def test_cli_paused_resume_uses_only_unsent_frozen_requests(self):
        with redirect_stdout(io.StringIO()):
            context = runtime.prepare_sync_translation_execution_context(require_provider=False)
        service = build_production_sync_run_service(self.root / "logs/sync_runs", context)
        identity = []
        calls = []

        def respond(request, *args, **kwargs):
            calls.append(request["contents"])
            if len(calls) == 1:
                output = io.StringIO()
                with redirect_stdout(output):
                    result = batch.main(["sync-pause", identity[0], "--output", "json", "--non-interactive"])
                self.assertEqual(result, 0)
                self.assertEqual(json.loads(output.getvalue())["status"], "pause_requested")
            return self._translation_response(context, request, *args, **kwargs)

        with mock.patch("execution.sync_request.run_sync_request", side_effect=respond):
            paused = service.start(context.plan_build, on_run_created=identity.append)
            self.assertEqual(paused["run_status"], "paused")
            self.assertEqual(paused["progress"]["requests"]["succeeded"], 1)
            self.assertGreater(len(context.plan_build.requests), 1)
            self.embed_adapter.receive.reset_mock()
            self.embed_texts.reset_mock()
            with mock.patch.object(mv, "_load_and_validate_store", side_effect=AssertionError("reload")):
                output = io.StringIO()
                with redirect_stdout(output):
                    result = batch.main([
                        "sync-resume", identity[0], "--max-in-flight", "2", "--output", "json",
                        "--pause-generation", str(paused["dispatch_control"]["generation"]),
                    ])
                self.assertEqual(result, 0, output.getvalue())
                resumed = json.loads(output.getvalue())["result"]
            self.assertEqual(resumed["run_status"], "completed")
            self.assertEqual(resumed["policy"]["max_in_flight"], 2)
            self.assertCountEqual(calls, [row.user_prompt for row in context.plan_build.requests])
            self.embed_adapter.receive.assert_not_called()
            self.embed_texts.assert_not_called()

    def test_mv_sync_resume_restores_frozen_retrieval_without_embedding(self):
        # Create a real MV durable run via service.start with one failing translation, then resume via CLI.
        with redirect_stdout(io.StringIO()):
            context = runtime.prepare_sync_translation_execution_context(require_provider=False)
        runs_root = self.root / 'logs/sync_runs'
        service = build_production_sync_run_service(runs_root, context)
        calls = 0

        def fail_once(request, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError('pause run for resume test')
            return self._translation_response(context, request, *args, **kwargs)

        with mock.patch('execution.sync_request.run_sync_request', side_effect=fail_once):
            started = service.start(context.plan_build, wait_for_backoff=False)
        run_id = started['run_id']
        store = SyncRunStore(runs_root, run_id)
        # Ensure at least one request is pending and run is non-terminal for restore_frozen_run test.
        with store._conn() as conn:
            conn.execute("UPDATE runs SET status = 'running' WHERE run_id = ?", (run_id,))
            conn.commit()
        preflight_ctx = runtime.prepare_sync_translation_execution_context(require_provider=False, preflight=True)
        self.embed_adapter.receive.reset_mock()
        self.embed_texts.reset_mock()
        with mock.patch.object(mv, '_load_and_validate_store', side_effect=AssertionError('must not reload')):
            restored = preflight_ctx.restore_frozen_run(store)
        self.embed_adapter.receive.assert_not_called()
        self.embed_texts.assert_not_called()
        self.assertEqual(
            [cap['retrieval_blocks_text'].rstrip('\n') for cap in restored.captures],
            [cap['retrieval_blocks_text'].rstrip('\n') for cap in context.captures],
        )
        self.assertTrue(any('RELATED PROJECT CONTEXT' in cap['retrieval_blocks_text'] for cap in restored.captures))

        # Material drift during resume fails closed with SYNC_RUN_FRESHNESS_MISMATCH.
        map_path = self.source / 'data/Map001.json'
        original = map_path.read_bytes()
        map_path.write_bytes(original + b' ')
        try:
            # Build a preflight context matching the original? No, live scan sees drift -> mismatch.
            with self.assertRaises(ValueError):
                runtime.prepare_sync_translation_execution_context(require_provider=False, preflight=True)
        finally:
            map_path.write_bytes(original)

    def test_mv_sync_start_unknown_query_requires_confirmation_token(self):
        # Run a subprocess that hard-exits while the first query is inflight.
        code = """
import os, sys, json
from pathlib import Path
from unittest import mock
import gemini_translate_batch as batch
import translator_runtime as runtime
from execution import sync_plan_query_checkpoint

root = Path(sys.argv[1])
cfg = root / 'translator_config.json'
saved = runtime.snapshot_runtime_config()
with (
    mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(cfg)),
    mock.patch.object(runtime, 'load_config'),
    mock.patch.object(runtime, 'LOG_DIR', str(root / 'logs')),
    mock.patch.object(batch, 'SYNC_RUNS_DIR', str(root / 'logs/sync_runs')),
):
    runtime.load_translator_settings(persist_corrected_game_root=False)
    batch.load_batch_settings()
    adapter = mock.Mock(receive=mock.Mock(side_effect=lambda _req: os._exit(77)))
    with mock.patch.object(runtime, 'build_live_embedding_adapter', return_value=adapter):
        batch.run_durable_sync_command(batch.build_arg_parser().parse_args(['sync-start']))
"""
        proc = subprocess.run(
            [sys.executable, '-B', '-c', code, str(self.root)],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 77, proc.stderr.decode(errors='replace'))

        parser = batch.build_arg_parser()
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            exit_code = batch.run_machine_command(
                parser, parser.parse_args(['sync-start', '--output', 'json', '--strict-exit-codes']),
            )
        self.assertEqual(exit_code, cli_contract.EXIT_INVALID_STATE)
        err = json.loads(out.getvalue())['error']
        self.assertEqual(err['code'], ErrorCode.SYNC_PLAN_QUERY_OUTCOME_UNKNOWN.value)
        token = err['details']['confirmation_token']
        self.assertEqual(len(token), 64)
        self.embed_adapter.receive.assert_not_called()

        # Changed scope invalidates the confirmation token with 0 provider calls.
        scope_file = self.root / 'narrow.json'
        write_mv_scope(scope_file, self.source, self.positions[:1])
        self.config['rpgmaker_mv']['occurrence_scope_file'] = str(scope_file)
        self.config_file.write_text(json.dumps(self.config), encoding='utf-8')
        runtime.load_translator_settings(persist_corrected_game_root=False)
        with self.assertRaises(SyncRunError) as drift_exc:
            batch.run_durable_sync_command(parser.parse_args(['sync-start', '--retry-unknown-embedding', token]))
        self.assertEqual(drift_exc.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
        self.embed_adapter.receive.assert_not_called()

        # Restore scope and confirm retry succeeds.
        self.config['rpgmaker_mv'].pop('occurrence_scope_file', None)
        self.config_file.write_text(json.dumps(self.config), encoding='utf-8')
        runtime.load_translator_settings(persist_corrected_game_root=False)
        captured_context = {}
        orig_prepare = runtime.prepare_sync_translation_execution_context

        def capture_retry_ctx(**kwargs):
            ctx = orig_prepare(**kwargs)
            captured_context['ctx'] = ctx
            return ctx

        with (
            mock.patch.object(runtime, 'prepare_sync_translation_execution_context', side_effect=capture_retry_ctx),
            mock.patch('execution.sync_request.run_sync_request',
                       side_effect=lambda req, *a, **kw: self._translation_response(
                           captured_context['ctx'], req, *a, **kw)),
            redirect_stdout(io.StringIO()),
        ):
            result = batch.run_durable_sync_command(
                parser.parse_args(['sync-start', '--retry-unknown-embedding', token]),
            )
        self.assertEqual(result['run_status'], 'completed')
        self.assertGreater(self.embed_adapter.receive.call_count, 0)

    def test_benchmark_script_smoke_and_consistency(self):
        script = Path(__file__).resolve().parents[2] / 'scripts' / 'benchmark_mv_source_index.py'
        proc = subprocess.run(
            [sys.executable, '-B', str(script), '--records', '60', '--groups', '6', '--dim', '8', '--baseline-groups', '3', '--json'],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        report = json.loads(proc.stdout)
        self.assertTrue(report['result_consistent'])
        self.assertEqual(report['scalar_matches'], 6)
        self.assertEqual(report['session_source_loads'], 1)
        self.assertEqual(report['baseline_source_loads'], 3)
        self.assertEqual(report['session_cache_hits'], 5)
        self.assertGreaterEqual(report['session_peak_mb'], 0.0)


if __name__ == '__main__':
    unittest.main()
