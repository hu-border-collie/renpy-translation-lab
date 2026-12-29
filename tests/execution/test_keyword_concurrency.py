"""Bounded concurrency, isolation, recovery, and reconciliation tests for sync keywords (#737)."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import gemini_translate_batch as batch
from execution.keyword_checkpoint import KeywordRequestUnknownError
from foundation.atomic_io import exclusive_file_lock, file_sha256
from providers.openai_compatible_sync_backend import OpenAICompatibleSyncBackend
from providers.sync_model_backend import SyncBackendError, SyncGenerationRequest


class KeywordConcurrencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.source = self.root / 'script.rpy'
        self.source.write_text('translate schinese strings:\n    old "Fixture"\n    new ""\n', encoding='utf-8')
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.stack.enter_context(mock.patch.object(batch.legacy, 'current_project_engine', return_value='renpy'))
        self.stack.enter_context(mock.patch.multiple(batch.legacy, BASE_DIR=str(self.root), TL_DIR=str(self.root)))
        self.stack.enter_context(mock.patch.object(batch, 'import_manifest_usage_best_effort'))
        self.plan = batch.model_profile.resolve_routing_plan(
            {'sync': {'backend': 'gemini', 'model': 'fixture-keyword-model'}}
        )
        self.chunks = [
            {
                'key': f'kw-{index}',
                'file_path': str(self.source),
                'file_rel_path': 'script.rpy',
                'chunk_index': index + 1,
                'context_past': [],
                'context_future': [],
                'items': [
                    {
                        'id': f'item-{index}',
                        'text': f'Term-{index}',
                        'file_rel_path': 'script.rpy',
                        'line_number': index + 1,
                        'line': index,
                        'start': 8,
                        'end': 15,
                        'prefix': '',
                        'quote': '"',
                    }
                ],
            }
            for index in range(6)
        ]
        self.rows = [
            {
                'key': chunk['key'],
                'request': {
                    'contents': [{'parts': [{'text': chunk['items'][0]['id']}]}],
                    'generationConfig': {'maxOutputTokens': 256},
                },
            }
            for chunk in self.chunks
        ]

    def _make_package(self, name: str, max_in_flight: int) -> tuple[Path, str]:
        pkg = self.root / name
        pkg.mkdir()
        manifest = batch.make_sync_manifest(
            package_dir=str(pkg),
            mode=batch.MANIFEST_MODE_KEYWORD_EXTRACTION,
            display_name=f'concurrency-{name}',
            chunks=self.chunks,
            request_rows=self.rows,
            settings={'keyword_max_in_flight': max_in_flight},
            routing_plan=self.plan,
            extra_fields={
                'keyword_checkpoint_version': 1,
                'keyword_settings': {'chunk_size': 1, 'max_candidates_per_chunk': 4, 'max_in_flight': max_in_flight},
                'keyword_source_files': {str(self.source): file_sha256(self.source)},
            },
        )
        return pkg, manifest

    def _make_response(self, item_id: str) -> dict:
        idx = item_id.split('-')[1]
        text = json.dumps({
            'candidates': [{
                'source': f'Term-{idx}',
                'suggested_target': f'词条-{idx}',
                'category': 'term',
                'confidence': 0.9,
                'evidence': item_id,
                'source_item_ids': [item_id],
            }],
            'chunk_summary': f'Summary {idx}',
            'summary_evidence_item_ids': [item_id],
        }, ensure_ascii=False)
        return {
            'response_text': text,
            'response_payload': {'candidates': [{'content': {'parts': [{'text': text}]}}]},
            'finish_reason': 'STOP',
            'usage_metadata': {'totalTokenCount': 10},
        }

    def test_serial_vs_concurrent_out_of_order_produces_identical_results(self) -> None:
        _, serial_manifest = self._make_package('serial', max_in_flight=1)
        _, concurrent_manifest = self._make_package('concurrent', max_in_flight=3)

        def serial_dispatch(request, *_args, **_kwargs):
            return self._make_response(request['contents'][0]['parts'][0]['text'])

        lock = threading.Lock()
        active = 0
        peak = 0

        def concurrent_dispatch(request, *_args, **_kwargs):
            nonlocal active, peak
            item_id = request['contents'][0]['parts'][0]['text']
            idx = int(item_id.split('-')[1])
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                # Reverse completion order so responses arrive out of order.
                time.sleep(0.01 * (6 - idx))
                return self._make_response(item_id)
            finally:
                with lock:
                    active -= 1

        with mock.patch.object(batch, 'run_sync_request', side_effect=serial_dispatch):
            m_serial = batch.execute_sync_request_rows(serial_manifest, self.rows)
        with mock.patch.object(batch, 'run_sync_request', side_effect=concurrent_dispatch):
            m_conc = batch.execute_sync_request_rows(concurrent_manifest, self.rows)

        self.assertLessEqual(peak, 3)
        self.assertGreaterEqual(peak, 2)
        self.assertEqual(m_conc['sync_summary']['max_in_flight'], 3)
        self.assertEqual(m_conc['sync_summary']['peak_in_flight'], peak)
        rows_serial = [json.loads(line) for line in Path(m_serial['result_jsonl_path']).read_text(encoding='utf-8').splitlines()]
        rows_conc = [json.loads(line) for line in Path(m_conc['result_jsonl_path']).read_text(encoding='utf-8').splitlines()]
        self.assertEqual([r['key'] for r in rows_conc], [r['key'] for r in rows_serial])
        self.assertEqual(
            [r['normalized_response'] for r in rows_conc],
            [r['normalized_response'] for r in rows_serial],
        )

    def test_interrupted_concurrent_attempt_requires_ack_and_reuses_completed(self) -> None:
        _, manifest_path = self._make_package('interrupt', max_in_flight=2)
        calls: list[str] = []
        lock = threading.Lock()

        def flaky(request, *_args, **_kwargs):
            item_id = request['contents'][0]['parts'][0]['text']
            with lock:
                calls.append(item_id)
            if item_id == 'item-1':
                time.sleep(0.03)
                raise KeyboardInterrupt
            time.sleep(0.01)
            return self._make_response(item_id)

        with mock.patch.object(batch, 'run_sync_request', side_effect=flaky):
            with self.assertRaises(KeyboardInterrupt):
                batch.execute_sync_request_rows(manifest_path, self.rows)

        with mock.patch.object(batch, 'run_sync_request') as dispatch:
            with self.assertRaises(KeywordRequestUnknownError):
                batch.sync_keyword_candidates(resume=manifest_path)
        dispatch.assert_not_called()

        # Cannot change concurrency on resume.
        with self.assertRaises(ValueError):
            batch.sync_keyword_candidates(resume=manifest_path, max_in_flight=4)

        replayed_calls: list[str] = []

        def recover(request, *_args, **_kwargs):
            item_id = request['contents'][0]['parts'][0]['text']
            replayed_calls.append(item_id)
            return self._make_response(item_id)

        with mock.patch.object(batch, 'run_sync_request', side_effect=recover):
            batch.sync_keyword_candidates(resume=manifest_path, retry_unknown=True)
        # item-0 already saved before interruption and must NOT be re-sent.
        self.assertNotIn('item-0', replayed_calls)
        self.assertIn('item-1', replayed_calls)

    def test_targeted_retry_obeys_another_workers_retry_after(self) -> None:
        self.rows = self.rows[:2]
        self.chunks = self.chunks[:2]
        _, path = self._make_package('retry-throttle', max_in_flight=2)
        both_started = threading.Barrier(2, timeout=5)
        limited = threading.Event()
        times = []
        delay = 0.4

        def dispatch(request, *_args, **_kwargs):
            item = request['contents'][0]['parts'][0]['text']
            if item == 'item-0':
                both_started.wait()
                times.append(time.monotonic())
                limited.set()
                raise SyncBackendError('rate_limit', retry_after_seconds=delay)
            if not limited.is_set():
                both_started.wait()
                limited.wait(timeout=5)
                return {'response_text': '{', 'response_payload': {}}
            times.append(time.monotonic())
            return self._make_response(item)

        with mock.patch.object(batch, 'run_sync_request', side_effect=dispatch):
            manifest = batch.execute_sync_request_rows(path, self.rows)
        self.assertEqual(len(times), 2)
        self.assertGreaterEqual(times[1] - times[0], delay)
        self.assertEqual(manifest['sync_summary']['rate_limit_events'], 1)
        self.assertEqual(manifest['sync_summary']['targeted_retry_requests'], 1)

    def test_rate_limit_with_retry_after_throttles_new_dispatches(self) -> None:
        _, manifest_path = self._make_package('throttle', max_in_flight=4)

        def rate_limit_first(request, *_args, **_kwargs):
            item_id = request['contents'][0]['parts'][0]['text']
            if item_id == 'item-0':
                raise SyncBackendError('rate_limit', retry_after_seconds=0.05)
            return self._make_response(item_id)

        with mock.patch.object(batch, 'run_sync_request', side_effect=rate_limit_first):
            manifest = batch.execute_sync_request_rows(manifest_path, self.rows)
        self.assertGreaterEqual(manifest['sync_summary']['rate_limit_events'], 1)
        self.assertEqual(manifest['sync_summary']['failed_request_count'], 1)

    def test_exclusive_lock_rejects_duplicate_concurrent_process(self) -> None:
        pkg, manifest_path = self._make_package('locked', max_in_flight=2)
        with (exclusive_file_lock(pkg / 'sync_keywords.lock'),
              mock.patch.object(batch, 'run_sync_request') as dispatch):
            with self.assertRaises(TimeoutError):
                batch.execute_sync_request_rows(manifest_path, self.rows)
        dispatch.assert_not_called()

    def test_interleaved_sse_streaming_stays_isolated(self) -> None:
        class _SseHandler(BaseHTTPRequestHandler):
            def log_message(self, _format, *_args):
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get('Content-Length') or '0')
                body = json.loads(self.rfile.read(length).decode('utf-8'))
                marker = body['messages'][0]['content']
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                parts = [
                    {'id': f'sse-{marker}', 'choices': [{'delta': {'content': '{"translations":[{"id":"'}}]},
                    {'id': f'sse-{marker}', 'choices': [{'delta': {'content': f'{marker}","translation":"ok-{marker}"' + '}]}'}}]},
                    {'id': f'sse-{marker}', 'choices': [{'delta': {}, 'finish_reason': 'stop'}]},
                ]
                for idx, chunk in enumerate(parts):
                    if idx == 1:
                        time.sleep(0.01)
                    self.wfile.write(f'data: {json.dumps(chunk)}\n\n'.encode('utf-8'))
                    self.wfile.flush()
                self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()

        server = ThreadingHTTPServer(('127.0.0.1', 0), _SseHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base_url = f'http://127.0.0.1:{server.server_address[1]}/v1'

        results: dict[str, dict] = {}
        lock = threading.Lock()

        def worker(marker: str) -> None:
            backend = OpenAICompatibleSyncBackend(
                provider='custom',
                base_url=base_url,
                credential_ref={'kind': 'none'},
                params={'stream': True},
            )
            res = backend.generate(SyncGenerationRequest(model='m', contents=marker))
            with lock:
                results[marker] = res.parsed

        threads = [threading.Thread(target=worker, args=(f'm{i}',)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        for i in range(4):
            marker = f'm{i}'
            self.assertEqual(results[marker], {'translations': [{'id': marker, 'translation': f'ok-{marker}'}]})


if __name__ == '__main__':
    unittest.main()
