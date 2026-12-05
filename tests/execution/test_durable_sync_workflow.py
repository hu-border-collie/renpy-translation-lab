# -*- coding: utf-8 -*-
"""End-to-end offline check/preview/apply coverage for issue #347 P5."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from context_engine.embedding_backend import EmbeddingBackendError, EmbeddingErrorCategory, EmbeddingUsage
from execution.durable_sync_executor import ProviderOutcome, TranslationPlanDerivedRequestBuilder
import gemini_translate_batch as batch
from execution.sync_run_contracts import ErrorCode, SyncRunError, build_run_id, canonical_json
from execution.sync_run_service import SyncRunService, build_production_sync_run_service
from execution.sync_run_store import SyncRunStore
from execution import sync_request
from execution.sync_response_checkpoint import write_record
from foundation import cli_contract
from quality_review import structure_protection
import translator_runtime as runtime


class _Backend:
    def send(self, request, *, attempt, timeout_seconds):
        return ProviderOutcome(
            accepted_items={
                item_id: {'translation': '你好'}
                for item_id in request.get('expected_ids') or []
            },
            normalized_payload={
                'translations': [
                    {'id': item_id, 'translation': '你好'}
                    for item_id in request.get('expected_ids') or []
                ]
            },
            usage_metadata={'total_tokens': 2},
        )

    def cancel(self, *, attempt):
        return False


def _runtime_fixture(root, *, rag_enabled=False):
    tl_dir = root / 'game' / 'tl' / 'schinese'
    log_dir = root / 'logs'
    config = root / 'translator_config.json'
    config.write_text('{}\n', encoding='utf-8')
    return mock.patch.multiple(
        runtime, BASE_DIR=str(root), TL_DIR=str(tl_dir), TL_SUBDIR='game/tl/schinese',
        LOG_DIR=str(log_dir), PROGRESS_LOG=str(log_dir / 'progress.json'),
        TRANSLATOR_CONFIG=str(config), GLOSSARY_FILE='',
        SYNC_BACKEND='litellm', MODELS=['openai/test-model'], CURRENT_MODEL_INDEX=0,
        PREP_ENABLED=False, INCLUDE_FILES=[], INCLUDE_PREFIXES=[], SYNC_RAG_ENABLED=rag_enabled,
        SYNC_STORY_MEMORY_ENABLED=False, SYNC_RAG_UPDATE_ON_SUCCESS=True,
        SYNC_RAG_STORE_DIR=str(root / 'rag'), SYNC_RAG_OUTPUT_DIMENSIONALITY=3,
        SYNC_RAG_SEGMENT_LINES=1, _SYNC_RAG_STORE=None, MODEL_ROUTING_CONFIG=None,
        load_config=mock.DEFAULT, load_translator_settings=mock.DEFAULT, load_glossary=mock.DEFAULT,
    )


def _start_run(root):
    run_root = root / 'logs' / 'sync_runs'
    context = runtime.prepare_sync_translation_execution_context(
        require_provider=False
    )

    def artifacts(store):
        payload = context.durable_targets_payload(run_id=store.run_id)
        return [{
            'kind': 'targets_json',
            'relative_path': 'targets.json',
            'content': canonical_json(payload) + '\n',
            'schema_version': 1,
        }]

    service = SyncRunService(
        run_root,
        backend_factory=lambda _store: _Backend(),
        derived_builder_factory=lambda _store: (
            TranslationPlanDerivedRequestBuilder(
                context.item_resolver,
                context_resolver=context.context_resolver,
            )
        ),
        freshness_reporter=lambda _store: {
            'resume_allowed': True,
            'source': 'fresh',
            'profile': 'fresh',
            'config': 'fresh',
            'reasons': [],
        },
        reuse_validator=context.validate_reused_translation,
        run_artifact_provider=artifacts,
        run_artifact_kinds=('targets_json',),
    )
    started = service.start(context.plan_build)
    return SyncRunStore(run_root, started['run_id'])


@contextmanager
def _query_start_runtime(root):
    with (
        _runtime_fixture(root, rag_enabled=True),
        mock.patch.multiple(
            runtime, MAX_ITEMS=1, SYNC_SOURCE_INDEX_ENABLED=True,
            SYNC_RAG_EMBEDDING_BACKEND='gemini',
            SYNC_SOURCE_INDEX_STORE_DIR=str(root / 'source_index'), _SYNC_SOURCE_INDEX_STORE=None,
            SYNC_PROJECT_ANALYSIS_INJECT_PUBLISHED_BRIEF=False,
        ),
        mock.patch.object(batch, 'load_batch_settings'),
    ):
        yield


def _saved_query_receipt(_request):
    return {
        'response_payload': {
            'schema_version': 1,
            'rows': [{'index': 0, 'vector': [1.0, 0.0, 0.0]}],
            'invalid_usage': False,
        },
        'usage_metadata': EmbeddingUsage(input_tokens=3, total_tokens=3).to_dict(),
    }


class DurableSyncWorkflowTests(unittest.TestCase):
    def test_preflight_keeps_exact_translation_override_in_pending_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = self._resume_fixture(root)
            source.write_text('    "North Gate"\n    "north gate"\n', encoding='utf-8')
            with (
                _runtime_fixture(root),
                mock.patch.multiple(
                    runtime, PRESERVE_TERMS=['North Gate'], NORMALIZE_TRANSLATION_MAP={'north gate': '北门'},
                    NON_TRANSLATABLE_EXACT=set(), GLOSSARY_CASE_SENSITIVE={},
                ),
            ):
                self.assertTrue(runtime.is_non_translatable('North Gate'))
                self.assertFalse(runtime.is_non_translatable('north gate'))
                context = runtime.prepare_sync_translation_execution_context(
                    preflight=True, require_provider=False,
                )
            request, = context.plan_build.requests
            self.assertEqual(len(request.expected_ids), 1)
            self.assertIn('north gate -> 北门', request.user_prompt)

    def test_preflight_keeps_exact_translation_override_with_outer_punctuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = self._resume_fixture(root)
            translatable = ('credits', 'credits.', 'credits)', '(credits)')
            preserved = ('Credits', '(Credits)', '[credits]')
            source.write_text(''.join(f'    "{line}"\n' for line in (*translatable, *preserved)), encoding='utf-8')
            with (
                _runtime_fixture(root),
                mock.patch.multiple(
                    runtime, PRESERVE_TERMS=['Credits'], NORMALIZE_TRANSLATION_MAP={'credits': '积分'},
                    NON_TRANSLATABLE_EXACT=set(), GLOSSARY_CASE_SENSITIVE={},
                ),
            ):
                for line in preserved:
                    self.assertTrue(runtime.is_non_translatable(line), line)
                context = runtime.prepare_sync_translation_execution_context(
                    preflight=True, require_provider=False,
                )
            request, = context.plan_build.requests
            target_text = request.user_prompt.rsplit('TARGET:\n', 1)[1]
            rows = json.JSONDecoder().raw_decode(target_text)[0]
            self.assertEqual([row['text'] for row in rows], list(translatable))

    def test_preflight_matches_punctuated_glossary_key_before_stripping_wrappers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = self._resume_fixture(root)
            source.write_text('    "North Gate"\n    "(North Gate)"\n    "(North Gate!)"\n', encoding='utf-8')
            with (
                _runtime_fixture(root),
                mock.patch.multiple(
                    runtime, PRESERVE_TERMS=['North Gate'], NORMALIZE_TRANSLATION_MAP={'North Gate!': '北门！'},
                    NON_TRANSLATABLE_EXACT=set(), GLOSSARY_CASE_SENSITIVE={},
                ),
            ):
                context = runtime.prepare_sync_translation_execution_context(
                    preflight=True, require_provider=False,
                )
            request, = context.plan_build.requests
            target_text = request.user_prompt.rsplit('TARGET:\n', 1)[1]
            rows = json.JSONDecoder().raw_decode(target_text)[0]
            self.assertEqual([row['text'] for row in rows], ['(North Gate!)'])
            self.assertIn('North Gate! -> 北门！', request.user_prompt)

    def test_preflight_protects_asset_filenames_that_contain_a_glossary_term(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = self._resume_fixture(root)
            protected = (
                'Credits.png', 'credits.ogg', 'images/Credits.png', 'audio/menu/credits.ogg',
                'https://example.org/credits', 'images/End Credits.png', 'audio/menu/End Credits.ogg',
                r'images\End Credits.png', r'C:\Credits.png', '{i}images/End Credits.png{/i}',
                './images/End Credits.png', '../images/End Credits.png', 'images/ui.v2/End Credits.png',
                'images/End Credits v1.2.png', r'..\images\ui.v2\End Credits.png',
            )
            translatable = (
                'credits.', 'credits)', '(credits)', 'We still have credits.',
                'Please open End Credits.png', 'Stop. Open images/End Credits.png',
                'Open images/End Credits.png', 'Open End Credits.png first.', 'Check images/End Credits.png.',
                'End Credits.png', 'Art Assets/End Credits.PNG', 'images/Stop. Open End Credits.png',
                'Stop./End Credits.png', 'images/End Credits, please.png', 'images/End Credits.unknown',
            )
            source.write_text(''.join(f'    {json.dumps(line)}\n' for line in (*protected, *translatable)),
                              encoding='utf-8')
            with (
                _runtime_fixture(root),
                mock.patch.multiple(
                    runtime, PRESERVE_TERMS=[], NORMALIZE_TRANSLATION_MAP={'credits': '积分'},
                    NON_TRANSLATABLE_EXACT=set(), GLOSSARY_CASE_SENSITIVE={},
                ),
            ):
                context = runtime.prepare_sync_translation_execution_context(
                    preflight=True, require_provider=False,
                )
            request, = context.plan_build.requests
            target_text = request.user_prompt.rsplit('TARGET:\n', 1)[1]
            rows = json.JSONDecoder().raw_decode(target_text)[0]
            self.assertEqual([row['text'] for row in rows], list(translatable))

    def test_preflight_lets_glossary_override_roman_numeral_heuristics_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = self._resume_fixture(root)
            protected = (
                'IV', 'XII', '123', '12.5%', '...', 'credits@example.org', 'mailto:credits@example.org',
                'www.example.org/credits', 'ftp://example.org/credits',
                '[credits]', '{w}', '%(credits)d', 'credits_id', '_credits', '$credits',
            )
            translatable = ('Mimic', 'Mild', 'mild')
            source.write_text(''.join(f'    "{line}"\n' for line in (*protected, *translatable)), encoding='utf-8')
            with (
                _runtime_fixture(root),
                mock.patch.multiple(
                    runtime, PRESERVE_TERMS=[], NON_TRANSLATABLE_EXACT=set(), GLOSSARY_CASE_SENSITIVE={},
                    NORMALIZE_TRANSLATION_MAP={
                        'Mimic': '宝箱怪', 'Mild': '温和', 'credits': '积分', 'credits_id': '积分标识',
                        '_credits': '积分', '123': '编号',
                    },
                    ALLOW_SINGLE_WORD_TRANSLATION=False,
                ),
            ):
                context = runtime.prepare_sync_translation_execution_context(
                    preflight=True, require_provider=False,
                )
            request, = context.plan_build.requests
            target_text = request.user_prompt.rsplit('TARGET:\n', 1)[1]
            rows = json.JSONDecoder().raw_decode(target_text)[0]
            self.assertEqual([row['text'] for row in rows], list(translatable))
            self.assertIn('Mimic -> 宝箱怪', request.user_prompt)
            self.assertIn('Mild -> 温和', request.user_prompt)

    def _resume_fixture(self, root):
        tl_dir = root / 'game' / 'tl' / 'schinese'
        tl_dir.mkdir(parents=True)
        source = tl_dir / 'script.rpy'
        source.write_text(
            '    "Hello one"\n    "Hello two"\n    "Hello three [name]"\n    "Hello four"\n',
            encoding='utf-8',
        )
        return source

    def _generate_resume_translation(self, payload, *_args, limit=None, **_kwargs):
        target_text = payload['contents'].rsplit('TARGET:\n', 1)[1]
        targets = json.JSONDecoder().raw_decode(target_text)[0][:limit]
        response = {'translations': [
            {'id': item['id'], 'translation': '译文' + ''.join(
                structure_protection.MARKER.findall(item['text']),
            )}
            for item in targets
        ]}
        return {'response_text': json.dumps(response, ensure_ascii=False),
                'response_payload': response, 'usage_metadata': {'total_tokens': 2}}

    def test_sync_start_recovers_query_after_process_exit_without_publishing_partial_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = self._resume_fixture(root)
            original = b'    "First query"\n    "Second query"\n'
            source.write_bytes(original)
            with _query_start_runtime(root):
                store = runtime.get_sync_rag_store()
                store.set_embedding_identity(runtime.current_sync_embedding_settings().document_identity())
                store.upsert_history([{
                    'memory_id': 'query-test', 'source_text': 'Saved reference',
                    'translated_text': '参考', 'embedding': [1.0, 0.0, 0.0],
                }])
                runtime.get_sync_source_index_store().upsert_segments([{
                    'source_id': 'source-test', 'source_text': 'Saved source segment',
                    'file_rel_path': 'script.rpy', 'embedding': [1.0, 0.0, 0.0],
                    'embedding_metadata': {
                        'embedding_model': runtime.SYNC_RAG_EMBEDDING_MODEL,
                        'embedding_task_type': runtime.SYNC_RAG_DOCUMENT_TASK_TYPE,
                        'embedding_dim': 3,
                    },
                }])
            child = subprocess.run(
                [sys.executable, '-B', '-c', """
import os
import sys
from argparse import Namespace
from pathlib import Path
from unittest import mock
from tests.execution.test_durable_sync_workflow import _query_start_runtime, _saved_query_receipt, batch, runtime
from execution import sync_request

def dispatch(request):
    if 'Second query' in request.inputs[0]:
        os._exit(73)
    return _saved_query_receipt(request)

with (_query_start_runtime(Path(sys.argv[1])),
      mock.patch.object(runtime, 'build_live_embedding_adapter', return_value=mock.Mock(receive=dispatch)),
      mock.patch.object(sync_request, 'run_sync_request', side_effect=AssertionError('early translation'))):
    batch.run_durable_sync_command(Namespace(command='sync-start'))
""", str(root)], cwd=Path(__file__).resolve().parents[2], capture_output=True, timeout=30,
            )
            self.assertEqual(child.returncode, 73, child.stderr.decode(errors='replace'))
            run_root = root / 'logs' / 'sync_runs'
            self.assertFalse(list(run_root.glob('*/state.sqlite3')))
            attempt_files = list(run_root.glob('.plan-preparation/*/query_checkpoint/attempts/*.json'))
            self.assertEqual(len(attempt_files), 2)
            raw_records = [path.read_text(encoding='utf-8') for path in attempt_files]
            self.assertTrue(all('First query' not in raw and 'Second query' not in raw for raw in raw_records))
            saved = next(row for raw in raw_records if (row := json.loads(raw)['payload'])['state'] == 'returned')
            self.assertEqual(saved['response']['usage_metadata']['total_tokens'], 3)
            # Older plans saved only the validated vector under the same request identity.
            saved_path = next(path for path, raw in zip(attempt_files, raw_records)
                              if json.loads(raw)['payload'] == saved)
            saved['response']['response_payload'] = {'vector': [1.0, 0.0, 0.0]}
            write_record(saved_path, saved)

            parser = batch.build_arg_parser()
            args = parser.parse_args(['sync-start', '--output', 'json', '--strict-exit-codes'])
            adapter = mock.Mock(receive=mock.Mock(side_effect=_saved_query_receipt))
            with (
                _query_start_runtime(root),
                mock.patch.object(runtime, 'build_live_embedding_adapter', return_value=adapter),
                mock.patch.object(batch, '_emit_durable_run_id'),
                mock.patch.object(sync_request, 'run_sync_request',
                                  side_effect=self._generate_resume_translation) as translate,
            ):
                def unknown_attempt_token():
                    with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()):
                        exit_code = batch.run_machine_command(parser, args)
                    self.assertEqual(exit_code, cli_contract.EXIT_INVALID_STATE)
                    error = json.loads(output.getvalue())['error']
                    self.assertEqual(error['code'], ErrorCode.SYNC_PLAN_QUERY_OUTCOME_UNKNOWN.value)
                    self.assertEqual(error['suggested_action'], 'confirm_query_embedding_retry')
                    return error['details']['confirmation_token']

                token = unknown_attempt_token()
                resume = parser.parse_args(['sync-start', '--retry-unknown-embedding', token])
                source.write_bytes(original.replace(b'First query', b'Changed query'))
                with self.assertRaises(SyncRunError) as changed_source:
                    batch.run_durable_sync_command(resume)
                self.assertEqual(changed_source.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
                source.write_bytes(original)
                with mock.patch.object(runtime, 'SYNC_RAG_EMBEDDING_MODEL', 'different-embedding'):
                    with self.assertRaises(SyncRunError) as changed_model:
                        batch.run_durable_sync_command(resume)
                self.assertEqual(changed_model.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
                adapter.receive.assert_not_called()
                translate.assert_not_called()
                self.assertFalse(list(run_root.glob('*/state.sqlite3')))

                # A second unanswered request must invalidate the first confirmation.
                adapter.receive.side_effect = TimeoutError('no response')
                with self.assertRaises(SyncRunError) as no_response:
                    batch.run_durable_sync_command(resume)
                self.assertEqual(no_response.exception.code, ErrorCode.SYNC_PLAN_QUERY_FAILED)
                self.assertEqual(no_response.exception.safe_details['saved_queries'], 1)
                adapter.receive.assert_called_once()
                translate.assert_not_called()
                self.assertFalse(list(run_root.glob('*/state.sqlite3')))
                new_token = unknown_attempt_token()
                self.assertNotEqual(new_token, token)
                with self.assertRaises(SyncRunError) as expired:
                    batch.run_durable_sync_command(resume)
                self.assertEqual(expired.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
                adapter.receive.assert_called_once()
                adapter.receive.reset_mock()
                adapter.receive.side_effect = _saved_query_receipt
                confirmed = parser.parse_args(['sync-start', '--retry-unknown-embedding', new_token])

                result = batch.run_durable_sync_command(confirmed)
                adapter.receive.assert_called_once()
                self.assertIn('Second query', adapter.receive.call_args.args[0].inputs[0])
                self.assertEqual(translate.call_count, 2)
                self.assertEqual(result['run_status'], 'completed')
                self.assertEqual(result['query_preparation'],
                                 {'saved_queries': 2, 'reused_queries': 1, 'new_queries': 1})
                self.assertFalse(any(path.exists() for path in attempt_files))
                self.assertEqual(source.read_bytes(), original)
                with self.assertRaises(SyncRunError) as already_used:
                    batch.run_durable_sync_command(confirmed)
                self.assertEqual(already_used.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
                adapter.receive.assert_called_once()

    def test_sync_start_replays_saved_invalid_query_after_exit_before_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = self._resume_fixture(root)
            source.write_bytes(b'    "First query"\n')
            with _query_start_runtime(root):
                store = runtime.get_sync_rag_store()
                store.set_embedding_identity(runtime.current_sync_embedding_settings().document_identity())
                store.upsert_history([{
                    'memory_id': 'query-test', 'source_text': 'Saved reference',
                    'translated_text': '参考', 'embedding': [1.0, 0.0, 0.0],
                }])
            child = subprocess.run(
                [sys.executable, '-B', '-c', """
import os
import sys
from argparse import Namespace
from pathlib import Path
from unittest import mock
from execution import sync_plan_query_checkpoint, sync_request
from tests.execution.test_durable_sync_workflow import _query_start_runtime, batch, runtime

reply = {
    'embeddings': [{'values': [1.0, 0.0]}],
    'usage_metadata': {'total_token_count': 17},
    'headers': {'authorization': 'must-not-be-saved'},
}
client = mock.Mock()
client.models.embed_content.return_value = reply
with (_query_start_runtime(Path(sys.argv[1])),
      mock.patch.object(runtime, 'create_genai_client', return_value=client),
      mock.patch.object(sync_plan_query_checkpoint, 'decode_embedding_receipt', side_effect=lambda *_: os._exit(74)),
      mock.patch.object(sync_request, 'run_sync_request', side_effect=AssertionError('early translation'))):
    batch.run_durable_sync_command(Namespace(command='sync-start'))
""", str(root)], cwd=Path(__file__).resolve().parents[2], capture_output=True, timeout=30,
            )
            self.assertEqual(child.returncode, 74, child.stderr.decode(errors='replace'))
            run_root = root / 'logs' / 'sync_runs'
            [attempt] = run_root.glob('.plan-preparation/*/query_checkpoint/attempts/*.json')
            raw = attempt.read_text(encoding='utf-8')
            record = json.loads(raw)['payload']
            self.assertEqual(record['state'], 'returned')
            self.assertEqual(record['response']['usage_metadata']['total_tokens'], 17)
            self.assertEqual(record['response']['response_payload']['rows'][0]['vector'], [1.0, 0.0])
            self.assertNotIn('must-not-be-saved', raw)
            self.assertNotIn('First query', raw)

            parser = batch.build_arg_parser()
            args = parser.parse_args(['sync-start', '--output', 'json', '--strict-exit-codes'])
            with (
                _query_start_runtime(root),
                mock.patch.object(runtime, 'build_live_embedding_adapter') as build_adapter,
                mock.patch.object(sync_request, 'run_sync_request') as translate,
                redirect_stdout(io.StringIO()) as output,
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(batch.run_machine_command(parser, args), cli_contract.EXIT_BLOCKED)
            error = json.loads(output.getvalue())['error']
            self.assertEqual(error['code'], ErrorCode.SYNC_PLAN_QUERY_INVALID_RESPONSE.value)
            self.assertEqual(error['suggested_action'], 'inspect_saved_query_response')
            self.assertTrue(error['details']['response_saved'])
            self.assertNotIn('confirmation_token', error['details'])
            self.assertNotIn('must-not-be-saved', output.getvalue())
            self.assertFalse(list(run_root.glob('*/state.sqlite3')))
            self.assertEqual(attempt.read_text(encoding='utf-8'), raw)
            build_adapter.assert_not_called()
            translate.assert_not_called()

    def test_resume_dispatches_only_remaining_requests_with_frozen_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._resume_fixture(root)
            with (
                _runtime_fixture(root, rag_enabled=True),
                mock.patch.multiple(
                    runtime, MAX_ITEMS=2, SYNC_SOURCE_INDEX_ENABLED=True,
                    SYNC_SOURCE_INDEX_STORE_DIR=str(root / 'source_index'), _SYNC_SOURCE_INDEX_STORE=None,
                    SYNC_PROJECT_ANALYSIS_INJECT_PUBLISHED_BRIEF=True,
                    NORMALIZE_TRANSLATION_MAP={'Hello': '你好'},
                ),
                mock.patch.object(batch, 'load_batch_settings'),
                mock.patch.object(batch, '_emit_durable_run_id'),
                mock.patch.object(runtime, 'load_sync_injectable_project_context',
                                  return_value={'text': 'Original project brief.', 'injectable': True}) as analysis,
            ):
                history_store = runtime.get_sync_rag_store()
                history_store.set_embedding_identity(runtime.current_sync_embedding_settings().document_identity())
                history_store.upsert_history([{
                    'memory_id': 'test-memory', 'source_text': 'Original remembered line',
                    'translated_text': '冻结参考', 'embedding': [1.0, 0.0, 0.0],
                }])
                source_store = runtime.get_sync_source_index_store()
                source_store.upsert_segments([{
                    'source_id': 'source-reference', 'file_rel_path': 'script.rpy',
                    'source_text': 'Saved source index excerpt.', 'embedding': [1.0, 0.0, 0.0],
                    'embedding_metadata': {
                        'embedding_model': runtime.SYNC_RAG_EMBEDDING_MODEL,
                        'embedding_task_type': runtime.SYNC_RAG_DOCUMENT_TASK_TYPE,
                        'embedding_dim': 3,
                    },
                }])
                with mock.patch.object(runtime, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]) as embeddings:
                    context = runtime.prepare_sync_translation_execution_context(require_provider=False)
                self.assertEqual(embeddings.call_count, 4)
                self.assertEqual(analysis.call_count, 2)
                self.assertEqual([item['source_hit_count'] for item in context.captures], [1, 1])
                first, second = context.plan_build.requests
                run_root = root / 'logs' / 'sync_runs'
                service = build_production_sync_run_service(run_root, context)
                prepare_attempt = SyncRunStore.prepare_attempt_guarded
                run_created = mock.Mock()

                def stop_before_second(run_store, *, request_id, **kwargs):
                    if request_id == second.request_id:
                        raise KeyboardInterrupt
                    return prepare_attempt(run_store, request_id=request_id, **kwargs)

                with (
                    mock.patch.object(sync_request, 'run_sync_request',
                                      side_effect=self._generate_resume_translation) as provider,
                    mock.patch.object(SyncRunStore, 'prepare_attempt_guarded', stop_before_second),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    service.start(context.plan_build, policy={'max_in_flight': 1}, on_run_created=run_created)
                provider.assert_called_once()
                self.assertEqual(provider.call_args.args[0]['contents'], first.user_prompt)
                run_id = run_created.call_args.args[0]
                analysis.reset_mock(side_effect=True, return_value=True)
                analysis.side_effect = AssertionError('resume must use frozen analysis')
                with (
                    mock.patch.object(runtime, 'embed_texts', side_effect=AssertionError('resume embedded')) as embeddings,
                    mock.patch.object(
                        sync_request, 'run_sync_request',
                        side_effect=lambda payload, *_args, **_kwargs: self._generate_resume_translation(payload, limit=1),
                    ) as provider,
                ):
                    resumed = batch.run_durable_sync_command(Namespace(command='sync-resume', run=run_id))
                embeddings.assert_not_called()
                analysis.assert_not_called()
                self.assertEqual(resumed['run_status'], 'completed')
                self.assertEqual(provider.call_count, 2)
                remaining_prompt, child_prompt = [call.args[0]['contents'] for call in provider.call_args_list]
                self.assertEqual(remaining_prompt, second.user_prompt)
                for prompt in (remaining_prompt, child_prompt):
                    self.assertIn('冻结参考', prompt)
                    self.assertIn('Saved source index excerpt.', prompt)
                    self.assertIn('Original project brief.', prompt)
                self.assertIn('Hello four', child_prompt)
                self.assertEqual(len(SyncRunStore(run_root, run_id).list_requests()), 3)
                self.assertIn('Hello three [name]', source.read_text(encoding='utf-8'))

    def test_resume_rejects_live_source_and_glossary_drift_before_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._resume_fixture(root)
            original = source.read_bytes()
            with (
                _runtime_fixture(root, rag_enabled=True),
                mock.patch.multiple(runtime, SYNC_SOURCE_INDEX_ENABLED=False,
                                    SYNC_PROJECT_ANALYSIS_INJECT_PUBLISHED_BRIEF=False,
                                    NORMALIZE_TRANSLATION_MAP={}),
                mock.patch.object(batch, 'load_batch_settings'),
                mock.patch.object(runtime, 'embed_texts') as embeddings,
                mock.patch.object(sync_request, 'run_sync_request') as provider,
            ):
                context = runtime.prepare_sync_translation_execution_context(require_provider=False)
                run_root = root / 'logs' / 'sync_runs'
                policy = build_production_sync_run_service(run_root, context).default_policy
                store, _created = SyncRunStore.bootstrap(
                    run_root, build_run_id(), plan=context.plan_build.plan.to_dict(),
                    requests=[request.to_dict() for request in context.plan_build.requests],
                    executor_policy=policy.to_dict(),
                )
                args = Namespace(command='sync-resume', run=store.run_id)
                source.write_bytes(original.replace(b'Hello one', b'Changed one'))
                with self.assertRaises(SyncRunError) as changed_source:
                    batch.run_durable_sync_command(args)
                self.assertEqual(changed_source.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
                self.assertIn('source_snapshot_changed', changed_source.exception.safe_details['reasons'])
                source.write_bytes(original)
                with mock.patch.object(runtime, 'NORMALIZE_TRANSLATION_MAP', {'Hello': '新词条'}):
                    with self.assertRaises(SyncRunError) as changed_glossary:
                        batch.run_durable_sync_command(args)
                self.assertEqual(changed_glossary.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
                self.assertIn('translation_plan_changed', changed_glossary.exception.safe_details['reasons'])
                other_project = root / 'other'
                other_source = self._resume_fixture(other_project)
                with mock.patch.multiple(runtime, BASE_DIR=str(other_project), TL_DIR=str(other_source.parent)):
                    with self.assertRaises(SyncRunError) as changed_project:
                        batch.run_durable_sync_command(args)
                self.assertEqual(changed_project.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
                with store._conn() as conn:
                    conn.execute("UPDATE plans SET payload_sha256 = 'bad' WHERE run_id = ?", (store.run_id,))
                with self.assertRaises(SyncRunError) as corrupt_plan:
                    batch.run_durable_sync_command(args)
                self.assertEqual(corrupt_plan.exception.code, ErrorCode.SYNC_RUN_STORAGE_ERROR)
                embeddings.assert_not_called()
                provider.assert_not_called()

    def test_completed_run_requires_check_then_bound_preview_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_dir = root / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            target = tl_dir / 'script.rpy'
            target.write_text('    "Hello"\n', encoding='utf-8')
            context_file = tl_dir / 'context.rpy'
            context_file.write_text('# context v1\n', encoding='utf-8')
            with _runtime_fixture(root):
                store = _start_run(root)
                run_id = store.run_id

                with self.assertRaisesRegex(
                    batch.cli_contract.MachineContractError,
                    'preview',
                ):
                    batch.apply_durable_sync_results(store)

                checked = batch.check_durable_sync_results(store)
                self.assertEqual(
                    checked['last_check_summary']['writeback_gate']['decision'],
                    'allow',
                )
                preview_artifact = store.get_artifact(kind='preview_manifest')
                self.assertIsNotNone(preview_artifact)
                self.assertEqual(target.read_text(encoding='utf-8'), '    "Hello"\n')

                blocked = dict(checked)
                blocked['last_check_summary'] = {
                    **dict(checked['last_check_summary']),
                    'writeback_gate': {'decision': 'deny'},
                }
                with mock.patch.object(batch, 'check_results', return_value=blocked):
                    batch.check_durable_sync_results(store)
                self.assertIsNone(store.get_artifact(kind='preview_manifest'))
                with self.assertRaisesRegex(
                    batch.cli_contract.MachineContractError,
                    'preview_manifest',
                ):
                    batch.apply_results(run_id, force=True)
                self.assertEqual(target.read_text(encoding='utf-8'), '    "Hello"\n')

                checked = batch.check_durable_sync_results(store)
                preview_artifact = store.get_artifact(kind='preview_manifest')
                self.assertIsNotNone(preview_artifact)
                preview_path = store.resolve_artifact_path(
                    preview_artifact['relative_path']
                )
                with self.assertRaisesRegex(
                    SystemExit,
                    'Durable Sync previews must be applied',
                ):
                    batch.legacy.apply_sync_translation_preview(preview_path)
                self.assertEqual(target.read_text(encoding='utf-8'), '    "Hello"\n')

                check_path = Path(checked['_manifest_path'])
                with self.assertRaises(
                    batch.cli_contract.MachineContractError,
                ) as direct_apply:
                    batch.apply_results(str(check_path), force=True)
                self.assertEqual(
                    direct_apply.exception.code_name,
                    'DURABLE_SYNC_APPLY_REQUIRES_RUN',
                )
                self.assertEqual(
                    direct_apply.exception.details['run_id'],
                    run_id,
                )
                self.assertEqual(target.read_text(encoding='utf-8'), '    "Hello"\n')

                checked_bytes = check_path.read_bytes()
                check_path.write_bytes(checked_bytes + b'\n')
                with self.assertRaisesRegex(SystemExit, 'check_manifest changed'):
                    batch.apply_results(run_id, force=True)
                check_path.write_bytes(checked_bytes)

                context_file.write_text('# context v2\n', encoding='utf-8')
                with self.assertRaisesRegex(
                    batch.cli_contract.MachineContractError,
                    'source snapshot changed',
                ) as stale:
                    batch.apply_results(run_id, force=True)
                self.assertEqual(
                    stale.exception.code_name,
                    'SYNC_RUN_FRESHNESS_MISMATCH',
                )
                self.assertEqual(target.read_text(encoding='utf-8'), '    "Hello"\n')
                context_file.write_text('# context v1\n', encoding='utf-8')

                config_path = Path(runtime.TRANSLATOR_CONFIG)
                original_config = config_path.read_bytes()
                config_path.write_text(json.dumps({
                    'batch': {'quality_gate': {'language_allowed_latin_tokens': ['EXAMPLE']}},
                }), encoding='utf-8')
                with self.assertRaisesRegex(SystemExit, 'Quality policy changed'):
                    batch.apply_results(run_id, force=True)
                self.assertEqual(target.read_text(encoding='utf-8'), '    "Hello"\n')
                config_path.write_bytes(original_config)

                preview_bytes = preview_path.read_bytes()
                applied = batch.apply_results(run_id, force=True)
                self.assertEqual(applied['state'], 'applied')
                self.assertEqual(target.read_text(encoding='utf-8'), '    "你好"\n')
                applied_again = batch.apply_results(run_id, force=True)
                self.assertEqual(applied_again['last_apply_result'], 'already_applied')
                self.assertEqual(target.read_text(encoding='utf-8'), '    "你好"\n')
                self.assertEqual(preview_path.read_bytes(), preview_bytes)
                self.assertEqual(store.get_artifact(kind='preview_manifest'), preview_artifact)
                self.assertEqual(store.verify_integrity(), [])

                with batch._durable_sync_writeback_lock(store):
                    for command in (batch.check_durable_sync_results, batch.apply_durable_sync_results):
                        with self.assertRaises(SyncRunError) as blocked_by_lock:
                            command(store)
                        self.assertEqual(blocked_by_lock.exception.code, ErrorCode.SYNC_RUN_BUSY)

    def _rag_run(self, root, files):
        tl_dir = root / 'game' / 'tl' / 'schinese'
        tl_dir.mkdir(parents=True)
        for path, length in files.items():
            (tl_dir / f'{path}.rpy').write_text(
                f'translate schinese script_{path}:\n' + ''.join(
                    f'    # e "{path} source {index}"\n    e "{path} source {index}"\n'
                    for index in range(length)
                ),
                encoding='utf-8',
            )
        with _runtime_fixture(root):
            store = _start_run(root)
            batch.check_durable_sync_results(store)
        return tl_dir, store

    def test_recheck_preserves_pending_history_without_authorizing_script_rewrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_dir, store = self._rag_run(root, {'a': 17, 'b': 1})
            preview = store.get_artifact(kind='preview_manifest')
            check_path = store.run_dir / 'check_manifest.json'
            original_check = check_path.read_bytes()
            target = tl_dir / 'a.rpy'
            original = target.read_bytes()
            with _runtime_fixture(root, rag_enabled=True):
                with mock.patch.object(runtime, 'embed_texts', side_effect=[
                    [[1.0, 0.0, 0.0]] * 16,
                    OSError('fixture provider unavailable'),
                    OSError('fixture provider unavailable'),
                ]):
                    first = batch.apply_durable_sync_results(store)
                self.assertEqual(first['_sync_rag_recovery']['pending_files'], 2)
                translated = {path: path.read_bytes() for path in tl_dir.glob('*.rpy')}
                Path(runtime.TRANSLATOR_CONFIG).write_text(json.dumps({
                    'batch': {'quality_gate': {'language_allowed_latin_tokens': ['EXAMPLE']}},
                }), encoding='utf-8')

                def embed(texts, *args, **kwargs):
                    return [[0.0, 1.0, 0.0]] * len(texts)

                with (
                    mock.patch.object(runtime, 'embed_texts', side_effect=embed) as provider,
                    mock.patch.object(runtime.sync_translation_preview, 'atomic_write_many_lines') as write,
                ):
                    checked = batch.check_results(store.run_id)
                    envelope = batch.build_machine_success_envelope('check', checked, Namespace())
                    result = envelope['result']
                    self.assertTrue(result['check']['history_recovery_pending'])
                    self.assertEqual(result['check']['writeback_gate']['decision'], 'deny')
                    self.assertEqual(result['next_action'], 'apply')
                    self.assertEqual(batch.cli_contract.strict_exit_code(envelope), 3)
                    self.assertEqual(check_path.read_bytes(), original_check)
                    self.assertEqual(store.get_artifact(kind='preview_manifest'), preview)
                    provider.assert_not_called()

                    preview_path = store.resolve_artifact_path(preview['relative_path'])
                    loaded = runtime.sync_translation_preview.load_sync_preview(preview_path)
                    report = preview_path.parent / loaded['report_path']
                    original_report = report.read_bytes()
                    report.write_bytes(original_report + b'\n')
                    with self.assertRaisesRegex(ValueError, 'diff report changed'):
                        batch.check_durable_sync_results(store)
                    report.write_bytes(original_report)

                    target.write_bytes(original)
                    with self.assertRaisesRegex(SystemExit, 'History recovery requires'):
                        batch.apply_durable_sync_results(store)
                    with self.assertRaisesRegex(ValueError, 'History recovery requires'):
                        batch.check_durable_sync_results(store)
                    self.assertEqual(store.get_artifact(kind='preview_manifest'), preview)
                    self.assertEqual(target.read_bytes(), original)
                    provider.assert_not_called()

                    state_path = preview_path.with_name('apply_state.json')
                    saved_state = state_path.read_bytes()
                    state_path.unlink()
                    with self.assertRaisesRegex(SystemExit, 'history recovery state is missing'):
                        batch.apply_durable_sync_results(store)
                    provider.assert_not_called()
                    state_path.write_bytes(saved_state)

                    target.write_bytes(translated[target])
                    result = batch.apply_durable_sync_results(store)
                    rechecked = batch.check_results(store.run_id)
                    self.assertEqual(rechecked['last_check_summary']['check_status'], 'already_applied')
                    self.assertEqual(check_path.read_bytes(), original_check)
                    self.assertEqual(store.get_artifact(kind='preview_manifest'), preview)
                    write.assert_not_called()

            self.assertEqual([len(call.args[0]) for call in provider.call_args_list], [1, 1])
            self.assertEqual(result['last_apply_result'], 'already_applied')
            self.assertEqual(result['_sync_rag_recovery'], {'pending_files': 0, 'resumed_embeddings': 16})
            self.assertEqual({path: path.read_bytes() for path in translated}, translated)
            self.assertEqual(runtime.JsonRagStore(root / 'rag').count_history(), 18)
            self.assertEqual(store.verify_integrity(), [])

    def test_recheck_completed_writeback_preserves_the_checked_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_dir, store = self._rag_run(root, {'a': 1})
            target = tl_dir / 'a.rpy'
            original = target.read_bytes()
            preview = store.get_artifact(kind='preview_manifest')
            check_path = store.run_dir / 'check_manifest.json'
            original_check = check_path.read_bytes()
            with _runtime_fixture(root):
                self.assertEqual(batch.apply_durable_sync_results(store)['last_apply_result'], 'applied')
                written = target.read_bytes()
                self.assertNotEqual(written, original)
                with (
                    mock.patch.object(runtime, 'embed_texts') as provider,
                    mock.patch.object(runtime.sync_translation_preview, 'atomic_write_many_lines') as write,
                ):
                    checked = batch.check_results(store.run_id)
                    envelope = batch.build_machine_success_envelope('check', checked, Namespace())
                    self.assertEqual(envelope['status'], 'already_applied')
                    self.assertEqual(envelope['result']['check']['writeback_gate']['decision'], 'deny')
                    self.assertEqual(envelope['result']['next_action'], '')
                    self.assertEqual(batch.cli_contract.strict_exit_code(envelope), 0)
                    self.assertEqual(batch.apply_durable_sync_results(store)['last_apply_result'], 'already_applied')
                    self.assertEqual(target.read_bytes(), written)
                    target.write_bytes(original)
                    with self.assertRaisesRegex(SystemExit, 'History recovery requires'):
                        batch.apply_durable_sync_results(store)
                    self.assertEqual(target.read_bytes(), original)
                    provider.assert_not_called()
                    write.assert_not_called()
            self.assertEqual(check_path.read_bytes(), original_check)
            self.assertEqual(store.get_artifact(kind='preview_manifest'), preview)

    def test_apply_resumes_all_files_after_process_exit_in_first_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_dir, store = self._rag_run(root, {'a': 17, 'b': 1})
            child = subprocess.run(
                [sys.executable, '-c', """
import os
import sys
from pathlib import Path
from unittest.mock import patch

import gemini_translate_batch as batch
import translator_runtime as runtime
from execution.sync_run_store import SyncRunStore
from tests.execution.test_durable_sync_workflow import _runtime_fixture

root = Path(sys.argv[1])
store = SyncRunStore(root / 'logs' / 'sync_runs', sys.argv[2])

def embed(texts, *args, **kwargs):
    if len(texts) == 16:
        return [[1.0, 0.0, 0.0]] * len(texts)
    os._exit(72)

with _runtime_fixture(root, rag_enabled=True), patch.object(runtime, 'embed_texts', side_effect=embed):
    batch.apply_durable_sync_results(store)
""", tmp, store.run_id],
                cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
                encoding='utf-8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
                timeout=15,
            )
            self.assertEqual(child.returncode, 72, msg=child.stdout + child.stderr)
            self.assertEqual(store.verify_integrity(), [])
            translated = [(tl_dir / name).read_bytes() for name in ('a.rpy', 'b.rpy')]
            self.assertTrue(all('你好'.encode() in script for script in translated))

            def embed(texts, *args, **kwargs):
                return [[0.0, 1.0, 0.0]] * len(texts)

            with (
                _runtime_fixture(root, rag_enabled=True),
                mock.patch.object(runtime, 'embed_texts', side_effect=embed) as provider,
                mock.patch.object(runtime.sync_translation_preview, 'atomic_write_many_lines') as write,
            ):
                result = batch.apply_durable_sync_results(store)
                again = batch.apply_durable_sync_results(store)
            self.assertEqual([len(call.args[0]) for call in provider.call_args_list], [1, 1])
            self.assertEqual(result['last_apply_result'], 'already_applied')
            self.assertEqual(result['_sync_rag_recovery'], {'pending_files': 0, 'resumed_embeddings': 16})
            self.assertNotIn('_sync_rag_recovery', again)
            self.assertEqual(again['applied_at'], result['applied_at'])
            write.assert_not_called()
            history = runtime.JsonRagStore(root / 'rag')
            self.assertEqual(history.count_history(), 18)
            self.assertEqual(len(history.history_ids_for_file('b.rpy')), 1)

    def test_apply_recovers_when_history_lock_prevents_creating_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, store = self._rag_run(root, {'a': 1})
            rag_store = runtime.JsonRagStore(root / 'rag')
            with (
                _runtime_fixture(root, rag_enabled=True),
                mock.patch.object(runtime, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]) as provider,
            ):
                with rag_store.write_session('blocked_apply_fixture'):
                    result = batch.apply_durable_sync_results(store)
                self.assertEqual(result['last_apply_result'], 'applied')
                self.assertEqual(result['_sync_rag_recovery'], {'pending_files': 1, 'resumed_embeddings': 0})
                provider.assert_not_called()
                self.assertEqual(rag_store.count_history(), 0)
                resumed = batch.apply_durable_sync_results(store)
            self.assertEqual(resumed['last_apply_result'], 'already_applied')
            self.assertNotIn('_sync_rag_recovery', resumed)
            provider.assert_called_once()
            self.assertEqual(runtime.JsonRagStore(root / 'rag').count_history(), 1)

    def test_apply_requires_fresh_confirmation_to_retry_only_the_unknown_rag_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_dir, store = self._rag_run(root, {'a': 33})
            target = tl_dir / 'a.rpy'
            untranslated = target.read_bytes()
            with (
                _runtime_fixture(root, rag_enabled=True),
                mock.patch.object(runtime, 'build_live_embedding_adapter') as build,
                self.assertRaisesRegex(SystemExit, 'history recovery state is missing'),
            ):
                batch.apply_durable_sync_results(store, retry_rag_token='0' * 64)
            build.assert_not_called()
            self.assertEqual(target.read_bytes(), untranslated)

            child = subprocess.run(
                [sys.executable, '-B', '-c', """
import os
import sys
from pathlib import Path
from unittest import mock

from execution.sync_run_store import SyncRunStore
from tests.execution.test_durable_sync_workflow import _runtime_fixture, batch, runtime

root = Path(sys.argv[1])
store = SyncRunStore(root / 'logs' / 'sync_runs', sys.argv[2])
client = mock.Mock()

def provider(*, contents, **_kwargs):
    if client.models.embed_content.call_count == 2:
        os._exit(75)
    return {'embeddings': [{'values': [1.0, 0.0, 0.0]} for _ in contents]}

client.models.embed_content.side_effect = provider
with (_runtime_fixture(root, rag_enabled=True), mock.patch.object(runtime, 'create_genai_client', return_value=client)):
    batch.apply_durable_sync_results(store)
""", tmp, store.run_id], cwd=Path(__file__).resolve().parents[2], capture_output=True,
                text=True, encoding='utf-8', errors='replace', timeout=30,
            )
            self.assertEqual(child.returncode, 75, msg=child.stdout + child.stderr)
            written = target.read_bytes()
            self.assertIn('你好'.encode(), written)
            rag_root = root / 'rag'
            [marker] = (rag_root / '.sync-rag-checkpoints').glob('*.dispatch.json')
            self.assertNotIn('a source', marker.read_text(encoding='utf-8'))
            self.assertEqual(runtime.JsonRagStore(rag_root).count_history(), 0)

            parser = batch.build_arg_parser()

            def apply(*flags):
                args = parser.parse_args(['apply', store.run_id, '--output', 'json', '--strict-exit-codes', *flags])
                with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
                    code = batch.run_machine_command(parser, args)
                return code, json.loads(stdout.getvalue())

            def valid_receipt(request):
                receipt = _saved_query_receipt(request)
                receipt['response_payload']['rows'] = [
                    {'index': index, 'vector': [0.0, 1.0, 0.0]}
                    for index, _ in enumerate(request.inputs)
                ]
                return receipt

            adapter = mock.Mock(receive=mock.Mock(side_effect=valid_receipt))
            with (
                _runtime_fixture(root, rag_enabled=True),
                mock.patch.object(runtime, 'build_live_embedding_adapter', return_value=adapter) as build,
                mock.patch.object(runtime.sync_translation_preview, 'atomic_write_many_lines') as write,
            ):
                code, blocked = apply('--force')
                self.assertEqual(code, cli_contract.EXIT_NEEDS_ACTION)
                self.assertEqual(blocked['status'], 'already_applied')
                rag = blocked['result']['apply']['rag_recovery']
                self.assertEqual((rag['pending_files'], rag['unknown_batches']), (1, 1))
                token = rag['confirmation_token']
                self.assertRegex(token, r'^[0-9a-f]{64}$')
                self.assertEqual(apply()[1]['result']['apply']['rag_recovery']['confirmation_token'], token)
                build.assert_not_called()

                code, stale = apply('--retry-unknown-rag', '0' * 64)
                self.assertEqual(code, cli_contract.EXIT_INVALID_STATE)
                self.assertEqual(stale['error']['code'], 'SYNC_RAG_RETRY_CONFIRMATION_STALE')
                build.assert_not_called()

                target.write_bytes(written + b'\n# edited after apply\n')
                self.assertFalse(apply('--retry-unknown-rag', token)[1]['ok'])
                build.assert_not_called()
                target.write_bytes(written)

                adapter.receive.side_effect = EmbeddingBackendError(EmbeddingErrorCategory.TIMEOUT, retryable=True)
                code, unanswered = apply('--retry-unknown-rag', token)
                self.assertEqual(code, cli_contract.EXIT_NEEDS_ACTION)
                fresh_token = unanswered['result']['apply']['rag_recovery']['confirmation_token']
                self.assertNotEqual(fresh_token, token)
                adapter.receive.assert_called_once()
                self.assertEqual(len(adapter.receive.call_args.args[0].inputs), 16)
                self.assertTrue(build.call_args.kwargs['single_attempt'])
                self.assertEqual(apply('--retry-unknown-rag', token)[1]['error']['code'],
                                 'SYNC_RAG_RETRY_CONFIRMATION_STALE')
                adapter.receive.assert_called_once()

                adapter.receive.side_effect = valid_receipt
                adapter.receive.reset_mock()
                code, retried = apply('--retry-unknown-rag', fresh_token)
                self.assertEqual(code, cli_contract.EXIT_OK)
                adapter.receive.assert_called_once()
                self.assertIn('a source 16', adapter.receive.call_args.args[0].inputs[0])
                self.assertFalse(marker.exists())
                self.assertEqual(retried['result']['apply']['rag_recovery']['pending_files'], 1)
                self.assertEqual(runtime.JsonRagStore(rag_root).count_history(), 0)

                adapter.receive.reset_mock()
                self.assertEqual(apply('--retry-unknown-rag', fresh_token)[1]['error']['code'],
                                 'SYNC_RAG_RETRY_CONFIRMATION_STALE')
                adapter.receive.assert_not_called()
                code, completed = apply()
                self.assertEqual(code, cli_contract.EXIT_OK)
                self.assertEqual(completed['result']['apply']['rag_recovery'], {
                    'pending_files': 0, 'resumed_embeddings': 32,
                })
                adapter.receive.assert_called_once()
                self.assertIn('a source 32', adapter.receive.call_args.args[0].inputs[0])
                write.assert_not_called()
            self.assertEqual(target.read_bytes(), written)
            self.assertEqual(runtime.JsonRagStore(rag_root).count_history(), 33)
            self.assertEqual(store.verify_integrity(), [])

    def test_rag_embedding_disables_litellm_transport_retries_for_recorded_dispatch(self):
        settings = runtime.embedding_runtime.EmbeddingRuntimeSettings(
            backend=runtime.embedding_runtime.BACKEND_OPENAI_COMPATIBLE, provider='openai',
            model='openai/test-embedding', output_dimension=3, endpoint='', timeout_seconds=7,
        )
        transport = mock.Mock(return_value={'data': [{'index': 0, 'embedding': [1.0, 0.0, 0.0]}]})
        with (
            mock.patch.object(runtime, '_litellm_embedding_transport', return_value=transport),
            mock.patch.object(runtime, '_resolve_embedding_api_key', return_value=None),
        ):
            def receive(request, build_adapter):
                adapter = build_adapter(single_attempt=True)
                return adapter.embed(request).vectors

            vectors = runtime.embed_texts(
                ['fixture'], settings.native_document_task_type, settings=settings, receive_batch=receive,
            )
        self.assertEqual(vectors, ((1.0, 0.0, 0.0),))
        transport.assert_called_once()
        self.assertEqual(transport.call_args.kwargs['num_retries'], 0)
        self.assertEqual(transport.call_args.kwargs['max_retries'], 0)

    def test_apply_replays_saved_rag_response_after_exit_before_validation(self):
        for dimension in (3, 2):
            with self.subTest(dimension=dimension), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tl_dir, store = self._rag_run(root, {'a': 17})
                child = subprocess.run(
                    [sys.executable, '-B', '-c', """
import os
import sys
from pathlib import Path
from unittest import mock

from execution import sync_rag_embedding
from execution.sync_run_store import SyncRunStore
from tests.execution.test_durable_sync_workflow import _runtime_fixture, batch, runtime

root = Path(sys.argv[1])
store = SyncRunStore(root / 'logs' / 'sync_runs', sys.argv[2])
dimension = int(sys.argv[3])
write_record = sync_rag_embedding.write_record

def provider(*, contents, **_kwargs):
    vector = [1.0, 0.0, 0.0] if len(contents) == 16 else [1.0] * dimension
    return {
        'embeddings': [{'values': vector} for _ in contents],
        'usage_metadata': {'total_token_count': len(contents) + 17},
        'headers': {'authorization': 'must-not-be-saved'},
    }

def stop_after_second_receipt(path, record):
    write_record(path, record)
    if path.name.endswith('.receipt.json') and len(record['response']['response_payload']['rows']) == 1:
        os._exit(74)

client = mock.Mock()
client.models.embed_content.side_effect = provider
with (_runtime_fixture(root, rag_enabled=True),
      mock.patch.object(runtime, 'create_genai_client', return_value=client),
      mock.patch.object(sync_rag_embedding, 'write_record', side_effect=stop_after_second_receipt)):
    batch.apply_durable_sync_results(store)
""", tmp, store.run_id, str(dimension)],
                    cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
                    encoding='utf-8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
                    timeout=30,
                )
                self.assertEqual(child.returncode, 74, msg=child.stdout + child.stderr)
                target = tl_dir / 'a.rpy'
                translated = target.read_bytes()
                self.assertIn('你好'.encode(), translated)
                history_path = root / 'rag'
                self.assertEqual(runtime.JsonRagStore(history_path).count_history(), 0)
                [dispatch_marker] = (history_path / '.sync-rag-checkpoints').glob('*.dispatch.json')
                receipts = list((history_path / '.sync-rag-checkpoints').glob('*.receipt.json'))
                self.assertEqual(len(receipts), 2)
                by_usage = {}
                for path in receipts:
                    raw = path.read_text(encoding='utf-8')
                    self.assertNotIn('must-not-be-saved', raw)
                    self.assertNotIn('a source', raw)
                    response = json.loads(raw)['payload']['response']
                    by_usage[response['usage_metadata']['total_tokens']] = (path, response['response_payload'])
                self.assertEqual(set(by_usage), {18, 33})
                saved_path, saved_response = by_usage[18]
                self.assertEqual(saved_response['rows'][0]['vector'], [1.0] * dimension)

                with (
                    _runtime_fixture(root, rag_enabled=True),
                    mock.patch.object(runtime, 'build_live_embedding_adapter') as build_adapter,
                    mock.patch.object(runtime.sync_translation_preview, 'atomic_write_many_lines') as write,
                    redirect_stdout(io.StringIO()) as output,
                ):
                    result = batch.apply_durable_sync_results(store)
                    if dimension == 2:
                        self.assertEqual(result['_sync_rag_recovery']['pending_files'], 1)
                        self.assertIn('Saved RAG embedding response failed validation', output.getvalue())
                        self.assertIn(saved_path.name, output.getvalue())
                        self.assertTrue(saved_path.is_file())
                        self.assertEqual(runtime.JsonRagStore(history_path).count_history(), 0)
                        self.assertEqual(batch.apply_durable_sync_results(store)['_sync_rag_recovery']['pending_files'], 1)
                    else:
                        self.assertEqual(result['_sync_rag_recovery'], {'pending_files': 0, 'resumed_embeddings': 17})
                        self.assertEqual(runtime.JsonRagStore(history_path).count_history(), 17)
                        self.assertFalse(any(path.exists() for path in receipts))
                    self.assertEqual(result['last_apply_result'], 'already_applied')
                    self.assertFalse(dispatch_marker.exists())
                    build_adapter.assert_not_called()
                    write.assert_not_called()
                self.assertEqual(target.read_bytes(), translated)
                self.assertEqual(store.verify_integrity(), [])

                if dimension == 2:
                    saved_path.rename(root / 'archived-receipt.json')
                    adapter = mock.Mock(receive=mock.Mock(side_effect=_saved_query_receipt))
                    with (
                        _runtime_fixture(root, rag_enabled=True),
                        mock.patch.object(runtime, 'build_live_embedding_adapter', return_value=adapter),
                    ):
                        recovered = batch.apply_durable_sync_results(store)
                    adapter.receive.assert_called_once()
                    self.assertEqual(len(adapter.receive.call_args.args[0].inputs), 1)
                    self.assertEqual(recovered['_sync_rag_recovery'], {'pending_files': 0, 'resumed_embeddings': 16})
                    self.assertEqual(runtime.JsonRagStore(history_path).count_history(), 17)
                    self.assertTrue((root / 'archived-receipt.json').is_file())
                    self.assertFalse(any(path.exists() for path in receipts))

    def test_apply_resume_survives_failure_to_save_final_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, store = self._rag_run(root, {'a': 17})
            atomic_write_json = runtime.sync_translation_preview.atomic_write_json

            def fail_final_receipt(path, payload, **kwargs):
                if payload.get('state') == 'applied':
                    raise OSError('fixture interrupted final receipt')
                return atomic_write_json(path, payload, **kwargs)

            with _runtime_fixture(root, rag_enabled=True):
                with (
                    mock.patch.object(runtime, 'embed_texts', side_effect=[
                        [[1.0, 0.0, 0.0]] * 16, OSError('fixture provider unavailable'),
                    ]),
                    mock.patch.object(runtime.sync_translation_preview, 'atomic_write_json',
                                      side_effect=fail_final_receipt),
                    self.assertRaisesRegex(OSError, 'interrupted final receipt'),
                ):
                    batch.apply_durable_sync_results(store)
                self.assertEqual(store.verify_integrity(), [])
                with mock.patch.object(runtime, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]) as provider:
                    resumed = batch.apply_durable_sync_results(store)
            self.assertEqual(resumed['last_apply_result'], 'already_applied')
            self.assertEqual(resumed['_sync_rag_recovery'], {'pending_files': 0, 'resumed_embeddings': 16})
            provider.assert_called_once()
            self.assertEqual(len(provider.call_args.args[0]), 1)
            self.assertEqual(runtime.JsonRagStore(root / 'rag').count_history(), 17)


if __name__ == '__main__':
    unittest.main()
