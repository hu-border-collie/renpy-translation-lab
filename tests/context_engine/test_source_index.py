# -*- coding: utf-8 -*-
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import gemini_translate_batch as batch_mod
from context_engine import prompt_context
from context_engine.embedding_runtime import parse_embedding_runtime_settings
from context_engine.rag_memory import JsonSourceIndexStore, JsonSourceIndexStoreLockError, now_iso
from foundation import cli_contract


def seed_source_index_identity(store, *, dim=None):
    settings = parse_embedding_runtime_settings(
        {
            'embedding_backend': batch_mod.RAG_EMBEDDING_BACKEND,
            'embedding_provider': batch_mod.RAG_EMBEDDING_PROVIDER,
            'embedding_endpoint': batch_mod.RAG_EMBEDDING_ENDPOINT,
            'embedding_model': batch_mod.RAG_EMBEDDING_MODEL,
            'output_dimensionality': dim if dim is not None else batch_mod.RAG_OUTPUT_DIMENSIONALITY,
        }
    )
    store.set_embedding_identity(settings.document_identity())


def source_index_adapter(vectors):
    return mock.Mock(receive=mock.Mock(return_value={
        'response_payload': {
            'schema_version': 1, 'invalid_usage': False,
            'rows': [{'index': index, 'vector': vector} for index, vector in enumerate(vectors)],
        },
        'usage_metadata': {'input_tokens': 21, 'total_tokens': 21, 'metadata': {}},
    }))


@contextmanager
def renpy_source_bootstrap(root, model='gemini-embedding-001'):
    with (
        mock.patch.multiple(batch_mod, SOURCE_INDEX_STORE_DIR=str(root / 'index'), _SOURCE_INDEX_STORE=None,
                            RAG_OUTPUT_DIMENSIONALITY=3, RAG_SEGMENT_LINES=1, RAG_EMBEDDING_BACKEND='gemini',
                            RAG_EMBEDDING_MODEL=model, load_batch_settings=mock.DEFAULT),
        mock.patch.multiple(batch_mod.legacy, BASE_DIR=str(root), TL_DIR=str(root / 'tl'),
                            INCLUDE_FILES=set(), INCLUDE_PREFIXES=set(), API_KEYS=[],
                            MODEL_ROUTING_CONFIG=None, load_config=mock.DEFAULT,
                            load_translator_settings=mock.DEFAULT, load_glossary=mock.DEFAULT),
        mock.patch.object(batch_mod.legacy, 'current_project_engine', return_value='renpy'),
    ):
        yield


class SourceIndexStoreTests(unittest.TestCase):
    def make_segment(self, source_id, file_rel_path='script.rpy', source='Hello', start=10, end=13):
        return {
            'source_id': source_id,
            'file_rel_path': file_rel_path,
            'line_start': start,
            'line_end': end,
            'line_span': [start, end],
            'source_text': source,
            'source_checksum': batch_mod.hash_text(source),
            'embedding': [0.1, 0.2, 0.3],
            'embedding_metadata': {
                'embedding_model': 'gemini-embedding-001',
                'embedding_task_type': 'RETRIEVAL_DOCUMENT',
                'embedding_dim': 3,
                'embedding_text_checksum': batch_mod.hash_text(source),
            },
            'created_at': '2026-06-14T09:00:00',
            'updated_at': '2026-06-14T09:00:00',
        }

    def test_json_store_lifecycle_and_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            metadata_path = store_dir / 'source_metadata.json'
            segments_path = store_dir / 'source_segments.jsonl'
            metadata_path.write_text('{bad json', encoding='utf-8')
            segments_path.write_text(
                json.dumps(self.make_segment('s1'), ensure_ascii=False) + '\n'
                '{bad row\n'
                '[]\n',
                encoding='utf-8',
            )

            store = JsonSourceIndexStore(str(store_dir))
            with mock.patch('builtins.print') as print_mock:
                count = store.count_segments()

            warnings = '\n'.join(str(call.args[0]) for call in print_mock.call_args_list)

        self.assertEqual(count, 1)
        self.assertIn('Failed to load source metadata', warnings)
        self.assertIn('Skipping invalid source segment row', warnings)
        self.assertIn('Skipping non-object source segment row', warnings)

    def test_json_store_atomic_write_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            segments_path = store_dir / 'source_segments.jsonl'
            original = self.make_segment('s1')
            segments_path.write_text(
                json.dumps(original, ensure_ascii=False) + '\n',
                encoding='utf-8',
            )
            store = JsonSourceIndexStore(str(store_dir))

            with mock.patch.object(batch_mod.os, 'replace', side_effect=OSError('replace failed')):
                with self.assertRaisesRegex(OSError, 'replace failed'):
                    store.upsert_segments([self.make_segment('s2')])

            persisted = segments_path.read_text(encoding='utf-8')
            temp_files = list(store_dir.glob('*.tmp.*'))

        self.assertEqual(persisted, json.dumps(original, ensure_ascii=False) + '\n')
        self.assertEqual(temp_files, [])

    def test_json_store_lock_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            lock_path = store_dir / '.source_index.lock'
            lock_path.write_text(
                json.dumps({'operation': 'upsert_segments', 'owner': 'test-host', 'pid': 123}),
                encoding='utf-8',
            )
            store = JsonSourceIndexStore(str(store_dir))

            with self.assertRaisesRegex(JsonSourceIndexStoreLockError, 'test-host'):
                store.upsert_segments([self.make_segment('s1')])

            self.assertFalse((store_dir / 'source_segments.jsonl').exists())

    def test_json_store_recovers_stale_lock_dead_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            lock_path = store_dir / '.source_index.lock'
            lock_path.write_text(
                json.dumps({
                    'operation': 'upsert_segments',
                    'owner': socket.gethostname(),
                    'pid': 987654,
                    'created_at': now_iso(),
                }),
                encoding='utf-8',
            )
            store = JsonSourceIndexStore(str(store_dir))

            with (
                mock.patch.object(JsonSourceIndexStore, '_is_lock_owner_alive', return_value=False),
                mock.patch('builtins.print') as print_mock,
            ):
                store.upsert_segments([self.make_segment('s1')])

            reloaded = JsonSourceIndexStore(str(store_dir))
            segment_ids = reloaded.segment_ids_for_file('script.rpy')
            warnings = '\n'.join(str(call.args[0]) for call in print_mock.call_args_list)

        self.assertEqual(segment_ids, ['s1'])
        self.assertIn('Recovered stale source store lock', warnings)

    def test_collect_source_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            tl_dir = Path(tmp) / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            rpy_path = tl_dir / 'script.rpy'
            rpy_content = (
                "# game/script.rpy:10\n"
                "translate schinese start_f3396d11:\n"
                "    # \"Hello world\"\n"
                "    \"你好世界\"\n"
                "\n"
                "# game/script.rpy:15\n"
                "translate schinese start_12345678:\n"
                "    # \"Goodbye world\"\n"
                "    \"再见世界\"\n"
            )
            rpy_path.write_text(rpy_content, encoding='utf-8')

            file_jobs = [{'file_rel_path': 'script.rpy', 'file_path': str(rpy_path)}]
            with mock.patch('gemini_translate_batch.RAG_SEGMENT_LINES', 1):
                segments = batch_mod.collect_source_segments_for_jobs(file_jobs)

            self.assertEqual(len(segments), 2)
            self.assertEqual(segments[0]['source_text'], 'Hello world')
            self.assertEqual(segments[1]['source_text'], 'Goodbye world')
            self.assertEqual(segments[0]['line_start'], 4)
            self.assertEqual(segments[0]['line_end'], 4)
            self.assertEqual(segments[0]['line_span'], [4, 4])

    def test_bootstrap_shifted_source_ids_use_linear_embedding_lookup(self):
        size = 80
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonSourceIndexStore(str(Path(tmp) / 'store'))
            previous = [self.make_segment(f'old-{i}', source=f'Original fixture {i}') for i in range(size)]
            for row in previous:
                row['embedding_metadata'].update(embedding_model=batch_mod.RAG_EMBEDDING_MODEL,
                                                embedding_task_type=batch_mod.RAG_DOCUMENT_TASK_TYPE)
            scanned = [{**row, 'source_id': f'new-{i}'} for i, row in enumerate(previous)]
            direct_invalid = {**previous[-1], 'source_id': scanned[-1]['source_id'],
                              'embedding_metadata': {**previous[-1]['embedding_metadata'], 'embedding_model': 'outdated'}}
            with mock.patch.object(batch_mod, 'RAG_OUTPUT_DIMENSIONALITY', 3):
                seed_source_index_identity(store, dim=3)
            store.upsert_segments([*previous, direct_invalid])
            adapter = source_index_adapter([[0.8, 0.8, 0.8]])
            with (
                mock.patch.object(batch_mod.legacy, 'TL_DIR', tmp),
                mock.patch.object(batch_mod, 'get_source_index_store', return_value=store),
                mock.patch.object(batch_mod, 'all_rag_file_jobs', return_value=[]),
                mock.patch.object(batch_mod, 'collect_source_segments_for_jobs', return_value=scanned),
                mock.patch.object(batch_mod, 'RAG_OUTPUT_DIMENSIONALITY', 3),
                mock.patch.object(batch_mod, 'build_live_batch_embedding_adapter', return_value=adapter),
                mock.patch.object(batch_mod, 'source_segment_has_current_embedding',
                                  wraps=batch_mod.source_segment_has_current_embedding) as validate,
            ):
                summary = batch_mod.bootstrap_source_index(skip_prepare=True)
            self.assertEqual(summary['reused_embeddings'], size - 1)
            self.assertEqual(summary['embedded'], 1)
            adapter.receive.assert_called_once()
            self.assertEqual(adapter.receive.call_args.args[0].inputs, (previous[-1]['source_text'],))
            self.assertLessEqual(validate.call_count, size * 3)
            store.load()
            self.assertEqual(set(store.segments), {row['source_id'] for row in scanned})
            self.assertEqual(store.segments['new-0']['embedding'], previous[0]['embedding'])
            self.assertEqual(store.segments['new-0']['created_at'], previous[0]['created_at'])
            self.assertEqual(store.segments[f'new-{size - 1}']['embedding'], [0.8, 0.8, 0.8])

    def test_embedding_lookup_preserves_first_matching_vector_and_identity(self):
        good = self.make_segment('first')
        good['embedding_metadata'].update(embedding_model=batch_mod.RAG_EMBEDDING_MODEL,
                                         embedding_task_type=batch_mod.RAG_DOCUMENT_TASK_TYPE)
        mismatches = [('embedding_model', 'outdated'), ('embedding_task_type', 'query'),
                      ('embedding_dim', 2), ('embedding_text_checksum', 'other text')]
        invalid = [{**good, 'embedding_metadata': {**good['embedding_metadata'], key: value}}
                   for key, value in mismatches]
        invalid.append({**good, 'source_checksum': 'other source'})
        invalid.append({**good, 'embedding': [0.1, 0.2]})
        duplicate = {**good, 'source_id': 'duplicate', 'embedding': [0.9, 0.9, 0.9]}
        with mock.patch.object(batch_mod, 'RAG_OUTPUT_DIMENSIONALITY', 3):
            lookup = batch_mod._source_segments_by_embedding_checksum([*invalid, good, duplicate])
        key = (good['source_checksum'], batch_mod.hash_text(good['source_text']))
        self.assertIs(lookup[key], good)

    def test_bootstrap_source_index_sync_and_pruning(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / 'store'
            tl_dir = Path(tmp) / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)

            old_store_dir = batch_mod.SOURCE_INDEX_STORE_DIR
            old_tl_dir = batch_mod.legacy.TL_DIR
            try:
                batch_mod.SOURCE_INDEX_STORE_DIR = str(store_dir)
                batch_mod.legacy.TL_DIR = str(tl_dir)

                rpy_path = tl_dir / 'script.rpy'
                rpy_content = (
                    "# game/script.rpy:10\n"
                    "translate schinese start_f3396d11:\n"
                    "    # \"Hello world\"\n"
                    "    \"你好世界\"\n"
                )
                rpy_path.write_text(rpy_content, encoding='utf-8')

                store = JsonSourceIndexStore(str(store_dir))
                stale_record = self.make_segment('stale_id', file_rel_path='script.rpy', source='Old stale text', start=1, end=2)
                unchanged_id = batch_mod.hash_key('script.rpy:4:4')
                unchanged_record = self.make_segment(unchanged_id, file_rel_path='script.rpy', source='Hello world', start=4, end=4)
                unchanged_record['embedding'] = [0.9, 0.9, 0.9]
                unchanged_record['embedding_metadata']['embedding_model'] = batch_mod.RAG_EMBEDDING_MODEL

                with mock.patch('gemini_translate_batch.RAG_OUTPUT_DIMENSIONALITY', 3):
                    seed_source_index_identity(store, dim=3)
                store.upsert_segments([stale_record, unchanged_record])

                with (
                    mock.patch('gemini_translate_batch.build_live_batch_embedding_adapter') as build,
                    mock.patch('gemini_translate_batch.all_rag_file_jobs', return_value=[{'file_rel_path': 'script.rpy', 'file_path': str(rpy_path)}]),
                    mock.patch('gemini_translate_batch.RAG_OUTPUT_DIMENSIONALITY', 3),
                    mock.patch('gemini_translate_batch.RAG_SEGMENT_LINES', 1),
                ):
                    summary = batch_mod.bootstrap_source_index(skip_prepare=True, prune=True)

                build.assert_not_called()
                self.assertEqual(summary['scanned'], 1)
                self.assertEqual(summary['reused_embeddings'], 1)
                self.assertEqual(summary['embedding_pending'], 0)
                self.assertEqual(summary['stale_count'], 1)
                self.assertEqual(summary['pruned'], 1)

                reloaded = JsonSourceIndexStore(str(store_dir))
                reloaded.load()
                self.assertEqual(reloaded.metadata['schema_version'], batch_mod.SOURCE_INDEX_SCHEMA_VERSION)
                self.assertEqual(reloaded.count_segments(), 1)
                self.assertIn(unchanged_id, reloaded.segments)
                self.assertNotIn('stale_id', reloaded.segments)
            finally:
                batch_mod.SOURCE_INDEX_STORE_DIR = old_store_dir
                batch_mod.legacy.TL_DIR = old_tl_dir

    def test_bootstrap_source_index_reembeds_when_embedding_metadata_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / 'store'
            tl_dir = Path(tmp) / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)

            old_store_dir = batch_mod.SOURCE_INDEX_STORE_DIR
            old_tl_dir = batch_mod.legacy.TL_DIR
            try:
                batch_mod.SOURCE_INDEX_STORE_DIR = str(store_dir)
                batch_mod.legacy.TL_DIR = str(tl_dir)

                rpy_path = tl_dir / 'script.rpy'
                rpy_content = (
                    "# game/script.rpy:10\n"
                    "translate schinese start_f3396d11:\n"
                    "    # \"Hello world\"\n"
                    "    \"你好世界\"\n"
                )
                rpy_path.write_text(rpy_content, encoding='utf-8')

                source_id = batch_mod.hash_key('script.rpy:4:4')
                outdated_record = self.make_segment(source_id, file_rel_path='script.rpy', source='Hello world', start=4, end=4)
                outdated_record['embedding'] = [0.4, 0.4]
                outdated_record['embedding_metadata']['embedding_dim'] = 2
                outdated_record['embedding_metadata']['embedding_task_type'] = 'SEMANTIC_SIMILARITY'
                JsonSourceIndexStore(str(store_dir)).upsert_segments([outdated_record])

                mock_embeddings = [[0.8, 0.8, 0.8]]
                adapter = source_index_adapter(mock_embeddings)
                with (
                    mock.patch('gemini_translate_batch.build_live_batch_embedding_adapter', return_value=adapter),
                    mock.patch('gemini_translate_batch.all_rag_file_jobs', return_value=[{'file_rel_path': 'script.rpy', 'file_path': str(rpy_path)}]),
                    mock.patch('gemini_translate_batch.RAG_OUTPUT_DIMENSIONALITY', 3),
                    mock.patch('gemini_translate_batch.RAG_SEGMENT_LINES', 1),
                ):
                    summary = batch_mod.bootstrap_source_index(skip_prepare=True, prune=True)

                adapter.receive.assert_called_once()
                self.assertEqual(summary['reused_embeddings'], 0)
                self.assertEqual(summary['embedding_pending'], 1)
                self.assertEqual(summary['embedded'], 1)

                reloaded = JsonSourceIndexStore(str(store_dir))
                reloaded.load()
                updated = reloaded.get_segment(source_id)
                self.assertEqual(updated['embedding'], mock_embeddings[0])
                self.assertEqual(updated['embedding_metadata']['embedding_dim'], 3)
                self.assertEqual(updated['embedding_metadata']['embedding_task_type'], batch_mod.RAG_DOCUMENT_TASK_TYPE)
            finally:
                batch_mod.SOURCE_INDEX_STORE_DIR = old_store_dir
                batch_mod.legacy.TL_DIR = old_tl_dir

    def test_bootstrap_source_index_without_pruning(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / 'store'
            tl_dir = Path(tmp) / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)

            old_store_dir = batch_mod.SOURCE_INDEX_STORE_DIR
            old_tl_dir = batch_mod.legacy.TL_DIR
            try:
                batch_mod.SOURCE_INDEX_STORE_DIR = str(store_dir)
                batch_mod.legacy.TL_DIR = str(tl_dir)

                rpy_path = tl_dir / 'script.rpy'
                rpy_content = (
                    "# game/script.rpy:10\n"
                    "translate schinese start_f3396d11:\n"
                    "    # \"Hello world\"\n"
                    "    \"你好世界\"\n"
                )
                rpy_path.write_text(rpy_content, encoding='utf-8')

                store = JsonSourceIndexStore(str(store_dir))
                seed_source_index_identity(store, dim=3)
                stale_record = self.make_segment('stale_id', file_rel_path='script.rpy', source='Old stale text', start=1, end=2)
                store.upsert_segments([stale_record])

                with (
                    mock.patch('gemini_translate_batch.build_live_batch_embedding_adapter',
                               return_value=source_index_adapter([[0.1, 0.2, 0.3]])),
                    mock.patch('gemini_translate_batch.all_rag_file_jobs', return_value=[{'file_rel_path': 'script.rpy', 'file_path': str(rpy_path)}]),
                    mock.patch('gemini_translate_batch.RAG_OUTPUT_DIMENSIONALITY', 3),
                    mock.patch('gemini_translate_batch.RAG_SEGMENT_LINES', 1),
                ):
                    summary = batch_mod.bootstrap_source_index(skip_prepare=True, prune=False)

                self.assertEqual(summary['stale_count'], 1)
                self.assertEqual(summary['pruned'], 0)

                reloaded = JsonSourceIndexStore(str(store_dir))
                reloaded.load()
                self.assertEqual(reloaded.count_segments(), 2)
                self.assertIn('stale_id', reloaded.segments)
            finally:
                batch_mod.SOURCE_INDEX_STORE_DIR = old_store_dir
                batch_mod.legacy.TL_DIR = old_tl_dir


class SourceIndexRecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tl = self.root / 'tl'
        self.tl.mkdir()
        self.store = JsonSourceIndexStore(self.root / 'index')
        with renpy_source_bootstrap(self.root):
            seed_source_index_identity(self.store)
        self.store.upsert_segments([{
            'source_id': 'previous', 'file_rel_path': 'previous.rpy',
            'source_text': 'Previous fixture', 'embedding': [0.1, 0.2, 0.3],
        }])
        self.published = [Path(self.store.segments_path), Path(self.store.metadata_path)]
        self.previous = [path.read_bytes() for path in self.published]
        self.index = self.root / 'index'

    def write_fixture(self, count=1):
        (self.tl / 'new.rpy').write_text(
            ''.join(f'old "Original source index fixture {index}"\nnew ""\n' for index in range(count)),
            encoding='utf-8',
        )

    def interrupt(self, phase):
        result = subprocess.run(
            [sys.executable, '-B', '-c', """
import os
from pathlib import Path
import sys
from unittest import mock
from execution import sync_rag_embedding
from foundation import atomic_io
from tests.context_engine.test_source_index import batch_mod as batch, renpy_source_bootstrap

root, phase = Path(sys.argv[1]), sys.argv[2]
client = mock.Mock()
def embed(*, contents, **kwargs):
    if phase == 'dispatch' and client.models.embed_content.call_count == 2:
        os._exit(75)
    return {
        'embeddings': [{'values': [1.0] * (2 if phase == 'invalid_receipt' else 3)} for _ in contents],
        'usage_metadata': {'total_token_count': 23},
        'private_field': 'original-private-fixture',
    }

client.models.embed_content.side_effect = embed
write_record = sync_rag_embedding.write_record
def persist_receipt(path, data):
    write_record(path, data)
    if phase in {'valid_receipt', 'invalid_receipt'} and path.name.endswith('.receipt.json'):
        os._exit(75)

replace_file = os.replace
def replace_then_stop(staged, target):
    replace_file(staged, target)
    if phase == 'publish' and Path(target).name == 'source_segments.jsonl':
        os._exit(75)

with (renpy_source_bootstrap(root, 'replacement-fixture'),
      mock.patch.object(batch.legacy, 'API_KEYS', ['original-fixture']),
      mock.patch.object(batch, 'create_batch_client', return_value=client),
      mock.patch.object(sync_rag_embedding, 'write_record', side_effect=persist_receipt),
      mock.patch.object(atomic_io.os, 'replace', side_effect=replace_then_stop)):
    batch.bootstrap_source_index(skip_prepare=True)
""", str(self.root), phase], cwd=Path(__file__).resolve().parents[2], capture_output=True, timeout=40,
        )
        self.assertEqual(result.returncode, 75, (result.stdout, result.stderr))

    def bootstrap(self, *options):
        parser = batch_mod.build_arg_parser()
        args = parser.parse_args([
            'bootstrap-source-index', '--skip-prepare', '--output', 'json', '--strict-exit-codes', *options,
        ])
        with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()):
            code = batch_mod.run_machine_command(parser, args)
        return code, json.loads(stdout.getvalue())

    def test_unknown_batch_requires_exact_confirmation_without_replacing_published_index(self):
        self.write_fixture(33)
        self.interrupt('dispatch')
        self.assertEqual([path.read_bytes() for path in self.published], self.previous)
        adapter = source_index_adapter([[1.0, 0.0, 0.0]] * 16)
        with (
            renpy_source_bootstrap(self.root, 'replacement-fixture'),
            mock.patch.object(batch_mod, 'build_live_batch_embedding_adapter', return_value=adapter) as build,
        ):
            code, envelope = self.bootstrap()
            result = envelope['result']
            self.assertEqual((code, result['status'], result['resumed_embeddings']),
                             (cli_contract.EXIT_NEEDS_ACTION, 'outcome_unknown', 16))
            token = result['confirmation_token']
            self.assertEqual(self.bootstrap()[1]['result']['confirmation_token'], token)
            code, stale = self.bootstrap('--retry-unknown-source-index', '0' * 64)
            self.assertEqual(code, cli_contract.EXIT_INVALID_STATE)
            self.assertEqual(stale['error']['code'], 'SOURCE_INDEX_RETRY_CONFIRMATION_STALE')
            source_file = self.tl / 'new.rpy'
            original = source_file.read_bytes()
            source_file.write_bytes(original.replace(b'fixture 0"', b'changed fixture 0"', 1))
            code, stale = self.bootstrap('--retry-unknown-source-index', token)
            self.assertEqual(code, cli_contract.EXIT_INVALID_STATE)
            source_file.write_bytes(original)
            build.assert_not_called()

            code, envelope = self.bootstrap('--retry-unknown-source-index', token)
            self.assertEqual((code, envelope['status']), (cli_contract.EXIT_NEEDS_ACTION, 'resume_required'))
            adapter.receive.assert_called_once()
            self.assertEqual(len(adapter.receive.call_args.args[0].inputs), 16)
            self.assertEqual([path.read_bytes() for path in self.published], self.previous)

            adapter.receive.return_value = source_index_adapter([[1.0, 0.0, 0.0]]).receive.return_value
            code, envelope = self.bootstrap()
            self.assertEqual((code, envelope['status']), (cli_contract.EXIT_OK, 'ready'))
            self.assertEqual(envelope['result']['resumed_embeddings'], 32)
            self.assertEqual(len(adapter.receive.call_args.args[0].inputs), 1)
        self.assertEqual(JsonSourceIndexStore(self.index).count_segments(), 33)
        self.assertFalse(list(self.index.glob('source_index_embedding_checkpoint*')))

    def test_invalid_receipt_keeps_usage_and_replays_without_provider(self):
        self.write_fixture()
        self.interrupt('invalid_receipt')
        [receipt] = self.index.glob('*.receipt.json')
        raw = receipt.read_bytes()
        payload = json.loads(raw)['payload']['response']
        self.assertEqual(payload['usage_metadata']['total_tokens'], 23)
        self.assertNotIn(b'original-private-fixture', raw)
        with (
            renpy_source_bootstrap(self.root, 'replacement-fixture'),
            mock.patch.object(batch_mod, 'build_live_batch_embedding_adapter') as build,
        ):
            for _ in range(2):
                code, envelope = self.bootstrap()
                self.assertEqual((code, envelope['status']), (cli_contract.EXIT_BLOCKED, 'failed'))
                self.assertEqual(envelope['result']['receipt_name'], receipt.name)
            build.assert_not_called()
        self.assertEqual(receipt.read_bytes(), raw)
        self.assertEqual([path.read_bytes() for path in self.published], self.previous)

    def test_valid_receipt_replays_without_credentials(self):
        self.write_fixture()
        self.interrupt('valid_receipt')
        with (
            renpy_source_bootstrap(self.root, 'replacement-fixture'),
            mock.patch.object(batch_mod, 'build_live_batch_embedding_adapter') as build,
        ):
            code, envelope = self.bootstrap()
            build.assert_not_called()
        self.assertEqual((code, envelope['status']), (cli_contract.EXIT_OK, 'ready'))
        self.assertEqual(envelope['result']['resumed_embeddings'], 1)
        self.assertEqual(envelope['result']['embedded'], 0)

    def test_interrupted_publication_restores_old_pair_and_rebuilds_offline(self):
        self.write_fixture()
        self.interrupt('publish')
        store = JsonSourceIndexStore(self.index)
        self.assertEqual(store.count_segments(), 0)
        self.assertEqual(store.metadata, {})
        with store.write_session('fixture_recover_replacement'):
            self.assertEqual([path.read_bytes() for path in self.published], self.previous)
        with (
            renpy_source_bootstrap(self.root, 'replacement-fixture'),
            mock.patch.object(batch_mod, 'build_live_batch_embedding_adapter') as build,
        ):
            code, envelope = self.bootstrap()
            build.assert_not_called()
        self.assertEqual((code, envelope['status']), (cli_contract.EXIT_OK, 'ready'))
        self.assertEqual(envelope['result']['resumed_embeddings'], 1)

    def test_source_change_during_build_rolls_back_publication(self):
        self.write_fixture()
        adapter = source_index_adapter([[1.0, 0.0, 0.0]])
        receipt = adapter.receive.return_value

        def change_source(_request):
            self.write_fixture(2)
            return receipt

        adapter.receive.side_effect = change_source
        with (
            renpy_source_bootstrap(self.root, 'replacement-fixture'),
            mock.patch.object(batch_mod, 'build_live_batch_embedding_adapter', return_value=adapter),
        ):
            code, envelope = self.bootstrap()
        self.assertEqual((code, envelope['status']), (cli_contract.EXIT_BLOCKED, 'failed'))
        self.assertEqual(envelope['result']['error'], 'source_index_material_changed')
        self.assertEqual([path.read_bytes() for path in self.published], self.previous)
        self.assertEqual(len(list(self.index.glob('*.receipt.json'))), 1)


class SourceIndexIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.old_source_index_enabled = batch_mod.SOURCE_INDEX_ENABLED
        self.old_source_index_store_dir = batch_mod.SOURCE_INDEX_STORE_DIR
        self.old_source_index_store = batch_mod._SOURCE_INDEX_STORE
        self.old_rag_store_dir = batch_mod.RAG_STORE_DIR
        self.old_source_index_top_k = batch_mod.SOURCE_INDEX_TOP_K
        self.old_source_index_min_similarity = batch_mod.SOURCE_INDEX_MIN_SIMILARITY
        self.old_source_index_char_limit = batch_mod.SOURCE_INDEX_CHAR_LIMIT

    def tearDown(self):
        batch_mod.SOURCE_INDEX_ENABLED = self.old_source_index_enabled
        batch_mod.SOURCE_INDEX_STORE_DIR = self.old_source_index_store_dir
        batch_mod._SOURCE_INDEX_STORE = self.old_source_index_store
        batch_mod.RAG_STORE_DIR = self.old_rag_store_dir
        batch_mod.SOURCE_INDEX_TOP_K = self.old_source_index_top_k
        batch_mod.SOURCE_INDEX_MIN_SIMILARITY = self.old_source_index_min_similarity
        batch_mod.SOURCE_INDEX_CHAR_LIMIT = self.old_source_index_char_limit

    def make_segment(self, source_id, file_rel_path='script.rpy', source='Hello', start=10, end=13, embedding=None):
        return {
            'source_id': source_id,
            'file_rel_path': file_rel_path,
            'line_start': start,
            'line_end': end,
            'line_span': [start, end],
            'source_text': source,
            'source_checksum': batch_mod.hash_text(source),
            'embedding': embedding or [1.0, 0.0, 0.0],
            'embedding_metadata': {
                'embedding_model': 'gemini-embedding-001',
                'embedding_task_type': 'RETRIEVAL_DOCUMENT',
                'embedding_dim': 3,
                'embedding_text_checksum': batch_mod.hash_text(source),
            },
            'created_at': '2026-06-14T09:00:00',
            'updated_at': '2026-06-14T09:00:00',
        }

    def test_search_segments_reuses_candidate_cache_and_invalidates_on_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonSourceIndexStore(tmp)
            store.upsert_segments([
                self.make_segment('s1', source='Alpha', embedding=[1.0, 0.0, 0.0]),
                self.make_segment('s2', source='Beta', embedding=[0.0, 1.0, 0.0]),
            ])

            results, diagnostics = store.search_segments(
                [1.0, 0.0, 0.0],
                top_k=1,
                min_similarity=0.0,
                embedding_model='gemini-embedding-001',
                embedding_task_type='RETRIEVAL_DOCUMENT',
                embedding_dim=3,
                return_diagnostics=True,
            )

            cache_key = ('gemini-embedding-001', 'RETRIEVAL_DOCUMENT', 3)
            self.assertEqual(results[0]['source_id'], 's1')
            self.assertEqual(diagnostics['segments_seen'], 2)
            self.assertIn(cache_key, store._search_cache)
            cached = store._search_cache[cache_key]

            store.search_segments(
                [0.0, 1.0, 0.0],
                top_k=1,
                min_similarity=0.0,
                embedding_model='gemini-embedding-001',
                embedding_task_type='RETRIEVAL_DOCUMENT',
                embedding_dim=3,
            )
            self.assertIs(store._search_cache[cache_key], cached)

            store.upsert_segments([
                self.make_segment('s3', source='Gamma', embedding=[0.0, 0.0, 1.0]),
            ])
            self.assertEqual(store._search_cache, {})

            results = store.search_segments(
                [0.0, 0.0, 1.0],
                top_k=1,
                min_similarity=0.0,
                embedding_model='gemini-embedding-001',
                embedding_task_type='RETRIEVAL_DOCUMENT',
                embedding_dim=3,
            )
            self.assertEqual(results[0]['source_id'], 's3')

    def test_retrieve_source_hits_enabled_and_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_store_dir = tmp_path / 'source_store'
            unused_rag_store_dir = tmp_path / 'unused_rag_store'
            source_store_dir.mkdir()

            batch_mod.SOURCE_INDEX_ENABLED = True
            batch_mod.SOURCE_INDEX_STORE_DIR = str(source_store_dir)
            batch_mod._SOURCE_INDEX_STORE = None
            batch_mod.RAG_STORE_DIR = str(unused_rag_store_dir)
            batch_mod.SOURCE_INDEX_TOP_K = 2
            batch_mod.SOURCE_INDEX_MIN_SIMILARITY = 0.5
            batch_mod.SOURCE_INDEX_CHAR_LIMIT = 50

            store = JsonSourceIndexStore(str(source_store_dir))
            seed_source_index_identity(store, dim=3)
            seg1 = self.make_segment('s1', source='Good morning everyone', embedding=[1.0, 0.0, 0.0])
            seg2 = self.make_segment('s2', source='See you tomorrow', embedding=[0.0, 1.0, 0.0])
            store.upsert_segments([seg1, seg2])

            target_items = [{'text': 'Good morning'}]
            context_past = []

            with (
                mock.patch('gemini_translate_batch.embed_query_text', return_value=[1.0, 0.0, 0.0]) as mock_embed,
                mock.patch('gemini_translate_batch.RAG_OUTPUT_DIMENSIONALITY', 3),
            ):
                hits, stats = batch_mod.retrieve_source_hits(target_items, context_past)

            self.assertTrue(stats['enabled'])
            self.assertEqual(stats['hit_count'], 1)
            self.assertEqual(len(hits), 1)

            mock_embed.assert_called_once()
            hit = hits[0]
            self.assertEqual(hit['source_id'], 's1')
            self.assertEqual(hit['source_text'], 'Good morning everyone')
            self.assertNotIn('translated_text', hit)
            self.assertAlmostEqual(hit['score'], 1.0)
            self.assertFalse(unused_rag_store_dir.exists())
            self.assertEqual(stats['matched_count'], 1)
            self.assertEqual(stats['below_similarity_count'], 1)
            self.assertEqual(stats['filtered_count'], 0)
            self.assertEqual(stats['truncated_count'], 0)
            self.assertEqual(stats['source_context_chars'], len('Good morning everyone'))
            self.assertEqual(stats['source_context_char_budget'], batch_mod.get_source_index_char_budget())
            self.assertEqual(stats['search_diagnostics']['segments_seen'], 2)

    def test_retrieve_source_hits_filters_stale_embedding_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_store_dir = tmp_path / 'source_store'
            source_store_dir.mkdir()

            batch_mod.SOURCE_INDEX_ENABLED = True
            batch_mod.SOURCE_INDEX_STORE_DIR = str(source_store_dir)
            batch_mod._SOURCE_INDEX_STORE = None
            batch_mod.SOURCE_INDEX_TOP_K = 5
            batch_mod.SOURCE_INDEX_MIN_SIMILARITY = 0.0
            batch_mod.SOURCE_INDEX_CHAR_LIMIT = 50

            stale = self.make_segment('stale', source='Stale source', embedding=[1.0, 0.0, 0.0])
            stale['embedding_metadata']['embedding_task_type'] = 'SEMANTIC_SIMILARITY'
            current = self.make_segment('current', source='Current source', embedding=[0.9, 0.1, 0.0])
            store = JsonSourceIndexStore(str(source_store_dir))
            seed_source_index_identity(store, dim=3)
            store.upsert_segments([stale, current])

            with (
                mock.patch('gemini_translate_batch.embed_query_text', return_value=[1.0, 0.0, 0.0]),
                mock.patch('gemini_translate_batch.RAG_OUTPUT_DIMENSIONALITY', 3),
            ):
                hits, stats = batch_mod.retrieve_source_hits([{'text': 'source'}], [])

            self.assertTrue(stats['enabled'])
            self.assertEqual([hit['source_id'] for hit in hits], ['current'])
            self.assertEqual(stats['filtered_count'], 1)
            self.assertEqual(stats['stale_hits_skipped'], 1)
            self.assertEqual(stats['search_diagnostics']['filtered_embedding_task_type_count'], 1)

    def test_retrieve_source_hits_reports_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_store_dir = tmp_path / 'source_store'
            source_store_dir.mkdir()

            batch_mod.SOURCE_INDEX_ENABLED = True
            batch_mod.SOURCE_INDEX_STORE_DIR = str(source_store_dir)
            batch_mod._SOURCE_INDEX_STORE = None
            batch_mod.SOURCE_INDEX_TOP_K = 1
            batch_mod.SOURCE_INDEX_MIN_SIMILARITY = 0.0
            batch_mod.SOURCE_INDEX_CHAR_LIMIT = 12

            long_source = 'Long source text for truncation'
            segment = self.make_segment('long', source=long_source, embedding=[1.0, 0.0, 0.0])
            store = JsonSourceIndexStore(str(source_store_dir))
            seed_source_index_identity(store, dim=3)
            store.upsert_segments([segment])

            with (
                mock.patch('gemini_translate_batch.embed_query_text', return_value=[1.0, 0.0, 0.0]),
                mock.patch('gemini_translate_batch.RAG_OUTPUT_DIMENSIONALITY', 3),
            ):
                hits, stats = batch_mod.retrieve_source_hits([{'text': 'Long source'}], [])

            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]['source_text'], 'Long sour...')
            self.assertTrue(hits[0]['source_text_truncated'])
            self.assertEqual(stats['truncated_count'], 1)
            self.assertEqual(stats['source_context_chars'], 12)
            self.assertEqual(stats['source_context_char_budget'], batch_mod.get_source_index_char_budget())

    def test_retrieve_source_hits_reports_failure_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_store_dir = tmp_path / 'source_store'
            source_store_dir.mkdir()

            batch_mod.SOURCE_INDEX_ENABLED = True
            batch_mod.SOURCE_INDEX_STORE_DIR = str(source_store_dir)
            batch_mod._SOURCE_INDEX_STORE = None
            store = JsonSourceIndexStore(str(source_store_dir))
            seed_source_index_identity(store)
            store.upsert_segments([
                self.make_segment('s1', source='Hello world', embedding=[1.0, 0.0, 0.0])
            ])

            with mock.patch('gemini_translate_batch.embed_query_text', side_effect=RuntimeError('embed failed')):
                hits, stats = batch_mod.retrieve_source_hits([{'text': 'Hello world'}], [])

            self.assertEqual(hits, [])
            self.assertTrue(stats['enabled'])
            self.assertEqual(stats['failure_reason'], 'retrieval_error')
            self.assertNotIn('embed failed', str(stats))
            self.assertEqual(stats.get('error_category'), 'internal_error')
            self.assertEqual(stats.get('exception_type'), 'RuntimeError')
            self.assertEqual(
                stats['source_context_char_budget'],
                batch_mod.get_source_index_char_budget(),
            )

    def test_retrieve_source_hits_degrades_when_source_store_is_locked(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_store_dir = tmp_path / 'source_store'
            source_store_dir.mkdir()
            lock_path = source_store_dir / '.source_index.lock'
            lock_path.write_text(
                json.dumps({
                    'operation': 'bootstrap_source_index',
                    'owner': socket.gethostname(),
                    'pid': os.getpid(),
                    'created_at': now_iso(),
                }),
                encoding='utf-8',
            )

            batch_mod.SOURCE_INDEX_ENABLED = True
            batch_mod.SOURCE_INDEX_STORE_DIR = str(source_store_dir)
            batch_mod._SOURCE_INDEX_STORE = None
            batch_mod.SOURCE_INDEX_TOP_K = 5
            batch_mod.SOURCE_INDEX_MIN_SIMILARITY = 0.0

            hits, stats = batch_mod.retrieve_source_hits([{'text': 'Hello world'}], [])

            self.assertEqual(hits, [])
            self.assertTrue(stats['enabled'])
            self.assertEqual(stats['reason'], 'empty_source_store')
            self.assertEqual(stats['source_context_char_budget'], batch_mod.get_source_index_char_budget())

    def test_retrieve_source_hits_skips_incompatible_store_without_mixing(self):
        with tempfile.TemporaryDirectory() as tmp:
            source_store_dir = Path(tmp) / 'source_store'
            source_store_dir.mkdir()
            batch_mod.SOURCE_INDEX_ENABLED = True
            batch_mod.SOURCE_INDEX_STORE_DIR = str(source_store_dir)
            batch_mod._SOURCE_INDEX_STORE = None
            store = JsonSourceIndexStore(str(source_store_dir))
            store.upsert_segments([
                self.make_segment('s1', source='Hello world', embedding=[1.0, 0.0, 0.0])
            ])
            with mock.patch('gemini_translate_batch.embed_query_text', return_value=[1.0, 0.0, 0.0]):
                hits, stats = batch_mod.retrieve_source_hits([{'text': 'Hello world'}], [])
            self.assertEqual(hits, [])
            self.assertEqual(stats.get('reason'), 'rebuild_store')
            self.assertEqual(stats.get('action'), 'rebuild_store')
            self.assertFalse(stats.get('embedding_compatibility', {}).get('compatible', True))

    def test_source_index_disabled_does_not_read_store_or_add_prompt_context(self):
        batch_mod.SOURCE_INDEX_ENABLED = False

        with mock.patch('gemini_translate_batch.get_source_index_store') as store_mock:
            hits, stats = batch_mod.retrieve_source_hits([{'text': 'Hello world'}], [])

        self.assertEqual(hits, [])
        self.assertEqual(stats, {'enabled': False})
        store_mock.assert_not_called()
        reference_blocks = prompt_context.build_reference_blocks(
            include_translation_memory=False,
            source_hits=hits,
        )
        self.assertNotIn('RELATED PROJECT CONTEXT:', reference_blocks)

    def test_format_source_hits_block_and_prompt_injection(self):
        hits = [
            {
                'source_id': 's1',
                'file_rel_path': 'script.rpy',
                'line_start': 10,
                'line_end': 12,
                'source_text': 'Hello world',
                'translated_text': '你好世界',
                'score': 0.95,
            },
            {
                'source_id': 's2',
                'file_rel_path': 'other.rpy',
                'line_start': 5,
                'line_end': 5,
                'source_text': 'Untranslated text',
                'score': 0.82,
            }
        ]

        formatted = prompt_context.format_source_hits_block(hits)
        expected_line1 = "- [script.rpy:10-12 score=0.950] Source excerpt: Hello world"
        expected_line2 = "- [other.rpy:5-5 score=0.820] Source excerpt: Untranslated text"
        self.assertIn(expected_line1, formatted)
        self.assertIn(expected_line2, formatted)
        self.assertNotIn('你好世界', formatted)
        self.assertNotIn('Translation:', formatted)
        self.assertNotIn('(untranslated)', formatted)

        ref_blocks = prompt_context.build_reference_blocks(source_hits=hits)
        self.assertIn('RELATED PROJECT CONTEXT:', ref_blocks)
        self.assertIn(expected_line1, ref_blocks)
        self.assertIn(expected_line2, ref_blocks)

    @mock.patch.object(batch_mod, "_batch_plan_source_identity",
                       new=lambda jobs: batch_mod.translation_plan.SourceIdentity(engine="renpy"))
    def test_create_batch_package_source_index_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            tl_dir = tmp_path / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            rpy_path = tl_dir / 'script.rpy'
            rpy_path.write_text(
                "# game/script.rpy:10\n"
                "translate schinese start_f3396d11:\n"
                "    # \"Hello world\"\n"
                "    \"你好世界\"\n",
                encoding='utf-8',
            )

            jobs_dir = tmp_path / 'jobs'
            jobs_dir.mkdir()

            old_tl_dir = batch_mod.legacy.TL_DIR
            old_base_dir = batch_mod.legacy.BASE_DIR
            old_jobs_dir = batch_mod.BATCH_JOBS_DIR
            old_latest_manifest_file = batch_mod.LATEST_MANIFEST_FILE

            try:
                batch_mod.legacy.TL_DIR = str(tl_dir)
                batch_mod.legacy.BASE_DIR = str(tmp_path)
                batch_mod.BATCH_JOBS_DIR = str(jobs_dir)
                batch_mod.LATEST_MANIFEST_FILE = str(jobs_dir / 'latest_manifest.txt')

                batch_mod.SOURCE_INDEX_ENABLED = True
                batch_mod.SOURCE_INDEX_TOP_K = 2
                batch_mod.SOURCE_INDEX_MIN_SIMILARITY = 0.0
                batch_mod.SOURCE_INDEX_CHAR_LIMIT = 20
                source_store_dir = tmp_path / 'source_store'
                source_store_dir.mkdir()
                batch_mod.SOURCE_INDEX_STORE_DIR = str(source_store_dir)
                batch_mod._SOURCE_INDEX_STORE = None

                store = JsonSourceIndexStore(str(source_store_dir))
                store.set_metadata(schema_version=batch_mod.SOURCE_INDEX_SCHEMA_VERSION)
                seed_source_index_identity(store, dim=3)
                seg = self.make_segment('s1', source='Hello world', embedding=[1.0, 0.0, 0.0])
                stale_seg = self.make_segment('stale', source='Stale source', embedding=[1.0, 0.0, 0.0])
                stale_seg['embedding_metadata']['embedding_task_type'] = 'SEMANTIC_SIMILARITY'
                store.upsert_segments([seg, stale_seg])

                # Mock pending file jobs so we bypass the file scanner
                mock_jobs = [
                    {
                        'file_rel_path': 'script.rpy',
                        'file_path': str(rpy_path),
                        'task_count': 1,
                        'tasks': [
                            {
                                'id': 'script.rpy:4:0',
                                'text': 'Hello world',
                                'line': 4,
                                'start': 0,
                                'end': 11,
                                'speaker_id': 'n',
                                'speaker_name': 'Noah',
                                'progress_entry': 'task:4:0',
                            }
                        ]
                    }
                ]

                with (
                    mock.patch('gemini_translate_batch.collect_pending_file_jobs', return_value=mock_jobs),
                    mock.patch('gemini_translate_batch.embed_query_text', return_value=[1.0, 0.0, 0.0]),
                    mock.patch('gemini_translate_batch.RAG_OUTPUT_DIMENSIONALITY', 3),
                    mock.patch('gemini_translate_batch.legacy.run_prepare_steps'),
                ):
                    manifest_path = batch_mod.create_batch_package(skip_prepare=True)

                self.assertIsNotNone(manifest_path)
                self.assertTrue(os.path.exists(manifest_path))

                with open(manifest_path, 'r', encoding='utf-8') as f:
                    manifest_data = json.load(f)

                self.assertTrue(manifest_data.get('source_index_enabled'))
                self.assertEqual(manifest_data['source_index_store_path'], str(source_store_dir))
                self.assertEqual(manifest_data['source_index_settings']['top_k'], batch_mod.SOURCE_INDEX_TOP_K)
                self.assertEqual(manifest_data['source_index_settings']['schema_version'], batch_mod.SOURCE_INDEX_SCHEMA_VERSION)
                self.assertEqual(
                    manifest_data['source_index_settings']['char_budget_per_chunk'],
                    batch_mod.get_source_index_char_budget(),
                )
                self.assertIn('source_index_summary', manifest_data)

                summary = manifest_data['source_index_summary']
                self.assertEqual(summary['schema_version'], batch_mod.SOURCE_INDEX_SCHEMA_VERSION)
                self.assertEqual(summary['store_schema_versions'], [batch_mod.SOURCE_INDEX_SCHEMA_VERSION])
                self.assertEqual(
                    summary['per_chunk_char_budget'],
                    batch_mod.get_source_index_char_budget(),
                )
                self.assertEqual(summary['chunks_with_source_hits'], 1)
                self.assertEqual(summary['source_hit_count'], 1)
                self.assertEqual(summary['source_context_truncation_count'], 0)
                self.assertEqual(summary['source_context_char_count'], len('Hello world'))
                self.assertEqual(
                    summary['source_context_char_budget'],
                    batch_mod.get_source_index_char_budget(),
                )
                self.assertEqual(summary['source_filtered_count'], 1)
                self.assertEqual(summary['stale_hits_skipped'], 1)
                self.assertEqual(summary['below_similarity_count'], 0)
                self.assertEqual(summary['source_retrieval_failure_reasons'], {})

                requests_path = os.path.join(os.path.dirname(manifest_path), 'requests.jsonl')
                self.assertTrue(os.path.exists(requests_path))
                with open(requests_path, 'r', encoding='utf-8') as f:
                    request_line = json.loads(f.readline())

                user_prompt = request_line['request']['contents'][0]['parts'][0]['text']
                self.assertIn('RELATED PROJECT CONTEXT:', user_prompt)
                self.assertIn('Source excerpt: Hello world', user_prompt)
                self.assertNotIn('Hello world -> (untranslated)', user_prompt)

            finally:
                batch_mod.legacy.TL_DIR = old_tl_dir
                batch_mod.legacy.BASE_DIR = old_base_dir
                batch_mod.BATCH_JOBS_DIR = old_jobs_dir
                batch_mod.LATEST_MANIFEST_FILE = old_latest_manifest_file


if __name__ == '__main__':
    unittest.main()
