import ast
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import importlib
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

import gemini_translate_batch as batch_mod
from context_engine.embedding_backend import EmbeddingBackendError, EmbeddingErrorCategory
from context_engine import prompt_context
from context_engine import rag_memory
from context_engine import story_memory
from quality_review import translation_core
import translator_runtime as runtime


GOLDEN_BATCH_FIXTURE_DIR = Path(__file__).parents[1] / 'fixtures' / 'golden_batch_minimal'
GOLDEN_REVISION_FIXTURE_DIR = Path(__file__).parents[1] / 'fixtures' / 'golden_revision_minimal'
GOLDEN_KEYWORD_FIXTURE_DIR = Path(__file__).parents[1] / 'fixtures' / 'golden_keyword_minimal'
UPDATE_GOLDEN_BATCH_ENV = 'UPDATE_GOLDEN_BATCH'
UPDATE_GOLDEN_REVISION_ENV = 'UPDATE_GOLDEN_REVISION'
UPDATE_GOLDEN_KEYWORD_ENV = 'UPDATE_GOLDEN_KEYWORD'



def _batch_embedding_receipt(vectors):
    return {
        'response_payload': {
            'schema_version': 1,
            'rows': [{'index': index, 'vector': vector} for index, vector in enumerate(vectors)],
            'invalid_usage': False,
        },
        'usage_metadata': {'total_tokens': 12},
    }


def _mock_bootstrap_adapter(vectors):
    adapter = mock.Mock(receive=mock.Mock(return_value=_batch_embedding_receipt(vectors)))
    return mock.patch.object(batch_mod, 'build_live_batch_embedding_adapter', return_value=adapter)


@contextmanager
def _renpy_history_bootstrap(root):
    with (
        mock.patch.multiple(batch_mod, RAG_ENABLED=True, RAG_STORE_DIR=str(root / 'rag'),
                            RAG_OUTPUT_DIMENSIONALITY=3, _RAG_STORE=None,
                            RAG_EMBEDDING_BACKEND='gemini', load_batch_settings=mock.DEFAULT),
        mock.patch.multiple(batch_mod.legacy, BASE_DIR=str(root), TL_DIR=str(root / 'tl'),
                            INCLUDE_FILES=set(), INCLUDE_PREFIXES=set(), API_KEYS=[],
                            MODEL_ROUTING_CONFIG=None, load_config=mock.DEFAULT,
                            load_translator_settings=mock.DEFAULT, load_glossary=mock.DEFAULT),
        mock.patch.object(batch_mod.legacy, 'current_project_engine', return_value='renpy'),
    ):
        yield


def _run_history_bootstrap(parser, *options):
    args = parser.parse_args(['bootstrap-rag', '--output', 'json', '--strict-exit-codes', *options])
    with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
        code = batch_mod.run_machine_command(parser, args)
    return code, json.loads(stdout.getvalue())


class BatchRagRegressionTests(unittest.TestCase):
    @mock.patch.object(batch_mod, 'BATCH_THINKING_LEVEL', 'minimal')
    def test_generation_configs_filter_sampling_by_effective_model(self):
        items = [{
            'id': 'script.rpy:1:0',
            'text': 'Hello',
            'translation': '你好',
        }]
        builders = (
            lambda model: batch_mod.build_generation_config(items, model=model),
            lambda model: batch_mod.build_revision_generation_config(items, model=model),
            lambda model: batch_mod.build_keyword_generation_config(model=model),
        )
        for builder in builders:
            with self.subTest(builder=builder):
                new_config = builder('gemini/gemini-3.5-flash')
                self.assertNotIn('temperature', new_config)
                self.assertIn('max_output_tokens', new_config)
                self.assertEqual(
                    new_config['thinking_config']['thinking_level'],
                    batch_mod.BATCH_THINKING_LEVEL.upper(),
                )

                old_config = builder('gemini-3.1-flash-lite')
                self.assertEqual(old_config['temperature'], batch_mod.BATCH_TEMPERATURE)

    def test_empty_thinking_level_omits_thinking_config_and_warning(self):
        old_values = {
            'model': batch_mod.BATCH_MODEL,
            'thinking_level': batch_mod.BATCH_THINKING_LEVEL,
        }
        try:
            batch_mod.BATCH_MODEL = 'gemini-3.1-flash-lite'
            batch_mod.BATCH_THINKING_LEVEL = ''

            config = batch_mod.build_generation_config([
                {
                    'id': 'script.rpy:1:0',
                    'text': 'Hello',
                }
            ])
            warnings = batch_mod.get_batch_risk_warnings()
        finally:
            batch_mod.BATCH_MODEL = old_values['model']
            batch_mod.BATCH_THINKING_LEVEL = old_values['thinking_level']

        self.assertNotIn('thinking_config', config)
        self.assertFalse(any('thinking_level' in warning for warning in warnings))

    @mock.patch.object(batch_mod, "_batch_plan_source_identity",
                       new=lambda jobs: batch_mod.translation_plan.SourceIdentity(engine="renpy"))
    def test_build_chunks_keeps_context_task_dicts(self):
        old_values = {
            'target_size': batch_mod.BATCH_TARGET_SIZE,
            'target_chars': batch_mod.BATCH_TARGET_CHARS,
            'context_before': batch_mod.BATCH_CONTEXT_BEFORE,
            'context_after': batch_mod.BATCH_CONTEXT_AFTER,
            'rag_enabled': batch_mod.RAG_ENABLED,
            'story_enabled': batch_mod.STORY_MEMORY_ENABLED,
        }
        try:
            batch_mod.BATCH_TARGET_SIZE = 1
            batch_mod.BATCH_CONTEXT_BEFORE = 1
            batch_mod.BATCH_CONTEXT_AFTER = 1
            batch_mod.RAG_ENABLED = False
            batch_mod.STORY_MEMORY_ENABLED = False

            chunks = batch_mod.build_chunks([
                {
                    'file_rel_path': 'script.rpy',
                    'file_path': 'script.rpy',
                    'tasks': [
                        {
                            'id': 'script.rpy:1:0',
                            'text': 'Before line',
                            'line': 1,
                            'start': 0,
                            'end': 11,
                            'speaker_id': 'e',
                            'speaker_name': 'Eileen',
                            'progress_entry': 'task:1:0',
                        },
                        {
                            'id': 'script.rpy:2:0',
                            'text': 'Target line',
                            'line': 2,
                            'start': 0,
                            'end': 11,
                            'speaker_id': 'n',
                            'speaker_name': 'Noah',
                            'progress_entry': 'task:2:0',
                        },
                        {
                            'id': 'script.rpy:3:0',
                            'text': 'After line',
                            'line': 3,
                            'start': 0,
                            'end': 10,
                            'speaker_id': 'e',
                            'speaker_name': 'Eileen',
                            'progress_entry': 'task:3:0',
                        },
                    ],
                }
            ])
        finally:
            batch_mod.BATCH_TARGET_SIZE = old_values['target_size']
            batch_mod.BATCH_TARGET_CHARS = old_values['target_chars']
            batch_mod.BATCH_CONTEXT_BEFORE = old_values['context_before']
            batch_mod.BATCH_CONTEXT_AFTER = old_values['context_after']
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.STORY_MEMORY_ENABLED = old_values['story_enabled']

        self.assertEqual(chunks[1]['context_past'][0]['speaker_name'], 'Eileen')
        self.assertEqual(chunks[1]['context_past'][0]['progress_entry'], 'task:1:0')
        self.assertEqual(chunks[1]['context_future'][0]['speaker_name'], 'Eileen')

    @mock.patch.object(batch_mod, "_batch_plan_source_identity",
                       new=lambda jobs: batch_mod.translation_plan.SourceIdentity(engine="renpy"))
    def test_build_chunks_respects_source_char_limit(self):
        old_values = {
            'target_size': batch_mod.BATCH_TARGET_SIZE,
            'target_chars': batch_mod.BATCH_TARGET_CHARS,
            'context_before': batch_mod.BATCH_CONTEXT_BEFORE,
            'context_after': batch_mod.BATCH_CONTEXT_AFTER,
            'rag_enabled': batch_mod.RAG_ENABLED,
            'story_enabled': batch_mod.STORY_MEMORY_ENABLED,
        }
        try:
            batch_mod.BATCH_TARGET_SIZE = 20
            batch_mod.BATCH_TARGET_CHARS = 10
            batch_mod.BATCH_CONTEXT_BEFORE = 1
            batch_mod.BATCH_CONTEXT_AFTER = 1
            batch_mod.RAG_ENABLED = False
            batch_mod.STORY_MEMORY_ENABLED = False

            tasks = []
            for index, text in enumerate(['x' * 12, 'short', 'small', 'tiny']):
                tasks.append({
                    'id': f'script.rpy:{index}:0',
                    'text': text,
                    'line': index,
                    'start': 0,
                    'end': len(text),
                })

            chunks = batch_mod.build_chunks([{
                'file_rel_path': 'script.rpy',
                'file_path': 'script.rpy',
                'tasks': tasks,
            }])
        finally:
            batch_mod.BATCH_TARGET_SIZE = old_values['target_size']
            batch_mod.BATCH_TARGET_CHARS = old_values['target_chars']
            batch_mod.BATCH_CONTEXT_BEFORE = old_values['context_before']
            batch_mod.BATCH_CONTEXT_AFTER = old_values['context_after']
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.STORY_MEMORY_ENABLED = old_values['story_enabled']

        self.assertEqual([len(chunk['items']) for chunk in chunks], [1, 2, 1])
        self.assertEqual([chunk['source_char_count'] for chunk in chunks], [12, 10, 4])
        self.assertEqual(chunks[0]['items'][0]['text'], 'x' * 12)

    @mock.patch.object(batch_mod, "_batch_plan_source_identity",
                       new=lambda jobs: batch_mod.translation_plan.SourceIdentity(engine="renpy"))
    def test_build_chunks_injects_lexical_glossary_without_rag(self):
        old_values = {
            'target_size': batch_mod.BATCH_TARGET_SIZE,
            'target_chars': batch_mod.BATCH_TARGET_CHARS,
            'context_before': batch_mod.BATCH_CONTEXT_BEFORE,
            'context_after': batch_mod.BATCH_CONTEXT_AFTER,
            'rag_enabled': batch_mod.RAG_ENABLED,
            'story_enabled': batch_mod.STORY_MEMORY_ENABLED,
        }
        old_preserve_terms = list(batch_mod.legacy.PRESERVE_TERMS or [])
        try:
            batch_mod.BATCH_TARGET_SIZE = 1
            batch_mod.BATCH_CONTEXT_BEFORE = 1
            batch_mod.BATCH_CONTEXT_AFTER = 1
            batch_mod.RAG_ENABLED = False
            batch_mod.STORY_MEMORY_ENABLED = False
            batch_mod.legacy.PRESERVE_TERMS = ['Sample Ensemble']

            sample_text = 'Hello Sample Ensemble'
            chunks = batch_mod.build_chunks([
                {
                    'file_rel_path': 'script.rpy',
                    'file_path': 'script.rpy',
                    'tasks': [
                        {
                            'id': 'script.rpy:1:0',
                            'text': sample_text,
                            'line': 0,
                            'start': 0,
                            'end': len(sample_text),
                            'block_name': 'script.rpy::start',
                        },
                    ],
                }
            ])
        finally:
            batch_mod.BATCH_TARGET_SIZE = old_values['target_size']
            batch_mod.BATCH_TARGET_CHARS = old_values['target_chars']
            batch_mod.BATCH_CONTEXT_BEFORE = old_values['context_before']
            batch_mod.BATCH_CONTEXT_AFTER = old_values['context_after']
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.STORY_MEMORY_ENABLED = old_values['story_enabled']
            batch_mod.legacy.PRESERVE_TERMS = old_preserve_terms

        self.assertTrue(chunks)
        hits = chunks[0].get('glossary_hits') or []
        self.assertTrue(any(str(hit.get('source') or '') == 'Sample Ensemble' for hit in hits))
        self.assertNotIn('story_hits', chunks[0])
        user_prompt = str(chunks[0].get('user_prompt') or '')
        self.assertIn('Existing glossary entries:', user_prompt)
        self.assertIn('Preserve: Sample Ensemble', user_prompt)
        self.assertNotIn('LOCKED TERMS:', user_prompt)

    @mock.patch.object(batch_mod, "_batch_plan_source_identity",
                       new=lambda jobs: batch_mod.translation_plan.SourceIdentity(engine="renpy"))
    def test_build_chunks_lexical_glossary_covers_normalize_and_non_translatable(self):
        old_values = {
            'target_size': batch_mod.BATCH_TARGET_SIZE,
            'target_chars': batch_mod.BATCH_TARGET_CHARS,
            'context_before': batch_mod.BATCH_CONTEXT_BEFORE,
            'context_after': batch_mod.BATCH_CONTEXT_AFTER,
            'rag_enabled': batch_mod.RAG_ENABLED,
            'story_enabled': batch_mod.STORY_MEMORY_ENABLED,
        }
        old_preserve_terms = list(batch_mod.legacy.PRESERVE_TERMS or [])
        old_normalize_map = dict(batch_mod.legacy.NORMALIZE_TRANSLATION_MAP or {})
        old_non_translatable = set(getattr(batch_mod.legacy, 'NON_TRANSLATABLE_EXACT', set()) or [])
        try:
            batch_mod.BATCH_TARGET_SIZE = 10
            batch_mod.BATCH_CONTEXT_BEFORE = 1
            batch_mod.BATCH_CONTEXT_AFTER = 1
            batch_mod.RAG_ENABLED = False
            batch_mod.STORY_MEMORY_ENABLED = False
            batch_mod.legacy.PRESERVE_TERMS = ['Director B']
            batch_mod.legacy.NORMALIZE_TRANSLATION_MAP = {'setlist': '曲目单'}
            batch_mod.legacy.NON_TRANSLATABLE_EXACT = {'Sample Ensemble'}

            sample_text = 'Sample Ensemble setlist and Director B'
            chunks = batch_mod.build_chunks([
                {
                    'file_rel_path': 'script.rpy',
                    'file_path': 'script.rpy',
                    'tasks': [
                        {
                            'id': 'script.rpy:1:0',
                            'text': sample_text,
                            'line': 0,
                            'start': 0,
                            'end': len(sample_text),
                            'block_name': 'script.rpy::start',
                        },
                    ],
                }
            ])
        finally:
            batch_mod.BATCH_TARGET_SIZE = old_values['target_size']
            batch_mod.BATCH_TARGET_CHARS = old_values['target_chars']
            batch_mod.BATCH_CONTEXT_BEFORE = old_values['context_before']
            batch_mod.BATCH_CONTEXT_AFTER = old_values['context_after']
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.STORY_MEMORY_ENABLED = old_values['story_enabled']
            batch_mod.legacy.PRESERVE_TERMS = old_preserve_terms
            batch_mod.legacy.NORMALIZE_TRANSLATION_MAP = old_normalize_map
            batch_mod.legacy.NON_TRANSLATABLE_EXACT = old_non_translatable

        self.assertEqual(len(chunks), 1)
        hits = chunks[0].get('glossary_hits') or []
        pushed = {(hit.get('source'), hit.get('kind')) for hit in hits}
        self.assertIn(('setlist', 'normalize'), pushed)
        self.assertIn(('Sample Ensemble', 'non_translatable'), pushed)
        self.assertIn(('Director B', 'preserve'), pushed)
        user_prompt = str(chunks[0].get('user_prompt') or '')
        self.assertIn('Existing mapping: setlist -> 曲目单', user_prompt)
        self.assertIn('Non-translatable: Sample Ensemble', user_prompt)
        self.assertIn('Preserve: Director B', user_prompt)
        self.assertNotIn('LOCKED TERMS:', user_prompt)

    @mock.patch.object(batch_mod, "_batch_plan_source_identity",
                       new=lambda jobs: batch_mod.translation_plan.SourceIdentity(engine="renpy"))
    def test_build_chunks_embeds_plan_request_fields(self):
        old_values = {
            'target_size': batch_mod.BATCH_TARGET_SIZE,
            'target_chars': batch_mod.BATCH_TARGET_CHARS,
            'context_before': batch_mod.BATCH_CONTEXT_BEFORE,
            'context_after': batch_mod.BATCH_CONTEXT_AFTER,
            'rag_enabled': batch_mod.RAG_ENABLED,
            'story_enabled': batch_mod.STORY_MEMORY_ENABLED,
        }
        try:
            batch_mod.BATCH_TARGET_SIZE = 1
            batch_mod.BATCH_CONTEXT_BEFORE = 1
            batch_mod.BATCH_CONTEXT_AFTER = 1
            batch_mod.RAG_ENABLED = False
            batch_mod.STORY_MEMORY_ENABLED = False

            chunks = batch_mod.build_chunks([
                {
                    'file_rel_path': 'script.rpy',
                    'file_path': 'script.rpy',
                    'tasks': [
                        {
                            'id': 'script.rpy:1:0',
                            'text': 'Target line',
                            'line': 0,
                            'start': 0,
                            'end': 11,
                            'block_name': 'script.rpy::start',
                        },
                    ],
                }
            ])
        finally:
            batch_mod.BATCH_TARGET_SIZE = old_values['target_size']
            batch_mod.BATCH_TARGET_CHARS = old_values['target_chars']
            batch_mod.BATCH_CONTEXT_BEFORE = old_values['context_before']
            batch_mod.BATCH_CONTEXT_AFTER = old_values['context_after']
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.STORY_MEMORY_ENABLED = old_values['story_enabled']

        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        for field in (
            'request_id',
            'plan_id',
            'chunk_id',
            'system_instruction',
            'user_prompt',
            'response_schema',
            'prompt_fingerprint',
            'request_fingerprint',
        ):
            self.assertTrue(chunk.get(field), field)

        row = batch_mod.build_batch_request(chunk)
        self.assertEqual(row['key'], chunk['key'])
        self.assertEqual(row['request_id'], chunk['request_id'])
        self.assertEqual(row['prompt_fingerprint'], chunk['prompt_fingerprint'])
        self.assertEqual(row['request_fingerprint'], chunk['request_fingerprint'])
        self.assertEqual(
            row['request']['contents'][0]['parts'][0]['text'],
            chunk['user_prompt'],
        )
        self.assertEqual(
            row['request']['system_instruction']['parts'][0]['text'],
            chunk['system_instruction'],
        )
        self.assertEqual(
            row['request']['generation_config']['response_json_schema'],
            chunk['response_schema'],
        )

    @mock.patch.object(batch_mod, "_batch_plan_source_identity",
                       new=lambda jobs: batch_mod.translation_plan.SourceIdentity(engine="renpy"))
    def test_build_retry_subchunk_rebuilds_canonical_plan_request(self):
        old_values = {
            'target_size': batch_mod.BATCH_TARGET_SIZE,
            'target_chars': batch_mod.BATCH_TARGET_CHARS,
            'context_before': batch_mod.BATCH_CONTEXT_BEFORE,
            'context_after': batch_mod.BATCH_CONTEXT_AFTER,
            'rag_enabled': batch_mod.RAG_ENABLED,
            'story_enabled': batch_mod.STORY_MEMORY_ENABLED,
        }
        old_preserve_terms = list(batch_mod.legacy.PRESERVE_TERMS or [])
        old_normalize_map = dict(batch_mod.legacy.NORMALIZE_TRANSLATION_MAP or {})
        old_non_translatable = set(getattr(batch_mod.legacy, 'NON_TRANSLATABLE_EXACT', set()) or [])
        try:
            batch_mod.BATCH_TARGET_SIZE = 10
            batch_mod.BATCH_CONTEXT_BEFORE = 1
            batch_mod.BATCH_CONTEXT_AFTER = 1
            batch_mod.RAG_ENABLED = False
            batch_mod.STORY_MEMORY_ENABLED = False
            batch_mod.legacy.PRESERVE_TERMS = []
            batch_mod.legacy.NORMALIZE_TRANSLATION_MAP = {}
            batch_mod.legacy.NON_TRANSLATABLE_EXACT = {'Sample Ensemble'}

            sample_text = 'Sample Ensemble'
            chunks = batch_mod.build_chunks([
                {
                    'file_rel_path': 'script.rpy',
                    'file_path': 'script.rpy',
                    'tasks': [
                        {
                            'id': 'script.rpy:1:0',
                            'text': sample_text,
                            'line': 0,
                            'start': 0,
                            'end': len(sample_text),
                            'block_name': 'script.rpy::start',
                        },
                        {
                            'id': 'script.rpy:2:0',
                            'text': 'Second line',
                            'line': 1,
                            'start': 0,
                            'end': 11,
                            'block_name': 'script.rpy::start',
                        },
                    ],
                }
            ])
            parent = chunks[0]
            subchunk = batch_mod.build_retry_subchunk(parent, 0, 1, 1)
            row = batch_mod.build_batch_request(subchunk)
        finally:
            batch_mod.BATCH_TARGET_SIZE = old_values['target_size']
            batch_mod.BATCH_TARGET_CHARS = old_values['target_chars']
            batch_mod.BATCH_CONTEXT_BEFORE = old_values['context_before']
            batch_mod.BATCH_CONTEXT_AFTER = old_values['context_after']
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.STORY_MEMORY_ENABLED = old_values['story_enabled']
            batch_mod.legacy.PRESERVE_TERMS = old_preserve_terms
            batch_mod.legacy.NORMALIZE_TRANSLATION_MAP = old_normalize_map
            batch_mod.legacy.NON_TRANSLATABLE_EXACT = old_non_translatable

        self.assertTrue(batch_mod._chunk_has_plan_request(subchunk))
        self.assertNotEqual(subchunk['request_id'], parent['request_id'])
        self.assertEqual(row['request_id'], subchunk['request_id'])
        system_text = row['request']['system_instruction']['parts'][0]['text']
        self.assertIn('Keep all person names in English; do not translate names.', system_text)
        self.assertIn('No markdown, no Pinyin, no explanations.', system_text)
        user_prompt = row['request']['contents'][0]['parts'][0]['text']
        self.assertIn('Non-translatable: Sample Ensemble', user_prompt)
        self.assertIn('TARGET:', user_prompt)

    def test_format_history_hits_block_shows_source_translation_pair(self):
        block = batch_mod.format_history_hits_block([
            {
                'file_rel_path': 'script.rpy',
                'line_start': 10,
                'line_end': 12,
                'score': 0.8123,
                'quality_state': 'seed',
                'source_text': 'Aether Gate',
                'translated_text': '\u4ee5\u592a\u95e8',
            }
        ])

        self.assertIn('Source: Aether Gate -> Translation: \u4ee5\u592a\u95e8', block)
        self.assertIn('score=0.812', block)

    def test_format_history_hits_block_compares_untruncated_text(self):
        shared_prefix = 'A' * batch_mod.RAG_HISTORY_CHAR_LIMIT
        block = batch_mod.format_history_hits_block([
            {
                'file_rel_path': 'script.rpy',
                'line_start': 10,
                'line_end': 12,
                'score': 0.8123,
                'quality_state': 'seed',
                'source_text': shared_prefix + 'S',
                'translated_text': shared_prefix + 'T',
            }
        ])

        self.assertIn(' Source: ', block)
        self.assertIn(' -> Translation: ', block)
        self.assertNotIn('] Translation: ', block)

    def test_embed_history_records_uses_source_text_only(self):
        record = batch_mod.build_rag_record(
            'script.rpy',
            [{'line_number': 3, 'source': 'Aether Gate', 'translation': '\u4ee5\u592a\u95e8'}],
            'seed',
        )

        with mock.patch.object(batch_mod, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]) as embed_mock:
            embedded = batch_mod.embed_history_records([record])

        embed_mock.assert_called_once_with(['Aether Gate'], batch_mod.RAG_DOCUMENT_TASK_TYPE)
        self.assertEqual(embedded[0]['embedding_text_kind'], 'source_text')
        self.assertEqual(embedded[0]['embedding_text_checksum'], batch_mod.hash_text('Aether Gate'))

    def test_prepare_rag_store_bootstraps_all_allowed_tl_files(self):
        old_values = {
            'rag_enabled': batch_mod.RAG_ENABLED,
            'rag_bootstrap': batch_mod.RAG_BOOTSTRAP_ON_BUILD,
            'rag_store_dir': batch_mod.RAG_STORE_DIR,
            'rag_store': batch_mod._RAG_STORE,
            'rag_dim': batch_mod.RAG_OUTPUT_DIMENSIONALITY,
            'rag_segment_lines': batch_mod.RAG_SEGMENT_LINES,
            'base_dir': batch_mod.legacy.BASE_DIR,
            'tl_dir': batch_mod.legacy.TL_DIR,
            'include_files': set(batch_mod.legacy.INCLUDE_FILES),
            'include_prefixes': set(batch_mod.legacy.INCLUDE_PREFIXES),
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tl_dir = root / 'game' / 'tl' / 'schinese'
                tl_dir.mkdir(parents=True)
                pending_file = tl_dir / 'pending.rpy'
                memory_file = tl_dir / 'memory.rpy'
                pending_file.write_text('old "Needs translation"\nnew ""\n', encoding='utf-8')
                memory_file.write_text('old "Aether Gate"\nnew "\u4ee5\u592a\u95e8"\n', encoding='utf-8')

                batch_mod.RAG_ENABLED = True
                batch_mod.RAG_BOOTSTRAP_ON_BUILD = True
                batch_mod.RAG_STORE_DIR = str(root / 'rag_store')
                batch_mod.RAG_OUTPUT_DIMENSIONALITY = 3
                batch_mod.RAG_SEGMENT_LINES = 4
                batch_mod._RAG_STORE = None
                batch_mod.legacy.BASE_DIR = str(root)
                batch_mod.legacy.TL_DIR = str(tl_dir)
                batch_mod.legacy.INCLUDE_FILES = set()
                batch_mod.legacy.INCLUDE_PREFIXES = set()

                embedded_inputs = []

                def fake_embed(contents, task_type):
                    embedded_inputs.extend(contents)
                    return [[1.0, 0.0, 0.0] for _ in contents]

                file_jobs = [{
                    'file_rel_path': 'pending.rpy',
                    'file_path': str(pending_file),
                    'task_count': 1,
                    'tasks': [],
                }]
                with mock.patch.object(batch_mod, 'embed_texts', side_effect=fake_embed):
                    summary = batch_mod.prepare_rag_store(file_jobs)

                store = batch_mod.get_rag_store()
                records = list(store.history.values())

            self.assertEqual(summary['scan_scope'], 'all_files')
            self.assertEqual(summary['files_scanned'], 2)
            self.assertEqual(summary['scanned'], 1)
            self.assertEqual(summary['upserted'], 1)
            self.assertEqual(embedded_inputs, ['Aether Gate'])
            self.assertEqual(records[0]['source_text'], 'Aether Gate')
            self.assertEqual(records[0]['translated_text'], '\u4ee5\u592a\u95e8')
        finally:
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.RAG_BOOTSTRAP_ON_BUILD = old_values['rag_bootstrap']
            batch_mod.RAG_STORE_DIR = old_values['rag_store_dir']
            batch_mod._RAG_STORE = old_values['rag_store']
            batch_mod.RAG_OUTPUT_DIMENSIONALITY = old_values['rag_dim']
            batch_mod.RAG_SEGMENT_LINES = old_values['rag_segment_lines']
            batch_mod.legacy.BASE_DIR = old_values['base_dir']
            batch_mod.legacy.TL_DIR = old_values['tl_dir']
            batch_mod.legacy.INCLUDE_FILES = old_values['include_files']
            batch_mod.legacy.INCLUDE_PREFIXES = old_values['include_prefixes']

    def test_batch_history_readers_use_published_store_while_writer_holds_lock(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(
            batch_mod, RAG_ENABLED=True, RAG_BOOTSTRAP_ON_BUILD=False, RAG_STORE_DIR=tmp,
            RAG_OUTPUT_DIMENSIONALITY=3, _RAG_STORE=None, _RAG_PRESERVED_TERMS_CACHE=None,
            _RAG_PRESERVED_TERMS_CACHE_KEY=None,
        ):
            store = rag_memory.JsonRagStore(tmp)
            store.set_embedding_identity(batch_mod.current_batch_embedding_settings().document_identity())
            store.upsert_history([{
                'memory_id': 'published',
                'source_text': 'Aurora awaits',
                'translated_text': 'Aurora 正在等待',
                'embedding': [1.0, 0.0, 0.0],
            }])

            with store.write_session('batch_history_update'):
                with mock.patch.object(batch_mod, '_RAG_STORE', None):
                    summary = batch_mod.prepare_rag_store([])
                    self.assertEqual(summary['history_records_before'], 1)
                with (
                    mock.patch.object(batch_mod, '_RAG_STORE', None),
                    mock.patch.object(batch_mod, 'embed_query_text', return_value=[1.0, 0.0, 0.0]),
                ):
                    hits, stats = batch_mod.retrieve_history_hits([{'text': 'Aurora awaits'}], [])
                    self.assertEqual(stats['hit_count'], 1)
                    self.assertEqual(hits[0]['translated_text'], 'Aurora 正在等待')
                with mock.patch.object(batch_mod, '_RAG_STORE', None):
                    self.assertIn('aurora', batch_mod.collect_shared_rag_preserved_terms())

    def test_bootstrap_rag_requires_one_confirmation_and_preserves_previous_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_dir = root / 'tl'
            tl_dir.mkdir()
            for index in range(33):
                (tl_dir / f'script_{index:02}.rpy').write_text(
                    f'old "Source {index}"\nnew "Translated {index}"\n', encoding='utf-8',
                )
            store = rag_memory.JsonRagStore(root / 'rag')
            store.set_metadata(project_slug='fixture')
            store.upsert_history([
                {'memory_id': 'previous', 'source_text': 'Old source',
                 'translated_text': 'Old translation', 'embedding': [1.0, 0.0, 0.0]},
            ])
            published_files = [Path(store.metadata_path), Path(store.history_path)]
            previous = [path.read_bytes() for path in published_files]
            child = subprocess.run(
                [sys.executable, '-B', '-c', """
import os
import sys
from pathlib import Path
from unittest import mock
from tests.cli.test_batch_rag import _renpy_history_bootstrap, batch_mod as batch

root = Path(sys.argv[1])
client = mock.Mock()
def embed(*, contents, **kwargs):
    if client.models.embed_content.call_count == 2:
        os._exit(76)
    return {'embeddings': [{'values': [1.0, 0.0, 0.0]} for _ in contents]}

client.models.embed_content.side_effect = embed
with (_renpy_history_bootstrap(root), mock.patch.object(batch.legacy, 'API_KEYS', ['fixture']),
      mock.patch.object(batch, 'create_batch_client', return_value=client)):
    batch.bootstrap_rag_store(skip_prepare=True)
""", str(root)],
                cwd=Path(__file__).resolve().parents[2], capture_output=True, timeout=25,
            )
            self.assertEqual(child.returncode, 76, child.stderr.decode(errors='replace'))
            self.assertEqual([path.read_bytes() for path in published_files], previous)
            checkpoint_root = root / 'rag' / '.batch-rag-checkpoints'
            [marker] = checkpoint_root.glob('*.dispatch.json')
            self.assertNotIn('Source 16', marker.read_text(encoding='utf-8'))
            parser = batch_mod.build_arg_parser()

            def valid_response(request):
                return _batch_embedding_receipt([[0.0, 1.0, 0.0]] * len(request.inputs))

            adapter = mock.Mock(receive=mock.Mock(side_effect=valid_response))
            with (
                _renpy_history_bootstrap(root),
                mock.patch.object(batch_mod, 'build_live_batch_embedding_adapter', return_value=adapter) as build,
                mock.patch.object(batch_mod.legacy, 'run_prepare_steps') as prepare,
                mock.patch.object(batch_mod, 'embed_texts') as legacy_embed,
                redirect_stdout(io.StringIO()),
            ):
                code, blocked = _run_history_bootstrap(parser, '--skip-prepare')
                self.assertEqual(code, batch_mod.cli_contract.EXIT_NEEDS_ACTION)
                self.assertEqual(blocked['status'], 'outcome_unknown')
                self.assertFalse(blocked['result']['prepared'])
                token = blocked['result']['confirmation_token']
                self.assertEqual(blocked['result']['resumed_embeddings'], 16)
                build.assert_not_called()
                legacy_result = batch_mod.sync_rag_store_for_jobs([], scan_all_files=True, rebuild=True)
                self.assertIn('bootstrap is pending', legacy_result['error'])
                legacy_embed.assert_not_called()

                code, stale = _run_history_bootstrap(parser, '--retry-unknown-rag', '0' * 64)
                self.assertEqual(code, batch_mod.cli_contract.EXIT_INVALID_STATE)
                self.assertEqual(stale['error']['code'], 'BATCH_RAG_RETRY_CONFIRMATION_STALE')
                build.assert_not_called()

                adapter.receive.side_effect = EmbeddingBackendError(EmbeddingErrorCategory.TIMEOUT, retryable=True)
                code, unanswered = _run_history_bootstrap(parser, '--retry-unknown-rag', token)
                self.assertEqual(code, batch_mod.cli_contract.EXIT_NEEDS_ACTION)
                fresh_token = unanswered['result']['confirmation_token']
                self.assertNotEqual(token, fresh_token)
                adapter.receive.assert_called_once()
                self.assertTrue(build.call_args.kwargs['single_attempt'])
                self.assertEqual(_run_history_bootstrap(parser, '--retry-unknown-rag', token)[1]['error']['code'],
                                 'BATCH_RAG_RETRY_CONFIRMATION_STALE')
                adapter.receive.assert_called_once()

                adapter.receive.reset_mock()
                adapter.receive.side_effect = valid_response
                code, partial = _run_history_bootstrap(parser, '--retry-unknown-rag', fresh_token)
                self.assertEqual(code, batch_mod.cli_contract.EXIT_NEEDS_ACTION)
                self.assertEqual(partial['status'], 'resume_required')
                self.assertFalse(partial['result']['prepared'])
                adapter.receive.assert_called_once()
                self.assertEqual(adapter.receive.call_args.args[0].inputs, tuple(f'Source {i}' for i in range(16, 32)))
                self.assertEqual([path.read_bytes() for path in published_files], previous)
                prepare.assert_not_called()

                adapter.receive.reset_mock()
                self.assertEqual(_run_history_bootstrap(parser, '--retry-unknown-rag', fresh_token)[1]['error']['code'],
                                 'BATCH_RAG_RETRY_CONFIRMATION_STALE')
                adapter.receive.assert_not_called()
                code, completed = _run_history_bootstrap(parser, '--skip-prepare')
                result = completed['result']
                self.assertTrue(result['prepared'])
                self.assertEqual(code, batch_mod.cli_contract.EXIT_OK)
                adapter.receive.assert_called_once()
                self.assertEqual(adapter.receive.call_args.args[0].inputs, ('Source 32',))
            self.assertEqual(result['resumed_embeddings'], 32)
            self.assertEqual(result['embedded'], 1)
            self.assertEqual(result['checkpointed_embeddings'], 33)
            self.assertEqual(result['history_records_after'], 33)
            published = rag_memory.JsonRagStore(store.store_dir)
            self.assertIsNone(published.get_history_record('previous'))
            self.assertEqual(published.count_history(), 33)
            self.assertFalse(list(checkpoint_root.glob('*.json')))

    def test_bootstrap_rag_requires_gemini_key_before_new_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'tl').mkdir()
            (root / 'tl' / 'script.rpy').write_text(
                'old "Fixture source"\nnew "Fixture translation"\n', encoding='utf-8',
            )
            parser = batch_mod.build_arg_parser()
            with (
                _renpy_history_bootstrap(root),
                mock.patch.object(batch_mod, 'create_batch_client') as client,
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(SystemExit, 'No API keys available'),
            ):
                batch_mod.dispatch_command(parser, parser.parse_args(['bootstrap-rag', '--skip-prepare']))
            client.assert_not_called()
            checkpoint_root = root / 'rag' / '.batch-rag-checkpoints'
            self.assertFalse(list(checkpoint_root.glob('*.json')))
            self.assertEqual(rag_memory.JsonRagStore(root / 'rag').count_history(), 0)

    def test_bootstrap_rag_replays_saved_receipts_without_credentials(self):
        for valid in (True, False):
            with self.subTest(valid=valid), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / 'tl').mkdir()
                (root / 'tl' / 'script.rpy').write_text(
                    'old "Fixture source"\nnew "Fixture translation"\n', encoding='utf-8',
                )
                child = subprocess.run(
                    [sys.executable, '-B', '-c', """
import os
import sys
from pathlib import Path
from unittest import mock
from execution import sync_rag_embedding
from tests.cli.test_batch_rag import _renpy_history_bootstrap, batch_mod as batch

root = Path(sys.argv[1])
dimension = int(sys.argv[2])
write_record = sync_rag_embedding.write_record
def stop_after_receipt(path, record):
    write_record(path, record)
    if path.name.endswith('.receipt.json'):
        os._exit(77)

client = mock.Mock()
client.models.embed_content.return_value = {
    'embeddings': [{'values': [1.0] * dimension}],
    'usage_metadata': {'total_token_count': 27},
    'headers': {'authorization': 'fixture-secret'},
}
with (_renpy_history_bootstrap(root), mock.patch.object(batch.legacy, 'API_KEYS', ['fixture']),
      mock.patch.object(batch, 'create_batch_client', return_value=client),
      mock.patch.object(sync_rag_embedding, 'write_record', side_effect=stop_after_receipt)):
    batch.bootstrap_rag_store(skip_prepare=True)
""", tmp, '3' if valid else '2'],
                    cwd=Path(__file__).resolve().parents[2], capture_output=True, timeout=25,
                )
                self.assertEqual(child.returncode, 77, child.stderr.decode(errors='replace'))
                checkpoint_root = root / 'rag' / '.batch-rag-checkpoints'
                [receipt] = checkpoint_root.glob('*.receipt.json')
                [marker] = checkpoint_root.glob('*.dispatch.json')
                raw_receipt = receipt.read_text(encoding='utf-8')
                self.assertEqual(json.loads(raw_receipt)['payload']['response']['usage_metadata']['total_tokens'], 27)
                self.assertNotIn('fixture-secret', raw_receipt)
                self.assertNotIn('Fixture source', raw_receipt)
                self.assertEqual(rag_memory.JsonRagStore(root / 'rag').count_history(), 0)
                with (
                    _renpy_history_bootstrap(root),
                    mock.patch.object(batch_mod, 'build_live_batch_embedding_adapter') as build,
                ):
                    code, output = _run_history_bootstrap(batch_mod.build_arg_parser(), '--skip-prepare')
                build.assert_not_called()
                self.assertFalse(marker.exists())
                if valid:
                    self.assertEqual(code, batch_mod.cli_contract.EXIT_OK)
                    self.assertEqual(output['status'], 'ready')
                    self.assertEqual(output['result']['resumed_embeddings'], 1)
                    self.assertEqual(output['result']['embedded'], 0)
                    self.assertEqual(rag_memory.JsonRagStore(root / 'rag').count_history(), 1)
                    self.assertFalse(receipt.exists())
                else:
                    self.assertEqual(code, batch_mod.cli_contract.EXIT_BLOCKED)
                    self.assertEqual(output['status'], 'failed')
                    self.assertIn(receipt.name, output['result']['error'])
                    self.assertEqual(rag_memory.JsonRagStore(root / 'rag').count_history(), 0)
                    self.assertEqual(receipt.read_text(encoding='utf-8'), raw_receipt)

    def test_bootstrap_rag_store_scans_all_allowed_tl_files_explicitly(self):
        old_values = {
            'rag_enabled': batch_mod.RAG_ENABLED,
            'rag_bootstrap': batch_mod.RAG_BOOTSTRAP_ON_BUILD,
            'rag_store_dir': batch_mod.RAG_STORE_DIR,
            'rag_store': batch_mod._RAG_STORE,
            'rag_dim': batch_mod.RAG_OUTPUT_DIMENSIONALITY,
            'rag_segment_lines': batch_mod.RAG_SEGMENT_LINES,
            'base_dir': batch_mod.legacy.BASE_DIR,
            'tl_dir': batch_mod.legacy.TL_DIR,
            'include_files': set(batch_mod.legacy.INCLUDE_FILES),
            'include_prefixes': set(batch_mod.legacy.INCLUDE_PREFIXES),
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tl_dir = root / 'game' / 'tl' / 'schinese'
                tl_dir.mkdir(parents=True)
                memory_file = tl_dir / 'memory.rpy'
                memory_file.write_text('old "Aether Gate"\nnew "\u4ee5\u592a\u95e8"\n', encoding='utf-8')

                batch_mod.RAG_ENABLED = True
                batch_mod.RAG_BOOTSTRAP_ON_BUILD = False
                batch_mod.RAG_STORE_DIR = str(root / 'rag_store')
                batch_mod.RAG_OUTPUT_DIMENSIONALITY = 3
                batch_mod.RAG_SEGMENT_LINES = 4
                batch_mod._RAG_STORE = None
                batch_mod.legacy.BASE_DIR = str(root)
                batch_mod.legacy.TL_DIR = str(tl_dir)
                batch_mod.legacy.INCLUDE_FILES = set()
                batch_mod.legacy.INCLUDE_PREFIXES = set()

                stdout = io.StringIO()
                with (
                    _mock_bootstrap_adapter([[1.0, 0.0, 0.0]]) as build,
                    mock.patch('sys.stdout', stdout),
                ):
                    summary = batch_mod.bootstrap_rag_store(skip_prepare=True)

                store = batch_mod.get_rag_store()
                output = stdout.getvalue()

            build.return_value.receive.assert_called_once()
            self.assertEqual(build.return_value.receive.call_args.args[0].inputs, ('Aether Gate',))
            self.assertIn('RAG bootstrap summary:', output)
            self.assertIn('- scan_scope: all_files', output)
            self.assertIn('- embedded: 1', output)
            self.assertEqual(summary['scan_scope'], 'all_files')
            self.assertEqual(summary['files_scanned'], 1)
            self.assertEqual(summary['scanned'], 1)
            self.assertEqual(summary['embedded'], 1)
            self.assertEqual(summary['upserted'], 1)
            self.assertEqual(store.count_history(), 1)
        finally:
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.RAG_BOOTSTRAP_ON_BUILD = old_values['rag_bootstrap']
            batch_mod.RAG_STORE_DIR = old_values['rag_store_dir']
            batch_mod._RAG_STORE = old_values['rag_store']
            batch_mod.RAG_OUTPUT_DIMENSIONALITY = old_values['rag_dim']
            batch_mod.RAG_SEGMENT_LINES = old_values['rag_segment_lines']
            batch_mod.legacy.BASE_DIR = old_values['base_dir']
            batch_mod.legacy.TL_DIR = old_values['tl_dir']
            batch_mod.legacy.INCLUDE_FILES = old_values['include_files']
            batch_mod.legacy.INCLUDE_PREFIXES = old_values['include_prefixes']

    def test_bootstrap_rag_store_disabled_does_not_require_tl_dir(self):
        old_values = {
            'rag_enabled': batch_mod.RAG_ENABLED,
            'tl_dir': batch_mod.legacy.TL_DIR,
        }
        try:
            batch_mod.RAG_ENABLED = False
            batch_mod.legacy.TL_DIR = str(Path('missing') / 'tl')

            stdout = io.StringIO()
            with (
                mock.patch.object(batch_mod.legacy, 'run_prepare_steps') as prepare_mock,
                mock.patch('sys.stdout', stdout),
            ):
                summary = batch_mod.bootstrap_rag_store(skip_prepare=False)

            prepare_mock.assert_not_called()
            self.assertEqual(summary, {'enabled': False})
            self.assertIn('RAG is disabled', stdout.getvalue())
        finally:
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.legacy.TL_DIR = old_values['tl_dir']

    def test_bootstrap_rag_store_imports_external_jsonl_seed(self):
        old_values = {
            'rag_enabled': batch_mod.RAG_ENABLED,
            'rag_store_dir': batch_mod.RAG_STORE_DIR,
            'rag_store': batch_mod._RAG_STORE,
            'rag_dim': batch_mod.RAG_OUTPUT_DIMENSIONALITY,
            'base_dir': batch_mod.legacy.BASE_DIR,
            'tl_dir': batch_mod.legacy.TL_DIR,
            'include_files': set(batch_mod.legacy.INCLUDE_FILES),
            'include_prefixes': set(batch_mod.legacy.INCLUDE_PREFIXES),
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tl_dir = root / 'game' / 'tl' / 'schinese'
                tl_dir.mkdir(parents=True)
                seed_path = root / 'parallel.jsonl'
                seed_path.write_text(
                    '\n'.join([
                        json.dumps({
                            'file_rel_path': 'external/memory.txt',
                            'line_start': None,
                            'line': 7,
                            'source': 'Aether Gate',
                            'translation': '\u4ee5\u592a\u95e8',
                        }, ensure_ascii=False),
                        '{"source": ',
                        json.dumps({'source': 'Same', 'translation': 'Same'}, ensure_ascii=False),
                    ]),
                    encoding='utf-8',
                )

                batch_mod.RAG_ENABLED = True
                batch_mod.RAG_STORE_DIR = str(root / 'rag_store')
                batch_mod.RAG_OUTPUT_DIMENSIONALITY = 3
                batch_mod._RAG_STORE = None
                batch_mod.legacy.BASE_DIR = str(root)
                batch_mod.legacy.TL_DIR = str(tl_dir)
                batch_mod.legacy.INCLUDE_FILES = set()
                batch_mod.legacy.INCLUDE_PREFIXES = set()

                stdout = io.StringIO()
                with (
                    _mock_bootstrap_adapter([[1.0, 0.0, 0.0]]) as build,
                    mock.patch('sys.stdout', stdout),
                ):
                    summary = batch_mod.bootstrap_rag_store(
                        skip_prepare=True,
                        seed_jsonl_paths=[str(seed_path)],
                    )

                store = batch_mod.get_rag_store()
                records = list(store.history.values())
                output = stdout.getvalue()

            build.return_value.receive.assert_called_once()
            self.assertEqual(build.return_value.receive.call_args.args[0].inputs, ('Aether Gate',))
            self.assertIn('- external_seed_files: 1', output)
            self.assertIn('- external_seed_records: 1', output)
            self.assertIn('- external_seed_invalid_json: 1', output)
            self.assertIn('- external_seed_filtered: 1', output)
            self.assertIn('- external_seed_skipped: 2', output)
            self.assertEqual(summary['external_seed_files'], 1)
            self.assertEqual(summary['external_seed_records'], 1)
            self.assertEqual(summary['external_seed_invalid_json'], 1)
            self.assertEqual(summary['external_seed_filtered'], 1)
            self.assertEqual(summary['external_seed_skipped'], 2)
            self.assertEqual(summary['files_scanned'], 0)
            self.assertEqual(summary['scanned'], 1)
            self.assertEqual(summary['embedded'], 1)
            self.assertEqual(records[0]['file_rel_path'], 'external/memory.txt')
            self.assertEqual(records[0]['line_start'], 7)
            self.assertEqual(records[0]['quality_state'], 'external_seed')
            self.assertEqual(records[0]['source_text'], 'Aether Gate')
            self.assertEqual(records[0]['translated_text'], '\u4ee5\u592a\u95e8')
        finally:
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.RAG_STORE_DIR = old_values['rag_store_dir']
            batch_mod._RAG_STORE = old_values['rag_store']
            batch_mod.RAG_OUTPUT_DIMENSIONALITY = old_values['rag_dim']
            batch_mod.legacy.BASE_DIR = old_values['base_dir']
            batch_mod.legacy.TL_DIR = old_values['tl_dir']
            batch_mod.legacy.INCLUDE_FILES = old_values['include_files']
            batch_mod.legacy.INCLUDE_PREFIXES = old_values['include_prefixes']

    def test_external_jsonl_seed_default_source_name_preserves_path_uniqueness(self):
        old_values = {
            'rag_enabled': batch_mod.RAG_ENABLED,
            'rag_store_dir': batch_mod.RAG_STORE_DIR,
            'rag_store': batch_mod._RAG_STORE,
            'rag_dim': batch_mod.RAG_OUTPUT_DIMENSIONALITY,
            'base_dir': batch_mod.legacy.BASE_DIR,
            'tl_dir': batch_mod.legacy.TL_DIR,
            'include_files': set(batch_mod.legacy.INCLUDE_FILES),
            'include_prefixes': set(batch_mod.legacy.INCLUDE_PREFIXES),
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tl_dir = root / 'game' / 'tl' / 'schinese'
                tl_dir.mkdir(parents=True)
                left_seed = root / 'left' / 'parallel.jsonl'
                right_seed = root / 'right' / 'parallel.jsonl'
                left_seed.parent.mkdir()
                right_seed.parent.mkdir()
                seed_row = json.dumps({
                    'line': 1,
                    'source': 'Aether Gate',
                    'translation': '\u4ee5\u592a\u95e8',
                }, ensure_ascii=False)
                left_seed.write_text(
                    '\n'.join([
                        seed_row,
                        json.dumps({'source': 'left noop', 'translation': 'left noop'}, ensure_ascii=False),
                    ]),
                    encoding='utf-8',
                )
                right_seed.write_text(
                    '\n'.join([
                        seed_row,
                        json.dumps({'source': 'right noop', 'translation': 'right noop'}, ensure_ascii=False),
                    ]),
                    encoding='utf-8',
                )

                batch_mod.RAG_ENABLED = True
                batch_mod.RAG_STORE_DIR = str(root / 'rag_store')
                batch_mod.RAG_OUTPUT_DIMENSIONALITY = 3
                batch_mod._RAG_STORE = None
                batch_mod.legacy.BASE_DIR = str(root)
                batch_mod.legacy.TL_DIR = str(tl_dir)
                batch_mod.legacy.INCLUDE_FILES = set()
                batch_mod.legacy.INCLUDE_PREFIXES = set()

                with (
                    _mock_bootstrap_adapter([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    summary = batch_mod.bootstrap_rag_store(
                        skip_prepare=True,
                        seed_jsonl_paths=[str(left_seed), str(right_seed)],
                    )

                store = batch_mod.get_rag_store()
                records = list(store.history.values())
                file_rel_paths = {record['file_rel_path'] for record in records}
                memory_ids = {record['memory_id'] for record in records}

            self.assertEqual(summary['external_seed_files'], 2)
            self.assertEqual(summary['external_seed_records'], 2)
            self.assertEqual(summary['upserted'], 2)
            self.assertEqual(store.count_history(), 2)
            self.assertEqual(len(file_rel_paths), 2)
            self.assertEqual(len(memory_ids), 2)
            self.assertTrue(all(path.startswith('external/') for path in file_rel_paths))
        finally:
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.RAG_STORE_DIR = old_values['rag_store_dir']
            batch_mod._RAG_STORE = old_values['rag_store']
            batch_mod.RAG_OUTPUT_DIMENSIONALITY = old_values['rag_dim']
            batch_mod.legacy.BASE_DIR = old_values['base_dir']
            batch_mod.legacy.TL_DIR = old_values['tl_dir']
            batch_mod.legacy.INCLUDE_FILES = old_values['include_files']
            batch_mod.legacy.INCLUDE_PREFIXES = old_values['include_prefixes']

    def test_external_jsonl_seed_default_source_name_is_content_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left_seed = root / 'left' / 'parallel.jsonl'
            right_seed = root / 'right' / 'renamed.jsonl'
            left_seed.parent.mkdir()
            right_seed.parent.mkdir()
            seed_content = json.dumps({
                'line': 1,
                'source': 'Aether Gate',
                'translation': '\u4ee5\u592a\u95e8',
            }, ensure_ascii=False)
            left_seed.write_text(seed_content, encoding='utf-8')
            right_seed.write_text(seed_content, encoding='utf-8')

            self.assertEqual(
                batch_mod.external_seed_source_name(str(left_seed)),
                batch_mod.external_seed_source_name(str(right_seed)),
            )

    def test_bootstrap_rag_store_imports_seed_when_tl_dir_is_missing(self):
        old_values = {
            'rag_enabled': batch_mod.RAG_ENABLED,
            'rag_store_dir': batch_mod.RAG_STORE_DIR,
            'rag_store': batch_mod._RAG_STORE,
            'rag_dim': batch_mod.RAG_OUTPUT_DIMENSIONALITY,
            'base_dir': batch_mod.legacy.BASE_DIR,
            'tl_dir': batch_mod.legacy.TL_DIR,
            'include_files': set(batch_mod.legacy.INCLUDE_FILES),
            'include_prefixes': set(batch_mod.legacy.INCLUDE_PREFIXES),
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                seed_path = root / 'parallel.jsonl'
                seed_path.write_text(
                    json.dumps({
                        'source': 'Aether Gate',
                        'translation': '\u4ee5\u592a\u95e8',
                    }, ensure_ascii=False),
                    encoding='utf-8',
                )

                batch_mod.RAG_ENABLED = True
                batch_mod.RAG_STORE_DIR = str(root / 'rag_store')
                batch_mod.RAG_OUTPUT_DIMENSIONALITY = 3
                batch_mod._RAG_STORE = None
                batch_mod.legacy.BASE_DIR = str(root)
                batch_mod.legacy.TL_DIR = str(root / 'missing_tl')

                with (
                    _mock_bootstrap_adapter([[1.0, 0.0, 0.0]]) as build,
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    summary = batch_mod.bootstrap_rag_store(
                        skip_prepare=True,
                        seed_jsonl_paths=[str(seed_path)],
                    )

                store = batch_mod.get_rag_store()

            build.return_value.receive.assert_called_once()
            self.assertEqual(build.return_value.receive.call_args.args[0].inputs, ('Aether Gate',))
            self.assertEqual(summary['files_scanned'], 0)
            self.assertEqual(summary['external_seed_records'], 1)
            self.assertEqual(summary['upserted'], 1)
            self.assertEqual(store.count_history(), 1)
        finally:
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.RAG_STORE_DIR = old_values['rag_store_dir']
            batch_mod._RAG_STORE = old_values['rag_store']
            batch_mod.RAG_OUTPUT_DIMENSIONALITY = old_values['rag_dim']
            batch_mod.legacy.BASE_DIR = old_values['base_dir']
            batch_mod.legacy.TL_DIR = old_values['tl_dir']
            batch_mod.legacy.INCLUDE_FILES = old_values['include_files']
            batch_mod.legacy.INCLUDE_PREFIXES = old_values['include_prefixes']

    def test_build_arg_parser_accepts_bootstrap_rag_command(self):
        args = batch_mod.build_arg_parser().parse_args([
            'bootstrap-rag',
            '--skip-prepare',
            '--seed-jsonl',
            'parallel.jsonl',
        ])

        self.assertEqual(args.command, 'bootstrap-rag')
        self.assertTrue(args.skip_prepare)
        self.assertEqual(args.seed_jsonl, ['parallel.jsonl'])

        parser = batch_mod.build_arg_parser()
        parser.parse_args(['bootstrap-rag', '--seed-jsonl', 'first.jsonl'])
        parsed_without_seed = parser.parse_args(['bootstrap-rag'])
        self.assertIsNone(parsed_without_seed.seed_jsonl)

    def test_mv_bootstrap_help_explains_batch_checkpoints_and_validated_publication(self):
        for command, retry_flag in (('bootstrap-rag', '--retry-unknown-rag'),
                                    ('bootstrap-source-index', '--retry-unknown-source-index')):
            with self.subTest(command=command):
                output = io.StringIO()
                with redirect_stdout(output), self.assertRaises(SystemExit) as raised:
                    batch_mod.build_arg_parser().parse_args([command, '--help'])
                self.assertEqual(raised.exception.code, 0)
                help_text = ' '.join(output.getvalue().split())
                self.assertIn('resumes matching checkpoints', help_text)
                self.assertIn('only a fully validated store becomes ready', help_text)
                self.assertIn(retry_flag, help_text)

    def test_build_arg_parser_accepts_doctor_command(self):
        args = batch_mod.build_arg_parser().parse_args(['doctor'])

        self.assertEqual(args.command, 'doctor')

    def test_build_arg_parser_accepts_bootstrap_work_command(self):
        args = batch_mod.build_arg_parser().parse_args(['bootstrap-work'])

        self.assertEqual(args.command, 'bootstrap-work')
        self.assertFalse(args.no_update_game_root)

    def test_build_arg_parser_accepts_generate_template_command(self):
        args = batch_mod.build_arg_parser().parse_args(['generate-template'])

        self.assertEqual(args.command, 'generate-template')

    def test_run_generate_template_prints_summary_when_prepare_raises(self):
        buffer = io.StringIO()
        with (
            mock.patch.object(batch_mod.legacy, 'PREP_ENABLED', True),
            mock.patch.object(batch_mod.legacy, 'PREP_GENERATE_TEMPLATE', True),
            mock.patch.object(batch_mod.legacy, 'TL_DIR', 'C:/Games/Example/work/game/tl/schinese'),
            mock.patch.object(batch_mod.legacy, 'PREP_LANGUAGE', 'schinese'),
            mock.patch.object(batch_mod, 'collect_tl_doctor_counts', return_value={'rpy_files': 0}),
            mock.patch.object(batch_mod.os.path, 'isdir', return_value=False),
            mock.patch.object(batch_mod.sys, 'stdout', buffer),
            mock.patch.object(
                batch_mod.legacy,
                'run_prepare_steps',
                side_effect=SystemExit('[Prepare] Cannot generate translation template'),
            ),
        ):
            with self.assertRaises(SystemExit):
                batch_mod.run_generate_template()

        self.assertIn('Template generation summary:', buffer.getvalue())
        self.assertIn('status: failed', buffer.getvalue())

    def test_run_generate_template_disabled_prepare_reports_existing_rpy_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_dir = root / 'work' / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            (tl_dir / 'script.rpy').write_text(
                'translate schinese start_123:\n'
                '    e "hello"\n',
                encoding='utf-8',
            )
            buffer = io.StringIO()
            with (
                mock.patch.object(batch_mod.legacy, 'PREP_ENABLED', False),
                mock.patch.object(batch_mod.legacy, 'TL_DIR', str(tl_dir)),
                mock.patch.object(batch_mod.legacy, 'PREP_LANGUAGE', 'schinese'),
                mock.patch.object(batch_mod.sys, 'stdout', buffer),
            ):
                with self.assertRaises(SystemExit):
                    batch_mod.run_generate_template()

            output = buffer.getvalue()
            self.assertIn('Template generation summary:', output)
            self.assertIn('rpy_files: 1', output)
            self.assertIn('tl_exists: True', output)

    def test_assess_doctor_layout_status_failed_without_work_or_original(self):
        report = {
            'base_dir': 'C:/Games/Example',
            'work_dir': 'C:/Games/Example/work',
            'counts': {'rpy_files': 0},
            'original_game_dir': '',
            'can_generate_template': False,
        }
        with (
            mock.patch.object(batch_mod.legacy, 'is_work_dir_empty', return_value=True),
            mock.patch('os.path.isdir', return_value=False),
        ):
            self.assertEqual(batch_mod.assess_doctor_layout_status(report), 'failed')

    def test_assess_doctor_layout_status_switch_when_original_exists(self):
        report = {
            'base_dir': 'C:/Games/Example',
            'work_dir': 'C:/Games/Example/work',
            'counts': {'rpy_files': 0},
            'original_game_dir': 'C:/Games/Example/original/game',
            'can_generate_template': True,
        }
        with mock.patch.object(batch_mod.legacy, 'is_work_dir_empty', return_value=True):
            self.assertEqual(batch_mod.assess_doctor_layout_status(report), 'switch_to_work')

    def test_assess_doctor_layout_status_ready_on_work_with_tl(self):
        report = {
            'base_dir': 'C:/Games/Example/work',
            'work_dir': 'C:/Games/Example/work',
            'counts': {'rpy_files': 2},
            'original_game_dir': '',
            'can_generate_template': True,
        }
        self.assertEqual(batch_mod.assess_doctor_layout_status(report), 'ready')

    def test_doctor_report_recommends_bootstrap_work_when_work_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            original_game = project / 'original' / 'game'
            original_game.mkdir(parents=True)
            (original_game / 'script.rpy').write_text('label start:\n', encoding='utf-8')

            with (
                mock.patch.object(batch_mod.legacy, 'BASE_DIR', str(project)),
                mock.patch.object(batch_mod.legacy, 'WORK_GAME_DIR', str(project / 'game')),
                mock.patch.object(batch_mod.legacy, 'TL_DIR', str(project / 'game' / 'tl' / 'schinese')),
                mock.patch.object(batch_mod.legacy, 'TL_SUBDIR', 'game/tl/schinese'),
                mock.patch.object(batch_mod.legacy, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_LANGUAGE', 'schinese'),
                mock.patch.object(batch_mod.legacy, 'PREP_ENABLED', True),
                mock.patch.object(batch_mod.legacy, 'PREP_RENPY_SDK_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_TEMPLATE_COMMAND', None),
                mock.patch.object(batch_mod.legacy, 'resolve_original_game_dir', return_value=str(original_game)),
                mock.patch.object(batch_mod.legacy, 'work_dir_bootstrap_allowed', return_value=(True, str(project / 'work'), '')),
            ):
                report = batch_mod.collect_doctor_report()

        from foundation import doctor_recommendations as doctor_rec

        codes = doctor_rec.doctor_recommendation_codes(report.get('recommendations', []))
        self.assertIn(doctor_rec.BOOTSTRAP_WORK, codes)

    def test_doctor_report_prefers_existing_tl_when_files_and_sdk_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            tl_dir = base / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            (tl_dir / 'script.rpy').write_text(
                'translate schinese start_123:\n'
                '    # e "Hello"\n'
                '    e "\u4f60\u597d"\n',
                encoding='utf-8',
            )

            with (
                mock.patch.object(batch_mod.legacy, 'BASE_DIR', str(base)),
                mock.patch.object(batch_mod.legacy, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(batch_mod.legacy, 'TL_DIR', str(tl_dir)),
                mock.patch.object(batch_mod.legacy, 'TL_SUBDIR', 'game/tl/schinese'),
                mock.patch.object(batch_mod.legacy, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_LANGUAGE', 'schinese'),
                mock.patch.object(batch_mod.legacy, 'PREP_RENPY_SDK_DIR', 'C:/RenPy'),
                mock.patch.object(batch_mod.legacy, 'PREP_LAUNCHER_PY', 'C:/RenPy/renpy.exe'),
                mock.patch.object(
                    batch_mod.legacy,
                    'get_prepare_template_command_info',
                    return_value={
                        'available': True,
                        'kind': 'renpy-sdk',
                        'command': ['C:/RenPy/renpy.exe', 'translate', 'schinese'],
                        'cwd': str(base / 'game'),
                        'reason': '',
                    },
                ),
            ):
                report = batch_mod.collect_doctor_report()

        self.assertEqual(report['mode'], 'existing_tl_only')
        self.assertTrue(report['can_generate_template'])
        self.assertEqual(report['counts']['rpy_files'], 1)

    def test_doctor_report_classifies_existing_tl_without_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            tl_dir = base / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            (tl_dir / 'script.rpy').write_text(
                'translate schinese start_123:\n'
                '    # e "Hello"\n'
                '    e "\u4f60\u597d"\n'
                '\n'
                'translate schinese strings:\n'
                '    old "Start"\n'
                '    new "\u5f00\u59cb"\n',
                encoding='utf-8',
            )

            with (
                mock.patch.object(batch_mod.legacy, 'BASE_DIR', str(base)),
                mock.patch.object(batch_mod.legacy, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(batch_mod.legacy, 'TL_DIR', str(tl_dir)),
                mock.patch.object(batch_mod.legacy, 'TL_SUBDIR', 'game/tl/schinese'),
                mock.patch.object(batch_mod.legacy, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_LANGUAGE', 'schinese'),
                mock.patch.object(batch_mod.legacy, 'PREP_RENPY_SDK_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_TEMPLATE_COMMAND', None),
            ):
                report = batch_mod.collect_doctor_report()

        self.assertEqual(report['mode'], 'existing_tl_only')
        self.assertFalse(report['can_generate_template'])
        self.assertEqual(report['counts']['rpy_files'], 1)
        self.assertEqual(report['counts']['translate_blocks'], 1)
        self.assertEqual(report['counts']['string_sections'], 1)
        self.assertEqual(report['counts']['old_lines'], 1)
        self.assertEqual(report['counts']['new_lines'], 1)
        self.assertEqual(report['counts']['commented_original_lines'], 1)

    def test_doctor_report_warns_when_dialogue_comments_are_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            tl_dir = base / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            (tl_dir / 'script.rpy').write_text(
                'translate schinese start_123:\n'
                '    e "\u4f60\u597d"\n',
                encoding='utf-8',
            )

            with (
                mock.patch.object(batch_mod.legacy, 'BASE_DIR', str(base)),
                mock.patch.object(batch_mod.legacy, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(batch_mod.legacy, 'TL_DIR', str(tl_dir)),
                mock.patch.object(batch_mod.legacy, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_RENPY_SDK_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_TEMPLATE_COMMAND', None),
            ):
                report = batch_mod.collect_doctor_report()

        self.assertIn('Dialogue translation blocks do not include source comments', ' '.join(report['warnings']))

    def test_doctor_report_does_not_treat_translate_python_as_dialogue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            tl_dir = base / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            (tl_dir / 'style.rpy').write_text(
                'translate schinese python:\n'
                '    gui.text_font = "SourceHanSansLite.ttf"\n',
                encoding='utf-8',
            )

            with (
                mock.patch.object(batch_mod.legacy, 'BASE_DIR', str(base)),
                mock.patch.object(batch_mod.legacy, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(batch_mod.legacy, 'TL_DIR', str(tl_dir)),
                mock.patch.object(batch_mod.legacy, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_RENPY_SDK_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_TEMPLATE_COMMAND', None),
            ):
                report = batch_mod.collect_doctor_report()

        self.assertEqual(report['counts']['translate_blocks'], 0)
        self.assertNotIn('Dialogue translation blocks do not include source comments', ' '.join(report['warnings']))

    def test_doctor_command_does_not_require_api_keys(self):
        load_settings = mock.Mock()
        with (
            mock.patch.object(batch_mod, 'initialize_batch_logging') as logging_mock,
            mock.patch.object(batch_mod.legacy, 'load_translator_settings', load_settings),
            mock.patch.object(batch_mod.legacy, 'load_glossary'),
            mock.patch.object(batch_mod, 'load_batch_settings'),
            mock.patch.object(batch_mod, 'print_banner'),
            mock.patch.object(batch_mod, 'collect_doctor_report', return_value={'counts': {}, 'warnings': []}),
            mock.patch.object(batch_mod, 'print_doctor_report'),
            mock.patch.object(batch_mod.legacy, 'load_config') as load_config_mock,
        ):
            batch_mod.main(['doctor'])

        load_config_mock.assert_not_called()
        logging_mock.assert_not_called()
        load_settings.assert_called_once_with(
            persist_corrected_game_root=False,
            tolerate_routing_errors=True,
        )

    def test_doctor_command_does_not_persist_corrected_game_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            (project / 'original' / 'game').mkdir(parents=True)
            (project / 'work' / 'game' / 'tl' / 'schinese').mkdir(parents=True)
            (project / 'work' / 'game' / 'script.rpy').write_text('label start:\n    return\n', encoding='utf-8')
            config_path = root / 'translator_config.json'
            config_path.write_text(
                json.dumps({'game_root': str(project), 'tl_subdir': 'game/tl/schinese'}, ensure_ascii=False, indent=2)
                + '\n',
                encoding='utf-8',
            )
            before = config_path.read_bytes()

            with (
                mock.patch.object(batch_mod.legacy, 'TRANSLATOR_CONFIG', str(config_path)),
                mock.patch.object(batch_mod.legacy, 'persist_game_root') as persist_mock,
                mock.patch.object(batch_mod, 'print_banner'),
                mock.patch.object(batch_mod, 'print_doctor_report'),
                runtime.runtime_config_scope(),
            ):
                exit_code = batch_mod.main(['doctor'])

            self.assertEqual(exit_code, 0)
            self.assertEqual(config_path.read_bytes(), before)
            persist_mock.assert_not_called()

    def test_main_without_command_exits_usage(self):
        with self.assertRaises(SystemExit) as raised:
            batch_mod.main([])
        self.assertEqual(raised.exception.code, 2)

    def test_doctor_report_explains_custom_template_command_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'

            with (
                mock.patch.object(batch_mod.legacy, 'BASE_DIR', str(base)),
                mock.patch.object(batch_mod.legacy, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(batch_mod.legacy, 'TL_DIR', str(base / 'game' / 'tl' / 'schinese')),
                mock.patch.object(batch_mod.legacy, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_RENPY_SDK_DIR', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(batch_mod.legacy, 'PREP_TEMPLATE_COMMAND', ['{missing_placeholder}']),
            ):
                report = batch_mod.collect_doctor_report()

        joined_warnings = ' '.join(report['warnings'])
        self.assertFalse(report['can_generate_template'])
        self.assertEqual(report['template_command_kind'], 'custom')
        self.assertIn('missing_placeholder', report['template_reason'])
        self.assertIn('Custom template command cannot be rendered', joined_warnings)

    def test_summarize_batch_rag_reports_hit_count_rate_and_errors(self):
        summary = batch_mod.summarize_batch_rag(
            [
                {
                    'glossary_hits': [{'source': 'Aether', 'target': '\u4ee5\u592a'}],
                    'history_hits': [{'memory_id': 'm1'}, {'memory_id': 'm2'}],
                    'rag_stats': {'hit_count': 2},
                },
                {
                    'history_hits': [],
                    'rag_stats': {'error': 'embedding failed'},
                },
            ],
            {'upserted': 1},
        )

        self.assertEqual(summary['prepare'], {'upserted': 1})
        self.assertEqual(summary['chunks_with_glossary_hits'], 1)
        self.assertEqual(summary['chunks_with_history_hits'], 1)
        self.assertEqual(summary['history_hit_count'], 2)
        self.assertEqual(summary['history_hit_rate'], 0.5)
        self.assertEqual(summary['history_retrieval_errors'], 1)

    def test_summarize_batch_story_memory_reports_diagnostics(self):
        summary = batch_mod.summarize_batch_story_memory(
            [
                {
                    'story_hits': {
                        'characters': [{'id': 'eileen'}],
                        'relations': [{'left': 'eileen', 'right': 'noah'}],
                        'terms': [{'source': 'Void Gate', 'target': '\u865a\u7a7a\u95e8'}],
                        'scenes': [{'file_rel_path': 'chapter1.rpy'}],
                    },
                },
                {
                    'story_hits': {
                        'terms': [{'source': 'Aether', 'note': 'x' * 80}],
                    },
                },
                {},
            ],
            graph_file='logs/story_memory/story_graph.json',
            max_context_chars=30,
        )

        self.assertEqual(summary['graph_file'], 'logs/story_memory/story_graph.json')
        self.assertEqual(summary['chunks_with_story_hits'], 2)
        self.assertEqual(summary['story_hit_rate'], 2 / 3)
        self.assertEqual(
            summary['hit_counts'],
            {
                'characters': 1,
                'relations': 1,
                'terms': 2,
                'scenes': 1,
            },
        )
        self.assertEqual(summary['total_hit_count'], 5)
        self.assertGreaterEqual(summary['truncated_story_blocks'], 1)
        self.assertGreater(summary['formatted_char_count'], 0)
        self.assertLessEqual(summary['formatted_char_count'], 60)

    def test_summarize_batch_story_memory_uses_default_limit_for_bad_context_chars(self):
        old_limit = batch_mod.STORY_MEMORY_MAX_CONTEXT_CHARS
        try:
            batch_mod.STORY_MEMORY_MAX_CONTEXT_CHARS = 200
            summary = batch_mod.summarize_batch_story_memory(
                [
                    {
                        'story_hits': {
                            'terms': [{'source': 'Aether', 'target': '\u4ee5\u592a'}],
                        },
                    },
                ],
                max_context_chars={'bad': 'shape'},
            )
        finally:
            batch_mod.STORY_MEMORY_MAX_CONTEXT_CHARS = old_limit

        self.assertEqual(summary['chunks_with_story_hits'], 1)
        self.assertEqual(summary['truncated_story_blocks'], 0)
        self.assertGreater(summary['formatted_char_count'], 1)

    def test_sync_rag_store_reuses_embedding_when_only_translation_changes(self):
        old_values = {
            'rag_enabled': batch_mod.RAG_ENABLED,
            'rag_store_dir': batch_mod.RAG_STORE_DIR,
            'rag_store': batch_mod._RAG_STORE,
            'rag_dim': batch_mod.RAG_OUTPUT_DIMENSIONALITY,
            'rag_segment_lines': batch_mod.RAG_SEGMENT_LINES,
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                store_dir = root / 'rag_store'
                target_file = root / 'script.rpy'
                target_file.write_text('old "Aether Gate"\nnew "\u65e7\u8bd1"\n', encoding='utf-8')
                batch_mod.RAG_ENABLED = True
                batch_mod.RAG_STORE_DIR = str(store_dir)
                batch_mod.RAG_OUTPUT_DIMENSIONALITY = 3
                batch_mod.RAG_SEGMENT_LINES = 4
                batch_mod._RAG_STORE = None
                file_jobs = [{'file_rel_path': 'script.rpy', 'file_path': str(target_file)}]

                with mock.patch.object(batch_mod, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]) as embed_mock:
                    first_summary = batch_mod.sync_rag_store_for_jobs(file_jobs)

                target_file.write_text('old "Aether Gate"\nnew "\u65b0\u8bd1"\n', encoding='utf-8')
                with mock.patch.object(batch_mod, 'embed_texts') as embed_mock_second:
                    second_summary = batch_mod.sync_rag_store_for_jobs(file_jobs)

                with mock.patch.object(batch_mod, 'embed_texts') as embed_mock_third:
                    third_summary = batch_mod.sync_rag_store_for_jobs(file_jobs)

                store = batch_mod.get_rag_store()
                records = list(store.history.values())

            embed_mock.assert_called_once()
            embed_mock_second.assert_not_called()
            embed_mock_third.assert_not_called()
            self.assertEqual(first_summary['embedded'], 1)
            self.assertEqual(second_summary['embedding_pending'], 0)
            self.assertEqual(second_summary['reused_embeddings'], 1)
            self.assertEqual(second_summary['upserted'], 1)
            self.assertEqual(third_summary['pending'], 0)
            self.assertEqual(third_summary['embedded'], 0)
            self.assertEqual(records[0]['translated_text'], '\u65b0\u8bd1')
            self.assertEqual(records[0]['embedding'], [1.0, 0.0, 0.0])
        finally:
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.RAG_STORE_DIR = old_values['rag_store_dir']
            batch_mod._RAG_STORE = old_values['rag_store']
            batch_mod.RAG_OUTPUT_DIMENSIONALITY = old_values['rag_dim']
            batch_mod.RAG_SEGMENT_LINES = old_values['rag_segment_lines']

    def test_sync_rag_store_for_jobs_does_not_rebuild_incompatible_store(self):
        old_values = {
            'rag_enabled': batch_mod.RAG_ENABLED,
            'rag_store_dir': batch_mod.RAG_STORE_DIR,
            'rag_store': batch_mod._RAG_STORE,
            'rag_dim': batch_mod.RAG_OUTPUT_DIMENSIONALITY,
            'base_dir': batch_mod.legacy.BASE_DIR,
            'tl_dir': batch_mod.legacy.TL_DIR,
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                store_dir = root / 'rag_store'
                store = rag_memory.JsonRagStore(str(store_dir))
                store.upsert_history(
                    [
                        {
                            'memory_id': 'm1',
                            'source_text': 'Hello',
                            'translated_text': '你好',
                            'embedding': [1.0, 0.0, 0.0],
                        }
                    ]
                )
                batch_mod.RAG_ENABLED = True
                batch_mod.RAG_STORE_DIR = str(store_dir)
                batch_mod.RAG_OUTPUT_DIMENSIONALITY = 3
                batch_mod._RAG_STORE = None
                batch_mod.legacy.BASE_DIR = str(root)
                batch_mod.legacy.TL_DIR = str(root / 'tl')

                with mock.patch.object(batch_mod, 'embed_texts') as embed_mock:
                    summary = batch_mod.sync_rag_store_for_jobs(
                        [{'file_rel_path': 'script.rpy', 'file_path': str(root / 'script.rpy')}]
                    )

                store.load()
                self.assertEqual(summary['error'], 'rebuild_store')
                self.assertEqual(summary['action'], 'rebuild_store')
                self.assertEqual(summary['upserted'], 0)
                self.assertEqual(store.count_history(), 1)
                embed_mock.assert_not_called()

                with mock.patch.object(
                    batch_mod,
                    'embed_texts',
                    return_value=[[0.0, 1.0, 0.0]],
                ), mock.patch.object(
                    batch_mod,
                    'collect_files_to_process',
                    return_value=[],
                ), mock.patch.object(
                    batch_mod,
                    'collect_rag_seed_records_for_jobs',
                    return_value=[],
                ):
                    rebuilt = batch_mod.sync_rag_store_for_jobs(
                        [],
                        scan_all_files=True,
                        rebuild=True,
                    )
                reloaded = rag_memory.JsonRagStore(str(store_dir))
                reloaded.load()
                self.assertNotEqual(rebuilt.get('error'), 'rebuild_store')
                self.assertEqual(reloaded.count_history(), 0)
        finally:
            batch_mod.RAG_ENABLED = old_values['rag_enabled']
            batch_mod.RAG_STORE_DIR = old_values['rag_store_dir']
            batch_mod._RAG_STORE = old_values['rag_store']
            batch_mod.RAG_OUTPUT_DIMENSIONALITY = old_values['rag_dim']
            batch_mod.legacy.BASE_DIR = old_values['base_dir']
            batch_mod.legacy.TL_DIR = old_values['tl_dir']

    def test_batch_plan_context_policy_keeps_source_index_budget_separate(self):
        old_values = {
            'history': batch_mod.RAG_HISTORY_CHAR_LIMIT,
            'enabled': batch_mod.SOURCE_INDEX_ENABLED,
            'top_k': batch_mod.SOURCE_INDEX_TOP_K,
            'char_limit': batch_mod.SOURCE_INDEX_CHAR_LIMIT,
        }
        try:
            batch_mod.RAG_HISTORY_CHAR_LIMIT = 220
            batch_mod.SOURCE_INDEX_ENABLED = True
            batch_mod.SOURCE_INDEX_TOP_K = 4
            batch_mod.SOURCE_INDEX_CHAR_LIMIT = 220
            policy = batch_mod._batch_plan_context_policy()
            self.assertEqual(policy.history_char_limit, 220)
            self.assertEqual(policy.source_index_char_limit, 880)
        finally:
            batch_mod.RAG_HISTORY_CHAR_LIMIT = old_values['history']
            batch_mod.SOURCE_INDEX_ENABLED = old_values['enabled']
            batch_mod.SOURCE_INDEX_TOP_K = old_values['top_k']
            batch_mod.SOURCE_INDEX_CHAR_LIMIT = old_values['char_limit']



if __name__ == '__main__':
    unittest.main()
