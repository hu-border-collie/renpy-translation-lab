import ast
import hashlib
import importlib
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
import zlib
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest import mock

import gemini_translate_batch as batch_mod
from providers import model_profile
from context_engine import prompt_context
from context_engine import rag_memory
from context_engine import story_memory
from quality_review import translation_core
from quality_review import translation_plan
import translator_runtime as runtime
from engine_adapters.contracts import SourceDocument


GOLDEN_BATCH_FIXTURE_DIR = Path(__file__).parents[1] / 'fixtures' / 'golden_batch_minimal'
GOLDEN_REVISION_FIXTURE_DIR = Path(__file__).parents[1] / 'fixtures' / 'golden_revision_minimal'
GOLDEN_KEYWORD_FIXTURE_DIR = Path(__file__).parents[1] / 'fixtures' / 'golden_keyword_minimal'
UPDATE_GOLDEN_BATCH_ENV = 'UPDATE_GOLDEN_BATCH'
UPDATE_GOLDEN_REVISION_ENV = 'UPDATE_GOLDEN_REVISION'
UPDATE_GOLDEN_KEYWORD_ENV = 'UPDATE_GOLDEN_KEYWORD'


def _snapshot_translator_runtime_state():
    """Snapshot globals mutated by ``load_translator_settings`` for restore.

    The loader starts from ``_reset_project_settings_to_defaults`` and then
    rewrites path/prepare/sync/rotation globals from the patched config, so a
    test that calls it must restore every affected global or later tests can
    inherit paths into a deleted temporary directory.
    """
    return {
        'BASE_DIR': runtime.BASE_DIR,
        'TL_DIR': runtime.TL_DIR,
        'TL_SUBDIR': runtime.TL_SUBDIR,
        'ENV_GAME_ROOT': runtime.ENV_GAME_ROOT,
        'WORK_GAME_DIR': runtime.WORK_GAME_DIR,
        'SOURCE_GAME_DIR': runtime.SOURCE_GAME_DIR,
        'GLOSSARY_FILE': runtime.GLOSSARY_FILE,
        'PREP_ENABLED': runtime.PREP_ENABLED,
        'PREP_UNPACK_RPA': runtime.PREP_UNPACK_RPA,
        'PREP_GENERATE_TEMPLATE': runtime.PREP_GENERATE_TEMPLATE,
        'PREP_REFRESH_EXISTING_TEMPLATE': runtime.PREP_REFRESH_EXISTING_TEMPLATE,
        'PREP_LANGUAGE': runtime.PREP_LANGUAGE,
        'PREP_RENPY_SDK_DIR': runtime.PREP_RENPY_SDK_DIR,
        'PREP_LAUNCHER_PY': runtime.PREP_LAUNCHER_PY,
        'PREP_PYTHON_EXE': runtime.PREP_PYTHON_EXE,
        'PREP_UNPACK_COMMAND': runtime.PREP_UNPACK_COMMAND,
        'PREP_TEMPLATE_COMMAND': runtime.PREP_TEMPLATE_COMMAND,
        'PREP_ALLOW_SHELL_COMMANDS': runtime.PREP_ALLOW_SHELL_COMMANDS,
        'CONTEXT_STORAGE_LOCATION': runtime.CONTEXT_STORAGE_LOCATION,
        'CONTEXT_STORAGE_GAME_DIR_NAME': runtime.CONTEXT_STORAGE_GAME_DIR_NAME,
        'API_KEY_ROTATION_ENABLED': runtime.API_KEY_ROTATION_ENABLED,
        'MODEL_ROTATION_ENABLED': runtime.MODEL_ROTATION_ENABLED,
        'MODEL_ROTATION_MODELS': list(runtime.MODEL_ROTATION_MODELS),
        'SYNC_BACKEND': runtime.SYNC_BACKEND,
        'SYNC_TIMEOUT_SECONDS': runtime.SYNC_TIMEOUT_SECONDS,
        'SYNC_RAG_ENABLED': runtime.SYNC_RAG_ENABLED,
        'SYNC_RAG_STORE_DIR': runtime.SYNC_RAG_STORE_DIR,
        'SYNC_RAG_EMBEDDING_MODEL': runtime.SYNC_RAG_EMBEDDING_MODEL,
        'SYNC_RAG_EMBEDDING_BACKEND': runtime.SYNC_RAG_EMBEDDING_BACKEND,
        'SYNC_RAG_EMBEDDING_PROVIDER': runtime.SYNC_RAG_EMBEDDING_PROVIDER,
        'SYNC_RAG_EMBEDDING_ENDPOINT': runtime.SYNC_RAG_EMBEDDING_ENDPOINT,
        'SYNC_RAG_EMBEDDING_TIMEOUT_SECONDS': runtime.SYNC_RAG_EMBEDDING_TIMEOUT_SECONDS,
        'SYNC_RAG_EMBEDDING_API_KEY_ENV': runtime.SYNC_RAG_EMBEDDING_API_KEY_ENV,
        'SYNC_RAG_EMBEDDING_LOAD_ERROR': runtime.SYNC_RAG_EMBEDDING_LOAD_ERROR,
        'SYNC_RAG_QUERY_TASK_TYPE': runtime.SYNC_RAG_QUERY_TASK_TYPE,
        'SYNC_RAG_DOCUMENT_TASK_TYPE': runtime.SYNC_RAG_DOCUMENT_TASK_TYPE,
        'SYNC_RAG_OUTPUT_DIMENSIONALITY': runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY,
        'SYNC_RAG_TOP_K_HISTORY': runtime.SYNC_RAG_TOP_K_HISTORY,
        'SYNC_RAG_TOP_K_TERMS': runtime.SYNC_RAG_TOP_K_TERMS,
        'SYNC_RAG_MIN_SIMILARITY': runtime.SYNC_RAG_MIN_SIMILARITY,
        'SYNC_RAG_SEGMENT_LINES': runtime.SYNC_RAG_SEGMENT_LINES,
        'SYNC_RAG_HISTORY_CHAR_LIMIT': runtime.SYNC_RAG_HISTORY_CHAR_LIMIT,
        'SYNC_RAG_UPDATE_ON_SUCCESS': runtime.SYNC_RAG_UPDATE_ON_SUCCESS,
        '_SYNC_RAG_STORE': runtime._SYNC_RAG_STORE,
        'SYNC_STORY_MEMORY_ENABLED': runtime.SYNC_STORY_MEMORY_ENABLED,
        'SYNC_STORY_MEMORY_GRAPH_FILE': runtime.SYNC_STORY_MEMORY_GRAPH_FILE,
        'SYNC_STORY_MEMORY_MAX_CONTEXT_CHARS': (
            runtime.SYNC_STORY_MEMORY_MAX_CONTEXT_CHARS
        ),
        'SYNC_STORY_MEMORY_TOP_K_RELATIONS': (
            runtime.SYNC_STORY_MEMORY_TOP_K_RELATIONS
        ),
        'SYNC_STORY_MEMORY_TOP_K_TERMS': runtime.SYNC_STORY_MEMORY_TOP_K_TERMS,
        'SYNC_STORY_MEMORY_INCLUDE_SCENE_SUMMARY': (
            runtime.SYNC_STORY_MEMORY_INCLUDE_SCENE_SUMMARY
        ),
        '_SYNC_STORY_GRAPH': runtime._SYNC_STORY_GRAPH,
        '_SYNC_STORY_GRAPH_PATH': runtime._SYNC_STORY_GRAPH_PATH,
        'MAX_ITEMS': runtime.MAX_ITEMS,
        'MAX_CHARS': runtime.MAX_CHARS,
        'SYNC_MAX_OUTPUT_TOKENS': runtime.SYNC_MAX_OUTPUT_TOKENS,
        'SYNC_CONTEXT_BEFORE': runtime.SYNC_CONTEXT_BEFORE,
        'SYNC_CONTEXT_AFTER': runtime.SYNC_CONTEXT_AFTER,
        'SYNC_MACRO_SETTING_FILE': runtime.SYNC_MACRO_SETTING_FILE,
        'SYNC_MACRO_SETTING': runtime.SYNC_MACRO_SETTING,
        'SYNC_MACRO_FINGERPRINT': runtime.SYNC_MACRO_FINGERPRINT,
        'CUSTOM_LITELLM_PROVIDERS': dict(runtime.CUSTOM_LITELLM_PROVIDERS),
        'INCLUDE_FILES': set(runtime.INCLUDE_FILES),
        'INCLUDE_PREFIXES': set(runtime.INCLUDE_PREFIXES),
        'MODELS': list(runtime.MODELS),
        'CURRENT_MODEL_INDEX': runtime.CURRENT_MODEL_INDEX,
        '_active_runtime_config': runtime._active_runtime_config,
    }


def _restore_translator_runtime_state(snapshot):
    for key, value in snapshot.items():
        setattr(runtime, key, value)



class TranslatorRuntimeRegressionTests(unittest.TestCase):
    def test_sync_story_graph_identity_is_portable_and_hides_parent_path(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            identities = []
            for root_text in (first, second):
                root = Path(root_text)
                project_root = root / 'project'
                project_root.mkdir()
                graph_file = root / 'private-parent' / 'story_graph.json'
                graph_file.parent.mkdir()
                graph_file.write_text('{"schema_version": 1}', encoding='utf-8')
                with (
                    mock.patch.object(runtime, 'BASE_DIR', str(project_root)),
                    mock.patch.object(
                        runtime,
                        'SYNC_STORY_MEMORY_GRAPH_FILE',
                        str(graph_file),
                    ),
                ):
                    identities.append(runtime._sync_plan_story_graph_identity())

            self.assertEqual(identities[0], identities[1])
            self.assertEqual(identities[0]['scope'], 'external')
            self.assertEqual(identities[0]['path'], 'story_graph.json')
            serialized = translation_plan.canonical_json(identities[0])
            self.assertNotIn(first, serialized)
            self.assertNotIn(second, serialized)

    def test_legacy_sync_generation_temperature_remains_point_two(self):
        self.assertEqual(translation_plan.CANONICAL_TEMPERATURE, 0.2)
        self.assertEqual(
            runtime._sync_plan_generation_config()['temperature'],
            0.2,
        )

    def test_sync_plan_config_fingerprint_covers_story_memory_settings(self):
        baseline = runtime._sync_plan_config_snapshot()
        baseline_fingerprint = translation_plan.short_fingerprint(
            translation_plan.canonical_json(
                translation_plan.redact_sensitive(baseline)
            )
        )
        cases = (
            ('SYNC_STORY_MEMORY_ENABLED', not runtime.SYNC_STORY_MEMORY_ENABLED),
            ('SYNC_STORY_MEMORY_GRAPH_FILE', 'different-story-graph.json'),
            (
                'SYNC_STORY_MEMORY_MAX_CONTEXT_CHARS',
                runtime.SYNC_STORY_MEMORY_MAX_CONTEXT_CHARS + 1,
            ),
            (
                'SYNC_STORY_MEMORY_TOP_K_RELATIONS',
                runtime.SYNC_STORY_MEMORY_TOP_K_RELATIONS + 1,
            ),
            (
                'SYNC_STORY_MEMORY_TOP_K_TERMS',
                runtime.SYNC_STORY_MEMORY_TOP_K_TERMS + 1,
            ),
            (
                'SYNC_STORY_MEMORY_INCLUDE_SCENE_SUMMARY',
                not runtime.SYNC_STORY_MEMORY_INCLUDE_SCENE_SUMMARY,
            ),
        )
        for field, value in cases:
            with self.subTest(field=field), mock.patch.object(
                runtime, field, value
            ):
                changed = runtime._sync_plan_config_snapshot()
                changed_fingerprint = translation_plan.short_fingerprint(
                    translation_plan.canonical_json(
                        translation_plan.redact_sensitive(changed)
                    )
                )
                self.assertNotEqual(changed_fingerprint, baseline_fingerprint)

    def test_plan_build_logs_sync_rag_hits_for_operator_diagnostics(self):
        file_jobs = [{
            'file_rel_path': 'script.rpy',
            'file_path': 'script.rpy',
            'tasks': [{
                'id': 'script:0:1',
                'text': 'Encore',
                'line': 0,
            }],
        }]
        snapshot = types.SimpleNamespace(project=types.SimpleNamespace(
            engine='renpy',
            adapter_version='fixture-adapter',
            project_snapshot_fingerprint='fixture-project',
            source_documents=(),
        ))
        routing = model_profile.resolve_routing_plan_from_runtime(
            sync_backend='gemini',
            sync_model='gemini-2.5-flash',
        )
        history_hits = [{
            'source_text': 'Previous encore',
            'translated_text': '上次返场',
        }]
        with (
            mock.patch.object(runtime, 'SYNC_RAG_ENABLED', True),
            mock.patch.object(runtime, 'SYNC_STORY_MEMORY_ENABLED', False),
            mock.patch.object(
                runtime,
                'retrieve_sync_history_hits',
                return_value=(history_hits, {'enabled': True, 'hit_count': 1}),
            ),
            mock.patch('sys.stdout', output := io.StringIO()),
        ):
            runtime.build_sync_translation_plan(
                file_jobs,
                snapshot,
                routing,
                run_id='diagnostic-run',
            )

        self.assertIn('Sync RAG memory hits: 1', output.getvalue())
        self.assertIn(
            'retrieval for all fixed chunks runs before the first model request',
            output.getvalue(),
        )
        self.assertIn(
            'Sync TranslationPlan context frozen: retrieval_chunks=1, '
            'history_hits=1, source_hits=0, story_chunks=0, analysis_chunks=0.',
            output.getvalue(),
        )

    def test_sync_plan_budget_error_explains_safe_configuration_options(self):
        file_jobs = [{
            'file_rel_path': 'script.rpy',
            'file_path': 'script.rpy',
            'tasks': [{'id': 'script:0:1', 'text': 'Encore', 'line': 0}],
        }]
        snapshot = types.SimpleNamespace(project=types.SimpleNamespace(
            engine='renpy',
            adapter_version='fixture-adapter',
            project_snapshot_fingerprint='fixture-project',
            source_documents=(),
        ))
        routing = model_profile.resolve_routing_plan_from_runtime(
            sync_backend='gemini',
            sync_model='gemini-2.5-flash',
        )
        route = routing.routes[model_profile.STAGE_TRANSLATION]
        capabilities = dict(routing.capabilities)
        capabilities[route.profile_id] = replace(
            capabilities[route.profile_id],
            context_limit_tokens=2,
            context_budget_tokens=1,
            context_source='user_override',
        )
        routing = replace(routing, capabilities=capabilities)

        retrieve = mock.Mock()
        with (
            mock.patch.object(runtime, 'MAX_ITEMS', 60),
            mock.patch.object(runtime, 'MAX_CHARS', 18000),
            mock.patch.object(runtime, 'SYNC_RAG_ENABLED', True),
            mock.patch.object(runtime, 'retrieve_sync_history_hits', retrieve),
            self.assertRaisesRegex(
                ValueError,
                r'budget=1, chunk_size=60, max_source_chars=18000.*'
                r'sync\.chunk_size.*sync\.max_source_chars.*larger context budget',
            ),
        ):
            runtime.build_sync_translation_plan(
                file_jobs,
                snapshot,
                routing,
                run_id='small-budget-run',
            )
        retrieve.assert_not_called()

    def test_sync_plan_warns_when_default_chunk_has_unknown_model_budget(self):
        file_jobs = [{
            'file_rel_path': 'script.rpy',
            'file_path': 'script.rpy',
            'tasks': [{'id': 'script:0:1', 'text': 'Encore', 'line': 0}],
        }]
        snapshot = types.SimpleNamespace(project=types.SimpleNamespace(
            engine='renpy',
            adapter_version='fixture-adapter',
            project_snapshot_fingerprint='fixture-project',
            source_documents=(),
        ))
        routing = model_profile.resolve_routing_plan_from_runtime(
            sync_backend='gemini',
            sync_model='gemini-2.5-flash',
        )
        route = routing.routes[model_profile.STAGE_TRANSLATION]
        capabilities = dict(routing.capabilities)
        capabilities[route.profile_id] = replace(
            capabilities[route.profile_id],
            context_limit_tokens=None,
            context_budget_tokens=None,
            context_source='',
        )
        routing = replace(routing, capabilities=capabilities)

        with (
            mock.patch.object(runtime, 'MAX_ITEMS', runtime.DEFAULT_MAX_ITEMS),
            mock.patch.object(runtime, 'MAX_CHARS', runtime.DEFAULT_MAX_CHARS),
            mock.patch('sys.stdout', output := io.StringIO()),
        ):
            runtime.build_sync_translation_plan(
                file_jobs,
                snapshot,
                routing,
                run_id='unknown-budget-run',
            )

        warning = output.getvalue()
        self.assertIn('does not declare context_budget_tokens', warning)
        self.assertIn('sync.chunk_size', warning)
        self.assertIn('sync.max_source_chars', warning)

    def test_sync_plan_rejects_reordered_retrieval_captures(self):
        file_jobs = [
            {
                'file_rel_path': f'{name}.rpy',
                'file_path': f'{name}.rpy',
                'tasks': [{
                    'id': f'{name}:0:1',
                    'text': name,
                    'line': 0,
                }],
            }
            for name in ('alpha', 'beta')
        ]
        snapshot = types.SimpleNamespace(project=types.SimpleNamespace(
            engine='renpy',
            adapter_version='fixture-adapter',
            project_snapshot_fingerprint='fixture-project',
            source_documents=(),
        ))
        routing = model_profile.resolve_routing_plan_from_runtime(
            sync_backend='gemini',
            sync_model='gemini-2.5-flash',
        )
        original_builder = translation_plan.build_translation_plan

        def reorder_requests(*args, **kwargs):
            plan_build = original_builder(*args, **kwargs)
            plan_build.requests.reverse()
            return plan_build

        with (
            mock.patch.object(
                translation_plan,
                'build_translation_plan',
                side_effect=reorder_requests,
            ),
            self.assertRaisesRegex(
                RuntimeError,
                'retrieval capture identity mismatch',
            ),
        ):
            runtime.build_sync_translation_plan(
                file_jobs,
                snapshot,
                routing,
                run_id='reordered-capture-run',
            )

    def test_call_gemini_sdk_keeps_system_instruction_through_filter(self):
        routing = model_profile.resolve_routing_plan_from_runtime(
            sync_backend='gemini',
            sync_model='gemini-3.5-flash',
        )
        route = routing.routes[model_profile.STAGE_TRANSLATION]
        translation_request = translation_plan.TranslationRequest(
            request_id='request-1',
            plan_id='plan-1',
            chunk_id='chunk-1',
            system_instruction='canonical system rules',
            user_prompt='canonical user prompt',
            response_schema=translation_core.build_response_json_schema(
                [{'id': 'script:0:1', 'text': 'Hello', 'line': 0}],
                mode=translation_core.MODE_TRANSLATION,
            ),
            expected_ids=['script:0:1'],
            generation_config={
                'temperature': translation_plan.CANONICAL_TEMPERATURE,
                'max_output_tokens': 1024,
            },
        )
        sent = []

        def generate(request):
            sent.append(request)
            return types.SimpleNamespace(
                provider='gemini',
                model=request.model,
                execution_mode='sync',
                response_text='',
                response_payload={},
                parsed=[{'id': 'script:0:1', 'translation': '你好'}],
                finish_reason='STOP',
                usage_metadata={},
                request_metadata={},
            )

        backend = types.SimpleNamespace(generate=generate)
        with mock.patch.object(
            model_profile,
            'build_sync_backend',
            return_value=backend,
        ):
            runtime.call_gemini_sdk(
                '',
                [{'id': 'script:0:1', 'text': 'Hello', 'line': 0}],
                route=route,
                plan=routing,
                translation_request=translation_request,
            )

        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].contents, 'canonical user prompt')
        self.assertEqual(
            sent[0].config['system_instruction'],
            'canonical system rules',
        )
        self.assertNotIn('temperature', sent[0].config)

    def test_sync_retry_preserves_parent_file_path_metadata(self):
        parent = object()
        batch = [{
            'id': 'script:0:1',
            'text': 'Hello',
            'file_rel_path': 'chapter/script.rpy',
            'file_path': 'C:/game/tl/schinese/chapter/script.rpy',
            'line': 0,
        }]
        child = object()
        with mock.patch.object(
            translation_plan,
            'derive_translation_request',
            return_value=child,
        ) as derive:
            result = runtime.derive_sync_retry_request(
                parent,
                batch,
                {},
                '--T',
                'targeted_retry',
            )

        self.assertIs(result, child)
        self.assertEqual(
            derive.call_args.kwargs['file_rel_path'],
            'chapter/script.rpy',
        )
        self.assertEqual(
            derive.call_args.kwargs['file_path'],
            'C:/game/tl/schinese/chapter/script.rpy',
        )

    def test_sync_and_batch_production_plan_adapters_share_semantic_request(self):
        content = b'label start:\n    e "Encore tonight."\n    "Keep [CharacterA_name!t]."\n'
        digest = hashlib.sha256(content).hexdigest()
        document = SourceDocument(
            file_rel_path='script.rpy',
            file_path='C:/fixture/script.rpy',
            size=len(content),
            sha256=digest,
            content=content,
        )
        project = types.SimpleNamespace(
            engine='renpy',
            adapter_version='fixture-adapter',
            project_snapshot_fingerprint='project-snapshot',
            source_documents=(document,),
        )
        snapshot = types.SimpleNamespace(project=project)
        file_jobs = [{
            'file_rel_path': 'script.rpy',
            'file_path': document.file_path,
            'tasks': [
                {
                    'id': 'script:1:4',
                    'text': 'Encore tonight.',
                    'line': 1,
                    'speaker_id': 'e',
                    'speaker_name': 'Eileen',
                    'block_name': 'start',
                },
                {
                    'id': 'script:2:4',
                    'text': 'Keep [CharacterA_name!t].',
                    'line': 2,
                    'block_name': 'start',
                },
            ],
        }]
        routing = model_profile.resolve_routing_plan_from_runtime(
            sync_backend='gemini',
            sync_model='gemini-2.5-flash',
            sync_models=('gemini-2.5-flash',),
        )
        glossary = {
            'Encore': '返场',
        }
        preserve = ['[CharacterA_name!t]']
        non_translatable = {'Eileen'}
        batch_jobs = batch_mod.TranslationFileJobs(
            file_jobs,
            adapter_snapshot=snapshot,
        )

        patches = (
            mock.patch.object(runtime, 'MAX_ITEMS', 60),
            mock.patch.object(runtime, 'MAX_CHARS', 18000),
            mock.patch.object(runtime, 'SYNC_CONTEXT_BEFORE', 30),
            mock.patch.object(runtime, 'SYNC_CONTEXT_AFTER', 10),
            mock.patch.object(runtime, 'SYNC_RAG_ENABLED', False),
            mock.patch.object(runtime, 'SYNC_STORY_MEMORY_ENABLED', False),
            mock.patch.object(runtime, 'SYNC_MACRO_SETTING', 'Use a warm stage tone.'),
            mock.patch.object(runtime, 'NORMALIZE_TRANSLATION_MAP', glossary),
            mock.patch.object(runtime, 'PRESERVE_TERMS', preserve),
            mock.patch.object(runtime, 'NON_TRANSLATABLE_EXACT', non_translatable),
            mock.patch.object(batch_mod, 'BATCH_TARGET_SIZE', 60),
            mock.patch.object(batch_mod, 'BATCH_TARGET_CHARS', 18000),
            mock.patch.object(batch_mod, 'BATCH_CONTEXT_BEFORE', 30),
            mock.patch.object(batch_mod, 'BATCH_CONTEXT_AFTER', 10),
            mock.patch.object(batch_mod, 'RAG_ENABLED', False),
            mock.patch.object(batch_mod, 'SOURCE_INDEX_ENABLED', False),
            mock.patch.object(batch_mod, 'STORY_MEMORY_ENABLED', False),
            mock.patch.object(batch_mod, 'PROJECT_ANALYSIS_ENABLED', False),
            mock.patch.object(batch_mod, 'BATCH_MACRO_SETTING', 'Use a warm stage tone.'),
            mock.patch.object(batch_mod.legacy, 'NORMALIZE_TRANSLATION_MAP', glossary),
            mock.patch.object(batch_mod.legacy, 'PRESERVE_TERMS', preserve),
            mock.patch.object(batch_mod.legacy, 'NON_TRANSLATABLE_EXACT', non_translatable),
            mock.patch.object(
                batch_mod,
                'load_injectable_project_context_for_prompts',
                return_value={},
            ),
        )
        with ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            sync_build, _captures = runtime.build_sync_translation_plan(
                file_jobs, snapshot, routing, run_id='run-a'
            )
            sync_repeat, _captures = runtime.build_sync_translation_plan(
                file_jobs, snapshot, routing, run_id='run-b'
            )
            batch_build = batch_mod._build_batch_translation_plan(
                batch_jobs,
                routing_plan=routing,
            )['plan_build']

        self.assertEqual(sync_build.plan.plan_fingerprint, sync_repeat.plan.plan_fingerprint)
        self.assertEqual(
            [request.request_id for request in sync_build.requests],
            [request.request_id for request in sync_repeat.requests],
        )
        self.assertEqual(len(sync_build.requests), len(batch_build.requests))
        sync_request = sync_build.requests[0]
        batch_request = batch_build.requests[0]
        self.assertEqual(sync_request.system_instruction, batch_request.system_instruction)
        self.assertEqual(sync_request.user_prompt, batch_request.user_prompt)
        self.assertEqual(sync_request.response_schema, batch_request.response_schema)
        self.assertEqual(sync_request.expected_ids, batch_request.expected_ids)
        report = translation_plan.plan_diff(
            sync_build.requests,
            batch_build.requests,
        )
        self.assertTrue(report['equivalent'], translation_plan.format_plan_diff(report))
        self.assertEqual(
            translation_plan.canonical_semantic_request(sync_request),
            translation_plan.canonical_semantic_request(batch_request),
        )
        self.assertEqual(
            sync_request.prompt_fingerprint,
            batch_request.prompt_fingerprint,
        )
        self.assertEqual(sync_request.context_assembly, batch_request.context_assembly)
        self.assertIn('Use a warm stage tone.', sync_request.system_instruction)
        self.assertIn('Existing mapping: Encore -> 返场', sync_request.user_prompt)
        self.assertIn('Preserve: [CharacterA_name!t]', sync_request.user_prompt)
        self.assertEqual(
            sync_request.transport_metadata['sync_stage'],
            'initial_translation',
        )
        self.assertEqual(
            batch_request.transport_metadata['batch_key'],
            batch_request.chunk_id,
        )
        self.assertNotEqual(
            sync_request.generation_config['max_output_tokens'],
            batch_request.generation_config['max_output_tokens'],
        )
        self.assertNotEqual(
            sync_request.request_fingerprint,
            batch_request.request_fingerprint,
        )

    def test_batch_module_import_has_no_stdout_or_directory_side_effects(self):
        sentinel_stdout = io.StringIO()
        module_name = 'gemini_translate_batch'
        original_module = sys.modules.pop(module_name, None)
        try:
            with (
                mock.patch('sys.stdout', sentinel_stdout),
                mock.patch('os.makedirs') as makedirs_mock,
            ):
                imported = importlib.import_module(module_name)
                self.assertIs(sys.stdout, sentinel_stdout)
                self.assertEqual(imported.BATCH_MACRO_SETTING, '')

            makedirs_mock.assert_not_called()
        finally:
            if original_module is not None:
                sys.modules[module_name] = original_module
            else:
                sys.modules.pop(module_name, None)

    def test_batch_cli_without_command_exits_usage_without_submit(self):
        output = io.StringIO()
        err = io.StringIO()

        with (
            mock.patch('sys.stdout', output),
            mock.patch('sys.stderr', err),
            mock.patch.object(batch_mod, 'initialize_batch_logging') as logging_mock,
            mock.patch.object(batch_mod.legacy, 'load_config') as load_config_mock,
            mock.patch.object(batch_mod, 'submit_manifest') as submit_mock,
        ):
            with self.assertRaises(SystemExit) as raised:
                batch_mod.main([])

        self.assertEqual(raised.exception.code, 2)
        combined = output.getvalue() + err.getvalue()
        self.assertIn('usage:', combined)
        self.assertIn('required: command', combined)
        logging_mock.assert_not_called()
        load_config_mock.assert_not_called()
        submit_mock.assert_not_called()

    def test_batch_cli_help_does_not_load_runtime_settings(self):
        output = io.StringIO()

        with (
            mock.patch('sys.stdout', output),
            mock.patch.object(batch_mod, 'initialize_batch_logging') as logging_mock,
            mock.patch.object(batch_mod.legacy, 'load_config') as load_config_mock,
            mock.patch.object(batch_mod.legacy, 'load_translator_settings') as settings_mock,
            mock.patch.object(batch_mod.legacy, 'load_glossary') as glossary_mock,
            mock.patch.object(batch_mod, 'load_batch_settings') as batch_settings_mock,
        ):
            with self.assertRaises(SystemExit) as raised:
                batch_mod.main(['--help'])

        self.assertEqual(raised.exception.code, 0)
        self.assertIn('usage:', output.getvalue())
        logging_mock.assert_not_called()
        load_config_mock.assert_not_called()
        settings_mock.assert_not_called()
        glossary_mock.assert_not_called()
        batch_settings_mock.assert_not_called()

    def test_batch_system_instruction_has_readable_empty_macro_default(self):
        old_macro_setting = batch_mod.BATCH_MACRO_SETTING
        try:
            batch_mod.BATCH_MACRO_SETTING = ''
            instruction = batch_mod.build_system_instruction()
        finally:
            batch_mod.BATCH_MACRO_SETTING = old_macro_setting

        self.assertIn('Setting:', instruction)
        setting_block = instruction.split('Task:', 1)[0]
        self.assertNotIn('????', setting_block)

    def test_short_preserve_terms_allow_adjacent_chinese(self):
        with (
            mock.patch.object(runtime, 'PRESERVE_TERMS', ['Lou', 'Max', 'Mo']),
            mock.patch.object(runtime, 'PRESERVE_TERMS_LOWER', {'lou', 'max', 'mo'}),
        ):
            self.assertEqual(runtime.missing_preserved_terms('Lou laughs.', 'Lou笑了。'), [])
            self.assertEqual(runtime.missing_preserved_terms('Max cooks.', 'Max做饭。'), [])
            self.assertEqual(runtime.missing_preserved_terms('Moon rises.', '月亮升起。'), [])
            self.assertEqual(runtime.missing_preserved_terms('Lou laughs.', 'CloudLou笑了。'), ['Lou'])

    def test_normalization_respects_keep_phrases_boundaries_and_renpy_fields(self):
        with (
            mock.patch.object(runtime, 'PRESERVE_TERMS', ['North Gate']),
            mock.patch.object(runtime, 'NORMALIZE_TRANSLATION_MAP', {'Gate': '门', 'Credits': '积分', 'ID': '编号'}),
            mock.patch.object(runtime, 'GLOSSARY_CASE_SENSITIVE', {}),
        ):
            self.assertEqual(runtime.apply_normalization('north gate, gatekeeper, gate: [credits] credits id ID'),
                             'north gate, gatekeeper, 门: [credits] 积分 id 编号')

    def test_short_preserve_terms_do_not_match_contractions(self):
        with (
            mock.patch.object(runtime, 'PRESERVE_TERMS', ['Don']),
            mock.patch.object(runtime, 'PRESERVE_TERMS_LOWER', {'don'}),
        ):
            self.assertEqual(runtime.missing_preserved_terms("Don't move.", '别动。'), [])
            self.assertEqual(runtime.missing_preserved_terms('Don moved.', '他动了。'), ['Don'])

    def test_preserve_terms_allow_renpy_field_translation_conversion(self):
        with (
            mock.patch.object(runtime, 'PRESERVE_TERMS', ['[Main]']),
            mock.patch.object(runtime, 'PRESERVE_TERMS_LOWER', {'[main]'}),
        ):
            self.assertEqual(
                runtime.missing_preserved_terms('[Main], are you listening?', '[Main!t]，你在听吗？'),
                [],
            )

    def test_preserve_terms_ignore_common_mark_my_words_idiom(self):
        with (
            mock.patch.object(runtime, 'PRESERVE_TERMS', ['Mark']),
            mock.patch.object(runtime, 'PRESERVE_TERMS_LOWER', {'mark'}),
        ):
            self.assertEqual(
                runtime.missing_preserved_terms('Mark my words, this will work.', '???????????'),
                [],
            )
            self.assertEqual(runtime.missing_preserved_terms('Mark said so.', '?????'), ['Mark'])

    def test_short_preserve_terms_allow_matching_renpy_name_field(self):
        with (
            mock.patch.object(runtime, 'PRESERVE_TERMS', ['CharacterA', 'OtherName']),
            mock.patch.object(runtime, 'PRESERVE_TERMS_LOWER', {'charactera', 'othername'}),
        ):
            self.assertEqual(runtime.missing_preserved_terms('coach CharacterA said so.', '[CharacterA_name!t] 教练这么说。'), [])
            self.assertEqual(runtime.missing_preserved_terms('OtherName said so.', '[CharacterA_name!t] 这么说。'), ['OtherName'])

    def test_preserve_terms_allow_known_aliases(self):
        with (
            mock.patch.object(runtime, 'PRESERVE_TERMS', ['E.A.']),
            mock.patch.object(runtime, 'PRESERVE_TERMS_LOWER', {'e.a.'}),
            mock.patch.object(runtime, 'PRESERVE_TERM_ALIASES', {
                'E.A.': ('E. A.', 'Example Academy'),
            }),
        ):
            self.assertEqual(runtime.missing_preserved_terms('I am in E.A. now.', '我现在在Example Academy。'), [])
            self.assertEqual(runtime.missing_preserved_terms('I am in E.A. now.', '我现在在学校。'), ['E.A.'])
    def test_non_chinese_term_translation_allows_repeated_preserved_phrase(self):
        with (
            mock.patch.object(runtime, 'PRESERVE_TERMS', ['Music Appreciation']),
            mock.patch.object(runtime, 'PRESERVE_TERMS_LOWER', {'music appreciation'}),
        ):
            self.assertTrue(runtime.allow_non_chinese_term_translation(
                'Music Appreciation...Music Appreciation...',
                'Music Appreciation……Music Appreciation……',
            ))

    def test_non_translatable_accepts_ui_labels_formats_and_identifiers(self):
        self.assertTrue(runtime.is_non_translatable('Page Up'))
        self.assertTrue(runtime.is_non_translatable('+III'))
        self.assertTrue(runtime.is_non_translatable('%b %d, %H:%M'))
        self.assertTrue(runtime.is_non_translatable('CharacterA_name'))
        self.assertFalse(runtime.is_non_translatable('I'))

    def test_ellipsis_and_stretched_words_are_not_effect_evidence(self):
        for text in ('Wait...', 'then...', 'Unless…', '...trouble.', 'Well...',
                     'Yeah...', '{i}Now...{/i}', '[name] Wait...', 'Noooo!', 'W-wait...'):
            with self.subTest(text=text):
                self.assertFalse(runtime.is_short_effect(text))
                self.assertFalse(runtime.is_non_translatable(text))
        for text in ('...', '……', 'Aaargh...', 'Grrrr!', 'Hngh', 'Hmm.', 'KTRM?'):
            with self.subTest(text=text):
                self.assertTrue(runtime.is_short_effect(text))
                self.assertTrue(runtime.is_non_translatable(text))
                self.assertIsNone(runtime.empty_target_source_for_pending(text, ''))
                self.assertEqual(runtime.empty_target_source_for_pending(text, '', include_preserved=True), text)
        for text in ('', '{w}', '[name]', 'music.ogg', 'hero_name', '123', '%H:%M', '+III'):
            with self.subTest(text=text):
                self.assertFalse(runtime.is_preservable_native_effect(text))

    def test_short_sentence_empty_targets_share_scanner_identity(self):
        lines = ['translate schinese probe:\n']
        for text in ('Wait...', 'Then...', 'A normal sentence.'):
            lines.extend([f'    # e "{text}"\n', '    e ""\n'])
        tasks = runtime.collect_tasks(lines)
        mapping = runtime.scan_all_translation_units(lines, 'probe.rpy')
        self.assertEqual([task['text'] for task in tasks], ['Wait...', 'Then...', 'A normal sentence.'])
        self.assertEqual(len(mapping), 3)
        self.assertEqual([task['line'] for task in tasks], [value[0] for value in mapping.values()])

    def test_closing_tag_fix_keeps_asset_and_identifier_guards(self):
        excluded = ('{i}music.ogg{/i}', '{i}hero_name{/i}', '{i}+III{/i}', '{i}%H:%M{/i}')
        for text in excluded:
            with self.subTest(text=text):
                self.assertFalse(runtime._is_translation_target_text(text))
                self.assertIsNone(runtime.empty_target_source_for_pending(text, '', include_preserved=True))
        lines = ['translate schinese guarded:\n']
        for text in (*excluded, '{i}Wait...{/i}'):
            lines.extend([f'    # e "{text}"\n', '    e ""\n'])
        self.assertEqual([task['text'] for task in runtime.collect_tasks(lines)], ['{i}Wait...{/i}'])

    def test_translation_templates_skip_keyword_argument_strings(self):
        lines = [
            'translate schinese sample_block:\n',
            '\n',
            '    # "[Main]" "Hello there." (ctc="ctc_blink", ctc_position="nestled")\n',
            '    "[Main]" "Hello there." (ctc="ctc_blink", ctc_position="nestled")\n',
        ]

        tasks = runtime.collect_tasks(lines)
        task_texts = [task['text'] for task in tasks]
        mapping = runtime.scan_all_translation_units(lines, 'sample.rpy')
        scanned_texts = [value[3] for value in mapping.values()]

        self.assertIn('Hello there.', task_texts)
        self.assertNotIn('ctc_blink', task_texts)
        self.assertNotIn('nestled', task_texts)
        self.assertEqual(scanned_texts, ['Hello there.'])
        self.assertEqual(tasks[0]['block_index'], 1)
        self.assertTrue(all(':sample_block:1:' in identity for identity in mapping))

    def test_collect_tasks_with_progress_counts_finished_translation_targets(self):
        lines = [
            "translate schinese sample_block:\n",
            "\n",
            '    # e "Hello there."\n',
            '    e "你好。"\n',
            "\n",
            '    # e "Goodbye now."\n',
            '    e "Goodbye now."\n',
        ]

        tasks, progress = runtime.collect_tasks_with_progress(lines)

        self.assertEqual([task["text"] for task in tasks], ["Goodbye now."])
        self.assertEqual(progress, {"translated_count": 1})
        self.assertEqual(runtime.collect_tasks(lines), tasks)

    def test_collect_tasks_treats_empty_catalog_targets_as_pending(self):
        lines = [
            "translate schinese scene_1:\n",
            '    # e "Hello there."\n',
            '    e ""\n',
            "translate schinese strings:\n",
            '    old "Good morning."\n',
            '    new ""\n',
            "translate schinese scene_2:\n",
            '    # e "Already done."\n',
            '    e "已经完成。"\n',
            "translate schinese scene_3:\n",
            '    # e ""\n',
            '    e ""\n',
        ]
        tasks, progress = runtime.collect_tasks_with_progress(lines)
        self.assertEqual(
            [task["text"] for task in tasks],
            ["Hello there.", "Good morning."],
        )
        self.assertEqual(progress, {"translated_count": 1})
        self.assertEqual(tasks[0]["live_catalog_text"], "")
        self.assertEqual(tasks[1]["live_catalog_text"], "")
        self.assertTrue(runtime.is_blank_dialogue_text(""))
        self.assertTrue(runtime.is_blank_dialogue_text("   "))
        self.assertIsNone(runtime.empty_target_source_for_pending(None, ""))
        self.assertIsNone(runtime.empty_target_source_for_pending("", ""))
        self.assertEqual(
            runtime.empty_target_source_for_pending("Hello there.", ""),
            "Hello there.",
        )


    def test_batch_non_chinese_allowance_accepts_say_speaker_label_item(self):
        line = '    "Terry" "Hello there." (ctc="ctc_blink", ctc_position="nestled")\n'
        start = line.index('"Terry"')
        end = start + len('"Terry"')
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_path = Path(tmpdir) / 'sample.rpy'
            sample_path.write_text(line, encoding='utf-8')
            item = {'start': start, 'end': end, 'line_number': 1}
            manifest = {'tl_dir': tmpdir}
            chunk = {'file_rel_path': 'sample.rpy', 'glossary_hits': [], 'history_hits': []}

            self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
                manifest,
                chunk,
                'Terry',
                'Terry',
                item=item,
            ))

    def test_batch_non_chinese_allowance_accepts_manifest_keyword_argument_item(self):
        line = '    "[Main]" "Hello there." (ctc="ctc_blink", ctc_position="nestled")\n'
        start = line.index('"ctc_blink"')
        end = start + len('"ctc_blink"')
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_path = Path(tmpdir) / 'sample.rpy'
            sample_path.write_text(line, encoding='utf-8')
            item = {'start': start, 'end': end, 'line_number': 1}
            manifest = {'tl_dir': tmpdir}
            chunk = {'file_rel_path': 'sample.rpy', 'glossary_hits': [], 'history_hits': []}

            self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
                manifest,
                chunk,
                'ctc_blink',
                'ctc_blink',
                item=item,
            ))
            self.assertFalse(batch_mod.allow_non_chinese_batch_translation(
                manifest,
                chunk,
                'ctc_blink',
                'ctc_blink',
                item=None,
            ))

    def test_phrase_preserve_terms_allow_non_chinese_punctuation_change(self):
        with (
            mock.patch.object(runtime, 'PRESERVE_TERMS', [
                'Sample Group',
                'Dr. Example',
                'Example City',
                'Sample Series',
            ]),
            mock.patch.object(runtime, 'PRESERVE_TERMS_LOWER', {
                'sample group',
                'dr. example',
                'example city',
                'sample series',
            }),
        ):
            self.assertTrue(runtime.allow_non_chinese_term_translation('Sample Group!', 'Sample Group！'))
            self.assertTrue(runtime.allow_non_chinese_term_translation('Dr. Example?', 'Dr. Example？'))
            self.assertFalse(runtime.allow_non_chinese_term_translation('New Heart?', 'New Heart？'))

    def test_batch_request_includes_request_level_safety_settings(self):
        old_safety_settings = batch_mod.BATCH_SAFETY_SETTINGS
        try:
            batch_mod.BATCH_SAFETY_SETTINGS = [
                {
                    'category': 'HARM_CATEGORY_SEXUALLY_EXPLICIT',
                    'threshold': 'BLOCK_NONE',
                }
            ]
            request = batch_mod.build_batch_request({
                'key': 'chunk-1',
                'context_past': [],
                'context_future': [],
                'glossary_hits': [],
                'history_hits': [],
                'source_hits': [],
                'items': [{'id': 'item-1', 'text': 'Hello'}],
            })
        finally:
            batch_mod.BATCH_SAFETY_SETTINGS = old_safety_settings

        self.assertNotIn('safety_settings', request['request']['generation_config'])
        self.assertEqual(
            request['request']['safety_settings'],
            [{'category': 'HARM_CATEGORY_SEXUALLY_EXPLICIT', 'threshold': 'BLOCK_NONE'}],
        )

    def test_batch_safety_settings_normalizer_accepts_adult_preset(self):
        self.assertEqual(
            batch_mod.normalize_batch_safety_settings('relaxed_adult'),
            [{'category': 'HARM_CATEGORY_SEXUALLY_EXPLICIT', 'threshold': 'BLOCK_NONE'}],
        )
        self.assertEqual(
            batch_mod.normalize_batch_safety_settings([
                {'category': 'sexually_explicit', 'threshold': 'none'},
            ]),
            [{'category': 'HARM_CATEGORY_SEXUALLY_EXPLICIT', 'threshold': 'BLOCK_NONE'}],
        )

    def test_batch_non_chinese_allowance_accepts_preserved_names_and_acronyms(self):
        with (
            mock.patch.object(runtime, 'PRESERVE_TERMS', ['SampleActor', 'ExampleCreator', 'US']),
            mock.patch.object(runtime, 'PRESERVE_TERMS_LOWER', {'sampleactor', 'examplecreator', 'us'}),
        ):
            self.assertFalse(batch_mod.looks_like_preserved_or_acronym_text('us'))
            self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
                {},
                {'glossary_hits': [], 'history_hits': []},
                '"AR?"',
                '“AR？”',
            ))
            self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
                {},
                {'glossary_hits': [], 'history_hits': []},
                'S-sampleactor!?',
                'S-Sampleactor！？',
            ))
            self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
                {},
                {'glossary_hits': [], 'history_hits': []},
                'ExampleCreator',
                'ExampleCreator',
            ))
            self.assertFalse(batch_mod.allow_non_chinese_batch_translation(
                {},
                {'glossary_hits': [], 'history_hits': []},
                '"Macroeconomics."',
                '"Macroeconomics。"',
            ))
    def test_batch_non_chinese_allowance_accepts_static_context_items(self):
        self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
            {},
            {'file_rel_path': 'screens_patronlistitem.rpy'},
            'Alpha, Beta, Gamma',
            'Alpha, Beta, Gamma',
        ))
        self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
            {},
            {'file_rel_path': 'screens_menu_about.rpy'},
            '{a=https://example.test}Example Mascot{/a}.',
            '{a=https://example.test}Example Mascot{/a}。',
        ))
        self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
            {},
            {'file_rel_path': 'screens_menu_about.rpy'},
            'Avi, MJ, Sinta, Steven.',
            'Avi, MJ, Sinta, Steven。',
        ))
        self.assertFalse(batch_mod.allow_non_chinese_batch_translation(
            {},
            {'file_rel_path': 'screens_menu_about.rpy'},
            'Main Writer: Example Writer',
            'Main Writer: Example Writer',
        ))
        self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
            {},
            {'file_rel_path': 'screens_charselect.rpy'},
            'Example Creator',
            'Example Creator',
        ))
        self.assertFalse(batch_mod.allow_non_chinese_batch_translation(
            {},
            {'file_rel_path': 'screens_charselect.rpy'},
            'Birthday: April 25th',
            'Birthday: April 25th',
        ))
        self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
            {},
            {'file_rel_path': 'script_define.rpy'},
            'Theodore',
            'Theodore',
        ))
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmpdir:
            base_dir = Path(tmpdir)
            source_path = base_dir / 'game' / 'script.rpy'
            source_path.parent.mkdir(parents=True)
            source_path.write_text('if Main == _("Herbert"):\n    pass\n', encoding='utf-8')
            tl_dir = base_dir / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            tl_path = tl_dir / 'script.rpy'
            tl_path.write_text('# game/script.rpy:1\nold "Herbert"\nnew "Herbert"\n', encoding='utf-8')
            self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
                {'base_dir': str(base_dir), 'tl_dir': str(tl_dir)},
                {'file_rel_path': 'script.rpy'},
                'Herbert',
                'Herbert',
                item={'line_number': 3},
            ))
            self.assertFalse(batch_mod.allow_non_chinese_batch_translation(
                {'base_dir': str(base_dir), 'tl_dir': str(tl_dir)},
                {'file_rel_path': 'script.rpy'},
                'No',
                'No',
                item={'line_number': 3},
            ))
        self.assertFalse(batch_mod.allow_non_chinese_batch_translation(
            {},
            {'file_rel_path': 'script.rpy', 'glossary_hits': [], 'history_hits': []},
            'But who is this Campbell?',
            'But who is this Campbell?',
        ))

    def test_batch_non_chinese_allowance_uses_glossary_without_rag_enabled(self):
        chunk = {
            'glossary_hits': [{'source': 'Sample Group', 'target': 'Sample Group'}],
            'history_hits': [],
        }
        with (
            mock.patch.object(batch_mod, 'RAG_ENABLED', False),
            mock.patch.object(runtime, 'PRESERVE_TERMS', []),
            mock.patch.object(runtime, 'PRESERVE_TERMS_LOWER', set()),
            mock.patch.object(batch_mod, '_RAG_PRESERVED_TERMS_CACHE', None),
            mock.patch.object(batch_mod, '_RAG_PRESERVED_TERMS_CACHE_KEY', None),
        ):
            self.assertTrue(batch_mod.allow_non_chinese_batch_translation(
                {'rag_enabled': False},
                chunk,
                'Sample Group!',
                'Sample Group！',
            ))
            self.assertFalse(batch_mod.allow_non_chinese_batch_translation(
                {'rag_enabled': False},
                {'glossary_hits': [], 'history_hits': []},
                'Unlisted Group?',
                'Unlisted Group？',
            ))

    def test_collect_tasks_keeps_distinct_entries_on_same_line(self):
        tasks = runtime.collect_tasks(['call screen test("Hello", "World")\n'])
        self.assertEqual(len(tasks), 2)
        self.assertNotEqual(tasks[0]['start'], tasks[1]['start'])
        self.assertNotEqual(tasks[0]['progress_entry'], tasks[1]['progress_entry'])

    def test_collect_tasks_records_dialogue_speaker_id(self):
        tasks = runtime.collect_tasks([
            'e happy "Hello Noah"\n',
            'text "Start Game"\n',
        ])
        by_text = {task['text']: task for task in tasks}

        self.assertEqual(by_text['Hello Noah'].get('speaker_id'), 'e')
        self.assertEqual(by_text['Hello Noah'].get('speaker'), 'e')
        self.assertNotIn('speaker_id', by_text['Start Game'])

    def test_collect_tasks_uses_character_defines_for_speaker_name(self):
        tasks = runtime.collect_tasks([
            'define e = Character("Eileen")\n',
            'define n = Character(_("Noah"), color="#fff")\n',
            'e "Hello Noah"\n',
            'n "Hi Eileen"\n',
        ])
        by_text = {task['text']: task for task in tasks}

        self.assertNotIn('Eileen', by_text)
        self.assertNotIn('Noah', by_text)
        self.assertEqual(by_text['Hello Noah'].get('speaker_id'), 'e')
        self.assertEqual(by_text['Hello Noah'].get('speaker_name'), 'Eileen')
        self.assertEqual(by_text['Hi Eileen'].get('speaker_id'), 'n')
        self.assertEqual(by_text['Hi Eileen'].get('speaker_name'), 'Noah')

    def test_collect_tasks_keeps_character_kwargs_after_display_name(self):
        tasks = runtime.collect_tasks([
            'define e = Character("Eileen", what_prefix=" says ")\n',
            'e "Hello Noah"\n',
        ])
        by_text = {task['text']: task for task in tasks}

        self.assertNotIn('Eileen', by_text)
        self.assertIn(' says ', by_text)
        self.assertEqual(by_text['Hello Noah'].get('speaker_name'), 'Eileen')

    def test_collect_tasks_resolves_character_defines_in_file_order(self):
        tasks = runtime.collect_tasks([
            'define e = Character("Eileen")\n',
            'e "Before"\n',
            'define e = Character("Echo")\n',
            'e "After"\n',
        ])
        by_text = {task['text']: task for task in tasks}

        self.assertEqual(by_text['Before'].get('speaker_name'), 'Eileen')
        self.assertEqual(by_text['After'].get('speaker_name'), 'Echo')

    def test_collect_tasks_skips_multiline_character_display_name(self):
        tasks = runtime.collect_tasks([
            'define e = Character(\n',
            '    _("Eileen"),\n',
            '    what_prefix=" says ",\n',
            ')\n',
            'e "Hello Noah"\n',
        ])
        by_text = {task['text']: task for task in tasks}

        self.assertNotIn('Eileen', by_text)
        self.assertIn(' says ', by_text)
        self.assertEqual(by_text['Hello Noah'].get('speaker_name'), 'Eileen')

    def test_runtime_import_does_not_load_relation_analyzer_common(self):
        result = subprocess.run(
            [
                sys.executable,
                '-c',
                (
                    'import sys\n'
                    'import translator_runtime\n'
                    'print("COMMON_IMPORTED=%s" % ("relation_analyzer.common" in sys.modules))\n'
                ),
            ],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            capture_output=True,
            check=True,
        )

        self.assertIn('COMMON_IMPORTED=False', result.stdout)

    def test_collect_tasks_allows_new_as_dialogue_speaker_id(self):
        tasks = runtime.collect_tasks(['new "Hello Noah"\n'])

        self.assertEqual(tasks[0].get('speaker_id'), 'new')

    def test_collect_tasks_skips_new_speaker_id_in_translation_templates(self):
        tasks = runtime.collect_tasks([
            'translate schinese start_123:\n',
            '    old "Hello Noah"\n',
            '    new "Hello Noah"\n',
        ])

        self.assertEqual(len(tasks), 1)
        self.assertNotIn('speaker_id', tasks[0])

    def test_infer_dialogue_speaker_skips_non_speaker_names(self):
        line = 'call e happy "Hello Noah"\n'
        self.assertEqual(
            runtime.infer_dialogue_speaker_id(line, line.index('"')),
            'e',
        )

    def test_infer_dialogue_speaker_uses_inline_dialogue_segment(self):
        line = 'if unlocked: e "Hello Noah"\n'
        self.assertEqual(
            runtime.infer_dialogue_speaker_id(line, line.index('"')),
            'e',
        )

    def test_infer_dialogue_speaker_skips_define_expressions(self):
        line = 'define e = Character("Eileen")\n'
        self.assertEqual(runtime.infer_dialogue_speaker_id(line, line.index('"')), '')

    def test_quote_with_round_trips_prefixed_literals(self):
        prefix, quote = runtime.parse_string_literal_format('u"Hello"')
        literal = runtime.quote_with('\u4f60\u597d', quote, prefix=prefix)
        self.assertEqual(ast.literal_eval(literal), '\u4f60\u597d')
        self.assertTrue(literal.startswith('u"'))

        prefix, quote = runtime.parse_string_literal_format('r"Hello"')
        literal = runtime.quote_with(r'A\B', quote, prefix=prefix)
        self.assertEqual(ast.literal_eval(literal), r'A\B')
        self.assertFalse(literal.startswith('r'))

        prefix, quote = runtime.parse_string_literal_format('"""Hello"""')
        literal = runtime.quote_with('\u4f60\u597d', quote, prefix=prefix)
        self.assertEqual(ast.literal_eval(literal), '\u4f60\u597d')

        literal = runtime.quote_with('a"b"', '"')
        self.assertEqual(ast.literal_eval(literal), 'a"b"')

        literal = runtime.quote_with('a\n"b"\n', '"')
        self.assertEqual(ast.literal_eval(literal), 'a\n"b"\n')

    def test_rpa_index_loads_primitive_pickle_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / 'archive.rpa'
            data = b'test'
            raw_index = {'game/script.rpy': [(34, len(data), b'')]}
            payload = zlib.compress(pickle.dumps(raw_index, protocol=4))
            header = b'RPA-3.0 %016x %08x\n' % (34 + len(data), 0)
            archive_path.write_bytes(header + data + payload)

            index = runtime._read_rpa_index(str(archive_path))

        self.assertEqual(index, raw_index)

    def test_rpa_index_rejects_pickle_globals_without_executing(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / 'archive.rpa'
            marker_path = Path(tmp) / 'pickle-executed.txt'

            class Payload:
                def __reduce__(self):
                    return (os.system, (f'echo unsafe > "{marker_path}"',))

            payload = zlib.compress(pickle.dumps(Payload(), protocol=4))
            header = b'RPA-3.0 %016x %08x\n' % (34, 0)
            archive_path.write_bytes(header + payload)

            with self.assertRaises(pickle.UnpicklingError):
                runtime._read_rpa_index(str(archive_path))
            self.assertFalse(marker_path.exists())

    def test_prepare_launcher_does_not_guess_unrelated_python_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'tools.py').write_text('print("maintenance helper")\n', encoding='utf-8')

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(root)),
                mock.patch.object(runtime, 'PREP_LAUNCHER_PY', ''),
            ):
                self.assertEqual(runtime._resolve_prepare_launcher(), '')

    def test_prepare_launcher_still_detects_renpy_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root / 'Game.py'
            launcher.write_text('import renpy.bootstrap\n', encoding='utf-8')
            (root / 'tools.py').write_text('print("maintenance helper")\n', encoding='utf-8')

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(root)),
                mock.patch.object(runtime, 'PREP_LAUNCHER_PY', ''),
            ):
                self.assertEqual(runtime._resolve_prepare_launcher(), str(launcher))

    def test_prepare_launcher_uses_configured_renpy_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdk = root / 'renpy-sdk'
            sdk.mkdir()
            launcher = sdk / 'renpy.py'
            launcher.write_text('import renpy.bootstrap\n', encoding='utf-8')

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(root / 'work')),
                mock.patch.object(runtime, 'PREP_RENPY_SDK_DIR', str(sdk)),
                mock.patch.object(runtime, 'PREP_LAUNCHER_PY', ''),
            ):
                self.assertEqual(runtime._resolve_prepare_launcher(), str(launcher))

    def test_prepare_discovers_workspace_renpy_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            base = workspace / 'Game_Example' / 'work'
            sdk = workspace / 'renpy-8.5.2-sdk'
            sdk.mkdir(parents=True)
            (sdk / 'renpy.py').write_text('import renpy.bootstrap\n', encoding='utf-8')
            base.mkdir(parents=True)

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.object(runtime, 'ROOT_DIR', str(workspace / 'renpy-translation-lab')),
                mock.patch.object(runtime, 'TOOL_DIR', str(workspace / 'renpy-translation-lab')),
            ):
                self.assertEqual(runtime._discover_renpy_sdk_dir(), str(sdk))
                self.assertEqual(
                    runtime.discover_renpy_sdk_dir(
                        game_root=str(base),
                        tool_root=str(workspace / 'renpy-translation-lab'),
                        workspace_root=str(workspace),
                        include_runtime_defaults=False,
                    ),
                    str(sdk),
                )

    def test_discover_renpy_sdk_candidates_lists_and_sorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            older = workspace / 'renpy-8.9-sdk'
            newer = workspace / 'renpy-8.10-sdk'
            for sdk in (older, newer):
                sdk.mkdir(parents=True)
                (sdk / 'renpy.py').write_text('import renpy.bootstrap\n', encoding='utf-8')
            (workspace / 'not-sdk').mkdir()
            candidates = runtime.discover_renpy_sdk_candidates(
                [str(workspace)],
                include_runtime_defaults=False,
            )
            self.assertEqual(candidates, [str(newer), str(older)])
            self.assertTrue(runtime.is_renpy_sdk_dir(str(newer)))
            self.assertFalse(runtime.is_renpy_sdk_dir(str(workspace / 'not-sdk')))

    def test_prepare_discovers_newest_sdk_by_parsed_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            base = workspace / 'Game_Example' / 'work'
            older = workspace / 'renpy-8.9-sdk'
            newer = workspace / 'renpy-8.10-sdk'
            for sdk in (older, newer):
                sdk.mkdir(parents=True)
                (sdk / 'renpy.py').write_text('import renpy.bootstrap\n', encoding='utf-8')
            base.mkdir(parents=True)

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.object(runtime, 'ROOT_DIR', str(workspace / 'renpy-translation-lab')),
                mock.patch.object(runtime, 'TOOL_DIR', str(workspace / 'renpy-translation-lab')),
            ):
                self.assertEqual(runtime._discover_renpy_sdk_dir(), str(newer))

    def test_prepare_invalid_configured_sdk_does_not_auto_discover(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            base = workspace / 'Game_Example' / 'work'
            sdk = workspace / 'renpy-8.5.2-sdk'
            sdk.mkdir(parents=True)
            (sdk / 'renpy.py').write_text('import renpy.bootstrap\n', encoding='utf-8')
            base.mkdir(parents=True)
            config_path = workspace / 'translator_config.json'
            config_path.write_text(
                json.dumps(
                    {
                        'game_root': str(base),
                        'prepare': {'renpy_sdk_dir': 'missing-sdk'},
                    }
                ),
                encoding='utf-8',
            )

            with (
                mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                mock.patch.object(runtime, 'ROOT_DIR', str(workspace / 'renpy-translation-lab')),
                mock.patch.object(runtime, 'TOOL_DIR', str(workspace / 'renpy-translation-lab')),
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.dict(os.environ, {}, clear=True),
            ):
                runtime.load_translator_settings()
                # Nearby SDK must not be used unless explicitly configured or found via GUI search.
                self.assertEqual(runtime.PREP_RENPY_SDK_DIR, '')

    def test_prepare_empty_sdk_does_not_auto_discover_nearby(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            base = workspace / 'Game_Example' / 'work'
            sdk = workspace / 'renpy-8.5.2-sdk'
            sdk.mkdir(parents=True)
            (sdk / 'renpy.py').write_text('import renpy.bootstrap\n', encoding='utf-8')
            base.mkdir(parents=True)
            config_path = workspace / 'translator_config.json'
            config_path.write_text(
                json.dumps({'game_root': str(base), 'prepare': {'renpy_sdk_dir': ''}}),
                encoding='utf-8',
            )

            with (
                mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                mock.patch.object(runtime, 'ROOT_DIR', str(workspace / 'renpy-translation-lab')),
                mock.patch.object(runtime, 'TOOL_DIR', str(workspace / 'renpy-translation-lab')),
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.dict(os.environ, {}, clear=True),
            ):
                runtime.load_translator_settings()
                self.assertEqual(runtime.PREP_RENPY_SDK_DIR, '')

    def test_load_settings_without_game_root_does_not_use_tool_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            tool = Path(tmp) / 'renpy-translation-lab'
            tool.mkdir()
            config_path = tool / 'translator_config.json'
            config_path.write_text(json.dumps({'prepare': {}}), encoding='utf-8')
            parent_decoy = Path(tmp) / 'should_not_be_base'
            parent_decoy.mkdir()

            with (
                mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                mock.patch.object(runtime, 'ROOT_DIR', str(tool)),
                mock.patch.object(runtime, 'TOOL_DIR', str(tool)),
                mock.patch.dict(os.environ, {}, clear=True),
            ):
                runtime.load_translator_settings()
                self.assertEqual(runtime.BASE_DIR, '')
                self.assertEqual(runtime.TL_DIR, '')
                self.assertEqual(runtime.WORK_GAME_DIR, '')
                self.assertNotEqual(
                    os.path.normcase(os.path.abspath(runtime.BASE_DIR or '')),
                    os.path.normcase(str(Path(tmp).resolve())),
                )

    def test_empty_base_dir_path_helpers_do_not_use_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd_work = Path(tmp) / 'work'
            cwd_work.mkdir()
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                with mock.patch.object(runtime, 'BASE_DIR', ''):
                    with self.assertRaises(runtime.MissingGameRootError):
                        runtime.resolve_work_dir()
                    with self.assertRaises(runtime.MissingGameRootError):
                        runtime.resolve_project_root()
                    with self.assertRaises(SystemExit) as ctx:
                        runtime.run_prepare_steps()
                    self.assertIn('game_root', str(ctx.exception).lower())
                    result = runtime.bootstrap_work_from_original()
                    self.assertEqual(result['status'], 'failed')
                    self.assertIn('game_root', result['message'].lower())
                    self.assertEqual(runtime._resolve_prepare_launcher(), '')
                    self.assertEqual(
                        runtime._resolve_path('', '../original/game'),
                        '',
                    )
                    self.assertEqual(runtime.guess_project_slug(), 'unset')
                    self.assertEqual(
                        runtime._project_slug_from_base_dir(''),
                        'unset',
                    )
                    # Must not have created a project layout via CWD fallback.
                    self.assertFalse((Path(tmp) / 'original').exists())
            finally:
                os.chdir(old_cwd)

    def test_game_context_store_falls_back_to_unset_slug_layout(self):
        with mock.patch.object(runtime, 'BASE_DIR', ''), mock.patch.object(
            runtime, 'CONTEXT_STORAGE_LOCATION', 'game'
        ), mock.patch.object(runtime, 'LOG_DIR', '/tmp/tool-logs'):
            path = runtime.get_default_context_store_dir('rag_store')
            self.assertTrue(path.replace('\\', '/').endswith('rag_store/unset'))

    def test_invalid_configured_sdk_warns_and_stays_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            base = workspace / 'Game_Example' / 'work'
            base.mkdir(parents=True)
            nearby = workspace / 'renpy-8.5.2-sdk'
            nearby.mkdir()
            (nearby / 'renpy.py').write_text('import renpy.bootstrap\n', encoding='utf-8')
            config_path = workspace / 'translator_config.json'
            config_path.write_text(
                json.dumps(
                    {
                        'game_root': str(base),
                        'prepare': {'renpy_sdk_dir': str(workspace / 'missing-sdk')},
                    }
                ),
                encoding='utf-8',
            )
            buf = io.StringIO()
            with (
                mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                mock.patch.object(runtime, 'ROOT_DIR', str(workspace / 'tool')),
                mock.patch.object(runtime, 'TOOL_DIR', str(workspace / 'tool')),
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch('sys.stdout', buf),
            ):
                runtime.load_translator_settings()
                self.assertEqual(runtime.PREP_RENPY_SDK_DIR, '')
            self.assertIn('not a valid SDK', buf.getvalue())

    def test_translator_config_sync_settings_override_sync_defaults(self):
        old_values = {
            'models': runtime.MODELS,
            'model_index': runtime.CURRENT_MODEL_INDEX,
            'max_items': runtime.MAX_ITEMS,
            'max_chars': runtime.MAX_CHARS,
            'max_output_tokens': runtime.SYNC_MAX_OUTPUT_TOKENS,
            'timeout_seconds': runtime.SYNC_TIMEOUT_SECONDS,
            'include_files': runtime.INCLUDE_FILES,
            'include_prefixes': runtime.INCLUDE_PREFIXES,
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp)
                base = workspace / 'work'
                base.mkdir()
                config_path = workspace / 'translator_config.json'
                config_path.write_text(
                    json.dumps({
                        'game_root': str(base),
                        'include_files': ['game/tl/schinese/script.rpy'],
                        'include_prefixes': ['game/tl/schinese/chapter1'],
                        'sync': {
                            'models': [' ', 'gemini-sync-test'],
                            'chunk_size': 7,
                            'max_source_chars': 1234,
                            'max_output_tokens': 5678,
                            'timeout_seconds': 45,
                        },
                    }),
                    encoding='utf-8',
                )

                with (
                    mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                    mock.patch.dict(os.environ, {}, clear=True),
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    runtime.CURRENT_MODEL_INDEX = 3
                    runtime.MAX_ITEMS = 40
                    runtime.MAX_CHARS = 12000
                    runtime.SYNC_MAX_OUTPUT_TOKENS = 24576
                    runtime.SYNC_TIMEOUT_SECONDS = runtime.DEFAULT_SYNC_TIMEOUT_SECONDS
                    runtime.INCLUDE_FILES = set()
                    runtime.INCLUDE_PREFIXES = set()
                    runtime.load_translator_settings()

                self.assertEqual(runtime.MODELS, ['gemini-sync-test'])
                self.assertEqual(runtime.CURRENT_MODEL_INDEX, 0)
                self.assertEqual(runtime.get_current_model(), 'gemini-sync-test')
                self.assertEqual(runtime.MAX_ITEMS, 7)
                self.assertEqual(runtime.MAX_CHARS, 1234)
                self.assertEqual(runtime.SYNC_MAX_OUTPUT_TOKENS, 5678)
                self.assertEqual(runtime.SYNC_TIMEOUT_SECONDS, 45)
                self.assertEqual(runtime.INCLUDE_FILES, {'game/tl/schinese/script.rpy'})
                self.assertEqual(runtime.INCLUDE_PREFIXES, {'game/tl/schinese/chapter1'})
        finally:
            runtime.MODELS = old_values['models']
            runtime.CURRENT_MODEL_INDEX = old_values['model_index']
            runtime.MAX_ITEMS = old_values['max_items']
            runtime.MAX_CHARS = old_values['max_chars']
            runtime.SYNC_MAX_OUTPUT_TOKENS = old_values['max_output_tokens']
            runtime.SYNC_TIMEOUT_SECONDS = old_values['timeout_seconds']
            runtime.INCLUDE_FILES = old_values['include_files']
            runtime.INCLUDE_PREFIXES = old_values['include_prefixes']

    def test_legacy_api_config_still_sets_sync_chunk_defaults(self):
        old_values = {
            'api_keys': runtime.API_KEYS,
            'models': runtime.MODELS,
            'model_index': runtime.CURRENT_MODEL_INDEX,
            'max_items': runtime.MAX_ITEMS,
            'max_chars': runtime.MAX_CHARS,
            'max_output_tokens': runtime.SYNC_MAX_OUTPUT_TOKENS,
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                config_path = Path(tmp) / 'api_keys.json'
                config_path.write_text(
                    json.dumps({
                        'api_keys': ['test-key'],
                        'models': [' ', 'gemini-legacy-test'],
                        'batch_size': 9,
                        'max_chars': 2222,
                        'sync_max_output_tokens': 3333,
                    }),
                    encoding='utf-8',
                )

                with (
                    mock.patch.object(runtime, 'CONFIG_FILE', str(config_path)),
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    runtime.API_KEYS = []
                    runtime.CURRENT_MODEL_INDEX = 2
                    runtime.MAX_ITEMS = 40
                    runtime.MAX_CHARS = 12000
                    runtime.SYNC_MAX_OUTPUT_TOKENS = 24576
                    runtime.load_config()

                self.assertEqual(runtime.MODELS, ['gemini-legacy-test'])
                self.assertEqual(runtime.CURRENT_MODEL_INDEX, 0)
                self.assertEqual(runtime.get_current_model(), 'gemini-legacy-test')
                self.assertEqual(runtime.MAX_ITEMS, 9)
                self.assertEqual(runtime.MAX_CHARS, 2222)
                self.assertEqual(runtime.SYNC_MAX_OUTPUT_TOKENS, 3333)
        finally:
            runtime.API_KEYS = old_values['api_keys']
            runtime.MODELS = old_values['models']
            runtime.CURRENT_MODEL_INDEX = old_values['model_index']
            runtime.MAX_ITEMS = old_values['max_items']
            runtime.MAX_CHARS = old_values['max_chars']
            runtime.SYNC_MAX_OUTPUT_TOKENS = old_values['max_output_tokens']

    def test_translator_config_empty_include_lists_clear_existing_filters(self):
        old_values = {
            'include_files': runtime.INCLUDE_FILES,
            'include_prefixes': runtime.INCLUDE_PREFIXES,
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp)
                base = workspace / 'work'
                base.mkdir()
                config_path = workspace / 'translator_config.json'
                config_path.write_text(
                    json.dumps({
                        'game_root': str(base),
                        'include_files': [],
                        'include_prefixes': [],
                    }),
                    encoding='utf-8',
                )

                with (
                    mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                    mock.patch.dict(os.environ, {}, clear=True),
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    runtime.INCLUDE_FILES = {'game/tl/schinese/old.rpy'}
                    runtime.INCLUDE_PREFIXES = {'game/tl/schinese/old'}
                    runtime.load_translator_settings()

                self.assertEqual(runtime.INCLUDE_FILES, set())
                self.assertEqual(runtime.INCLUDE_PREFIXES, set())
        finally:
            runtime.INCLUDE_FILES = old_values['include_files']
            runtime.INCLUDE_PREFIXES = old_values['include_prefixes']

    def test_legacy_api_config_empty_include_lists_clear_existing_filters(self):
        old_values = {
            'api_keys': runtime.API_KEYS,
            'include_files': runtime.INCLUDE_FILES,
            'include_prefixes': runtime.INCLUDE_PREFIXES,
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                config_path = Path(tmp) / 'api_keys.json'
                config_path.write_text(
                    json.dumps({
                        'api_keys': ['test-key'],
                        'include_files': [],
                        'include_prefixes': [],
                    }),
                    encoding='utf-8',
                )

                with (
                    mock.patch.object(runtime, 'CONFIG_FILE', str(config_path)),
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    runtime.API_KEYS = []
                    runtime.INCLUDE_FILES = {'game/tl/schinese/old.rpy'}
                    runtime.INCLUDE_PREFIXES = {'game/tl/schinese/old'}
                    runtime.load_config()

                self.assertEqual(runtime.INCLUDE_FILES, set())
                self.assertEqual(runtime.INCLUDE_PREFIXES, set())
        finally:
            runtime.API_KEYS = old_values['api_keys']
            runtime.INCLUDE_FILES = old_values['include_files']
            runtime.INCLUDE_PREFIXES = old_values['include_prefixes']

    def test_prepare_does_not_discover_sdk_when_base_dir_is_filesystem_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            sdk = workspace / 'renpy-8.5.2-sdk'
            sdk.mkdir()
            (sdk / 'renpy.py').write_text('import renpy.bootstrap\n', encoding='utf-8')

            with (
                mock.patch.object(runtime, 'BASE_DIR', os.path.abspath(os.sep)),
                mock.patch.object(runtime, 'ROOT_DIR', str(workspace)),
                mock.patch.object(runtime, 'TOOL_DIR', str(workspace / 'renpy-translation-lab')),
            ):
                self.assertEqual(runtime._discover_renpy_sdk_dir(), '')

    def test_prepare_template_command_uses_sdk_with_project_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            sdk = root / 'renpy-sdk'
            python_dir = sdk / 'lib' / 'py3-windows-x86_64'
            python_dir.mkdir(parents=True)
            python_exe = python_dir / 'python.exe'
            python_exe.write_text('', encoding='utf-8')
            launcher = sdk / 'renpy.py'
            launcher.write_text('import renpy.bootstrap\n', encoding='utf-8')

            with (
                mock.patch.object(runtime.sys, 'platform', 'win32'),
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.object(runtime, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(runtime, 'TL_DIR', str(base / 'game' / 'tl' / 'schinese')),
                mock.patch.object(runtime, 'PREP_RENPY_SDK_DIR', str(sdk)),
                mock.patch.object(runtime, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(runtime, 'PREP_PYTHON_EXE', ''),
                mock.patch.object(runtime, 'PREP_TEMPLATE_COMMAND', None),
                mock.patch.object(runtime, 'PREP_LANGUAGE', 'schinese'),
            ):
                info = runtime.get_prepare_template_command_info(str(base / 'game'))

            self.assertTrue(info['available'])
            self.assertEqual(info['kind'], 'sdk')
            self.assertEqual(info['command'], [str(python_exe), str(launcher), str(base), 'translate', 'schinese'])

    def test_prepare_template_command_uses_renpy_sh_on_non_windows_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            sdk = root / 'renpy-sdk'
            windows_python = sdk / 'lib' / 'py3-windows-x86_64' / 'python.exe'
            windows_python.parent.mkdir(parents=True)
            windows_python.write_text('', encoding='utf-8')
            launcher = sdk / 'renpy.py'
            launcher.write_text('import renpy.bootstrap\n', encoding='utf-8')
            shell_launcher = sdk / 'renpy.sh'
            shell_launcher.write_text('#!/bin/sh\n', encoding='utf-8')

            with (
                mock.patch.object(runtime.sys, 'platform', 'linux'),
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.object(runtime, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(runtime, 'TL_DIR', str(base / 'game' / 'tl' / 'schinese')),
                mock.patch.object(runtime, 'PREP_RENPY_SDK_DIR', str(sdk)),
                mock.patch.object(runtime, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(runtime, 'PREP_PYTHON_EXE', ''),
                mock.patch.object(runtime, 'PREP_TEMPLATE_COMMAND', None),
                mock.patch.object(runtime, 'PREP_LANGUAGE', 'schinese'),
            ):
                info = runtime.get_prepare_template_command_info(str(base / 'game'))

            self.assertTrue(info['available'])
            self.assertEqual(info['kind'], 'sdk')
            self.assertEqual(info['command'], [str(shell_launcher), str(base), 'translate', 'schinese'])
            self.assertEqual(info['cwd'], str(sdk))
            self.assertEqual(info['python_exe'], '')

    def test_find_bundled_python_ignores_windows_python_on_linux(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdk = Path(tmp) / 'renpy-sdk'
            windows_python = sdk / 'lib' / 'py3-windows-x86_64' / 'python.exe'
            windows_python.parent.mkdir(parents=True)
            windows_python.write_text('', encoding='utf-8')

            with mock.patch.object(runtime.sys, 'platform', 'linux'):
                self.assertEqual(runtime._find_bundled_python(str(sdk)), '')

    def test_prepare_existing_tl_without_launcher_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            tl_dir = base / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            (tl_dir / 'script.rpy').write_text('translate schinese strings:\n', encoding='utf-8')

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.object(runtime, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(runtime, 'TL_DIR', str(tl_dir)),
                mock.patch.object(runtime, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(runtime, 'PREP_ENABLED', True),
                mock.patch.object(runtime, 'PREP_UNPACK_RPA', False),
                mock.patch.object(runtime, 'PREP_GENERATE_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_REFRESH_EXISTING_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_RENPY_SDK_DIR', ''),
                mock.patch.object(runtime, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(runtime, 'PREP_TEMPLATE_COMMAND', None),
                mock.patch.object(runtime, '_run_prepare_command') as run_mock,
                mock.patch('sys.stdout', io.StringIO()),
            ):
                runtime.run_prepare_steps()

            run_mock.assert_not_called()

    def test_prepare_tl_files_do_not_skip_rpa_unpack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            source_game = root / 'original' / 'game'
            work_tl = base / 'game' / 'tl' / 'schinese'
            work_tl.mkdir(parents=True)
            (work_tl / 'script.rpy').write_text('translate schinese strings:\n', encoding='utf-8')
            source_game.mkdir(parents=True)
            archive = source_game / 'scripts.rpa'
            archive.write_bytes(b'RPA-3.0 placeholder')

            base_dir = runtime.canonical_abs_path(base)
            work_game_dir = runtime.canonical_abs_path(base / 'game')
            with (
                mock.patch.object(runtime, 'BASE_DIR', base_dir),
                mock.patch.object(runtime, 'WORK_GAME_DIR', work_game_dir),
                mock.patch.object(runtime, 'TL_DIR', runtime.canonical_abs_path(base / 'game' / 'tl' / 'schinese')),
                mock.patch.object(runtime, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(runtime, 'PREP_ENABLED', True),
                mock.patch.object(runtime, 'PREP_UNPACK_RPA', True),
                mock.patch.object(runtime, 'PREP_GENERATE_TEMPLATE', False),
                mock.patch.object(runtime, '_extract_rpa_scripts', return_value=2) as extract_mock,
                mock.patch('sys.stdout', io.StringIO()),
            ):
                runtime.run_prepare_steps()

            self.assertTrue((base / 'game' / 'tl' / 'schinese' / 'script.rpy').is_file())
            extract_mock.assert_called_once()
            args, kwargs = extract_mock.call_args
            self.assertEqual(
                args,
                (runtime.canonical_abs_path(archive), work_game_dir),
            )
            self.assertIsInstance(
                kwargs["extraction_budget"],
                runtime.RpaExtractionBudget,
            )

    def test_prepare_missing_tl_without_launcher_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.object(runtime, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(runtime, 'TL_DIR', str(base / 'game' / 'tl' / 'schinese')),
                mock.patch.object(runtime, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(runtime, 'PREP_ENABLED', True),
                mock.patch.object(runtime, 'PREP_UNPACK_RPA', False),
                mock.patch.object(runtime, 'PREP_GENERATE_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_REFRESH_EXISTING_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_RENPY_SDK_DIR', ''),
                mock.patch.object(runtime, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(runtime, 'PREP_TEMPLATE_COMMAND', None),
                mock.patch('sys.stdout', io.StringIO()),
            ):
                with self.assertRaises(SystemExit):
                    runtime.run_prepare_steps()

    def test_prepare_missing_tl_custom_template_command_error_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.object(runtime, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(runtime, 'TL_DIR', str(base / 'game' / 'tl' / 'schinese')),
                mock.patch.object(runtime, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(runtime, 'PREP_ENABLED', True),
                mock.patch.object(runtime, 'PREP_UNPACK_RPA', False),
                mock.patch.object(runtime, 'PREP_GENERATE_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_REFRESH_EXISTING_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_RENPY_SDK_DIR', ''),
                mock.patch.object(runtime, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(runtime, 'PREP_TEMPLATE_COMMAND', ['{missing_placeholder}']),
                mock.patch('sys.stdout', io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as raised:
                    runtime.run_prepare_steps()

            self.assertIn('Custom template command error', str(raised.exception))
            self.assertIn('missing_placeholder', str(raised.exception))

    def test_prepare_first_time_template_failure_blocks_even_with_partial_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            tl_dir = base / 'game' / 'tl' / 'schinese'

            def fail_after_partial_file(*_args):
                tl_dir.mkdir(parents=True)
                (tl_dir / 'partial.rpy').write_text('translate schinese strings:\n', encoding='utf-8')
                return False

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.object(runtime, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(runtime, 'TL_DIR', str(tl_dir)),
                mock.patch.object(runtime, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(runtime, 'PREP_ENABLED', True),
                mock.patch.object(runtime, 'PREP_UNPACK_RPA', False),
                mock.patch.object(runtime, 'PREP_GENERATE_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_REFRESH_EXISTING_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_TEMPLATE_COMMAND', ['generate-template']),
                mock.patch.object(runtime, '_run_prepare_command', side_effect=fail_after_partial_file),
                mock.patch('sys.stdout', io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as raised:
                    runtime.run_prepare_steps()

            self.assertIn('Translation template generation failed', str(raised.exception))

    def test_prepare_existing_tl_refresh_runs_template_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            tl_dir = base / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            (tl_dir / 'script.rpy').write_text('translate schinese strings:\n', encoding='utf-8')
            sdk = root / 'renpy-sdk'
            sdk.mkdir()
            launcher = sdk / 'renpy.py'
            launcher.write_text('import renpy.bootstrap\n', encoding='utf-8')

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.object(runtime, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(runtime, 'TL_DIR', str(tl_dir)),
                mock.patch.object(runtime, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(runtime, 'PREP_ENABLED', True),
                mock.patch.object(runtime, 'PREP_UNPACK_RPA', False),
                mock.patch.object(runtime, 'PREP_GENERATE_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_REFRESH_EXISTING_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_RENPY_SDK_DIR', str(sdk)),
                mock.patch.object(runtime, 'PREP_LAUNCHER_PY', ''),
                mock.patch.object(runtime, 'PREP_PYTHON_EXE', sys.executable),
                mock.patch.object(runtime, 'PREP_TEMPLATE_COMMAND', None),
                mock.patch.object(runtime, '_run_prepare_command', return_value=True) as run_mock,
                mock.patch('sys.stdout', io.StringIO()),
            ):
                runtime.run_prepare_steps()

            run_mock.assert_called_once()
            command = run_mock.call_args.args[0]
            self.assertEqual(command, [sys.executable, str(launcher), str(base), 'translate', 'schinese'])

    def test_prepare_existing_tl_refresh_disabled_skips_template_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'work'
            tl_dir = base / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            (tl_dir / 'script.rpy').write_text('translate schinese strings:\n', encoding='utf-8')
            sdk = root / 'renpy-sdk'
            sdk.mkdir()
            (sdk / 'renpy.py').write_text('import renpy.bootstrap\n', encoding='utf-8')

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(base)),
                mock.patch.object(runtime, 'WORK_GAME_DIR', str(base / 'game')),
                mock.patch.object(runtime, 'TL_DIR', str(tl_dir)),
                mock.patch.object(runtime, 'SOURCE_GAME_DIR', ''),
                mock.patch.object(runtime, 'PREP_ENABLED', True),
                mock.patch.object(runtime, 'PREP_UNPACK_RPA', False),
                mock.patch.object(runtime, 'PREP_GENERATE_TEMPLATE', True),
                mock.patch.object(runtime, 'PREP_REFRESH_EXISTING_TEMPLATE', False),
                mock.patch.object(runtime, 'PREP_RENPY_SDK_DIR', str(sdk)),
                mock.patch.object(runtime, '_run_prepare_command') as run_mock,
                mock.patch('sys.stdout', io.StringIO()),
            ):
                runtime.run_prepare_steps()

            run_mock.assert_not_called()

    def test_process_batch_returns_only_successful_progress_entries(self):
        batch = [
            {
                'id': 'file:0:1',
                'text': 'Hello',
                'line': 0,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:1',
            },
            {
                'id': 'file:0:10',
                'text': 'World',
                'line': 0,
                'start': 10,
                'end': 17,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:10',
            },
        ]
        replacements = {}
        with mock.patch.object(runtime, 'call_gemini_sdk', return_value=[
            {'id': 'file:0:1', 'translation': '\u4f60\u597d'},
            {'id': 'file:0:10', 'translation': 'World'},
        ]):
            successful = runtime.process_batch(batch, replacements)

        self.assertEqual(successful, ['task:0:1'])
        self.assertEqual(replacements, {0: [(1, 8, '\u4f60\u597d', '', '"')]})

    def test_process_batch_uses_injected_adapter_validator(self):
        batch = [
            {
                'id': 'file:0:1',
                'text': 'Hello',
                'line': 0,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:1',
            },
            {
                'id': 'file:0:10',
                'text': 'World',
                'line': 0,
                'start': 10,
                'end': 17,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:10',
            },
        ]
        validator = mock.Mock(
            side_effect=lambda entry, _translated: (
                entry['id'] == 'file:0:10',
                'adapter.validation.block',
            )
        )
        replacements = {}
        with mock.patch.object(runtime, 'call_gemini_sdk', return_value=[
            {'id': 'file:0:1', 'translation': '你好'},
            {'id': 'file:0:10', 'translation': '世界'},
        ]):
            successful = runtime.process_batch(
                batch, replacements, translation_validator=validator
            )
        self.assertEqual(successful, ['task:0:10'])
        self.assertEqual(validator.call_count, 2)

    def test_process_batch_with_retry_only_retries_missing_ids(self):
        batch = [
            {
                'id': 'file:0:1',
                'text': 'Hello',
                'line': 0,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:1',
            },
            {
                'id': 'file:0:10',
                'text': 'World',
                'line': 0,
                'start': 10,
                'end': 17,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:10',
            },
        ]
        seen_batches = []

        def fake_call(_prompt, items, **_kwargs):
            seen_batches.append([item['id'] for item in items])
            if len(seen_batches) == 1:
                payload = {
                    'translations': [
                        {'id': 'file:0:1', 'translation': '你好'},
                    ]
                }
            else:
                payload = {
                    'translations': [
                        {'id': 'file:0:10', 'translation': '世界'},
                    ]
                }
            return translation_core.validate_model_response(
                payload,
                expected_units=items,
            )

        replacements = {}
        diagnostics = runtime.new_sync_contract_diagnostics()
        failures = []
        with (
            mock.patch.object(runtime, 'call_gemini_sdk', side_effect=fake_call),
            mock.patch.object(runtime, 'get_random_delay', return_value=0),
            mock.patch.object(runtime.time, 'sleep'),
        ):
            successful = runtime.process_batch_with_retry(
                batch,
                replacements,
                contract_diagnostics=diagnostics,
                contract_failures=failures,
            )

        finalized = runtime.finalize_sync_contract_diagnostics(diagnostics)
        self.assertEqual(seen_batches, [['file:0:1', 'file:0:10'], ['file:0:10']])
        self.assertEqual(successful, ['task:0:1', 'task:0:10'])
        self.assertEqual(len(replacements[0]), 2)
        self.assertEqual(finalized['first_pass_valid'], 1)
        self.assertEqual(finalized['targeted_retry_requests'], 1)
        self.assertEqual(finalized['final_completeness'], 1.0)
        self.assertEqual(finalized['unresolved_ids'], [])
        self.assertEqual(failures, [])

    def test_process_batch_with_retry_normalizes_integer_ids(self):
        batch = [
            {
                'id': 101,
                'text': 'Hello',
                'line': 0,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:101',
            },
            {
                'id': 102,
                'text': 'World',
                'line': 0,
                'start': 10,
                'end': 17,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:102',
            },
        ]
        seen_batches = []

        def fake_call(_prompt, items, **_kwargs):
            seen_batches.append([item['id'] for item in items])
            returned = items if len(seen_batches) > 1 else items[:1]
            return translation_core.validate_model_response(
                {
                    'translations': [
                        {
                            'id': str(item['id']),
                            'translation': '译文',
                        }
                        for item in returned
                    ]
                },
                expected_units=items,
            )

        replacements = {}
        diagnostics = runtime.new_sync_contract_diagnostics()
        with (
            mock.patch.object(runtime, 'call_gemini_sdk', side_effect=fake_call),
            mock.patch.object(runtime, 'get_random_delay', return_value=0),
            mock.patch.object(runtime.time, 'sleep'),
        ):
            successful = runtime.process_batch_with_retry(
                batch,
                replacements,
                contract_diagnostics=diagnostics,
            )

        finalized = runtime.finalize_sync_contract_diagnostics(diagnostics)
        self.assertEqual(seen_batches, [[101, 102], [102]])
        self.assertEqual(successful, ['task:101', 'task:102'])
        self.assertEqual(len(replacements[0]), 2)
        self.assertEqual(finalized['first_pass_valid'], 1)
        self.assertEqual(finalized['final_valid'], 2)
        self.assertEqual(finalized['final_completeness'], 1.0)
        self.assertEqual(finalized['unresolved_ids'], [])

    def test_process_batch_with_retry_audits_unmatched_retry_ids(self):
        batch = [
            {
                'id': 'file:0:1',
                'text': 'Hello',
                'line': 0,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:1',
            },
        ]
        report = translation_core.ModelContractReport(
            mode=translation_core.MODE_TRANSLATION,
            envelope_key='translations',
            expected_ids=['file:0:1'],
            valid_ids=['file:0:1'],
            retry_ids=['unknown'],
            issues=[
                translation_core.ModelContractIssue(
                    translation_core.CONTRACT_UNKNOWN_ID,
                    item_id='unknown',
                )
            ],
        )
        diagnostics = runtime.new_sync_contract_diagnostics()
        with (
            mock.patch.object(
                runtime,
                'process_batch',
                return_value={
                    'progress_entries': ['task:0:1'],
                    'accepted_ids': ['file:0:1'],
                    'retry_ids': ['unknown'],
                    'contract': report,
                },
            ),
            mock.patch.object(runtime, 'get_random_delay', return_value=0),
            mock.patch.object(runtime.time, 'sleep'),
        ):
            successful = runtime.process_batch_with_retry(
                batch,
                {},
                contract_diagnostics=diagnostics,
            )

        finalized = runtime.finalize_sync_contract_diagnostics(diagnostics)
        self.assertEqual(successful, ['task:0:1'])
        self.assertEqual(finalized['final_completeness'], 1.0)
        self.assertEqual(
            finalized['terminal_reason_counts'],
            {translation_core.CONTRACT_UNKNOWN_ID: 1},
        )

    def test_process_batch_with_retry_splits_when_full_batch_makes_no_progress(self):
        batch = [
            {
                'id': 'file:0:1',
                'text': 'Hello',
                'line': 0,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:1',
            },
            {
                'id': 'file:1:1',
                'text': 'World',
                'line': 1,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:1:1',
            },
        ]
        seen_batches = []

        def fake_call(_prompt, items, **_kwargs):
            seen_batches.append([item['id'] for item in items])
            translations = []
            if len(items) == 1:
                translations = [{
                    'id': items[0]['id'],
                    'translation': '你好',
                }]
            return translation_core.validate_model_response(
                {'translations': translations},
                expected_units=items,
            )

        replacements = {}
        diagnostics = runtime.new_sync_contract_diagnostics()
        with (
            mock.patch.object(runtime, 'call_gemini_sdk', side_effect=fake_call),
            mock.patch.object(runtime, 'get_random_delay', return_value=0),
            mock.patch.object(runtime.time, 'sleep'),
        ):
            successful = runtime.process_batch_with_retry(
                batch,
                replacements,
                contract_diagnostics=diagnostics,
            )

        self.assertEqual(
            seen_batches,
            [['file:0:1', 'file:1:1'], ['file:0:1'], ['file:1:1']],
        )
        self.assertEqual(successful, ['task:0:1', 'task:1:1'])
        self.assertEqual(diagnostics['targeted_retry_requests'], 0)
        self.assertEqual(diagnostics['split_retry_requests'], 2)
        self.assertEqual(diagnostics['retry_lineage'], [{
            'kind': 'split',
            'depth': 1,
            'item_ids': ['file:0:1', 'file:1:1'],
            'child_item_ids': [['file:0:1'], ['file:1:1']],
            'reason_counts': {
                translation_core.CONTRACT_MISSING_EXPECTED_ID: 2,
            },
        }])

    def test_plan_backed_split_uses_deterministic_child_request_lineage(self):
        batch = [
            {
                'id': f'file:{index}:1',
                'text': text,
                'file_rel_path': 'script.rpy',
                'line': index,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': f'task:{index}:1',
            }
            for index, text in enumerate(('Hello', 'World'))
        ]
        context_window = translation_core.ContextWindow()
        plan_build = translation_plan.build_translation_plan(
            [{
                'file_rel_path': 'script.rpy',
                'file_path': 'script.rpy',
                'tasks': batch,
            }],
            source_identity={"engine": "renpy"},
            execution_strategy=translation_plan.STRATEGY_SYNC,
            preserve_terms=[],
            normalize_map={},
            non_translatable_exact=set(),
        )
        parent = plan_build.requests[0]
        original_plan = translation_plan.canonical_json(plan_build.plan.to_dict())
        seen_request_ids = []

        def fake_call(_prompt, items, **kwargs):
            seen_request_ids.append(kwargs['translation_request'].request_id)
            translations = []
            if len(items) == 1:
                translations = [{
                    'id': items[0]['id'],
                    'translation': '你好',
                }]
            return translation_core.validate_model_response(
                {'translations': translations},
                expected_units=items,
            )

        diagnostics = runtime.new_sync_contract_diagnostics()
        with (
            mock.patch.object(runtime, 'call_gemini_sdk', side_effect=fake_call),
            mock.patch.object(runtime, 'get_random_delay', return_value=0),
            mock.patch.object(runtime.time, 'sleep'),
        ):
            successful = runtime.process_batch_with_retry(
                batch,
                {},
                contract_diagnostics=diagnostics,
                translation_request=parent,
                request_context={
                    'context_window': context_window,
                    'context_policy': translation_plan.ContextPolicy(),
                    'preserve_terms': [],
                    'normalize_map': {},
                    'non_translatable_exact': set(),
                    'macro_setting': '',
                },
            )

        self.assertEqual(successful, ['task:0:1', 'task:1:1'])
        self.assertEqual(seen_request_ids, [
            parent.request_id,
            f'{parent.request_id}--L',
            f'{parent.request_id}--R',
        ])
        self.assertEqual(
            diagnostics['retry_lineage'][0]['child_request_ids'],
            [f'{parent.request_id}--L', f'{parent.request_id}--R'],
        )
        self.assertEqual(
            translation_plan.canonical_json(plan_build.plan.to_dict()),
            original_plan,
        )

    def test_authentication_failure_is_not_retried_or_split(self):
        batch = [
            {
                'id': f'file:{index}:1',
                'text': 'Hello',
                'line': index,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': f'task:{index}:1',
            }
            for index in range(2)
        ]
        error = RuntimeError('provider echoed secret-value')
        error.category = 'authentication'
        diagnostics = runtime.new_sync_contract_diagnostics()
        failures = []
        with (
            mock.patch.object(runtime, 'call_gemini_sdk', side_effect=error) as call,
            mock.patch.object(runtime, 'get_random_delay', return_value=0),
            mock.patch.object(runtime.time, 'sleep'),
            mock.patch.object(runtime, 'log_failure') as log_failure,
        ):
            successful = runtime.process_batch_with_retry(
                batch,
                {},
                contract_diagnostics=diagnostics,
                contract_failures=failures,
            )

        self.assertEqual(successful, [])
        self.assertEqual(call.call_count, 1)
        self.assertEqual(diagnostics['split_retry_requests'], 0)
        self.assertEqual(
            diagnostics['terminal_reason_counts'],
            {'authentication': 1},
        )
        self.assertTrue(all(item['reason_code'] == 'authentication' for item in failures))
        self.assertTrue(all('secret-value' not in item['message'] for item in failures))
        self.assertNotIn('secret-value', log_failure.call_args.args[1])

    def test_timeout_retries_are_bounded_and_do_not_split(self):
        batch = [
            {
                'id': f'file:{index}:1',
                'text': 'Hello',
                'line': index,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': f'task:{index}:1',
            }
            for index in range(2)
        ]
        error = TimeoutError('provider timeout details')
        diagnostics = runtime.new_sync_contract_diagnostics()
        with (
            mock.patch.object(runtime, 'call_gemini_sdk', side_effect=error) as call,
            mock.patch.object(runtime, 'get_random_delay', return_value=0),
            mock.patch.object(runtime.time, 'sleep'),
            mock.patch.object(runtime, 'log_failure'),
        ):
            successful = runtime.process_batch_with_retry(
                batch,
                {},
                contract_diagnostics=diagnostics,
            )

        self.assertEqual(successful, [])
        self.assertEqual(call.call_count, runtime.BATCH_RETRIES)
        self.assertEqual(diagnostics['split_retry_requests'], 0)

    def test_provider_error_splits_batch_to_rescue_healthy_rows(self):
        batch = [
            {
                'id': f'file:{index}:1',
                'text': 'Hello',
                'line': index,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': f'task:{index}:1',
            }
            for index in range(2)
        ]
        seen_batches = []

        def fake_call(_prompt, items, **_kwargs):
            seen_batches.append([item['id'] for item in items])
            if len(items) > 1:
                error = RuntimeError('provider content-policy detail')
                error.status_code = 400
                raise error
            return translation_core.validate_model_response(
                {'translations': [{
                    'id': items[0]['id'],
                    'translation': '你好',
                }]},
                expected_units=items,
            )

        diagnostics = runtime.new_sync_contract_diagnostics()
        failures = []
        with (
            mock.patch.object(runtime, 'call_gemini_sdk', side_effect=fake_call),
            mock.patch.object(runtime, 'get_random_delay', return_value=0),
            mock.patch.object(runtime.time, 'sleep'),
            mock.patch.object(runtime, 'log_failure'),
        ):
            successful = runtime.process_batch_with_retry(
                batch,
                {},
                contract_diagnostics=diagnostics,
                contract_failures=failures,
            )

        self.assertEqual(
            seen_batches,
            [['file:0:1', 'file:1:1'], ['file:0:1'], ['file:1:1']],
        )
        self.assertEqual(successful, ['task:0:1', 'task:1:1'])
        self.assertEqual(failures, [])
        self.assertEqual(diagnostics['split_retry_requests'], 2)
        self.assertEqual(diagnostics['terminal_reason_counts'], {})

    def test_provider_error_single_row_keeps_safe_manifest_and_log_detail(self):
        batch = [{
            'id': 'file:0:1',
            'text': 'Hello',
            'line': 0,
            'start': 1,
            'end': 8,
            'prefix': '',
            'quote': '"',
            'progress_entry': 'task:0:1',
        }]
        error = RuntimeError('provider echoed fixable-detail')
        error.status_code = 400
        diagnostics = runtime.new_sync_contract_diagnostics()
        failures = []
        with (
            mock.patch.object(runtime, 'call_gemini_sdk', side_effect=error) as call,
            mock.patch.object(runtime, 'get_random_delay', return_value=0),
            mock.patch.object(runtime.time, 'sleep'),
            mock.patch.object(runtime, 'log_failure') as log_failure,
        ):
            successful = runtime.process_batch_with_retry(
                batch,
                {},
                contract_diagnostics=diagnostics,
                contract_failures=failures,
            )

        self.assertEqual(successful, [])
        self.assertEqual(call.call_count, 1)
        self.assertEqual(diagnostics['split_retry_requests'], 0)
        self.assertEqual(
            diagnostics['terminal_reason_counts'],
            {'request_or_contract_failure': 1},
        )
        self.assertTrue(
            all(item['reason_code'] == 'request_or_contract_failure' for item in failures)
        )
        self.assertTrue(all('fixable-detail' not in item['message'] for item in failures))
        self.assertIn('provider request failed [provider_error]', log_failure.call_args.args[1])
        self.assertIn('fixable-detail', log_failure.call_args.args[1])

    def test_contract_completeness_excludes_adapter_rejected_items(self):
        batch = [
            {
                'id': 'file:0:1',
                'text': 'Hello',
                'line': 0,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:1',
            },
            {
                'id': 'file:0:10',
                'text': 'World',
                'line': 0,
                'start': 10,
                'end': 17,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:10',
            },
        ]

        def fake_call(_prompt, items, **_kwargs):
            return translation_core.validate_model_response(
                {
                    'translations': [
                        {'id': item['id'], 'translation': '译文'}
                        for item in items
                    ]
                },
                expected_units=items,
            )

        def validator(entry, _translated):
            return (
                entry['id'] == 'file:0:1',
                'adapter.validation.block',
            )

        replacements = {}
        diagnostics = runtime.new_sync_contract_diagnostics()
        failures = []
        with (
            mock.patch.object(runtime, 'call_gemini_sdk', side_effect=fake_call),
            mock.patch.object(runtime, 'get_random_delay', return_value=0),
            mock.patch.object(runtime.time, 'sleep'),
            mock.patch.object(runtime, 'log_failure'),
        ):
            successful = runtime.process_batch_with_retry(
                batch,
                replacements,
                translation_validator=validator,
                contract_diagnostics=diagnostics,
                contract_failures=failures,
            )

        finalized = runtime.finalize_sync_contract_diagnostics(diagnostics)
        self.assertEqual(successful, ['task:0:1'])
        self.assertEqual(finalized['first_pass_valid'], 1)
        self.assertEqual(finalized['final_valid'], 1)
        self.assertEqual(finalized['final_completeness'], 0.5)
        self.assertEqual(finalized['unresolved_ids'], ['file:0:10'])
        self.assertEqual(finalized['terminal_reason_counts'], {'validation_failed': 1})
        self.assertEqual([item['item_id'] for item in failures], ['file:0:10'])

    def test_process_batch_stores_normalized_text_for_sync_rag(self):
        old_normalize_map = runtime.NORMALIZE_TRANSLATION_MAP
        old_use_memory = runtime.USE_TRANSLATION_MEMORY
        batch = [
            {
                'id': 'file:0:1',
                'text': 'Hello',
                'line': 0,
                'start': 1,
                'end': 8,
                'prefix': '',
                'quote': '"',
                'progress_entry': 'task:0:1',
            },
        ]
        try:
            runtime.NORMALIZE_TRANSLATION_MAP = {'\u65e7\u79f0': '\u65b0\u79f0'}
            runtime.USE_TRANSLATION_MEMORY = True
            replacements = {}
            with mock.patch.object(runtime, 'call_gemini_sdk', return_value=[
                {'id': 'file:0:1', 'translation': '\u65e7\u79f0\u4f60\u597d'},
            ]):
                runtime.process_batch(batch, replacements)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'script.rpy'
                lines = ['x"Hello"\n']
                runtime.commit_replacements(str(path), lines, replacements)
                committed_text = path.read_text(encoding='utf-8')
        finally:
            runtime.NORMALIZE_TRANSLATION_MAP = old_normalize_map
            runtime.USE_TRANSLATION_MEMORY = old_use_memory

        self.assertEqual(batch[0]['translated_text'], '\u65b0\u79f0\u4f60\u597d')
        self.assertEqual(replacements[0][0], (1, 8, '\u65e7\u79f0\u4f60\u597d', '', '"'))
        self.assertEqual(committed_text, 'x"\u65b0\u79f0\u4f60\u597d"\n')

    def test_sync_prompt_preserves_legacy_wrapper(self):
        prompt = runtime.build_prompt(
            [{'id': 'file:0:1', 'text': 'Hello Alice'}],
        )

        self.assertIn("You are translating a Ren'Py visual novel", prompt)
        self.assertIn('1.1 Keep all person names in English; do not translate names.', prompt)
        self.assertIn('Input JSON:', prompt)
        self.assertNotIn('CONTEXT BEFORE:', prompt)

    def test_sync_prompt_injects_context_window_macro_and_glossary(self):
        prompt = runtime.build_prompt(
            [{'id': 'file:0:1', 'text': 'Open the Void Gate'}],
            context_window=translation_core.ContextWindow(
                before=['Eve: Are you ready?'],
                after=['Eve: Welcome back.'],
            ),
            macro_setting='Keep the heroine formal.',
            normalize_map={'Void Gate': '\u865a\u7a7a\u95e8'},
            non_translatable_terms=['Ebon'],
        )

        self.assertIn('CONTEXT BEFORE:', prompt)
        self.assertIn('- Eve: Are you ready?', prompt)
        self.assertIn('CONTEXT AFTER:', prompt)
        self.assertIn('- Eve: Welcome back.', prompt)
        self.assertIn('Setting:', prompt)
        self.assertIn('Keep the heroine formal.', prompt)
        self.assertIn('Existing glossary entries:', prompt)
        self.assertIn('- Existing mapping: Void Gate -> \u865a\u7a7a\u95e8', prompt)
        self.assertIn('- Non-translatable: Ebon', prompt)

    def test_sync_glossary_hits_reach_prompt_without_rag(self):
        old_rag = runtime.SYNC_RAG_ENABLED
        old_normalize = runtime.NORMALIZE_TRANSLATION_MAP
        old_preserve = runtime.PRESERVE_TERMS
        old_non_translatable = runtime.NON_TRANSLATABLE_EXACT
        old_use_memory = runtime.USE_TRANSLATION_MEMORY
        captured = {}
        try:
            runtime.SYNC_RAG_ENABLED = False
            runtime.NORMALIZE_TRANSLATION_MAP = {'Void Gate': '\u865a\u7a7a\u95e8'}
            runtime.PRESERVE_TERMS = ['Alice']
            runtime.NON_TRANSLATABLE_EXACT = {'Ebon'}
            runtime.USE_TRANSLATION_MEMORY = False

            def fake_sdk(prompt, items, **_kwargs):
                captured['prompt'] = prompt
                return translation_core.validate_model_response(
                    {
                        'translations': [
                            {'id': 'file:0:1', 'translation': '\u4f60\u597d'},
                        ]
                    },
                    expected_units=items,
                )

            with (
                mock.patch.object(runtime, 'call_gemini_sdk', side_effect=fake_sdk),
                mock.patch.object(
                    runtime,
                    'validate_translation',
                    return_value=(True, 'OK'),
                ),
            ):
                runtime.process_batch(
                    [
                        {
                            'id': 'file:0:1',
                            'text': 'Open the Void Gate, Alice. Ebon is near.',
                            'progress_entry': 'task:0:1',
                        }
                    ],
                    {},
                )
        finally:
            runtime.SYNC_RAG_ENABLED = old_rag
            runtime.NORMALIZE_TRANSLATION_MAP = old_normalize
            runtime.PRESERVE_TERMS = old_preserve
            runtime.NON_TRANSLATABLE_EXACT = old_non_translatable
            runtime.USE_TRANSLATION_MEMORY = old_use_memory

        prompt = captured.get('prompt') or ''
        self.assertIn('- Existing mapping: Void Gate -> \u865a\u7a7a\u95e8', prompt)
        self.assertIn('- Non-translatable: Ebon', prompt)
        self.assertIn('1. Preserve these terms exactly (do not translate): Alice', prompt)

    def test_sync_lexical_glossary_hits_ignore_rag_top_k_cap(self):
        old_rag = runtime.SYNC_RAG_ENABLED
        old_top_k = runtime.SYNC_RAG_TOP_K_TERMS
        old_normalize = runtime.NORMALIZE_TRANSLATION_MAP
        old_non_translatable = runtime.NON_TRANSLATABLE_EXACT
        old_use_memory = runtime.USE_TRANSLATION_MEMORY
        old_story_memory = runtime.SYNC_STORY_MEMORY_ENABLED
        captured = {}
        try:
            # A top_k of 1 must not evict lexical hits: every actual
            # normalize / non-translatable match still reaches the prompt.
            runtime.SYNC_RAG_ENABLED = True
            runtime.SYNC_RAG_TOP_K_TERMS = 1
            runtime.NORMALIZE_TRANSLATION_MAP = {
                'Void Gate': '\u865a\u7a7a\u95e8',
                'Aether Seal': '\u4e59\u592a\u5c01\u5370',
            }
            runtime.NON_TRANSLATABLE_EXACT = {'Ebon'}
            runtime.USE_TRANSLATION_MEMORY = False
            runtime.SYNC_STORY_MEMORY_ENABLED = False

            def fake_sdk(prompt, items, **_kwargs):
                captured['prompt'] = prompt
                return translation_core.validate_model_response(
                    {
                        'translations': [
                            {'id': 'file:0:1', 'translation': '\u4f60\u597d'},
                        ]
                    },
                    expected_units=items,
                )

            with (
                mock.patch.object(runtime, 'call_gemini_sdk', side_effect=fake_sdk),
                mock.patch.object(
                    runtime,
                    'retrieve_sync_history_hits',
                    return_value=([], {}),
                ),
                mock.patch.object(
                    runtime,
                    'validate_translation',
                    return_value=(True, 'OK'),
                ),
            ):
                runtime.process_batch(
                    [
                        {
                            'id': 'file:0:1',
                            'text': 'Open the Void Gate with the Aether Seal. Ebon is near.',
                            'progress_entry': 'task:0:1',
                        }
                    ],
                    {},
                )
        finally:
            runtime.SYNC_RAG_ENABLED = old_rag
            runtime.SYNC_RAG_TOP_K_TERMS = old_top_k
            runtime.NORMALIZE_TRANSLATION_MAP = old_normalize
            runtime.NON_TRANSLATABLE_EXACT = old_non_translatable
            runtime.USE_TRANSLATION_MEMORY = old_use_memory
            runtime.SYNC_STORY_MEMORY_ENABLED = old_story_memory

        prompt = captured.get('prompt') or ''
        self.assertIn('- Existing mapping: Void Gate -> \u865a\u7a7a\u95e8', prompt)
        self.assertIn('- Existing mapping: Aether Seal -> \u4e59\u592a\u5c01\u5370', prompt)
        self.assertIn('- Non-translatable: Ebon', prompt)

    def test_sync_locked_terms_top_k_prefix_follows_sorted_hit_order(self):
        old_rag = runtime.SYNC_RAG_ENABLED
        old_top_k = runtime.SYNC_RAG_TOP_K_TERMS
        old_normalize = runtime.NORMALIZE_TRANSLATION_MAP
        old_use_memory = runtime.USE_TRANSLATION_MEMORY
        old_story_memory = runtime.SYNC_STORY_MEMORY_ENABLED
        captured = {}
        try:
            # The RAG LOCKED TERMS list is a prefix of the lexical hits,
            # which the shared implementation (#346 D2) orders by sorted key.
            # With top_k smaller than the hit count the kept *set* is the
            # alphabetically-first hits — pin that so the ordering contract
            # stays explicit instead of silently drifting.
            runtime.SYNC_RAG_ENABLED = True
            runtime.SYNC_RAG_TOP_K_TERMS = 1
            runtime.NORMALIZE_TRANSLATION_MAP = {
                'setlist': '\u66f2\u76ee\u5355',
                'encore': '\u8fd4\u573a',
            }
            runtime.USE_TRANSLATION_MEMORY = True
            runtime.SYNC_STORY_MEMORY_ENABLED = False

            def fake_sdk(prompt, items, **_kwargs):
                captured['prompt'] = prompt
                return translation_core.validate_model_response(
                    {
                        'translations': [
                            {'id': 'file:0:1', 'translation': '\u4f60\u597d'},
                        ]
                    },
                    expected_units=items,
                )

            with (
                mock.patch.object(runtime, 'call_gemini_sdk', side_effect=fake_sdk),
                mock.patch.object(
                    runtime,
                    'retrieve_sync_history_hits',
                    return_value=([], {}),
                ),
                mock.patch.object(
                    runtime,
                    'validate_translation',
                    return_value=(True, 'OK'),
                ),
            ):
                runtime.process_batch(
                    [
                        {
                            'id': 'file:0:1',
                            'text': 'The setlist and the encore were both great.',
                            'progress_entry': 'task:0:1',
                        }
                    ],
                    {},
                )
        finally:
            runtime.SYNC_RAG_ENABLED = old_rag
            runtime.SYNC_RAG_TOP_K_TERMS = old_top_k
            runtime.NORMALIZE_TRANSLATION_MAP = old_normalize
            runtime.USE_TRANSLATION_MEMORY = old_use_memory
            runtime.SYNC_STORY_MEMORY_ENABLED = old_story_memory

        prompt = captured.get('prompt') or ''
        self.assertIn('LOCKED TERMS:', prompt)
        self.assertIn('- encore -> \u8fd4\u573a', prompt)
        self.assertNotIn('- setlist ->', prompt)
        # The always-injected lexical block still carries both hits.
        self.assertIn('- Existing mapping: setlist -> \u66f2\u76ee\u5355', prompt)
        self.assertIn('- Existing mapping: encore -> \u8fd4\u573a', prompt)

    def test_sync_process_batch_injects_loaded_macro_by_default(self):
        old_macro = runtime.SYNC_MACRO_SETTING
        old_use_memory = runtime.USE_TRANSLATION_MEMORY
        captured = {}
        try:
            runtime.SYNC_MACRO_SETTING = 'Keep the tone warm.'
            runtime.USE_TRANSLATION_MEMORY = False

            def fake_sdk(prompt, items, **_kwargs):
                captured['prompt'] = prompt
                return translation_core.validate_model_response(
                    {
                        'translations': [
                            {'id': 'file:0:1', 'translation': '\u4f60\u597d'},
                        ]
                    },
                    expected_units=items,
                )

            with (
                mock.patch.object(runtime, 'call_gemini_sdk', side_effect=fake_sdk),
                mock.patch.object(
                    runtime,
                    'validate_translation',
                    return_value=(True, 'OK'),
                ),
            ):
                runtime.process_batch(
                    [
                        {
                            'id': 'file:0:1',
                            'text': 'Hello',
                            'progress_entry': 'task:0:1',
                        }
                    ],
                    {},
                )
        finally:
            runtime.SYNC_MACRO_SETTING = old_macro
            runtime.USE_TRANSLATION_MEMORY = old_use_memory

        prompt = captured.get('prompt') or ''
        self.assertIn('Setting:', prompt)
        self.assertIn('Keep the tone warm.', prompt)

    def test_sync_apply_blocks_when_macro_changed_since_preview(self):
        old_macro = runtime.SYNC_MACRO_SETTING
        old_fingerprint = runtime.SYNC_MACRO_FINGERPRINT
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tl_dir = root / 'game' / 'tl' / 'schinese'
                tl_dir.mkdir(parents=True)
                source = '    "Hello 1"\n'
                (tl_dir / 'a.rpy').write_text(source, encoding='utf-8')
                manifest_path, _manifest = runtime.sync_translation_preview.create_sync_preview(
                    log_dir=root / 'logs',
                    project_root=root,
                    tl_dir=tl_dir,
                    files=[
                        {
                            'relative_path': 'a.rpy',
                            'source_text': source,
                            'source_sha256': hashlib.sha256(source.encode('utf-8')).hexdigest(),
                            'preview_text': '    "\u4f60\u597d 1"\n',
                            'progress_entries': ['id:1'],
                        }
                    ],
                    prompt_context={
                        'macro_setting_file': 'macro_setting.md',
                        'macro_fingerprint': 'preview-fingerprint',
                        'macro_applied': True,
                        'batches': 1,
                        'truncated_batches': 0,
                    },
                )
                runtime.SYNC_MACRO_SETTING = 'changed since preview'
                runtime.SYNC_MACRO_FINGERPRINT = 'changed-fingerprint'

                with (
                    mock.patch.object(runtime, 'load_config'),
                    mock.patch.object(runtime, 'load_translator_settings'),
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        runtime.apply_sync_translation_preview(manifest_path)
                self.assertIn('macro setting file changed', str(ctx.exception))
                self.assertEqual((tl_dir / 'a.rpy').read_text(encoding='utf-8'), source)
        finally:
            runtime.SYNC_MACRO_SETTING = old_macro
            runtime.SYNC_MACRO_FINGERPRINT = old_fingerprint

    def test_sync_apply_updates_rag_store_after_successful_file_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_dir = root / 'game' / 'tl' / 'schinese'
            tl_dir.mkdir(parents=True)
            target = tl_dir / 'a.rpy'
            source = '    "Hello 1"\n'
            translated = '    "你好 1"\n'
            target.write_text(source, encoding='utf-8')
            manifest_path, _manifest = (
                runtime.sync_translation_preview.create_sync_preview(
                    log_dir=root / 'logs',
                    project_root=root,
                    tl_dir=tl_dir,
                    files=[{
                        'relative_path': 'a.rpy',
                        'source_text': source,
                        'source_sha256': hashlib.sha256(
                            target.read_bytes()
                        ).hexdigest(),
                        'preview_text': translated,
                        'progress_entries': ['id:1'],
                    }],
                    prompt_context={
                        'macro_fingerprint': 'stable-macro',
                    },
                )
            )

            with (
                mock.patch.object(runtime, 'BASE_DIR', str(root)),
                mock.patch.object(runtime, 'TL_DIR', str(tl_dir)),
                mock.patch.object(
                    runtime,
                    'TRANSLATOR_CONFIG',
                    str(root / 'translator_config.json'),
                ),
                mock.patch.object(runtime, 'GLOSSARY_FILE', ''),
                mock.patch.object(
                    runtime,
                    'SYNC_MACRO_FINGERPRINT',
                    'stable-macro',
                ),
                mock.patch.object(runtime, 'load_config'),
                mock.patch.object(runtime, 'load_translator_settings'),
                mock.patch.object(runtime, 'update_progress') as update_progress,
                mock.patch.object(
                    runtime,
                    'maybe_update_sync_rag_store',
                ) as update_rag,
                mock.patch('sys.stdout', io.StringIO()),
            ):
                applied = runtime.apply_sync_translation_preview(manifest_path)

            self.assertEqual(target.read_text(encoding='utf-8'), translated)
            self.assertEqual(applied['state'], 'applied')
            update_progress.assert_called_once_with('a.rpy', ['id:1'])
            update_rag.assert_called_once_with(
                str(target), full_file=True, resume_only=False,
                expected_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            )

    def test_sync_apply_blocks_when_macro_added_after_preview(self):
        old_macro = runtime.SYNC_MACRO_SETTING
        old_fingerprint = runtime.SYNC_MACRO_FINGERPRINT
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tl_dir = root / 'game' / 'tl' / 'schinese'
                tl_dir.mkdir(parents=True)
                source = '    "Hello 1"\n'
                (tl_dir / 'a.rpy').write_text(source, encoding='utf-8')
                # Preview was generated while no macro file existed, so the
                # manifest records an empty fingerprint.
                manifest_path, _manifest = runtime.sync_translation_preview.create_sync_preview(
                    log_dir=root / 'logs',
                    project_root=root,
                    tl_dir=tl_dir,
                    files=[
                        {
                            'relative_path': 'a.rpy',
                            'source_text': source,
                            'source_sha256': hashlib.sha256(source.encode('utf-8')).hexdigest(),
                            'preview_text': '    "\u4f60\u597d 1"\n',
                            'progress_entries': ['id:1'],
                        }
                    ],
                    prompt_context={
                        'macro_setting_file': 'macro_setting.md',
                        'macro_fingerprint': '',
                        'macro_applied': False,
                        'batches': 1,
                        'truncated_batches': 0,
                    },
                )
                # A macro file appears before apply; the old preview must not
                # write back anymore (fingerprint differs: '' -> non-empty).
                runtime.SYNC_MACRO_SETTING = 'new macro text'
                runtime.SYNC_MACRO_FINGERPRINT = 'added-fingerprint'

                with (
                    mock.patch.object(runtime, 'load_config'),
                    mock.patch.object(runtime, 'load_translator_settings'),
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        runtime.apply_sync_translation_preview(manifest_path)
                self.assertIn('macro setting file changed', str(ctx.exception))
                self.assertEqual((tl_dir / 'a.rpy').read_text(encoding='utf-8'), source)
        finally:
            runtime.SYNC_MACRO_SETTING = old_macro
            runtime.SYNC_MACRO_FINGERPRINT = old_fingerprint

    def test_sync_local_context_respects_block_boundary_and_budget(self):
        tasks = [
            {'id': 'a1', 'text': 'One', 'block_name': 'scene1'},
            {'id': 'a2', 'text': 'Two', 'block_name': 'scene1'},
            {'id': 'a3', 'text': 'Three', 'block_name': 'scene1'},
            {'id': 'b1', 'text': 'Four', 'block_name': 'scene2'},
            {'id': 'b2', 'text': 'Five', 'block_name': 'scene2'},
            {'id': 'b3', 'text': 'Six', 'block_name': 'scene2'},
            {'id': 'b4', 'text': 'Seven', 'block_name': 'scene2'},
        ]
        # Batch is [b1]; scene1/scene2 are multi-item labels, so before is
        # empty rather than splicing across that label. After is
        # budget-truncated to 2 of the remaining scene2 items.
        window, stats = runtime.build_sync_local_context(
            tasks, 3, 4, before_limit=5, after_limit=2,
        )

        self.assertEqual([item['id'] for item in window.before], [])
        self.assertEqual([item['id'] for item in window.after], ['b2', 'b3'])
        self.assertEqual(stats['context_before_items'], 0)
        self.assertEqual(stats['context_after_items'], 2)
        self.assertTrue(stats['block_bounded_before'])
        self.assertTrue(stats['context_truncated'])
        self.assertEqual(stats['context_before_chars'], 0)

    def test_sync_local_context_without_block_metadata_uses_budget_only(self):
        tasks = [
            {'id': 'a1', 'text': 'One'},
            {'id': 'a2', 'text': 'Two'},
            {'id': 'a3', 'text': 'Three'},
            {'id': 'a4', 'text': 'Four'},
            {'id': 'a5', 'text': 'Five'},
        ]
        window, stats = runtime.build_sync_local_context(
            tasks, 2, 3, before_limit=2, after_limit=1,
        )

        self.assertEqual([item['id'] for item in window.before], ['a1', 'a2'])
        self.assertEqual([item['id'] for item in window.after], ['a4'])
        self.assertTrue(stats['context_truncated'])
        self.assertFalse(stats['block_bounded_before'])

    def test_sync_config_loads_context_and_macro_settings(self):
        snapshot = _snapshot_translator_runtime_state()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp)
                base = workspace / 'game'
                base.mkdir()
                macro_path = base / 'macro.md'
                macro_path.write_text('Keep the tone warm.\n', encoding='utf-8')
                config_path = workspace / 'translator_config.json'
                config_path.write_text(
                    json.dumps(
                        {
                            'game_root': str(base),
                            'sync': {
                                'context_before': 12,
                                'context_after': 4,
                                'macro_setting_file': 'macro.md',
                            },
                        }
                    ),
                    encoding='utf-8',
                )

                with (
                    mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                    mock.patch.object(runtime, 'ROOT_DIR', str(workspace / 'tool')),
                    mock.patch.object(runtime, 'TOOL_DIR', str(workspace / 'tool')),
                    mock.patch.dict(os.environ, {}, clear=True),
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    runtime.load_translator_settings()
                    self.assertEqual(runtime.SYNC_CONTEXT_BEFORE, 12)
                    self.assertEqual(runtime.SYNC_CONTEXT_AFTER, 4)
                    self.assertEqual(runtime.SYNC_MACRO_SETTING_FILE, 'macro.md')
                    self.assertEqual(runtime.SYNC_MACRO_SETTING, 'Keep the tone warm.')
                    self.assertEqual(
                        runtime.SYNC_MACRO_FINGERPRINT,
                        hashlib.sha256('Keep the tone warm.'.encode('utf-8')).hexdigest(),
                    )
        finally:
            _restore_translator_runtime_state(snapshot)

    def test_sync_config_ignores_macro_file_outside_project(self):
        snapshot = _snapshot_translator_runtime_state()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp)
                base = workspace / 'game'
                outside = workspace / 'outside'
                base.mkdir()
                outside.mkdir()
                (outside / 'macro.md').write_text('outside macro', encoding='utf-8')
                config_path = workspace / 'translator_config.json'
                config_path.write_text(
                    json.dumps(
                        {
                            'game_root': str(base),
                            'sync': {
                                'macro_setting_file': str(outside / 'macro.md'),
                            },
                        }
                    ),
                    encoding='utf-8',
                )

                with (
                    mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                    mock.patch.object(runtime, 'ROOT_DIR', str(workspace / 'tool')),
                    mock.patch.object(runtime, 'TOOL_DIR', str(workspace / 'tool')),
                    mock.patch.dict(os.environ, {}, clear=True),
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    runtime.load_translator_settings()
                    self.assertEqual(runtime.SYNC_MACRO_SETTING, '')
                    self.assertEqual(runtime.SYNC_MACRO_FINGERPRINT, '')
        finally:
            _restore_translator_runtime_state(snapshot)

    def test_mv_root_correction_keeps_package_macro_loadable(self):
        from engine_adapters.project_config import resolve_project_configuration

        snapshot = _snapshot_translator_runtime_state()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp).resolve()
                project = workspace / 'Game'
                content = project / 'work' / 'www'
                (content / 'data').mkdir(parents=True)
                (content / 'js').mkdir()
                (content / 'js/rpg_core.js').write_text('// Original inert MV marker.\n')
                (project / 'original').mkdir()
                config_path = workspace / 'translator_config.json'
                outside = workspace / 'outside.md'
                outside.write_text('Unrelated style.', encoding='utf-8')
                with (
                    mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                    mock.patch.object(runtime, 'ROOT_DIR', str(workspace / 'tool')),
                    mock.patch.object(runtime, 'TOOL_DIR', str(workspace / 'tool')),
                    mock.patch.dict(os.environ, {}, clear=True),
                    mock.patch('sys.stdout', io.StringIO()),
                ):
                    for selected in (project / 'work', project):
                        macro = selected / 'macro_setting.md'
                        macro.write_text('Keep the tone warm.\n', encoding='utf-8')
                        raw = {'game_root': str(selected),
                               'sync': {'macro_setting_file': 'macro_setting.md'}}
                        resolved = resolve_project_configuration(raw, config_path)
                        for config in (raw, resolved):
                            with self.subTest(selected=selected, saved=config is resolved):
                                config_path.write_text(json.dumps(config), encoding='utf-8')
                                runtime.load_translator_settings(persist_corrected_game_root=False)
                                self.assertEqual(Path(runtime.BASE_DIR), content)
                                self.assertEqual(runtime.SYNC_MACRO_SETTING, 'Keep the tone warm.')
                                self.assertEqual(runtime.SYNC_MACRO_FINGERPRINT,
                                    hashlib.sha256(b'Keep the tone warm.').hexdigest())
                        resolved['sync']['macro_setting_file'] = str(outside)
                        config_path.write_text(json.dumps(resolved), encoding='utf-8')
                        runtime.load_translator_settings(persist_corrected_game_root=False)
                        self.assertEqual(runtime.SYNC_MACRO_SETTING, '')
                        self.assertEqual(runtime.SYNC_MACRO_FINGERPRINT, '')
        finally:
            _restore_translator_runtime_state(snapshot)

    def test_sync_rag_prompt_includes_retrieved_memory_when_enabled(self):
        old_enabled = runtime.SYNC_RAG_ENABLED
        try:
            runtime.SYNC_RAG_ENABLED = True
            prompt = runtime.build_prompt(
                [{'id': 'file:0:1', 'text': 'Hello Alice'}],
                glossary_hits=[{'source': 'Alice', 'target': 'Alice'}],
                history_hits=[
                    {
                        'file_rel_path': 'script.rpy',
                        'line_start': 2,
                        'line_end': 2,
                        'translated_text': '\u4f60\u597d\uff0cAlice',
                        'quality_state': 'sync_applied',
                        'score': 0.91,
                    }
                ],
            )
        finally:
            runtime.SYNC_RAG_ENABLED = old_enabled

        self.assertIn('LOCKED TERMS', prompt)
        self.assertIn('RETRIEVED MEMORY', prompt)
        self.assertIn('\u4f60\u597d\uff0cAlice', prompt)

    def test_story_memory_prompt_blocks_are_optional(self):
        old_sync_rag_enabled = runtime.SYNC_RAG_ENABLED
        old_sync_story_enabled = runtime.SYNC_STORY_MEMORY_ENABLED
        old_batch_limit = batch_mod.STORY_MEMORY_MAX_CONTEXT_CHARS
        try:
            runtime.SYNC_RAG_ENABLED = False
            runtime.SYNC_STORY_MEMORY_ENABLED = False
            batch_prompt = batch_mod.build_user_prompt(
                [],
                [{'id': 'chapter1.rpy:0:1', 'text': 'Open the Void Gate'}],
                [],
            )
            sync_prompt = runtime.build_prompt(
                [{'id': 'chapter1.rpy:0:1', 'text': 'Open the Void Gate'}],
            )
            batch_empty_story_prompt = batch_mod.build_user_prompt(
                [],
                [{'id': 'chapter1.rpy:0:1', 'text': 'Open the Void Gate'}],
                [],
                story_hits={'characters': [], 'relations': [], 'terms': [], 'scenes': []},
            )
            sync_empty_story_prompt = runtime.build_prompt(
                [{'id': 'chapter1.rpy:0:1', 'text': 'Open the Void Gate'}],
                story_hits={'characters': [], 'relations': [], 'terms': [], 'scenes': []},
            )

            self.assertNotIn('STORY MEMORY', batch_prompt)
            self.assertNotIn('STORY MEMORY', sync_prompt)
            self.assertNotIn('STORY MEMORY', batch_empty_story_prompt)
            self.assertNotIn('STORY MEMORY', sync_empty_story_prompt)

            batch_mod.STORY_MEMORY_MAX_CONTEXT_CHARS = 120
            prompt_with_story = batch_mod.build_user_prompt(
                [],
                [{'id': 'chapter1.rpy:0:1', 'text': 'Open the Void Gate'}],
                [],
                story_hits={
                    'terms': [
                        {
                            'source': 'Void Gate',
                            'target': '\u865a\u7a7a\u95e8',
                            'note': '\u4e16\u754c\u89c2\u6838\u5fc3\u672f\u8bed',
                        },
                    ],
                },
            )
        finally:
            runtime.SYNC_RAG_ENABLED = old_sync_rag_enabled
            runtime.SYNC_STORY_MEMORY_ENABLED = old_sync_story_enabled
            batch_mod.STORY_MEMORY_MAX_CONTEXT_CHARS = old_batch_limit

        self.assertIn('STORY MEMORY', prompt_with_story)
        self.assertIn('Void Gate -> \u865a\u7a7a\u95e8', prompt_with_story)

        term_only_block = story_memory.format_story_hits_block(
            {'terms': [{'source': 'Aether', 'target': '', 'note': 'Proper noun'}]},
            200,
        )
        self.assertIn('Term: Aether', term_only_block)
        self.assertNotIn('Keep unchanged', term_only_block)

    def test_sync_and_batch_reference_blocks_share_context_formatter(self):
        story_hits = {
            'terms': [
                {
                    'source': 'Void Gate',
                    'target': '\u865a\u7a7a\u95e8',
                    'note': '\u4e16\u754c\u89c2\u6838\u5fc3\u672f\u8bed',
                },
            ],
        }
        glossary_hits = [{'source': 'Alice', 'target': 'Alice'}]
        history_hits = [
            {
                'file_rel_path': 'script.rpy',
                'line_start': 2,
                'line_end': 2,
                'source_text': 'Open the Void Gate',
                'translated_text': '\u6253\u5f00\u865a\u7a7a\u95e8',
                'quality_state': 'sync_applied',
                'score': 0.91,
            }
        ]

        shared_block = prompt_context.build_reference_blocks(
            glossary_hits=glossary_hits,
            history_hits=history_hits,
            story_hits=story_hits,
            history_char_limit=120,
            story_char_limit=160,
        )
        batch_prompt = batch_mod.build_user_prompt(
            [],
            [{'id': 'chapter1.rpy:0:1', 'text': 'Open the Void Gate'}],
            [],
            glossary_hits=glossary_hits,
            history_hits=history_hits,
            story_hits=story_hits,
        )

        old_sync_rag_enabled = runtime.SYNC_RAG_ENABLED
        try:
            runtime.SYNC_RAG_ENABLED = True
            sync_prompt = runtime.build_prompt(
                [{'id': 'chapter1.rpy:0:1', 'text': 'Open the Void Gate'}],
                glossary_hits=glossary_hits,
                history_hits=history_hits,
                story_hits=story_hits,
            )
        finally:
            runtime.SYNC_RAG_ENABLED = old_sync_rag_enabled

        for marker in ('LOCKED TERMS', 'RETRIEVED MEMORY', 'STORY MEMORY'):
            self.assertIn(marker, shared_block)
            self.assertIn(marker, batch_prompt)
            self.assertIn(marker, sync_prompt)
        self.assertIn('- Keep unchanged: Alice', shared_block)
        self.assertIn('Void Gate -> \u865a\u7a7a\u95e8', batch_prompt)
        self.assertIn('\u6253\u5f00\u865a\u7a7a\u95e8', sync_prompt)

    def test_story_memory_hit_count_ignores_empty_categories(self):
        self.assertFalse(story_memory.has_story_hits({}))
        self.assertFalse(
            story_memory.has_story_hits(
                {'characters': [], 'relations': [], 'terms': [], 'scenes': []}
            )
        )
        self.assertTrue(story_memory.has_story_hits({'terms': [{'source': 'Void Gate'}]}))

    def test_story_memory_hit_counts_reports_categories(self):
        counts = story_memory.story_hit_counts(
            {
                'characters': [{'id': 'eileen'}],
                'relations': [{'left': 'eileen', 'right': 'noah'}],
                'terms': [{'source': 'Void Gate'}, {'source': 'Aether'}],
                'scenes': [{'file_rel_path': 'chapter1.rpy'}],
            }
        )

        self.assertEqual(
            counts,
            {
                'characters': 1,
                'relations': 1,
                'terms': 2,
                'scenes': 1,
            },
        )
        self.assertEqual(
            story_memory.story_hit_counts(None),
            {
                'characters': 0,
                'relations': 0,
                'terms': 0,
                'scenes': 0,
            },
        )

    def test_story_memory_normalize_has_fast_path_for_normalized_graphs(self):
        normalized = story_memory.normalize_story_graph({'terms': {'Void Gate': '\u865a\u7a7a\u95e8'}})

        self.assertIs(story_memory.normalize_story_graph(normalized), normalized)
        self.assertIn('Void Gate', normalized['terms'][0]['source'])
        self.assertNotIn('_story_memory_normalized', json.dumps(normalized))

    def test_story_graph_example_passes_lightweight_validation(self):
        repo_root = Path(__file__).resolve().parents[2]
        schema_path = repo_root / 'docs' / 'story_graph.schema.json'
        example_path = repo_root / 'docs' / 'story_graph.example.json'

        schema = json.loads(schema_path.read_text(encoding='utf-8'))
        raw_graph = json.loads(example_path.read_text(encoding='utf-8'))

        self.assertEqual(
            schema['properties']['schema_version']['const'],
            story_memory.STORY_GRAPH_SCHEMA_VERSION,
        )
        self.assertEqual(story_memory.validate_story_graph(raw_graph), [])

        hits = story_memory.retrieve_story_hits(
            raw_graph,
            'chapter1.rpy',
            [
                {
                    'id': 'chapter1.rpy:129:0',
                    'text': 'Noah opens the Void Gate.',
                    'line': 129,
                    'speaker_id': 'e',
                },
            ],
        )

        self.assertTrue(story_memory.has_story_hits(hits))
        self.assertEqual({item['id'] for item in hits['characters']}, {'eileen', 'noah'})
        self.assertEqual(hits['relations'][0]['type'], 'close_friend')
        self.assertEqual(hits['terms'][0]['source'], 'Void Gate')
        self.assertEqual(hits['scenes'][0]['file_rel_path'], 'chapter1.rpy')

    def test_validate_story_graph_reports_non_fatal_schema_warnings(self):
        warnings = story_memory.validate_story_graph(
            {
                'schema_version': 2,
                'characters': [
                    'bad-character',
                    {'id': '', 'speaker_ids': {'bad': 'shape'}},
                    {'id': 'eileen', 'aliases': [{}]},
                    {'id': 'numeric-alias', 'speaker_ids': 1, 'aliases': ['ok', 2]},
                ],
                'relations': [
                    {'left': 'eileen', 'confidence': 'very'},
                    {'left': 'eileen', 'right': 'noah', 'confidence': 'nan'},
                    {'left': {'bad': 'shape'}, 'right': ['bad']},
                    'bad-relation',
                ],
                'terms': [
                    {'note': 'missing source'},
                    {'source': {'bad': 'shape'}},
                    {'target': {'bad': 'shape'}},
                    42,
                ],
                'scenes': [
                    {'line_start': 'ten', 'characters': {'bad': 'shape'}},
                    {'file_rel_path': {'bad': 'shape'}, 'summary': 'invalid path'},
                    {'file_rel_path': 'chapter1.rpy', 'line_start': 0, 'line_end': -1},
                ],
            }
        )

        self.assertTrue(any('schema_version' in warning for warning in warnings))
        self.assertTrue(any('characters[0]' in warning for warning in warnings))
        self.assertTrue(any('characters[1] is missing a usable id' in warning for warning in warnings))
        self.assertTrue(any('characters[3].speaker_ids' in warning for warning in warnings))
        self.assertTrue(any('characters[3].aliases[1]' in warning for warning in warnings))
        self.assertTrue(any('relations[0].right' in warning for warning in warnings))
        self.assertTrue(any('relations[1].confidence' in warning for warning in warnings))
        self.assertTrue(any('relations[2].left' in warning for warning in warnings))
        self.assertTrue(any('relations[2].right' in warning for warning in warnings))
        self.assertTrue(any('terms[0]' in warning for warning in warnings))
        self.assertTrue(any('terms[1].source' in warning for warning in warnings))
        self.assertTrue(any('terms[2].target' in warning for warning in warnings))
        self.assertTrue(any('scenes[0].line_start' in warning for warning in warnings))
        self.assertTrue(any('scenes[0].file_rel_path' in warning for warning in warnings))
        self.assertTrue(any('scenes[1].file_rel_path' in warning for warning in warnings))
        self.assertTrue(any('scenes[2].line_start should be >= 1' in warning for warning in warnings))
        self.assertTrue(any('scenes[2].line_end should be >= 1' in warning for warning in warnings))

    def test_validate_story_graph_accepts_legacy_term_shapes(self):
        self.assertEqual(
            story_memory.validate_story_graph(
                {
                    'schema_version': story_memory.STORY_GRAPH_SCHEMA_VERSION,
                    'terms': {
                        'Void Gate': '\u865a\u7a7a\u95e8',
                    },
                }
            ),
            [],
        )
        self.assertEqual(
            story_memory.validate_story_graph(
                {
                    'schema_version': story_memory.STORY_GRAPH_SCHEMA_VERSION,
                    'terms': [
                        {'term': 'Aether'},
                        {'translation': '\u4ee5\u592a\u95e8'},
                    ],
                }
            ),
            [],
        )

    def test_validate_story_graph_warns_when_schema_version_missing(self):
        warnings = story_memory.validate_story_graph({'terms': {'Void Gate': '\u865a\u7a7a\u95e8'}})

        self.assertTrue(any('schema_version is required' in warning for warning in warnings))

    def test_story_memory_rel_path_preserves_parent_segments(self):
        self.assertEqual(story_memory._normalize_rel_path('./chapter1.rpy'), 'chapter1.rpy')
        self.assertEqual(story_memory._normalize_rel_path('../chapter1.rpy'), '../chapter1.rpy')

    def test_story_memory_uses_speaker_id_case_insensitively(self):
        graph = {
            'characters': {
                'eileen': {
                    'speaker_ids': ['e'],
                    'zh_name': '\u827e\u7433',
                    'style': '\u8bed\u6c14\u8f7b\u5feb',
                },
                'noah': {
                    'speaker_ids': ['n'],
                    'zh_name': '\u8bfa\u4e9a',
                },
            },
            'relations': [
                {
                    'left': 'eileen',
                    'right': 'noah',
                    'type': 'close_friend',
                    'confidence': 0.85,
                },
            ],
        }
        hits = story_memory.retrieve_story_hits(
            graph,
            'chapter1.rpy',
            [{'id': 'chapter1.rpy:10:4', 'text': 'We should go.', 'speaker_id': 'E'}],
        )

        self.assertEqual([item['id'] for item in hits['characters']], ['eileen'])
        self.assertEqual(hits['relations'], [])

    def test_load_story_graph_warns_on_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph_file = Path(tmp) / 'story_graph.json'
            graph_file.write_text('{bad json', encoding='utf-8')
            with mock.patch('builtins.print') as print_mock:
                graph = story_memory.load_story_graph(str(graph_file))

        self.assertEqual(graph, {'characters': {}, 'relations': [], 'terms': [], 'scenes': []})
        self.assertTrue(print_mock.called)
        self.assertIn('Failed to load story graph', print_mock.call_args[0][0])

    def test_load_story_graph_warns_on_schema_issues_but_keeps_valid_entries(self):
        graph = {
            'characters': {
                'eileen': {
                    'speaker_ids': 'e',
                    'zh_name': '\u827e\u7433',
                },
            },
            'relations': [
                {'left': 'eileen'},
            ],
            'terms': [
                {'source': 'Void Gate', 'target': '\u865a\u7a7a\u95e8'},
            ],
            'scenes': [
                {'file_rel_path': 'chapter1.rpy', 'line_start': 'bad'},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            graph_file = Path(tmp) / 'story_graph.json'
            graph_file.write_text(json.dumps(graph), encoding='utf-8')
            with mock.patch('builtins.print') as print_mock:
                loaded = story_memory.load_story_graph(str(graph_file))

        self.assertIn('eileen', loaded['characters'])
        self.assertEqual(loaded['characters']['eileen']['speaker_ids'], ['e'])
        self.assertEqual(loaded['terms'][0]['source'], 'Void Gate')
        self.assertTrue(print_mock.called)
        printed = '\n'.join(call.args[0] for call in print_mock.call_args_list)
        self.assertIn('Story graph', printed)
        self.assertIn('schema_version is required', printed)
        self.assertIn('relations[0].right', printed)
        self.assertIn('scenes[0].line_start', printed)

    def test_story_memory_graph_path_prefers_root_logs(self):
        old_values = {
            'root': runtime.ROOT_DIR,
            'base': runtime.BASE_DIR,
            'tool': runtime.TOOL_DIR,
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                root_dir = tmp_path / 'repo'
                base_dir = tmp_path / 'game'
                tool_dir = tmp_path / 'tool'
                root_graph = root_dir / 'logs' / 'story_memory' / 'story_graph.json'
                base_graph = base_dir / 'logs' / 'story_memory' / 'story_graph.json'
                root_graph.parent.mkdir(parents=True)
                base_graph.parent.mkdir(parents=True)
                tool_dir.mkdir()
                root_graph.write_text('{}', encoding='utf-8')
                base_graph.write_text('{}', encoding='utf-8')
                runtime.ROOT_DIR = str(root_dir)
                runtime.BASE_DIR = str(base_dir)
                runtime.TOOL_DIR = str(tool_dir)

                resolved = runtime.resolve_story_memory_graph_path(
                    'logs/story_memory/story_graph.json'
                )
        finally:
            runtime.ROOT_DIR = old_values['root']
            runtime.BASE_DIR = old_values['base']
            runtime.TOOL_DIR = old_values['tool']

        self.assertEqual(Path(resolved), root_graph)

    def test_sync_story_memory_uses_local_graph_when_enabled(self):
        old_values = {
            'enabled': runtime.SYNC_STORY_MEMORY_ENABLED,
            'graph_file': runtime.SYNC_STORY_MEMORY_GRAPH_FILE,
            'max_context_chars': runtime.SYNC_STORY_MEMORY_MAX_CONTEXT_CHARS,
            'top_k_relations': runtime.SYNC_STORY_MEMORY_TOP_K_RELATIONS,
            'top_k_terms': runtime.SYNC_STORY_MEMORY_TOP_K_TERMS,
            'include_scene_summary': runtime.SYNC_STORY_MEMORY_INCLUDE_SCENE_SUMMARY,
            'graph': runtime._SYNC_STORY_GRAPH,
            'graph_path': runtime._SYNC_STORY_GRAPH_PATH,
        }
        graph = {
            'characters': {
                'eileen': {
                    'zh_name': '\u827e\u7433',
                    'speaker_ids': ['eileen', 'eileen_side'],
                    'style': '\u8bed\u6c14\u8f7b\u5feb',
                },
                'noah': {
                    'zh_name': '\u8bfa\u4e9a',
                    'speaker_ids': ['noah'],
                },
            },
            'relations': [
                {
                    'left': 'eileen',
                    'right': 'noah',
                    'type': 'close_friend',
                    'note': '\u4e24\u4eba\u5173\u7cfb\u4eb2\u8fd1',
                    'confidence': 0.85,
                },
            ],
            'terms': [
                {
                    'source': 'Void Gate',
                    'target': '\u865a\u7a7a\u95e8',
                    'note': '\u5fc5\u987b\u7edf\u4e00',
                },
            ],
            'scenes': [
                {
                    'file_rel_path': 'chapter1.rpy',
                    'line_start': 120,
                    'line_end': 220,
                    'summary': '\u827e\u7433\u548c\u8bfa\u4e9a\u5728\u5929\u53f0\u8c08\u8bdd',
                    'characters': ['eileen', 'noah'],
                },
            ],
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                graph_file = Path(tmp) / 'story_graph.json'
                graph_file.write_text(json.dumps(graph), encoding='utf-8')
                runtime.SYNC_STORY_MEMORY_ENABLED = True
                runtime.SYNC_STORY_MEMORY_GRAPH_FILE = str(graph_file)
                runtime.SYNC_STORY_MEMORY_MAX_CONTEXT_CHARS = 500
                runtime.SYNC_STORY_MEMORY_TOP_K_RELATIONS = 4
                runtime.SYNC_STORY_MEMORY_TOP_K_TERMS = 8
                runtime.SYNC_STORY_MEMORY_INCLUDE_SCENE_SUMMARY = True
                runtime._SYNC_STORY_GRAPH = None
                runtime._SYNC_STORY_GRAPH_PATH = ''

                items = [
                    {
                        'id': 'chapter1.rpy:129:0',
                        'text': 'Noah opens the Void Gate.',
                        'line': 129,
                        'file_rel_path': 'chapter1.rpy',
                    },
                ]
                hits = runtime.retrieve_sync_story_hits(items)
                prompt = runtime.build_prompt(items, story_hits=hits)
        finally:
            runtime.SYNC_STORY_MEMORY_ENABLED = old_values['enabled']
            runtime.SYNC_STORY_MEMORY_GRAPH_FILE = old_values['graph_file']
            runtime.SYNC_STORY_MEMORY_MAX_CONTEXT_CHARS = old_values['max_context_chars']
            runtime.SYNC_STORY_MEMORY_TOP_K_RELATIONS = old_values['top_k_relations']
            runtime.SYNC_STORY_MEMORY_TOP_K_TERMS = old_values['top_k_terms']
            runtime.SYNC_STORY_MEMORY_INCLUDE_SCENE_SUMMARY = old_values['include_scene_summary']
            runtime._SYNC_STORY_GRAPH = old_values['graph']
            runtime._SYNC_STORY_GRAPH_PATH = old_values['graph_path']

        self.assertIn('STORY MEMORY', prompt)
        self.assertIn('Void Gate -> \u865a\u7a7a\u95e8', prompt)
        self.assertIn('eileen -> noah', prompt)
        self.assertLessEqual(len(story_memory.format_story_hits_block(hits, 80)), 80)

    def test_collect_translation_entries_does_not_skip_after_unmatched_source_markers(self):
        entries = runtime.collect_translation_entries_from_lines([
            'old "Dangling source"\n',
            '    # e "Real source"\n',
            '    e "\u771f\u5b9e\u8bd1\u6587"\n',
            '# "Comment source"\n',
            'old "Second source"\n',
            'new "\u7b2c\u4e8c\u6761"\n',
        ])

        self.assertEqual(
            [(entry['source'], entry['translation']) for entry in entries],
            [
                ('Real source', '\u771f\u5b9e\u8bd1\u6587'),
                ('Second source', '\u7b2c\u4e8c\u6761'),
            ],
        )

    def test_collect_translation_entries_decodes_source_literals(self):
        entries = runtime.collect_translation_entries_from_lines([
            'old "\\n"\n',
            'new "\\n"\n',
            '    # e "Say \\"hi\\""\n',
            '    e "Say \\"hi\\""\n',
        ])

        self.assertEqual(
            [(entry['source'], entry['translation']) for entry in entries],
            [('\n', '\n'), ('Say "hi"', 'Say "hi"')],
        )
        self.assertFalse(any(runtime.should_index_sync_rag_entry(entry) for entry in entries))

    def test_sync_rag_hash_key_uses_full_digest(self):
        self.assertEqual(runtime.sync_rag_hash_key('memory'), runtime.hash_text('memory'))
        self.assertEqual(len(runtime.sync_rag_hash_key('memory')), 40)

    def test_sync_rag_refresh_resumes_only_missing_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'script.rpy'
            target.write_text(
                ''.join(f'old "source {index}"\nnew "translation {index}"\n' for index in range(17)),
                encoding='utf-8',
            )
            store_dir = Path(tmp) / 'rag'
            with mock.patch.multiple(
                runtime, BASE_DIR=tmp, TL_DIR=tmp, SYNC_RAG_ENABLED=True,
                SYNC_RAG_UPDATE_ON_SUCCESS=True, SYNC_RAG_STORE_DIR=str(store_dir),
                SYNC_RAG_OUTPUT_DIMENSIONALITY=3, SYNC_RAG_SEGMENT_LINES=1,
                _SYNC_RAG_STORE=None, MODEL_ROUTING_CONFIG=None,
            ):
                with mock.patch.object(runtime, 'embed_texts', side_effect=[
                    [[1.0, 0.0, 0.0]] * 16, OSError('fixture interruption'),
                ]) as first:
                    interrupted = runtime.sync_rag_store_for_file(str(target))
                self.assertIn('fixture interruption', interrupted['error'])
                self.assertEqual([len(call.args[0]) for call in first.call_args_list], [16, 1])
                self.assertEqual(runtime.JsonRagStore(store_dir).count_history(), 0)

                runtime._SYNC_RAG_STORE = None
                with mock.patch.object(runtime, 'embed_texts', side_effect=lambda texts, *args, **kwargs: [
                    [0.0, 1.0, 0.0] for _ in texts
                ]) as resumed:
                    result = runtime.sync_rag_store_for_file(str(target))

                self.assertEqual([len(call.args[0]) for call in resumed.call_args_list], [1])
                self.assertEqual(result['upserted'], 17)
                published = runtime.JsonRagStore(store_dir)
                self.assertEqual(published.count_history(), 17)
                self.assertEqual(len(published.search_history([1.0, 0.0, 0.0], top_k=0)), 16)

    def test_sync_apply_recovers_rag_checkpoint_without_rewriting_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.rpy'
            source = ''.join(f'old "source {index}"\nnew "source {index}"\n' for index in range(17))
            translated = ''.join(f'old "source {index}"\nnew "translation {index}"\n' for index in range(17))
            target.write_text(source, encoding='utf-8')
            binding = {
                'check_fingerprint': 'fixture',
                'writeback_gate': {'decision': 'allow'},
            }
            for name in ('run_manifest', 'results', 'targets', 'check_manifest'):
                artifact = root / f'{name}.json'
                artifact.write_text(json.dumps({'last_check_summary': {
                    'check_fingerprint': binding['check_fingerprint'],
                    'writeback_gate': binding['writeback_gate'],
                }}) if name == 'check_manifest' else '{}', encoding='utf-8')
                binding[name] = {
                    'path': str(artifact),
                    'sha256': hashlib.sha256(artifact.read_bytes()).hexdigest(),
                }
            manifest_path, _ = runtime.sync_translation_preview.create_sync_preview(
                log_dir=root / 'logs', project_root=root, tl_dir=root,
                durable_check_binding=binding,
                files=[{
                    'relative_path': target.name,
                    'source_text': source,
                    'source_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                    'preview_text': translated,
                    'progress_entries': ['fixture'],
                }],
            )
            store_dir = root / 'rag'
            with (
                mock.patch.multiple(
                    runtime, BASE_DIR=tmp, TL_DIR=tmp, SYNC_RAG_ENABLED=True,
                    SYNC_RAG_UPDATE_ON_SUCCESS=True, SYNC_RAG_STORE_DIR=str(store_dir),
                    SYNC_RAG_OUTPUT_DIMENSIONALITY=3, SYNC_RAG_SEGMENT_LINES=1,
                    _SYNC_RAG_STORE=None, MODEL_ROUTING_CONFIG=None, GLOSSARY_FILE='',
                    SYNC_MACRO_FINGERPRINT='',
                ),
                mock.patch.object(runtime, 'load_config'),
                mock.patch.object(runtime, 'load_translator_settings'),
                mock.patch.object(runtime, 'current_project_engine', return_value='renpy'),
                mock.patch.object(runtime, 'update_progress') as progress,
            ):
                with mock.patch.object(runtime, 'embed_texts', side_effect=[
                    [[1.0, 0.0, 0.0]] * 16, OSError('fixture interruption'),
                ]):
                    first = runtime.apply_sync_translation_preview(manifest_path, allow_durable=True)
                self.assertEqual(first['last_apply_result'], 'applied')
                self.assertEqual(first['_sync_rag_recovery']['pending_files'], 1)
                self.assertEqual(target.read_text(encoding='utf-8'), translated)
                self.assertEqual(runtime.JsonRagStore(store_dir).count_history(), 0)

                with (
                    mock.patch.object(runtime, 'embed_texts', return_value=[[0.0, 1.0, 0.0]]) as embed,
                    mock.patch.object(runtime.sync_translation_preview, 'atomic_write_many_lines') as write,
                ):
                    second = runtime.apply_sync_translation_preview(manifest_path, allow_durable=True)
                    third = runtime.apply_sync_translation_preview(manifest_path, allow_durable=True)
                self.assertEqual(second['last_apply_result'], 'already_applied')
                self.assertEqual(second['_sync_rag_recovery'], {
                    'pending_files': 0, 'resumed_embeddings': 16,
                })
                self.assertEqual(third['last_apply_result'], 'already_applied')
                self.assertNotIn('_sync_rag_recovery', third)
                embed.assert_called_once()
                self.assertEqual(len(embed.call_args.args[0]), 1)
                write.assert_not_called()
                progress.assert_called_once_with(target.name, ['fixture'])
                self.assertEqual(runtime.JsonRagStore(store_dir).count_history(), 17)

    def test_sync_rag_checkpoint_reuses_only_unchanged_material(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'script.rpy'
            original = ''.join(
                f'old "source {index}"\nnew "translation {index}"\n' for index in range(17)
            )
            target.write_text(original, encoding='utf-8')
            store_dir = Path(tmp) / 'rag'
            with mock.patch.multiple(
                runtime, BASE_DIR=tmp, TL_DIR=tmp, SYNC_RAG_ENABLED=True,
                SYNC_RAG_UPDATE_ON_SUCCESS=True, SYNC_RAG_STORE_DIR=str(store_dir),
                SYNC_RAG_OUTPUT_DIMENSIONALITY=3, SYNC_RAG_SEGMENT_LINES=1,
                _SYNC_RAG_STORE=None, MODEL_ROUTING_CONFIG=None,
            ):
                with mock.patch.object(runtime, 'embed_texts', side_effect=[
                    [[1.0, 0.0, 0.0]] * 16, [],
                ]):
                    invalid = runtime.sync_rag_store_for_file(str(target))
                self.assertIn('count mismatch', invalid['error'])
                self.assertEqual(runtime.JsonRagStore(store_dir).count_history(), 0)
                target.write_text(original.replace('translation 0', 'updated translation'), encoding='utf-8')

                with mock.patch.object(runtime, 'embed_texts', return_value=[[0.0, 1.0, 0.0]] * 2) as embed:
                    recovered = runtime.sync_rag_store_for_file(str(target))
                self.assertEqual(recovered['resumed_embeddings'], 15)
                self.assertEqual(recovered['upserted'], 17)
                embed.assert_called_once()
                self.assertEqual(embed.call_args.args[0], [
                    'Source:\nsource 0\n\nTranslation:\nupdated translation',
                    'Source:\nsource 16\n\nTranslation:\ntranslation 16',
                ])

    def test_sync_rag_checkpoint_survives_history_write_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'script.rpy'
            target.write_text('old "source"\nnew "translation"\n', encoding='utf-8')
            store_dir = Path(tmp) / 'rag'
            with (
                mock.patch.multiple(
                    runtime, BASE_DIR=tmp, TL_DIR=tmp, SYNC_RAG_ENABLED=True,
                    SYNC_RAG_UPDATE_ON_SUCCESS=True, SYNC_RAG_STORE_DIR=str(store_dir),
                    SYNC_RAG_OUTPUT_DIMENSIONALITY=3, _SYNC_RAG_STORE=None,
                    MODEL_ROUTING_CONFIG=None,
                ),
                mock.patch.object(runtime, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]) as embed,
            ):
                with mock.patch.object(runtime.JsonRagStore, '_write_history', side_effect=OSError('fixture I/O')):
                    failed = runtime.sync_rag_store_for_file(str(target))
                self.assertTrue(failed['checkpoint_pending'])
                self.assertEqual(failed['history_records_after'], 0)
                self.assertEqual(runtime._SYNC_RAG_STORE.count_history(), 0)

                published = runtime.sync_rag_store_for_file(str(target), resume_only=True)
                self.assertFalse(published['checkpoint_pending'])
                self.assertEqual(published['resumed_embeddings'], 1)
                self.assertEqual(published['upserted'], 1)
                embed.assert_called_once()

    def test_sync_rag_retrieval_can_open_published_history_while_writer_holds_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.rpy'
            target.write_text('old "source"\nnew "translation"\n', encoding='utf-8')
            with (
                mock.patch.multiple(
                    runtime, BASE_DIR=tmp, TL_DIR=tmp, SYNC_RAG_ENABLED=True,
                    SYNC_RAG_UPDATE_ON_SUCCESS=True, SYNC_RAG_STORE_DIR=str(root / 'rag'),
                    SYNC_RAG_OUTPUT_DIMENSIONALITY=3, _SYNC_RAG_STORE=None,
                    MODEL_ROUTING_CONFIG=None,
                ),
                mock.patch.object(runtime, 'current_project_engine', return_value='renpy'),
                mock.patch.object(runtime, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]),
            ):
                self.assertEqual(runtime.sync_rag_store_for_file(str(target))['upserted'], 1)
                writer = runtime._SYNC_RAG_STORE
                runtime._SYNC_RAG_STORE = None
                with writer.write_session('history_refresh_fixture'):
                    hits, stats = runtime.retrieve_sync_history_hits([{'text': 'source'}])
                self.assertEqual(stats['hit_count'], 1)
                self.assertEqual([row['translated_text'] for row in hits], ['translation'])

    def test_sync_rag_store_for_file_upserts_translation_entries(self):
        old_values = {
            'enabled': runtime.SYNC_RAG_ENABLED,
            'update_on_success': runtime.SYNC_RAG_UPDATE_ON_SUCCESS,
            'store_dir': runtime.SYNC_RAG_STORE_DIR,
            'output_dimensionality': runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY,
            'segment_lines': runtime.SYNC_RAG_SEGMENT_LINES,
            'tl_dir': runtime.TL_DIR,
            'store': runtime._SYNC_RAG_STORE,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tl_dir = Path(tmp) / 'tl'
            tl_dir.mkdir()
            target_file = tl_dir / 'script.rpy'
            target_file.write_text(
                'translate schinese start:\n'
                '    # e "Hello there"\n'
                '    e "\u4f60\u597d"\n',
                encoding='utf-8',
            )
            try:
                runtime.SYNC_RAG_ENABLED = True
                runtime.SYNC_RAG_UPDATE_ON_SUCCESS = True
                runtime.SYNC_RAG_STORE_DIR = str(Path(tmp) / 'store')
                runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY = 3
                runtime.SYNC_RAG_SEGMENT_LINES = 4
                runtime.TL_DIR = str(tl_dir)
                runtime._SYNC_RAG_STORE = None

                with mock.patch.object(runtime, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]):
                    summary = runtime.sync_rag_store_for_file(str(target_file))

                self.assertEqual(summary['upserted'], 1)
                records = list(runtime._SYNC_RAG_STORE.history.values())
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]['source_text'], 'Hello there')
                self.assertEqual(records[0]['translated_text'], '\u4f60\u597d')
                self.assertEqual(records[0]['quality_state'], 'sync_applied')
            finally:
                runtime.SYNC_RAG_ENABLED = old_values['enabled']
                runtime.SYNC_RAG_UPDATE_ON_SUCCESS = old_values['update_on_success']
                runtime.SYNC_RAG_STORE_DIR = old_values['store_dir']
                runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY = old_values['output_dimensionality']
                runtime.SYNC_RAG_SEGMENT_LINES = old_values['segment_lines']
                runtime.TL_DIR = old_values['tl_dir']
                runtime._SYNC_RAG_STORE = old_values['store']

    def test_sync_rag_store_for_tasks_updates_incrementally(self):
        old_values = {
            'enabled': runtime.SYNC_RAG_ENABLED,
            'update_on_success': runtime.SYNC_RAG_UPDATE_ON_SUCCESS,
            'store_dir': runtime.SYNC_RAG_STORE_DIR,
            'output_dimensionality': runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY,
            'segment_lines': runtime.SYNC_RAG_SEGMENT_LINES,
            'tl_dir': runtime.TL_DIR,
            'store': runtime._SYNC_RAG_STORE,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tl_dir = Path(tmp) / 'tl'
            tl_dir.mkdir()
            target_file = tl_dir / 'script.rpy'
            target_file.write_text('label test:\n    pass\n', encoding='utf-8')
            tasks = [
                {
                    'line': 1,
                    'start': 4,
                    'end': 11,
                    'text': 'Hello there',
                    'translated_text': '\u4f60\u597d',
                    'quote': '"',
                }
            ]
            try:
                runtime.SYNC_RAG_ENABLED = True
                runtime.SYNC_RAG_UPDATE_ON_SUCCESS = True
                runtime.SYNC_RAG_STORE_DIR = str(Path(tmp) / 'store')
                runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY = 3
                runtime.SYNC_RAG_SEGMENT_LINES = 4
                runtime.TL_DIR = str(tl_dir)
                runtime._SYNC_RAG_STORE = None

                with (
                    mock.patch.object(runtime, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]),
                    mock.patch.object(runtime, 'collect_sync_rag_records_for_file') as full_scan,
                ):
                    summary = runtime.sync_rag_store_for_tasks(str(target_file), tasks)

                full_scan.assert_not_called()
                self.assertEqual(summary['upserted'], 1)
                records = list(runtime._SYNC_RAG_STORE.history.values())
                self.assertEqual(records[0]['source_text'], 'Hello there')
                self.assertEqual(records[0]['translated_text'], '\u4f60\u597d')
                self.assertEqual(records[0]['record_scope'], 'task')
            finally:
                runtime.SYNC_RAG_ENABLED = old_values['enabled']
                runtime.SYNC_RAG_UPDATE_ON_SUCCESS = old_values['update_on_success']
                runtime.SYNC_RAG_STORE_DIR = old_values['store_dir']
                runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY = old_values['output_dimensionality']
                runtime.SYNC_RAG_SEGMENT_LINES = old_values['segment_lines']
                runtime.TL_DIR = old_values['tl_dir']
                runtime._SYNC_RAG_STORE = old_values['store']

    def test_sync_rag_file_refresh_keeps_task_scoped_records(self):
        old_values = {
            'enabled': runtime.SYNC_RAG_ENABLED,
            'update_on_success': runtime.SYNC_RAG_UPDATE_ON_SUCCESS,
            'store_dir': runtime.SYNC_RAG_STORE_DIR,
            'output_dimensionality': runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY,
            'segment_lines': runtime.SYNC_RAG_SEGMENT_LINES,
            'tl_dir': runtime.TL_DIR,
            'store': runtime._SYNC_RAG_STORE,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tl_dir = Path(tmp) / 'tl'
            tl_dir.mkdir()
            target_file = tl_dir / 'script.rpy'
            target_file.write_text('label test:\n    e "\u4f60\u597d"\n', encoding='utf-8')
            tasks = [
                {
                    'line': 1,
                    'start': 6,
                    'end': 13,
                    'text': 'Hello there',
                    'translated_text': '\u4f60\u597d',
                    'quote': '"',
                }
            ]
            try:
                runtime.SYNC_RAG_ENABLED = True
                runtime.SYNC_RAG_UPDATE_ON_SUCCESS = True
                runtime.SYNC_RAG_STORE_DIR = str(Path(tmp) / 'store')
                runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY = 3
                runtime.SYNC_RAG_SEGMENT_LINES = 4
                runtime.TL_DIR = str(tl_dir)
                runtime._SYNC_RAG_STORE = None

                with mock.patch.object(runtime, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]):
                    task_summary = runtime.sync_rag_store_for_tasks(str(target_file), tasks)
                    refresh_summary = runtime.sync_rag_store_for_file(str(target_file))

                self.assertEqual(task_summary['upserted'], 1)
                self.assertEqual(refresh_summary['pruned'], 0)
                records = list(runtime._SYNC_RAG_STORE.history.values())
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]['record_scope'], 'task')
                self.assertEqual(records[0]['source_text'], 'Hello there')
            finally:
                runtime.SYNC_RAG_ENABLED = old_values['enabled']
                runtime.SYNC_RAG_UPDATE_ON_SUCCESS = old_values['update_on_success']
                runtime.SYNC_RAG_STORE_DIR = old_values['store_dir']
                runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY = old_values['output_dimensionality']
                runtime.SYNC_RAG_SEGMENT_LINES = old_values['segment_lines']
                runtime.TL_DIR = old_values['tl_dir']
                runtime._SYNC_RAG_STORE = old_values['store']

    def test_sync_rag_store_for_file_prunes_obsolete_chunks(self):
        old_values = {
            'enabled': runtime.SYNC_RAG_ENABLED,
            'update_on_success': runtime.SYNC_RAG_UPDATE_ON_SUCCESS,
            'store_dir': runtime.SYNC_RAG_STORE_DIR,
            'output_dimensionality': runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY,
            'segment_lines': runtime.SYNC_RAG_SEGMENT_LINES,
            'tl_dir': runtime.TL_DIR,
            'store': runtime._SYNC_RAG_STORE,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tl_dir = Path(tmp) / 'tl'
            tl_dir.mkdir()
            target_file = tl_dir / 'script.rpy'
            target_file.write_text(
                'translate schinese start:\n'
                '    # e "Hello there"\n'
                '    e "\u4f60\u597d"\n',
                encoding='utf-8',
            )
            try:
                runtime.SYNC_RAG_ENABLED = True
                runtime.SYNC_RAG_UPDATE_ON_SUCCESS = True
                runtime.SYNC_RAG_STORE_DIR = str(Path(tmp) / 'store')
                runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY = 3
                runtime.SYNC_RAG_SEGMENT_LINES = 4
                runtime.TL_DIR = str(tl_dir)
                runtime._SYNC_RAG_STORE = None

                with mock.patch.object(runtime, 'embed_texts', return_value=[[1.0, 0.0, 0.0]]):
                    first_summary = runtime.sync_rag_store_for_file(str(target_file))
                    target_file.write_text(
                        'translate schinese start:\n'
                        '    # e "Hello there"\n'
                        '    e "\u4f60\u597d"\n'
                        '    # e "Second line"\n'
                        '    e "\u7b2c\u4e8c\u884c"\n',
                        encoding='utf-8',
                    )
                    snapshots = []
                    write_history = runtime.JsonRagStore._write_history

                    def capture_history(store):
                        write_history(store)
                        reader = runtime.JsonRagStore(store.store_dir)
                        snapshots.append([
                            entry['source_text']
                            for entry in reader.search_history([1.0, 0.0, 0.0], top_k=0)
                        ])

                    with mock.patch.object(runtime.JsonRagStore, '_write_history',
                                           autospec=True, side_effect=capture_history):
                        second_summary = runtime.sync_rag_store_for_file(str(target_file))

                self.assertEqual(snapshots, [['Hello there\nSecond line']])
                self.assertEqual(first_summary['upserted'], 1)
                self.assertEqual(second_summary['pruned'], 1)
                self.assertEqual(second_summary['upserted'], 1)
                records = list(runtime._SYNC_RAG_STORE.history.values())
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]['source_text'], 'Hello there\nSecond line')
                self.assertEqual(records[0]['translated_text'], '\u4f60\u597d\n\u7b2c\u4e8c\u884c')
            finally:
                runtime.SYNC_RAG_ENABLED = old_values['enabled']
                runtime.SYNC_RAG_UPDATE_ON_SUCCESS = old_values['update_on_success']
                runtime.SYNC_RAG_STORE_DIR = old_values['store_dir']
                runtime.SYNC_RAG_OUTPUT_DIMENSIONALITY = old_values['output_dimensionality']
                runtime.SYNC_RAG_SEGMENT_LINES = old_values['segment_lines']
                runtime.TL_DIR = old_values['tl_dir']
                runtime._SYNC_RAG_STORE = old_values['store']



class BootstrapWorkTests(unittest.TestCase):
    def test_canonical_abs_path_expands_windows_short_paths(self):
        if os.name != 'nt':
            self.skipTest('Windows-only short-path normalization')

        import ctypes

        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / 'Game_Example'
            work = project / 'work'
            work.mkdir(parents=True)
            long_path = str(work.resolve())

            get_short = ctypes.windll.kernel32.GetShortPathNameW
            buffer = ctypes.create_unicode_buffer(260)
            if get_short(long_path, buffer, len(buffer)) == 0:
                self.skipTest('Could not resolve Windows short path for temp directory')

            short_path = buffer.value
            if os.path.normcase(short_path) == os.path.normcase(long_path):
                self.skipTest('Short-path generation disabled on this system')
            self.assertEqual(runtime._canonical_abs_path(short_path), long_path)

    def test_resolve_effective_game_root_prefers_nested_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            work = project / 'work'
            original_game = project / 'original' / 'game'
            work.mkdir(parents=True)
            original_game.mkdir(parents=True)

            self.assertEqual(
                runtime.resolve_effective_game_root(str(project)),
                str(work.resolve()),
            )
            self.assertEqual(
                runtime.resolve_effective_game_root(str(work)),
                str(work.resolve()),
            )

    def test_resolve_effective_game_root_ignores_unrelated_work_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'SomeRepo'
            work = project / 'work'
            project.mkdir()
            work.mkdir()

            self.assertEqual(
                runtime.resolve_effective_game_root(str(project)),
                str(project.resolve()),
            )

    def test_context_storage_game_defaults_use_project_root(self):
        old_values = {
            'base': runtime.BASE_DIR,
            'log': runtime.LOG_DIR,
            'location': runtime.CONTEXT_STORAGE_LOCATION,
            'dir_name': runtime.CONTEXT_STORAGE_GAME_DIR_NAME,
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                project = Path(tmp) / 'Game_Example'
                work = project / 'work'
                work.mkdir(parents=True)
                runtime.BASE_DIR = str(work)
                runtime.LOG_DIR = str(Path(tmp) / 'tool_logs')
                runtime.load_context_storage_settings({
                    'context_storage': {
                        'location': 'game',
                        'game_dir_name': 'translation_context',
                    }
                })

                self.assertEqual(
                    runtime.get_context_storage_root(),
                    str((project / 'translation_context').resolve()),
                )
                self.assertEqual(
                    runtime.get_default_batch_rag_store_dir(),
                    str((project / 'translation_context' / 'rag_store').resolve()),
                )
                self.assertEqual(
                    runtime.get_default_source_index_store_dir(),
                    str((project / 'translation_context' / 'source_index_store').resolve()),
                )
                self.assertEqual(
                    runtime.get_default_story_memory_graph_path(),
                    str((project / 'translation_context' / 'story_memory' / 'story_graph.json').resolve()),
                )
        finally:
            runtime.BASE_DIR = old_values['base']
            runtime.LOG_DIR = old_values['log']
            runtime.CONTEXT_STORAGE_LOCATION = old_values['location']
            runtime.CONTEXT_STORAGE_GAME_DIR_NAME = old_values['dir_name']

    def test_normalize_context_storage_dir_name_rejects_absolute_paths(self):
        self.assertEqual(
            runtime._normalize_context_storage_dir_name('C:\\ctx'),
            'translation_context',
        )
        self.assertEqual(
            runtime._normalize_context_storage_dir_name('C:/ctx'),
            'translation_context',
        )
        self.assertEqual(
            runtime._normalize_context_storage_dir_name('/translation_context'),
            'translation_context',
        )
        self.assertEqual(
            runtime._normalize_context_storage_dir_name('custom_context'),
            'custom_context',
        )

    def test_context_storage_tool_defaults_use_base_dir_slug(self):
        old_values = {
            'base': runtime.BASE_DIR,
            'log': runtime.LOG_DIR,
            'location': runtime.CONTEXT_STORAGE_LOCATION,
            'dir_name': runtime.CONTEXT_STORAGE_GAME_DIR_NAME,
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                project_a = Path(tmp) / 'Game_Example'
                project_b = Path(tmp) / 'Other_Game'
                (project_a / 'work').mkdir(parents=True)
                (project_b / 'work').mkdir(parents=True)
                log_dir = Path(tmp) / 'tool_logs'
                runtime.BASE_DIR = str(project_a / 'work')
                runtime.LOG_DIR = str(log_dir)
                runtime.load_context_storage_settings({'context_storage': {'location': 'tool'}})

                self.assertEqual(
                    runtime.get_default_context_store_dir('rag_store', str(project_b / 'work')),
                    str(log_dir / 'rag_store' / 'Other_Game'),
                )
        finally:
            runtime.BASE_DIR = old_values['base']
            runtime.LOG_DIR = old_values['log']
            runtime.CONTEXT_STORAGE_LOCATION = old_values['location']
            runtime.CONTEXT_STORAGE_GAME_DIR_NAME = old_values['dir_name']

    def test_context_storage_tool_defaults_keep_log_slug_layout(self):
        old_values = {
            'base': runtime.BASE_DIR,
            'log': runtime.LOG_DIR,
            'location': runtime.CONTEXT_STORAGE_LOCATION,
            'dir_name': runtime.CONTEXT_STORAGE_GAME_DIR_NAME,
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                project = Path(tmp) / 'Game_Example'
                work = project / 'work'
                work.mkdir(parents=True)
                log_dir = Path(tmp) / 'tool_logs'
                runtime.BASE_DIR = str(work)
                runtime.LOG_DIR = str(log_dir)
                runtime.load_context_storage_settings({'context_storage': {'location': 'tool'}})

                self.assertEqual(runtime.get_context_storage_root(), str(log_dir))
                self.assertEqual(
                    runtime.get_default_batch_rag_store_dir(),
                    str(log_dir / 'rag_store' / 'Game_Example'),
                )
                self.assertEqual(
                    runtime.get_default_source_index_store_dir(),
                    str(log_dir / 'source_index_store' / 'Game_Example'),
                )
                self.assertEqual(
                    runtime.get_default_story_memory_graph_path(),
                    str(log_dir / 'story_memory' / 'story_graph.json'),
                )
        finally:
            runtime.BASE_DIR = old_values['base']
            runtime.LOG_DIR = old_values['log']
            runtime.CONTEXT_STORAGE_LOCATION = old_values['location']
            runtime.CONTEXT_STORAGE_GAME_DIR_NAME = old_values['dir_name']

    def test_resolve_project_root_from_original_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            original = project / 'original'
            original.mkdir(parents=True)

            self.assertEqual(
                runtime.resolve_project_root(str(original)),
                str(project.resolve()),
            )
            self.assertEqual(
                runtime.resolve_work_dir(str(original)),
                str((project / 'work').resolve()),
            )

    def test_resolve_effective_game_root_keeps_original_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            original = project / 'original'
            work = project / 'work'
            original.mkdir(parents=True)
            work.mkdir(parents=True)

            self.assertEqual(
                runtime.resolve_effective_game_root(str(original)),
                str(original.resolve()),
            )

    def test_resolve_original_game_dir_when_game_root_is_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            original_game = project / 'original' / 'game'
            original_game.mkdir(parents=True)
            (original_game / 'script.rpy').write_text('label start:\n', encoding='utf-8')

            self.assertEqual(
                runtime.resolve_original_game_dir(str(project / 'original')),
                str(original_game.resolve()),
            )

    def test_load_translator_settings_redirects_project_root_to_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            work = project / 'work'
            original_game = project / 'original' / 'game'
            work.mkdir(parents=True)
            original_game.mkdir(parents=True)
            config_path = root / 'translator_config.json'
            config_path.write_text(
                json.dumps({'game_root': str(project)}),
                encoding='utf-8',
            )

            with mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)):
                runtime.load_translator_settings()

            self.assertEqual(runtime.BASE_DIR, runtime.canonical_abs_path(work))
            saved = json.loads(config_path.read_text(encoding='utf-8'))
            self.assertEqual(
                runtime.canonical_abs_path(saved['game_root']),
                runtime.canonical_abs_path(work),
            )

    def test_load_translator_settings_applies_runtime_when_persist_game_root_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            work = project / 'work'
            original_game = project / 'original' / 'game'
            work.mkdir(parents=True)
            original_game.mkdir(parents=True)
            config_path = root / 'translator_config.json'
            config_path.write_text(
                json.dumps({'game_root': str(project)}),
                encoding='utf-8',
            )

            with (
                mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                mock.patch.object(runtime, 'persist_game_root', side_effect=OSError('denied')),
            ):
                runtime.load_translator_settings()

            self.assertEqual(runtime.BASE_DIR, runtime.canonical_abs_path(work))
            saved = json.loads(config_path.read_text(encoding='utf-8'))
            self.assertEqual(
                runtime.canonical_abs_path(saved['game_root']),
                runtime.canonical_abs_path(project),
            )

    def test_resolve_original_game_dir_from_project_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            original_game = project / 'original' / 'game'
            original_game.mkdir(parents=True)
            (original_game / 'script.rpy').write_text('label start:\n', encoding='utf-8')

            self.assertEqual(
                runtime.resolve_original_game_dir(str(project)),
                str(original_game.resolve()),
            )

    def test_work_dir_bootstrap_allowed_when_missing_or_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            project.mkdir()
            allowed, work_dir, reason = runtime.work_dir_bootstrap_allowed(str(project))
            self.assertTrue(allowed)
            self.assertEqual(work_dir, str((project / 'work').resolve()))
            self.assertEqual(reason, '')

            (project / 'work').mkdir()
            allowed, _, reason = runtime.work_dir_bootstrap_allowed(str(project))
            self.assertTrue(allowed)
            self.assertEqual(reason, '')

    def test_work_dir_bootstrap_not_allowed_when_work_has_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            work = project / 'work'
            work.mkdir(parents=True)
            (work / 'marker.txt').write_text('keep', encoding='utf-8')

            allowed, _, reason = runtime.work_dir_bootstrap_allowed(str(project))
            self.assertFalse(allowed)
            self.assertIn('not empty', reason)

    def test_bootstrap_work_from_original_creates_work_game_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            original_game = project / 'original' / 'game'
            original_game.mkdir(parents=True)
            (original_game / 'script.rpy').write_text('label start:\n', encoding='utf-8')
            (original_game / 'images').mkdir()
            (original_game / 'images' / 'logo.png').write_bytes(b'png')

            result = runtime.bootstrap_work_from_original(base_dir=str(project))
            self.assertEqual(result['status'], 'created')
            self.assertTrue((project / 'work' / 'game' / 'script.rpy').is_file())
            self.assertTrue((project / 'work' / 'game' / 'images' / 'logo.png').is_file())
            self.assertEqual(result['files_copied'], 2)

    def test_copy_game_directory_throttles_bootstrap_progress_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source'
            target = Path(tmp) / 'target'
            source.mkdir()
            for index in range(60):
                (source / f'file_{index:03d}.txt').write_text('x', encoding='utf-8')

            with mock.patch('sys.stdout', new_callable=io.StringIO) as stdout:
                copied = runtime._copy_game_directory(str(source), str(target))

            lines = [
                line.strip()
                for line in stdout.getvalue().splitlines()
                if line.startswith('Work bootstrap copy progress:')
            ]

            self.assertEqual(copied, 60)
            self.assertEqual(lines[0], 'Work bootstrap copy progress: 0/60 files.')
            progress_counts = []
            for line in lines[1:]:
                match = re.fullmatch(
                    r'Work bootstrap copy progress: (\d+)/60 files, file=(.+)\.',
                    line,
                )
                self.assertIsNotNone(match, line)
                progress_counts.append(int(match.group(1)))
                self.assertRegex(match.group(2), r'^file_\d{3}\.txt$')
            self.assertEqual(progress_counts, [1, 25, 50, 60])
            self.assertLess(len(lines), 60)

    def test_bootstrap_work_from_original_skips_non_empty_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            original_game = project / 'original' / 'game'
            original_game.mkdir(parents=True)
            (original_game / 'script.rpy').write_text('label start:\n', encoding='utf-8')
            work_game = project / 'work' / 'game'
            work_game.mkdir(parents=True)
            (work_game / 'existing.rpy').write_text('keep', encoding='utf-8')

            result = runtime.bootstrap_work_from_original(base_dir=str(project))
            self.assertEqual(result['status'], 'skipped')
            self.assertEqual(result['files_copied'], 0)

    def test_bootstrap_work_rejects_source_containing_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            project.mkdir(parents=True)

            with mock.patch.object(runtime, 'SOURCE_GAME_DIR', str(project)):
                result = runtime.bootstrap_work_from_original(base_dir=str(project))

            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['files_copied'], 0)
            self.assertIn('must not contain work/game', result['message'])

    def test_bootstrap_work_applies_runtime_when_persist_game_root_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            original_game = project / 'original' / 'game'
            original_game.mkdir(parents=True)
            (original_game / 'script.rpy').write_text('label start:\n', encoding='utf-8')

            with (
                mock.patch.object(runtime, 'persist_game_root', side_effect=OSError('denied')),
                mock.patch.object(runtime, 'TL_SUBDIR', 'game/tl/schinese'),
            ):
                result = runtime.bootstrap_work_from_original(
                    base_dir=str(project),
                    save_game_root=True,
                    refresh_runtime_paths=True,
                )

            self.assertEqual(result['status'], 'created')
            self.assertFalse(result['game_root_updated'])
            self.assertIn('Failed to update game_root', result['message'])
            self.assertEqual(
                runtime.BASE_DIR,
                runtime.canonical_abs_path(project / 'work'),
            )

    def test_bootstrap_work_persists_game_root_when_pointing_at_project_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / 'Game_Example'
            original_game = project / 'original' / 'game'
            original_game.mkdir(parents=True)
            (original_game / 'script.rpy').write_text('label start:\n', encoding='utf-8')
            config_path = root / 'translator_config.json'
            config_path.write_text(
                json.dumps({'game_root': str(project)}),
                encoding='utf-8',
            )

            with (
                mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_path)),
                mock.patch.object(runtime, 'TL_SUBDIR', 'game/tl/schinese'),
            ):
                result = runtime.bootstrap_work_from_original(
                    base_dir=str(project),
                    save_game_root=True,
                    refresh_runtime_paths=True,
                )

            self.assertEqual(result['status'], 'created')
            self.assertTrue(result['game_root_updated'])
            saved = json.loads(config_path.read_text(encoding='utf-8'))
            self.assertEqual(
                runtime.canonical_abs_path(saved['game_root']),
                runtime.canonical_abs_path(project / 'work'),
            )
            self.assertEqual(
                runtime.BASE_DIR,
                runtime.canonical_abs_path(project / 'work'),
            )

if __name__ == '__main__':
    unittest.main()
