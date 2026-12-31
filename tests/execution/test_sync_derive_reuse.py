# -*- coding: utf-8 -*-
"""Comprehensive offline tests for frozen-context reuse and 5-layer sync-derive (#746)."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from context_engine.rag_memory import JsonRagStore, JsonSourceIndexStore
from execution.durable_sync_executor import (
    ProviderFailure,
    ProviderOutcome,
    TranslationPlanDerivedRequestBuilder,
)
from execution import sync_derive_reuse as sdr
from execution import sync_run_contracts as contracts
from execution.sync_retry_policy import ExecutorPolicy
from execution.sync_run_contracts import ErrorCategory, ErrorCode, SyncRunError, canonical_json, sha256_hex
from execution.sync_run_service import SyncRunService, build_production_sync_run_service
from execution.sync_run_store import SyncRunStore
import gemini_translate_batch as batch
from providers import model_profile
from quality_review import structure_protection, translation_plan
import translator_runtime as runtime


def _dir_digests(directory: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for path in sorted(directory.rglob('*')):
        if path.is_file():
            rel = str(path.relative_to(directory)).replace('\\', '/')
            digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def _write_renpy_two_files(root: Path, *, text_a: str = 'Hello {name}', text_b1: str = 'Open gate', text_b2: str = 'Close gate') -> tuple[Path, Path]:
    tl_dir = root / 'game' / 'tl' / 'schinese'
    tl_dir.mkdir(parents=True, exist_ok=True)
    file_a = tl_dir / 'script_a.rpy'
    file_b = tl_dir / 'script_b.rpy'
    file_a.write_text(
        'translate schinese greet_1:\n'
        f'    # "{text_a}"\n'
        '    ""\n',
        encoding='utf-8',
    )
    file_b.write_text(
        'translate schinese gate_1:\n'
        f'    # "{text_b1}"\n'
        '    ""\n'
        'translate schinese gate_2:\n'
        f'    # "{text_b2}"\n'
        '    ""\n',
        encoding='utf-8',
    )
    return file_a, file_b


def _make_profile(
    profile_id: str,
    *,
    adapter: str = 'litellm',
    provider: str = 'openai',
    model: str = 'demo-model-a',
    reasoning_effort: str | None = 'low',
    embedding_profile_id: str = '',
) -> model_profile.ModelProfile:
    params = {}
    if reasoning_effort is not None:
        params['reasoning_effort'] = reasoning_effort
    return model_profile.ModelProfile(
        id=profile_id,
        label=profile_id,
        adapter=adapter,
        provider=provider,
        model=model,
        credential_ref=model_profile.CredentialRef(kind=model_profile.CREDENTIAL_KIND_NONE),
        models=(model,),
        params=params,
        embedding_profile_id=embedding_profile_id,
    )


def _routing_for(profile: model_profile.ModelProfile) -> model_profile.ModelRoutingPlan:
    route = model_profile.TaskRoute(
        stage=model_profile.STAGE_TRANSLATION,
        profile_id=profile.id,
        strategy=model_profile.ExecutionStrategy.SYNC,
        source='test',
    )
    return model_profile.ModelRoutingPlan(
        schema_version=1,
        primary_profile_id=profile.id,
        profiles={profile.id: profile},
        routes={model_profile.STAGE_TRANSLATION: route},
        capabilities={},
    )


def _seed_stores(root: Path) -> tuple[Path, Path]:
    rag_dir = root / 'rag'
    src_dir = root / 'source_index'
    rag_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)
    doc_identity = {
        'backend': 'gemini',
        'provider': 'google_ai@sha256:' + '0' * 64,
        'model': 'fake-embed',
        'task_type': 'RETRIEVAL_DOCUMENT',
        'dimension': 3,
    }
    (rag_dir / 'metadata.json').write_text(
        json.dumps({
            'embedding_model': 'fake-embed',
            'embedding_task_type': 'RETRIEVAL_DOCUMENT',
            'embedding_dimension': 3,
            'embedding_identity': doc_identity,
            'provider': 'gemini',
            'schema_version': 2,
        }, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    (rag_dir / 'history.jsonl').write_text(
        json.dumps({
            'memory_id': 'h1',
            'source_text': 'Hello world',
            'translated_text': '你好世界',
            'embedding': [1.0, 0.0, 0.0],
        }, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    (src_dir / 'source_metadata.json').write_text(
        json.dumps({
            'embedding_model': 'fake-embed',
            'embedding_task_type': 'RETRIEVAL_DOCUMENT',
            'embedding_dimension': 3,
            'embedding_identity': doc_identity,
            'provider': 'gemini',
            'schema_version': 2,
        }, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    (src_dir / 'source_segments.jsonl').write_text(
        json.dumps({
            'segment_id': 's1',
            'source_text': 'Open gate',
            'file_rel_path': 'script_b.rpy',
            'line_start': 2,
            'line_end': 2,
            'embedding': [1.0, 0.0, 0.0],
        }, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    return rag_dir, src_dir


def _renpy_runtime_patches(root: Path, profile: model_profile.ModelProfile, *, rag_enabled: bool = True, source_index_enabled: bool = True, analysis_enabled: bool = False):
    tl_dir = root / 'game' / 'tl' / 'schinese'
    log_dir = root / 'logs'
    config = root / 'translator_config.json'
    if not config.exists():
        config.write_text('{}\n', encoding='utf-8')
    rag_dir = root / 'rag'
    src_dir = root / 'source_index'
    routing_plan = _routing_for(profile)
    return (
        mock.patch.multiple(
            runtime,
            BASE_DIR=str(root),
            TL_DIR=str(tl_dir),
            TL_SUBDIR='game/tl/schinese',
            LOG_DIR=str(log_dir),
            PROGRESS_LOG=str(log_dir / 'progress.json'),
            TRANSLATOR_CONFIG=str(config),
            GLOSSARY_FILE='',
            SYNC_BACKEND='litellm',
            MODELS=[profile.model],
            CURRENT_MODEL_INDEX=0,
            MAX_ITEMS=2,
            MAX_CHARS=18000,
            PREP_ENABLED=False,
            INCLUDE_FILES=[],
            INCLUDE_PREFIXES=[],
            PRESERVE_TERMS=[],
            NORMALIZE_TRANSLATION_MAP={},
            NON_TRANSLATABLE_EXACT=set(),
            GLOSSARY_CASE_SENSITIVE={},
            SYNC_MACRO_SETTING='',
            SYNC_MACRO_FINGERPRINT='',
            SYNC_RAG_ENABLED=rag_enabled,
            SYNC_RAG_STORE_DIR=str(rag_dir),
            SYNC_RAG_OUTPUT_DIMENSIONALITY=3,
            SYNC_RAG_EMBEDDING_BACKEND='gemini',
            SYNC_RAG_EMBEDDING_MODEL='fake-embed',
            SYNC_SOURCE_INDEX_ENABLED=source_index_enabled,
            SYNC_SOURCE_INDEX_STORE_DIR=str(src_dir),
            SYNC_STORY_MEMORY_ENABLED=False,
            SYNC_PROJECT_ANALYSIS_INJECT_PUBLISHED_BRIEF=analysis_enabled,
            _SYNC_RAG_STORE=None,
            _SYNC_SOURCE_INDEX_STORE=None,
            load_config=mock.DEFAULT,
            load_translator_settings=mock.DEFAULT,
            load_glossary=mock.DEFAULT,
            freeze_translation_routing_plan=lambda: routing_plan,
        ),
        mock.patch.object(runtime, '_require_sync_embedding_binding_for_retrieval'),
        mock.patch.object(runtime, '_attach_store_document_identity'),
    )


def _fake_compat_report(*_args, **_kwargs):
    return SimpleNamespace(compatible=True, action='use', to_dict=lambda: {'compatible': True})


class _ScriptedBackend:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict] = []

    def send(self, request, *, attempt, timeout_seconds):
        self.calls.append(dict(request))
        return self.handler(request, attempt)

    def cancel(self, *, attempt):
        return False


def _translate_preserving_markers(request: dict, text: str) -> str:
    prot = (request.get('transport_metadata') or {}).get(structure_protection.KEY) or {}
    return text


def _build_service_for_context(run_root: Path, context, backend, *, policy: ExecutorPolicy | None = None) -> SyncRunService:
    def artifacts(store):
        payload = context.durable_targets_payload(run_id=store.run_id)
        compat = context.derive_compatibility_payload()
        return [
            {
                'kind': 'targets_json',
                'relative_path': 'targets.json',
                'content': canonical_json(payload) + '\n',
                'schema_version': 1,
            },
            {
                'kind': sdr.DERIVE_COMPATIBILITY_ARTIFACT_KIND,
                'relative_path': sdr.DERIVE_COMPATIBILITY_FILENAME,
                'content': canonical_json(compat) + '\n',
                'schema_version': sdr.DERIVE_COMPATIBILITY_SCHEMA_VERSION,
            },
        ]

    return SyncRunService(
        run_root,
        backend_factory=lambda _store: backend,
        derived_builder_factory=lambda _store: TranslationPlanDerivedRequestBuilder(
            context.item_resolver, context_resolver=context.context_resolver,
        ),
        freshness_reporter=lambda store: {
            'resume_allowed': (
                store.get_plan()['plan']['model_profile_snapshot']
                == context.plan_build.plan.model_profile_snapshot
            ),
            'source': 'fresh',
            'profile': 'fresh',
            'config': 'fresh',
            'reasons': [],
        },
        reuse_validator=context.validate_reused_translation,
        run_artifact_provider=artifacts,
        run_artifact_kinds=('targets_json',),
        default_policy=policy or ExecutorPolicy(max_total_attempts_per_run=20, max_attempts_per_request=2),
    )


class SyncDeriveReuseTests(unittest.TestCase):
    def _run_initial_renpy(
        self,
        root: Path,
        profile: model_profile.ModelProfile,
        backend: _ScriptedBackend,
        *,
        rag_enabled: bool = True,
        source_index_enabled: bool = True,
        policy: ExecutorPolicy | None = None,
    ) -> tuple[dict, int]:
        embed_calls = 0

        def fake_embed(_text):
            nonlocal embed_calls
            embed_calls += 1
            return [1.0, 0.0, 0.0]

        p_rt, p_bind, p_attach = _renpy_runtime_patches(
            root, profile, rag_enabled=rag_enabled, source_index_enabled=source_index_enabled,
        )
        with (
            p_rt,
            p_bind,
            p_attach,
            mock.patch.object(runtime, 'embed_sync_query_text', side_effect=fake_embed),
            mock.patch.object(runtime.embedding_runtime, 'store_compatibility_report', side_effect=_fake_compat_report),
        ):
            ctx = runtime.prepare_sync_translation_execution_context(require_provider=False)
            service = _build_service_for_context(root / 'logs' / 'sync_runs', ctx, backend, policy=policy)
            snap = service.start(ctx.plan_build)
        return snap, embed_calls

    def _preview_renpy(
        self,
        root: Path,
        source_run_id: str,
        profile: model_profile.ModelProfile,
        *,
        rag_enabled: bool = True,
        source_index_enabled: bool = True,
        reuse_accepted_on_model_change: bool = False,
        reuse_frozen_context: bool = True,
        retry_unknown: bool = False,
        exclude_unknown: bool = False,
        current_policy: dict | None = None,
    ) -> sdr.DeriveReusePlan:
        store = SyncRunStore(root / 'logs' / 'sync_runs', source_run_id)
        verified = sdr.load_verified_derive_source(store)
        p_rt, p_bind, p_attach = _renpy_runtime_patches(
            root, profile, rag_enabled=rag_enabled, source_index_enabled=source_index_enabled,
        )
        with (
            p_rt,
            p_bind,
            p_attach,
            mock.patch.object(runtime, 'embed_sync_query_text', side_effect=AssertionError('embedding must not be called')),
        ):
            ctx = runtime.prepare_sync_translation_execution_context(
                require_provider=False, preflight=True,
            )
            return sdr.analyze_derive_reuse(
                verified,
                ctx.plan_build,
                ctx.captures,
                current_config_snapshot=ctx.config_snapshot,
                current_retrieval_dependencies=ctx.retrieval_dependencies,
                resolve_analysis_text=runtime.current_sync_analysis_text,
                current_policy=current_policy or ExecutorPolicy(max_total_attempts_per_run=20).to_dict(),
                reuse_validator=ctx.validate_reused_translation,
                reuse_accepted_on_model_change=reuse_accepted_on_model_change,
                reuse_frozen_context=reuse_frozen_context,
                retry_unknown=retry_unknown,
                exclude_unknown=exclude_unknown,
                retrieval_enabled=(rag_enabled or source_index_enabled),
            )

    def _derive_renpy(
        self,
        root: Path,
        source_run_id: str,
        profile: model_profile.ModelProfile,
        backend: _ScriptedBackend,
        *,
        rag_enabled: bool = True,
        source_index_enabled: bool = True,
        reuse_accepted_on_model_change: bool = False,
        reuse_frozen_context: bool = True,
        retry_unknown: bool = False,
        exclude_unknown: bool = False,
        policy: ExecutorPolicy | None = None,
        allow_embed: bool = False,
    ) -> tuple[dict, int]:
        embed_calls = 0

        def fake_embed(_text):
            nonlocal embed_calls
            if not allow_embed:
                raise AssertionError('unexpected embedding call during full frozen-context reuse')
            embed_calls += 1
            return [1.0, 0.0, 0.0]

        run_root = root / 'logs' / 'sync_runs'
        verified = sdr.load_verified_derive_source(SyncRunStore(run_root, source_run_id))
        pol = policy or ExecutorPolicy(max_total_attempts_per_run=20, max_attempts_per_request=2)

        def analyzer(pb, pc, validator, cfg_snap, ret_deps):
            return sdr.analyze_derive_reuse(
                verified,
                pb,
                pc,
                current_config_snapshot=cfg_snap,
                current_retrieval_dependencies=ret_deps,
                resolve_analysis_text=runtime.current_sync_analysis_text,
                current_policy=pol.to_dict(),
                reuse_validator=validator,
                reuse_accepted_on_model_change=reuse_accepted_on_model_change,
                reuse_frozen_context=reuse_frozen_context,
                retry_unknown=retry_unknown,
                exclude_unknown=exclude_unknown,
                retrieval_enabled=(rag_enabled or source_index_enabled),
            )

        p_rt, p_bind, p_attach = _renpy_runtime_patches(
            root, profile, rag_enabled=rag_enabled, source_index_enabled=source_index_enabled,
        )
        with (
            p_rt,
            p_bind,
            p_attach,
            mock.patch.object(runtime, 'embed_sync_query_text', side_effect=fake_embed),
            mock.patch.object(runtime.embedding_runtime, 'store_compatibility_report', side_effect=_fake_compat_report),
        ):
            ctx = runtime.prepare_sync_translation_execution_context(
                require_provider=False, derive_reuse_analyzer=analyzer,
            )
            service = _build_service_for_context(run_root, ctx, backend, policy=pol)
            snap = service.derive(
                source_run_id,
                ctx.plan_build,
                reuse_plan=ctx.derive_reuse_plan,
                reuse_policy={
                    'reuse_accepted_on_model_change': reuse_accepted_on_model_change,
                    'reuse_frozen_context': reuse_frozen_context,
                },
                retry_unknown=retry_unknown,
                ack_duplicate_billing_risk=retry_unknown,
                exclude_unknown=exclude_unknown,
            )
        return snap, embed_calls

    def test_reasoning_effort_change_strict_resume_and_frozen_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            prof_low = _make_profile('p_low', model='demo-a', reasoning_effort='low')
            prof_high = _make_profile('p_high', model='demo-a', reasoning_effort='high')

            # First run: accept 2 of 3 items, fail the last item terminally.
            def initial_handler(req, _attempt):
                ids = list(req['expected_ids'])
                if len(ids) == 2:
                    return ProviderOutcome(accepted_items={ids[0]: {'translation': '打开大门'}})
                if 'gate_2' in req['user_prompt'] or 'Close gate' in req['user_prompt']:
                    raise ProviderFailure(ErrorCategory.CONTENT_POLICY, 'blocked')
                return ProviderOutcome(accepted_items={ids[0]: {'translation': '你好 {name}'}})

            b0 = _ScriptedBackend(initial_handler)
            run0, init_embeds = self._run_initial_renpy(root, prof_low, b0)
            self.assertGreater(init_embeds, 0)
            self.assertEqual(run0['progress']['items']['accepted'], 2)
            self.assertEqual(run0['run_status'], 'completed_with_errors')
            run0_id = run0['run_id']
            run0_dir = root / 'logs' / 'sync_runs' / run0_id
            run0_hashes = _dir_digests(run0_dir)

            # Strict sync-resume refuses reasoning_effort change.
            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, prof_high)
            with p_rt, p_bind, p_attach:
                ctx_high = runtime.prepare_sync_translation_execution_context(
                    require_provider=False, preflight=True,
                )
                with self.assertRaises(SyncRunError) as raised:
                    ctx_high.restore_frozen_run(SyncRunStore(root / 'logs' / 'sync_runs', run0_id))
            self.assertEqual(raised.exception.code, ErrorCode.SYNC_RUN_FRESHNESS_MISMATCH)
            self.assertIn('model_profile_changed', raised.exception.safe_details['reasons'])

            # Read-only preview: 0 embedding calls, 0 new run dirs, 5 layers reported.
            before_dirs = {p.name for p in (root / 'logs' / 'sync_runs').iterdir()}
            preview_plan = self._preview_renpy(root, run0_id, prof_high)
            after_dirs = {p.name for p in (root / 'logs' / 'sync_runs').iterdir()}
            self.assertEqual(before_dirs, after_dirs)
            self.assertFalse(preview_plan.dimensions[sdr.DIM_SOURCE_AND_TEXT].changed)
            self.assertFalse(preview_plan.dimensions[sdr.DIM_STRUCTURE_PROTECTION].changed)
            self.assertFalse(preview_plan.dimensions[sdr.DIM_GLOSSARY_AND_CONTEXT].changed)
            self.assertTrue(preview_plan.dimensions[sdr.DIM_MODEL_AND_PARAMS].changed)
            self.assertIn('reasoning_effort_changed', preview_plan.dimensions[sdr.DIM_MODEL_AND_PARAMS].reasons)
            self.assertFalse(preview_plan.dimensions[sdr.DIM_RUN_POLICY].changed)
            ps = preview_plan.summary_dict()
            self.assertEqual(ps['reusable_retrieval_chunks'], 2)
            self.assertEqual(ps['estimated_new_embedding_chunks'], 0)
            self.assertEqual(ps['reusable_translation_items'], 0)
            self.assertEqual(ps['opt_in_reusable_translation_items'], 2)
            preview_lines = sdr.format_derive_preview_lines(preview_plan.to_preview_dict())
            self.assertTrue(any('reasoning_effort' in line for line in preview_lines))

            # Refreshing context invalidates accepted translations even with model opt-in.
            refreshed = self._preview_renpy(
                root, run0_id, prof_high, reuse_accepted_on_model_change=True, reuse_frozen_context=False,
            )
            self.assertEqual(refreshed.summary_dict()['reusable_translation_items'], 0)
            self.assertEqual(refreshed.summary_dict()['retranslate_items'], 3)
            backend = _ScriptedBackend(
                lambda req, _: ProviderOutcome(accepted_items={
                    i: {'translation': '你好 {name}' if len(req['expected_ids']) == 1 else '译文'}
                    for i in req['expected_ids']
                })
            )
            self._derive_renpy(
                root, run0_id, prof_high, backend, reuse_accepted_on_model_change=True,
                reuse_frozen_context=False, allow_embed=True,
            )
            self.assertEqual(len(backend.calls), refreshed.summary_dict()['dispatch_chunks'])
            self.assertEqual(sum(len(req['expected_ids']) for req in backend.calls), 3)

            # Derive WITHOUT opt-in: 0 new embeddings, re-translates all 3 items with new config.
            b_no_opt = _ScriptedBackend(
                lambda req, _: ProviderOutcome(accepted_items={i: {'translation': '新译文'} for i in req['expected_ids']})
            )
            run_no_opt, embeds_no_opt = self._derive_renpy(
                root, run0_id, prof_high, b_no_opt, reuse_accepted_on_model_change=False,
            )
            self.assertEqual(embeds_no_opt, 0)
            dispatched_no_opt = [i for req in b_no_opt.calls for i in req['expected_ids']]
            self.assertEqual(len(dispatched_no_opt), 3)
            self.assertEqual(run_no_opt['derive_reuse']['summary']['reusable_translation_items'], 0)
            self.assertEqual(run0_hashes, _dir_digests(run0_dir))

            # Derive WITH opt-in: 0 new embeddings, reuses 2 accepted items, dispatches only 1.
            b_opt = _ScriptedBackend(
                lambda req, _: ProviderOutcome(accepted_items={i: {'translation': '关上大门'} for i in req['expected_ids']})
            )
            run1, embeds_opt = self._derive_renpy(
                root, run0_id, prof_high, b_opt, reuse_accepted_on_model_change=True,
            )
            self.assertEqual(embeds_opt, 0)
            self.assertEqual(run1['run_status'], 'completed')
            dispatched_opt = [i for req in b_opt.calls for i in req['expected_ids']]
            self.assertEqual(len(dispatched_opt), 1)
            self.assertEqual(run1['derive_reuse']['summary']['reusable_translation_items'], 2)
            self.assertEqual(run1['derive_reuse']['summary']['reusable_retrieval_chunks'], 2)
            self.assertEqual(run0_hashes, _dir_digests(run0_dir))

            # New run records new reasoning_effort.
            run1_store = SyncRunStore(root / 'logs' / 'sync_runs', run1['run_id'])
            self.assertEqual(
                run1_store.get_plan()['plan']['model_profile_snapshot']['params']['reasoning_effort'],
                'high',
            )
            # Zero overlap & zero omission between reused and newly dispatched IDs.
            item_rows = run1_store.list_item_results()
            reused_ids = {r['item_id'] for r in item_rows if r['reused_from_run_id'] == run0_id}
            new_ids = {r['item_id'] for r in item_rows if r['winner_attempt_id']}
            self.assertEqual(reused_ids & new_ids, set())
            self.assertEqual(len(reused_ids), 2)
            self.assertEqual(len(new_ids), 1)
            self.assertEqual(new_ids, set(dispatched_opt))

            # Check -> apply gate passes on derived run and writes expected translations.
            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, prof_high)
            with p_rt, p_bind, p_attach:
                checked = batch.check_durable_sync_results(run1_store)
                self.assertEqual(checked['last_check_summary']['writeback_gate']['decision'], 'allow')
                batch.apply_durable_sync_results(run1_store)
            text_a = (root / 'game' / 'tl' / 'schinese' / 'script_a.rpy').read_text(encoding='utf-8')
            text_b = (root / 'game' / 'tl' / 'schinese' / 'script_b.rpy').read_text(encoding='utf-8')
            self.assertIn('你好 {name}', text_a)
            self.assertIn('打开大门', text_b)
            self.assertIn('关上大门', text_b)

    def test_legacy_run_without_compat_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            prof_a = _make_profile('p_a', model='demo-a', reasoning_effort='low')
            prof_b = _make_profile('p_b', model='demo-a', reasoning_effort='high')
            b0 = _ScriptedBackend(
                lambda req, _: ProviderOutcome(accepted_items={
                    i: {'translation': '你好 {name}' if len(req['expected_ids']) == 1 else '译文'}
                    for i in req['expected_ids']
                })
            )
            run0, _ = self._run_initial_renpy(root, prof_a, b0)
            run0_store = SyncRunStore(root / 'logs' / 'sync_runs', run0['run_id'])
            # Delete derive_compatibility_json artifact record to simulate pre-PR legacy run.
            with run0_store._tx() as conn:
                conn.execute(
                    'DELETE FROM artifacts WHERE run_id = ? AND kind = ?',
                    (run0['run_id'], sdr.DERIVE_COMPATIBILITY_ARTIFACT_KIND),
                )
            # Config identity cannot establish contents of an external store.
            hist = root / 'rag' / 'history.jsonl'
            for changed in (False, True):
                if changed:
                    hist.write_text(hist.read_text(encoding='utf-8').replace('你好世界', '已改变'), encoding='utf-8')
                preview = self._preview_renpy(root, run0['run_id'], prof_b, reuse_accepted_on_model_change=True)
                self.assertEqual(preview.summary_dict()['reusable_retrieval_chunks'], 0)
                self.assertEqual(preview.summary_dict()['estimated_new_embedding_chunks'], 2)
                self.assertEqual(preview.summary_dict()['reusable_translation_items'], 0)
                self.assertIn('retrieval_compatibility_unprovable', preview.dimensions[sdr.DIM_GLOSSARY_AND_CONTEXT].reasons)

            # Different config_fingerprint without compat manifest: refuse retrieval reuse!
            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, prof_b)
            with p_rt, p_bind, p_attach, mock.patch.object(runtime, 'SYNC_SOURCE_INDEX_TOP_K', 99):
                verified = sdr.load_verified_derive_source(run0_store)
                ctx = runtime.prepare_sync_translation_execution_context(require_provider=False, preflight=True)
                plan_bad = sdr.analyze_derive_reuse(
                    verified, ctx.plan_build, ctx.captures,
                    current_config_snapshot=ctx.config_snapshot,
                    current_retrieval_dependencies=ctx.retrieval_dependencies,
                    reuse_validator=ctx.validate_reused_translation,
                    reuse_accepted_on_model_change=True,
                    retrieval_enabled=True,
                )
            self.assertEqual(plan_bad.summary_dict()['reusable_retrieval_chunks'], 0)
            self.assertEqual(plan_bad.summary_dict()['re_retrieve_chunks'], 2)
            self.assertIn('retrieval_compatibility_unprovable', plan_bad.dimensions[sdr.DIM_GLOSSARY_AND_CONTEXT].reasons)

    def test_legacy_run_without_retrieval_keeps_verified_translations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            profile = _make_profile('p0', model='demo-a', reasoning_effort='low')
            backend = _ScriptedBackend(lambda req, _: ProviderOutcome(accepted_items={
                i: {'translation': '你好 {name}' if len(req['expected_ids']) == 1 else '译文'}
                for i in req['expected_ids']
            }))
            run, _ = self._run_initial_renpy(root, profile, backend, rag_enabled=False, source_index_enabled=False)
            store = SyncRunStore(root / 'logs' / 'sync_runs', run['run_id'])
            with store._tx() as conn:
                conn.execute('DELETE FROM artifacts WHERE run_id = ? AND kind = ?',
                             (run['run_id'], sdr.DERIVE_COMPATIBILITY_ARTIFACT_KIND))
            preview = self._preview_renpy(root, run['run_id'], profile, rag_enabled=False, source_index_enabled=False)
            self.assertEqual(preview.summary_dict()['reusable_translation_items'], 3)

    def test_local_project_analysis_invalidates_only_affected_chunk(self):
        from functools import partial
        from quality_review import project_analysis

        local = {'labels': [{'id': 'intro', 'summary': 'original'}], 'routes': []}

        def published(**kwargs):
            data = {'injectable': True, 'text': 'stable global brief'}
            if kwargs.get('file_rel_path') == 'script_a.rpy':
                data.update(local)
            return data

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch(__name__ + '._renpy_runtime_patches', partial(_renpy_runtime_patches, analysis_enabled=True)),
            mock.patch.object(project_analysis, 'compute_current_project_analysis_fingerprint', return_value='same'),
            mock.patch.object(project_analysis, 'load_injectable_project_context', side_effect=published),
        ):
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            profile = _make_profile('p0', model='demo-a', reasoning_effort='low')
            backend = _ScriptedBackend(lambda req, _: ProviderOutcome(accepted_items={
                i: {'translation': '你好 {name}' if len(req['expected_ids']) == 1 else '译文'}
                for i in req['expected_ids']
            }))
            run, _ = self._run_initial_renpy(root, profile, backend)
            before = self._preview_renpy(root, run['run_id'], profile)
            self.assertEqual(before.summary_dict()['reusable_translation_items'], 3)
            for key in ('routes', 'labels'):
                old = local[key]
                local[key] = [{'id': 'intro', 'summary': 'revised'}]
                preview = self._preview_renpy(root, run['run_id'], profile)
                chunks = {d.file_rel_path: d for d in preview.chunk_decisions}
                self.assertIn('project_analysis_changed', chunks['script_a.rpy'].retrieval_reasons)
                self.assertFalse(chunks['script_a.rpy'].reusable_item_ids)
                self.assertTrue(chunks['script_b.rpy'].retrieval_reusable)
                self.assertEqual(len(chunks['script_b.rpy'].reusable_item_ids), 2)
                local[key] = old

            local['labels'][0]['summary'] = 'new local analysis'
            child_backend = _ScriptedBackend(backend.handler)
            child, embeds = self._derive_renpy(root, run['run_id'], profile, child_backend, allow_embed=True)
            self.assertEqual(child['run_status'], 'completed')
            self.assertGreater(embeds, 0)
            self.assertEqual(len(child_backend.calls), 1)
            self.assertEqual(child_backend.calls[0]['expected_ids'], list(chunks['script_a.rpy'].expected_ids))
            self.assertIn('new local analysis', child_backend.calls[0]['user_prompt'])
            self.assertEqual(child['derive_reuse']['summary']['reusable_translation_items'], 2)

    def test_affected_scope_invalidation_file_and_retrieval_deps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _file_a, file_b = _write_renpy_two_files(root)
            rag_dir, src_dir = _seed_stores(root)
            prof = _make_profile('p_a', model='demo-a', reasoning_effort='low')
            # Also seed a matching embedding_compatibility for both stores.
            with mock.patch.object(runtime.JsonRagStore, 'embedding_compatibility', return_value=_fake_compat_report()), \
                 mock.patch.object(runtime.JsonSourceIndexStore, 'embedding_compatibility', return_value=_fake_compat_report()):
                b0 = _ScriptedBackend(
                    lambda req, _: ProviderOutcome(accepted_items={
                        i: {'translation': '你好 {name}' if len(req['expected_ids']) == 1 else '译文'}
                        for i in req['expected_ids']
                    })
                )
                run0, _ = self._run_initial_renpy(root, prof, b0)
            run0_id = run0['run_id']

            # 1) Single-file source edit: script_a stays reusable, script_b invalidates.
            original_b = file_b.read_text(encoding='utf-8')
            file_b.write_text(original_b.replace('Open gate', 'Open iron gate'), encoding='utf-8')
            plan_file = self._preview_renpy(root, run0_id, prof)
            by_file = {d.file_rel_path: d for d in plan_file.chunk_decisions}
            self.assertTrue(by_file['script_a.rpy'].retrieval_reusable)
            self.assertFalse(by_file['script_b.rpy'].retrieval_reusable)
            self.assertTrue(
                bool(set(by_file['script_b.rpy'].retrieval_reasons) & {'source_file_changed', 'chunk_scope_changed'})
            )
            file_b.write_text(original_b, encoding='utf-8')

            # 2) RAG store change invalidates retrieval with rag_store_changed.
            hist_path = rag_dir / 'history.jsonl'
            orig_hist = hist_path.read_text(encoding='utf-8')
            hist_path.write_text(orig_hist + json.dumps({'id': 'h2', 'source': 'X', 'target': 'Y', 'vector': [0, 1, 0]}) + '\n', encoding='utf-8')
            plan_rag = self._preview_renpy(root, run0_id, prof)
            self.assertEqual(plan_rag.summary_dict()['reusable_retrieval_chunks'], 0)
            self.assertIn('rag_store_changed', plan_rag.dimensions[sdr.DIM_GLOSSARY_AND_CONTEXT].reasons)
            hist_path.write_text(orig_hist, encoding='utf-8')

            # 3) Source Index store change invalidates retrieval with source_index_store_changed.
            seg_path = src_dir / 'source_segments.jsonl'
            orig_seg = seg_path.read_text(encoding='utf-8')
            seg_path.write_text(orig_seg + json.dumps({'id': 's2', 'source': 'Z', 'vector': [0, 0, 1]}) + '\n', encoding='utf-8')
            plan_si = self._preview_renpy(root, run0_id, prof)
            self.assertEqual(plan_si.summary_dict()['reusable_retrieval_chunks'], 0)
            self.assertIn('source_index_store_changed', plan_si.dimensions[sdr.DIM_GLOSSARY_AND_CONTEXT].reasons)
            seg_path.write_text(orig_seg, encoding='utf-8')

            # 4) Run-policy-only change reuses everything WITHOUT opt-in flag.
            plan_pol = self._preview_renpy(
                root, run0_id, prof,
                current_policy=ExecutorPolicy(
                    max_total_attempts_per_run=55,
                    max_elapsed_seconds=7200,
                    attempt_timeout_seconds=240,
                    max_in_flight=4,
                ).to_dict(),
            )
            self.assertFalse(plan_pol.model_change_detected)
            self.assertTrue(plan_pol.dimensions[sdr.DIM_RUN_POLICY].changed)
            self.assertEqual(plan_pol.summary_dict()['reusable_translation_items'], 3)
            self.assertEqual(plan_pol.summary_dict()['reusable_retrieval_chunks'], 2)

    def test_multihop_derivation_preserves_original_attempt_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            p0 = _make_profile('p0', model='demo-a', reasoning_effort='low')
            p1 = _make_profile('p1', model='demo-a', reasoning_effort='medium')
            p2 = _make_profile('p2', model='demo-b', reasoning_effort='high')

            # Run0: accept script_a, split script_b to accept 1 of 2 items.
            def h0(req, _attempt):
                ids = list(req['expected_ids'])
                if len(ids) == 2:
                    return ProviderOutcome(accepted_items={ids[0]: {'translation': '打开大门'}})
                if req['chunk_id'].endswith('--M-'):
                    raise ProviderFailure(ErrorCategory.CONTENT_POLICY, 'stop')
                if 'Close gate' in req['user_prompt']:
                    raise ProviderFailure(ErrorCategory.CONTENT_POLICY, 'stop')
                return ProviderOutcome(accepted_items={ids[0]: {'translation': '你好 {name}'}})

            run0, _ = self._run_initial_renpy(root, p0, _ScriptedBackend(h0))
            run0_store = SyncRunStore(root / 'logs' / 'sync_runs', run0['run_id'])
            orig_attempts = {r['item_id']: r['winner_attempt_id'] for r in run0_store.list_item_results()}
            self.assertEqual(len(orig_attempts), 2)
            r0_hashes = _dir_digests(run0_store.run_dir)

            # Run1: derive with medium effort (still fail remaining item to test 2nd hop).
            def h1(req, _attempt):
                raise ProviderFailure(ErrorCategory.CONTENT_POLICY, 'still blocked')

            run1, e1 = self._derive_renpy(root, run0['run_id'], p1, _ScriptedBackend(h1), reuse_accepted_on_model_change=True)
            self.assertEqual(e1, 0)
            r1_store = SyncRunStore(root / 'logs' / 'sync_runs', run1['run_id'])
            r1_hashes = _dir_digests(r1_store.run_dir)

            # Run2: derive from Run1 with demo-b, finish remaining item.
            b2 = _ScriptedBackend(
                lambda req, _: ProviderOutcome(accepted_items={i: {'translation': '关上大门'} for i in req['expected_ids']})
            )
            run2, e2 = self._derive_renpy(root, run1['run_id'], p2, b2, reuse_accepted_on_model_change=True)
            self.assertEqual(e2, 0)
            self.assertEqual(run2['run_status'], 'completed')
            self.assertEqual(r0_hashes, _dir_digests(run0_store.run_dir))
            self.assertEqual(r1_hashes, _dir_digests(r1_store.run_dir))

            r2_store = SyncRunStore(root / 'logs' / 'sync_runs', run2['run_id'])
            r2_items = {r['item_id']: r for r in r2_store.list_item_results()}
            for item_id, orig_attempt_id in orig_attempts.items():
                row = r2_items[item_id]
                self.assertEqual(row['reused_from_attempt_id'], orig_attempt_id)
                diag = json.loads(row['validation_diagnostics_json'] or '{}')
                prov = diag['reuse_provenance']
                self.assertEqual(prov['origin_run_id'], run0['run_id'])
                self.assertEqual(prov['origin_attempt_id'], orig_attempt_id)
                self.assertEqual(prov['derivation_depth'], 2)

            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, p2)
            with p_rt, p_bind, p_attach:
                checked = batch.check_durable_sync_results(r2_store)
            self.assertEqual(checked['last_check_summary']['writeback_gate']['decision'], 'allow')

    def test_outcome_unknown_and_corrupted_snapshots_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            prof = _make_profile('p0', model='demo-a', reasoning_effort='low')

            # Force one OUTCOME_UNKNOWN request via real dispatched-orphan transition.
            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, prof)
            with (
                p_rt,
                p_bind,
                p_attach,
                mock.patch.object(runtime, 'embed_sync_query_text', return_value=[1.0, 0.0, 0.0]),
                mock.patch.object(runtime.embedding_runtime, 'store_compatibility_report', side_effect=_fake_compat_report),
            ):
                ctx0 = runtime.prepare_sync_translation_execution_context(require_provider=False)
            run_root = root / 'logs' / 'sync_runs'
            run0_id = contracts.build_run_id()
            store0, _ = SyncRunStore.bootstrap(
                run_root,
                run0_id,
                plan=ctx0.plan_build.plan.to_dict(),
                requests=[r.to_dict() for r in ctx0.plan_build.requests],
                executor_policy=ExecutorPolicy(max_total_attempts_per_run=10).to_dict(),
            )
            compat_path = store0.run_dir / sdr.DERIVE_COMPATIBILITY_FILENAME
            compat_path.write_text(canonical_json(ctx0.derive_compatibility_payload()) + '\n', encoding='utf-8')
            store0.put_artifact(
                kind=sdr.DERIVE_COMPATIBILITY_ARTIFACT_KIND,
                relative_path=sdr.DERIVE_COMPATIBILITY_FILENAME,
                sha256_digest=hashlib.sha256(compat_path.read_bytes()).hexdigest(),
                schema_version=sdr.DERIVE_COMPATIBILITY_SCHEMA_VERSION,
            )
            owner = 'test-unknown'
            store0.acquire_lease(owner_token=owner)
            reqs = store0.list_requests()
            req_ok = next(r for r in reqs if len(json.loads(r['expected_ids_json'])) == 1)
            req_unk = next(r for r in reqs if len(json.loads(r['expected_ids_json'])) == 2)
            att_ok = store0.prepare_attempt(request_id=req_ok['request_id'], owner_token=owner, provider='openai', model='demo-a', profile_digest='pd')
            store0.dispatch_attempt(attempt_id=att_ok, owner_token=owner)
            item_ok = json.loads(req_ok['expected_ids_json'])[0]
            store0.record_success(
                attempt_id=att_ok,
                owner_token=owner,
                accepted_items={item_ok: {'translation': '你好 {name}'}},
            )
            att_unk = store0.prepare_attempt(request_id=req_unk['request_id'], owner_token=owner, provider='openai', model='demo-a', profile_digest='pd')
            store0.dispatch_attempt(attempt_id=att_unk, owner_token=owner)
            store0.mark_outcome_unknown(attempt_id=att_unk, owner_token=owner, reason_code='orphaned_after_lease_takeover')
            store0.finalize_run(owner_token=owner)
            store0.release_lease(owner_token=owner)
            preview = self._preview_renpy(root, run0_id, prof)
            self.assertTrue(preview.outcome_unknown_decision_required)
            self.assertEqual(len(preview.outcome_unknown_ids), 2)
            self.assertEqual(preview.to_preview_dict()['outcome_unknown']['in_scope_count'], 2)
            with self.assertRaises(SyncRunError) as conflict:
                self._preview_renpy(root, run0_id, prof, exclude_unknown=True)
            self.assertEqual(conflict.exception.code, ErrorCode.SYNC_RUN_OUTCOME_UNKNOWN)
            retry = self._preview_renpy(root, run0_id, prof, retry_unknown=True)
            self.assertEqual(retry.outcome_unknown_mode, 'retry_unknown')

            # Non-preview derive refuses BEFORE any embedding call.
            with mock.patch.object(batch, '_durable_sync_root_dir', return_value=str(run_root)), \
                 mock.patch.object(batch, '_read_translator_config_object', return_value={}), \
                 mock.patch.object(batch.legacy, 'current_project_engine', return_value='renpy'), \
                 mock.patch.object(runtime, 'embed_sync_query_text', side_effect=AssertionError('must not embed')):
                with self.assertRaises(SyncRunError) as raised:
                    batch._durable_sync_production_service(require_provider=True, derive_from_run_id=run0_id)
            self.assertEqual(raised.exception.code, ErrorCode.SYNC_RUN_OUTCOME_UNKNOWN)

            # Corrupted derive_compatibility.json fails closed with SYNC_RUN_STORAGE_ERROR.
            store = SyncRunStore(run_root, run0_id)
            compat_path = store.run_dir / sdr.DERIVE_COMPATIBILITY_FILENAME
            compat_path.write_text('{"tampered": true}\n', encoding='utf-8')
            with self.assertRaises(SyncRunError) as bad_compat:
                sdr.load_verified_derive_source(store)
            self.assertEqual(bad_compat.exception.code, ErrorCode.SYNC_RUN_STORAGE_ERROR)

            # Corrupted plans.payload_sha256 fails closed.
            with contextlib.closing(sqlite3.connect(store.db_path)) as conn:
                conn.execute('UPDATE plans SET payload_sha256 = ? WHERE run_id = ?', ('deadbeef', run0_id))
                conn.commit()
            with self.assertRaises(SyncRunError) as bad_plan:
                sdr.load_verified_derive_source(store)
            self.assertEqual(bad_plan.exception.code, ErrorCode.SYNC_RUN_STORAGE_ERROR)

    def test_corrupted_request_digest_translation_digest_and_non_terminal_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            prof = _make_profile('p0', model='demo-a', reasoning_effort='low')
            run_root = root / 'logs' / 'sync_runs'

            # 1) Non-terminal source run fails closed with SYNC_RUN_STORAGE_ERROR.
            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, prof)
            with (
                p_rt,
                p_bind,
                p_attach,
                mock.patch.object(runtime, 'embed_sync_query_text', return_value=[1.0, 0.0, 0.0]),
                mock.patch.object(runtime.embedding_runtime, 'store_compatibility_report', side_effect=_fake_compat_report),
            ):
                ctx0 = runtime.prepare_sync_translation_execution_context(require_provider=False)
            live_run_id = contracts.build_run_id()
            live_store, _ = SyncRunStore.bootstrap(
                run_root,
                live_run_id,
                plan=ctx0.plan_build.plan.to_dict(),
                requests=[r.to_dict() for r in ctx0.plan_build.requests],
                executor_policy=ExecutorPolicy(max_total_attempts_per_run=10).to_dict(),
            )
            with self.assertRaises(SyncRunError) as non_term:
                sdr.load_verified_derive_source(live_store)
            self.assertEqual(non_term.exception.code, ErrorCode.SYNC_RUN_STORAGE_ERROR)
            self.assertIn('terminal', str(non_term.exception))

            # 2) Build a completed run to test request & translation digest tampering.
            b0 = _ScriptedBackend(
                lambda req, _: ProviderOutcome(accepted_items={
                    i: {'translation': '你好 {name}' if len(req['expected_ids']) == 1 else '译文'}
                    for i in req['expected_ids']
                })
            )
            run0, _ = self._run_initial_renpy(root, prof, b0)
            store0 = SyncRunStore(run_root, run0['run_id'])

            # Tamper with one item_results.translation_digest -> refused as translation_payload_corrupted.
            items = store0.list_item_results()
            tampered_item_id = items[0]['item_id']
            with contextlib.closing(sqlite3.connect(store0.db_path)) as conn:
                orig_digest = conn.execute(
                    'SELECT translation_digest FROM item_results WHERE run_id = ? AND item_id = ?',
                    (run0['run_id'], tampered_item_id),
                ).fetchone()[0]
                conn.execute(
                    'UPDATE item_results SET translation_digest = ? WHERE run_id = ? AND item_id = ?',
                    ('0' * 64, run0['run_id'], tampered_item_id),
                )
                conn.commit()
            plan_bad_tr = self._preview_renpy(root, run0['run_id'], prof)
            self.assertEqual(plan_bad_tr.summary_dict()['reusable_translation_items'], 2)
            self.assertEqual(plan_bad_tr.summary_dict()['retranslate_items'], 1)
            self.assertEqual(
                plan_bad_tr.reason_counts_dict()['translation'].get('translation_payload_corrupted'),
                1,
            )
            with contextlib.closing(sqlite3.connect(store0.db_path)) as conn:
                conn.execute(
                    'UPDATE item_results SET translation_digest = ? WHERE run_id = ? AND item_id = ?',
                    (orig_digest, run0['run_id'], tampered_item_id),
                )
                conn.commit()

            # Tamper with root requests.payload_sha256 -> load fails closed with SYNC_RUN_STORAGE_ERROR.
            with contextlib.closing(sqlite3.connect(store0.db_path)) as conn:
                conn.execute(
                    'UPDATE requests SET payload_sha256 = ? WHERE run_id = ? AND parent_request_id IS NULL',
                    ('deadbeef', run0['run_id']),
                )
                conn.commit()
            with self.assertRaises(SyncRunError) as bad_req:
                sdr.load_verified_derive_source(store0)
            self.assertEqual(bad_req.exception.code, ErrorCode.SYNC_RUN_STORAGE_ERROR)

    def test_empty_translation_digest_tampered_payload_refused_in_preview_and_derive(self):
        self._check_corrupt_winner('translation_payload_corrupted')

    def test_attempt_from_another_successful_request_is_not_reused(self):
        self._check_corrupt_winner('winner_request_mismatch')

    def test_item_outside_winning_request_scope_is_not_reused(self):
        self._check_corrupt_winner('winner_request_mismatch', wrong_scope=True)

    def _check_corrupt_winner(self, reason, *, wrong_scope=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            prof = _make_profile('p0', model='demo-a', reasoning_effort='low')
            run_root = root / 'logs' / 'sync_runs'

            b0 = _ScriptedBackend(
                lambda req, _: ProviderOutcome(accepted_items={
                    i: {'translation': '你好 {name}' if len(req['expected_ids']) == 1 else '译文'}
                    for i in req['expected_ids']
                })
            )
            run0, _ = self._run_initial_renpy(root, prof, b0)
            run0_id = run0['run_id']
            store0 = SyncRunStore(run_root, run0_id)

            # Corrupt only the single-item request and keep the second root valid.
            items = store0.list_item_results()
            tampered_item_id = next(
                row['item_id']
                for row in items
                if json.loads(row['translation_payload_json']) == '你好 {name}'
            )
            with contextlib.closing(sqlite3.connect(store0.db_path)) as conn:
                if wrong_scope:
                    target = next(row for row in items if row['item_id'] == tampered_item_id)
                    conn.execute(
                        'UPDATE requests SET expected_ids_json = ? WHERE run_id = ? AND request_id = ?',
                        ('[]', run0_id, target['winner_request_id']),
                    )
                elif reason == 'winner_request_mismatch':
                    other = next(row for row in items if row['item_id'] != tampered_item_id)
                    conn.execute(
                        'UPDATE item_results SET winner_attempt_id = ? WHERE run_id = ? AND item_id = ?',
                        (other['winner_attempt_id'], run0_id, tampered_item_id),
                    )
                else:
                    conn.execute(
                        'UPDATE item_results SET translation_payload_json = ?, translation_digest = ? '
                        'WHERE run_id = ? AND item_id = ?',
                        (json.dumps('修改译文 {name}', ensure_ascii=False), '', run0_id, tampered_item_id),
                    )
                conn.commit()

            if wrong_scope:
                # Store integrity rejects a changed scope before high-level preview.
                with self.assertRaises(SyncRunError) as raised:
                    self._preview_renpy(root, run0_id, prof)
                self.assertEqual(raised.exception.code, ErrorCode.SYNC_RUN_STORAGE_ERROR)
                with store0._conn() as conn:
                    winners = sdr.load_winner_rows(conn, run0_id)
                row = next(row for row in winners if row['item_id'] == tampered_item_id)
                self.assertEqual(sdr.verify_winner_translation_payload(row)[3], reason)
                return

            # Preview marks the affected row as corrupted and requiring re-translation.
            preview_plan = self._preview_renpy(root, run0_id, prof)
            self.assertEqual(preview_plan.summary_dict()['reusable_translation_items'], 2)
            self.assertEqual(preview_plan.summary_dict()['retranslate_items'], 1)
            self.assertEqual(
                preview_plan.reason_counts_dict()['translation'].get(reason),
                1,
            )
            decision_a = next(d for d in preview_plan.chunk_decisions if d.file_rel_path == 'script_a.rpy')
            self.assertEqual(decision_a.item_reasons.get(tampered_item_id), reason)

            # Actual derive with reuse_plan refuses to inherit the tampered row and dispatches only it.
            b1 = _ScriptedBackend(
                lambda req, _: ProviderOutcome(accepted_items={i: {'translation': '重新翻译 {name}'} for i in req['expected_ids']})
            )
            run1, e1 = self._derive_renpy(root, run0_id, prof, b1)
            self.assertEqual(e1, 0)
            self.assertEqual(run1['run_status'], 'completed')
            dispatched1 = [i for req in b1.calls for i in req['expected_ids']]
            self.assertEqual(dispatched1, [tampered_item_id])
            store1 = SyncRunStore(run_root, run1['run_id'])
            rows1 = {row['item_id']: row for row in store1.list_item_results()}
            self.assertEqual(json.loads(rows1[tampered_item_id]['translation_payload_json']), '重新翻译 {name}')
            self.assertTrue(rows1[tampered_item_id]['winner_attempt_id'])
            self.assertFalse(rows1[tampered_item_id]['reused_from_run_id'])
            for item_id, row in rows1.items():
                if item_id != tampered_item_id:
                    self.assertEqual(row['reused_from_run_id'], run0_id)

            # Direct SyncRunService.derive(..., reuse_plan=None) and summarize_derive_reuse also fail closed.
            from execution import sync_run_budget as srb

            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, prof)
            with (
                p_rt,
                p_bind,
                p_attach,
                mock.patch.object(runtime, 'embed_sync_query_text', return_value=[1.0, 0.0, 0.0]),
                mock.patch.object(runtime.embedding_runtime, 'store_compatibility_report', side_effect=_fake_compat_report),
            ):
                ctx_direct = runtime.prepare_sync_translation_execution_context(require_provider=False)
                budget_summary = srb.summarize_derive_reuse(
                    store0,
                    ctx_direct.plan_build.requests,
                    reuse_validator=ctx_direct.validate_reused_translation,
                    match_by_id_only=True,
                )
                self.assertEqual(budget_summary.reused_items, 2)
                self.assertEqual(budget_summary.pending_dispatch_items, 1)
                b2 = _ScriptedBackend(
                    lambda req, _: ProviderOutcome(accepted_items={i: {'translation': '直派译文 {name}'} for i in req['expected_ids']})
                )
                service2 = _build_service_for_context(run_root, ctx_direct, b2)
                run2 = service2.derive(run0_id, ctx_direct.plan_build, reuse_plan=None)
            self.assertEqual(run2['run_status'], 'completed')
            dispatched2 = [i for req in b2.calls for i in req['expected_ids']]
            self.assertEqual(dispatched2, [tampered_item_id])
            rows2 = {row['item_id']: row for row in SyncRunStore(run_root, run2['run_id']).list_item_results()}
            self.assertEqual(json.loads(rows2[tampered_item_id]['translation_payload_json']), '直派译文 {name}')
            self.assertTrue(rows2[tampered_item_id]['winner_attempt_id'])
            self.assertFalse(rows2[tampered_item_id]['reused_from_run_id'])

    def test_glossary_scope_protection_revalidation_and_unusable_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            prof = _make_profile('p0', model='demo-a', reasoning_effort='low')
            run_root = root / 'logs' / 'sync_runs'

            b0 = _ScriptedBackend(
                lambda req, _: ProviderOutcome(accepted_items={
                    i: {'translation': '你好 {name}' if len(req['expected_ids']) == 1 else '译文'}
                    for i in req['expected_ids']
                })
            )
            run0, _ = self._run_initial_renpy(root, prof, b0)
            run0_id = run0['run_id']
            store0 = SyncRunStore(run_root, run0_id)

            # 1) Glossary change affecting only script_b.rpy keeps script_a.rpy reusable.
            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, prof)
            with p_rt, p_bind, p_attach, mock.patch.object(
                runtime, 'NORMALIZE_TRANSLATION_MAP', {'Open gate': '开启闸门'},
            ):
                verified = sdr.load_verified_derive_source(store0)
                ctx_g = runtime.prepare_sync_translation_execution_context(require_provider=False, preflight=True)
                plan_g = sdr.analyze_derive_reuse(
                    verified,
                    ctx_g.plan_build,
                    ctx_g.captures,
                    current_config_snapshot=ctx_g.config_snapshot,
                    current_retrieval_dependencies=ctx_g.retrieval_dependencies,
                    reuse_validator=ctx_g.validate_reused_translation,
                    retrieval_enabled=True,
                )
            by_file_g = {d.file_rel_path: d for d in plan_g.chunk_decisions}
            self.assertTrue(by_file_g['script_a.rpy'].retrieval_reusable)
            self.assertTrue(by_file_g['script_a.rpy'].translation_reusable)
            self.assertFalse(by_file_g['script_b.rpy'].retrieval_reusable)
            self.assertIn('glossary_changed', by_file_g['script_b.rpy'].retrieval_reasons)

            # 2) Adapter re-validation failure rejects only the failing item.
            items = store0.list_item_results()
            reject_id = items[0]['item_id']
            verified = sdr.load_verified_derive_source(store0)
            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, prof)
            with p_rt, p_bind, p_attach:
                ctx_v = runtime.prepare_sync_translation_execution_context(require_provider=False, preflight=True)
            plan_v = sdr.analyze_derive_reuse(
                verified,
                ctx_v.plan_build,
                ctx_v.captures,
                current_config_snapshot=ctx_v.config_snapshot,
                current_retrieval_dependencies=ctx_v.retrieval_dependencies,
                reuse_validator=lambda item_id, tr: False if item_id == reject_id else ctx_v.validate_reused_translation(item_id, tr),
                retrieval_enabled=True,
            )
            self.assertEqual(plan_v.summary_dict()['reusable_translation_items'], 2)
            self.assertEqual(plan_v.summary_dict()['retranslate_items'], 1)
            self.assertEqual(plan_v.reason_counts_dict()['translation'].get('adapter_revalidation_failed'), 1)

            # 3) Structure protection version mismatch invalidates with structure_protection_version_changed.
            verified_prot = sdr.load_verified_derive_source(store0)
            patched_roots = {}
            for rid, req in verified_prot.roots_by_id.items():
                meta = copy.deepcopy(dict(req.transport_metadata or {}))
                if structure_protection.KEY in meta and isinstance(meta[structure_protection.KEY], dict):
                    meta[structure_protection.KEY]['version'] = 999
                patched_roots[rid] = translation_plan.TranslationRequest.from_dict({
                    **req.to_dict(),
                    'transport_metadata': meta,
                })
            import dataclasses
            verified_bad_ver = dataclasses.replace(verified_prot, roots_by_id=patched_roots)
            plan_pv = sdr.analyze_derive_reuse(
                verified_bad_ver,
                ctx_v.plan_build,
                ctx_v.captures,
                current_config_snapshot=ctx_v.config_snapshot,
                current_retrieval_dependencies=ctx_v.retrieval_dependencies,
                reuse_validator=ctx_v.validate_reused_translation,
                retrieval_enabled=True,
            )
            self.assertTrue(plan_pv.dimensions[sdr.DIM_STRUCTURE_PROTECTION].changed)
            self.assertIn('structure_protection_version_changed', plan_pv.dimensions[sdr.DIM_STRUCTURE_PROTECTION].reasons)
            self.assertEqual(plan_pv.summary_dict()['reusable_translation_items'], 0)

            # 4) Structure protection mode mismatch invalidates with structure_protection_mode_changed.
            patched_mode_roots = {}
            for rid, req in verified_prot.roots_by_id.items():
                meta = copy.deepcopy(dict(req.transport_metadata or {}))
                meta.pop(structure_protection.KEY, None)
                patched_mode_roots[rid] = translation_plan.TranslationRequest.from_dict({
                    **req.to_dict(),
                    'transport_metadata': meta,
                })
            verified_bad_mode = dataclasses.replace(verified_prot, roots_by_id=patched_mode_roots)
            plan_pm = sdr.analyze_derive_reuse(
                verified_bad_mode,
                ctx_v.plan_build,
                ctx_v.captures,
                current_config_snapshot=ctx_v.config_snapshot,
                current_retrieval_dependencies=ctx_v.retrieval_dependencies,
                reuse_validator=ctx_v.validate_reused_translation,
                retrieval_enabled=True,
            )
            self.assertIn('structure_protection_mode_changed', plan_pm.dimensions[sdr.DIM_STRUCTURE_PROTECTION].reasons)

            # 5) Source retrieval layer marked failed/unusable refuses frozen retrieval reuse.
            patched_ret_roots = {}
            for rid, req in verified_prot.roots_by_id.items():
                asm = copy.deepcopy(dict(req.context_assembly or {}))
                layers = list(asm.get('layers') or [])
                target_layer = None
                for layer in layers:
                    if isinstance(layer, dict) and layer.get('layer') == translation_plan.CONTEXT_LAYER_RETRIEVAL:
                        target_layer = layer
                        break
                if target_layer is None:
                    layers.append({
                        'layer': translation_plan.CONTEXT_LAYER_RETRIEVAL,
                        'diagnostics': {'provider': {'reason': 'retrieval_failed'}},
                    })
                else:
                    diag = dict(target_layer.get('diagnostics') or {})
                    diag['provider'] = {'reason': 'retrieval_failed'}
                    target_layer['diagnostics'] = diag
                asm['layers'] = layers
                patched_ret_roots[rid] = translation_plan.TranslationRequest.from_dict({
                    **req.to_dict(),
                    'context_assembly': asm,
                })
            verified_bad_ret = dataclasses.replace(verified_prot, roots_by_id=patched_ret_roots)
            plan_ret = sdr.analyze_derive_reuse(
                verified_bad_ret,
                ctx_v.plan_build,
                ctx_v.captures,
                current_config_snapshot=ctx_v.config_snapshot,
                current_retrieval_dependencies=ctx_v.retrieval_dependencies,
                reuse_validator=ctx_v.validate_reused_translation,
                retrieval_enabled=True,
            )
            self.assertEqual(plan_ret.summary_dict()['reusable_retrieval_chunks'], 0)
            self.assertIn('source_retrieval_unusable', plan_ret.dimensions[sdr.DIM_GLOSSARY_AND_CONTEXT].reasons)

    def test_split_child_requests_reused_with_origin_attempt_and_budget_deduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            p_low = _make_profile('p_low', model='demo-a', reasoning_effort='low')
            p_high = _make_profile('p_high', model='demo-a', reasoning_effort='high')
            run_root = root / 'logs' / 'sync_runs'

            # Run0: force the 2-item chunk to split into --L and --R via INVALID_STRUCTURED_RESPONSE.
            def split_handler(req, _attempt):
                cid = str(req['chunk_id'])
                ids = list(req['expected_ids'])
                if len(ids) == 2:
                    raise ProviderFailure(ErrorCategory.INVALID_STRUCTURED_RESPONSE, 'bad json')
                if cid.endswith('--L'):
                    return ProviderOutcome(accepted_items={ids[0]: {'translation': '打开大门'}})
                if cid.endswith('--R'):
                    raise ProviderFailure(ErrorCategory.CONTENT_POLICY, 'blocked')
                return ProviderOutcome(accepted_items={ids[0]: {'translation': '你好 {name}'}})

            run0, _ = self._run_initial_renpy(root, p_low, _ScriptedBackend(split_handler))
            run0_id = run0['run_id']
            store0 = SyncRunStore(run_root, run0_id)
            split_winners = [
                r for r in store0.list_item_results()
                if r['winner_request_id'].endswith('--L')
            ]
            self.assertEqual(len(split_winners), 1)
            left_item_id = split_winners[0]['item_id']
            left_attempt_id = split_winners[0]['winner_attempt_id']

            # Preview with model change + opt-in.
            preview_opt = self._preview_renpy(root, run0_id, p_high, reuse_accepted_on_model_change=True)
            self.assertEqual(preview_opt.summary_dict()['reusable_translation_items'], 2)
            self.assertEqual(preview_opt.summary_dict()['retranslate_items'], 1)
            self.assertEqual(preview_opt.summary_dict()['reusable_retrieval_chunks'], 2)
            self.assertEqual(preview_opt.summary_dict()['estimated_new_embedding_chunks'], 0)

            # Budget preflight deducts reused chunks: tight budget=1 allows opt-in derive (1 chunk left).
            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, p_high)
            with p_rt, p_bind, p_attach:
                ctx_h = runtime.prepare_sync_translation_execution_context(require_provider=False, preflight=True)
                budget_opt = batch._evaluate_durable_sync_budget(
                    config={'sync': {'max_total_attempts_per_run': 1}},
                    engine='renpy',
                    requests=ctx_h.plan_build.requests,
                    profile_model=p_high.model,
                    profile_provider=p_high.provider,
                    sync_runs_dir=run_root,
                    max_total_attempts_override=1,
                    derive_from_run_id=run0_id,
                    reuse_summary_override=preview_opt.to_derive_reuse_summary(),
                )
            self.assertFalse(budget_opt.blocked)
            self.assertEqual(budget_opt.payload['reused_items'], 2)
            self.assertEqual(budget_opt.payload['pending_dispatch_items'], 1)

            # Budget without opt-in must reject max_total_attempts=1 because 2 chunks need dispatch.
            preview_no_opt = self._preview_renpy(root, run0_id, p_high, reuse_accepted_on_model_change=False)
            with p_rt, p_bind, p_attach:
                budget_no_opt = batch._evaluate_durable_sync_budget(
                    config={'sync': {'max_total_attempts_per_run': 1}},
                    engine='renpy',
                    requests=ctx_h.plan_build.requests,
                    profile_model=p_high.model,
                    profile_provider=p_high.provider,
                    sync_runs_dir=run_root,
                    max_total_attempts_override=1,
                    derive_from_run_id=run0_id,
                    reuse_summary_override=preview_no_opt.to_derive_reuse_summary(),
                )
            self.assertTrue(budget_no_opt.blocked)

            # Execute derive WITH opt-in: 0 new embeddings, only --R item dispatched, --L attempt preserved.
            b1 = _ScriptedBackend(
                lambda req, _: ProviderOutcome(accepted_items={i: {'translation': '关上大门'} for i in req['expected_ids']})
            )
            run1, e1 = self._derive_renpy(root, run0_id, p_high, b1, reuse_accepted_on_model_change=True)
            self.assertEqual(e1, 0)
            self.assertEqual(run1['run_status'], 'completed')
            dispatched = [i for req in b1.calls for i in req['expected_ids']]
            self.assertEqual(len(dispatched), 1)
            self.assertNotIn(left_item_id, dispatched)

            store1 = SyncRunStore(run_root, run1['run_id'])
            r1_items = {r['item_id']: r for r in store1.list_item_results()}
            self.assertEqual(r1_items[left_item_id]['reused_from_run_id'], run0_id)
            self.assertEqual(r1_items[left_item_id]['reused_from_attempt_id'], left_attempt_id)
            reused_ids = {r['item_id'] for r in store1.list_item_results() if r['reused_from_run_id'] == run0_id}
            new_ids = {r['item_id'] for r in store1.list_item_results() if r['winner_attempt_id']}
            self.assertEqual(reused_ids & new_ids, set())
            self.assertEqual(new_ids, set(dispatched))
            self.assertEqual(len(reused_ids | new_ids), 3)

    def test_sugarcube_model_change_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            req_id = 'sc-req-1'
            plan = {
                'schema_version': 1,
                'plan_id': 'sugarcube:abc',
                'run_id': '',
                'source_identity': {'engine': 'sugarcube', 'file_digests': {'index.html': 'aaa'}},
                'config_fingerprint': 'cfg1',
                'model_profile_snapshot': _make_profile('p0', model='demo-a', reasoning_effort='low').to_manifest_dict(),
                'execution_strategy': 'sync',
                'chunk_policy': {'max_items': 10, 'max_chars': 1000},
                'context_policy': {'prompt_version': 3, 'request_grouping': 'file_order'},
                'chunks': [{
                    'chunk_id': 'c1',
                    'chunk_index': 1,
                    'file_rel_path': 'index.html',
                    'file_path': str(root / 'index.html'),
                    'line_numbers': [1],
                    'unit_ids': ['u1'],
                    'source_char_count': 5,
                    'context_window_spec': {},
                }],
                'request_summaries': [],
                'artifacts': {},
                'plan_fingerprint': '',
            }
            plan = translation_plan.refresh_plan_fingerprint(plan)
            req = {
                'request_id': req_id,
                'plan_id': plan['plan_id'],
                'chunk_id': 'c1',
                'system_instruction': 'Translate SugarCube',
                'user_prompt': canonical_json({'passage_id': 'p1', 'expected_ids': ['u1'], 'targets': [{'occurrence_id': 'u1', 'text': 'Go'}], 'context': [], 'references': []}),
                'response_schema': {'type': 'object'},
                'expected_ids': ['u1'],
                'capability_requirements': {},
                'generation_config': {'temperature': 0.0, 'max_output_tokens': 256},
                'transport_metadata': {},
                'context_assembly': {},
                'prompt_fingerprint': 'pf',
                'request_fingerprint': 'rf',
            }
            service = SyncRunService(
                root / 'runs',
                backend_factory=lambda _: _ScriptedBackend(
                    lambda r, _: ProviderOutcome(accepted_items={'u1': {'translation': '出发'}})
                ),
                derived_builder_factory=lambda _: (lambda *a, **k: {}),
            )
            started = service.start({'plan': plan, 'requests': [req]})
            verified = sdr.load_verified_derive_source(SyncRunStore(root / 'runs', started['run_id']))

            new_plan = copy.deepcopy(plan)
            new_plan['model_profile_snapshot'] = _make_profile('p1', model='demo-a', reasoning_effort='high').to_manifest_dict()
            new_plan = translation_plan.refresh_plan_fingerprint(new_plan)
            new_req = translation_plan.TranslationRequest.from_dict({**req, 'request_id': 'sc-req-2'})
            pb = SimpleNamespace(plan=new_plan, requests=[new_req])

            without_opt = sdr.analyze_sugarcube_derive_reuse(
                verified, pb, reuse_validator=lambda _i, _t: True, reuse_accepted_on_model_change=False,
            )
            self.assertTrue(without_opt.model_change_detected)
            self.assertEqual(without_opt.summary_dict()['opt_in_reusable_translation_items'], 1)
            self.assertEqual(without_opt.summary_dict()['reusable_translation_items'], 0)

            with_opt = sdr.analyze_sugarcube_derive_reuse(
                verified, pb, reuse_validator=lambda _i, _t: True, reuse_accepted_on_model_change=True,
            )
            self.assertEqual(with_opt.summary_dict()['reusable_translation_items'], 1)
            self.assertFalse(with_opt.retrieval_enabled)

    def test_mv_material_compare_ignores_config_digest_and_tracks_context_metadata(self):
        src_id = {
            'engine': 'rpgmaker_mv',
            'material_identity': {
                'source_root': '/src',
                'target_root': '/dst',
                'support_window_digest': 'w1',
                'adapter_behavior_digest': 'b1',
                'display_fields': [],
                'preprocessing_contract_version': 1,
                'config_digest': 'old-cfg-with-old-model',
                'context_metadata_digest': 'meta-1',
                'reviewed_history_digest': 'hist-1',
                'source_files': {'Map001.json': 'aaa', 'Map002.json': 'bbb'},
                'target_files': {'Map001.json': '111', 'Map002.json': '222'},
            },
        }
        cur_id = copy.deepcopy(src_id)
        cur_id['material_identity']['config_digest'] = 'new-cfg-with-new-effort'
        src_r, ret_r, fc, tc = sdr._compare_mv_material(src_id, cur_id, source_index_enabled=True)
        self.assertEqual(src_r, [])
        self.assertEqual(ret_r, [])
        self.assertFalse(any(fc.values()))
        self.assertFalse(any(tc.values()))

        cur_id['material_identity']['context_metadata_digest'] = 'meta-2'
        src_r, ret_r, _fc, _tc = sdr._compare_mv_material(src_id, cur_id, source_index_enabled=False)
        self.assertEqual(src_r, [])
        self.assertEqual(ret_r, ['mv_context_metadata_changed'])

        cur_id['material_identity']['context_metadata_digest'] = 'meta-1'
        cur_id['material_identity']['reviewed_history_digest'] = 'hist-2'
        src_r, ret_r, _fc, _tc = sdr._compare_mv_material(src_id, cur_id, source_index_enabled=False)
        self.assertEqual(ret_r, ['mv_reviewed_history_changed'])

    def test_non_injectable_published_brief_reuses_and_unavailable_fp_fails_closed(self):
        from functools import partial
        from quality_review import project_analysis

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch(__name__ + '._renpy_runtime_patches', partial(_renpy_runtime_patches, analysis_enabled=True)),
            mock.patch.object(project_analysis, 'compute_current_project_analysis_fingerprint', return_value='fp-1'),
            mock.patch.object(
                project_analysis,
                'load_injectable_project_context',
                return_value={'injectable': False, 'reason': 'brief_not_published:missing', 'text': ''},
            ),
        ):
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            profile = _make_profile('p0', model='demo-a', reasoning_effort='low')
            backend = _ScriptedBackend(lambda req, _: ProviderOutcome(accepted_items={
                i: {'translation': '你好 {name}' if len(req['expected_ids']) == 1 else '译文'}
                for i in req['expected_ids']
            }))
            run, _ = self._run_initial_renpy(root, profile, backend)

            # Both source and current have no injectable brief (legitimate skip) -> clean reuse.
            preview_ok = self._preview_renpy(root, run['run_id'], profile)
            self.assertEqual(preview_ok.summary_dict()['reusable_retrieval_chunks'], 2)
            self.assertEqual(preview_ok.summary_dict()['reusable_translation_items'], 3)
            self.assertNotIn(
                'project_analysis_changed',
                preview_ok.dimensions[sdr.DIM_GLOSSARY_AND_CONTEXT].reasons,
            )

            # source_fingerprint_unavailable must fail closed with project_analysis_changed.
            with mock.patch.object(project_analysis, 'compute_current_project_analysis_fingerprint', return_value=''):
                preview_fail = self._preview_renpy(root, run['run_id'], profile)
            self.assertEqual(preview_fail.summary_dict()['reusable_retrieval_chunks'], 0)
            self.assertEqual(preview_fail.summary_dict()['reusable_translation_items'], 0)
            self.assertIn(
                'project_analysis_changed',
                preview_fail.dimensions[sdr.DIM_GLOSSARY_AND_CONTEXT].reasons,
            )
            for decision in preview_fail.chunk_decisions:
                self.assertIn('project_analysis_changed', decision.retrieval_reasons)

    def test_preserve_terms_change_with_unchanged_macro_setting_reports_glossary_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_renpy_two_files(root)
            _seed_stores(root)
            profile = _make_profile('p0', model='demo-a', reasoning_effort='low')
            run_root = root / 'logs' / 'sync_runs'
            macro_text = 'Setting: Fantasy adventure tone.'
            macro_fp = hashlib.sha256(macro_text.encode('utf-8')).hexdigest()

            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, profile)
            with (
                p_rt,
                p_bind,
                p_attach,
                mock.patch.object(runtime, 'SYNC_MACRO_SETTING', macro_text),
                mock.patch.object(runtime, 'SYNC_MACRO_FINGERPRINT', macro_fp),
                mock.patch.object(runtime, 'PRESERVE_TERMS', ['Hero']),
                mock.patch.object(runtime, 'embed_sync_query_text', return_value=[1.0, 0.0, 0.0]),
                mock.patch.object(runtime.embedding_runtime, 'store_compatibility_report', side_effect=_fake_compat_report),
            ):
                ctx0 = runtime.prepare_sync_translation_execution_context(require_provider=False)
                backend = _ScriptedBackend(lambda req, _: ProviderOutcome(accepted_items={
                    i: {'translation': '你好 {name}' if len(req['expected_ids']) == 1 else '译文'}
                    for i in req['expected_ids']
                }))
                service = _build_service_for_context(run_root, ctx0, backend)
                run0 = service.start(ctx0.plan_build)

            store0 = SyncRunStore(run_root, run0['run_id'])
            verified = sdr.load_verified_derive_source(store0)
            p_rt, p_bind, p_attach = _renpy_runtime_patches(root, profile)
            with (
                p_rt,
                p_bind,
                p_attach,
                mock.patch.object(runtime, 'SYNC_MACRO_SETTING', macro_text),
                mock.patch.object(runtime, 'SYNC_MACRO_FINGERPRINT', macro_fp),
                mock.patch.object(runtime, 'PRESERVE_TERMS', ['Hero', 'Gatekeeper']),
            ):
                ctx1 = runtime.prepare_sync_translation_execution_context(require_provider=False, preflight=True)
                preview = sdr.analyze_derive_reuse(
                    verified,
                    ctx1.plan_build,
                    ctx1.captures,
                    current_config_snapshot=ctx1.config_snapshot,
                    current_retrieval_dependencies=ctx1.retrieval_dependencies,
                    reuse_validator=ctx1.validate_reused_translation,
                    retrieval_enabled=True,
                )

            self.assertIn('glossary_changed', preview.dimensions[sdr.DIM_GLOSSARY_AND_CONTEXT].reasons)
            self.assertNotIn('macro_setting_changed', preview.dimensions[sdr.DIM_GLOSSARY_AND_CONTEXT].reasons)
            for decision in preview.chunk_decisions:
                self.assertIn('glossary_changed', decision.retrieval_reasons)
                self.assertNotIn('macro_setting_changed', decision.retrieval_reasons)


if __name__ == '__main__':
    unittest.main()
