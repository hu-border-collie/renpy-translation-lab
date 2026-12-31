# -*- coding: utf-8 -*-
"""Shared compatibility analysis and frozen-context reuse for ``sync-derive`` (#746).

This module is the single source of truth used by CLI (``sync-derive``,
``sync-derive --preview``, ``translate-preflight --derive-from``),
:mod:`execution.sync_run_service`, :mod:`execution.sync_run_budget`,
:mod:`translator_runtime`, :mod:`execution.sugarcube_sync`, and the GUI.

It deliberately keeps ``sync-resume`` strictness untouched: resume continues
to require exact plan/profile/config/source/request identity.  ``sync-derive``
always creates a new run and never mutates the source run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from execution import sync_run_contracts as contracts
from execution.sync_run_contracts import (
    AttemptStatus,
    ErrorCode,
    RequestStatus,
    RunStatus,
    SyncRunError,
    canonical_json,
    sha256_hex,
)
from foundation.atomic_io import file_sha256
from quality_review import structure_protection, translation_core, translation_plan


#: Optional run artifact written for new Ren'Py / MV durable runs so later
#: derivations can prove retrieval-dependency compatibility without guessing.
DERIVE_COMPATIBILITY_ARTIFACT_KIND = 'derive_compatibility_json'
DERIVE_COMPATIBILITY_FILENAME = 'derive_compatibility.json'
DERIVE_COMPATIBILITY_SCHEMA_VERSION = 1

# Five compatibility layers separated by #746.
DIM_SOURCE_AND_TEXT = 'source_and_text'
DIM_STRUCTURE_PROTECTION = 'structure_protection'
DIM_GLOSSARY_AND_CONTEXT = 'glossary_and_context'
DIM_MODEL_AND_PARAMS = 'model_and_params'
DIM_RUN_POLICY = 'run_policy'

COMPATIBILITY_DIMENSIONS = (
    DIM_SOURCE_AND_TEXT,
    DIM_STRUCTURE_PROTECTION,
    DIM_GLOSSARY_AND_CONTEXT,
    DIM_MODEL_AND_PARAMS,
    DIM_RUN_POLICY,
)

DIMENSION_LABELS_ZH = {
    DIM_SOURCE_AND_TEXT: '源位置与原文',
    DIM_STRUCTURE_PROTECTION: '结构保护',
    DIM_GLOSSARY_AND_CONTEXT: '术语与上下文',
    DIM_MODEL_AND_PARAMS: '模型与参数',
    DIM_RUN_POLICY: '运行策略',
}

_REASON_LABELS_ZH = {
    'profile_changed': '模型 Profile 已变更',
    'adapter_changed': 'Provider 适配器已变更',
    'provider_changed': 'Provider 已变更',
    'model_changed': '模型已变更',
    'reasoning_effort_changed': '推理强度已变更',
    'thinking_config_changed': '思考配置已变更',
    'model_params_changed': '模型参数已变更',
    'generation_config_changed': '生成参数已变更',
    'timeout_changed': '单请求超时已变更',
    'max_total_attempts_changed': '整轮尝试上限已变更',
    'max_elapsed_seconds_changed': '整轮运行时限已变更',
    'max_in_flight_changed': '并发上限已变更',
    'engine_changed': '引擎已变更',
    'adapter_version_changed': '适配器版本已变更',
    'target_language_changed': '目标语言已变更',
    'mv_material_changed': 'MV 基础材料或支持窗口已变更',
    'mv_context_metadata_changed': 'MV 上下文元数据已变更',
    'mv_reviewed_history_changed': 'MV 已审阅历史语料已变更',
    'source_file_changed': '源文件已变更',
    'source_text_changed': '待译原文或说话者已变更',
    'chunk_scope_changed': '分块范围或待译 ID 列表已变更',
    'local_context_changed': '本地前后文已变更',
    'local_context_policy_changed': '本地前后文窗口策略已变更',
    'structure_protection_mode_changed': '结构保护开关已变更',
    'structure_protection_version_changed': '结构保护版本已变更',
    'structure_protection_mapping_changed': '结构保护映射已变更',
    'glossary_changed': '命中术语已变更',
    'glossary_matching_version_changed': '术语匹配规则版本已变更',
    'macro_setting_changed': '宏设定已变更',
    'retrieval_policy_changed': '检索策略已变更',
    'embedding_config_changed': 'Embedding 配置已变更',
    'rag_store_changed': '历史 RAG 库已变更',
    'source_index_store_changed': '原文索引库已变更',
    'story_memory_graph_changed': '剧情记忆图谱已变更',
    'project_analysis_changed': '已发布项目分析已变更',
    'context_refresh_requested': '已显式禁用冻结上下文复用',
    'retrieval_compatibility_unprovable': '旧运行缺少兼容清单，无法核对检索依赖',
    'source_retrieval_unusable': '源运行冻结检索层包含失败或不可用状态',
    'model_change_reuse_not_opted_in': '模型或推理强度已变更，尚未显式勾选沿用已验收译文',
    'not_accepted_in_source': '源运行未验收该条目',
    'outcome_unknown_retry': '已确认重试 outcome_unknown 条目',
    'translation_payload_corrupted': '源运行译文载荷或摘要损坏',
    'winner_request_mismatch': '译文条目或成功尝试与获胜请求不匹配',
    'winner_attempt_not_succeeded': '源运行 winner attempt 非 succeeded',
    'adapter_revalidation_failed': '未通过当前适配器复验',
    'source_plan_invalid': '源运行计划或请求校验失败',
}

_UNUSABLE_RETRIEVAL_REASONS = frozenset({
    'rebuild_store',
    'preflight_skipped',
    'retrieval_failed',
})

_MODEL_POLICY_ONLY_KEYS = frozenset({
    'timeout',
})

_RETRIEVAL_POLICY_KEYS = (
    'history_char_limit',
    'source_index_char_limit',
    'story_char_limit',
    'analysis_char_limit',
    'include_source_text',
    'include_translation_memory',
    'story_block_suffix',
    'total_char_limit',
)

_LOCAL_CONTEXT_POLICY_KEYS = (
    'local_context_before',
    'local_context_after',
)


def reason_label(reason: str) -> str:
    """Return a concise localized label for a stable derive reason code."""
    return _REASON_LABELS_ZH.get(str(reason), str(reason))


def hash_store_files(store_dir: str | Path | None, filenames: Sequence[str]) -> dict[str, Any]:
    """Compute a read-only, lock-free streaming SHA-256 summary for store files."""
    if not store_dir:
        return {'exists': False, 'files': {}, 'digest': ''}
    base = Path(store_dir)
    if not base.is_dir():
        return {'exists': False, 'files': {}, 'digest': ''}
    files: dict[str, str] = {}
    for name in sorted(filenames):
        path = base / name
        if path.is_file():
            try:
                h = hashlib.sha256()
                with path.open('rb') as handle:
                    while True:
                        chunk = handle.read(65536)
                        if not chunk:
                            break
                        h.update(chunk)
                files[name] = h.hexdigest()
            except OSError:
                files[name] = 'unreadable'
        else:
            files[name] = 'missing'
    digest = sha256_hex(canonical_json(files))
    return {'exists': any(v not in {'missing', 'unreadable'} for v in files.values()), 'files': files, 'digest': digest}


def _dedupe_reasons(reasons: Sequence[str]) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for item in reasons:
        text = str(item or '').strip()
        if text and text not in seen:
            seen.add(text)
            ordered.append(text)
    return tuple(ordered)


def _as_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _strip_profile_for_model_compare(profile: Mapping[str, Any] | None) -> dict[str, Any]:
    copied = dict(profile or {})
    copied.pop('embedding_profile_id', None)
    return copied


def _extract_reasoning_effort(profile: Mapping[str, Any] | None) -> Any:
    params = (profile or {}).get('params')
    if not isinstance(params, Mapping):
        return None
    return params.get('reasoning_effort')


def _extract_thinking_config(profile: Mapping[str, Any] | None) -> dict[str, Any]:
    params = (profile or {}).get('params')
    if not isinstance(params, Mapping):
        return {}
    return {
        k: params[k]
        for k in ('thinking_level', 'thinking_config')
        if k in params
    }


def _extract_other_model_params(profile: Mapping[str, Any] | None) -> dict[str, Any]:
    params = (profile or {}).get('params')
    if not isinstance(params, Mapping):
        return {}
    return {
        k: v
        for k, v in params.items()
        if k not in {'reasoning_effort', 'thinking_level', 'thinking_config'}
    }


def _compare_model_and_params(
    src_profile: Mapping[str, Any],
    cur_profile: Mapping[str, Any],
    src_gen: Mapping[str, Any],
    cur_gen: Mapping[str, Any],
) -> tuple[DimensionComparison, dict[str, Any]]:
    reasons: list[str] = []
    details: dict[str, Any] = {}
    src_p = _strip_profile_for_model_compare(src_profile)
    cur_p = _strip_profile_for_model_compare(cur_profile)

    if str(src_p.get('id') or '') != str(cur_p.get('id') or ''):
        reasons.append('profile_changed')
        details['profile_id'] = {'source': src_p.get('id') or '', 'current': cur_p.get('id') or ''}
    if str(src_p.get('adapter') or '') != str(cur_p.get('adapter') or ''):
        reasons.append('adapter_changed')
        details['adapter'] = {'source': src_p.get('adapter') or '', 'current': cur_p.get('adapter') or ''}
    if str(src_p.get('provider') or '') != str(cur_p.get('provider') or ''):
        reasons.append('provider_changed')
        details['provider'] = {'source': src_p.get('provider') or '', 'current': cur_p.get('provider') or ''}
    src_model = str(src_p.get('model') or src_p.get('model_name') or '')
    cur_model = str(cur_p.get('model') or cur_p.get('model_name') or '')
    if src_model != cur_model or list(src_p.get('models') or ()) != list(cur_p.get('models') or ()):
        reasons.append('model_changed')
        details['model'] = {'source': src_model, 'current': cur_model}

    src_effort = _extract_reasoning_effort(src_p)
    cur_effort = _extract_reasoning_effort(cur_p)
    if canonical_json(src_effort) != canonical_json(cur_effort):
        reasons.append('reasoning_effort_changed')
        details['reasoning_effort'] = {'source': src_effort, 'current': cur_effort}

    src_thinking = _extract_thinking_config(src_p)
    cur_thinking = _extract_thinking_config(cur_p)
    if canonical_json(src_thinking) != canonical_json(cur_thinking):
        reasons.append('thinking_config_changed')
        details['thinking_config'] = {'source': src_thinking, 'current': cur_thinking}

    src_other_params = _extract_other_model_params(src_p)
    cur_other_params = _extract_other_model_params(cur_p)
    other_profile_fields_changed = False
    for key in ('base_url', 'extra_headers', 'capability_overrides', 'credential_ref', 'label'):
        if key == 'label':
            continue
        if canonical_json(src_p.get(key)) != canonical_json(cur_p.get(key)):
            other_profile_fields_changed = True
            break
    if other_profile_fields_changed or canonical_json(src_other_params) != canonical_json(cur_other_params):
        reasons.append('model_params_changed')

    src_gen_model = {k: v for k, v in dict(src_gen or {}).items() if k not in _MODEL_POLICY_ONLY_KEYS}
    cur_gen_model = {k: v for k, v in dict(cur_gen or {}).items() if k not in _MODEL_POLICY_ONLY_KEYS}
    if canonical_json(src_gen_model) != canonical_json(cur_gen_model):
        reasons.append('generation_config_changed')
        changed_keys = sorted(
            k for k in (set(src_gen_model) | set(cur_gen_model))
            if canonical_json(src_gen_model.get(k)) != canonical_json(cur_gen_model.get(k))
        )
        details['generation_config_keys'] = changed_keys

    summary = {
        'source': {
            'profile_id': str(src_p.get('id') or ''),
            'adapter': str(src_p.get('adapter') or ''),
            'provider': str(src_p.get('provider') or ''),
            'model': src_model,
            'reasoning_effort': src_effort,
        },
        'current': {
            'profile_id': str(cur_p.get('id') or ''),
            'adapter': str(cur_p.get('adapter') or ''),
            'provider': str(cur_p.get('provider') or ''),
            'model': cur_model,
            'reasoning_effort': cur_effort,
        },
    }
    return DimensionComparison(
        changed=bool(reasons),
        reasons=_dedupe_reasons(reasons),
        details=details,
    ), summary


def _compare_run_policy(
    src_policy: Mapping[str, Any] | None,
    cur_policy: Mapping[str, Any] | None,
    src_gen: Mapping[str, Any] | None,
    cur_gen: Mapping[str, Any] | None,
) -> DimensionComparison:
    reasons: list[str] = []
    details: dict[str, Any] = {}
    sp = dict(src_policy or {})
    cp = dict(cur_policy or {})

    src_timeout = _as_float_or_none(sp.get('attempt_timeout_seconds'))
    cur_timeout = _as_float_or_none(cp.get('attempt_timeout_seconds'))
    if src_timeout is None:
        src_timeout = _as_float_or_none((src_gen or {}).get('timeout'))
    if cur_timeout is None:
        cur_timeout = _as_float_or_none((cur_gen or {}).get('timeout'))
    if src_timeout is not None and cur_timeout is not None and src_timeout != cur_timeout:
        reasons.append('timeout_changed')
        details['timeout_seconds'] = {'source': src_timeout, 'current': cur_timeout}

    for key, reason in (
        ('max_total_attempts_per_run', 'max_total_attempts_changed'),
        ('max_elapsed_seconds', 'max_elapsed_seconds_changed'),
        ('max_in_flight', 'max_in_flight_changed'),
    ):
        sv = _as_int_or_none(sp.get(key))
        cv = _as_int_or_none(cp.get(key))
        if sv is not None and cv is not None and sv != cv:
            reasons.append(reason)
            details[key] = {'source': sv, 'current': cv}

    return DimensionComparison(
        changed=bool(reasons),
        reasons=_dedupe_reasons(reasons),
        details=details,
    )


@dataclass(frozen=True)
class DimensionComparison:
    """Comparison summary for one of the five #746 compatibility layers."""

    changed: bool
    reasons: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            'changed': bool(self.changed),
            'status': 'changed' if self.changed else 'unchanged',
            'reasons': list(self.reasons),
            'details': dict(self.details),
        }


@dataclass(frozen=True)
class VerifiedWinner:
    """One verified accepted winner from the source durable run."""

    item_id: str
    root_request_id: str
    winner_request_id: str
    winner_attempt_id: str
    reused_from_run_id: str
    reused_from_attempt_id: str
    translation: Any
    translation_digest: str
    validation_diagnostics: dict[str, Any]
    origin_run_id: str
    origin_attempt_id: str
    origin_request_id: str
    derivation_depth: int
    valid: bool
    invalid_reason: str = ''


@dataclass(frozen=True)
class VerifiedDeriveSource:
    """Integrity-verified read-only view of a terminal durable Sync run."""

    run_id: str
    run_status: str
    plan: dict[str, Any]
    policy: dict[str, Any]
    roots_by_id: dict[str, translation_plan.TranslationRequest]
    chunks_by_id: dict[str, dict[str, Any]]
    root_id_by_expected_ids: dict[tuple[str, ...], str]
    duplicate_expected_ids: frozenset[tuple[str, ...]]
    compatibility_manifest: dict[str, Any] | None
    outcome_unknown_ids: frozenset[str]
    winners_by_root: dict[str, dict[str, VerifiedWinner]]
    sample_generation_config: dict[str, Any]


@dataclass(frozen=True)
class ChunkDeriveDecision:
    """Reuse and invalidation decision for one chunk in the current plan."""

    chunk_id: str
    file_rel_path: str
    current_request_id: str
    source_root_request_id: str
    expected_ids: tuple[str, ...]
    retrieval_reusable: bool
    retrieval_reasons: tuple[str, ...]
    frozen_retrieval_text: str
    frozen_analysis_text: str
    frozen_retrieval_diagnostics: dict[str, Any]
    frozen_analysis_diagnostics: dict[str, Any]
    frozen_legacy_glossary_matching: bool
    translation_content_compatible: bool
    translation_reusable: bool
    translation_blocked_reasons: tuple[str, ...]
    reusable_item_ids: tuple[str, ...]
    opt_in_reusable_item_ids: tuple[str, ...]
    retranslate_item_ids: tuple[str, ...]
    item_reasons: dict[str, str]

    def __post_init__(self) -> None:
        expected = set(self.expected_ids)
        reused = set(self.reusable_item_ids)
        retranslate = set(self.retranslate_item_ids)
        if reused & retranslate:
            raise ValueError(
                f'derive chunk decision overlap in {self.chunk_id}: {sorted(reused & retranslate)}'
            )
        if (reused | retranslate) != expected:
            missing = sorted(expected - (reused | retranslate))
            extra = sorted((reused | retranslate) - expected)
            raise ValueError(
                f'derive chunk decision coverage mismatch in {self.chunk_id}: '
                f'missing={missing}, extra={extra}'
            )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            'chunk_id': self.chunk_id,
            'file_rel_path': self.file_rel_path,
            'current_request_id': self.current_request_id,
            'source_root_request_id': self.source_root_request_id,
            'expected_count': len(self.expected_ids),
            'retrieval_reusable': self.retrieval_reusable,
            'retrieval_reasons': list(self.retrieval_reasons),
            'translation_content_compatible': self.translation_content_compatible,
            'translation_reusable': self.translation_reusable,
            'translation_blocked_reasons': list(self.translation_blocked_reasons),
            'reusable_item_count': len(self.reusable_item_ids),
            'opt_in_reusable_item_count': len(self.opt_in_reusable_item_ids),
            'retranslate_item_count': len(self.retranslate_item_ids),
            'reason_counts': _count_values(self.item_reasons.values()),
        }


def _count_values(values: Sequence[str] | Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in values:
        key = str(item or '').strip()
        if not key:
            continue
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


@dataclass(frozen=True)
class DeriveReusePlan:
    """Complete read-only compatibility and reuse plan for one ``sync-derive``."""

    source_run_id: str
    engine: str
    reuse_accepted_on_model_change: bool
    reuse_frozen_context: bool
    retry_unknown: bool
    exclude_unknown: bool
    retrieval_enabled: bool
    model_change_detected: bool
    model_comparison: dict[str, Any]
    dimensions: dict[str, DimensionComparison]
    outcome_unknown_ids: tuple[str, ...]
    outcome_unknown_decision_required: bool
    outcome_unknown_mode: str
    chunk_decisions: tuple[ChunkDeriveDecision, ...]
    source_has_compatibility_manifest: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def unknown_in_scope(self) -> tuple[str, ...]:
        """Unknown outcomes that the current scope must omit for exclusion."""
        if not self.outcome_unknown_ids:
            return ()
        current = {item for d in self.chunk_decisions for item in d.expected_ids}
        return tuple(sorted(current.intersection(self.outcome_unknown_ids)))

    def decision_for_request(
        self,
        request_id: str,
        expected_ids: Sequence[str] | None = None,
    ) -> ChunkDeriveDecision | None:
        rid = str(request_id or '')
        for decision in self.chunk_decisions:
            if decision.current_request_id == rid:
                if expected_ids is None or list(decision.expected_ids) == [str(x) for x in expected_ids]:
                    return decision
        if expected_ids is not None:
            target = tuple(str(x) for x in expected_ids)
            matches = [d for d in self.chunk_decisions if d.expected_ids == target]
            if len(matches) == 1:
                return matches[0]
        return None

    def decision_for_chunk(
        self,
        chunk_id: str,
        expected_ids: Sequence[str] | None = None,
    ) -> ChunkDeriveDecision | None:
        cid = str(chunk_id or '')
        for decision in self.chunk_decisions:
            if decision.chunk_id == cid:
                if expected_ids is None or list(decision.expected_ids) == [str(x) for x in expected_ids]:
                    return decision
        if expected_ids is not None:
            target = tuple(str(x) for x in expected_ids)
            matches = [d for d in self.chunk_decisions if d.expected_ids == target]
            if len(matches) == 1:
                return matches[0]
        return None

    def re_retrieve_chunk_ids(self) -> set[str]:
        if not self.retrieval_enabled:
            return set()
        return {
            decision.chunk_id
            for decision in self.chunk_decisions
            if not decision.retrieval_reusable
        }

    def summary_dict(self) -> dict[str, Any]:
        total_chunks = len(self.chunk_decisions)
        total_items = sum(len(d.expected_ids) for d in self.chunk_decisions)
        reusable_items = sum(len(d.reusable_item_ids) for d in self.chunk_decisions)
        opt_in_items = sum(len(d.opt_in_reusable_item_ids) for d in self.chunk_decisions)
        retranslate_items = sum(len(d.retranslate_item_ids) for d in self.chunk_decisions)
        reused_complete_chunks = sum(
            1 for d in self.chunk_decisions if d.reusable_item_ids and not d.retranslate_item_ids
        )
        reused_partial_chunks = sum(
            1 for d in self.chunk_decisions if d.reusable_item_ids and d.retranslate_item_ids
        )
        dispatch_chunks = max(0, total_chunks - reused_complete_chunks)
        if self.retrieval_enabled:
            reusable_retrieval_chunks = sum(1 for d in self.chunk_decisions if d.retrieval_reusable)
            re_retrieve_chunks = total_chunks - reusable_retrieval_chunks
            estimated_new_embedding_chunks = re_retrieve_chunks
        else:
            reusable_retrieval_chunks = 0
            re_retrieve_chunks = 0
            estimated_new_embedding_chunks = 0
        return {
            'total_chunks': total_chunks,
            'total_items': total_items,
            'reusable_translation_items': reusable_items,
            'opt_in_reusable_translation_items': opt_in_items,
            'retranslate_items': retranslate_items,
            'reused_complete_chunks': reused_complete_chunks,
            'reused_partial_chunks': reused_partial_chunks,
            'dispatch_chunks': dispatch_chunks,
            'retrieval_enabled': self.retrieval_enabled,
            'reusable_retrieval_chunks': reusable_retrieval_chunks,
            're_retrieve_chunks': re_retrieve_chunks,
            'estimated_new_embedding_chunks': estimated_new_embedding_chunks,
            'reuse_accepted_on_model_change': self.reuse_accepted_on_model_change,
            'reuse_frozen_context': self.reuse_frozen_context,
            'model_change_detected': self.model_change_detected,
            'source_has_compatibility_manifest': self.source_has_compatibility_manifest,
        }

    def reason_counts_dict(self) -> dict[str, dict[str, int]]:
        retrieval_reasons: list[str] = []
        translation_reasons: list[str] = []
        for decision in self.chunk_decisions:
            retrieval_reasons.extend(decision.retrieval_reasons)
            translation_reasons.extend(decision.item_reasons.values())
        return {
            'retrieval': _count_values(retrieval_reasons),
            'translation': _count_values(translation_reasons),
        }

    def to_snapshot_summary(self) -> dict[str, Any]:
        return {
            'source_run_id': self.source_run_id,
            'engine': self.engine,
            'model_change_detected': self.model_change_detected,
            'reuse_accepted_on_model_change': self.reuse_accepted_on_model_change,
            'reuse_frozen_context': self.reuse_frozen_context,
            'dimensions': {k: v.to_dict() for k, v in self.dimensions.items()},
            'summary': self.summary_dict(),
            'reason_counts': self.reason_counts_dict(),
            'warnings': list(self.warnings),
        }

    def to_preview_dict(self, *, run_budget: Mapping[str, Any] | None = None) -> dict[str, Any]:
        summary = self.summary_dict()
        payload: dict[str, Any] = {
            'schema_version': 1,
            'status': 'preview',
            'preview_only': True,
            'source_run_id': self.source_run_id,
            'engine': self.engine,
            'model_change_detected': self.model_change_detected,
            'model_comparison': dict(self.model_comparison),
            'reuse_policy': {
                'reuse_accepted_on_model_change': self.reuse_accepted_on_model_change,
                'reuse_frozen_context': self.reuse_frozen_context,
                'retry_unknown': self.retry_unknown,
                'exclude_unknown': self.exclude_unknown,
            },
            'dimensions': {k: v.to_dict() for k, v in self.dimensions.items()},
            'summary': summary,
            'reason_counts': self.reason_counts_dict(),
            'outcome_unknown': {
                'count': len(self.outcome_unknown_ids),
                'item_ids': list(self.outcome_unknown_ids[:50]),
                'in_scope_count': len(self.unknown_in_scope),
                'decision_required': self.outcome_unknown_decision_required,
                'mode': self.outcome_unknown_mode,
            },
            'warnings': list(self.warnings),
            # Bounded per-chunk diagnostics so huge projects keep envelopes compact.
            'chunks_sample': [d.to_summary_dict() for d in self.chunk_decisions[:200]],
            'chunks_total': len(self.chunk_decisions),
        }
        if run_budget is not None:
            payload['run_budget'] = dict(run_budget)
        return payload

    def to_derive_reuse_summary(self):
        from execution.sync_run_budget import DeriveReuseSummary

        s = self.summary_dict()
        return DeriveReuseSummary(
            source_run_id=self.source_run_id,
            total_plan_requests=int(s['total_chunks']),
            reused_complete_requests=int(s['reused_complete_chunks']),
            reused_partial_requests=int(s['reused_partial_chunks']),
            dispatch_requests=int(s['dispatch_chunks']),
            total_plan_items=int(s['total_items']),
            reused_items=int(s['reusable_translation_items']),
            pending_dispatch_items=int(s['retranslate_items']),
            exact_payload_matched=True,
        )


def format_derive_preview_lines(payload: Mapping[str, Any]) -> list[str]:
    """Render concise human-readable preview lines shared by CLI text and GUI."""
    lines: list[str] = []
    source_run_id = str(payload.get('source_run_id') or '')
    engine = str(payload.get('engine') or '')
    lines.append(f'派生预览（只读，不调用模型或 embedding）：来源 {source_run_id}（引擎：{engine or "unknown"}）')

    model_cmp = payload.get('model_comparison') or {}
    if isinstance(model_cmp, Mapping) and model_cmp:
        src = model_cmp.get('source') or {}
        cur = model_cmp.get('current') or {}
        src_desc = f"{src.get('provider') or '?'}/{src.get('model') or '?'}"
        cur_desc = f"{cur.get('provider') or '?'}/{cur.get('model') or '?'}"
        src_eff = src.get('reasoning_effort')
        cur_eff = cur.get('reasoning_effort')
        if src_eff is not None or cur_eff is not None:
            src_desc += f" (reasoning_effort={src_eff or 'default'})"
            cur_desc += f" (reasoning_effort={cur_eff or 'default'})"
        lines.append(f'模型配置：{src_desc} -> {cur_desc}')

    dimensions = payload.get('dimensions') or {}
    if isinstance(dimensions, Mapping):
        dim_parts: list[str] = []
        for key in COMPATIBILITY_DIMENSIONS:
            entry = dimensions.get(key)
            if not isinstance(entry, Mapping):
                continue
            label = DIMENSION_LABELS_ZH.get(key, key)
            if entry.get('changed'):
                reason_text = '、'.join(reason_label(r) for r in (entry.get('reasons') or ())[:3])
                dim_parts.append(f'{label}: 已变更({reason_text})' if reason_text else f'{label}: 已变更')
            else:
                dim_parts.append(f'{label}: 一致')
        if dim_parts:
            lines.append('分层核对：' + ' | '.join(dim_parts))

    summary = payload.get('summary') or {}
    if isinstance(summary, Mapping):
        lines.append(
            f"译文条目：共 {int(summary.get('total_items') or 0)} 条，"
            f"可直接复用 {int(summary.get('reusable_translation_items') or 0)} 条，"
            f"需翻译 {int(summary.get('retranslate_items') or 0)} 条"
        )
        opt_in = int(summary.get('opt_in_reusable_translation_items') or 0)
        if opt_in > 0:
            lines.append(
                f'模型/参数变更待确认：另有 {opt_in} 条已验收译文通过当前适配器复验，'
                '显式勾选/传入 --reuse-accepted-on-model-change 后可沿用。'
            )
        lines.append(
            f"请求分块：共 {int(summary.get('total_chunks') or 0)} 块，"
            f"完全复用 {int(summary.get('reused_complete_chunks') or 0)} 块，"
            f"部分复用 {int(summary.get('reused_partial_chunks') or 0)} 块，"
            f"需派发 {int(summary.get('dispatch_chunks') or 0)} 块"
        )
        if summary.get('retrieval_enabled'):
            lines.append(
                f"检索上下文：可复用冻结参考 {int(summary.get('reusable_retrieval_chunks') or 0)} 块，"
                f"需重新检索 {int(summary.get('re_retrieve_chunks') or 0)} 块，"
                f"预计新增 embedding 请求 {int(summary.get('estimated_new_embedding_chunks') or 0)} 块"
            )
        else:
            lines.append('检索上下文：未启用（预计新增 embedding 请求 0 块）')

    unknown = payload.get('outcome_unknown') or {}
    if isinstance(unknown, Mapping) and int(unknown.get('count') or 0) > 0:
        lines.append(
            f"结果未知：存在 {int(unknown['count'])} 条 outcome_unknown 条目，"
            '派生执行前须显式选择排除或确认重发计费风险。'
        )

        if unknown.get('in_scope_count'):
            lines.append(f"当前范围仍含 {unknown['in_scope_count']} 条结果未知的条目，须先缩小范围才能排除。")

    reason_counts = payload.get('reason_counts') or {}
    if isinstance(reason_counts, Mapping):
        for bucket, label in (('retrieval', '需重检原因'), ('translation', '需重译原因')):
            counts = reason_counts.get(bucket) or {}
            if isinstance(counts, Mapping) and counts:
                formatted = '，'.join(
                    f'{reason_label(code)} {int(count)}'
                    for code, count in list(counts.items())[:8]
                )
                lines.append(f'{label}：{formatted}')

    for warning in payload.get('warnings') or ():
        lines.append(f'提示：{warning}')
    return lines


def load_winner_rows(conn, run_id: str, *, root_request_id: str | None = None):
    """Bind each result to its actual winning request (possibly a split child).

    Keep missing or mismatched attempts visible so preview can explain rejection.
    Inherited results have no local attempt and retain their source provenance.
    """
    query = (
        'SELECT i.*, r.root_request_id, r.expected_ids_json AS winner_scope, '
        'a.status AS winner_status, a.request_id AS attempt_request_id '
        'FROM item_results i JOIN requests r '
        'ON r.run_id = i.run_id AND r.request_id = i.winner_request_id '
        'LEFT JOIN attempts a ON a.run_id = i.run_id AND a.attempt_id = i.winner_attempt_id '
        'WHERE i.run_id = ?'
    )
    if root_request_id is not None:
        return conn.execute(query + ' AND r.root_request_id = ?', (run_id, root_request_id)).fetchall()
    return conn.execute(query, (run_id,)).fetchall()


def verify_winner_translation_payload(
    row: Mapping[str, Any],
) -> tuple[bool, Any, str, str]:
    """Validate one durable ``item_results`` row for reuse across preview, derive, and budget.

    Missing or empty ``translation_digest`` values fail closed as
    ``translation_payload_corrupted`` so tampered payloads cannot be re-signed
    into a derived run.
    """
    winner_attempt_id = str(row['winner_attempt_id'] or '')
    reused_from_run_id = str(row['reused_from_run_id'] or '')
    try:
        scope = json.loads(row['winner_scope'])
    except (ValueError, TypeError):
        scope = None
    if not isinstance(scope, list) or row['item_id'] not in scope:
        return False, None, '', 'winner_request_mismatch'
    if winner_attempt_id:
        if row['attempt_request_id'] != row['winner_request_id']:
            return False, None, '', 'winner_request_mismatch'
        if row['winner_status'] != AttemptStatus.SUCCEEDED.value:
            return False, None, '', 'winner_attempt_not_succeeded'
    elif not reused_from_run_id:
        return False, None, '', 'winner_attempt_not_succeeded'

    recorded_digest = str(row['translation_digest'] or '').strip()
    if not recorded_digest:
        return False, None, '', 'translation_payload_corrupted'
    try:
        translation = json.loads(row['translation_payload_json'])
    except (TypeError, ValueError, json.JSONDecodeError):
        return False, None, recorded_digest, 'translation_payload_corrupted'
    if sha256_hex(canonical_json(translation)) != recorded_digest:
        return False, None, recorded_digest, 'translation_payload_corrupted'
    return True, translation, recorded_digest, ''


def load_verified_derive_source(source_store) -> VerifiedDeriveSource:
    """Validate and load a source durable run without modifying it."""
    from execution.sync_run_service import validate_derive_source

    validate_derive_source(source_store)
    run_id = str(source_store.run_id)
    try:
        run_row = source_store.get_run()
        run_status = RunStatus(str(run_row['status'])).value
        plan_payload = source_store.get_plan(verify_hash=True)['plan']
        translation_plan.validate_plan_fingerprint(plan_payload)
        policy = json.loads(run_row.get('policy_json') or '{}')
        if not isinstance(policy, dict):
            raise ValueError('source policy_json must be an object')
    except SyncRunError:
        raise
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SyncRunError(
            ErrorCode.SYNC_RUN_STORAGE_ERROR,
            'source durable run plan or metadata failed validation',
            safe_details={'run_id': run_id, 'reason': 'source_plan_invalid'},
        ) from exc

    engine = str((plan_payload.get('source_identity') or {}).get('engine') or '')
    chunks_by_id: dict[str, dict[str, Any]] = {}
    for chunk in plan_payload.get('chunks') or ():
        if isinstance(chunk, Mapping) and chunk.get('chunk_id'):
            chunks_by_id[str(chunk['chunk_id'])] = dict(chunk)

    compat_manifest: dict[str, Any] | None = None
    compat_artifact = source_store.get_artifact(kind=DERIVE_COMPATIBILITY_ARTIFACT_KIND)
    if compat_artifact is not None:
        try:
            compat_path = source_store.resolve_artifact_path(str(compat_artifact['relative_path']))
            if not compat_path.is_file() or file_sha256(compat_path) != str(compat_artifact['sha256']):
                raise ValueError('derive compatibility artifact digest mismatch')
            loaded = json.loads(compat_path.read_text(encoding='utf-8'))
            if not isinstance(loaded, dict):
                raise ValueError('derive compatibility artifact must be a JSON object')
            if loaded.get('schema_version') != DERIVE_COMPATIBILITY_SCHEMA_VERSION:
                raise ValueError('unsupported derive compatibility manifest')
            compat_manifest = loaded
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
            raise SyncRunError(
                ErrorCode.SYNC_RUN_STORAGE_ERROR,
                'source durable run compatibility artifact failed integrity verification',
                safe_details={'run_id': run_id, 'artifact': DERIVE_COMPATIBILITY_ARTIFACT_KIND},
            ) from exc

    roots_by_id: dict[str, translation_plan.TranslationRequest] = {}
    root_id_by_expected: dict[tuple[str, ...], str] = {}
    duplicate_expected: set[tuple[str, ...]] = set()
    sample_gen_config: dict[str, Any] = {}
    unknown_ids: set[str] = set()
    winners_by_root: dict[str, dict[str, VerifiedWinner]] = {}

    try:
        with source_store._conn() as conn:
            root_rows = conn.execute(
                'SELECT * FROM requests WHERE run_id = ? AND parent_request_id IS NULL ORDER BY rowid',
                (run_id,),
            ).fetchall()
            for row in root_rows:
                raw_payload = str(row['payload_json'])
                if sha256_hex(raw_payload) != str(row['payload_sha256']):
                    raise ValueError(f'root request payload digest mismatch: {row["request_id"]}')
                req_dict = json.loads(raw_payload)
                req = translation_plan.TranslationRequest.from_dict(req_dict)
                if engine != 'sugarcube':
                    expected_fp, expected_req_fp = translation_plan.recompute_request_fingerprints(req)
                    if (
                        req.prompt_fingerprint != expected_fp
                        or req.request_fingerprint != expected_req_fp
                    ):
                        raise ValueError(f'root request fingerprint mismatch: {req.request_id}')
                chunk = chunks_by_id.get(req.chunk_id)
                if chunk is not None and list(chunk.get('unit_ids') or ()) != list(req.expected_ids):
                    raise ValueError(f'root request scope does not match chunk: {req.request_id}')
                roots_by_id[req.request_id] = req
                if not sample_gen_config:
                    sample_gen_config = dict(req.generation_config or {})
                exp_key = tuple(str(x) for x in req.expected_ids)
                if exp_key in root_id_by_expected:
                    duplicate_expected.add(exp_key)
                else:
                    root_id_by_expected[exp_key] = req.request_id

            unknown_rows = conn.execute(
                'SELECT expected_ids_json FROM requests WHERE run_id = ? AND status = ?',
                (run_id, RequestStatus.OUTCOME_UNKNOWN.value),
            ).fetchall()
            for row in unknown_rows:
                unknown_ids.update(str(x) for x in (json.loads(row['expected_ids_json'] or '[]')))

            winner_rows = load_winner_rows(conn, run_id)
            for row in winner_rows:
                item_id = str(row['item_id'])
                root_req_id = str(row['root_request_id'])
                winner_req_id = str(row['winner_request_id'])
                winner_attempt_id = str(row['winner_attempt_id'] or '')
                reused_from_run_id = str(row['reused_from_run_id'] or '')
                reused_from_attempt_id = str(row['reused_from_attempt_id'] or '')
                raw_diag = row['validation_diagnostics_json'] or '{}'
                try:
                    diagnostics = json.loads(raw_diag)
                    if not isinstance(diagnostics, dict):
                        diagnostics = {}
                except (TypeError, ValueError, json.JSONDecodeError):
                    diagnostics = {}

                valid, translation, recorded_digest, invalid_reason = verify_winner_translation_payload(row)

                prev_prov = diagnostics.get('reuse_provenance')
                if isinstance(prev_prov, Mapping) and prev_prov.get('origin_run_id'):
                    origin_run_id = str(prev_prov.get('origin_run_id') or '')
                    origin_attempt_id = str(prev_prov.get('origin_attempt_id') or '')
                    origin_request_id = str(prev_prov.get('origin_request_id') or '')
                    derivation_depth = int(prev_prov.get('derivation_depth') or 1)
                elif winner_attempt_id:
                    origin_run_id = run_id
                    origin_attempt_id = winner_attempt_id
                    origin_request_id = winner_req_id
                    derivation_depth = 0
                else:
                    origin_run_id = reused_from_run_id
                    origin_attempt_id = reused_from_attempt_id
                    origin_request_id = winner_req_id
                    derivation_depth = 1

                winners_by_root.setdefault(root_req_id, {})[item_id] = VerifiedWinner(
                    item_id=item_id,
                    root_request_id=root_req_id,
                    winner_request_id=winner_req_id,
                    winner_attempt_id=winner_attempt_id,
                    reused_from_run_id=reused_from_run_id,
                    reused_from_attempt_id=reused_from_attempt_id,
                    translation=translation,
                    translation_digest=recorded_digest,
                    validation_diagnostics=diagnostics,
                    origin_run_id=origin_run_id,
                    origin_attempt_id=origin_attempt_id,
                    origin_request_id=origin_request_id,
                    derivation_depth=derivation_depth,
                    valid=valid,
                    invalid_reason=invalid_reason,
                )
    except SyncRunError:
        raise
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SyncRunError(
            ErrorCode.SYNC_RUN_STORAGE_ERROR,
            'source durable run requests or winners failed validation',
            safe_details={'run_id': run_id, 'reason': 'source_plan_invalid'},
        ) from exc

    return VerifiedDeriveSource(
        run_id=run_id,
        run_status=run_status,
        plan=plan_payload,
        policy=policy,
        roots_by_id=roots_by_id,
        chunks_by_id=chunks_by_id,
        root_id_by_expected_ids=root_id_by_expected,
        duplicate_expected_ids=frozenset(duplicate_expected),
        compatibility_manifest=compat_manifest,
        outcome_unknown_ids=frozenset(unknown_ids),
        winners_by_root=winners_by_root,
        sample_generation_config=sample_gen_config,
    )


def _extract_layer_provider_diagnostics(
    request: translation_plan.TranslationRequest,
) -> tuple[dict[str, Any], dict[str, Any]]:
    retrieval_diag: dict[str, Any] = {}
    analysis_diag: dict[str, Any] = {}
    for layer in (request.context_assembly or {}).get('layers') or ():
        if not isinstance(layer, Mapping):
            continue
        kind = layer.get('layer')
        diag = layer.get('diagnostics') or {}
        if not isinstance(diag, Mapping):
            continue
        provider = diag.get('provider')
        if not isinstance(provider, Mapping):
            continue
        if kind == translation_plan.CONTEXT_LAYER_RETRIEVAL:
            retrieval_diag = dict(provider)
        elif kind == translation_plan.CONTEXT_LAYER_ANALYSIS:
            analysis_diag = dict(provider)
    return retrieval_diag, analysis_diag


def _has_unusable_provider_diag(diag: Mapping[str, Any] | None) -> bool:
    if not isinstance(diag, Mapping):
        return False
    if diag.get('error_category') or diag.get('failure_reason'):
        return True
    if str(diag.get('reason') or '') in _UNUSABLE_RETRIEVAL_REASONS:
        return True
    for nested_key in ('source_index', 'rag', 'published_project_analysis'):
        nested = diag.get(nested_key)
        if not isinstance(nested, Mapping):
            continue
        if nested.get('error_category') or nested.get('failure_reason'):
            return True
        if str(nested.get('reason') or '') in _UNUSABLE_RETRIEVAL_REASONS:
            return True
    return False


def _compare_retrieval_dependencies(
    source: VerifiedDeriveSource,
    *,
    current_plan: Mapping[str, Any],
    current_config_snapshot: Mapping[str, Any],
    current_retrieval_dependencies: Mapping[str, Any],
    retrieval_enabled: bool,
    reuse_frozen_context: bool,
) -> tuple[list[str], list[str]]:
    """Compare recorded dependencies, including the contents of external stores."""
    retrieval_reasons: list[str] = []
    source_reasons: list[str] = []

    src_ctx = dict(source.plan.get('context_policy') or {})
    cur_ctx = dict(current_plan.get('context_policy') or {})
    if any(src_ctx.get(k) != cur_ctx.get(k) for k in _LOCAL_CONTEXT_POLICY_KEYS):
        retrieval_reasons.append('local_context_policy_changed')
    if any(src_ctx.get(k) != cur_ctx.get(k) for k in _RETRIEVAL_POLICY_KEYS):
        retrieval_reasons.append('retrieval_policy_changed')

    src_embed_profile = str((source.plan.get('model_profile_snapshot') or {}).get('embedding_profile_id') or '')
    cur_embed_profile = str((current_plan.get('model_profile_snapshot') or {}).get('embedding_profile_id') or '')
    uses_embeddings = bool(
        (current_retrieval_dependencies.get('rag') or {}).get('enabled')
        or (current_retrieval_dependencies.get('source_index') or {}).get('enabled')
    )
    if uses_embeddings and src_embed_profile != cur_embed_profile:
        retrieval_reasons.append('embedding_config_changed')

    compat = source.compatibility_manifest
    if compat is not None:
        src_cfg = dict(compat.get('config_snapshot') or {})
        cur_cfg = translation_plan.redact_sensitive(dict(current_config_snapshot or {}))
        if (
            str(src_cfg.get('target_language') or '') != str(cur_cfg.get('target_language') or '')
            or str(src_cfg.get('generation_target') or '') != str(cur_cfg.get('generation_target') or '')
        ):
            source_reasons.append('target_language_changed')
        src_macro = str(((src_cfg.get('sync') or {}).get('macro_fingerprint')) or '')
        cur_macro = str(((cur_cfg.get('sync') or {}).get('macro_fingerprint')) or '')
        if src_macro != cur_macro:
            retrieval_reasons.append('macro_setting_changed')

        src_deps = dict(compat.get('retrieval_dependencies') or {})
        cur_deps = dict(current_retrieval_dependencies or {})
        if uses_embeddings:
            if canonical_json(src_deps.get('embedding') or {}) != canonical_json(cur_deps.get('embedding') or {}):
                retrieval_reasons.append('embedding_config_changed')

        src_rag = dict(src_deps.get('rag') or {})
        cur_rag = dict(cur_deps.get('rag') or {})
        for k in ('enabled', 'top_k_history', 'min_similarity', 'history_char_limit'):
            if canonical_json(src_rag.get(k)) != canonical_json(cur_rag.get(k)):
                retrieval_reasons.append('retrieval_policy_changed')
                break
        if cur_rag.get('enabled') or src_rag.get('enabled'):
            if canonical_json(src_rag.get('store_digest') or {}) != canonical_json(cur_rag.get('store_digest') or {}):
                retrieval_reasons.append('rag_store_changed')
            if str(src_rag.get('mv_reviewed_history_digest') or '') != str(cur_rag.get('mv_reviewed_history_digest') or ''):
                retrieval_reasons.append('mv_reviewed_history_changed')

        src_si = dict(src_deps.get('source_index') or {})
        cur_si = dict(cur_deps.get('source_index') or {})
        for k in ('enabled', 'top_k', 'min_similarity', 'char_limit', 'char_budget'):
            if canonical_json(src_si.get(k)) != canonical_json(cur_si.get(k)):
                retrieval_reasons.append('retrieval_policy_changed')
                break
        if cur_si.get('enabled') or src_si.get('enabled'):
            if canonical_json(src_si.get('store_digest') or {}) != canonical_json(cur_si.get('store_digest') or {}):
                retrieval_reasons.append('source_index_store_changed')

        src_sm = dict(src_deps.get('story_memory') or {})
        cur_sm = dict(cur_deps.get('story_memory') or {})
        if canonical_json(src_sm.get('graph_file') or {}) != canonical_json(cur_sm.get('graph_file') or {}):
            retrieval_reasons.append('story_memory_graph_changed')
        for k in ('enabled', 'max_context_chars', 'top_k_relations', 'top_k_terms', 'include_scene_summary'):
            if canonical_json(src_sm.get(k)) != canonical_json(cur_sm.get(k)):
                retrieval_reasons.append('retrieval_policy_changed')
                break

        src_pa = dict(src_deps.get('project_analysis') or {})
        cur_pa = dict(cur_deps.get('project_analysis') or {})
        if bool(src_pa.get('inject_published_brief')) != bool(cur_pa.get('inject_published_brief')):
            retrieval_reasons.append('retrieval_policy_changed')
        elif cur_pa.get('inject_published_brief') and (
            cur_pa.get('brief_digest') in (None, '', 'unavailable')
            or str(src_pa.get('brief_digest') or '') != str(cur_pa.get('brief_digest') or '')
        ):
            retrieval_reasons.append('project_analysis_changed')

        if str(src_deps.get('mv_context_metadata_digest') or '') != str(cur_deps.get('mv_context_metadata_digest') or ''):
            retrieval_reasons.append('mv_context_metadata_changed')
    elif retrieval_enabled:
        # Legacy config fingerprints cover settings, not the contents of
        # external stores. Never certify those stores from settings alone.
        retrieval_reasons.append('retrieval_compatibility_unprovable')

    if retrieval_enabled and not reuse_frozen_context:
        retrieval_reasons.append('context_refresh_requested')

    return retrieval_reasons, source_reasons


def _compare_mv_material(
    src_identity: Mapping[str, Any],
    cur_identity: Mapping[str, Any],
    *,
    source_index_enabled: bool,
) -> tuple[list[str], list[str], dict[str, bool], dict[str, bool]]:
    """Compare MV ``material_identity`` excluding ``config_digest`` (which includes model_routing)."""
    src_mat = dict(src_identity.get('material_identity') or {})
    cur_mat = dict(cur_identity.get('material_identity') or {})
    if not src_mat and not cur_mat:
        return [], [], {}, {}

    source_reasons: list[str] = []
    retrieval_reasons: list[str] = []

    core_fields = (
        'source_root',
        'target_root',
        'support_window_digest',
        'adapter_behavior_digest',
        'display_fields',
        'preprocessing_contract_version',
        'event_reuse',
    )
    for key in core_fields:
        if canonical_json(src_mat.get(key)) != canonical_json(cur_mat.get(key)):
            source_reasons.append('mv_material_changed')
            break

    if str(src_mat.get('context_metadata_digest') or '') != str(cur_mat.get('context_metadata_digest') or ''):
        retrieval_reasons.append('mv_context_metadata_changed')
    if str(src_mat.get('reviewed_history_digest') or '') != str(cur_mat.get('reviewed_history_digest') or ''):
        retrieval_reasons.append('mv_reviewed_history_changed')

    src_files = dict(src_mat.get('source_files') or {})
    cur_files = dict(cur_mat.get('source_files') or {})
    src_targets = dict(src_mat.get('target_files') or {})
    cur_targets = dict(cur_mat.get('target_files') or {})

    file_changed = {
        path: src_files.get(path) != cur_files.get(path)
        for path in (set(src_files) | set(cur_files))
    }
    target_changed = {
        path: src_targets.get(path) != cur_targets.get(path)
        for path in (set(src_targets) | set(cur_targets))
    }
    # MV Source Index binds the entire source corpus.
    if source_index_enabled and any(file_changed.values()):
        retrieval_reasons.append('source_index_store_changed')
    return source_reasons, retrieval_reasons, file_changed, target_changed


def _evaluate_winner_item(
    item_id: str,
    winner: VerifiedWinner | None,
    *,
    retry_unknown_ids: frozenset[str],
    reuse_validator: Callable[[str, Any], bool],
    model_change_detected: bool,
    reuse_accepted_on_model_change: bool,
) -> tuple[str, bool, bool]:
    """Return ``(outcome, is_reusable, is_opt_in_eligible)`` for one item."""
    if item_id in retry_unknown_ids:
        return 'outcome_unknown_retry', False, False
    if winner is None:
        return 'not_accepted_in_source', False, False
    if not winner.valid:
        return winner.invalid_reason or 'translation_payload_corrupted', False, False
    if not reuse_validator(item_id, winner.translation):
        return 'adapter_revalidation_failed', False, False
    if model_change_detected and not reuse_accepted_on_model_change:
        return 'model_change_reuse_not_opted_in', False, True
    return '', True, False


def _extract_outcome_unknown_mode(
    unknown_ids: frozenset[str],
    *,
    source_run_id: str,
    decisions: Sequence[ChunkDeriveDecision],
    retry_unknown: bool,
    exclude_unknown: bool,
) -> tuple[bool, str]:
    if not unknown_ids:
        return False, 'none'
    if retry_unknown:
        return False, 'retry_unknown'
    if exclude_unknown:
        from execution.sync_run_service import validate_unknown_exclusion

        validate_unknown_exclusion(
            source_run_id, unknown_ids, {item for d in decisions for item in d.expected_ids},
        )
        return False, 'exclude_unknown'
    return True, 'undecided'


def analyze_derive_reuse(
    source: VerifiedDeriveSource,
    current_plan_build: Any,
    current_captures: Sequence[Mapping[str, Any]],
    *,
    current_config_snapshot: Mapping[str, Any],
    current_retrieval_dependencies: Mapping[str, Any],
    current_policy: Mapping[str, Any] | None = None,
    reuse_validator: Callable[[str, Any], bool],
    reuse_accepted_on_model_change: bool = False,
    reuse_frozen_context: bool = True,
    retry_unknown: bool = False,
    exclude_unknown: bool = False,
    retrieval_enabled: bool = False,
    resolve_analysis_text: Callable[[Mapping[str, Any]], str | None] | None = None,
) -> DeriveReusePlan:
    """Analyze compatibility across all 5 #746 layers for Ren'Py and MV runs."""
    cur_plan = (
        current_plan_build.plan.to_dict()
        if hasattr(current_plan_build.plan, 'to_dict')
        else dict(current_plan_build.plan)
    )
    cur_requests = list(current_plan_build.requests or ())
    cur_chunks = list(cur_plan.get('chunks') or ())
    src_identity = dict(source.plan.get('source_identity') or {})
    cur_identity = dict(cur_plan.get('source_identity') or {})
    engine = str(cur_identity.get('engine') or src_identity.get('engine') or 'renpy')

    cur_gen = dict(cur_requests[0].generation_config or {}) if cur_requests else {}
    model_dim, model_cmp = _compare_model_and_params(
        source.plan.get('model_profile_snapshot') or {},
        cur_plan.get('model_profile_snapshot') or {},
        source.sample_generation_config,
        cur_gen,
    )
    policy_dim = _compare_run_policy(
        source.policy,
        current_policy or {},
        source.sample_generation_config,
        cur_gen,
    )
    model_change_detected = model_dim.changed

    global_source_reasons: list[str] = []
    global_protection_reasons: list[str] = []
    global_glossary_ctx_reasons: list[str] = []
    warnings: list[str] = []

    if str(src_identity.get('engine') or '') != str(cur_identity.get('engine') or ''):
        global_source_reasons.append('engine_changed')
    if str(src_identity.get('adapter_version') or '') != str(cur_identity.get('adapter_version') or ''):
        global_source_reasons.append('adapter_version_changed')

    dep_retrieval_reasons, dep_source_reasons = _compare_retrieval_dependencies(
        source,
        current_plan=cur_plan,
        current_config_snapshot=current_config_snapshot,
        current_retrieval_dependencies=current_retrieval_dependencies,
        retrieval_enabled=retrieval_enabled,
        reuse_frozen_context=reuse_frozen_context,
    )
    global_source_reasons.extend(dep_source_reasons)
    global_glossary_ctx_reasons.extend(dep_retrieval_reasons)

    if source.compatibility_manifest is None and retrieval_enabled:
        warnings.append('旧运行缺少检索依赖清单，无法核对检索内容，须重新检索并翻译相关分块。')

    mv_file_changed: dict[str, bool] = {}
    mv_target_changed: dict[str, bool] = {}
    source_index_enabled = bool((current_retrieval_dependencies.get('source_index') or {}).get('enabled'))
    if engine == 'rpgmaker_mv':
        mv_src_reasons, mv_ret_reasons, mv_file_changed, mv_target_changed = _compare_mv_material(
            src_identity,
            cur_identity,
            source_index_enabled=source_index_enabled,
        )
        global_source_reasons.extend(mv_src_reasons)
        global_glossary_ctx_reasons.extend(mv_ret_reasons)

    src_file_digests = dict(src_identity.get('file_digests') or {})
    cur_file_digests = dict(cur_identity.get('file_digests') or {})
    cur_embedding_diag = dict(current_retrieval_dependencies.get('embedding') or {})
    uses_embeddings = bool(
        (current_retrieval_dependencies.get('rag') or {}).get('enabled')
        or source_index_enabled
    )

    retry_unknown_ids = source.outcome_unknown_ids if retry_unknown else frozenset()
    all_source_reasons = list(global_source_reasons)
    all_protection_reasons = list(global_protection_reasons)
    all_glossary_ctx_reasons = list(global_glossary_ctx_reasons)
    chunk_decisions: list[ChunkDeriveDecision] = []

    for cur_req, cur_chunk, cur_capture in zip(cur_requests, cur_chunks, current_captures):
        chunk_id = str(cur_req.chunk_id)
        file_rel = str(cur_chunk.get('file_rel_path') or cur_capture.get('file_rel_path') or '')
        expected_ids = tuple(str(x) for x in cur_req.expected_ids)

        chunk_src_reasons: list[str] = list(global_source_reasons)
        chunk_prot_reasons: list[str] = list(global_protection_reasons)
        chunk_ctx_reasons: list[str] = list(global_glossary_ctx_reasons)

        src_root_id = ''
        frozen_retrieval_text = ''
        frozen_analysis_text = ''
        frozen_retrieval_diag: dict[str, Any] = {}
        frozen_analysis_diag: dict[str, Any] = {}
        frozen_legacy_matching = False

        if expected_ids in source.duplicate_expected_ids:
            chunk_src_reasons.append('chunk_scope_changed')
        else:
            src_root_id = source.root_id_by_expected_ids.get(expected_ids, '')
            if not src_root_id:
                chunk_src_reasons.append('chunk_scope_changed')

        if src_root_id:
            src_req = source.roots_by_id[src_root_id]
            src_chunk = source.chunks_by_id.get(src_req.chunk_id) or {}
            src_file_rel = str(src_chunk.get('file_rel_path') or '')
            if src_file_rel and src_file_rel != file_rel:
                chunk_src_reasons.append('chunk_scope_changed')
            elif (
                src_file_digests.get(file_rel) != cur_file_digests.get(file_rel)
                or mv_file_changed.get(file_rel, False)
                or mv_target_changed.get(file_rel, False)
            ):
                chunk_src_reasons.append('source_file_changed')

            src_gm = src_req.transport_metadata.get(translation_plan.GLOSSARY_MATCHING_VERSION_KEY)
            cur_gm = cur_req.transport_metadata.get(translation_plan.GLOSSARY_MATCHING_VERSION_KEY)
            if src_gm and src_gm != cur_gm:
                chunk_ctx_reasons.append('glossary_matching_version_changed')
            frozen_legacy_matching = not bool(src_gm)

            # Recover frozen retrieval/analysis blocks strictly using layer char limits.
            lexical_text = translation_plan.render_lexical_glossary_text(
                translation_plan.retrieve_lexical_glossary_hits(
                    cur_capture.get('target_items') or (),
                    preserve_terms=cur_capture.get('preserve_terms') or (),
                    normalize_map=cur_capture.get('normalize_map') or {},
                    non_translatable_exact=cur_capture.get('non_translatable_exact') or (),
                    case_sensitive=cur_capture.get('glossary_case_sensitive'),
                    legacy_matching=frozen_legacy_matching,
                )
            )
            references: dict[str, str] = {}
            reference_text = ''
            try:
                references = translation_plan.frozen_reference_blocks(src_req, lexical_text)
                frozen_retrieval_text = references.get(translation_plan.CONTEXT_LAYER_RETRIEVAL, '')
                frozen_analysis_text = references.get(translation_plan.CONTEXT_LAYER_ANALYSIS, '')
                reference_text = '\n\n'.join(text for text in references.values() if text)
            except ValueError as exc:
                if 'lexical prefix' in str(exc):
                    chunk_ctx_reasons.append('glossary_changed')
                else:
                    chunk_ctx_reasons.append('source_retrieval_unusable')

            if (current_retrieval_dependencies.get('project_analysis') or {}).get('inject_published_brief'):
                # Global brief identity does not include labels/routes selected
                # by file and line. Compare the actual bounded prompt fragment.
                current_analysis = resolve_analysis_text(cur_capture) if resolve_analysis_text else None
                if current_analysis is None or current_analysis != frozen_analysis_text:
                    chunk_ctx_reasons.append('project_analysis_changed')

            if not retrieval_enabled and (frozen_retrieval_text or frozen_analysis_text):
                chunk_ctx_reasons.append('retrieval_policy_changed')

            # Structure protection comparison (mode, version, mapping).
            src_has_prot = structure_protection.KEY in (src_req.transport_metadata or {})
            cur_has_prot = structure_protection.KEY in (cur_req.transport_metadata or {})
            if src_has_prot != cur_has_prot:
                chunk_prot_reasons.append('structure_protection_mode_changed')

            src_sys_base = src_req.system_instruction.removesuffix(structure_protection.INSTRUCTION)
            cur_sys_base = cur_req.system_instruction.removesuffix(structure_protection.INSTRUCTION)
            if src_sys_base != cur_sys_base:
                # When a compatibility manifest is present, _compare_retrieval_dependencies
                # has already verified macro_fingerprint; remaining diffs are glossary changes.
                if source.compatibility_manifest is not None:
                    if 'macro_setting_changed' not in chunk_ctx_reasons:
                        chunk_ctx_reasons.append('glossary_changed')
                elif 'Setting' in src_sys_base or 'Setting' in cur_sys_base:
                    chunk_ctx_reasons.append('macro_setting_changed')
                else:
                    chunk_ctx_reasons.append('glossary_changed')

            cur_units = list(cur_capture.get('target_units') or ())
            protected_units = cur_units
            skip_full_scope_check = (
                src_sys_base != cur_sys_base
                or 'glossary_changed' in chunk_ctx_reasons
                or 'source_retrieval_unusable' in chunk_ctx_reasons
            )
            if src_has_prot and cur_has_prot:
                src_prot = src_req.transport_metadata.get(structure_protection.KEY) or {}
                if not isinstance(src_prot, Mapping) or src_prot.get('version') != structure_protection.VERSION:
                    chunk_prot_reasons.append('structure_protection_version_changed')
                elif skip_full_scope_check:
                    # Context/glossary/system already changed: only flag actual source digest or entry diffs.
                    src_items = src_prot.get('items') or {}
                    for u in cur_units:
                        _view, expected_item_prot = structure_protection.protect(
                            u.text,
                            engine=engine,
                            request_id=src_req.request_id,
                            item_id=u.id,
                            scope=(src_items.get(u.id) or {}).get('scope'),
                            literal_brackets=u.metadata.get('tyrano_literal_brackets', False),
                            mv_message_styles=u.metadata.get('mv_message_styles', False),
                            mv_text_role=u.metadata.get('mv_text_role', ''),
                        )
                        src_item_prot = src_items.get(u.id) or {}
                        if src_item_prot.get('source_digest') != expected_item_prot.get('source_digest'):
                            chunk_src_reasons.append('source_text_changed')
                            break
                        if src_item_prot.get('entries') != expected_item_prot.get('entries'):
                            chunk_prot_reasons.append('structure_protection_mapping_changed')
                            break
                else:
                    def _render_raw(target_units):
                        return translation_core.build_canonical_translation_user_prompt(
                            cur_capture.get('context_window'),
                            target_units,
                            reference_blocks_text=reference_text,
                            lexical_glossary_text=lexical_text,
                        )

                    scope = structure_protection.request_scope({
                        'user_prompt': _render_raw(cur_units),
                        'system_instruction': cur_req.system_instruction,
                        'context_assembly': src_req.context_assembly,
                        'chunk_id': src_req.chunk_id,
                    })
                    protected_units, expected_prot = structure_protection.model_units(
                        cur_units,
                        engine=engine,
                        request_id=src_req.request_id,
                        scope=scope,
                    )
                    if expected_prot != src_prot:
                        # Check whether source text digest changed vs mapping/scope changed.
                        src_items = src_prot.get('items') or {}
                        exp_items = expected_prot.get('items') or {}
                        source_digest_diff = any(
                            (src_items.get(u.id) or {}).get('source_digest')
                            != (exp_items.get(u.id) or {}).get('source_digest')
                            for u in cur_units
                        )
                        if source_digest_diff:
                            chunk_src_reasons.append('source_text_changed')
                        else:
                            chunk_prot_reasons.append('structure_protection_mapping_changed')

            if not chunk_src_reasons and not chunk_prot_reasons and 'glossary_changed' not in chunk_ctx_reasons and 'source_retrieval_unusable' not in chunk_ctx_reasons:
                expected_prompt = translation_core.build_canonical_translation_user_prompt(
                    cur_capture.get('context_window'),
                    protected_units,
                    reference_blocks_text=reference_text,
                    lexical_glossary_text=lexical_text,
                )
                if expected_prompt != src_req.user_prompt:
                    # Distinguish local context shift vs source text/speaker change.
                    if cur_req.response_schema != src_req.response_schema:
                        chunk_src_reasons.append('source_text_changed')
                    else:
                        chunk_ctx_reasons.append('local_context_changed')
                elif cur_req.response_schema != src_req.response_schema:
                    chunk_src_reasons.append('source_text_changed')

            frozen_retrieval_diag, frozen_analysis_diag = _extract_layer_provider_diagnostics(src_req)
            if retrieval_enabled:
                if _has_unusable_provider_diag(frozen_retrieval_diag) or _has_unusable_provider_diag(frozen_analysis_diag):
                    chunk_ctx_reasons.append('source_retrieval_unusable')
                recorded_embed = frozen_retrieval_diag.get('embedding_provider')
                if uses_embeddings and isinstance(recorded_embed, Mapping) and cur_embedding_diag:
                    if canonical_json(recorded_embed) != canonical_json(cur_embedding_diag):
                        chunk_ctx_reasons.append('embedding_config_changed')

        chunk_src_reasons_t = _dedupe_reasons(chunk_src_reasons)
        chunk_prot_reasons_t = _dedupe_reasons(chunk_prot_reasons)
        chunk_ctx_reasons_t = _dedupe_reasons(chunk_ctx_reasons)
        all_source_reasons.extend(chunk_src_reasons_t)
        all_protection_reasons.extend(chunk_prot_reasons_t)
        all_glossary_ctx_reasons.extend(chunk_ctx_reasons_t)

        retrieval_blocker_reasons = _dedupe_reasons(
            (*chunk_src_reasons_t, *chunk_prot_reasons_t, *chunk_ctx_reasons_t)
        )
        retrieval_reusable = bool(
            retrieval_enabled
            and reuse_frozen_context
            and src_root_id
            and not retrieval_blocker_reasons
        )
        translation_blocker_reasons = _dedupe_reasons(
            (
                *chunk_src_reasons_t,
                *chunk_prot_reasons_t,
                *chunk_ctx_reasons_t,
                *(('source_retrieval_unusable',) if (retrieval_enabled and not retrieval_reusable and not retrieval_blocker_reasons) else ()),
            )
        )
        translation_content_compatible = bool(src_root_id and not translation_blocker_reasons)

        reusable_ids: list[str] = []
        opt_in_ids: list[str] = []
        retranslate_ids: list[str] = []
        item_reasons: dict[str, str] = {}
        root_winners = source.winners_by_root.get(src_root_id, {}) if src_root_id else {}

        for item_id in expected_ids:
            if not translation_content_compatible:
                retranslate_ids.append(item_id)
                item_reasons[item_id] = translation_blocker_reasons[0] if translation_blocker_reasons else 'chunk_scope_changed'
                continue
            reason, is_reusable, is_opt_in = _evaluate_winner_item(
                item_id,
                root_winners.get(item_id),
                retry_unknown_ids=retry_unknown_ids,
                reuse_validator=reuse_validator,
                model_change_detected=model_change_detected,
                reuse_accepted_on_model_change=reuse_accepted_on_model_change,
            )
            if is_reusable:
                reusable_ids.append(item_id)
            else:
                retranslate_ids.append(item_id)
                item_reasons[item_id] = reason
                if is_opt_in:
                    opt_in_ids.append(item_id)

        chunk_decisions.append(ChunkDeriveDecision(
            chunk_id=chunk_id,
            file_rel_path=file_rel,
            current_request_id=str(cur_req.request_id),
            source_root_request_id=src_root_id,
            expected_ids=expected_ids,
            retrieval_reusable=retrieval_reusable,
            retrieval_reasons=() if retrieval_reusable else (retrieval_blocker_reasons if retrieval_enabled else ()),
            frozen_retrieval_text=frozen_retrieval_text if retrieval_reusable else '',
            frozen_analysis_text=frozen_analysis_text if retrieval_reusable else '',
            frozen_retrieval_diagnostics=frozen_retrieval_diag if retrieval_reusable else {},
            frozen_analysis_diagnostics=frozen_analysis_diag if retrieval_reusable else {},
            frozen_legacy_glossary_matching=frozen_legacy_matching,
            translation_content_compatible=translation_content_compatible,
            translation_reusable=bool(reusable_ids),
            translation_blocked_reasons=translation_blocker_reasons,
            reusable_item_ids=tuple(reusable_ids),
            opt_in_reusable_item_ids=tuple(opt_in_ids),
            retranslate_item_ids=tuple(retranslate_ids),
            item_reasons=item_reasons,
        ))

    decision_required, unknown_mode = _extract_outcome_unknown_mode(
        source.outcome_unknown_ids,
        source_run_id=source.run_id,
        decisions=chunk_decisions,
        retry_unknown=retry_unknown,
        exclude_unknown=exclude_unknown,
    )
    dimensions = {
        DIM_SOURCE_AND_TEXT: DimensionComparison(
            changed=bool(_dedupe_reasons(all_source_reasons)),
            reasons=_dedupe_reasons(all_source_reasons),
        ),
        DIM_STRUCTURE_PROTECTION: DimensionComparison(
            changed=bool(_dedupe_reasons(all_protection_reasons)),
            reasons=_dedupe_reasons(all_protection_reasons),
        ),
        DIM_GLOSSARY_AND_CONTEXT: DimensionComparison(
            changed=bool(_dedupe_reasons(all_glossary_ctx_reasons)),
            reasons=_dedupe_reasons(all_glossary_ctx_reasons),
        ),
        DIM_MODEL_AND_PARAMS: model_dim,
        DIM_RUN_POLICY: policy_dim,
    }
    return DeriveReusePlan(
        source_run_id=source.run_id,
        engine=engine,
        reuse_accepted_on_model_change=bool(reuse_accepted_on_model_change),
        reuse_frozen_context=bool(reuse_frozen_context),
        retry_unknown=bool(retry_unknown),
        exclude_unknown=bool(exclude_unknown),
        retrieval_enabled=bool(retrieval_enabled),
        model_change_detected=model_change_detected,
        model_comparison=model_cmp,
        dimensions=dimensions,
        outcome_unknown_ids=tuple(sorted(source.outcome_unknown_ids)),
        outcome_unknown_decision_required=decision_required,
        outcome_unknown_mode=unknown_mode,
        chunk_decisions=tuple(chunk_decisions),
        source_has_compatibility_manifest=source.compatibility_manifest is not None,
        warnings=_dedupe_reasons(warnings),
    )


def _sugarcube_base_prompt_payload(
    request: translation_plan.TranslationRequest,
    baseline_texts: Mapping[str, list] | None = None,
) -> dict[str, Any]:
    """Return SugarCube canonical prompt payload without mutable project_context."""
    payload = json.loads(request.user_prompt or '{}')
    if isinstance(payload, dict):
        payload.pop('project_context', None)
        if baseline_texts and request.request_id in baseline_texts:
            # Re-project using the same target/context split over baseline rows.
            base_rows = list(baseline_texts[request.request_id])
            if 'targets' in payload and 'context' in payload:
                expected = set(payload.get('expected_ids') or ())
                ordered = [{**row, 'source_order': idx} for idx, row in enumerate(base_rows)]
                targets, context = translation_core.partition_prompt_rows(
                    ordered, list(payload.get('expected_ids') or ()), output_id_key='occurrence_id',
                )
                payload['targets'] = targets
                payload['context'] = context
                _ = expected
        return payload
    return {}


def analyze_sugarcube_derive_reuse(
    source: VerifiedDeriveSource,
    current_plan_build: Any,
    *,
    current_policy: Mapping[str, Any] | None = None,
    reuse_validator: Callable[[str, Any], bool],
    reuse_accepted_on_model_change: bool = False,
    retry_unknown: bool = False,
    exclude_unknown: bool = False,
    current_baseline_texts: Mapping[str, list] | None = None,
) -> DeriveReusePlan:
    """Analyze 5-layer compatibility for SugarCube durable Sync derivation."""
    cur_plan = (
        current_plan_build.plan.to_dict()
        if hasattr(current_plan_build.plan, 'to_dict')
        else dict(current_plan_build.plan)
    )
    cur_requests = list(current_plan_build.requests or ())
    cur_chunks = list(cur_plan.get('chunks') or ())
    src_identity = dict(source.plan.get('source_identity') or {})
    cur_identity = dict(cur_plan.get('source_identity') or {})

    cur_gen = dict(cur_requests[0].generation_config or {}) if cur_requests else {}
    model_dim, model_cmp = _compare_model_and_params(
        source.plan.get('model_profile_snapshot') or {},
        cur_plan.get('model_profile_snapshot') or {},
        source.sample_generation_config,
        cur_gen,
    )
    policy_dim = _compare_run_policy(
        source.policy,
        current_policy or {},
        source.sample_generation_config,
        cur_gen,
    )
    model_change_detected = model_dim.changed

    global_source_reasons: list[str] = []
    if canonical_json(src_identity) != canonical_json(cur_identity):
        # Output path change alone is already rejected by SugarCube source check; keep explicit reason.
        global_source_reasons.append('source_file_changed')

    global_ctx_reasons: list[str] = []
    src_ctx = dict(source.plan.get('context_policy') or {})
    cur_ctx = dict(cur_plan.get('context_policy') or {})
    if src_ctx.get('prompt_version') != cur_ctx.get('prompt_version') or (
        src_ctx.get('request_grouping') != cur_ctx.get('request_grouping')
    ):
        global_ctx_reasons.append('retrieval_policy_changed')

    all_source_reasons = list(global_source_reasons)
    all_ctx_reasons = list(global_ctx_reasons)
    retry_unknown_ids = source.outcome_unknown_ids if retry_unknown else frozenset()
    chunk_decisions: list[ChunkDeriveDecision] = []

    for cur_req, cur_chunk in zip(cur_requests, cur_chunks):
        chunk_id = str(cur_req.chunk_id)
        file_rel = str(cur_chunk.get('file_rel_path') or '')
        expected_ids = tuple(str(x) for x in cur_req.expected_ids)
        chunk_src_reasons = list(global_source_reasons)
        chunk_ctx_reasons = list(global_ctx_reasons)
        src_root_id = ''

        if expected_ids in source.duplicate_expected_ids:
            chunk_src_reasons.append('chunk_scope_changed')
        else:
            src_root_id = source.root_id_by_expected_ids.get(expected_ids, '')
            if not src_root_id:
                chunk_src_reasons.append('chunk_scope_changed')

        if src_root_id:
            src_req = source.roots_by_id[src_root_id]
            base_digest_key = 'sugarcube_request_before_project_context_sha256'
            src_base_digest = (src_req.transport_metadata or {}).get(base_digest_key)
            cur_base_digest = (cur_req.transport_metadata or {}).get(base_digest_key)
            if src_base_digest and cur_base_digest and src_base_digest == cur_base_digest:
                pass
            elif src_req.system_instruction != cur_req.system_instruction:
                chunk_src_reasons.append('source_text_changed')
            elif cur_req.response_schema != src_req.response_schema:
                chunk_src_reasons.append('source_text_changed')
            else:
                try:
                    src_base = _sugarcube_base_prompt_payload(src_req)
                    cur_base = _sugarcube_base_prompt_payload(cur_req, current_baseline_texts)
                    if canonical_json(src_base) != canonical_json(cur_base):
                        chunk_src_reasons.append('source_text_changed')
                except (TypeError, ValueError, json.JSONDecodeError):
                    chunk_src_reasons.append('source_text_changed')

        chunk_src_reasons_t = _dedupe_reasons(chunk_src_reasons)
        chunk_ctx_reasons_t = _dedupe_reasons(chunk_ctx_reasons)
        all_source_reasons.extend(chunk_src_reasons_t)
        all_ctx_reasons.extend(chunk_ctx_reasons_t)

        blockers = _dedupe_reasons((*chunk_src_reasons_t, *chunk_ctx_reasons_t))
        translation_content_compatible = bool(src_root_id and not blockers)

        reusable_ids: list[str] = []
        opt_in_ids: list[str] = []
        retranslate_ids: list[str] = []
        item_reasons: dict[str, str] = {}
        root_winners = source.winners_by_root.get(src_root_id, {}) if src_root_id else {}

        for item_id in expected_ids:
            if not translation_content_compatible:
                retranslate_ids.append(item_id)
                item_reasons[item_id] = blockers[0] if blockers else 'chunk_scope_changed'
                continue
            reason, is_reusable, is_opt_in = _evaluate_winner_item(
                item_id,
                root_winners.get(item_id),
                retry_unknown_ids=retry_unknown_ids,
                reuse_validator=reuse_validator,
                model_change_detected=model_change_detected,
                reuse_accepted_on_model_change=reuse_accepted_on_model_change,
            )
            if is_reusable:
                reusable_ids.append(item_id)
            else:
                retranslate_ids.append(item_id)
                item_reasons[item_id] = reason
                if is_opt_in:
                    opt_in_ids.append(item_id)

        chunk_decisions.append(ChunkDeriveDecision(
            chunk_id=chunk_id,
            file_rel_path=file_rel,
            current_request_id=str(cur_req.request_id),
            source_root_request_id=src_root_id,
            expected_ids=expected_ids,
            retrieval_reusable=False,
            retrieval_reasons=(),
            frozen_retrieval_text='',
            frozen_analysis_text='',
            frozen_retrieval_diagnostics={},
            frozen_analysis_diagnostics={},
            frozen_legacy_glossary_matching=False,
            translation_content_compatible=translation_content_compatible,
            translation_reusable=bool(reusable_ids),
            translation_blocked_reasons=blockers,
            reusable_item_ids=tuple(reusable_ids),
            opt_in_reusable_item_ids=tuple(opt_in_ids),
            retranslate_item_ids=tuple(retranslate_ids),
            item_reasons=item_reasons,
        ))

    decision_required, unknown_mode = _extract_outcome_unknown_mode(
        source.outcome_unknown_ids,
        source_run_id=source.run_id,
        decisions=chunk_decisions,
        retry_unknown=retry_unknown,
        exclude_unknown=exclude_unknown,
    )
    dimensions = {
        DIM_SOURCE_AND_TEXT: DimensionComparison(
            changed=bool(_dedupe_reasons(all_source_reasons)),
            reasons=_dedupe_reasons(all_source_reasons),
        ),
        DIM_STRUCTURE_PROTECTION: DimensionComparison(changed=False, reasons=()),
        DIM_GLOSSARY_AND_CONTEXT: DimensionComparison(
            changed=bool(_dedupe_reasons(all_ctx_reasons)),
            reasons=_dedupe_reasons(all_ctx_reasons),
        ),
        DIM_MODEL_AND_PARAMS: model_dim,
        DIM_RUN_POLICY: policy_dim,
    }
    return DeriveReusePlan(
        source_run_id=source.run_id,
        engine='sugarcube',
        reuse_accepted_on_model_change=bool(reuse_accepted_on_model_change),
        reuse_frozen_context=False,
        retry_unknown=bool(retry_unknown),
        exclude_unknown=bool(exclude_unknown),
        retrieval_enabled=False,
        model_change_detected=model_change_detected,
        model_comparison=model_cmp,
        dimensions=dimensions,
        outcome_unknown_ids=tuple(sorted(source.outcome_unknown_ids)),
        outcome_unknown_decision_required=decision_required,
        outcome_unknown_mode=unknown_mode,
        chunk_decisions=tuple(chunk_decisions),
        source_has_compatibility_manifest=False,
    )
