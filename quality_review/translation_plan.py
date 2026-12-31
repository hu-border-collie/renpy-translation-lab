# -*- coding: utf-8 -*-
"""Execution-strategy-neutral translation plan (issue #346).

A :class:`TranslationPlan` captures the semantic contract the model must see —
translation units, chunk grouping, prompts, response schema, and assembled
context. Executors (the sync runtime and the Gemini batch builder, wired in
#346 P2/P3) consume the plan instead of assembling their own prompts; the
transport layer may only add envelopes, job ids, and scheduling metadata on
top of :class:`TranslationRequest`.

Hard constraints (enforced by tests):

* no optional SDK imports, no network access, no credential values — profile
  snapshots pass through :func:`redact_sensitive` before entering a plan;
* identical inputs rebuild byte-identical plans: every id and fingerprint is
  content-derived via :func:`canonical_json`, never time- or randomness-based,
  and unordered inputs (sets) are canonicalized before hashing;
* ``run_id`` is an audit label only; retrieved content is captured by
  ``prompt_fingerprint``, not by ``plan_id``;
* retrieval and analysis layer texts are budgeted, newline-normalized, and
  joined on a fixed blank-line separator; their ``char_used`` counts exactly
  the bytes the canonical prompt embeds. The required/local/project layers
  are canonical renderings owned by the ``translation_core`` prompt builders
  and are accounted in the assembly for budget and diagnostics only — the
  request's ``user_prompt`` stays the authoritative record of what the model
  sees.
"""

from dataclasses import dataclass, field
from typing import Any
import difflib
import hashlib
import json
import re
from collections.abc import Mapping

from providers import model_profile
from quality_review import glossary_matching
from quality_review import translation_core
from quality_review import structure_protection

PLAN_SCHEMA_VERSION = 1

STRATEGY_SYNC = model_profile.ExecutionStrategy.SYNC.value
STRATEGY_GEMINI_BATCH = model_profile.ExecutionStrategy.GEMINI_BATCH.value
EXECUTION_STRATEGIES = (STRATEGY_SYNC, STRATEGY_GEMINI_BATCH)

CANONICAL_TEMPERATURE = 0.2  # D6

CONTEXT_LAYER_REQUIRED = 'required'
CONTEXT_LAYER_LOCAL = 'local'
CONTEXT_LAYER_PROJECT = 'project'
CONTEXT_LAYER_RETRIEVAL = 'retrieval'
CONTEXT_LAYER_ANALYSIS = 'analysis'
CONTEXT_LAYER_RANKS = {
    CONTEXT_LAYER_REQUIRED: 1,
    CONTEXT_LAYER_LOCAL: 2,
    CONTEXT_LAYER_PROJECT: 3,
    CONTEXT_LAYER_RETRIEVAL: 4,
    CONTEXT_LAYER_ANALYSIS: 5,
}

# Keys are normalized (lowercased, '-'/'_'/' ' stripped) before matching so
# header spellings like ``X-Api-Key`` are caught. ``token`` matches by suffix
# (``X-Token`` → ``xtoken``): a bare substring rule would redact legitimate
# token-count keys such as ``max_output_tokens`` / ``usage_tokens`` — plural
# ``tokens`` never matches the singular suffix.
_SENSITIVE_KEY_SUBSTRINGS = (
    'apikey',
    'authorization',
    'authsecret',
    'accesstoken',
    'authtoken',
    'refreshtoken',
    'idtoken',
    'secret',
    'password',
    'credentialvalue',
    'bearer',
    'accesskey',
    'privatekey',
    'clientkey',
    'signingkey',
)
_SENSITIVE_KEY_SUFFIXES = ('token',)
_REDACTED_KEY_ALLOWLIST = ('credential_ref', 'credential_refs')
REDACTED_VALUE = '[redacted]'


def _normalize_sensitive_key(key):
    return re.sub(r'[-_ ]', '', str(key).lower())


def _is_sensitive_key(key):
    if str(key) in _REDACTED_KEY_ALLOWLIST:
        return False
    normalized = _normalize_sensitive_key(key)
    if normalized.endswith(_SENSITIVE_KEY_SUFFIXES):
        return True
    return any(marker in normalized for marker in _SENSITIVE_KEY_SUBSTRINGS)


def redact_sensitive(value):
    """Recursively replace credential-shaped values with a redaction marker.

    Keys whose normalized name carries API key, authorization, secret,
    password, or bearer markers — or ends with a singular ``token`` suffix
    (``X-Token``, ``session_token``) — have their values replaced wholesale,
    including header spellings like ``X-Api-Key``. Plural count keys
    (``max_output_tokens``) stay intact. ``credential_ref`` objects pass
    through: they hold lookup references (slot ids, env var names), never
    credential values (see ``model_profile.CredentialRef``).
    """
    if isinstance(value, Mapping):
        redacted = {}
        for key, item in value.items():
            if _is_sensitive_key(key):
                redacted[str(key)] = REDACTED_VALUE
            else:
                redacted[str(key)] = redact_sensitive(item)
        return redacted
    if isinstance(value, (list, tuple)):
        return [redact_sensitive(item) for item in value]
    return value

CONTEXT_TOKEN_ESTIMATE_METHOD = 'char_upper_bound'


# --- Stable serialization and fingerprints ------------------------------------


def canonical_json(value):
    """Serialize ``value`` deterministically for hashing or golden fixtures.

    Keys are sorted, separators are compact, non-ASCII passes through, and
    NaN/Infinity are rejected so the output is a stable UTF-8 byte sequence.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )


def sha256_hex(text):
    return hashlib.sha256(str(text).encode('utf-8')).hexdigest()


def short_fingerprint(text):
    """16-hex content fingerprint used for plan/request/prompt identity."""
    return sha256_hex(text)[:16]


def canonical_semantic_request(request):
    """Return the canonical bytes used to compare executor-neutral requests."""
    if isinstance(request, TranslationRequest):
        payload = request.semantic_payload()
    elif isinstance(request, Mapping):
        payload = {
            'system_instruction': str(request.get('system_instruction') or ''),
            'user_prompt': str(request.get('user_prompt') or ''),
            'response_schema': dict(request.get('response_schema') or {}),
            'expected_ids': list(request.get('expected_ids') or []),
            'context_assembly': dict(request.get('context_assembly') or {}),
        }
    else:
        raise TypeError('request must be a TranslationRequest or mapping')
    return canonical_json(payload)


def recompute_request_fingerprints(request):
    """Recompute semantic and audit fingerprints without trusting stored fields."""
    if not isinstance(request, TranslationRequest):
        request = TranslationRequest.from_dict(request)
    prompt_fingerprint = short_fingerprint(canonical_semantic_request(request))
    request_fingerprint = short_fingerprint(canonical_json({
        'prompt_fingerprint': prompt_fingerprint,
        'generation_config': dict(request.generation_config or {}),
        'transport_metadata': dict(request.transport_metadata or {}),
    }))
    return prompt_fingerprint, request_fingerprint


def plan_diff(left_requests, right_requests, *, left_label='sync', right_label='gemini_batch'):
    """Compare normalized model-visible requests and return a readable report.

    Transport and generation metadata are intentionally excluded.  Request
    pairs are matched by position because stable request ids include the
    execution strategy through ``plan_id`` while chunk order is shared.
    """
    left = list(left_requests or [])
    right = list(right_requests or [])
    entries = []
    for index in range(max(len(left), len(right))):
        left_request = left[index] if index < len(left) else None
        right_request = right[index] if index < len(right) else None
        left_text = (
            canonical_semantic_request(left_request)
            if left_request is not None
            else canonical_json({'missing_request': True})
        )
        right_text = (
            canonical_semantic_request(right_request)
            if right_request is not None
            else canonical_json({'missing_request': True})
        )
        if left_text == right_text:
            continue
        left_chunk = str(
            getattr(left_request, 'chunk_id', '')
            or ((left_request or {}).get('chunk_id') if isinstance(left_request, Mapping) else '')
            or '<missing>'
        )
        right_chunk = str(
            getattr(right_request, 'chunk_id', '')
            or ((right_request or {}).get('chunk_id') if isinstance(right_request, Mapping) else '')
            or '<missing>'
        )
        unified = '\n'.join(difflib.unified_diff(
            json.dumps(json.loads(left_text), ensure_ascii=False, indent=2, sort_keys=True).splitlines(),
            json.dumps(json.loads(right_text), ensure_ascii=False, indent=2, sort_keys=True).splitlines(),
            fromfile=f'{left_label}:{left_chunk}',
            tofile=f'{right_label}:{right_chunk}',
            lineterm='',
        ))
        entries.append({
            'index': index,
            'left_chunk_id': left_chunk,
            'right_chunk_id': right_chunk,
            'unified_diff': unified,
        })
    return {
        'equivalent': not entries,
        'left_label': str(left_label),
        'right_label': str(right_label),
        'left_request_count': len(left),
        'right_request_count': len(right),
        'differences': entries,
    }


def format_plan_diff(report):
    """Format :func:`plan_diff` output for logs, tests, and review artifacts."""
    payload = dict(report or {})
    if payload.get('equivalent'):
        return (
            'TranslationPlan semantic requests are equivalent '
            f"({int(payload.get('left_request_count') or 0)} requests)."
        )
    lines = [
        'TranslationPlan semantic request mismatch: '
        f"{payload.get('left_label') or 'left'}="
        f"{int(payload.get('left_request_count') or 0)}, "
        f"{payload.get('right_label') or 'right'}="
        f"{int(payload.get('right_request_count') or 0)}."
    ]
    for entry in payload.get('differences') or []:
        lines.append(
            f"request[{int(entry.get('index') or 0)}] "
            f"{entry.get('left_chunk_id') or '<missing>'} <> "
            f"{entry.get('right_chunk_id') or '<missing>'}"
        )
        if entry.get('unified_diff'):
            lines.append(str(entry['unified_diff']))
    return '\n'.join(lines)


def validate_plan_fingerprint(payload):
    """Validate a persisted plan fingerprint without rebuilding its prompts."""
    if not isinstance(payload, Mapping):
        raise ValueError('TranslationPlan must be an object.')
    if int(payload.get('schema_version') or 0) != PLAN_SCHEMA_VERSION:
        raise ValueError('Unsupported TranslationPlan schema version.')
    fingerprint_payload = dict(payload)
    recorded = str(fingerprint_payload.pop('plan_fingerprint', '') or '')
    fingerprint_payload.pop('run_id', None)
    expected = short_fingerprint(canonical_json(fingerprint_payload))
    if not recorded or recorded != expected:
        raise ValueError('TranslationPlan fingerprint is invalid or stale.')
    return recorded


def refresh_plan_fingerprint(payload):
    """Return a deep-copied plan payload with a freshly computed fingerprint."""
    refreshed = json.loads(canonical_json(dict(payload or {})))
    fingerprint_payload = dict(refreshed)
    fingerprint_payload.pop('plan_fingerprint', None)
    fingerprint_payload.pop('run_id', None)
    refreshed['plan_fingerprint'] = short_fingerprint(
        canonical_json(fingerprint_payload)
    )
    return refreshed


def is_material_context_drop(entry):
    """Return whether a drop record represents model-visible context loss."""
    entry = dict(entry or {})
    if (
        entry.get('reason') == 'duplicate_text'
        and int(entry.get('char_used') or 0) <= 0
    ):
        return False
    return True


def summarize_request_diagnostics(request_summaries):
    """Aggregate stable trim/drop/provider counters from request summaries.

    Provider payloads are intentionally summarized by status and reason only;
    the detailed, credential-free payload remains attached to each context
    layer for diagnostics and golden comparisons.
    """
    summaries = list(request_summaries or [])
    provider_status_counts = {}
    provider_downgrade_reasons = {}
    provider_diagnostic_requests = 0
    provider_downgrade_count = 0

    def provider_status(provider_name, payload):
        if not isinstance(payload, Mapping):
            return 'invalid'
        if payload.get('enabled') is False:
            return 'disabled'
        if payload.get('injectable') is False:
            reason = str(payload.get('reason') or 'not_injectable')
            return 'disabled' if reason == 'injection_disabled' else reason
        compatibility = payload.get('embedding_compatibility')
        if isinstance(compatibility, Mapping) and compatibility.get('compatible') is False:
            return 'incompatible'
        reason = payload.get('failure_reason') or payload.get('reason')
        if reason:
            return str(reason)
        if int(payload.get('source_context_budget_dropped_count') or 0) > 0:
            return 'budget_cropped'
        if int(payload.get('stale_hits_skipped') or 0) > 0:
            return 'stale_hits_skipped'
        if int(payload.get('truncated_count') or 0) > 0:
            return 'excerpt_cropped'
        return 'available'

    for summary in summaries:
        request_has_provider_diagnostic = False
        for layer in ((summary.get('context_diagnostics') or {}).get('layers') or []):
            provider = ((layer or {}).get('diagnostics') or {}).get('provider')
            if not isinstance(provider, Mapping):
                continue
            for provider_name, payload in provider.items():
                if provider_name == 'embedding_provider':
                    continue
                request_has_provider_diagnostic = True
                status = provider_status(provider_name, payload)
                key = f'{provider_name}:{status}'
                provider_status_counts[key] = provider_status_counts.get(key, 0) + 1
                if status not in {
                    'available',
                    'disabled',
                    'empty_query',
                    'excerpt_cropped',
                    'stale_hits_skipped',
                }:
                    provider_downgrade_count += 1
                    provider_downgrade_reasons[key] = (
                        provider_downgrade_reasons.get(key, 0) + 1
                    )
        if request_has_provider_diagnostic:
            provider_diagnostic_requests += 1

    return {
        'request_count': len(summaries),
        'context_truncated_requests': sum(
            1
            for summary in summaries
            if any(
                bool((layer or {}).get('truncated'))
                for layer in (
                    (summary.get('context_diagnostics') or {}).get('layers') or []
                )
            )
        ),
        'context_dropped_entries': sum(
            1
            for summary in summaries
            for entry in (
                (summary.get('context_diagnostics') or {}).get('dropped') or []
            )
            if is_material_context_drop(entry)
        ),
        'context_provider_diagnostic_requests': provider_diagnostic_requests,
        'context_provider_downgrade_count': provider_downgrade_count,
        'context_provider_status_counts': provider_status_counts,
        'context_provider_downgrade_reasons': provider_downgrade_reasons,
    }


def derive_translation_plan_payload(parent_payload, request_payloads, *, derivation_kind):
    """Create a signed child-plan view for split or D7-derived requests.

    The parent plan remains immutable.  The child keeps its semantic ``plan_id``
    and full-project source identity, but binds only the requests that the child
    package can dispatch. Retry request lineage remains in each request's
    transport metadata and is also recorded in the plan artifacts.
    """
    validate_plan_fingerprint(parent_payload)
    parent = json.loads(canonical_json(dict(parent_payload or {})))
    parent_chunks = {
        str((chunk or {}).get('chunk_id') or ''): dict(chunk or {})
        for chunk in parent.get('chunks') or []
    }
    parent_summaries_by_chunk = {
        str((summary or {}).get('chunk_id') or ''): dict(summary or {})
        for summary in parent.get('request_summaries') or []
    }
    parent_request_ids = {
        str((summary or {}).get('request_id') or '')
        for summary in parent.get('request_summaries') or []
    }
    summaries = []
    chunks = []
    for index, payload in enumerate(request_payloads or [], start=1):
        raw = (
            payload.to_dict()
            if isinstance(payload, TranslationRequest)
            else dict(payload or {})
        )
        request = TranslationRequest.from_dict(raw)
        prompt_fingerprint, request_fingerprint = recompute_request_fingerprints(
            request
        )
        if (
            request.plan_id != str(parent.get('plan_id') or '')
            or request.prompt_fingerprint != prompt_fingerprint
            or request.request_fingerprint != request_fingerprint
        ):
            raise ValueError('Child TranslationPlan request fingerprint is stale.')
        parent_summary = parent_summaries_by_chunk.get(request.chunk_id)
        exact_parent_request = bool(
            parent_summary
            and str(parent_summary.get('request_id') or '') == request.request_id
            and str(parent_summary.get('prompt_fingerprint') or '')
            == prompt_fingerprint
            and str(parent_summary.get('request_fingerprint') or '')
            == request_fingerprint
        )
        retry_parent_request_id = str(
            (request.transport_metadata or {}).get('retry_parent_request_id') or ''
        )
        if not exact_parent_request and (
            str(derivation_kind or '') != 'retry'
            or retry_parent_request_id not in parent_request_ids
        ):
            raise ValueError(
                'Child TranslationPlan request is not bound to its parent plan.'
            )
        summaries.append(request.summary())
        existing = parent_chunks.get(request.chunk_id)
        if existing is not None:
            chunks.append(existing)
            continue
        items = list(raw.get('items') or [])
        chunks.append({
            'chunk_id': request.chunk_id or str(raw.get('key') or ''),
            'chunk_index': int(raw.get('chunk_index') or index),
            'file_rel_path': str(raw.get('file_rel_path') or ''),
            'file_path': str(raw.get('file_path') or ''),
            'line_numbers': list(raw.get('line_numbers') or [
                item.get('line') for item in items if item.get('line') is not None
            ]),
            'unit_ids': list(request.expected_ids),
            'source_char_count': int(raw.get('source_char_count') or sum(
                len(str(item.get('source', item.get('text', '')) or ''))
                for item in items
            )),
            'context_window_spec': dict(raw.get('context_window_spec') or {}),
        })
    artifacts = dict(parent.get('artifacts') or {})
    artifacts['derivation'] = {
        'kind': str(derivation_kind or 'child'),
        'parent_plan_id': str(parent.get('plan_id') or ''),
        'parent_plan_fingerprint': str(parent.get('plan_fingerprint') or ''),
    }
    parent['chunks'] = chunks
    parent['request_summaries'] = summaries
    parent['artifacts'] = artifacts
    return refresh_plan_fingerprint(parent)


def manifest_source_engine(manifest: Mapping) -> str:
    """Read the frozen source engine, or return an empty string for legacy records."""
    plan = manifest.get('translation_plan')
    identity = plan.get('source_identity') if isinstance(plan, Mapping) else None
    engine = identity.get('engine') if isinstance(identity, Mapping) else None
    return engine if isinstance(engine, str) else ''


def source_identity_differences(expected, actual):
    """Return stable, non-sensitive source/adapter identity mismatch codes."""
    expected = dict(expected or {})
    actual = dict(actual or {})
    differences = []
    for field, code in (
        ('engine', 'engine_changed'),
        ('adapter_version', 'adapter_version_changed'),
        ('project_identity_digest', 'project_identity_changed'),
        ('source_snapshot_fingerprint', 'source_snapshot_changed'),
        ('file_digests', 'source_file_digests_changed'),
        ('material_identity', 'material_identity_changed'),
    ):
        if canonical_json(expected.get(field) or ({} if field == 'file_digests' else '')) != canonical_json(
            actual.get(field) or ({} if field == 'file_digests' else '')
        ):
            differences.append(code)
    return differences


def _canonical_term_sequence(terms):
    """Deterministic sequence for term iterables of any collection type.

    A bare ``str`` is treated as one single term, never split into
    characters. Lists and tuples keep their given order (deduplicated);
    ``set`` / ``frozenset`` are sorted, because set iteration order is
    ``PYTHONHASHSEED``-dependent and plan ids must be reproducible across
    processes.
    """
    if isinstance(terms, str):
        items = [terms]
    else:
        items = list(terms or [])
        if isinstance(terms, (set, frozenset)):
            items.sort()
    seen = set()
    ordered = []
    for item in items:
        marker = repr(item)
        if marker in seen:
            continue
        seen.add(marker)
        ordered.append(item)
    return ordered


# --- Chunking policy and stable ids (D4) --------------------------------------


@dataclass(frozen=True)
class ChunkPolicy:
    """D4-A: shared chunk grouping for both execution strategies."""

    max_items: int = translation_core.CANONICAL_CHUNK_MAX_ITEMS
    max_chars: int = translation_core.CANONICAL_CHUNK_MAX_CHARS

    def to_dict(self):
        return {'max_items': int(self.max_items), 'max_chars': int(self.max_chars)}


@dataclass(frozen=True)
class ContextPolicy:
    """D1/D5: local-window algorithm limits and reference-block budgets."""

    local_context_before: int = translation_core.CANONICAL_LOCAL_CONTEXT_BEFORE
    local_context_after: int = translation_core.CANONICAL_LOCAL_CONTEXT_AFTER
    history_char_limit: int = translation_core.CANONICAL_HISTORY_CHAR_LIMIT
    story_char_limit: int = translation_core.CANONICAL_STORY_CHAR_LIMIT
    source_index_char_limit: int = 0
    analysis_char_limit: int = translation_core.CANONICAL_ANALYSIS_CHAR_LIMIT
    include_source_text: bool = translation_core.CANONICAL_INCLUDE_SOURCE_TEXT
    include_translation_memory: bool = True
    story_block_suffix: str = translation_core.CANONICAL_STORY_BLOCK_SUFFIX
    total_char_limit: int = 0

    def to_dict(self):
        return {
            'local_context_before': int(self.local_context_before),
            'local_context_after': int(self.local_context_after),
            'history_char_limit': int(self.history_char_limit),
            'story_char_limit': int(self.story_char_limit),
            'source_index_char_limit': int(self.source_index_char_limit),
            'analysis_char_limit': int(self.analysis_char_limit),
            'include_source_text': bool(self.include_source_text),
            'include_translation_memory': bool(self.include_translation_memory),
            'story_block_suffix': self.story_block_suffix,
            'total_char_limit': int(self.total_char_limit),
        }


def build_chunk_id(file_rel_path, chunk_number):
    """Legacy batch chunk-key form: ``sha1(path)[:10]-NNNNN``."""
    return f"{translation_core.file_hash_key(file_rel_path)}-{int(chunk_number):05d}"


def build_request_id(plan_id, chunk_id, expected_ids):
    payload = {
        'plan_id': str(plan_id),
        'chunk_id': str(chunk_id),
        'expected_ids': [str(item) for item in expected_ids or []],
    }
    return short_fingerprint(canonical_json(payload))


# --- Local context window (D1: scene-aware file order, issue #410) ------------

EXPLICIT_SCENE_KEYS = ('scene_boundary', 'route_id')
CONTEXT_BOUNDARY_FILE_ORDER = 'file_order'
CONTEXT_BOUNDARY_SHARED_BLOCK = 'shared_block_label'
CONTEXT_BOUNDARY_EXPLICIT_SCENE = 'explicit_scene'


def _task_text_len(item):
    text = (item or {}).get('text')
    return len(text) if isinstance(text, str) else 0


def _item_block_name(item):
    return str((item or {}).get('block_name') or '')


def _item_id(item):
    return str((item or {}).get('id') or '')


def _block_name_counts(sequence):
    counts = {}
    for item in sequence or ():
        name = _item_block_name(item)
        if name:
            counts[name] = counts.get(name, 0) + 1
    return counts


def _explicit_scene_token(item):
    mapping = item or {}
    for key in EXPLICIT_SCENE_KEYS:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return f'{key}:{value.strip()}'
    return ''


def _context_stop_reason(current, neighbor, block_counts):
    """Return why the window must stop between ``current`` and ``neighbor``.

    Unique per-item translate block IDs are not scene boundaries (issue #410).
    A ``block_name`` is only a label/scene signal when it groups two or more
    items in the sequence. Explicit ``scene_boundary`` / ``route_id`` values
    always bound when both sides are present and differ. Missing scene
    metadata degrades to file order instead of inventing a control-flow graph.
    """
    current_scene = _explicit_scene_token(current)
    neighbor_scene = _explicit_scene_token(neighbor)
    if current_scene and neighbor_scene and current_scene != neighbor_scene:
        return CONTEXT_BOUNDARY_EXPLICIT_SCENE
    current_block = _item_block_name(current)
    neighbor_block = _item_block_name(neighbor)
    if current_block and neighbor_block and current_block != neighbor_block:
        if (
            (current or {}).get('mv_context') is not None
            or (neighbor or {}).get('mv_context') is not None
        ):
            return CONTEXT_BOUNDARY_SHARED_BLOCK
        if block_counts.get(current_block, 0) >= 2 or block_counts.get(neighbor_block, 0) >= 2:
            return CONTEXT_BOUNDARY_SHARED_BLOCK
    return ''


def _target_span_in_sequence(sequence, target_items, fallback_start, fallback_end):
    """Locate the TARGET slice inside a (possibly larger) context sequence.

    When every TARGET id is present, the span is the inclusive min/max index.
    If the sequence is the same pending-task list used for chunking, the
    original ``fallback_start``/``fallback_end`` remain valid. Otherwise an
    unaligned sequence must not reuse those offsets: a one-item patch job
    would otherwise treat the start of a longer file sequence as context.
    """
    sequence = list(sequence or ())
    if not target_items:
        return fallback_start, fallback_end, False
    id_index = {}
    for index, item in enumerate(sequence):
        item_id = _item_id(item)
        if item_id and item_id not in id_index:
            id_index[item_id] = index
    indices = []
    aligned = True
    for item in target_items:
        item_id = _item_id(item)
        if item_id not in id_index:
            aligned = False
            break
        indices.append(id_index[item_id])
    if aligned and indices:
        # Inclusive min/max keeps already-translated neighbors that sit
        # between TARGET items inside the span. build_local_context_window
        # lifts those interior non-TARGET rows into CONTEXT BETWEEN.
        return min(indices), max(indices) + 1, False
    if (
        0 <= fallback_start < fallback_end <= len(sequence)
        and [_item_id(item) for item in sequence[fallback_start:fallback_end]]
        == [_item_id(item) for item in target_items]
    ):
        return fallback_start, fallback_end, False
    # Empty neighbor window: treat the whole sequence as the TARGET span so
    # before/after walks have nowhere to go.
    return 0, len(sequence), True


def context_item_from_unit(unit):
    """Project a TranslationUnit into the local-context sequence (issue #410)."""
    metadata = unit.metadata if isinstance(getattr(unit, 'metadata', None), Mapping) else {}
    source = str(getattr(unit, 'source', '') or getattr(unit, 'text', '') or '')
    live = str(getattr(unit, 'current_translation', '') or '')
    text = str(getattr(unit, 'text', '') or source)
    role = 'translated' if live and live != source else 'pending'
    if role == 'translated':
        text = source or text
    item = {
        'id': str(getattr(unit, 'id', '') or ''),
        'text': text,
        'source': source,
        'current_translation': live,
        'role': role,
        'speaker_id': str(getattr(unit, 'speaker_id', '') or ''),
        'speaker_name': str(getattr(unit, 'speaker_name', '') or ''),
        'block_name': str(metadata.get('block_name') or ''),
        'file_rel_path': str(getattr(unit, 'file_rel_path', '') or ''),
        'line': int(getattr(unit, 'line', 0) or 0),
    }
    if isinstance(metadata.get('mv_context'), Mapping):
        item['mv_context'] = dict(metadata['mv_context'])
    if isinstance(metadata.get('mv_context_evidence'), Mapping):
        item['mv_context_evidence'] = dict(metadata['mv_context_evidence'])
    for key in EXPLICIT_SCENE_KEYS:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            item[key] = value.strip()
    return item


def _unit_sort_key(unit):
    metadata = getattr(unit, 'metadata', None)
    mv_ctx = metadata.get('mv_context') if isinstance(metadata, Mapping) else None
    json_path = mv_ctx.get('json_path') if isinstance(mv_ctx, Mapping) else None
    if isinstance(json_path, (list, tuple)) and json_path:
        canonical = tuple(
            (0, part) if type(part) is int else (1, str(part))
            for part in json_path
        )
        return (0, canonical, str(getattr(unit, 'id', '') or ''))
    return (
        1,
        int(getattr(unit, 'line', 0) or 0),
        int(getattr(unit, 'start', 0) or 0),
        str(getattr(unit, 'id', '') or ''),
    )


def units_by_file_from_occurrences(occurrences):
    """Group adapter occurrence units by ``file_rel_path`` (issue #410)."""
    units_by_file = {}
    for occurrence in occurrences or ():
        unit = getattr(occurrence, 'unit', None)
        if unit is None:
            continue
        rel_path = str(getattr(unit, 'file_rel_path', '') or '')
        if rel_path:
            units_by_file.setdefault(rel_path, []).append(unit)
    return units_by_file


def attach_context_items_from_units(file_jobs, units_by_file):
    """Fill ``context_items`` from file-ordered units (pending + translated)."""
    for job in file_jobs or ():
        rel_path = str((job or {}).get('file_rel_path') or '')
        units = list((units_by_file or {}).get(rel_path) or ())
        units.sort(key=_unit_sort_key)
        if units:
            job['context_items'] = [context_item_from_unit(unit) for unit in units]
        else:
            job.setdefault('context_items', list((job or {}).get('tasks') or []))
    return file_jobs


def _trim_interleaved_context(items, before_limit, after_limit):
    """Keep interior neighbors nearest the TARGET edges within the local budget."""
    items = list(items or ())
    head_n = max(0, int(after_limit))
    tail_n = max(0, int(before_limit))
    limit = head_n + tail_n
    if not items or limit <= 0:
        return [], bool(items)
    if len(items) <= limit:
        return items, False
    if head_n <= 0:
        return items[-tail_n:], True
    if tail_n <= 0:
        return items[:head_n], True
    return items[:head_n] + items[-tail_n:], True


def build_local_context_window(tasks, start, end, before_limit, after_limit, target_ids=None):
    """Build a file-ordered local context window (issues #338 / #410).

    ``tasks`` is the context sequence for one file: pending TARGET items plus
    already-translated neighbors when the caller supplies ``context_items``.
    The window never crosses files. Unique per-sentence translate block IDs
    are not treated as scene boundaries; multi-item shared block names and
    explicit scene/route tokens still bound. When no reliable scene metadata
    exists the window degrades to file order plus the item budget.

    Interior non-TARGET rows between the first and last TARGET (typical of
    partially translated files) are returned as ``ContextWindow.between`` and
    rendered as ``CONTEXT BETWEEN``. Unaligned sequences must pass target ids
    that are absent from the span so this path stays empty.

    Returns ``(translation_core.ContextWindow, diagnostics)``.
    """
    sequence = list(tasks or [])
    before = []
    after = []
    between = []
    before_truncated = False
    after_truncated = False
    between_truncated = False
    block_bounded_before = False
    block_bounded_after = False
    reason_before = ''
    reason_after = ''
    block_counts = _block_name_counts(sequence)
    target_id_set = {str(item_id) for item_id in (target_ids or ()) if str(item_id)}

    if before_limit > 0 and start > 0:
        current = sequence[start]
        index = start - 1
        while index >= 0 and len(before) < before_limit:
            item = sequence[index]
            stop_reason = _context_stop_reason(current, item, block_counts)
            if stop_reason:
                block_bounded_before = True
                reason_before = stop_reason
                break
            before.append(item)
            current = item
            index -= 1
        if index >= 0 and len(before) >= before_limit:
            before_truncated = True
        before.reverse()

    if after_limit > 0 and end < len(sequence):
        current = sequence[end - 1]
        index = end
        while index < len(sequence) and len(after) < after_limit:
            item = sequence[index]
            stop_reason = _context_stop_reason(current, item, block_counts)
            if stop_reason:
                block_bounded_after = True
                reason_after = stop_reason
                break
            after.append(item)
            current = item
            index += 1
        if index < len(sequence) and len(after) >= after_limit:
            after_truncated = True

    if (
        target_id_set
        and (before_limit > 0 or after_limit > 0)
        and 0 <= start < end <= len(sequence)
    ):
        span = sequence[start:end]
        span_ids = {_item_id(item) for item in span}
        if target_id_set & span_ids:
            interior = [
                item for item in span
                if _item_id(item) not in target_id_set
            ]
            between, between_truncated = _trim_interleaved_context(
                interior,
                before_limit,
                after_limit,
            )

    if reason_before == CONTEXT_BOUNDARY_EXPLICIT_SCENE or reason_after == CONTEXT_BOUNDARY_EXPLICIT_SCENE:
        boundary_mode = CONTEXT_BOUNDARY_EXPLICIT_SCENE
    elif reason_before == CONTEXT_BOUNDARY_SHARED_BLOCK or reason_after == CONTEXT_BOUNDARY_SHARED_BLOCK:
        boundary_mode = CONTEXT_BOUNDARY_SHARED_BLOCK
    else:
        boundary_mode = CONTEXT_BOUNDARY_FILE_ORDER

    diagnostics = {
        'context_before_limit': before_limit,
        'context_after_limit': after_limit,
        'context_before_items': len(before),
        'context_after_items': len(after),
        'context_between_items': len(between),
        'context_before_chars': sum(_task_text_len(item) for item in before),
        'context_after_chars': sum(_task_text_len(item) for item in after),
        'context_between_chars': sum(_task_text_len(item) for item in between),
        'context_truncated': before_truncated or after_truncated or between_truncated,
        'block_bounded_before': block_bounded_before,
        'block_bounded_after': block_bounded_after,
        'boundary_mode': boundary_mode,
        'boundary_reason_before': reason_before,
        'boundary_reason_after': reason_after,
        'scene_boundary_unknown': boundary_mode == CONTEXT_BOUNDARY_FILE_ORDER,
        'context_interleaved': bool(between) or between_truncated,
        'context_translated_items': sum(
            1
            for item in (*before, *between, *after)
            if str((item or {}).get('role') or '') == 'translated'
            or (
                str((item or {}).get('current_translation') or '')
                and str((item or {}).get('current_translation') or '')
                != str((item or {}).get('text') or '')
            )
        ),
    }
    return translation_core.ContextWindow(before, after, between), diagnostics


# --- Lexical glossary hits (D2: always injected, never RAG-gated) -------------


GLOSSARY_MATCHING_VERSION_KEY = 'glossary_matching_version'


def retrieve_lexical_glossary_hits(
    target_items, normalize_map=None, preserve_terms=None, non_translatable_exact=None,
    *, case_sensitive=None, legacy_matching=False,
):
    """Match target text with the shared glossary rules before budgeting any hits.

    The exact substring mode only reconstructs requests frozen before the
    matcher was versioned. New requests use word boundaries and case policy.
    """
    combined_text = '\n'.join(
        item.get('text', '') for item in target_items or [] if item.get('text')
    )
    if not combined_text:
        return []
    terms = glossary_matching.glossary_terms(
        dict(sorted((normalize_map or {}).items())), _canonical_term_sequence(preserve_terms),
        _canonical_term_sequence(non_translatable_exact), case_sensitive=case_sensitive,
    )
    matched = ([term for term in terms if term.source in combined_text] if legacy_matching
               else glossary_matching.matched_terms(combined_text, terms))
    return [term.as_hit() for term in matched]


def render_lexical_glossary_text(hits):
    """Render lexical hits with the issue #338 wording (order-preserving)."""
    lines = []
    for hit in hits or []:
        source = str((hit or {}).get('source') or '')
        target = str((hit or {}).get('target') or '')
        kind = str((hit or {}).get('kind') or '')
        if not source:
            continue
        if kind == 'normalize':
            lines.append(f'- Existing mapping: {source} -> {target}')
        elif kind == 'preserve':
            lines.append(f'- Preserve: {source}')
        elif kind == 'non_translatable':
            lines.append(f'- Non-translatable: {source}')
        else:
            lines.append(f'- {source} -> {target}')
    return '\n'.join(lines)


# --- Context assembly (five content layers, deterministic order and budgets) --


@dataclass
class ChunkContextInput:
    """Deterministic per-chunk inputs the context layers account for."""

    file_rel_path: str = ''
    target_items: list = field(default_factory=list)
    target_units: list = field(default_factory=list)
    context_window: object = None
    local_context_diagnostics: dict = field(default_factory=dict)
    macro_setting: str = ''
    lexical_glossary_hits: list = field(default_factory=list)
    retrieval_blocks_text: str = ''
    analysis_blocks_text: str = ''
    retrieval_diagnostics: dict = field(default_factory=dict)
    analysis_diagnostics: dict = field(default_factory=dict)


@dataclass
class ContextLayerResult:
    layer: str
    rank: int
    text: str = ''
    char_used: int = 0
    char_limit: int = 0
    truncated: bool = False
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            'layer': self.layer,
            'rank': int(self.rank),
            'char_used': int(self.char_used),
            'char_limit': int(self.char_limit),
            'truncated': bool(self.truncated),
            'diagnostics': dict(self.diagnostics or {}),
        }


@dataclass
class ContextAssembly:
    """Per-request context accounting: layers, budget totals, drop log."""

    layers: list = field(default_factory=list)
    total_char_used: int = 0
    dropped: list = field(default_factory=list)

    def to_dict(self):
        return {
            'layers': [layer.to_dict() for layer in self.layers],
            'total_char_used': int(self.total_char_used),
            'dropped': [dict(item) for item in self.dropped],
        }


def _required_layer(chunk_input):
    target_payload = json.dumps(
        [translation_core.translation_target_payload_item(unit) for unit in chunk_input.target_units],
        ensure_ascii=False,
        separators=(',', ':'),
    )
    speakers = sorted({
        unit.speaker_id
        for unit in chunk_input.target_units
        if unit.speaker_id
    })
    return ContextLayerResult(
        layer=CONTEXT_LAYER_REQUIRED,
        rank=CONTEXT_LAYER_RANKS[CONTEXT_LAYER_REQUIRED],
        text=target_payload,
        char_used=len(target_payload),
        char_limit=0,
        diagnostics={
            'unit_count': len(chunk_input.target_units),
            'speakers': speakers,
            'file_rel_path': chunk_input.file_rel_path,
        },
    )


def _local_layer(chunk_input):
    window = chunk_input.context_window or translation_core.ContextWindow()
    before_text = translation_core.format_context_block(window.before, '(none)')
    after_text = translation_core.format_context_block(window.after, '(none)')
    parts = [f'CONTEXT BEFORE:\n{before_text}']
    between = list(getattr(window, 'between', None) or [])
    if between:
        between_text = translation_core.format_context_block(between, '(none)')
        parts.append(f'CONTEXT BETWEEN:\n{between_text}')
    parts.append(f'CONTEXT AFTER:\n{after_text}')
    text = '\n\n'.join(parts)
    diagnostics = dict(chunk_input.local_context_diagnostics or {})
    diagnostics['algorithm'] = 'scene_aware_window'
    return ContextLayerResult(
        layer=CONTEXT_LAYER_LOCAL,
        rank=CONTEXT_LAYER_RANKS[CONTEXT_LAYER_LOCAL],
        text=text,
        char_used=len(text),
        char_limit=0,
        truncated=bool(diagnostics.get('context_truncated')),
        diagnostics=diagnostics,
    )


def _project_layer(chunk_input):
    blocks = []
    macro = str(chunk_input.macro_setting or '').strip()
    if macro:
        blocks.append(f'Setting:\n{macro}')
    glossary_text = render_lexical_glossary_text(chunk_input.lexical_glossary_hits)
    if glossary_text:
        blocks.append(f'Existing glossary entries:\n{glossary_text}')
    text = '\n\n'.join(blocks)
    diagnostics = {
        'macro_injected': bool(macro),
        'lexical_glossary_hits': len(chunk_input.lexical_glossary_hits or []),
        'rag_independent': True,
    }
    return ContextLayerResult(
        layer=CONTEXT_LAYER_PROJECT,
        rank=CONTEXT_LAYER_RANKS[CONTEXT_LAYER_PROJECT],
        text=text,
        char_used=len(text),
        char_limit=0,
        diagnostics=diagnostics,
    )


def _retrieval_layer(chunk_input, policy):
    """Budget the retrieval layer as a D5 backstop, not a re-render.

    Providers normally render through :func:`render_reference_blocks`, which
    already applies the per-section history/story limits. Whatever text still
    exceeds the combined D5 envelope here is truncated deterministically,
    then trailing newlines are stripped so ``char_used`` counts exactly the
    bytes the canonical prompt embeds (layers join on a fixed blank-line
    separator).
    """
    text = str(chunk_input.retrieval_blocks_text or '')
    limit = (
        policy.history_char_limit
        + policy.story_char_limit
        + policy.source_index_char_limit
    )
    truncated = False
    if text and len(text) > limit:
        text = text[:limit]
        truncated = True
    text = text.rstrip('\n')
    diagnostics = {
        'budget_mode': 'd5_combined_backstop',
        'history_char_limit': policy.history_char_limit,
        'story_char_limit': policy.story_char_limit,
        'source_index_char_limit': policy.source_index_char_limit,
        'include_source_text': policy.include_source_text,
    }
    if chunk_input.retrieval_diagnostics:
        diagnostics['provider'] = redact_sensitive(
            dict(chunk_input.retrieval_diagnostics)
        )
    if truncated:
        diagnostics['char_discarded'] = max(0, len(chunk_input.retrieval_blocks_text or '') - len(text))
    return ContextLayerResult(
        layer=CONTEXT_LAYER_RETRIEVAL,
        rank=CONTEXT_LAYER_RANKS[CONTEXT_LAYER_RETRIEVAL],
        text=text,
        char_used=len(text),
        char_limit=limit,
        truncated=truncated,
        diagnostics=diagnostics,
    )


def bounded_analysis_text(text, policy):
    """Apply the same project-analysis character budget to preview and dispatch."""
    return str(text or '')[:policy.analysis_char_limit].rstrip('\n')


def _analysis_layer(chunk_input, policy):
    """Budget the analysis layer like the retrieval layer (D5 backstop).

    Published Project Analysis briefs have their own upstream budget (batch
    ``max_brief_chars``); whatever provider text still exceeds the policy
    limit here is truncated deterministically and trailing newlines are
    stripped, so no layer enters the prompt unbounded and ``char_used``
    counts the embedded bytes.
    """
    limit = policy.analysis_char_limit
    truncated = len(chunk_input.analysis_blocks_text or '') > limit
    text = bounded_analysis_text(chunk_input.analysis_blocks_text, policy)
    diagnostics = {
        'source': 'published_project_analysis',
        'budget_mode': 'd5_backstop',
        'analysis_char_limit': limit,
    }
    if chunk_input.analysis_diagnostics:
        diagnostics['provider'] = redact_sensitive(
            dict(chunk_input.analysis_diagnostics)
        )
    if truncated:
        diagnostics['char_discarded'] = max(0, len(chunk_input.analysis_blocks_text or '') - len(text))
    return ContextLayerResult(
        layer=CONTEXT_LAYER_ANALYSIS,
        rank=CONTEXT_LAYER_RANKS[CONTEXT_LAYER_ANALYSIS],
        text=text,
        char_used=len(text),
        char_limit=limit,
        truncated=truncated,
        diagnostics=diagnostics,
    )


def assemble_context_layers(chunk_input, context_policy=None):
    """Assemble the five content layers in fixed rank order (issue #346).

    Identical layer texts are dropped deterministically (later rank loses) and
    recorded in the drop log; per-layer character budgets and truncation
    flags are accounted at the assembly level via ``total_char_used`` and
    ``dropped``.
    """
    policy = context_policy or ContextPolicy()
    results = [
        _required_layer(chunk_input),
        _local_layer(chunk_input),
        _project_layer(chunk_input),
        _retrieval_layer(chunk_input, policy),
        _analysis_layer(chunk_input, policy),
    ]
    layers = []
    dropped = []
    seen_texts = set()
    for result in sorted(results, key=lambda item: item.rank):
        # Retain diagnostic-only provider partitions so safe skips remain explainable.
        diagnostic_only_provider_layer = bool(
            not result.text
            and result.layer in {CONTEXT_LAYER_RETRIEVAL, CONTEXT_LAYER_ANALYSIS}
            and result.diagnostics.get('provider')
        )
        if result.text in seen_texts and not diagnostic_only_provider_layer:
            dropped.append({
                'layer': result.layer,
                'reason': 'duplicate_text',
                'char_used': result.char_used,
            })
            continue
        if not diagnostic_only_provider_layer:
            seen_texts.add(result.text)
        layers.append(result)
    total_limit = max(0, int(policy.total_char_limit or 0))
    if total_limit:
        mandatory_used = sum(
            layer.char_used
            for layer in layers
            if layer.layer in {
                CONTEXT_LAYER_REQUIRED,
                CONTEXT_LAYER_LOCAL,
                CONTEXT_LAYER_PROJECT,
            }
        )
        remaining = max(0, total_limit - mandatory_used)
        for layer in layers:
            if layer.layer not in {
                CONTEXT_LAYER_RETRIEVAL,
                CONTEXT_LAYER_ANALYSIS,
            }:
                continue
            original_used = layer.char_used
            if original_used <= remaining:
                remaining -= original_used
                continue
            layer.text = layer.text[:remaining]
            layer.char_used = len(layer.text)
            layer.truncated = True
            layer.diagnostics = {
                **dict(layer.diagnostics or {}),
                'aggregate_budget_reason': 'lower_priority_trimmed',
                'aggregate_char_limit': total_limit,
                'char_discarded': original_used - layer.char_used,
            }
            dropped.append({
                'layer': layer.layer,
                'rank': layer.rank,
                'reason': 'aggregate_budget_exceeded',
                'char_used': original_used - layer.char_used,
            })
            remaining = 0
        if mandatory_used > total_limit:
            dropped.append({
                'layer': 'budget',
                'rank': 0,
                'reason': 'mandatory_layers_exceed_budget',
                'char_used': mandatory_used - total_limit,
            })
    return ContextAssembly(
        layers=layers,
        total_char_used=sum(layer.char_used for layer in layers),
        dropped=dropped,
    )


# --- Plan schema v1 -----------------------------------------------------------


@dataclass
class SourceIdentity:
    """Frozen source identity; material_identity adds MV's independent target.

    The optional field is omitted for legacy engines so their persisted shape
    and fingerprints remain byte-compatible.
    """
    engine: str = ''
    adapter_version: str = ''
    project_identity_digest: str = ''
    source_snapshot_fingerprint: str = ''
    file_digests: Mapping[str, str] = field(default_factory=dict)
    material_identity: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self):
        payload = {
            'engine': self.engine,
            'adapter_version': self.adapter_version,
            'project_identity_digest': self.project_identity_digest,
            'source_snapshot_fingerprint': self.source_snapshot_fingerprint,
            'file_digests': dict(self.file_digests or {}),
        }
        if self.material_identity:
            payload['material_identity'] = dict(self.material_identity)
        return payload

    @classmethod
    def from_dict(cls, payload):
        payload = dict(payload or {})
        return cls(
            engine=str(payload.get('engine') or ''),
            adapter_version=str(payload.get('adapter_version') or ''),
            project_identity_digest=str(payload.get('project_identity_digest') or ''),
            source_snapshot_fingerprint=str(payload.get('source_snapshot_fingerprint') or ''),
            file_digests=dict(payload.get('file_digests') or {}),
            material_identity=dict(payload.get('material_identity') or {}),
        )


@dataclass
class PlanChunk:
    chunk_id: str
    chunk_index: int
    file_rel_path: str
    file_path: str
    line_numbers: list
    unit_ids: list
    source_char_count: int
    context_window_spec: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            'chunk_id': self.chunk_id,
            'chunk_index': int(self.chunk_index),
            'file_rel_path': self.file_rel_path,
            'file_path': self.file_path,
            'line_numbers': list(self.line_numbers),
            'unit_ids': list(self.unit_ids),
            'source_char_count': int(self.source_char_count),
            'context_window_spec': dict(self.context_window_spec or {}),
        }


def estimate_context_tokens(system_instruction, user_prompt):
    """Conservative token estimate; exact counting is a provider concern.

    The heuristic is a character-count upper bound (one token per character),
    which over-estimates Latin text and lands close to CJK reality. The method
    id is recorded in capability diagnostics so estimates stay attributable.
    """
    return len(str(system_instruction or '')) + len(str(user_prompt or ''))


def default_generation_config():
    """D6 baseline shared by both strategies; strategy-only extras are added
    by executors and land in ``request_fingerprint`` via transport metadata."""
    return {'temperature': CANONICAL_TEMPERATURE}


@dataclass
class TranslationRequest:
    request_id: str
    plan_id: str
    chunk_id: str
    system_instruction: str
    user_prompt: str
    response_schema: dict
    expected_ids: list
    capability_requirements: dict = field(default_factory=dict)
    generation_config: dict = field(default_factory=dict)
    transport_metadata: dict = field(default_factory=dict)
    context_assembly: dict = field(default_factory=dict)
    prompt_fingerprint: str = ''
    request_fingerprint: str = ''

    def semantic_payload(self):
        return {
            'system_instruction': self.system_instruction,
            'user_prompt': self.user_prompt,
            'response_schema': self.response_schema,
            'expected_ids': list(self.expected_ids),
            'context_assembly': dict(self.context_assembly or {}),
        }

    def audit_payload(self):
        return {
            'prompt_fingerprint': self.prompt_fingerprint,
            'generation_config': dict(self.generation_config or {}),
            'transport_metadata': dict(self.transport_metadata or {}),
        }

    def to_dict(self):
        return {
            'request_id': self.request_id,
            'plan_id': self.plan_id,
            'chunk_id': self.chunk_id,
            'system_instruction': self.system_instruction,
            'user_prompt': self.user_prompt,
            'response_schema': dict(self.response_schema or {}),
            'expected_ids': list(self.expected_ids),
            'capability_requirements': dict(self.capability_requirements or {}),
            'generation_config': dict(self.generation_config or {}),
            'transport_metadata': dict(self.transport_metadata or {}),
            'context_assembly': dict(self.context_assembly or {}),
            'prompt_fingerprint': self.prompt_fingerprint,
            'request_fingerprint': self.request_fingerprint,
        }

    @classmethod
    def from_dict(cls, payload):
        payload = dict(payload or {})
        return cls(
            request_id=str(payload.get('request_id') or ''),
            plan_id=str(payload.get('plan_id') or ''),
            chunk_id=str(payload.get('chunk_id') or ''),
            system_instruction=str(payload.get('system_instruction') or ''),
            user_prompt=str(payload.get('user_prompt') or ''),
            response_schema=dict(payload.get('response_schema') or {}),
            expected_ids=list(payload.get('expected_ids') or []),
            capability_requirements=dict(payload.get('capability_requirements') or {}),
            generation_config=dict(payload.get('generation_config') or {}),
            transport_metadata=dict(payload.get('transport_metadata') or {}),
            context_assembly=dict(payload.get('context_assembly') or {}),
            prompt_fingerprint=str(payload.get('prompt_fingerprint') or ''),
            request_fingerprint=str(payload.get('request_fingerprint') or ''),
        )

    def summary(self):
        return {
            'request_id': self.request_id,
            'chunk_id': self.chunk_id,
            'prompt_fingerprint': self.prompt_fingerprint,
            'request_fingerprint': self.request_fingerprint,
            'capability_requirements': dict(self.capability_requirements or {}),
            'context_diagnostics': {
                'total_char_used': int(
                    (self.context_assembly or {}).get('total_char_used') or 0
                ),
                'layers': [
                    {
                        'layer': str((layer or {}).get('layer') or ''),
                        'rank': int((layer or {}).get('rank') or 0),
                        'char_used': int((layer or {}).get('char_used') or 0),
                        'char_limit': int((layer or {}).get('char_limit') or 0),
                        'truncated': bool((layer or {}).get('truncated')),
                        'diagnostics': dict((layer or {}).get('diagnostics') or {}),
                    }
                    for layer in (self.context_assembly or {}).get('layers') or []
                ],
                'dropped': [
                    dict(item)
                    for item in (self.context_assembly or {}).get('dropped') or []
                ],
            },
        }


@dataclass
class TranslationPlan:
    schema_version: int
    plan_id: str
    run_id: str
    source_identity: dict
    config_fingerprint: str
    model_profile_snapshot: dict
    execution_strategy: str
    chunk_policy: dict
    context_policy: dict
    chunks: list
    request_summaries: list = field(default_factory=list)
    artifacts: dict = field(default_factory=dict)
    plan_fingerprint: str = ''

    def to_dict(self):
        return {
            'schema_version': int(self.schema_version),
            'plan_id': self.plan_id,
            'run_id': self.run_id,
            'source_identity': dict(self.source_identity or {}),
            'config_fingerprint': self.config_fingerprint,
            'model_profile_snapshot': dict(self.model_profile_snapshot or {}),
            'execution_strategy': self.execution_strategy,
            'chunk_policy': dict(self.chunk_policy or {}),
            'context_policy': dict(self.context_policy or {}),
            'chunks': [chunk.to_dict() if isinstance(chunk, PlanChunk) else dict(chunk) for chunk in self.chunks],
            'request_summaries': [dict(item) for item in self.request_summaries or []],
            'artifacts': dict(self.artifacts or {}),
            'plan_fingerprint': self.plan_fingerprint,
        }

    @classmethod
    def from_dict(cls, payload):
        payload = dict(payload or {})
        return cls(
            schema_version=int(payload.get('schema_version') or 0),
            plan_id=str(payload.get('plan_id') or ''),
            run_id=str(payload.get('run_id') or ''),
            source_identity=dict(payload.get('source_identity') or {}),
            config_fingerprint=str(payload.get('config_fingerprint') or ''),
            model_profile_snapshot=dict(payload.get('model_profile_snapshot') or {}),
            execution_strategy=str(payload.get('execution_strategy') or ''),
            chunk_policy=dict(payload.get('chunk_policy') or {}),
            context_policy=dict(payload.get('context_policy') or {}),
            chunks=[PlanChunk(**chunk) if isinstance(chunk, dict) else chunk for chunk in payload.get('chunks') or []],
            request_summaries=[dict(item) for item in payload.get('request_summaries') or []],
            artifacts=dict(payload.get('artifacts') or {}),
            plan_fingerprint=str(payload.get('plan_fingerprint') or ''),
        )


@dataclass
class PlanBuild:
    plan: TranslationPlan
    requests: list


def frozen_reference_blocks(request: TranslationRequest, lexical_glossary_text: str) -> dict[str, str]:
    """Recover effective reference text from the frozen prompt and layer lengths.

    The Sync plan saves the model-visible prompt and character counts per
    layer. Use these bounds instead of looking for headings that can appear
    verbatim in game text or project references.
    """
    glossary = translation_core.canonical_translation_glossary_block(lexical_glossary_text)
    prompt = request.user_prompt
    if not prompt.startswith(glossary):
        raise ValueError('frozen lexical prefix changed')
    offset = len(glossary)
    references = {}
    for layer in request.context_assembly.get('layers') or []:
        kind = layer.get('layer')
        if kind not in {CONTEXT_LAYER_RETRIEVAL, CONTEXT_LAYER_ANALYSIS}:
            continue
        size = layer['char_used']
        if type(size) is not int or size < 0 or kind in references:
            raise ValueError('invalid frozen reference length')
        end = offset + size
        references[kind] = prompt[offset:end]
        if size:
            if prompt[end:end + 2] != '\n\n':
                raise ValueError('invalid frozen reference boundary')
            offset = end + 2
    return references


def _resolve_strategy(value):
    if isinstance(value, model_profile.ExecutionStrategy):
        return value.value
    strategy = str(value or '')
    if strategy not in EXECUTION_STRATEGIES:
        raise ValueError(
            f'unsupported execution strategy: {strategy!r} (expected one of {list(EXECUTION_STRATEGIES)})'
        )
    return strategy


def _resolve_profile_snapshot(value):
    if value is None:
        return {}
    if isinstance(value, model_profile.ModelProfile):
        payload = value.to_manifest_dict()
    elif isinstance(value, Mapping):
        payload = dict(value)
    else:
        raise TypeError('model_profile_snapshot must be a ModelProfile or a mapping')
    return redact_sensitive(payload)


def normalize_context_provider_text(value):
    """Normalize provider text exactly once before prompt/fingerprint use."""
    return str(value or '').replace('\r\n', '\n')


def _resolve_provider_source(value, chunk_input, label):
    """Accept a constant string or a per-chunk callable, LF-normalized.

    Provider text is normalized to LF line endings on entry so a CRLF
    checkout (or CRLF-producing provider) cannot move fingerprints: prompt
    text is byte-stable by contract, not by caller discipline.
    """
    if value is None:
        return '', {}
    if callable(value):
        resolved = value(chunk_input)
    elif isinstance(value, str):
        resolved = value
    else:
        raise TypeError(
            f'{label} must be a string or a callable(chunk_input) -> str or mapping'
        )
    diagnostics = {}
    if isinstance(resolved, Mapping):
        if 'text' not in resolved and 'diagnostics' not in resolved:
            raise TypeError(
                f'{label} mapping result must contain text and/or diagnostics'
            )
        text_value = resolved.get('text', '')
        raw_diagnostics = resolved.get('diagnostics') or {}
        if not isinstance(raw_diagnostics, Mapping):
            raise TypeError(f'{label}.diagnostics must be a mapping')
        diagnostics = redact_sensitive(dict(raw_diagnostics))
    else:
        text_value = resolved
    return normalize_context_provider_text(text_value), diagnostics


def _resolve_text_source(value, chunk_input, label):
    """Compatibility wrapper returning only provider text."""

    return _resolve_provider_source(value, chunk_input, label)[0]


def _unit_semantic_entry(unit):
    return {
        'id': unit.id,
        'text': unit.text,
        'speaker_id': unit.speaker_id,
        'speaker_name': unit.speaker_name,
        'file_rel_path': unit.file_rel_path,
        'line': unit.line,
        # block_name still participates in plan identity: shared multi-item
        # names remain scene/label bounds, and two jobs that differ only in
        # block layout must not share a plan_id while their prompts diverge.
        'block_name': str(unit.metadata.get('block_name', '') if isinstance(unit.metadata, Mapping) else ''),
    }


def render_reference_blocks(context_bundle, context_policy, *, include_translation_memory):
    """Render a reference section exactly as the D5 policy freezes it.

    Retrieval and analysis providers (P2/P3, then #341) call this so their
    pre-rendered text stays byte-identical to what the canonical prompt embeds.
    """
    return translation_core.build_reference_blocks(
        context_bundle,
        history_char_limit=context_policy.history_char_limit,
        story_char_limit=context_policy.story_char_limit,
        include_translation_memory=include_translation_memory,
        include_source_text=context_policy.include_source_text,
        story_block_suffix=context_policy.story_block_suffix,
    )


def build_translation_plan(
    file_jobs,
    *,
    execution_strategy,
    source_identity=None,
    config_snapshot=None,
    model_profile_snapshot=None,
    run_id='',
    artifacts=None,
    chunk_policy=None,
    context_policy=None,
    preserve_terms=None,
    normalize_map=None,
    non_translatable_exact=None,
    glossary_case_sensitive=None,
    macro_setting='',
    retrieval_blocks_provider=None,
    analysis_blocks_provider=None,
    generation_config=None,
    transport_metadata=None,
):
    """Build the deterministic :class:`TranslationPlan` plus its requests.

    ``file_jobs`` mirrors the legacy batch shape: a list of
    ``{'file_rel_path', 'file_path', 'tasks': [...]}`` mappings. Retrieved
    context enters through ``retrieval_blocks_provider`` /
    ``analysis_blocks_provider`` — each may be a string, a
    ``callable(chunk_input) -> str``, or a callable returning
    ``{'text': str, 'diagnostics': mapping}`` of pre-rendered reference text
    and credential-free provider facts (P2/P3 adapt their stores to this
    seam; #341 attaches providers here). ``plan_id`` covers source identity,
    redacted config/profile snapshots, strategy, policies, and unit content —
    never retrieved content or ``run_id``; retrieved content and provider
    diagnostics are captured by each request's ``prompt_fingerprint`` and
    context diagnostics instead.
    """
    strategy = _resolve_strategy(execution_strategy)
    chunk_policy = chunk_policy or ChunkPolicy()
    context_policy = context_policy or ContextPolicy()
    identity = source_identity if isinstance(source_identity, SourceIdentity) else SourceIdentity.from_dict(source_identity)
    if identity.engine not in ('renpy', 'tyrano', 'rpgmaker_mv'):
        raise ValueError('protection.unsupported_engine')
    profile_snapshot = _resolve_profile_snapshot(model_profile_snapshot)
    config_fingerprint = short_fingerprint(
        canonical_json(redact_sensitive(dict(config_snapshot or {})))
    )
    preserve_terms = _canonical_term_sequence(preserve_terms)
    non_translatable_exact = _canonical_term_sequence(non_translatable_exact)
    glossary_case_sensitive = glossary_matching.case_overrides(glossary_case_sensitive)

    # Pass 1: derive unit grouping and the plan identity payload.
    chunk_specs = []
    unit_entries = []
    for job in file_jobs or []:
        tasks = list((job or {}).get('tasks') or [])
        file_rel_path = str((job or {}).get('file_rel_path') or '')
        file_path = str((job or {}).get('file_path') or '')
        for chunk_index, (start, end) in enumerate(
            translation_core.iter_translation_chunk_ranges(
                tasks, max_items=chunk_policy.max_items, max_chars=chunk_policy.max_chars,
            ),
            start=1,
        ):
            target_items = tasks[start:end]
            target_units = translation_core.units_from_items(
                target_items,
                translation_core.MODE_TRANSLATION,
                file_rel_path=file_rel_path,
                file_path=file_path,
            )
            context_items = list((job or {}).get('context_items') or tasks)
            chunk_specs.append({
                'file_rel_path': file_rel_path,
                'file_path': file_path,
                'chunk_index': chunk_index,
                'target_items': target_items,
                'target_units': target_units,
                'start': start,
                'end': end,
                'tasks': tasks,
                'context_items': context_items,
            })
            unit_entries.extend(_unit_semantic_entry(unit) for unit in target_units)

    identity_payload = {
        'schema_version': PLAN_SCHEMA_VERSION,
        'source_identity': identity.to_dict(),
        'config_fingerprint': config_fingerprint,
        'model_profile_snapshot': profile_snapshot,
        'execution_strategy': strategy,
        'chunk_policy': chunk_policy.to_dict(),
        'context_policy': context_policy.to_dict(),
        'prompt_inputs': {
            'preserve_terms': [str(term) for term in preserve_terms],
            'normalize_map': dict(normalize_map or {}),
            'non_translatable_exact': [str(term) for term in non_translatable_exact],
            **({'case_sensitive': glossary_case_sensitive} if glossary_case_sensitive else {}),
            'macro_setting': str(macro_setting or ''),
        },
        'units': unit_entries,
    }
    plan_id = short_fingerprint(canonical_json(identity_payload))

    # Pass 2: assemble context and requests per chunk.
    chunks = []
    requests = []
    request_summaries = []
    for spec in chunk_specs:
        file_rel_path = spec['file_rel_path']
        target_units = spec['target_units']
        target_items = spec['target_items']
        chunk_id = build_chunk_id(file_rel_path, spec['chunk_index'])
        expected_ids = [unit.id for unit in target_units]
        context_items = spec.get('context_items') or spec['tasks']
        window_start, window_end, unaligned = _target_span_in_sequence(
            context_items,
            spec['target_items'],
            spec['start'],
            spec['end'],
        )
        context_window, local_diagnostics = build_local_context_window(
            context_items,
            window_start,
            window_end,
            context_policy.local_context_before,
            context_policy.local_context_after,
            target_ids=expected_ids,
        )
        if unaligned:
            local_diagnostics = dict(local_diagnostics)
            local_diagnostics['context_sequence_unaligned'] = True
        lexical_hits = retrieve_lexical_glossary_hits(
            target_items,
            normalize_map=normalize_map,
            preserve_terms=preserve_terms,
            non_translatable_exact=non_translatable_exact,
            case_sensitive=glossary_case_sensitive,
        )
        chunk_input = ChunkContextInput(
            file_rel_path=file_rel_path,
            target_items=target_items,
            target_units=target_units,
            context_window=context_window,
            local_context_diagnostics=local_diagnostics,
            macro_setting=str(macro_setting or ''),
            lexical_glossary_hits=lexical_hits,
        )
        retrieval_text, retrieval_diagnostics = _resolve_provider_source(
            retrieval_blocks_provider,
            chunk_input,
            'retrieval_blocks_provider',
        )
        analysis_text, analysis_diagnostics = _resolve_provider_source(
            analysis_blocks_provider,
            chunk_input,
            'analysis_blocks_provider',
        )
        chunk_input.retrieval_blocks_text = retrieval_text
        chunk_input.analysis_blocks_text = analysis_text
        chunk_input.retrieval_diagnostics = retrieval_diagnostics
        chunk_input.analysis_diagnostics = analysis_diagnostics

        assembly = assemble_context_layers(chunk_input, context_policy)
        system_instruction = translation_core.build_canonical_translation_system_instruction(
            preserve_terms,
            macro_setting=str(macro_setting or ''),
            engine=identity.engine,
        )
        # Retrieval/analysis layer texts are embedded verbatim (budgeted by
        # the assembly); required/local/project are canonical renderings the
        # translation_core builders own — user_prompt stays the authoritative
        # record of the model's input. Layers join on a fixed blank-line
        # separator after stripping trailing newlines, so a truncated
        # retrieval section can never glue onto the PROJECT BRIEF header.
        reference_blocks_text = '\n\n'.join(
            layer.text.rstrip('\n')
            for layer in assembly.layers
            if layer.layer in (CONTEXT_LAYER_RETRIEVAL, CONTEXT_LAYER_ANALYSIS)
            and layer.text
        )
        request_id = build_request_id(plan_id, chunk_id, expected_ids)
        model_units, protection = structure_protection.model_units(
            target_units, engine=identity.engine, request_id=request_id,
            scope=structure_protection.request_scope({
                'context_assembly': assembly.to_dict(), 'system_instruction': system_instruction,
                'user_prompt': translation_core.build_canonical_translation_user_prompt(
                    context_window, target_units, reference_blocks_text=reference_blocks_text,
                    lexical_glossary_text=render_lexical_glossary_text(lexical_hits),
                ),
                'chunk_id': chunk_id,
            }),
        )
        system_instruction += structure_protection.INSTRUCTION
        user_prompt = translation_core.build_canonical_translation_user_prompt(
            context_window,
            model_units,
            reference_blocks_text=reference_blocks_text,
            lexical_glossary_text=render_lexical_glossary_text(lexical_hits),
        )
        response_schema = translation_core.build_response_json_schema(
            target_units,
            mode=translation_core.MODE_TRANSLATION,
        )
        # Credential-shaped values are redacted before they can enter the
        # request at all: serialized requests, logs, and fingerprints only
        # ever see the redaction marker.
        generation = redact_sensitive(
            dict(generation_config) if generation_config is not None else default_generation_config()
        )
        transport = redact_sensitive(dict(transport_metadata or {}))
        transport[structure_protection.KEY] = protection
        if normalize_map or preserve_terms or non_translatable_exact:
            transport[GLOSSARY_MATCHING_VERSION_KEY] = glossary_matching.VERSION
        if strategy == STRATEGY_GEMINI_BATCH:
            transport.setdefault('batch_key', chunk_id)
        elif strategy == STRATEGY_SYNC:
            transport.setdefault('sync_stage', 'initial_translation')
        request = TranslationRequest(
            request_id=request_id,
            plan_id=plan_id,
            chunk_id=chunk_id,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            response_schema=response_schema,
            expected_ids=expected_ids,
            capability_requirements={
                'structured_output': True,
                'context_budget_tokens': estimate_context_tokens(system_instruction, user_prompt),
                'estimate_method': CONTEXT_TOKEN_ESTIMATE_METHOD,
            },
            generation_config=generation,
            transport_metadata=transport,
            context_assembly=assembly.to_dict(),
        )
        request.prompt_fingerprint = short_fingerprint(canonical_json(request.semantic_payload()))
        request.request_fingerprint = short_fingerprint(canonical_json(request.audit_payload()))
        requests.append(request)
        request_summaries.append(request.summary())
        chunks.append(PlanChunk(
            chunk_id=chunk_id,
            chunk_index=spec['chunk_index'],
            file_rel_path=file_rel_path,
            file_path=spec['file_path'],
            line_numbers=[unit.line for unit in target_units],
            unit_ids=expected_ids,
            source_char_count=sum(
                translation_core.translation_text_char_count(item) for item in target_items
            ),
            context_window_spec=dict(local_diagnostics),
        ))

    plan = TranslationPlan(
        schema_version=PLAN_SCHEMA_VERSION,
        plan_id=plan_id,
        run_id=str(run_id or ''),
        source_identity=identity.to_dict(),
        config_fingerprint=config_fingerprint,
        model_profile_snapshot=profile_snapshot,
        execution_strategy=strategy,
        chunk_policy=chunk_policy.to_dict(),
        context_policy=context_policy.to_dict(),
        chunks=chunks,
        request_summaries=request_summaries,
        artifacts=dict(artifacts or {}),
    )
    fingerprint_payload = dict(plan.to_dict())
    fingerprint_payload.pop('run_id')
    fingerprint_payload.pop('plan_fingerprint')
    plan.plan_fingerprint = short_fingerprint(canonical_json(fingerprint_payload))
    return PlanBuild(plan=plan, requests=requests)


def derive_translation_request(
    parent_request,
    target_items,
    *,
    lineage_suffix,
    file_rel_path='',
    file_path='',
    context_window=None,
    local_context_diagnostics=None,
    context_policy=None,
    preserve_terms=None,
    normalize_map=None,
    non_translatable_exact=None,
    glossary_case_sensitive=None,
    legacy_glossary_matching=False,
    macro_setting='',
    retrieval_blocks_text='',
    analysis_blocks_text='',
    retrieval_diagnostics=None,
    analysis_diagnostics=None,
    lineage_kind='',
):
    """Create a deterministic retry request without changing its parent plan.

    D7 freezes the initial plan chunks.  A targeted retry or response-driven
    split therefore receives a child request whose identity is derived from
    the parent's request id plus a stable suffix (for example ``--L`` or
    ``--R``).  The child re-renders the canonical semantic contract for only
    its requested units while retaining the parent ``plan_id`` and recording
    explicit lineage in transport metadata.
    """
    if not isinstance(parent_request, TranslationRequest):
        raise TypeError('parent_request must be a TranslationRequest')
    suffix = str(lineage_suffix or '').strip()
    if not suffix or not suffix.startswith('--'):
        raise ValueError("lineage_suffix must start with '--'")
    items = list(target_items or [])
    units = translation_core.units_from_items(
        items,
        translation_core.MODE_TRANSLATION,
        file_rel_path=str(file_rel_path or ''),
        file_path=str(file_path or ''),
    )
    expected_ids = [unit.id for unit in units]
    policy = context_policy or ContextPolicy()
    lexical_hits = retrieve_lexical_glossary_hits(
        items,
        normalize_map=normalize_map,
        preserve_terms=preserve_terms,
        non_translatable_exact=non_translatable_exact,
        case_sensitive=glossary_case_sensitive,
        legacy_matching=legacy_glossary_matching,
    )

    def inherited_provider_diagnostics(layer_name):
        for layer in (parent_request.context_assembly or {}).get('layers') or []:
            if (layer or {}).get('layer') != layer_name:
                continue
            diagnostics = (layer or {}).get('diagnostics') or {}
            provider = diagnostics.get('provider')
            return dict(provider) if isinstance(provider, Mapping) else {}
        return {}

    if retrieval_diagnostics is None:
        retrieval_diagnostics = inherited_provider_diagnostics(
            CONTEXT_LAYER_RETRIEVAL
        )
    if analysis_diagnostics is None:
        analysis_diagnostics = inherited_provider_diagnostics(
            CONTEXT_LAYER_ANALYSIS
        )
    chunk_input = ChunkContextInput(
        file_rel_path=str(file_rel_path or ''),
        target_items=items,
        target_units=units,
        context_window=context_window or translation_core.ContextWindow(),
        local_context_diagnostics=dict(local_context_diagnostics or {}),
        macro_setting=str(macro_setting or ''),
        lexical_glossary_hits=lexical_hits,
        retrieval_blocks_text=normalize_context_provider_text(
            retrieval_blocks_text
        ),
        analysis_blocks_text=normalize_context_provider_text(
            analysis_blocks_text
        ),
        retrieval_diagnostics=dict(retrieval_diagnostics or {}),
        analysis_diagnostics=dict(analysis_diagnostics or {}),
    )
    assembly = assemble_context_layers(chunk_input, policy)
    reference_blocks_text = '\n\n'.join(
        layer.text.rstrip('\n')
        for layer in assembly.layers
        if layer.layer in (CONTEXT_LAYER_RETRIEVAL, CONTEXT_LAYER_ANALYSIS)
        and layer.text
    )
    request_id = f'{parent_request.request_id}{suffix}'
    model_units = units
    protection = None
    if structure_protection.KEY in parent_request.transport_metadata:
        structure_protection.validate_parent(parent_request, units)
        parent_protection = parent_request.transport_metadata[structure_protection.KEY]
        model_units, protection = structure_protection.model_units(
            units, engine=parent_protection['engine'], request_id=request_id,
            scope=structure_protection.request_scope({
                'context_assembly': assembly.to_dict(),
                'system_instruction': parent_request.system_instruction,
                'user_prompt': translation_core.build_canonical_translation_user_prompt(
                    chunk_input.context_window, units, reference_blocks_text=reference_blocks_text,
                    lexical_glossary_text=render_lexical_glossary_text(lexical_hits),
                ),
                'chunk_id': f'{parent_request.chunk_id}{suffix}',
            }),
        )
    user_prompt = translation_core.build_canonical_translation_user_prompt(
        chunk_input.context_window,
        model_units,
        reference_blocks_text=reference_blocks_text,
        lexical_glossary_text=render_lexical_glossary_text(lexical_hits),
    )
    response_schema = translation_core.build_response_json_schema(
        units,
        mode=translation_core.MODE_TRANSLATION,
    )
    chunk_id = f'{parent_request.chunk_id}{suffix}'
    transport = redact_sensitive(dict(parent_request.transport_metadata or {}))
    if protection is not None:
        transport[structure_protection.KEY] = protection
    transport.update({
        'retry_parent_request_id': parent_request.request_id,
        'retry_parent_chunk_id': parent_request.chunk_id,
        'retry_lineage_kind': str(lineage_kind or 'derived'),
        'retry_item_ids': expected_ids,
    })
    capability_requirements = dict(
        parent_request.capability_requirements or {}
    )
    capability_requirements.setdefault('structured_output', True)
    capability_requirements.update({
        'context_budget_tokens': estimate_context_tokens(
            parent_request.system_instruction,
            user_prompt,
        ),
        'estimate_method': CONTEXT_TOKEN_ESTIMATE_METHOD,
    })
    request = TranslationRequest(
        request_id=request_id,
        plan_id=parent_request.plan_id,
        chunk_id=chunk_id,
        system_instruction=parent_request.system_instruction,
        user_prompt=user_prompt,
        response_schema=response_schema,
        expected_ids=expected_ids,
        capability_requirements=capability_requirements,
        generation_config=dict(parent_request.generation_config or {}),
        transport_metadata=transport,
        context_assembly=assembly.to_dict(),
    )
    request.prompt_fingerprint = short_fingerprint(
        canonical_json(request.semantic_payload())
    )
    request.request_fingerprint = short_fingerprint(
        canonical_json(request.audit_payload())
    )
    return request
