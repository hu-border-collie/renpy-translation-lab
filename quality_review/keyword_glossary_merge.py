# -*- coding: utf-8 -*-
"""Merge reviewed keyword candidates into glossary.json."""
from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

from quality_review import glossary_matching, keyword_history
from foundation.source_location import json_source_location


def _history_position(first):
    return json_source_location(first) or f"{first.get('file_rel_path') or '?'}:L{first.get('line_number') or 0}"

GLOSSARY_SECTION_PRESERVE = 'preserve_terms'
GLOSSARY_SECTION_NON_TRANSLATABLE = 'non_translatable_exact'
GLOSSARY_SECTION_NORMALIZE = 'normalize_map'
MANIFEST_MODE_KEYWORD = 'keyword_extraction'


@dataclass
class MergeAction:
    candidate: dict
    section: str
    source: str
    target: str
    status: str
    reason: str = ''
    existing_target: str = ''
    existing_section: str = ''
    existing_source: str = ''


@dataclass
class MergeSummary:
    candidates_read: int = 0
    accepted: int = 0
    skipped_duplicate: int = 0
    skipped_low_confidence: int = 0
    skipped_empty: int = 0
    skipped_user: int = 0
    skipped_quarantined: int = 0
    overwritten: int = 0
    preview_lines: list[str] = field(default_factory=list)
    review_warnings: list[str] = field(default_factory=list)
    backup_path: str = ''
    glossary_path: str = ''
    candidates_path: str = ''
    dry_run: bool = False
    wrote_glossary: bool = False


@dataclass(frozen=True)
class CandidateMergeRow:
    index: int
    candidate: dict
    action: MergeAction
    warnings: tuple[str, ...] = ()
    default_checked: bool = False


_UI_NOISE_SOURCES = frozenset(
    {
        'start',
        'load',
        'save',
        'quit',
        'preferences',
        'options',
        'return',
        'back',
        'menu',
        'history',
        'skip',
        'auto',
        'q.save',
        'q.load',
        'q.quit',
        'main menu',
        'yes',
        'no',
        'ok',
        'cancel',
    }
)
_UI_NOISE_EVIDENCE_MARKERS = (
    'common.rpy',
    'screens.rpy',
    'launcher',
    'renpy/common',
)


def _compact_text(text: object) -> str:
    return re.sub(r'\s+', ' ', str(text or '')).strip()


def _match_key(text: object) -> str:
    return _compact_text(text).casefold()


def _coerce_confidence(value: object) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    if confidence < 0.0:
        return 0.0
    if confidence > 1.0:
        return 1.0
    return confidence


def _history_requires_review(candidate: dict) -> bool:
    """Return whether historical evidence must stay on the human-review path.

    Candidates exported before historical evidence was added, candidates
    assembled by hand, and candidates whose source/target changed after export
    have no trustworthy evidence status.  Treat those records as unavailable
    so confidence thresholds cannot silently write them into the glossary.
    """

    history_evidence = candidate.get('history_evidence')
    return (
        not keyword_history.is_complete_consistent_history_evidence(
            history_evidence
        )
        or not keyword_history.history_evidence_matches_candidate(
            history_evidence,
            candidate,
        )
    )


def _default_glossary_data() -> dict:
    return {
        GLOSSARY_SECTION_PRESERVE: [],
        GLOSSARY_SECTION_NON_TRANSLATABLE: [],
        GLOSSARY_SECTION_NORMALIZE: {},
    }


def normalize_glossary_data(data: object) -> dict:
    normalized = _default_glossary_data()
    if not isinstance(data, dict):
        return normalized

    preserve_terms = data.get(GLOSSARY_SECTION_PRESERVE)
    if isinstance(preserve_terms, list):
        normalized[GLOSSARY_SECTION_PRESERVE] = [
            _compact_text(item) for item in preserve_terms if _compact_text(item)
        ]

    non_translatable = data.get(GLOSSARY_SECTION_NON_TRANSLATABLE)
    if isinstance(non_translatable, list):
        normalized[GLOSSARY_SECTION_NON_TRANSLATABLE] = [
            _compact_text(item) for item in non_translatable if _compact_text(item)
        ]

    normalize_map = data.get(GLOSSARY_SECTION_NORMALIZE)
    if isinstance(normalize_map, dict):
        cleaned_map = {}
        for source, target in normalize_map.items():
            source_text = _compact_text(source)
            target_text = _compact_text(target)
            if source_text and target_text:
                cleaned_map[source_text] = target_text
        normalized[GLOSSARY_SECTION_NORMALIZE] = cleaned_map

    for key, value in data.items():
        if key in normalized:
            continue
        normalized[key] = value
    return normalized


def load_glossary_file(glossary_path: str) -> dict:
    if not glossary_path or not os.path.isfile(glossary_path):
        return _default_glossary_data()
    try:
        with open(glossary_path, 'r', encoding='utf-8-sig') as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f'Failed to load glossary file: {glossary_path} ({exc})') from exc
    return normalize_glossary_data(data)


def dump_glossary_file(glossary_path: str, data: dict) -> None:
    parent = os.path.dirname(glossary_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f'{glossary_path}.tmp-{os.getpid()}'
    try:
        with open(tmp_path, 'w', encoding='utf-8', newline='\n') as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
        os.replace(tmp_path, glossary_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_keyword_candidates_jsonl(
    candidates_path: str,
    *,
    text: str | None = None,
) -> list[dict]:
    """Load keyword candidate records from a JSONL file.

    ``text`` accepts already-read file content and is parsed with exactly the
    same rules as the file path. GUI callers use it to parse the very bytes they
    fingerprinted for review freshness (#539), so the parsed content and the
    content version can never come from two different file states.
    """
    if text is None:
        if not candidates_path or not os.path.isfile(candidates_path):
            raise SystemExit(f'Keyword candidates JSONL not found: {candidates_path}')
        with open(candidates_path, 'r', encoding='utf-8-sig') as handle:
            return _parse_keyword_candidate_lines(handle, candidates_path)
    # Mirror universal-newline translation of text-mode reads without splitting
    # on the extra Unicode boundaries str.splitlines() would introduce.
    normalized = text.replace('\r\n', '\n').replace('\r', '\n')
    return _parse_keyword_candidate_lines(
        normalized.split('\n'),
        candidates_path,
    )


def _parse_keyword_candidate_lines(
    lines: Iterable[str],
    candidates_path: str,
) -> list[dict]:
    candidates = []
    for line_number, raw_line in enumerate(lines, 1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(
                f'Invalid JSON on line {line_number} of {candidates_path}: {exc}'
            ) from exc
        if isinstance(row, dict):
            candidates.append(row)
    return candidates


def resolve_keyword_candidates_path(target: str) -> str:
    if not target or not str(target).strip():
        raise SystemExit('Keyword candidates JSONL path is required.')

    candidate_path = os.path.abspath(str(target).strip())
    if candidate_path.lower().endswith('.jsonl'):
        if not os.path.isfile(candidate_path):
            raise SystemExit(f'Keyword candidates JSONL not found: {candidate_path}')
        return candidate_path

    manifest_path = candidate_path
    if os.path.isdir(candidate_path):
        manifest_path = os.path.join(candidate_path, 'manifest.json')
    elif not candidate_path.lower().endswith('manifest.json'):
        raise SystemExit(
            'Expected keyword_candidates.jsonl, a package directory, or manifest.json.'
        )

    if not os.path.isfile(manifest_path):
        raise SystemExit(f'Manifest not found: {manifest_path}')

    try:
        with open(manifest_path, 'r', encoding='utf-8-sig') as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f'Failed to load manifest: {manifest_path} ({exc})') from exc

    if not isinstance(manifest, dict):
        raise SystemExit('Manifest is not a JSON object.')

    mode = manifest.get('mode')
    if isinstance(mode, str) and mode and mode != MANIFEST_MODE_KEYWORD:
        raise SystemExit(
            'Manifest is not a keyword extraction package; '
            'refusing to merge a sibling keyword_candidates.jsonl.'
        )

    export = manifest.get('keyword_export')
    if not isinstance(export, dict):
        # Lite manifests omit keyword_export. Only an explicitly keyword-mode
        # manifest may use the sibling fallback, otherwise a batch package with
        # a stale JSONL could mutate the glossary.
        sibling = os.path.join(
            os.path.dirname(manifest_path), 'keyword_candidates.jsonl'
        )
        if mode == MANIFEST_MODE_KEYWORD and os.path.isfile(sibling):
            return sibling
        raise SystemExit('Manifest does not contain keyword_export metadata. Run export-keywords first.')

    jsonl_path = export.get('jsonl_path') or ''
    if not isinstance(jsonl_path, str) or not jsonl_path.strip():
        raise SystemExit('Manifest keyword_export.jsonl_path is missing.')

    resolved = os.path.abspath(jsonl_path.strip())
    if not os.path.isfile(resolved):
        raise SystemExit(f'Keyword candidates JSONL from manifest not found: {resolved}')
    return resolved


REVIEW_DECISIONS = ('pending', 'translate', 'preserve', 'skip')


def candidate_review_decision(candidate: dict) -> str:
    """Treat empty legacy suggestions as pending, and keep explicit decisions authoritative."""
    if 'decision' in candidate:
        return _compact_text(candidate['decision']).casefold()
    source = _compact_text(candidate.get('source'))
    target = _compact_text(candidate.get('suggested_target'))
    if not target:
        return 'pending'
    return 'preserve' if _match_key(source) == _match_key(target) else 'translate'


def classify_candidate_entry(candidate: dict) -> tuple[str, str, str] | None:
    source = _compact_text(candidate.get('source'))
    suggested_target = _compact_text(candidate.get('suggested_target'))
    if not source:
        return None
    decision = candidate_review_decision(candidate)
    if decision == 'preserve':
        return (GLOSSARY_SECTION_PRESERVE, source, source)
    if decision == 'translate' and suggested_target:
        return (GLOSSARY_SECTION_NORMALIZE, source, suggested_target)
    return None


def _glossary_has_source(glossary: dict, source: str) -> tuple[str, str, str]:
    """Find the exact entry first, with the legacy fallback for one spelling."""
    matches = {}
    key = _match_key(source)
    sections = (
        (GLOSSARY_SECTION_PRESERVE, ((term, term) for term in glossary.get(GLOSSARY_SECTION_PRESERVE) or [])),
        (GLOSSARY_SECTION_NON_TRANSLATABLE, ((term, term) for term in glossary.get(GLOSSARY_SECTION_NON_TRANSLATABLE) or [])),
        (GLOSSARY_SECTION_NORMALIZE, (glossary.get(GLOSSARY_SECTION_NORMALIZE) or {}).items()),
    )
    for section, entries in sections:
        for spelling, target in entries:
            if spelling == source:
                return section, spelling, target
            if _match_key(spelling) == key:
                matches.setdefault(spelling, (section, spelling, target))
    if len(matches) == 1:
        section, spelling, target = next(iter(matches.values()))
        kind = {
            GLOSSARY_SECTION_NORMALIZE: 'normalize',
            GLOSSARY_SECTION_PRESERVE: 'preserve',
            GLOSSARY_SECTION_NON_TRANSLATABLE: 'non_translatable',
        }[section]
        overrides = glossary_matching.case_overrides(glossary.get('case_sensitive'))
        if not glossary_matching.GlossaryTerm(spelling, target, kind, overrides.get(spelling)).exact_case:
            return section, spelling, target
    return '', '', ''


def plan_merge_action(
    candidate: dict,
    glossary: dict,
    *,
    min_confidence: float = 0.0,
    overwrite: bool = False,
) -> MergeAction | None:
    classified = classify_candidate_entry(candidate)
    if not classified:
        source = _compact_text(candidate.get('source'))
        decision = candidate_review_decision(candidate)
        inactive = bool(source) and decision in {'pending', 'skip'}
        return MergeAction(
            candidate=candidate,
            section='',
            source=source,
            target='',
            status='skip_user' if inactive else 'skip_empty',
            reason=decision if inactive else 'missing source or translation, or invalid decision',
        )

    section, source, target = classified
    confidence = _coerce_confidence(candidate.get('confidence'))
    if confidence < min_confidence:
        return MergeAction(
            candidate=candidate,
            section=section,
            source=source,
            target=target,
            status='skip_low_confidence',
            reason=f'confidence {confidence:.2f} < {min_confidence:.2f}',
        )

    existing_section, existing_source, existing_target = _glossary_has_source(glossary, source)
    if existing_section:
        if _match_key(existing_target) == _match_key(target):
            return MergeAction(
                candidate=candidate,
                section=section,
                source=source,
                target=target,
                status='skip_duplicate',
                reason=f'already present in {existing_section}',
                existing_target=existing_target,
            )
        if not overwrite:
            return MergeAction(
                candidate=candidate,
                section=section,
                source=source,
                target=target,
                status='skip_duplicate',
                reason=(
                    f'conflicts with {existing_section} entry '
                    f'"{existing_source}" -> "{existing_target}"'
                ),
                existing_target=existing_target,
            )
        return MergeAction(
            candidate=candidate,
            section=section,
            source=source,
            target=target,
            status='overwrite',
            reason=f'overwrite {existing_section} entry',
            existing_target=existing_target,
            existing_section=existing_section,
            existing_source=existing_source,
        )

    return MergeAction(
        candidate=candidate,
        section=section,
        source=source,
        target=target,
        status='accept',
    )


def format_candidate_preview(candidate: dict, action: MergeAction) -> str:
    source = _compact_text(candidate.get('source'))
    suggested_target = _compact_text(candidate.get('suggested_target'))
    category = _compact_text(candidate.get('category')) or 'other'
    confidence = _coerce_confidence(candidate.get('confidence'))
    evidence = _compact_text(candidate.get('evidence'))
    history = candidate.get('history_evidence')
    lines = [
        f'source: {source}',
        f'suggested_target: {suggested_target}',
        f'category: {category}',
        f'confidence: {confidence:.2f}',
        f'glossary: {action.section} -> {action.target}',
    ]
    if isinstance(history, dict):
        raw_status = _compact_text(history.get('status')) or 'unavailable'
        status = (
            'unavailable'
            if raw_status == keyword_history.STATUS_CONSISTENT
            and _history_requires_review(candidate)
            else raw_status
        )
        first = history.get('first_occurrence')
        if isinstance(first, dict) and first:
            identity = first.get('identity_v2') or first.get('occurrence_id') or '?'
            lines.append(
                'history_first: '
                f"{_history_position(first)} "
                f"[{identity}] "
                f"-> {first.get('current_translation') or '(empty)'} [{status}]"
            )
        else:
            lines.append(f'history_first: none [{status}]')
        if raw_status == keyword_history.STATUS_CONSISTENT and status == 'unavailable':
            lines.append('history_note: 历史证据与当前候选不一致或字段不完整，需重新导出或人工确认')
        for reason in history.get('conflict_reasons') or []:
            lines.append(f'history_note: {_compact_text(reason)}')
    else:
        lines.extend(
            [
                'history_first: none [unavailable]',
                'history_note: 缺少历史证据，需重新导出或人工确认',
            ]
        )
    if evidence:
        lines.append(f'evidence: {evidence}')
    entry_scope = candidate.get('entry_scope')
    if candidate.get('candidate_origin') == 'sugarcube_codex' or isinstance(entry_scope, dict):
        scope = entry_scope if isinstance(entry_scope, dict) else {}
        entry_id = _compact_text(candidate.get('entry_id') or scope.get('entry_id'))
        passage_name = _compact_text(scope.get('passage_name'))
        term_role = _compact_text(candidate.get('term_role'))
        if entry_id or passage_name:
            role_suffix = f' ({term_role})' if term_role else ''
            lines.append(f'entry: {passage_name or "?"} [{entry_id or "?"}]{role_suffix}')
        for relation in candidate.get('alias_relations') or []:
            if not isinstance(relation, dict):
                continue
            related = _compact_text(relation.get('related_term'))
            rel_kind = _compact_text(relation.get('relation'))
            rel_evidence = _compact_text(relation.get('evidence'))
            if related:
                ev_suffix = f' — {rel_evidence}' if rel_evidence else ''
                lines.append(f'alias: {related} ({rel_kind}){ev_suffix}')
    if action.existing_target:
        lines.append(f'existing: {action.existing_target}')
    if action.reason:
        lines.append(f'note: {action.reason}')
    return '\n'.join(lines)


def format_history_evidence_preview(candidate: dict) -> str:
    """Render the first historical occurrence for CLI/GUI merge review."""

    history = candidate.get('history_evidence')
    if not isinstance(history, dict):
        return '无历史证据（旧版候选文件）'
    raw_status = _compact_text(history.get('status')) or 'unavailable'
    status = (
        'unavailable'
        if raw_status == keyword_history.STATUS_CONSISTENT
        and _history_requires_review(candidate)
        else raw_status
    )
    first = history.get('first_occurrence')
    if isinstance(first, dict) and first:
        identity = first.get('identity_v2') or first.get('occurrence_id') or '?'
        text = (
            f"{_history_position(first)} "
            f"[{identity}] "
            f"→ {first.get('current_translation') or '(空)'} [{status}]"
        )
    else:
        text = f'无首次 occurrence [{status}]'
    reasons = [
        _compact_text(reason)
        for reason in history.get('conflict_reasons') or []
        if _compact_text(reason)
    ]
    if reasons:
        text += '；' + '；'.join(reasons)
    if raw_status == keyword_history.STATUS_CONSISTENT and status == 'unavailable':
        text += '；历史证据与当前候选不一致或字段不完整，需重新导出或人工确认'
    return text


def _preview_line_for_action(action: MergeAction) -> str:
    if action.status == 'accept':
        return f'+ {action.section}: {action.source} -> {action.target}'
    if action.status == 'overwrite':
        return (
            f'~ {action.section}: {action.source} '
            f'"{action.existing_target}" -> "{action.target}"'
        )
    return f'= skip ({action.status}): {action.source} ({action.reason})'


def _remove_from_section(glossary: dict, section: str, source: str) -> None:
    if section == GLOSSARY_SECTION_NORMALIZE:
        normalize_map = dict(glossary.get(GLOSSARY_SECTION_NORMALIZE) or {})
        normalize_map.pop(source, None)
        glossary[GLOSSARY_SECTION_NORMALIZE] = normalize_map
        return

    if section in (GLOSSARY_SECTION_PRESERVE, GLOSSARY_SECTION_NON_TRANSLATABLE):
        glossary[section] = [
            term for term in glossary.get(section) or []
            if term != source
        ]


def apply_merge_action(glossary: dict, action: MergeAction) -> None:
    if action.status not in {'accept', 'overwrite'}:
        return

    if action.status == 'overwrite' and action.existing_section:
        old_source = action.existing_source or action.source
        _remove_from_section(glossary, action.existing_section, old_source)
        overrides = glossary.get('case_sensitive')
        if old_source != action.source and isinstance(overrides, dict) and old_source in overrides:
            overrides.setdefault(action.source, overrides[old_source])
            if not any(old_source in (glossary.get(section) or ()) for section in (
                GLOSSARY_SECTION_NORMALIZE, GLOSSARY_SECTION_PRESERVE, GLOSSARY_SECTION_NON_TRANSLATABLE,
            )):
                del overrides[old_source]

    if action.section == GLOSSARY_SECTION_PRESERVE:
        terms = list(glossary.get(GLOSSARY_SECTION_PRESERVE) or [])
        if action.source not in terms:
            terms.append(action.source)
        glossary[GLOSSARY_SECTION_PRESERVE] = terms
        return

    if action.section == GLOSSARY_SECTION_NORMALIZE:
        normalize_map = dict(glossary.get(GLOSSARY_SECTION_NORMALIZE) or {})
        normalize_map[action.source] = action.target
        glossary[GLOSSARY_SECTION_NORMALIZE] = normalize_map


def backup_glossary_file(glossary_path: str) -> str:
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    backup_path = f'{glossary_path}.bak-{timestamp}'
    shutil.copy2(glossary_path, backup_path)
    return backup_path


def resolve_glossary_path_from_config(
    config: dict,
    *,
    game_root: str = '',
    tool_root: str = '',
) -> str:
    from foundation.project_asset_paths import (
        resolve_configured_glossary_value,
        resolve_glossary_path,
    )

    glossary_configured = resolve_configured_glossary_value(config)
    return resolve_glossary_path(
        glossary_configured,
        game_root=game_root,
        tool_dir=tool_root,
    )


def resolve_macro_setting_path_from_config(
    config: dict,
    *,
    game_root: str = '',
    tool_root: str = '',
) -> str:
    from foundation.project_asset_paths import resolve_macro_setting_path

    sugarcube = config.get('engine') == 'sugarcube'
    section = config.get('sync' if sugarcube else 'batch')
    macro_configured = section.get('macro_setting_file') if isinstance(section, dict) else ''
    path = resolve_macro_setting_path(
        macro_configured if isinstance(macro_configured, str) else '',
        game_root=game_root,
        tool_dir=tool_root,
    )
    if sugarcube and (not game_root or not Path(path).resolve().is_relative_to(Path(game_root).resolve())):
        return ''
    return path


def load_macro_setting_text(macro_path: str) -> str:
    if not macro_path or not os.path.isfile(macro_path):
        return ''
    try:
        with open(macro_path, encoding='utf-8-sig') as handle:
            return handle.read()
    except (OSError, UnicodeError):
        return ''


def is_likely_ui_noise(candidate: dict) -> bool:
    source = _compact_text(candidate.get('source'))
    if not source:
        return False
    normalized = source.casefold()
    if normalized in _UI_NOISE_SOURCES:
        return True
    evidence = _compact_text(candidate.get('evidence')).casefold()
    if any(marker in evidence for marker in _UI_NOISE_EVIDENCE_MARKERS):
        return True
    return len(source) <= 3 and source.isascii() and source.isalpha() and bool(evidence)


def _macro_line_suggests_preserve(line: str) -> bool:
    lowered = line.casefold()
    preserve_markers = (
        'preserve',
        'keep english',
        'keep the english',
        'do not translate',
        "don't translate",
        '保留英文',
        '保留英语',
        '不翻译',
        '请勿翻译',
    )
    return any(marker in lowered for marker in preserve_markers)


def _macro_line_suggests_translate(line: str) -> bool:
    if _macro_line_suggests_preserve(line):
        return False
    lowered = line.casefold()
    translate_markers = (
        'translate',
        'translating',
        'must be translated',
        'should be translated',
        '翻译',
        '需翻译',
        '应翻译',
    )
    return any(marker in lowered for marker in translate_markers)


def _macro_mentions_term(line: str, term: str) -> bool:
    if not term:
        return False
    return _match_key(term) in _match_key(line)


def _homonym_entry_counts(candidates: Iterable[dict]) -> dict[str, int]:
    """Count distinct structured entry IDs sharing the same normalized term."""
    entries_by_source: dict[str, set[str]] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        source_key = _match_key(candidate.get('source'))
        entry_id = _compact_text(candidate.get('entry_id'))
        if source_key and entry_id:
            entries_by_source.setdefault(source_key, set()).add(entry_id)
    return {key: len(entries) for key, entries in entries_by_source.items()}


def _homonym_warning(homonym_entry_count: int) -> str:
    return (
        f'同名多条目：当前候选文件中有 {homonym_entry_count} 个独立条目使用相同词头，'
        '请核对位置与语境后再决定是否写入全局术语表'
    )


def detect_candidate_warnings(
    candidate: dict,
    action: MergeAction,
    *,
    macro_setting_text: str = '',
    homonym_entry_count: int = 0,
) -> list[str]:
    warnings: list[str] = []
    source = _compact_text(candidate.get('source'))

    history = candidate.get('history_evidence')
    if not isinstance(history, dict):
        warnings.append('历史证据缺失（旧版或手工候选），需重新导出或人工确认')
    else:
        history_status = _compact_text(history.get('status')) or 'unavailable'
        if history_status == keyword_history.STATUS_CONSISTENT and _history_requires_review(candidate):
            warnings.append('历史证据与当前候选不一致、字段不完整或 schema 不兼容，按 unavailable 处理，需重新导出或人工确认')
        elif history_status != keyword_history.STATUS_CONSISTENT:
            first = history.get('first_occurrence')
            if isinstance(first, dict) and first:
                warnings.append(
                    '历史首次译法需人工确认：'
                    f"{_history_position(first)} "
                    f"→ {first.get('current_translation') or '(空)'}"
                )
            else:
                warnings.append('没有可自动确认的历史首次译法')
            warnings.extend(
                f'历史证据：{_compact_text(reason)}'
                for reason in history.get('conflict_reasons') or []
                if _compact_text(reason)
            )

    if action.status == 'skip_duplicate' and 'conflicts' in action.reason:
        warnings.append(f'与现有 glossary 冲突：{action.existing_target or action.reason}')
    elif action.status == 'skip_duplicate':
        warnings.append('glossary 中已有相同条目')

    if macro_setting_text and source:
        relevant_lines = [
            line.strip()
            for line in macro_setting_text.splitlines()
            if line.strip() and _macro_mentions_term(line, source)
        ]
        if action.section == GLOSSARY_SECTION_PRESERVE and any(
            _macro_line_suggests_translate(line) for line in relevant_lines
        ):
            warnings.append('macro_setting 可能要求翻译，但候选建议保留英文')
        if action.section == GLOSSARY_SECTION_NORMALIZE and any(
            _macro_line_suggests_preserve(line) for line in relevant_lines
        ):
            warnings.append('macro_setting 可能要求保留英文，但候选建议翻译')

    if homonym_entry_count > 1:
        warnings.append(_homonym_warning(homonym_entry_count))

    return warnings


def build_candidate_merge_rows(
    candidates: list[dict],
    glossary: dict,
    *,
    min_confidence: float = 0.0,
    macro_setting_text: str = '',
    homonym_counts: dict[str, int] | None = None,
) -> list[CandidateMergeRow]:
    counts = _homonym_entry_counts(candidates) if homonym_counts is None else homonym_counts
    rows: list[CandidateMergeRow] = []
    for index, candidate in enumerate(candidates):
        action = plan_merge_action(
            candidate,
            glossary,
            min_confidence=min_confidence,
        )
        if action is None:
            continue
        warnings = tuple(
            detect_candidate_warnings(
                candidate,
                action,
                macro_setting_text=macro_setting_text,
                homonym_entry_count=counts.get(_match_key(candidate.get('source')), 0),
            )
        )
        default_checked = (
            action.status in {'accept', 'overwrite'}
            and not is_likely_ui_noise(candidate)
            and not warnings
        )
        rows.append(
            CandidateMergeRow(
                index=index,
                candidate=candidate,
                action=action,
                warnings=warnings,
                default_checked=default_checked,
            ),
        )
    return rows


def preview_selected_merge_actions(
    rows: Iterable[CandidateMergeRow],
    selected_indices: set[int],
    *,
    overwrite: bool = False,
) -> dict[str, int]:
    counts = {
        'selected': 0,
        'accept': 0,
        'overwrite': 0,
        'blocked_duplicate': 0,
        'skipped': 0,
    }
    for row in rows:
        if row.index not in selected_indices:
            continue
        counts['selected'] += 1
        action = row.action
        if action.status in {'skip_empty', 'skip_low_confidence', 'skip_user'}:
            counts['skipped'] += 1
            continue
        if action.status == 'skip_duplicate':
            if overwrite and action.existing_target and 'conflicts' in action.reason:
                counts['overwrite'] += 1
            else:
                counts['blocked_duplicate'] += 1
            continue
        if action.status == 'overwrite':
            counts['overwrite'] += 1
        elif action.status == 'accept':
            counts['accept'] += 1
    return counts


def merge_selected_candidates(
    candidates: list[dict],
    selected_indices: set[int],
    glossary_path: str,
    *,
    candidates_path: str = '',
    dry_run: bool = False,
    overwrite: bool = False,
    backup: bool = True,
    min_confidence: float = 0.0,
) -> MergeSummary:
    glossary_before = load_glossary_file(glossary_path)
    glossary_after = json.loads(json.dumps(glossary_before, ensure_ascii=False))
    summary = MergeSummary(
        candidates_read=len(candidates),
        glossary_path=os.path.abspath(glossary_path),
        candidates_path=os.path.abspath(candidates_path) if candidates_path else '',
        dry_run=dry_run,
    )

    for index, candidate in enumerate(candidates):
        if index not in selected_indices:
            summary.skipped_user += 1
            summary.preview_lines.append(
                f'= skip (not selected): {_compact_text(candidate.get("source"))}'
            )
            continue

        action = plan_merge_action(
            candidate,
            glossary_after,
            min_confidence=min_confidence,
            overwrite=overwrite,
        )
        if action is None:
            continue

        if action.status == 'skip_user':
            summary.skipped_user += 1
            summary.preview_lines.append(_preview_line_for_action(action))
            continue
        if action.status == 'skip_empty':
            summary.skipped_empty += 1
            summary.preview_lines.append(_preview_line_for_action(action))
            continue
        if action.status == 'skip_low_confidence':
            summary.skipped_low_confidence += 1
            summary.preview_lines.append(_preview_line_for_action(action))
            continue
        if action.status == 'skip_duplicate':
            summary.skipped_duplicate += 1
            summary.preview_lines.append(_preview_line_for_action(action))
            continue

        apply_merge_action(glossary_after, action)
        if action.status == 'overwrite':
            summary.overwritten += 1
        summary.accepted += 1
        summary.preview_lines.append(_preview_line_for_action(action))

    if dry_run or summary.accepted == 0:
        return summary

    if os.path.isfile(glossary_path) and backup:
        summary.backup_path = backup_glossary_file(glossary_path)

    dump_glossary_file(glossary_path, glossary_after)
    summary.wrote_glossary = True
    return summary


def merge_keywords_to_glossary(
    candidates_path: str,
    glossary_path: str,
    *,
    dry_run: bool = False,
    min_confidence: float = 0.0,
    accept_confidence: float | None = None,
    overwrite: bool = False,
    interactive: bool = True,
    backup: bool = True,
    allow_history_review: bool = False,
    macro_setting_text: str = '',
    input_func: Callable[[str], str] = input,
) -> MergeSummary:
    """Merge reviewed candidates while keeping uncertain history human-gated.

    ``allow_history_review`` is reserved for an explicit user override such
    as the CLI ``--yes`` flag.  Interactive prompts and GUI row selection are
    already explicit review actions; confidence thresholds alone cannot
    bypass an ambiguous or unavailable historical evidence record.
    """

    if dry_run:
        interactive = False

    candidates = load_keyword_candidates_jsonl(candidates_path)
    homonym_counts = _homonym_entry_counts(candidates)
    glossary_before = load_glossary_file(glossary_path)
    glossary_after = json.loads(json.dumps(glossary_before, ensure_ascii=False))

    summary = MergeSummary(
        candidates_read=len(candidates),
        glossary_path=os.path.abspath(glossary_path),
        candidates_path=os.path.abspath(candidates_path),
        dry_run=dry_run,
    )

    from quality_review.keyword_evidence import is_quarantined_candidate

    quit_requested = False
    for candidate in candidates:
        if quit_requested:
            break

        if is_quarantined_candidate(candidate):
            summary.skipped_quarantined += 1
            summary.skipped_user += 1
            reasons = ', '.join(
                str(r) for r in (candidate.get('quarantine_reasons') or []) if str(r).strip()
            ) or 'quarantined'
            summary.preview_lines.append(
                f'= skip (quarantined: {reasons}): {_compact_text(candidate.get("source"))}'
            )
            continue

        if (interactive and candidate_review_decision(candidate) == 'pending'
                and _compact_text(candidate.get('source'))
                and _coerce_confidence(candidate.get('confidence')) >= min_confidence):
            print(format_candidate_preview(candidate, plan_merge_action(candidate, glossary_after)))
            choice = _compact_text(input_func('Decision [t=translate/p=preserve/s=skip/Enter=pending/q=quit]: ')).lower()
            if choice == 'q':
                break
            if choice == 't':
                candidate = {**candidate, 'decision': 'translate', 'suggested_target': input_func('Translation: ')}
            elif choice == 'p':
                candidate = {**candidate, 'decision': 'preserve'}
            elif choice == 's':
                candidate = {**candidate, 'decision': 'skip'}

        action = plan_merge_action(
            candidate,
            glossary_after,
            min_confidence=min_confidence,
            overwrite=overwrite,
        )
        if action is None:
            continue

        if action.status == 'skip_user':
            summary.skipped_user += 1
            summary.preview_lines.append(_preview_line_for_action(action))
            continue
        if action.status == 'skip_empty':
            summary.skipped_empty += 1
            summary.preview_lines.append(_preview_line_for_action(action))
            continue
        if action.status == 'skip_low_confidence':
            summary.skipped_low_confidence += 1
            summary.preview_lines.append(_preview_line_for_action(action))
            continue
        if action.status == 'skip_duplicate':
            summary.skipped_duplicate += 1
            summary.preview_lines.append(_preview_line_for_action(action))
            continue

        macro_warnings = [warning for warning in detect_candidate_warnings(
            candidate, action, macro_setting_text=macro_setting_text,
        ) if warning.startswith('macro_setting')] if macro_setting_text else []
        homonym_count = homonym_counts.get(_match_key(candidate.get('source')), 0)
        homonym_warnings = [_homonym_warning(homonym_count)] if homonym_count > 1 else []
        summary.review_warnings.extend(f'{action.source}: {warning}' for warning in (*macro_warnings, *homonym_warnings))
        summary.preview_lines.extend(f'! {action.source}: {warning}' for warning in (*macro_warnings, *homonym_warnings))
        if (
            _history_requires_review(candidate)
            and not interactive
            and not allow_history_review
        ):
            summary.skipped_user += 1
            summary.preview_lines.append(
                f'= skip (history_review): {action.source} -> {action.target}'
            )
            continue

        should_apply = False
        auto_accept = (
            accept_confidence is not None
            and _coerce_confidence(candidate.get('confidence')) >= accept_confidence
            and not _history_requires_review(candidate)
        )
        if auto_accept:
            should_apply = True
        elif interactive:
            print(format_candidate_preview(candidate, action))
            for warning in (*macro_warnings, *homonym_warnings):
                print(warning)
            while True:
                prompt = 'Add to glossary? [y/N/q]: '
                choice = _compact_text(input_func(prompt)).lower()
                if choice in {'y', 'yes'}:
                    should_apply = True
                    break
                if choice in {'n', 'no', ''}:
                    should_apply = False
                    break
                if choice in {'q', 'quit'}:
                    print('Stopping review; keeping already accepted entries.')
                    summary.preview_lines.append('= stopped review early by user')
                    quit_requested = True
                    break
                print('Please answer y, n, or q.')
            if quit_requested:
                break
        else:
            should_apply = True

        if not should_apply:
            summary.skipped_user += 1
            summary.preview_lines.append(
                f'= skip (user): {action.source} -> {action.target}'
            )
            continue

        apply_merge_action(glossary_after, action)
        if action.status == 'overwrite':
            summary.overwritten += 1
        summary.accepted += 1
        summary.preview_lines.append(_preview_line_for_action(action))

    print('Keyword glossary merge preview:')
    for line in summary.preview_lines:
        print(line)
    print(
        'Summary: '
        f'read={summary.candidates_read}, accepted={summary.accepted}, '
        f'duplicates={summary.skipped_duplicate}, '
        f'low_confidence={summary.skipped_low_confidence}, '
        f'user_skipped={summary.skipped_user}, overwritten={summary.overwritten}'
    )

    if dry_run:
        print('Dry run: glossary was not modified.')
        return summary

    if summary.accepted == 0:
        print('No glossary changes to write.')
        return summary

    if os.path.isfile(glossary_path) and backup:
        summary.backup_path = backup_glossary_file(glossary_path)
        print(f'Backup: {summary.backup_path}')

    dump_glossary_file(glossary_path, glossary_after)
    summary.wrote_glossary = True
    print(f'Updated glossary: {glossary_path}')
    return summary


def build_merge_keywords_cli_command(
    candidates_path: str,
    *,
    glossary_path: str = '',
    dry_run: bool = False,
    min_confidence: float = 0.0,
    accept_confidence: float | None = None,
    overwrite: bool = False,
    yes: bool = False,
    no_backup: bool = False,
) -> list[str]:
    command = ['merge-keywords-to-glossary', candidates_path]
    if glossary_path:
        command.extend(['--glossary', glossary_path])
    if dry_run:
        command.append('--dry-run')
    if min_confidence > 0:
        command.extend(['--min-confidence', str(min_confidence)])
    if accept_confidence is not None:
        command.extend(['--accept-confidence', str(accept_confidence)])
    if overwrite:
        command.append('--overwrite')
    if yes:
        command.append('--yes')
    if no_backup:
        command.append('--no-backup')
    return command
