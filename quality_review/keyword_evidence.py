"""Shared evidence validation and quarantine rules for keyword extraction (#736).

This module is the single authority used by model response validation,
``export-keywords``, offline ``review-keywords``, and glossary merge checks to
separate grounded source terms from file paths, locator metadata, or ungrounded
candidates without silently mutating saved checkpoints or triggering redundant
whole-chunk retries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping, Sequence


REASON_SOURCE_IS_FILE_PATH = 'source_is_file_path'
REASON_SOURCE_CONTAINS_LOCATOR = 'source_contains_locator_metadata'
REASON_MISSING_SOURCE_ITEM_IDS = 'missing_source_item_ids'
REASON_UNKNOWN_SOURCE_ITEM_ID = 'unknown_source_item_id'
REASON_SOURCE_NOT_IN_CITED_ITEMS = 'source_not_in_cited_items'
REASON_SOURCE_NOT_FOUND_IN_CHUNK = 'source_not_found_in_chunk_text'

DIAG_PARTIAL_UNKNOWN_SOURCE_ID = 'partial_unknown_source_item_id_trimmed'
DIAG_PARTIAL_UNKNOWN_SUMMARY_ID = 'partial_unknown_summary_evidence_id_trimmed'
DIAG_SUMMARY_EVIDENCE_MISSING = 'summary_evidence_missing'
DIAG_CANDIDATE_QUARANTINED = 'keyword_candidate_quarantined'

# RPG Maker MV control codes (e.g. \C[2], \N[1], \., \{, \}) and Ren'Py tags ({i}, {/i}, {w=0.5}).
_MV_CONTROL_CODE_RE = re.compile(
    r'\\(?:[A-Za-z]+\[\d+\]|[.|\!{}^$><])'
)
_RENPY_TAG_RE = re.compile(r'\{/?[^{}]*\}')
_WHITESPACE_RE = re.compile(r'\s+')
_APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02bc]")
_DASH_RE = re.compile(r"[\u2010-\u2015]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
_NON_ALNUM_SEP_RE = re.compile(r'[\s\-_/]+')

# Common script/data file path or JSON locator patterns.
_FILE_EXT_PATTERN = r'(?:json|rpy|rpym|txt|csv|tsv|js|yaml|yml|md|png|ogg|wav|m4a|jpg|jpeg|webp|html|htm|xml|ini|cfg|log)'
_PURE_PATH_RE = re.compile(
    rf'^(?:[A-Za-z]:[\\/])?(?:[\w.\-]+[/\\])+[\w.\-]+\.{_FILE_EXT_PATTERN}(?:[:#][^\s]*)?$'
    rf'|^[\w.\-]+\.{_FILE_EXT_PATTERN}(?:[:#][^\s]+)?$'
    rf'|^(?:[A-Za-z]:[\\/])?(?:[\w.\-]+[/\\])+[\w.\-]+(?:#.*|:\d+)$',
    re.IGNORECASE,
)
_EMBEDDED_PATH_RE = re.compile(
    rf'(?:[A-Za-z]:[\\/])?(?:[\w.\-]+[/\\])+[\w.\-]+\.{_FILE_EXT_PATTERN}(?:[:#][^\s\])"]*)?'
    rf'|\b[\w.\-]+\.{_FILE_EXT_PATTERN}(?:#[^\s\])"]+|:\d+)\b',
    re.IGNORECASE,
)
_JSON_LOCATOR_RE = re.compile(
    r'\b(?:events|commonEvents|pages|list|terms|actors|items|skills|enemies|maps)\[\d+\]',
    re.IGNORECASE,
)
_INLINE_ID_TAG_RE = re.compile(
    r'^\s*\[[^\]]*(?:keyword:|:\d+|map\d+|\.json|\.rpy|#|\b[a-z]+\d+\b)[^\]]*\]\s*',
    re.IGNORECASE,
)
_TRAILING_LOCATOR_PAREN_RE = re.compile(
    rf'\s*[\(\[][^\)\]]*(?:[/\\]|\.{_FILE_EXT_PATTERN}|\[\d+\]|:\d+|#)[^\)\]]*[\)\]]\s*$',
    re.IGNORECASE,
)
_LEADING_PATH_COLON_RE = re.compile(
    rf'^\s*(?:[\w.\-]+[/\\])+[\w.\-]+(?:\.{_FILE_EXT_PATTERN})?(?:[:#][^\s:]*)?\s*[:\-|]\s*',
    re.IGNORECASE,
)
_STOPWORDS = frozenset({
    'a', 'an', 'the', 'of', 'to', 'in', 'on', 'at', 'for', 'with', 'from', 'by', 'and', 'or',
})


@dataclass(frozen=True)
class CandidateEvidenceResult:
    """Validation outcome for a single extracted keyword candidate."""

    accepted: bool
    candidate: dict[str, Any] | None = None
    quarantine_entry: dict[str, Any] | None = None
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    valid_source_item_ids: tuple[str, ...] = ()
    unknown_source_item_ids: tuple[str, ...] = ()
    suggested_item_ids: tuple[str, ...] = ()
    extra_diagnostics: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def _compact(value: Any) -> str:
    return _WHITESPACE_RE.sub(' ', str(value or '')).strip()


def _normalize_punctuation(text: str) -> str:
    cleaned = _APOSTROPHE_RE.sub("'", text)
    cleaned = _DASH_RE.sub('-', cleaned)
    return _WHITESPACE_RE.sub(' ', cleaned).strip()


def strip_keyword_control_codes(text: str) -> str:
    """Strip RPG Maker MV control codes and Ren'Py inline text tags.

    Literal paths such as ``logs/debug.log`` are preserved untouched.
    """
    value = str(text or '')
    if not value:
        return ''
    value = _MV_CONTROL_CODE_RE.sub('', value)
    value = _RENPY_TAG_RE.sub('', value)
    return _compact(value)


def _unit_field(unit: Any, name: str) -> Any:
    if isinstance(unit, Mapping):
        return unit.get(name)
    return getattr(unit, name, None)


def _unit_metadata(unit: Any) -> Mapping[str, Any]:
    meta = _unit_field(unit, 'metadata')
    return meta if isinstance(meta, Mapping) else {}


def _unit_text(unit: Any) -> str:
    return str(_unit_field(unit, 'text') or '')


def _unit_id(unit: Any) -> str:
    return str(_unit_field(unit, 'id') or '')


def _unit_locator_values(unit: Any) -> set[str]:
    values: set[str] = set()
    meta = _unit_metadata(unit)
    for raw in (
        _unit_field(unit, 'id'),
        _unit_field(unit, 'file_rel_path'),
        _unit_field(unit, 'file'),
        meta.get('file_rel_path'),
        meta.get('file'),
        meta.get('source_locator'),
        meta.get('occurrence_id'),
    ):
        text = _compact(raw)
        if text:
            values.add(text.casefold())
            values.add(text.replace('\\', '/').casefold())
    locator = meta.get('source_locator')
    if isinstance(locator, Mapping):
        for part in locator.values():
            text = _compact(part)
            if text and ('/' in text or '\\' in text or '.json' in text.casefold() or '.rpy' in text.casefold()):
                values.add(text.replace('\\', '/').casefold())
    return values


def looks_like_path_or_locator(
    term: str,
    *,
    item_metadata: Sequence[Mapping[str, Any] | Any] = (),
) -> str:
    """Classify whether ``term`` is a file path/locator or mixes locator metadata.

    Returns ``'source_is_file_path'``, ``'source_contains_locator_metadata'``,
    or ``''`` when the term looks like a regular term. Callers must still check
    whether the referenced source ``text`` genuinely contains the literal path
    before quarantining it.
    """
    cleaned = _compact(term)
    if not cleaned:
        return ''
    normalized_slash = cleaned.replace('\\', '/').casefold()
    known_locators: set[str] = set()
    for item in item_metadata:
        known_locators.update(_unit_locator_values(item))
    if normalized_slash in known_locators or cleaned.casefold() in known_locators:
        return REASON_SOURCE_IS_FILE_PATH
    if _PURE_PATH_RE.match(cleaned):
        return REASON_SOURCE_IS_FILE_PATH
    if _JSON_LOCATOR_RE.fullmatch(cleaned):
        return REASON_SOURCE_IS_FILE_PATH
    if (
        _EMBEDDED_PATH_RE.search(cleaned)
        or _JSON_LOCATOR_RE.search(cleaned)
        or _LEADING_PATH_COLON_RE.search(cleaned)
        or _TRAILING_LOCATOR_PAREN_RE.search(cleaned)
        or _INLINE_ID_TAG_RE.search(cleaned)
    ):
        return REASON_SOURCE_CONTAINS_LOCATOR
    for locator in known_locators:
        if len(locator) >= 5 and ('/' in locator or '.' in locator or ':' in locator) and locator in normalized_slash:
            return REASON_SOURCE_CONTAINS_LOCATOR
    return ''


def _has_cjk(text: str) -> bool:
    return any('\u3000' <= ch <= '\u9fff' or '\uf900' <= ch <= '\ufaff' for ch in text)


def _strip_possessive(word: str) -> str:
    if word.endswith("'s"):
        return word[:-2]
    if word.endswith("s'"):
        return word[:-1]
    return word


def _token_stem_candidates(word: str) -> set[str]:
    base = _strip_possessive(word.casefold())
    stems = {base}
    if len(base) > 4 and base.endswith('ies'):
        stems.add(base[:-3] + 'y')
    if len(base) > 3 and base.endswith('es'):
        stems.add(base[:-2])
        stems.add(base[:-1])
    if len(base) > 3 and base.endswith('s') and not base.endswith('ss'):
        stems.add(base[:-1])
    if len(base) > 4 and base.endswith('ing'):
        root = base[:-3]
        stems.add(root)
        stems.add(root + 'e')
        if len(root) >= 2 and root[-1] == root[-2]:
            stems.add(root[:-1])
    if len(base) > 3 and base.endswith('ed'):
        root = base[:-2]
        stems.add(root)
        stems.add(root + 'e')
        if len(root) >= 2 and root[-1] == root[-2]:
            stems.add(root[:-1])
    if len(base) > 3 and base.endswith('d') and base[-2] == 'e':
        stems.add(base[:-1])
    return {stem for stem in stems if stem}


def _tokens_match_morphologically(term_token: str, text_token: str) -> bool:
    left = _strip_possessive(term_token.casefold())
    right = _strip_possessive(text_token.casefold())
    if left == right:
        return True
    if len(left) <= 2 or len(right) <= 2:
        return False
    return bool(_token_stem_candidates(left) & _token_stem_candidates(right))


def _contains_literal_match(term: str, haystack: str) -> bool:
    if not term or not haystack:
        return False
    term_norm = _normalize_punctuation(term).casefold()
    hay_norm = _normalize_punctuation(haystack).casefold()
    if not term_norm or not hay_norm:
        return False
    # For pure short ASCII tokens (<= 3 chars), require word boundaries so "as"
    # does not falsely match "compass".
    if term_norm.isascii() and re.fullmatch(r'[a-z0-9]+', term_norm) and len(term_norm) <= 3:
        return bool(re.search(rf'(?<![A-Za-z0-9]){re.escape(term_norm)}(?![A-Za-z0-9])', hay_norm))
    if term_norm.isascii() and re.fullmatch(r'[a-z0-9][a-z0-9\s\-\']*', term_norm):
        pattern = r'[\s\-]+'.join(re.escape(part) for part in re.split(r'[\s\-]+', term_norm) if part)
        if pattern and re.search(rf'(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])', hay_norm):
            return True
    return term_norm in hay_norm


def _contains_morphological_match(term: str, haystack: str) -> bool:
    term_norm = _normalize_punctuation(term)
    hay_norm = _normalize_punctuation(haystack)
    term_tokens = _ASCII_WORD_RE.findall(term_norm)
    if not term_tokens:
        return False
    hay_tokens = _ASCII_WORD_RE.findall(hay_norm)
    if not hay_tokens:
        return False

    # Single-word inflection match (e.g. "compass" <-> "compasses", "lantern's" <-> "lantern").
    if len(term_tokens) == 1:
        return any(_tokens_match_morphologically(term_tokens[0], tok) for tok in hay_tokens)

    # Multi-word/compound phrase match: match ordered tokens allowing minor
    # intervening words/articles or control-code splits.
    significant = [tok for tok in term_tokens if tok.casefold() not in _STOPWORDS] or term_tokens
    n = len(term_tokens)
    if len(hay_tokens) >= n:
        for start in range(len(hay_tokens) - n + 1):
            if all(
                _tokens_match_morphologically(term_tokens[offset], hay_tokens[start + offset])
                for offset in range(n)
            ):
                return True
    # Allow compact window (span <= len(significant) + 3) when articles/modifiers
    # differ between the extracted noun phrase and the dialogue line.
    if len(significant) >= 2:
        matched_positions: list[int] = []
        cursor = 0
        for tok in significant:
            found_at = -1
            for idx in range(cursor, len(hay_tokens)):
                if _tokens_match_morphologically(tok, hay_tokens[idx]):
                    found_at = idx
                    break
            if found_at < 0:
                matched_positions = []
                break
            matched_positions.append(found_at)
            cursor = found_at + 1
        if matched_positions and (matched_positions[-1] - matched_positions[0]) <= len(significant) + 3:
            return True
    return False


def term_supported_by_text(term: str, text: str) -> bool:
    """Return True when ``term`` is grounded in ``text``.

    Checks raw text and control-code-stripped text with case-insensitive,
    punctuation-normalized, English inflection, and multi-word compound phrase
    matching. Literal paths that actually appear inside ``text`` return True.
    """
    cleaned_term = _compact(term)
    if not cleaned_term:
        return False
    raw_text = str(text or '')
    if not raw_text:
        return False
    stripped_text = strip_keyword_control_codes(raw_text)
    stripped_term = strip_keyword_control_codes(cleaned_term) or cleaned_term

    for candidate_term in dict.fromkeys((cleaned_term, stripped_term)):
        for haystack in dict.fromkeys((raw_text, stripped_text)):
            if _contains_literal_match(candidate_term, haystack):
                return True
            if _has_cjk(candidate_term):
                t_ns = _NON_ALNUM_SEP_RE.sub('', candidate_term).casefold()
                h_ns = _NON_ALNUM_SEP_RE.sub('', haystack).casefold()
                if t_ns and t_ns in h_ns:
                    return True
                continue
            if _contains_morphological_match(candidate_term, haystack):
                return True
    return False


def _find_supporting_unit_ids(term: str, units: Sequence[Any]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for unit in units:
        uid = _unit_id(unit)
        if not uid or uid in seen:
            continue
        if term_supported_by_text(term, _unit_text(unit)):
            seen.add(uid)
            found.append(uid)
    return found


def _build_quarantine_entry(
    candidate: Mapping[str, Any],
    *,
    raw_source_ids: Sequence[str],
    valid_source_ids: Sequence[str],
    unknown_source_ids: Sequence[str],
    reasons: Sequence[str],
    suggested_item_ids: Sequence[str],
    units_by_id: Mapping[str, Any],
) -> dict[str, Any]:
    cited_texts = [
        _compact(_unit_text(units_by_id[item_id]))[:200]
        for item_id in valid_source_ids
        if item_id in units_by_id
    ]
    return {
        'source': _compact(candidate.get('source')),
        'suggested_target': _compact(candidate.get('suggested_target')),
        'category': _compact(candidate.get('category') or 'other').lower() or 'other',
        'confidence': candidate.get('confidence'),
        'evidence': _compact(candidate.get('evidence')),
        'raw_source_item_ids': list(raw_source_ids),
        'source_item_ids': list(valid_source_ids),
        'valid_source_item_ids': list(valid_source_ids),
        'unknown_source_item_ids': list(unknown_source_ids),
        'suggested_item_ids': list(suggested_item_ids),
        'cited_texts': cited_texts,
        'review_status': 'quarantined',
        'quarantine_reasons': list(dict.fromkeys(reasons)),
    }


def validate_keyword_candidate_evidence(
    candidate: Mapping[str, Any],
    units_by_id: Mapping[str, Any],
    all_units: Sequence[Any],
    *,
    allow_legacy_unindexed: bool = False,
) -> CandidateEvidenceResult:
    """Validate one normalized candidate against the chunk's source items.

    Distinguishes recoverable single-candidate defects (quarantined for offline
    review) from chunk-level structural errors. Literal paths genuinely present
    inside the cited ``text`` are accepted rather than falsely quarantined.
    """
    source = _compact(candidate.get('source'))
    raw_ids = [
        str(value).strip()
        for value in (candidate.get('source_item_ids') or [])
        if isinstance(value, str) and value.strip()
    ]
    dedup_raw_ids = list(dict.fromkeys(raw_ids))
    valid_ids = [item_id for item_id in dedup_raw_ids if item_id in units_by_id]
    unknown_ids = [item_id for item_id in dedup_raw_ids if item_id not in units_by_id]

    if not all_units and allow_legacy_unindexed:
        return CandidateEvidenceResult(
            accepted=True,
            candidate=dict(candidate),
            valid_source_item_ids=tuple(valid_ids),
            unknown_source_item_ids=tuple(unknown_ids),
        )

    if not valid_ids:
        if allow_legacy_unindexed and not dedup_raw_ids:
            suggested = _find_supporting_unit_ids(source, all_units)
            if suggested:
                locator_kind = looks_like_path_or_locator(source, item_metadata=all_units)
                if locator_kind and not any(
                    _contains_literal_match(source, _unit_text(units_by_id[uid]))
                    for uid in suggested
                    if uid in units_by_id
                ):
                    return CandidateEvidenceResult(
                        accepted=False,
                        quarantine_entry=_build_quarantine_entry(
                            candidate,
                            raw_source_ids=dedup_raw_ids,
                            valid_source_ids=(),
                            unknown_source_ids=unknown_ids,
                            reasons=(locator_kind,),
                            suggested_item_ids=suggested,
                            units_by_id=units_by_id,
                        ),
                        reasons=(locator_kind,),
                        suggested_item_ids=tuple(suggested),
                    )
                accepted = dict(candidate)
                accepted['source_item_ids'] = []
                return CandidateEvidenceResult(
                    accepted=True,
                    candidate=accepted,
                    valid_source_item_ids=tuple(suggested),
                    suggested_item_ids=tuple(suggested),
                )
            return CandidateEvidenceResult(
                accepted=True,
                candidate=dict(candidate),
            )
        reasons: list[str] = []
        if not dedup_raw_ids:
            reasons.append(REASON_MISSING_SOURCE_ITEM_IDS)
        else:
            reasons.append(REASON_UNKNOWN_SOURCE_ITEM_ID)
        suggested = _find_supporting_unit_ids(source, all_units)
        locator_kind = looks_like_path_or_locator(source, item_metadata=all_units)
        if locator_kind and not suggested:
            reasons.append(locator_kind)
        return CandidateEvidenceResult(
            accepted=False,
            quarantine_entry=_build_quarantine_entry(
                candidate,
                raw_source_ids=dedup_raw_ids,
                valid_source_ids=(),
                unknown_source_ids=unknown_ids,
                reasons=reasons,
                suggested_item_ids=suggested,
                units_by_id=units_by_id,
            ),
            reasons=tuple(reasons),
            unknown_source_item_ids=tuple(unknown_ids),
            suggested_item_ids=tuple(suggested),
        )

    cited_units = [units_by_id[item_id] for item_id in valid_ids]
    supporting_cited_ids = [
        item_id for item_id in valid_ids
        if term_supported_by_text(source, _unit_text(units_by_id[item_id]))
    ]
    locator_kind = looks_like_path_or_locator(source, item_metadata=all_units)

    if supporting_cited_ids:
        # Even if a substring matches, reject mixed locator contamination when
        # the literal full candidate string does not actually appear in text.
        if locator_kind == REASON_SOURCE_CONTAINS_LOCATOR and not any(
            _contains_literal_match(source, _unit_text(units_by_id[item_id]))
            for item_id in supporting_cited_ids
        ):
            suggested = _find_supporting_unit_ids(source, all_units)
            return CandidateEvidenceResult(
                accepted=False,
                quarantine_entry=_build_quarantine_entry(
                    candidate,
                    raw_source_ids=dedup_raw_ids,
                    valid_source_ids=valid_ids,
                    unknown_source_ids=unknown_ids,
                    reasons=(REASON_SOURCE_CONTAINS_LOCATOR,),
                    suggested_item_ids=suggested,
                    units_by_id=units_by_id,
                ),
                reasons=(REASON_SOURCE_CONTAINS_LOCATOR,),
                valid_source_item_ids=tuple(valid_ids),
                unknown_source_item_ids=tuple(unknown_ids),
                suggested_item_ids=tuple(suggested),
            )
        accepted = dict(candidate)
        accepted['source_item_ids'] = list(supporting_cited_ids)
        warnings: tuple[str, ...] = ()
        if unknown_ids:
            warnings = (DIAG_PARTIAL_UNKNOWN_SOURCE_ID,)
            accepted['trimmed_unknown_source_item_ids'] = list(unknown_ids)
        return CandidateEvidenceResult(
            accepted=True,
            candidate=accepted,
            warnings=warnings,
            valid_source_item_ids=tuple(supporting_cited_ids),
            unknown_source_item_ids=tuple(unknown_ids),
        )

    # Not supported by any cited item's text. Classify the root cause cleanly.
    suggested = _find_supporting_unit_ids(source, all_units)
    if locator_kind:
        reasons = [locator_kind]
    elif suggested:
        reasons = [REASON_SOURCE_NOT_IN_CITED_ITEMS]
    else:
        reasons = [REASON_SOURCE_NOT_FOUND_IN_CHUNK]
    if unknown_ids:
        reasons.append(REASON_UNKNOWN_SOURCE_ITEM_ID)
    return CandidateEvidenceResult(
        accepted=False,
        quarantine_entry=_build_quarantine_entry(
            candidate,
            raw_source_ids=dedup_raw_ids,
            valid_source_ids=valid_ids,
            unknown_source_ids=unknown_ids,
            reasons=reasons,
            suggested_item_ids=suggested,
            units_by_id=units_by_id,
        ),
        reasons=tuple(reasons),
        valid_source_item_ids=tuple(valid_ids),
        unknown_source_item_ids=tuple(unknown_ids),
        suggested_item_ids=tuple(suggested),
    )


def is_quarantined_candidate(candidate: Mapping[str, Any]) -> bool:
    """Return True when a candidate record is isolated for human review."""
    if not isinstance(candidate, Mapping):
        return True
    if str(candidate.get('review_status') or '').strip().casefold() == 'quarantined':
        return True
    reasons = candidate.get('quarantine_reasons')
    return isinstance(reasons, list) and any(str(item).strip() for item in reasons)
