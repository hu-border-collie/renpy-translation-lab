"""Shared source-term matching for translation prompts and quality checks."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
import re


VERSION = 1
_ENGLISH_TERM = re.compile(r"[A-Za-z]+(?:[ '\u2019-][A-Za-z]+)*")
_ACRONYM = re.compile(r"[A-Z]+")
_LATIN_TERM = re.compile(r"[A-Za-z0-9_'\u2019\-\s]+")
_WORD = r"[A-Za-z0-9_]"
_JOINER = r"['\u2019-]"
_EDGE_WORD = re.compile(_WORD)


def case_overrides(value):
    """Read optional, exact glossary keys with JSON boolean overrides."""
    if not isinstance(value, Mapping):
        return {}
    return {key: flag for key, flag in value.items() if isinstance(key, str) and isinstance(flag, bool)}


@dataclass(frozen=True)
class GlossaryTerm:
    source: str
    target: str
    kind: str = 'normalize'
    case_sensitive: bool | None = None

    @property
    def exact_case(self):
        if self.case_sensitive is not None:
            return self.case_sensitive
        return (self.kind == 'non_translatable' or not _ENGLISH_TERM.fullmatch(self.source)
                or bool(_ACRONYM.fullmatch(self.source)))

    def as_hit(self):
        return {'source': self.source, 'target': self.target, 'kind': self.kind}


def glossary_terms(normalize_map=None, preserve_terms=None, non_translatable_exact=None, *, case_sensitive=None):
    """Build ordered terms, keeping the existing precedence for identical keys."""
    overrides = case_overrides(case_sensitive)
    entries = [(source, target, 'normalize') for source, target in (normalize_map or {}).items()]
    entries.extend((term, term, 'preserve') for term in preserve_terms or ())
    entries.extend((term, '', 'non_translatable') for term in non_translatable_exact or ())
    terms = {}
    for source, target, kind in entries:
        if isinstance(source, str) and source.strip():
            terms.setdefault(source, GlossaryTerm(source, target, kind, overrides.get(source)))
    return list(terms.values())


@lru_cache(maxsize=4096)
def _pattern(source, exact_case):
    literal = re.escape(source)
    latin_term = _LATIN_TERM.fullmatch(source) and any(ch.isascii() and ch.isalpha() for ch in source)
    # Mixed-script and punctuated terms still have boundaries at their ASCII edges.
    if latin_term or _EDGE_WORD.fullmatch(source[0]):
        literal = rf'(?<!{_WORD})(?<!{_WORD}{_JOINER}){literal}'
    if latin_term or _EDGE_WORD.fullmatch(source[-1]):
        literal = rf'{literal}(?!{_WORD}|{_JOINER}{_WORD})'
    flags = 0 if exact_case else re.IGNORECASE
    if flags and _ENGLISH_TERM.fullmatch(source):
        flags |= re.ASCII
    return re.compile(literal, flags)


def contains_term(text, term):
    """Test one term with the same case and boundary rules as prompt injection."""
    return bool(text and term.source and _pattern(term.source, term.exact_case).search(text))


def matches_whole_term(text, term):
    """Match a complete field or token using the glossary case policy."""
    return bool(text and term.source and _pattern(term.source, term.exact_case).fullmatch(text))


def match_whole_text(text, terms):
    """Pick the winning rule for a whole line, using the same spelling priority."""
    return min(
        (term for term in terms if len(term.source) == len(text) and matches_whole_term(text, term)),
        key=lambda term: (term.source != text, term.source),
        default=None,
    )


def matched_spans(text, terms, *, preferred_kinds=(), accept_match=None):
    """Select eligible non-overlapping spans by length, optional kind, then spelling."""
    candidates = []
    for index, term in enumerate(terms):
        if term.source:
            for hit in _pattern(term.source, term.exact_case).finditer(text):
                spelling = hit.group()
                if accept_match is not None and not accept_match(term, spelling):
                    continue
                start, end = hit.span()
                candidates.append((-(end - start), term.kind not in preferred_kinds,
                                   spelling != term.source, term.source, index, start, end))
    starts = []
    winners = []
    for _, _, inexact, _, index, start, end in sorted(candidates):
        offset = bisect_left(starts, start)
        if offset and winners[offset - 1][1] > start:
            continue
        if offset < len(starts) and starts[offset] < end:
            continue
        starts.insert(offset, start)
        winners.insert(offset, (start, end, index, inexact))
    return winners


def matched_terms(text, terms):
    """Return each applied rule once, collapsing equivalent case variants."""
    selected = {}
    for start, _, index, inexact in matched_spans(text, terms):
        term = terms[index]
        # Distinct translations and explicit case-sensitive entries can coexist.
        source = term.source if term.exact_case else term.source.casefold()
        key = (source, term.exact_case, term.kind, term.target if term.kind == 'normalize' else '')
        rank = (inexact, start, index)
        if key not in selected or rank < selected[key]:
            selected[key] = rank
    return [terms[index] for index in sorted(rank[2] for rank in selected.values())]
