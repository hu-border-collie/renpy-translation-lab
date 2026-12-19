"""Structured offline term export for explicit SugarCube codex/dictionary scopes.

Only the passages listed in ``index_passages`` (plus their direct static link
and include targets) and ``entry_passages`` are read. Terms are always kept
scoped to their individual ``entry_id`` so distinct entries that share the same
headword are never merged across entries, and explicit alias claims are stored
as auditable evidence rather than automatic translations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Sequence
import unicodedata

from engine_adapters.sugarcube import confirmed_wiki_spans
from engine_adapters.sugarcube_markup import (
    Passage,
    WIKI_AMBIGUOUS_LABEL,
    placeholder_spans,
    read_story,
    scan_passage,
)
from quality_review.offline_keywords import _COMMON, _NAVIGATION, _TITLES


_ENTRY_ID_PREFIX = "sugarcube:codex:passage:"
_MAX_TERM_LEN = 64
_MAX_HEADWORD_LINE_LEN = 80
_MAX_INLINE_HEADWORD_LEN = 48
_MAX_EXCERPT_LEN = 160

_PROTECTED_WRAPPER = re.compile(r"\{\{sc:[1-9][0-9]*:(?:open|close)\}\}")
_PROTECTED_ENTITY = re.compile(r"\{\{sc:[1-9][0-9]*:entity:([^{}\r\n])\}\}")
_PROTECTED_REFERENCE = re.compile(r"\{\{sc:[1-9][0-9]*:reference:[^}]+\}\}")
_QUOTED_TARGET = re.compile(r"""(['"])([^'"\\\r\n]+)\1""")
_HEADING_PREFIX = re.compile(r"<(?:h[1-6]|strong|b)(?:\s[^>]*)?>\s*$", re.IGNORECASE)
_TRAILING_HONORIFIC = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Fr|Rev|Capt|Gen|Lt|Sgt)\.$")
_LEADING_ARTICLE = re.compile(r"^(?:the|an?)\s+", re.IGNORECASE)
_FIELD_SPLIT = re.compile(r"[,、;；/]+")
_SENTENCE_PUNCT = re.compile(r"[.?!。！？\r\n]")
_DISALLOWED_MARKUP = re.compile(r"[<>[\]{}\\]|<<|\[\[")
_CJK_CHAR = re.compile(r"[\u3400-\u9fff]")
_ASCII_WORD = re.compile(r"[A-Za-z]+(?:[’'\-][A-Za-z]+)*")

_WRAPPER_PAIRS = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("‘", "’"),
    ("「", "」"),
    ("『", "』"),
    ("《", "》"),
    ("【", "】"),
)

_NAV_EXACT = frozenset({
    "back", "close", "continue", "exit", "home", "index", "menu", "next", "prev", "previous", "return",
    "返回", "关闭", "退出", "主菜单", "主页", "目录", "索引", "上一页", "下一页", "继续",
})
_NAV_PREFIX = re.compile(r"^(?:back to|return to|go back(?: to)?)\b", re.IGNORECASE)

_FIELD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("equivalent_alias", re.compile(r"^(?:Aliases?|Also known as|A\.?K\.?A\.?|Other names?)\s*[:：]\s*(.+)$", re.IGNORECASE)),
    ("short_for", re.compile(r"^(?:Short form|Abbreviation|Abbreviated as|Shortened to)\s*[:：]\s*(.+)$", re.IGNORECASE)),
    ("full_name_of", re.compile(r"^(?:Full name|Long form|Stands for)\s*[:：]\s*(.+)$", re.IGNORECASE)),
    ("equivalent_alias", re.compile(r"^(?:别名|又名|又称|亦称|亦名|俗称)\s*[:：]\s*(.+)$")),
    ("short_for", re.compile(r"^(?:简称|缩写|简写)\s*[:：]\s*(.+)$")),
    ("full_name_of", re.compile(r"^(?:全称)\s*[:：]\s*(.+)$")),
)
_ANY_FIELD_PREFIX = tuple(pattern for _, pattern in _FIELD_PATTERNS)

_EN_GLUE = r"(?:of|the|de|di|van|von)"
_EN_WORD = r"[A-Z][A-Za-z0-9’'\-]*"
_EN_PHRASE = rf"(?:{_EN_WORD}(?:[ \t]+(?:{_EN_WORD}|{_EN_GLUE})){{0,5}})"
_EN_QUOTED = r"""(?:"[^"\r\n]{1,64}"|'[^'\r\n]{1,64}'|“[^”\r\n]{1,64}”)"""
_EN_TERM = rf"(?:{_EN_QUOTED}|(?:(?:the|an?)[ \t]+)?{_EN_PHRASE})"

_CN_QUOTED = r"(?:「[^」\r\n]{1,32}」|『[^』\r\n]{1,32}』|“[^”\r\n]{1,32}”|\"[^\"\r\n]{1,32}\"|《[^》\r\n]{1,32}》)"
_CN_UNQUOTED = r"[\u3400-\u9fffA-Za-z0-9·\-]{2,12}?"
_CN_STOP = r"[^\u3400-\u9fffA-Za-z0-9·\-]"
_CN_TERM = rf"(?:{_CN_QUOTED}|[\u3400-\u9fffA-Za-z0-9·\-]{{2,12}})"
_CN_TERM_LAZY = rf"(?:{_CN_QUOTED}|{_CN_UNQUOTED})"

# Inline patterns yield (term_a, term_b, relation_of_a_to_b) where relation is
# one of "equivalent_alias", "short_for" (A is short for B), or "full_name_of"
# (A is full name of B).
_INLINE_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    # English: A short_for B
    ("ab", "short_for", re.compile(
        rf"(?P<a>{_EN_TERM})[ \t]+(?:is|are)[ \t]+(?:short[ \t]+for|an?[ \t]+abbreviation[ \t]+(?:of|for)|the[ \t]+short[ \t]+form[ \t]+of)[ \t]+(?P<b>{_EN_TERM})(?=$|[,.;:!?)\]])",
        re.IGNORECASE,
    )),
    ("ab", "short_for", re.compile(
        rf"(?P<a>{_EN_TERM}),[ \t]*(?:short[ \t]+for|abbreviated[ \t]+from|shortened[ \t]+from)[ \t]+(?P<b>{_EN_TERM})(?=$|[,.;:!?)\]])",
        re.IGNORECASE,
    )),
    ("ab", "short_for", re.compile(
        rf"(?P<a>{_EN_TERM})[ \t]*\([ \t]*(?:short[ \t]+for|abbreviated[ \t]+from|full[ \t]+name:?)[ \t]+(?P<b>{_EN_TERM})[ \t]*\)",
        re.IGNORECASE,
    )),
    # English: B full_name_of A (so A short_for B)
    ("ba", "short_for", re.compile(
        rf"(?P<b>{_EN_TERM})[ \t]*(?:\(|,[ \t]*)(?:short(?:ened)?(?:[ \t]+(?:to|as))?|abbreviated(?:[ \t]+(?:as|to))?)[ \t]+(?P<a>{_EN_TERM})(?:\)|(?=$|[,.;:!?]))",
        re.IGNORECASE,
    )),
    ("ba", "short_for", re.compile(
        rf"(?P<b>{_EN_TERM})[ \t]+(?:is|are)[ \t]+(?:shortened[ \t]+to|abbreviated[ \t]+as)[ \t]+(?P<a>{_EN_TERM})(?=$|[,.;:!?)\]])",
        re.IGNORECASE,
    )),
    # English: equivalent alias
    ("ab", "equivalent_alias", re.compile(
        rf"(?P<a>{_EN_TERM})[ \t]*(?:\(|,[ \t]*|[ \t]+(?:is|are)[ \t]+)(?:also[ \t]+known[ \t]+as|also[ \t]+called|known[ \t]+as|a\.?k\.?a\.?|or[ \t]+simply)[ \t]+(?P<b>{_EN_TERM})(?:\)|(?=$|[,.;:!?]))",
        re.IGNORECASE,
    )),
    # Chinese: equivalent alias
    ("ab", "equivalent_alias", re.compile(
        rf"(?P<a>{_CN_TERM_LAZY})[，,、\s]*(?:又称|也称|亦称|又名|亦名|俗称)(?:为|作)?[：:\s]*(?P<b>{_CN_TERM_LAZY})(?=$|{_CN_STOP}|[，。、；：（）()是的为])",
    )),
    ("ab", "equivalent_alias", re.compile(
        rf"(?P<a>{_CN_TERM_LAZY})[（(](?:又称|也称|亦称|又名|亦名|别名)[：:\s]*(?P<b>{_CN_TERM_LAZY})[）)]",
    )),
    ("ab", "equivalent_alias", re.compile(
        rf"(?P<a>{_CN_TERM_LAZY})\s*与\s*(?P<b>{_CN_TERM_LAZY})\s*(?:互为别名|同指|为同一)",
    )),
    # Chinese: A short_for B
    ("ab", "short_for", re.compile(
        rf"(?P<a>{_CN_TERM_LAZY})[，,、\s]*(?:是|为)?(?P<b>{_CN_TERM_LAZY})的?(?:简称|缩写|简写)(?=$|{_CN_STOP}|[，。、；：（）()])",
    )),
    # Chinese: B has short form A
    ("ba", "short_for", re.compile(
        rf"(?P<b>{_CN_TERM_LAZY})[，,、\s]*(?:简称|简称为|缩写为)[：:\s]*(?P<a>{_CN_TERM_LAZY})(?=$|{_CN_STOP}|[，。、；：（）()是的为])",
    )),
    ("ba", "short_for", re.compile(
        rf"(?P<b>{_CN_TERM_LAZY})[（(](?:简称|缩写)[：:\s]*(?P<a>{_CN_TERM_LAZY})[）)]",
    )),
    # Chinese: A has full name B -> B full_name_of A / A short_for B
    ("ab", "short_for", re.compile(
        rf"(?P<a>{_CN_TERM_LAZY})[，,、\s]*(?:全称|全称为)[：:\s]*(?P<b>{_CN_TERM_LAZY})(?=$|{_CN_STOP}|[，。、；：（）()是的为])",
    )),
    ("ab", "short_for", re.compile(
        rf"(?P<a>{_CN_TERM_LAZY})[（(](?:全称)[：:\s]*(?P<b>{_CN_TERM_LAZY})[）)]",
    )),
)

# Leading implicit-subject clauses anchor directly to the entry's headword.
_LEADING_CLAUSES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("short_for", re.compile(rf"^(?:short[ \t]+for|abbreviated[ \t]+from|shortened[ \t]+from)[ \t]+(?P<b>{_EN_TERM})(?=$|[,.;:!?)\]])", re.IGNORECASE)),
    ("full_name_of", re.compile(rf"^(?:shortened[ \t]+to|abbreviated[ \t]+as)[ \t]+(?P<b>{_EN_TERM})(?=$|[,.;:!?)\]])", re.IGNORECASE)),
    ("equivalent_alias", re.compile(rf"^(?:also[ \t]+known[ \t]+as|also[ \t]+called|a\.?k\.?a\.?)[ \t]+(?P<b>{_EN_TERM})(?=$|[,.;:!?)\]])", re.IGNORECASE)),
    ("equivalent_alias", re.compile(rf"^(?:又称|也称|亦称|又名|亦名|别名)[：:\s]*(?P<b>{_CN_TERM_LAZY})(?=$|{_CN_STOP}|[，。、；：（）()是的为])")),
    ("full_name_of", re.compile(rf"^(?:简称|简称为|缩写为)[：:\s]*(?P<b>{_CN_TERM_LAZY})(?=$|{_CN_STOP}|[，。、；：（）()是的为])")),
    ("short_for", re.compile(rf"^(?:全称|全称为)[：:\s]*(?P<b>{_CN_TERM_LAZY})(?=$|{_CN_STOP}|[，。、；：（）()是的为])")),
)

# Ensure regex constants reference _CN_TERM cleanly if needed in future rules.
_ = _CN_TERM


@dataclass(frozen=True)
class CodexExportResult:
    """Structured codex export output plus auditable scope diagnostics."""

    candidates: tuple[dict[str, Any], ...]
    index_passages: tuple[dict[str, str], ...]
    entry_passages: tuple[dict[str, str], ...]
    unresolved_targets: tuple[dict[str, Any], ...]
    skipped_entries: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class _IndexLink:
    index_passage_id: str
    index_passage_name: str
    target_passage_id: str
    label: str
    location: dict[str, Any]
    evidence: str


@dataclass
class _EntryTerm:
    source: str
    term_role: str
    locations: list[dict[str, Any]] = field(default_factory=list)
    evidence_items: list[str] = field(default_factory=list)
    alias_relations: list[dict[str, Any]] = field(default_factory=list)
    _seen_locations: set[str] = field(default_factory=set)
    _seen_evidence: set[str] = field(default_factory=set)
    _seen_relations: set[tuple[str, str, str]] = field(default_factory=set)

    def add_location(self, location: dict[str, Any]) -> None:
        locator = location.get("source_locator", {})
        inner = locator.get("locator", {}) if isinstance(locator, dict) else {}
        key = f"{location.get('passage_id')}:{inner.get('slot')}:{location.get('role')}"
        if key not in self._seen_locations:
            self._seen_locations.add(key)
            self.locations.append(location)

    def add_evidence(self, item: str) -> None:
        text = " ".join(item.split())
        if text and text not in self._seen_evidence:
            self._seen_evidence.add(text)
            self.evidence_items.append(text)

    def add_relation(
        self,
        *,
        related_term: str,
        relation: str,
        source_kind: str,
        entry_id: str,
        evidence: str,
        source_location: dict[str, Any],
    ) -> None:
        key = (_term_key(related_term), relation, source_kind)
        if key in self._seen_relations:
            return
        self._seen_relations.add(key)
        self.alias_relations.append({
            "related_term": related_term,
            "relation": relation,
            "source_kind": source_kind,
            "entry_id": entry_id,
            "evidence": evidence,
            "source_location": source_location,
        })


def _term_key(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("’", "'").casefold().strip()


def _has_dynamic_placeholder(text: str) -> bool:
    return bool(_PROTECTED_REFERENCE.search(text) or re.search(r"[$?][A-Za-z]", text))


def _display_text(text: str) -> str:
    """Remove protected formatting markers and decode protected single entities."""
    cleaned = _PROTECTED_WRAPPER.sub("", text)
    cleaned = _PROTECTED_ENTITY.sub(r"\1", cleaned)
    return " ".join(cleaned.split())


def _strip_wrappers(text: str) -> tuple[str, bool]:
    value = text.strip()
    was_quoted = False
    while len(value) >= 2:
        matched = False
        for left, right in _WRAPPER_PAIRS:
            if value.startswith(left) and value.endswith(right):
                inner = value[len(left):-len(right)].strip()
                if inner:
                    value = inner
                    was_quoted = True
                    matched = True
                    break
        if not matched:
            break
    return value, was_quoted


def _clean_term(raw: str, *, allow_lowercase: bool = False) -> str:
    """Return a validated display term, or empty string for ordinary prose/noise."""
    if not raw or _has_dynamic_placeholder(raw):
        return ""
    value = _display_text(raw)
    value, was_quoted = _strip_wrappers(value)
    if not was_quoted:
        value = _LEADING_ARTICLE.sub("", value).strip()
    value = value.strip(" \t\r\n,，、;；:：")
    if not value or len(value) > _MAX_TERM_LEN:
        return ""
    if _DISALLOWED_MARKUP.search(value):
        return ""
    if _SENTENCE_PUNCT.search(value) and not _TRAILING_HONORIFIC.fullmatch(value):
        # Allow honorifics inside a short title like "Dr. Vale", reject sentence breaks.
        stripped = re.sub(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Fr|Rev|Capt|Gen|Lt|Sgt)\.", "", value)
        if _SENTENCE_PUNCT.search(stripped):
            return ""
    if not any(ch.isalpha() for ch in value):
        return ""
    if _is_navigation_label(value):
        return ""
    key = _term_key(value)
    if _CJK_CHAR.search(value):
        return value
    words = _ASCII_WORD.findall(value)
    if not words:
        return ""
    if len(words) == 1:
        if key in _COMMON or key in _NAVIGATION or key in _TITLES:
            return ""
        if not (was_quoted or allow_lowercase or value[0].isupper()):
            return ""
        return value
    # Multi-word English terms must be quoted or carry proper-noun capitalization
    # unless explicitly allowed from a structured title/index link.
    if not (was_quoted or allow_lowercase or any(word[0].isupper() for word in words)):
        return ""
    if all(_term_key(word) in (_COMMON | _NAVIGATION) for word in words):
        return ""
    return value


def _is_navigation_label(text: str) -> bool:
    key = _term_key(text)
    return key in _NAV_EXACT or bool(_NAV_PREFIX.match(key))


def _is_field_line(text: str) -> bool:
    return any(pattern.match(text) for pattern in _ANY_FIELD_PREFIX)


def _inverse_relation(relation: str) -> str:
    if relation == "short_for":
        return "full_name_of"
    if relation == "full_name_of":
        return "short_for"
    return "equivalent_alias"


def _excerpt(passage_name: str, text: str) -> str:
    cleaned = _display_text(text)
    if len(cleaned) > _MAX_EXCERPT_LEN:
        cleaned = cleaned[:_MAX_EXCERPT_LEN - 1].rstrip() + "…"
    return f"{passage_name} · {cleaned}"


def _occurrence_location(row: Any, role: str) -> dict[str, Any]:
    inner = row.locator.locator
    return {
        "occurrence_id": row.occurrence_id,
        "source_locator": row.locator.to_dict(),
        "passage_id": inner["passage_id"],
        "passage_name": inner["passage_name"],
        "role": role,
    }


def _inventory_location(candidate: Any, role: str) -> dict[str, Any]:
    inner = candidate.locator.locator
    return {
        "occurrence_id": "",
        "source_locator": candidate.locator.to_dict(),
        "passage_id": inner["passage_id"],
        "passage_name": inner["passage_name"],
        "role": role,
    }


def _looks_like_headword_line(passage: Passage, occ: Any, text: str) -> bool:
    if not text or len(text) > _MAX_HEADWORD_LINE_LEN or _is_field_line(text):
        return False
    if _has_dynamic_placeholder(occ.unit.text):
        return False
    inner = occ.locator.locator
    if inner.get("format_wrapper"):
        return True
    rel_start = inner["start"] - passage.offset
    if rel_start > 0 and _HEADING_PREFIX.search(passage.raw[max(0, rel_start - 48):rel_start]):
        return True
    # Reject lines that look like full sentences or explicit alias clauses.
    stripped = re.sub(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Fr|Rev|Capt|Gen|Lt|Sgt)\.", "", text)
    if _SENTENCE_PUNCT.search(stripped):
        return False
    if any(pattern.search(text) for _, _, pattern in _INLINE_PATTERNS):
        return False
    if re.search(r"[:：]\s+\S", text):
        return False
    if not _CJK_CHAR.search(text):
        words = _ASCII_WORD.findall(text)
        if not words or len(words) > 6:
            return False
        if not any(word[0].isupper() for word in words):
            return False
        if all(_term_key(word) in (_COMMON | _NAVIGATION) for word in words):
            return False
    return True


def _extract_headword(
    passage: Passage,
    body_occurrences: Sequence[Any],
    index_links: Sequence[_IndexLink],
) -> tuple[str, dict[str, Any] | None, Any | None]:
    """Return (headword, primary_location, headword_occurrence_or_None)."""
    if body_occurrences:
        first_occ = body_occurrences[0]
        first_text = _display_text(first_occ.unit.text)
        if _looks_like_headword_line(passage, first_occ, first_text):
            headword = _clean_term(first_text, allow_lowercase=True)
            if headword:
                return headword, _occurrence_location(first_occ, "entry_headword"), first_occ
        # Leading "<Headword>: <definition>" line.
        prefix_match = re.match(r"^([^:：—–\r\n]{1,48})\s*[:：—–]\s+\S", first_text)
        if prefix_match and not _is_field_line(first_text):
            headword = _clean_term(prefix_match.group(1), allow_lowercase=True)
            if headword:
                return headword, _occurrence_location(first_occ, "entry_headword"), first_occ

    for link in index_links:
        if link.label:
            headword = _clean_term(link.label, allow_lowercase=True)
            if headword:
                return headword, link.location, None

    if body_occurrences:
        first_occ = body_occurrences[0]
        first_text = _display_text(first_occ.unit.text)
        for order, _, pattern in _INLINE_PATTERNS:
            match = pattern.match(first_text)
            if match:
                raw_lead = match.group("a") if order == "ab" else match.group("b")
                headword = _clean_term(raw_lead)
                if headword:
                    return headword, _occurrence_location(first_occ, "entry_headword"), first_occ

    return "", None, None


def _normalize_selectors(values: Sequence[str]) -> tuple[str, ...]:
    seen: list[str] = []
    for raw in values:
        item = str(raw).strip()
        if item and item not in seen:
            seen.append(item)
    return tuple(seen)


def _resolve_passages(
    selectors: Sequence[str],
    by_pid: dict[str, Passage],
    by_name: dict[str, Passage],
) -> tuple[Passage, ...]:
    resolved: list[Passage] = []
    seen: set[str] = set()
    for selector in selectors:
        passage = by_pid.get(selector) or by_name.get(selector)
        if passage is None:
            raise ValueError(f"Unknown SugarCube codex passage: {selector!r}.")
        pid = passage.attributes["pid"]
        if pid not in seen:
            seen.add(pid)
            resolved.append(passage)
    return tuple(resolved)


def _extract_inline_alias_claims(
    text: str,
    headword: str,
    anchors: set[str],
) -> list[tuple[str, str, str]]:
    """Return explicit (term_a, term_b, relation_of_a_to_b) tuples anchored to this entry."""
    claims: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    def record(term_a: str, term_b: str, relation: str) -> None:
        if not term_a or not term_b:
            return
        key_a, key_b = _term_key(term_a), _term_key(term_b)
        if key_a == key_b:
            return
        if key_a not in anchors and key_b not in anchors:
            return
        sig = (key_a, key_b, relation)
        if sig not in seen:
            seen.add(sig)
            claims.append((term_a, term_b, relation))

    # Field lines apply directly to the entry headword.
    for relation, pattern in _FIELD_PATTERNS:
        match = pattern.match(text)
        if not match:
            continue
        for part in _FIELD_SPLIT.split(match.group(1)):
            alias = _clean_term(part)
            if alias:
                record(alias, headword, relation)
        return claims

    # Leading implicit-subject clauses anchor directly to the entry headword.
    for relation, pattern in _LEADING_CLAUSES:
        match = pattern.match(text)
        if match:
            other = _clean_term(match.group("b"))
            if other:
                record(headword, other, relation)

    # Full inline explicit definition sentences.
    for order, relation, pattern in _INLINE_PATTERNS:
        for match in pattern.finditer(text):
            term_a = _clean_term(match.group("a"))
            term_b = _clean_term(match.group("b"))
            if term_a and term_b:
                record(term_a, term_b, relation)

    return claims


def extract_codex_candidates(
    snapshot: Any,
    *,
    index_passages: Sequence[str] = (),
    entry_passages: Sequence[str] = (),
) -> CodexExportResult:
    """Export pending structured term candidates from an explicit SugarCube codex scope.

    Reads only the selected index passages (and their direct static targets) and
    explicitly selected entry passages. Candidates are never merged across
    distinct entry passages and never modify the project glossary.
    """
    index_selectors = _normalize_selectors(index_passages)
    entry_selectors = _normalize_selectors(entry_passages)
    if not index_selectors and not entry_selectors:
        raise ValueError(
            "Select at least one SugarCube codex index or entry passage "
            "(sugarcube.codex_index_passages / sugarcube.codex_entry_passages or --codex-index / --codex-entry)."
        )

    doc = snapshot.project.source_documents[0]
    story = read_story(doc.text())
    confirmed = confirmed_wiki_spans(snapshot.project)
    by_pid = {p.attributes["pid"]: p for p in story.passages}
    by_name = {p.attributes["name"]: p for p in story.passages}
    passage_names = set(by_name)

    selected_indexes = _resolve_passages(index_selectors, by_pid, by_name)
    selected_entries = _resolve_passages(entry_selectors, by_pid, by_name)
    index_pids = {p.attributes["pid"] for p in selected_indexes}
    direct_entry_pids = {p.attributes["pid"] for p in selected_entries}

    occ_by_slot: dict[tuple[str, int], Any] = {}
    body_by_passage: dict[str, list[Any]] = {}
    for occ in snapshot.sync.occurrences.values():
        inner = occ.locator.locator
        pid = inner["passage_id"]
        occ_by_slot[(pid, inner["slot"])] = occ
        if inner["kind"] == "body":
            body_by_passage.setdefault(pid, []).append(occ)
    for rows in body_by_passage.values():
        rows.sort(key=lambda item: (item.locator.locator["start"], item.locator.locator["slot"]))

    inv_by_slot: dict[tuple[str, int], Any] = {
        (c.locator.locator["passage_id"], c.locator.locator["slot"]): c
        for c in snapshot.inventory.candidates
    }

    links_by_target: dict[str, list[_IndexLink]] = {}
    target_order: list[str] = []
    unresolved_targets: list[dict[str, Any]] = []

    def add_target(target_pid: str, link: _IndexLink | None = None) -> None:
        if target_pid not in target_order:
            target_order.append(target_pid)
        if link is not None:
            links_by_target.setdefault(target_pid, []).append(link)

    for idx_passage in selected_indexes:
        idx_pid = idx_passage.attributes["pid"]
        idx_name = idx_passage.attributes["name"]
        scan = scan_passage(idx_passage, passage_names, confirmed_wiki_labels=confirmed)
        events_by_trigger: dict[int, list[Any]] = {}
        for event in scan.events:
            if event.kind in {"goto", "include"}:
                if event.trigger is not None:
                    events_by_trigger.setdefault(event.trigger, []).append(event)
                elif event.kind == "include":
                    match = _QUOTED_TARGET.fullmatch(event.argument)
                    target_name = match.group(2) if match else ""
                    if target_name in by_name:
                        target_pid = by_name[target_name].attributes["pid"]
                        if target_pid not in index_pids or target_pid in direct_entry_pids:
                            add_target(target_pid)
                    else:
                        unresolved_targets.append({
                            "passage_id": idx_pid,
                            "passage_name": idx_name,
                            "slot": -1,
                            "label": event.argument,
                            "reason": "unlocatable_target",
                        })

        for slot, region in enumerate(scan.regions):
            is_ambiguous_wiki = region.kind == "dynamic" and region.detail == WIKI_AMBIGUOUS_LABEL
            if region.destination and (region.kind in {"wiki_label", "wiki_bare", "macro_label"} or is_ambiguous_wiki):
                target_passage = by_name.get(region.destination)
                if target_passage is None:
                    unresolved_targets.append({
                        "passage_id": idx_pid,
                        "passage_name": idx_name,
                        "slot": slot,
                        "label": _display_text(region.text),
                        "reason": "unlocatable_target",
                    })
                    continue
                target_pid = target_passage.attributes["pid"]
                label = _clean_term(region.text, allow_lowercase=True)
                if (not label and _is_navigation_label(_display_text(region.text))) or (
                    target_pid in index_pids and target_pid not in direct_entry_pids
                ):
                    if target_pid not in direct_entry_pids:
                        continue
                occ = occ_by_slot.get((idx_pid, slot))
                inv = inv_by_slot.get((idx_pid, slot))
                location = (
                    _occurrence_location(occ, "index_link")
                    if occ is not None
                    else _inventory_location(inv, "index_link")
                    if inv is not None
                    else {
                        "occurrence_id": "",
                        "source_locator": {},
                        "passage_id": idx_pid,
                        "passage_name": idx_name,
                        "role": "index_link",
                    }
                )
                add_target(
                    target_pid,
                    _IndexLink(
                        index_passage_id=idx_pid,
                        index_passage_name=idx_name,
                        target_passage_id=target_pid,
                        label=label,
                        location=location,
                        evidence=_excerpt(idx_name, region.text),
                    ),
                )
                continue

            if region.kind == "macro_label" and not region.destination and region.trigger is not None:
                trigger_events = events_by_trigger.get(region.trigger, ())
                resolved_targets: list[str] = []
                has_unresolved = False
                for event in trigger_events:
                    match = _QUOTED_TARGET.fullmatch(event.argument)
                    target_name = match.group(2) if match else ""
                    if target_name in by_name:
                        target_pid = by_name[target_name].attributes["pid"]
                        if target_pid not in resolved_targets:
                            resolved_targets.append(target_pid)
                    else:
                        has_unresolved = True
                display = _display_text(region.text)
                if len(resolved_targets) == 1 and not has_unresolved:
                    target_pid = resolved_targets[0]
                    label = _clean_term(region.text, allow_lowercase=True)
                    if (not label and _is_navigation_label(display)) or (
                        target_pid in index_pids and target_pid not in direct_entry_pids
                    ):
                        if target_pid not in direct_entry_pids:
                            continue
                    occ = occ_by_slot.get((idx_pid, slot))
                    inv = inv_by_slot.get((idx_pid, slot))
                    location = (
                        _occurrence_location(occ, "index_link")
                        if occ is not None
                        else _inventory_location(inv, "index_link")
                        if inv is not None
                        else {
                            "occurrence_id": "",
                            "source_locator": {},
                            "passage_id": idx_pid,
                            "passage_name": idx_name,
                            "role": "index_link",
                        }
                    )
                    add_target(
                        target_pid,
                        _IndexLink(
                            index_passage_id=idx_pid,
                            index_passage_name=idx_name,
                            target_passage_id=target_pid,
                            label=label,
                            location=location,
                            evidence=_excerpt(idx_name, region.text),
                        ),
                    )
                elif not _is_navigation_label(display):
                    unresolved_targets.append({
                        "passage_id": idx_pid,
                        "passage_name": idx_name,
                        "slot": slot,
                        "label": display,
                        "reason": "unlocatable_target",
                    })
                continue

            if region.kind == "dynamic" and not region.destination:
                raw_fragment = idx_passage.raw[region.start:region.end].lstrip()
                if raw_fragment.startswith(("[[", "<<link")):
                    unresolved_targets.append({
                        "passage_id": idx_pid,
                        "passage_name": idx_name,
                        "slot": slot,
                        "label": _display_text(raw_fragment)[:80],
                        "reason": "unlocatable_target",
                    })

    for passage in selected_entries:
        add_target(passage.attributes["pid"])

    candidates: list[dict[str, Any]] = []
    entry_summaries: list[dict[str, str]] = []
    skipped_entries: list[dict[str, str]] = []

    for entry_pid in target_order:
        entry_passage = by_pid[entry_pid]
        entry_name = entry_passage.attributes["name"]
        entry_id = f"{_ENTRY_ID_PREFIX}{entry_pid}"
        body_occurrences = body_by_passage.get(entry_pid, [])
        if not body_occurrences:
            skipped_entries.append({
                "passage_id": entry_pid,
                "passage_name": entry_name,
                "reason": "no_reviewed_body",
            })
            continue

        entry_links = links_by_target.get(entry_pid, [])
        headword, headword_location, headword_occ = _extract_headword(
            entry_passage, body_occurrences, entry_links,
        )
        if not headword or headword_location is None:
            skipped_entries.append({
                "passage_id": entry_pid,
                "passage_name": entry_name,
                "reason": "no_locatable_headword",
            })
            continue

        terms: dict[str, _EntryTerm] = {}
        headword_key = _term_key(headword)
        headword_term = _EntryTerm(source=headword, term_role="headword")
        headword_term.add_location(headword_location)
        if headword_occ is not None:
            headword_term.add_evidence(_excerpt(entry_name, headword_occ.unit.text))
        terms[headword_key] = headword_term

        anchors: set[str] = {headword_key}
        index_labels: list[str] = []
        index_meta: list[dict[str, str]] = []
        seen_index_meta: set[tuple[str, str]] = set()

        for link in entry_links:
            meta_key = (link.index_passage_id, link.index_passage_name)
            if meta_key not in seen_index_meta:
                seen_index_meta.add(meta_key)
                index_meta.append({
                    "passage_id": link.index_passage_id,
                    "passage_name": link.index_passage_name,
                })
            if not link.label:
                continue
            if link.label not in index_labels:
                index_labels.append(link.label)
            label_key = _term_key(link.label)
            anchors.add(label_key)
            if label_key == headword_key:
                headword_term.add_location(link.location)
                headword_term.add_evidence(link.evidence)
                continue
            label_term = terms.setdefault(label_key, _EntryTerm(source=link.label, term_role="index_label"))
            label_term.add_location(link.location)
            label_term.add_evidence(link.evidence)
            label_term.add_relation(
                related_term=headword,
                relation="index_label_of",
                source_kind="index_link",
                entry_id=entry_id,
                evidence=link.evidence,
                source_location=link.location,
            )
            headword_term.add_relation(
                related_term=link.label,
                relation="entry_headword_of",
                source_kind="index_link",
                entry_id=entry_id,
                evidence=link.evidence,
                source_location=link.location,
            )

        # Keep one concise definition line from this entry so homonymous entries
        # always expose distinguishing context during review.
        context_excerpt = ""
        for occ in body_occurrences:
            if occ is headword_occ:
                continue
            cleaned_line = _display_text(occ.unit.text)
            if cleaned_line and not _is_field_line(cleaned_line):
                context_excerpt = _excerpt(entry_name, occ.unit.text)
                break

        # Extract explicit aliases strictly from this entry's reviewed body.
        for occ in body_occurrences:
            text = _display_text(occ.unit.text)
            if not text:
                continue
            claims = _extract_inline_alias_claims(text, headword, anchors)
            if not claims:
                continue
            ev_location = _occurrence_location(occ, "alias_evidence")
            ev_text = _excerpt(entry_name, occ.unit.text)
            for term_a, term_b, relation in claims:
                key_a, key_b = _term_key(term_a), _term_key(term_b)
                anchors.add(key_a)
                anchors.add(key_b)
                entry_a = terms.setdefault(key_a, _EntryTerm(source=term_a, term_role="alias"))
                entry_b = terms.setdefault(key_b, _EntryTerm(source=term_b, term_role="alias"))
                entry_a.add_location(ev_location)
                entry_a.add_evidence(ev_text)
                entry_a.add_relation(
                    related_term=entry_b.source,
                    relation=relation,
                    source_kind="entry_definition",
                    entry_id=entry_id,
                    evidence=ev_text,
                    source_location=ev_location,
                )
                entry_b.add_location(ev_location)
                entry_b.add_evidence(ev_text)
                entry_b.add_relation(
                    related_term=entry_a.source,
                    relation=_inverse_relation(relation),
                    source_kind="entry_definition",
                    entry_id=entry_id,
                    evidence=ev_text,
                    source_location=ev_location,
                )

        entry_scope = {
            "entry_id": entry_id,
            "passage_id": entry_pid,
            "passage_name": entry_name,
            "headword": headword,
            "index_passages": index_meta,
            "index_labels": index_labels,
        }
        entry_summaries.append({
            "entry_id": entry_id,
            "passage_id": entry_pid,
            "passage_name": entry_name,
            "headword": headword,
        })

        for term in terms.values():
            if context_excerpt:
                term.add_evidence(context_excerpt)
            source_item_ids = list(dict.fromkeys(
                str(loc["occurrence_id"]) for loc in term.locations if loc.get("occurrence_id")
            ))
            passage_ids = {str(loc["passage_id"]) for loc in term.locations if loc.get("passage_id")}
            candidates.append({
                "source": term.source,
                "suggested_target": "",
                "decision": "pending",
                "category": "other",
                "confidence": 0.0,
                "occurrences": max(1, len(term.locations)),
                "passage_count": max(1, len(passage_ids)),
                "evidence": " / ".join(term.evidence_items),
                "evidence_items": list(term.evidence_items),
                "source_locations": list(term.locations),
                "source_files": [doc.file_rel_path],
                "source_item_ids": source_item_ids,
                "candidate_origin": "sugarcube_codex",
                "term_role": term.term_role,
                "entry_id": entry_id,
                "entry_scope": entry_scope,
                "alias_relations": list(term.alias_relations),
            })

    return CodexExportResult(
        candidates=tuple(candidates),
        index_passages=tuple(
            {"passage_id": p.attributes["pid"], "passage_name": p.attributes["name"]}
            for p in selected_indexes
        ),
        entry_passages=tuple(entry_summaries),
        unresolved_targets=tuple(unresolved_targets),
        skipped_entries=tuple(skipped_entries),
    )
