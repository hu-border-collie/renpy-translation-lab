"""Report corroborated, source-located SugarCube body translation matches for review."""

from collections import Counter, defaultdict
from dataclasses import asdict
from difflib import SequenceMatcher
from typing import Iterable, Iterator

from engine_adapters.contracts import ProjectDiscovery, ValidatedTranslation
from engine_adapters.sugarcube import confirmed_wiki_spans
from engine_adapters.sugarcube_markup import BranchArm, quality_placeholder_spans, read_story, scan_passage
from quality_review import translation_quality as quality


_MIN_TRANSLATED_LETTERS = 24
_MIN_SOURCE_CHARACTERS = 16
_MAX_SOURCE_SIMILARITY = 0.78

# A near match needs less similar originals and a stronger neighbouring pair.
_NEAR_SOURCE_LIMIT = 0.55
_MIN_SIMILARITY = 0.65
_STRONG_SIMILARITY = 0.80
_NEAR_GAP = 4
_MAX_GAP = 32

# Bound the sliding index and the expensive sequence comparisons independently.
_WINDOW = 128
_MAX_LENGTH = 1024
_FRAGMENT_SIZE = 5
_MIN_SHARED = 6
_MAX_CANDIDATES = 8

_Pair = tuple[ValidatedTranslation, ValidatedTranslation]
_Position = tuple[str, int]


def _position(row: ValidatedTranslation) -> _Position:
    locator = row.occurrence.locator.locator
    return (locator['passage_id'], locator['slot'])


def _visible_key(text: str) -> str:
    visible = quality.visible_text_without_placeholders(
        {'text': text, 'text_placeholder_spans': quality_placeholder_spans(text)}, 'text',
    )
    return ''.join(char for char in visible.casefold() if char.isalnum())


def _matching_pairs(rows: Iterable[ValidatedTranslation]) -> list[_Pair]:
    by_translation: dict[str, list[ValidatedTranslation]] = defaultdict(list)
    for row in rows:
        translation = row.translated_text
        if (row.occurrence.locator.locator['kind'] == 'body' and len(translation) >= _MIN_TRANSLATED_LETTERS
                and translation != row.occurrence.unit.text):
            by_translation[translation].append(row)

    pairs = []
    for translation, matches in by_translation.items():
        if len(matches) != 2 or sum(char.isalpha() for char in _visible_key(translation)) < _MIN_TRANSLATED_LETTERS:
            continue
        left, right = sorted(matches, key=lambda row: row.occurrence.locator.locator['start'])
        source_left, source_right = (_visible_key(row.occurrence.unit.text) for row in (left, right))
        if min(len(source_left), len(source_right)) < _MIN_SOURCE_CHARACTERS:
            continue
        if SequenceMatcher(None, source_left, source_right, autojunk=False).ratio() <= _MAX_SOURCE_SIMILARITY:
            pairs.append((left, right))
    return pairs


def _fragment_matches(texts: list[str]) -> Iterator[tuple[int, int]]:
    """Yield nearby rows sharing several distinct, uncommon visible fragments."""
    postings: dict[str, set[int]] = defaultdict(set)
    indexed: dict[int, set[str]] = {}
    for j, text in enumerate(texts):
        expired = j - _WINDOW - 1
        for fragment in indexed.pop(expired, set()):
            entries = postings[fragment]
            entries.remove(expired)
            if not entries:
                del postings[fragment]
        if sum(c.isalpha() for c in text) < _MIN_TRANSLATED_LETTERS:
            continue
        fragments = {text[i:i + _FRAGMENT_SIZE] for i in range(len(text) - _FRAGMENT_SIZE + 1)}
        indexed[j] = fragments
        shared: Counter[int] = Counter()
        for fragment in fragments:
            entries = postings[fragment]
            if len(entries) <= _MAX_CANDIDATES:
                shared.update(entries)
            entries.add(j)
        # Skip dense template runs instead of comparing every variant pair.
        neighbours = [i for i, overlap in shared.items() if overlap >= _MIN_SHARED]
        if len(neighbours) <= _MAX_CANDIDATES:
            for i in sorted(neighbours):
                yield i, j


def _near_candidates(rows: list[ValidatedTranslation]) -> dict[tuple[int, int], float]:
    """Compare nearby visible translations whose source texts differ.

    Exact pairs participate as witnesses. A repeated template or a row with
    several plausible counterparts is not reliable enough for fuzzy matching.
    """
    texts = [
        _visible_key(row.translated_text)
        if (row.occurrence.locator.locator['kind'] == 'body' and row.translated_text != row.occurrence.unit.text
            and _MIN_TRANSLATED_LETTERS <= len(row.translated_text) <= _MAX_LENGTH)
        else ''
        for row in rows
    ]
    counts = Counter(texts)
    candidates: dict[tuple[int, int], float] = {}
    uses: Counter[int] = Counter()
    for i, j in _fragment_matches(texts):
        if _position(rows[i])[0] == _position(rows[j])[0]:
            continue
        expected_count = 2 if texts[i] == texts[j] else 1
        if counts[texts[i]] != expected_count or counts[texts[j]] != expected_count:
            continue
        matcher = SequenceMatcher(None, texts[i], texts[j], autojunk=False)
        if matcher.quick_ratio() < _MIN_SIMILARITY:
            continue
        score = matcher.ratio()
        if score < _MIN_SIMILARITY:
            continue
        left, right = (rows[k].occurrence.unit.text for k in (i, j))
        if max(len(left), len(right)) > _MAX_LENGTH:
            continue
        a, b = _visible_key(left), _visible_key(right)
        if min(len(a), len(b)) < _MIN_SOURCE_CHARACTERS:
            continue
        if SequenceMatcher(None, a, b, autojunk=False).ratio() > _NEAR_SOURCE_LIMIT:
            continue
        candidates[i, j] = score
        uses[i] += 1
        uses[j] += 1
    return {pair: score for pair, score in candidates.items() if all(uses[i] == 1 for i in pair)}


def _supports(rows: list[ValidatedTranslation], i: int, j: int, a: int, b: int) -> bool:
    """Check two ordered, non-overlapping runs, possibly straddling a page break."""
    if i > a:
        i, j, a, b = a, b, i, j
    if not i < a < j < b or _position(rows[a])[0] == _position(rows[j])[0]:
        return False
    if (rows[i].translated_text == rows[j].translated_text
            and rows[a].translated_text == rows[b].translated_text):
        return False  # Exact-only matches retain the original adjacency rule.
    # Within the same two passages allow an intervening block on one side,
    # e.g. options. Across a passage boundary both gaps must stay short.
    near, far = sorted((a - i, b - j))
    return near <= _NEAR_GAP and (far <= _NEAR_GAP or (
        far <= _MAX_GAP and _position(rows[i])[0] == _position(rows[a])[0]
        and _position(rows[j])[0] == _position(rows[b])[0]
    ))


def _supported_matches(rows: list[ValidatedTranslation]) -> Iterable[tuple[_Pair, _Pair, float]]:
    """Require independent matches with at least one strong pair."""
    candidates = _near_candidates(rows)
    by_first = {i: j for i, j in candidates}
    for (i, j), score in candidates.items():
        for a in range(max(0, i - _MAX_GAP), i + _MAX_GAP + 1):
            b = by_first.get(a)
            if b is None or max(score, candidates[a, b]) < _STRONG_SIMILARITY:
                continue
            if _supports(rows, i, j, a, b):
                yield (rows[i], rows[j]), (rows[a], rows[b]), score
                break


def _branch_paths(project: ProjectDiscovery, positions: set[_Position]) -> dict[_Position, tuple[BranchArm, ...]]:
    pids = {passage for passage, _ in positions}
    story = read_story(project.source_documents[0].text())
    names = {passage.attributes['name'] for passage in story.passages}
    wiki_spans = confirmed_wiki_spans(project)
    paths = {}
    for passage in story.passages:
        pid = passage.attributes['pid']
        if pid in pids:
            scan = scan_passage(passage, names, confirmed_wiki_labels=wiki_spans)
            paths.update({(pid, slot): region.branches for slot, region in enumerate(scan.regions)
                          if (pid, slot) in positions})
    return paths


def _exclusive(left: tuple[BranchArm, ...], right: tuple[BranchArm, ...]) -> bool:
    for a, b in zip(left, right):
        if a.group != b.group:
            break
        if a.arm != b.arm:
            return True
    return False


def _site(row: ValidatedTranslation, path: tuple[BranchArm, ...]) -> dict:
    occurrence = row.occurrence
    locator = occurrence.locator.locator
    return {
        'item_id': occurrence.occurrence_id,
        'passage_id': locator['passage_id'],
        'passage': locator['passage_name'],
        'line': occurrence.unit.line + 1,
        'branch': [asdict(arm) for arm in path],
    }


def find_body_mismatches(project: ProjectDiscovery, rows: Iterable[ValidatedTranslation]) -> list[dict]:
    """Find two-site warnings backed by matching long effective translations.

    Cross-page matches require a second corroborating pair in the same source
    order. A same-page match requires mutually exclusive source arms. The
    later location anchors the report, with no inference about which is right.
    """
    ordered = sorted(rows, key=lambda row: row.occurrence.locator.locator['start'])
    pairs = _matching_pairs(ordered)
    cross_page = {(_position(left), _position(right)): (left, right) for left, right in pairs
                  if _position(left)[0] != _position(right)[0]}
    evidence_pairs: list[tuple[_Pair, _Pair | None, float | None]] = []
    for ((left_pid, left_slot), (right_pid, right_slot)), pair in cross_page.items():
        supporting = cross_page.get(((left_pid, left_slot - 1), (right_pid, right_slot - 1))) or cross_page.get(
            ((left_pid, left_slot + 1), (right_pid, right_slot + 1)),
        )
        if supporting:
            evidence_pairs.append((pair, supporting, None))
    evidence_pairs.extend(((left, right), None, None) for left, right in pairs
                          if _position(left)[0] == _position(right)[0])
    exact = {_position(pair[1]) for pair, _, _ in evidence_pairs}
    evidence_pairs.extend(match for match in _supported_matches(ordered) if _position(match[0][1]) not in exact)
    if not evidence_pairs:
        return []

    paths = _branch_paths(project, {_position(row) for pair, _, _ in evidence_pairs for row in pair})
    findings = []
    for (matched, target), supporting, score in evidence_pairs:
        matched_path, target_path = (paths.get(_position(row), ()) for row in (matched, target))
        if supporting is None and not _exclusive(matched_path, target_path):
            continue
        comparison = {**_site(matched, matched_path), 'source': matched.occurrence.unit.text}
        evidence: dict[str, object] = {
            'signal': 'adjacent_cross_passage' if supporting else 'exclusive_branch',
            'target': _site(target, target_path),
            'matched': comparison,
        }
        if score is not None:
            evidence['signal'] = 'similar_cross_passage'
            evidence['similarity'] = round(score, 3)
            comparison['translation'] = matched.translated_text
        if supporting:
            earlier, later = supporting
            evidence['adjacent_match' if score is None else 'supporting_match'] = {
                'target_id': later.occurrence.occurrence_id,
                'matched_id': earlier.occurrence.occurrence_id,
            }
        unit = target.occurrence.unit
        findings.append(quality.make_sugarcube_body_mismatch_finding({
            'item_id': target.occurrence.occurrence_id,
            'file_rel_path': unit.file_rel_path,
            'line': unit.line,
            'source': unit.text,
            'translation': target.translated_text,
        }, evidence))
    return sorted(findings, key=lambda row: (row['line'], row['item_id']))
