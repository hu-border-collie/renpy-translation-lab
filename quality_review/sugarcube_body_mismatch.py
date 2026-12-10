"""Report exact, source-located SugarCube body translation matches for review."""

from collections import defaultdict
from dataclasses import asdict
from difflib import SequenceMatcher
from typing import Iterable

from engine_adapters.contracts import ProjectDiscovery, ValidatedTranslation
from engine_adapters.sugarcube import confirmed_wiki_spans
from engine_adapters.sugarcube_markup import BranchArm, quality_placeholder_spans, read_story, scan_passage
from quality_review import translation_quality as quality


_MIN_TRANSLATED_LETTERS = 24
_MIN_SOURCE_CHARACTERS = 16
_MAX_SOURCE_SIMILARITY = 0.78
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
    """Find two-site warnings backed by identical long effective translations.

    Cross-page matches require a second adjacent pair in the same source
    order. A same-page match requires mutually exclusive source arms. The
    later location anchors the report, with no inference about which is right.
    """
    pairs = _matching_pairs(rows)
    cross_page = {(_position(left), _position(right)): (left, right) for left, right in pairs
                  if _position(left)[0] != _position(right)[0]}
    evidence_pairs: list[tuple[_Pair, _Pair | None]] = []
    for ((left_pid, left_slot), (right_pid, right_slot)), pair in cross_page.items():
        supporting = cross_page.get(((left_pid, left_slot - 1), (right_pid, right_slot - 1))) or cross_page.get(
            ((left_pid, left_slot + 1), (right_pid, right_slot + 1)),
        )
        if supporting:
            evidence_pairs.append((pair, supporting))
    evidence_pairs.extend(((left, right), None) for left, right in pairs
                          if _position(left)[0] == _position(right)[0])
    if not evidence_pairs:
        return []

    paths = _branch_paths(project, {_position(row) for pair, _ in evidence_pairs for row in pair})
    findings = []
    for (matched, target), supporting in evidence_pairs:
        matched_path, target_path = (paths.get(_position(row), ()) for row in (matched, target))
        if supporting is None and not _exclusive(matched_path, target_path):
            continue
        evidence = {
            'signal': 'adjacent_cross_passage' if supporting else 'exclusive_branch',
            'target': _site(target, target_path),
            'matched': {**_site(matched, matched_path), 'source': matched.occurrence.unit.text},
        }
        if supporting:
            earlier, later = supporting
            evidence['adjacent_match'] = {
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
