"""Read-only SugarCube request previews derived from approved source positions."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from functools import cache
from itertools import groupby
import re
from typing import Sequence

from .contracts import CandidateInventory, ProjectDiscovery
from .coverage import digest_json, stable_json_dumps
from .sugarcube import SugarCubeAdapter
from .sugarcube_markup import BranchArm, MarkupEvent, placeholders, read_story, scan_passage


_SCHEMA_VERSION = 1
_QUOTED = re.compile(r"""(['"])([^'"\\\r\n]+)\1""")
_ASSIGN = re.compile(
    r"""(\$[A-Za-z][A-Za-z0-9_]*)\s*(?:to\s+|=(?!=)\s*)"""
    r"""('([^'\\\r\n]*)'|"([^"\\\r\n]*)"|[+-]?\d+(?:\.\d+)?|true|false)"""
)
_ACTION_LABELS = {"macro_label", "wiki_label", "wiki_bare"}


@dataclass(frozen=True)
class SugarCubeRequestBudget:
    """Deterministic offline limits, measured in Python characters."""

    max_items: int = 60
    max_target_chars: int = 18_000
    max_context_chars: int = 6_000

    def __post_init__(self) -> None:
        for value, minimum in (
            (self.max_items, 1),
            (self.max_target_chars, 1),
            (self.max_context_chars, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError("sugarcube.preview.invalid_budget")


@dataclass(frozen=True)
class RequestText:
    occurrence_id: str
    passage_id: str
    offset: int
    text: str
    kind: str
    branches: tuple[BranchArm, ...]
    action: int | None
    selector: str
    destination: str
    placeholders: tuple[str, ...]
    trigger: int | None


@dataclass(frozen=True)
class RequestReference:
    kind: str
    passage_id: str
    source_passage_id: str
    offset: int
    branches: tuple[BranchArm, ...]
    action: int | None = None
    selector: str = ""
    trigger_id: str = ""
    assignments: tuple[tuple[str, str], ...] = ()
    texts: tuple[RequestText, ...] = ()


@dataclass(frozen=True)
class SugarCubeRequestPreview:
    request_id: str
    passage_id: str
    scene: tuple[int, int] | None
    expected_ids: tuple[str, ...]
    texts: tuple[RequestText, ...]
    references: tuple[RequestReference, ...]
    context_omitted: int
    retry_of: str = ""

    def to_dict(self) -> dict:
        """Label the exact return set and expose all other text as read-only."""
        expected = set(self.expected_ids)
        payload = asdict(self)
        for row in payload["texts"]:
            row["role"] = "target" if row["occurrence_id"] in expected else "context"
        for reference in payload["references"]:
            for row in reference["texts"]:
                row["role"] = "context"
        return payload


@dataclass(frozen=True)
class SugarCubePlanPreview:
    source_fingerprint: str
    requests: tuple[SugarCubeRequestPreview, ...]
    deferred: tuple[str, ...]
    diagnostics: tuple[tuple[str, str, int], ...]
    budget: SugarCubeRequestBudget

    def to_dict(self) -> dict:
        """Serialize the bounded offline preview for fixture comparison."""
        return {
            "schema_version": _SCHEMA_VERSION,
            "source_fingerprint": self.source_fingerprint,
            "budget": asdict(self.budget),
            "requests": [request.to_dict() for request in self.requests],
            "deferred": [{"id": item, "reason": "target_exceeds_budget"} for item in self.deferred],
            "diagnostics": [
                {"reason": reason, "passage_id": passage_id, "offset": offset}
                for reason, passage_id, offset in self.diagnostics
            ],
        }


def retry_sugarcube_request(
    request: SugarCubeRequestPreview, failed_ids: Sequence[str]
) -> SugarCubeRequestPreview:
    """Derive a retry from the original preview, preserving its frozen context."""
    failed = set(failed_ids)
    if not failed or len(failed) != len(failed_ids) or not failed.issubset(request.expected_ids):
        raise ValueError("sugarcube.preview.invalid_retry_scope")
    expected = tuple(item for item in request.expected_ids if item in failed)
    return replace(
        request,
        request_id="sugarcube-retry:" + digest_json([request.request_id, expected]),
        expected_ids=expected,
        retry_of=request.request_id,
    )


def _literal_target(event: MarkupEvent, names: dict[str, str]) -> str:
    match = _QUOTED.fullmatch(event.argument)
    return names.get(match[2], "") if match else ""


def _scene_boundaries(
    rows: Sequence[RequestText], events: Sequence[MarkupEvent], names: dict[str, str]
) -> set[int]:
    # Distinct static destinations are evidence of different scenes. Text-only
    # differences and actions that lead to the same places keep their group.
    signals: dict[int, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row in rows:
        if row.destination and not row.selector:
            for arm in row.branches:
                signals[arm.group][arm.arm].add(names[row.destination])
    for event in events:
        if event.action is not None or event.kind not in {"goto", "include"}:
            continue
        if target := _literal_target(event, names):
            for arm in event.branches:
                signals[arm.group][arm.arm].add(target)
    boundaries = set()
    for group, arms in signals.items():
        destinations = tuple(arms.values())
        if any(
            left - right and right - left
            for i, left in enumerate(destinations)
            for right in destinations[i + 1 :]
        ):
            boundaries.add(group)
    return boundaries


def _scene(branches: Sequence[BranchArm], boundaries: set[int]) -> tuple[int, int] | None:
    return next(((arm.group, arm.arm) for arm in branches if arm.group in boundaries), None)


def _chunk_targets(
    rows: Sequence[RequestText], bounds: SugarCubeRequestBudget
) -> tuple[list[tuple[RequestText, ...]], list[str]]:
    chunks, deferred = [], []
    current: list[RequestText] = []
    size = 0
    blocks = groupby(
        rows,
        key=lambda row: ("action", row.action)
        if row.action is not None
        else ("branch", row.branches)
        if row.branches
        else ("text", row.offset),
    )
    for _, grouped in blocks:
        group = []
        for row in grouped:
            if len(row.text) > bounds.max_target_chars:
                deferred.append(row.occurrence_id)
            else:
                group.append(row)
        group_size = sum(len(row.text) for row in group)
        if current and (
            len(current) + len(group) > bounds.max_items
            or size + group_size > bounds.max_target_chars
        ):
            chunks.append(tuple(current))
            current, size = [], 0
        for row in group:
            if current and (
                len(current) == bounds.max_items or size + len(row.text) > bounds.max_target_chars
            ):
                chunks.append(tuple(current))
                current, size = [], 0
            current.append(row)
            size += len(row.text)
    if current:
        chunks.append(tuple(current))
    return chunks, deferred


def _bounded_context(
    entries: Sequence[RequestText | RequestReference], max_chars: int
) -> tuple[tuple[RequestText, ...], tuple[RequestReference, ...], int]:
    accepted_local, accepted_references = [], []
    used = omitted = 0
    for entry in entries:
        payload = asdict(entry)
        for text in payload["texts"] if isinstance(entry, RequestReference) else [payload]:
            text["role"] = "context"
        cost = len(stable_json_dumps(payload)) + 1
        if used + cost > max_chars:
            omitted += 1
            continue
        used += cost
        if isinstance(entry, RequestText):
            accepted_local.append(entry)
        else:
            accepted_references.append(entry)
    return tuple(accepted_local), tuple(accepted_references), omitted


def _literal_assignments(
    priors: Sequence[MarkupEvent], include: MarkupEvent
) -> tuple[tuple[str, str], ...]:
    assignments: dict[str, str] = {}
    active = {arm.group: arm.arm for arm in include.branches}
    for prior in priors:
        if any(arm.group in active and active[arm.group] != arm.arm for arm in prior.branches):
            continue
        assignment = _ASSIGN.fullmatch(prior.argument) if prior.kind == "set" else None
        if not assignment:
            assignments.clear()
        elif include.branches[: len(prior.branches)] == prior.branches:
            assignments[assignment[1]] = assignment[2]
        else:
            assignments.pop(assignment[1], None)
    return tuple(assignments.items())


def _include_references(
    events_by_passage: dict[str, tuple[MarkupEvent, ...]],
    rows_by_passage: dict[str, list[RequestText]],
    names: dict[str, str],
) -> tuple[
    dict[str, list[RequestReference]], dict[str, list[RequestReference]], list[tuple[str, str, int]]
]:
    outgoing: dict[str, list[RequestReference]] = defaultdict(list)
    incoming: dict[str, list[RequestReference]] = defaultdict(list)
    diagnostics = []
    graph = {
        pid: {_literal_target(event, names) for event in events if event.kind == "include"} - {""}
        for pid, events in events_by_passage.items()
    }

    @cache
    def reaches(start: str, end: str) -> bool:
        visited, pending = set(), [start]
        while pending:
            current = pending.pop()
            if current == end:
                return True
            if current not in visited:
                visited.add(current)
                pending.extend(graph.get(current, ()))
        return False

    for pid, events in events_by_passage.items():
        labels: dict[int, RequestText] = {}
        for row in rows_by_passage.get(pid, ()):
            if row.trigger is not None and row.kind in _ACTION_LABELS:
                labels.setdefault(row.trigger, row)
        writes: dict[int, list[MarkupEvent]] = defaultdict(list)
        for event in events:
            if event.kind == "include":
                target = _literal_target(event, names)
                if not target or reaches(target, pid):
                    diagnostics.append(
                        ("dynamic_include" if not target else "include_cycle", pid, event.offset)
                    )
                else:
                    trigger = event.trigger
                    label = labels.get(trigger) if trigger is not None else None
                    assignments = (
                        _literal_assignments(writes[trigger], event) if trigger is not None else ()
                    )
                    reference = RequestReference(
                        "include",
                        target,
                        pid,
                        event.offset,
                        event.branches,
                        event.action,
                        event.selector,
                        label.occurrence_id if label else "",
                        assignments,
                        tuple(rows_by_passage.get(target, ())[:3]),
                    )
                    outgoing[pid].append(reference)
                    incoming[target].append(
                        replace(
                            reference,
                            kind="caller",
                            passage_id=pid,
                            texts=(label,) if label else (),
                        )
                    )
                    if graph.get(target):
                        diagnostics.append(("nested_include_not_expanded", pid, event.offset))
            if event.trigger is not None:
                writes[event.trigger].append(event)
    return outgoing, incoming, diagnostics


def build_sugarcube_request_preview(
    adapter: SugarCubeAdapter,
    project: ProjectDiscovery,
    inventory: CandidateInventory,
    approved_ids: Sequence[str],
    *,
    budget: SugarCubeRequestBudget = SugarCubeRequestBudget(),
) -> SugarCubePlanPreview:
    """Group approved targets by statically evidenced scenes without evaluating TwineScript."""
    approved = {
        row.occurrence_id for row in adapter.extract_occurrences(project, inventory, approved_ids)
    }
    story = read_story(project.source_documents[0].text())
    names = {passage.attributes["name"]: passage.attributes["pid"] for passage in story.passages}
    passage_names = set(names)
    candidates = {
        (c.locator.locator["passage_id"], c.locator.locator["slot"]): c
        for c in inventory.candidates
        if c.classification == "translatable"
    }
    rows_by_passage: dict[str, list[RequestText]] = defaultdict(list)
    events_by_passage = {}
    diagnostics = []
    for passage in story.passages:
        pid = passage.attributes["pid"]
        scan = scan_passage(passage, passage_names)
        events_by_passage[pid] = scan.events
        for slot, region in enumerate(scan.regions):
            if region.detail and region.kind == "unsupported":
                diagnostics.append((region.detail, pid, region.start))
            if not region.translatable:
                continue
            candidate = candidates[(pid, slot)]
            rows_by_passage[pid].append(
                RequestText(
                    candidate.candidate_id,
                    pid,
                    region.start,
                    region.text,
                    region.kind,
                    region.branches,
                    region.action,
                    region.selector,
                    region.destination,
                    placeholders(region.text) if region.kind == "body" else (),
                    region.trigger,
                )
            )
    outgoing, incoming, include_diagnostics = _include_references(
        events_by_passage, rows_by_passage, names
    )
    requests, deferred = [], []
    for pid, rows in rows_by_passage.items():
        boundaries = _scene_boundaries(rows, events_by_passage[pid], names)
        scenes: dict[tuple[int, int] | None, list[RequestText]] = defaultdict(list)
        for row in rows:
            scenes[_scene(row.branches, boundaries)].append(row)
        for scene, scene_rows in scenes.items():
            chunks, oversized = _chunk_targets(
                [row for row in scene_rows if row.occurrence_id in approved],
                budget,
            )
            deferred.extend(oversized)
            for chunk in chunks:
                target_ids = tuple(row.occurrence_id for row in chunk)
                target_set = set(target_ids)
                actions = {row.action for row in chunk if row.action is not None}
                siblings = [row for row in scene_rows if row.occurrence_id not in target_set]
                other_local = sorted(
                    siblings, key=lambda row: (row.action not in actions, row.offset)
                )
                if scene is not None:
                    other_local.extend(scenes.get(None, ()))
                references = [
                    ref
                    for ref in outgoing[pid]
                    if _scene(ref.branches, boundaries) in (None, scene)
                    and (ref.action is None or ref.action in actions)
                ]
                references.extend(incoming[pid])
                for row in chunk:
                    target = names.get(row.destination, "")
                    if target and target != pid:
                        references.append(
                            RequestReference(
                                "destination",
                                target,
                                pid,
                                row.offset,
                                row.branches,
                                row.action,
                                row.selector,
                                row.occurrence_id,
                                texts=tuple(rows_by_passage.get(target, ())[:1]),
                            )
                        )
                trigger_labels = [
                    row
                    for row in other_local
                    if row.kind in _ACTION_LABELS and row.action in actions
                ]
                linked_refs = [
                    ref
                    for ref in references
                    if ref.kind == "caller" or (ref.kind == "include" and ref.action in actions)
                ]
                entries = [
                    *trigger_labels,
                    *linked_refs,
                    *(row for row in other_local if row not in trigger_labels),
                    *(ref for ref in references if ref not in linked_refs),
                ]
                local, kept, omitted = _bounded_context(entries, budget.max_context_chars)
                texts = tuple(sorted((*chunk, *local), key=lambda row: row.offset))
                request = SugarCubeRequestPreview("", pid, scene, target_ids, texts, kept, omitted)
                key = digest_json([_SCHEMA_VERSION, project.source_fingerprint, asdict(request)])
                requests.append(replace(request, request_id="sugarcube-preview:" + key))
    return SugarCubePlanPreview(
        project.source_fingerprint,
        tuple(requests),
        tuple(deferred),
        tuple((*diagnostics, *include_diagnostics)),
        budget,
    )
