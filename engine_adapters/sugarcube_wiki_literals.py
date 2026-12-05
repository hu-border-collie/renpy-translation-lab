"""Source-bound confirmations for ambiguous explicit SugarCube Wiki labels."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

from .contracts import CandidateInventory, ProjectDiscovery
from .sugarcube_markup import Passage, Region, Story, WIKI_AMBIGUOUS_LABEL, scan_passage


_SCHEMA_VERSION = 1
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, order=True)
class WikiLiteralLocation:
    """Identify an exact label in the UTF-8-decoded HTML and bind its entire link."""

    passage_id: str
    start: int
    end: int
    raw_label: str
    link_sha256: str

    @classmethod
    def from_region(cls, passage: Passage, region: Region) -> WikiLiteralLocation:
        """Build the identity of a label eligible for project review."""
        assert region.wiki_link_span is not None
        left, right = region.wiki_link_span
        return cls(
            passage.attributes["pid"], passage.offset + region.start, passage.offset + region.end,
            passage.raw[region.start:region.end], sha256(passage.raw[left:right].encode("utf-8")).hexdigest(),
        )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def load_wiki_literal_locations(path: Path, source_sha256: str) -> frozenset[WikiLiteralLocation]:
    """Load a strict, source-bound manifest and reject duplicate or conflicting locations."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object)
    except (OSError, ValueError) as exc:
        raise ValueError(f"sugarcube.wiki_literals.invalid_manifest: {path}: {exc}") from exc
    if (
        not isinstance(payload, dict) or payload.keys() != {"schema_version", "source_sha256", "locations"}
        or type(payload["schema_version"]) is not int or payload["schema_version"] != _SCHEMA_VERSION
        or not isinstance(payload["locations"], list)
    ):
        raise ValueError("sugarcube.wiki_literals.invalid_manifest")
    if payload["source_sha256"] != source_sha256:
        raise ValueError("sugarcube.wiki_literals.source_sha256_mismatch")
    locations = set()
    seen = set()
    for index, row in enumerate(payload["locations"], start=1):
        if (
            not isinstance(row, dict) or row.keys() != WikiLiteralLocation.__dataclass_fields__.keys()
            or any(not isinstance(row[key], str) or not row[key] for key in ("passage_id", "raw_label", "link_sha256"))
            or type(row["start"]) is not int or type(row["end"]) is not int
            or not 0 <= row["start"] < row["end"] or not _SHA256.fullmatch(row["link_sha256"])
        ):
            raise ValueError(f"sugarcube.wiki_literals.invalid_location: {index}")
        location = WikiLiteralLocation(**row)
        span = (location.start, location.end)
        if span in seen:
            raise ValueError(f"sugarcube.wiki_literals.duplicate_or_conflicting_location: {index}")
        seen.add(span)
        locations.add(location)
    return frozenset(locations)


def validate_wiki_literal_locations(
    locations: frozenset[WikiLiteralLocation], story: Story,
) -> None:
    """Require every claimed location to match a currently eligible scanned region."""
    if not locations:
        return
    names = {passage.attributes["name"] for passage in story.passages}
    reviewed_passages = {location.passage_id for location in locations}
    eligible = {
        WikiLiteralLocation.from_region(passage, region)
        for passage in story.passages if passage.attributes["pid"] in reviewed_passages
        for region in scan_passage(passage, names).regions if region.wiki_link_span is not None
    }
    if unmatched := locations - eligible:
        first = min(unmatched)
        raise ValueError(f"sugarcube.wiki_literals.ineligible_location: passage {first.passage_id}, {first.start}:{first.end}")


def build_wiki_literal_review(
    project: ProjectDiscovery, inventory: CandidateInventory,
) -> dict[str, Any]:
    """Group pending links by display text and provide a copyable manifest skeleton."""
    confirmed = []
    groups: dict[str, list[dict[str, Any]]] = {}
    for candidate in inventory.candidates:
        evidence = candidate.evidence
        if "wiki_literal_location" not in evidence:
            continue
        location = evidence["wiki_literal_location"]
        if WIKI_AMBIGUOUS_LABEL not in candidate.reason_codes:
            confirmed.append(location)
            continue
        locator = candidate.locator.locator
        groups.setdefault(evidence["display_text"], []).append({
            "location": location,
            "passage_name": locator["passage_name"],
            "line": locator["line"] + 1,
            "destination": evidence["destination"],
            "nearby_raw_html": evidence["nearby_raw_html"],
        })
    return {
        "project_snapshot_fingerprint": project.project_snapshot_fingerprint,
        "confirmation_template": {
            "schema_version": _SCHEMA_VERSION,
            "source_sha256": project.source_documents[0].sha256,
            "locations": confirmed,
        },
        "pending_count": sum(map(len, groups.values())),
        "pending_by_display_text": [
            {"display_text": label, "locations": groups[label]} for label in sorted(groups, key=lambda s: (s.casefold(), s))
        ],
    }
