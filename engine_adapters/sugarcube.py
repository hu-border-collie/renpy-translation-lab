"""Offline localization adapter for a single Twine SugarCube HTML export."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from codecs import BOM_UTF8
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from html import escape, unescape
from itertools import accumulate
from pathlib import Path
from typing import Sequence

from quality_review.translation_core import TranslationUnit

from .contracts import (
    ENGINE_ADAPTER_PROTOCOL_VERSION,
    Candidate,
    CandidateInventory,
    CoverageReportDraft,
    EngineCapabilities,
    InventoryPolicy,
    LocalizationMode,
    Occurrence,
    OpaqueLocator,
    ProjectDiscovery,
    ProjectDiscoveryRequest,
    RelocationResult,
    SourceDocument,
    ValidatedTranslation,
    ValidationResult,
    WritebackOperation,
    WritebackPlan,
)
from .coverage import build_coverage_report, digest_json
from .sugarcube_l10n import localize_builtin_ui as localize_runtime_ui
from .sugarcube_markup import (
    FORMAT_VERSION,
    Story,
    WIKI_AMBIGUOUS_LABEL,
    placeholders,
    read_story,
    render_protected_body,
    safe_translation,
    scan_passage,
    structure_signature,
)
from .sugarcube_wiki_literals import (
    WikiLiteralLocation,
    load_wiki_literal_locations,
    validate_wiki_literal_locations,
)
from .writeback import render_writeback_plan, source_snapshot_fingerprint


ENGINE = "sugarcube"
ADAPTER_VERSION = "2"
LOCATOR_SCHEMA_VERSION = 1
_MODE = LocalizationMode.SOURCE_EXTRACTION
_CANDIDATE_ROLES = {
    "body": ("translatable", "include", "static_text"),
    "wiki_label": ("translatable", "include", "static_choice"),
    "wiki_bare": ("translatable", "include", "static_choice"),
    "macro_label": ("translatable", "include", "static_choice"),
    "dynamic": ("unsupported", "unknown", "dynamic_text"),
    "unsupported": ("unsupported", "unknown", "unsupported_markup"),
    "excluded": ("explicitly_excluded", "exclude", "non_narrative_passage"),
    "asset": ("unsupported", "unknown", "story_asset"),
}


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _document(path: Path) -> SourceDocument:
    content = path.read_bytes()
    return SourceDocument(path.name, str(path), len(content), _sha(content), content)


def _same_snapshot(frozen: SourceDocument, live: Sequence[SourceDocument]) -> bool:
    return len(live) == 1 and live[0] == frozen and live[0].content == frozen.content


@dataclass(frozen=True)
class _SugarCubeProject(ProjectDiscovery):
    wiki_literals_path: Path | None = None
    wiki_literals: frozenset[WikiLiteralLocation] = frozenset()

    @cached_property
    def confirmed_wiki_spans(self) -> frozenset[tuple[int, int]]:
        return frozenset((row.start, row.end) for row in self.wiki_literals)


def confirmed_wiki_spans(project: ProjectDiscovery) -> frozenset[tuple[int, int]]:
    """Return the exact source spans validated during SugarCube project discovery."""
    return project.confirmed_wiki_spans if isinstance(project, _SugarCubeProject) else frozenset()


class SugarCubeAdapter:
    """Extract reviewed static text and render a bound HTML preview in memory."""

    protocol_version = ENGINE_ADAPTER_PROTOCOL_VERSION
    engine = ENGINE
    adapter_version = ADAPTER_VERSION
    locator_schema_version = LOCATOR_SCHEMA_VERSION

    def __init__(self, *, wiki_literals_path: Path | None = None) -> None:
        self.wiki_literals_path = wiki_literals_path

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            self.engine,
            self.adapter_version,
            (_MODE,),
            _MODE,
            declarative_writeback=("text_span_replace",),
        )

    def behavior_digest(self) -> str:
        """Identify the extraction rules that a coverage report was built with."""
        return digest_json(
            {
                "engine": self.engine,
                "protocol_version": self.protocol_version,
                "adapter_version": self.adapter_version,
                "format_version": FORMAT_VERSION,
                "inline_body_revision": 3,
                "link_label_revision": 4,
                "opaque_replace_include_revision": 1,
                "noninteractive_replace_revision": 1,
                "switch_branch_revision": 1,
                "wiki_literal_review_revision": 1,
            }
        )

    def discover_project(self, request: ProjectDiscoveryRequest) -> ProjectDiscovery:
        """Read an explicit .html source path supplied as project_root."""
        if request.include_files or request.include_prefixes or request.localization_root:
            raise ValueError("sugarcube.export.single_source_required")
        path = Path(request.project_root).expanduser().resolve(strict=True)
        if path.suffix.lower() != ".html" or not path.is_file():
            raise ValueError("sugarcube.export.html_required")
        document = _document(path)
        story = read_story(document.text())
        locations = (
            load_wiki_literal_locations(self.wiki_literals_path, document.sha256)
            if self.wiki_literals_path is not None else frozenset()
        )
        validate_wiki_literal_locations(locations, story)
        confirmation_identity = (
            {"wiki_literals_sha256": digest_json([asdict(location) for location in sorted(locations)])}
            if locations else {}
        )
        fingerprint = source_snapshot_fingerprint((document,))
        project_fingerprint = digest_json(
            {
                "engine": self.engine,
                "adapter_version": self.adapter_version,
                "source": fingerprint,
                "source_path": document.file_path,
                "ifid": story.attributes["ifid"],
                "target_language": request.target_language,
                **confirmation_identity,
            }
        )
        return _SugarCubeProject(
            self.engine,
            self.adapter_version,
            str(path.parent),
            "",
            request.target_language,
            project_fingerprint,
            fingerprint,
            (document,),
            _MODE,
            {"format_version": FORMAT_VERSION, **confirmation_identity},
            wiki_literals_path=self.wiki_literals_path,
            wiki_literals=locations,
        )

    def _source(self, project: ProjectDiscovery) -> SourceDocument:
        if (
            project.engine != self.engine
            or project.adapter_version != self.adapter_version
            or project.localization_mode != _MODE
            or project.localization_root
            or len(project.source_documents) != 1
            or project.source_fingerprint != source_snapshot_fingerprint(project.source_documents)
        ):
            raise ValueError("sugarcube.project.invalid_snapshot")
        return project.source_documents[0]

    def read_live_documents(self, project: ProjectDiscovery) -> tuple[SourceDocument, ...]:
        """Read the current original so changes after discovery can block rendering."""
        frozen = self._source(project)
        path = Path(frozen.file_path)
        if path.resolve(strict=True) != path or path.parent != Path(project.project_root):
            raise ValueError("sugarcube.project.source_path_changed")
        if isinstance(project, _SugarCubeProject) and project.wiki_literals_path is not None:
            if load_wiki_literal_locations(project.wiki_literals_path, frozen.sha256) != project.wiki_literals:
                raise ValueError("sugarcube.wiki_literals.stale")
        return (_document(path),)

    def _inventory(
        self, project: ProjectDiscovery, doc: SourceDocument, story: Story
    ) -> CandidateInventory:
        line_starts = tuple(accumulate(map(len, doc.lines()), initial=0))
        names = {p.attributes["name"] for p in story.passages}
        candidates = []

        def add(
            owner: str,
            name: str,
            slot: int,
            kind: str,
            start: int,
            end: int,
            text: str = "",
            quote: str = "",
            detail: str = "",
            protected_raw: tuple[str, ...] = (),
            format_wrapper: tuple[str, ...] = (),
            wiki_evidence: dict | None = None,
        ) -> None:
            line = min(bisect_right(line_starts, start) - 1, len(line_starts) - 2)
            classification, scope, reason = _CANDIDATE_ROLES[kind]
            locator = OpaqueLocator(
                self.engine,
                self.locator_schema_version,
                {
                    "file_rel_path": doc.file_rel_path,
                    "passage_id": owner,
                    "passage_name": name,
                    "slot": slot,
                    "kind": kind,
                    "line": line,
                    "start": start,
                    "end": end,
                    "quote": quote,
                    **({"protected_raw": list(protected_raw)} if protected_raw else {}),
                    **({"format_wrapper": list(format_wrapper)} if format_wrapper else {}),
                },
            )
            candidate_id = "sugarcube:" + digest_json([story.attributes["ifid"], owner, slot, kind])
            unit = None
            if classification == "translatable":
                if end > line_starts[line + 1]:
                    raise ValueError("sugarcube.markup.multiline_candidate")
                unit = TranslationUnit(
                    id=candidate_id,
                    text=text,
                    source=text,
                    file_rel_path=doc.file_rel_path,
                    file_path=doc.file_path,
                    line=line,
                    start=start - line_starts[line],
                    end=end - line_starts[line],
                    quote=quote,
                )
            candidates.append(
                Candidate(
                    candidate_id,
                    self.engine,
                    self.adapter_version,
                    project.source_fingerprint,
                    locator,
                    text[:240],
                    kind,
                    classification,
                    (WIKI_AMBIGUOUS_LABEL,) if detail == WIKI_AMBIGUOUS_LABEL and kind == "dynamic"
                    else (f"sugarcube.{reason}",),
                    scope,
                    scope,
                    evidence={**({"detail": detail} if detail else {}), **(wiki_evidence or {})},
                    unit=unit,
                )
            )

        confirmed = confirmed_wiki_spans(project)
        for passage in story.passages:
            pid = passage.attributes["pid"]
            name = passage.attributes["name"]
            regions = scan_passage(passage, names, confirmed_wiki_labels=confirmed).regions
            if not regions:
                add(pid, name, 0, "excluded", passage.offset, passage.offset + len(passage.raw))
            for slot, region in enumerate(regions):
                format_wrapper = ()
                wiki_evidence = None
                start, end = region.start, region.end
                if region.wiki_link_span is not None:
                    left, right = region.wiki_link_span
                    if not region.translatable:
                        start, end = left, right
                    wiki_evidence = {
                        "wiki_literal_location": asdict(WikiLiteralLocation.from_region(passage, region)),
                        "display_text": region.text,
                        "destination": region.destination,
                        "nearby_raw_html": passage.raw[max(0, left - 100):right + 100],
                    }
                if region.standalone_format:
                    before, after = region.standalone_format
                    opening = passage.raw[before:region.start]
                    decoded_opening = unescape(opening)
                    if decoded_opening.startswith("''") or (
                        decoded_opening.startswith("__") and placeholders(region.text)
                    ):
                        format_wrapper = (opening, passage.raw[region.end:after])
                add(
                    pid,
                    name,
                    slot,
                    region.kind,
                    passage.offset + start,
                    passage.offset + end,
                    region.text,
                    region.quote,
                    region.detail,
                    region.protected_raw,
                    format_wrapper,
                    wiki_evidence,
                )
        for asset, offset in story.assets:
            add("", asset, offset, "asset", offset, offset)
        file = {
            **doc.manifest_entry(),
            "candidate_count": len(candidates),
            "passage_count": len(story.passages),
        }
        return CandidateInventory(
            self.engine,
            self.adapter_version,
            project.source_fingerprint,
            project.project_snapshot_fingerprint,
            tuple(candidates),
            (file,),
        )

    def inventory_candidates(
        self, project: ProjectDiscovery, policy: InventoryPolicy
    ) -> CandidateInventory:
        doc = self._source(project)
        return self._inventory(project, doc, read_story(doc.text()))

    def audit_extraction(
        self, project: ProjectDiscovery, inventory: CandidateInventory
    ) -> CoverageReportDraft:
        """Verify the inventory against the frozen export and detect on-disk drift."""
        doc = self._source(project)
        if inventory != self.inventory_candidates(project, InventoryPolicy()):
            raise ValueError("sugarcube.inventory.mismatch")
        try:
            changed = not _same_snapshot(doc, self.read_live_documents(project))
        except (OSError, ValueError):
            changed = True
        return CoverageReportDraft(
            project.source_fingerprint,
            catalog_provenance=project.catalog_provenance,
            catalog_freshness="not_applicable",
            source_changed_during_scan=changed,
        )

    def _occurrences(
        self,
        project: ProjectDiscovery,
        inventory: CandidateInventory,
        approved_ids: Sequence[str],
    ) -> tuple[Occurrence, ...]:
        by_id = inventory.by_id()
        result = []
        if len(set(approved_ids)) != len(approved_ids):
            raise ValueError("sugarcube.inventory.duplicate_approval")
        for candidate_id in approved_ids:
            candidate = by_id.get(candidate_id)
            if (
                candidate is None
                or candidate.unit is None
                or candidate.classification != "translatable"
            ):
                raise ValueError("sugarcube.inventory.unavailable_candidate")
            fingerprint = digest_json(
                {
                    "text": candidate.unit.text,
                    "kind": candidate.structure_kind,
                    "quote": candidate.unit.quote,
                }
            )
            result.append(
                Occurrence(
                    candidate_id,
                    self.engine,
                    project.project_snapshot_fingerprint,
                    fingerprint,
                    candidate_id,
                    candidate.locator,
                    candidate.unit,
                )
            )
        return tuple(result)

    def extract_occurrences(
        self,
        project: ProjectDiscovery,
        inventory: CandidateInventory,
        approved_candidate_ids: Sequence[str],
    ) -> tuple[Occurrence, ...]:
        """Extract only explicitly selected candidates from the canonical inventory."""
        canonical = self.inventory_candidates(project, InventoryPolicy())
        if canonical != inventory:
            raise ValueError("sugarcube.inventory.mismatch")
        return self._occurrences(project, canonical, approved_candidate_ids)

    def relocate_occurrences(
        self,
        project: ProjectDiscovery,
        occurrences: Sequence[Occurrence],
        live_sources: Sequence[SourceDocument],
    ) -> RelocationResult:
        """Recheck exact occurrence identity without moving a span to a changed export."""
        doc = self._source(project)
        if not _same_snapshot(doc, live_sources):
            return RelocationResult(
                (),
                tuple(o.occurrence_id for o in occurrences),
                ({"reason_code": "sugarcube.source.stale"},),
            )
        inventory = self.inventory_candidates(project, InventoryPolicy())
        ids = {c.candidate_id for c in inventory.candidates if c.unit is not None}
        wanted = dict.fromkeys(o.candidate_id for o in occurrences if o.candidate_id in ids)
        canonical = {
            o.occurrence_id: o for o in self._occurrences(project, inventory, tuple(wanted))
        }
        accepted, unresolved = [], []
        seen = set()
        for occurrence in occurrences:
            key = occurrence.occurrence_id
            if key not in seen and canonical.get(key) == occurrence:
                accepted.append(occurrence)
            else:
                unresolved.append(key)
            seen.add(key)
        return RelocationResult(tuple(accepted), tuple(unresolved))

    def validate_translation(
        self, occurrence: Occurrence, translated_text: str
    ) -> ValidationResult:
        """Reject text that may inject syntax or escape its label context."""
        address = occurrence.locator.locator
        if occurrence.engine != self.engine or occurrence.locator.engine != self.engine:
            raise ValueError("sugarcube.validation.engine")
        digest = _sha(translated_text.encode("utf-8", errors="surrogatepass"))
        kind = address["kind"]
        try:
            translated_text.encode("utf-8")
        except UnicodeEncodeError:
            reason = "sugarcube.translation.encoding"
        else:
            expected = placeholders(occurrence.unit.text) if kind == "body" else ()
            reason = (
                ""
                if translated_text == occurrence.unit.text
                or safe_translation(
                    translated_text, kind, expected,
                    tuple(address.get("protected_raw", ())), tuple(address.get("format_wrapper", ())),
                )
                else "sugarcube.translation.syntax"
            )
        return ValidationResult(
            occurrence.occurrence_id,
            self.engine,
            "block" if reason else "pass",
            (reason,) if reason else (),
            (),
            digest_json([occurrence.content_fingerprint, occurrence.locator.to_dict()]),
            digest,
        )

    def _plan_and_preview(
        self,
        project: ProjectDiscovery,
        validated: Sequence[ValidatedTranslation],
        live_sources: Sequence[SourceDocument],
    ) -> tuple[WritebackPlan, bytes]:
        frozen = self._source(project)
        if not _same_snapshot(frozen, live_sources) or not _same_snapshot(
            frozen, self.read_live_documents(project)
        ):
            raise ValueError("sugarcube.source.stale")
        doc = live_sources[0]
        story = read_story(doc.text())
        inventory = self._inventory(project, doc, story)
        draft = CoverageReportDraft(
            project.source_fingerprint,
            catalog_provenance=project.catalog_provenance,
            catalog_freshness="not_applicable",
        )
        report = build_coverage_report(
            project,
            inventory,
            draft,
            adapter_behavior_digest=self.behavior_digest(),
        )
        if report.coverage_status == "block" or project.coverage_digest not in (
            "",
            report.coverage_digest,
        ):
            raise ValueError("sugarcube.coverage.stale")
        canonical = {
            o.occurrence_id: o
            for o in self._occurrences(
                project,
                inventory,
                [item.occurrence.candidate_id for item in validated],
            )
        }
        operations = []
        for item in validated:
            occurrence = item.occurrence
            if canonical.get(occurrence.occurrence_id) != occurrence:
                raise ValueError("sugarcube.occurrence.stale")
            result = self.validate_translation(occurrence, item.translated_text)
            if result != item.validation or result.status != "pass":
                raise ValueError("sugarcube.validation.stale_or_blocked")
            if item.translated_text == occurrence.unit.text:
                continue
            unit = occurrence.unit
            address = occurrence.locator.locator
            raw = doc.text()[address["start"] : address["end"]]
            kind = address["kind"]
            if kind.startswith("wiki_"):
                # Wiki labels can be evaluated as TwineScript. Emit a string
                # literal, even for single-word translations and bare links.
                replacement = escape(json.dumps(item.translated_text, ensure_ascii=False))
                if kind == "wiki_bare":
                    replacement += "|" + raw
            elif kind == "macro_label":
                quote = address["quote"]
                replacement = escape(item.translated_text.replace(quote, "\\" + quote), quote=False)
            elif protected_raw := address.get("protected_raw"):
                replacement = render_protected_body(item.translated_text, protected_raw)
            else:
                replacement = escape(item.translated_text, quote=False)
            operation = WritebackOperation(
                "",
                "text_span_replace",
                occurrence.occurrence_id,
                # Schema 1 renders against the frozen input only. Product
                # export must bind an independent destination before writing.
                "localization_catalog",
                doc.file_rel_path,
                doc.sha256,
                unit.line,
                unit.start,
                unit.end,
                _sha(raw.encode("utf-8")),
                _sha(unit.text.encode("utf-8")),
                replacement,
                digest_json(result.to_dict()),
            )
            payload = operation.to_dict()
            payload.pop("operation_id")
            operations.append(replace(operation, operation_id="op1:" + digest_json(payload)))
        operations.sort(key=lambda op: (op.line, op.start_col))
        plan = WritebackPlan(
            self.engine,
            self.adapter_version,
            project.project_snapshot_fingerprint,
            project.source_fingerprint,
            report.coverage_digest,
            project.coverage_review_digest,
            tuple(operations),
            "",
        )
        payload = plan.to_dict()
        payload.pop("plan_digest")
        plan = replace(plan, plan_digest=digest_json(payload))
        rendered = render_writeback_plan(plan, live_sources)
        if not operations:
            return plan, doc.content
        html = "".join(rendered[doc.file_rel_path])
        after = read_story(html)
        names = {p.attributes["name"] for p in story.passages}
        # The writer serializes Wiki translations as string expressions. Only
        # those exact generated spans may be masked during the structural check.
        source_wiki_labels = set()
        output_wiki_labels = set()
        shift = 0
        for operation in operations:
            address = canonical[operation.occurrence_id].locator.locator
            source_length = address["end"] - address["start"]
            output_length = len(operation.replacement_fragment)
            if address["kind"] in {"wiki_label", "wiki_bare"}:
                source_wiki_labels.add((address["start"], address["end"]))
                start = address["start"] + shift
                label_length = output_length
                if address["kind"] == "wiki_bare":
                    label_length -= source_length + 1  # The original target and the inserted pipe.
                output_wiki_labels.add((start, start + label_length))
            shift += output_length - source_length
        source_label_spans = frozenset(source_wiki_labels)
        output_label_spans = frozenset(output_wiki_labels)
        confirmed = confirmed_wiki_spans(project)
        if (
            story.attributes != after.attributes
            or len(story.passages) != len(after.passages)
            or any(
                old.attributes != new.attributes
                or (
                    old.raw != new.raw
                    and structure_signature(
                        old, names, changed_wiki_labels=source_label_spans, confirmed_wiki_labels=confirmed,
                    ) != structure_signature(
                        new, names, changed_wiki_labels=output_label_spans,
                    )
                )
                for old, new in zip(story.passages, after.passages)
            )
        ):
            raise ValueError("sugarcube.writeback.structure_changed")
        if not _same_snapshot(frozen, self.read_live_documents(project)):
            raise ValueError("sugarcube.source.stale")
        bom = BOM_UTF8 if doc.content.startswith(BOM_UTF8) else b""
        return plan, bom + html.encode("utf-8")

    def build_writeback_plan(
        self,
        project: ProjectDiscovery,
        validated: Sequence[ValidatedTranslation],
        live_sources: Sequence[SourceDocument],
    ) -> WritebackPlan:
        """Return a deterministic, re-parsed plan with no filesystem write authority."""
        plan, _ = self._plan_and_preview(project, validated, live_sources)
        return plan

    def render_html(
        self,
        project: ProjectDiscovery,
        validated: Sequence[ValidatedTranslation],
        live_sources: Sequence[SourceDocument],
        *,
        localize_builtin_ui: bool = False,
    ) -> bytes:
        """Render the verified passage edits and any opted-in stock runtime UI localization."""
        _, preview = self._plan_and_preview(project, validated, live_sources)
        if not localize_builtin_ui or not validated:
            return preview
        bom = BOM_UTF8 if preview.startswith(BOM_UTF8) else b""
        html = preview[len(bom):].decode("utf-8")
        localized = localize_runtime_ui(html, project.target_language)
        return bom + localized.encode("utf-8")
