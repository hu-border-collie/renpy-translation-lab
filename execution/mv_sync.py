"""Read-only MV bridge into the shared plan, durable results and writer.

All event interpretation and translation validation remain in the Adapter.
This module binds live source/target material to product artifacts and verifies
the real independent review record rather than manufacturing an approval.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from engine_adapters.contracts import InventoryPolicy, ProjectDiscoveryRequest, ValidatedTranslation
from engine_adapters.coverage import (build_coverage_report, default_coverage_review_path,
                                     digest_json, load_review_record, validate_review_record)
from engine_adapters.mv_event_reuse import group_events
from engine_adapters.project_config import read_mv_project_config
from engine_adapters.mv_context_evidence import (
    MvContextMetadata,
    apply_enrichment_to_unit,
    bind_context_metadata,
    build_mv_context_enrichment,
    read_context_metadata,
)
from engine_adapters.mv_scope import MvOccurrenceScope, bind_occurrence_scope, read_occurrence_scope
from engine_adapters.rpgmaker_mv import RpgMakerMvAdapter
from engine_adapters.writeback import source_snapshot_fingerprint
from quality_review import translation_core, translation_plan


@dataclass(frozen=True)
class MvSyncSnapshot:
    """One immutable inventory, review binding and two material snapshots."""
    project: Any
    inventory: Any
    report: Any
    occurrences: tuple
    adapter: RpgMakerMvAdapter
    review_error: str = ""
    config_digest: str = ""
    include_files: tuple[str, ...] = ()
    include_prefixes: tuple[str, ...] = ()
    occurrence_scope: MvOccurrenceScope | None = None
    context_metadata: MvContextMetadata | None = None
    reviewed_history_digest: str = ''
    reviewed_history_selection: str = ''
    review_report: Any = None
    reuse_duplicate_events: bool = False
    context_enrichment: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def enriched_unit(self, row: Any) -> Any:
        """Return a copy of ``row.unit`` with additive MV context evidence without mutating canonical state."""
        return apply_enrichment_to_unit(row.unit, self.context_enrichment.get(row.unit.id))

    def enriched_units_by_file(self) -> dict[str, list[Any]]:
        """Group enriched unit copies by ``file_rel_path`` for prompt/context builders."""
        grouped: dict[str, list[Any]] = {}
        for row in self.selected_occurrences:
            unit = self.enriched_unit(row)
            if unit.file_rel_path:
                grouped.setdefault(unit.file_rel_path, []).append(unit)
        return grouped

    @cached_property
    def selected_occurrences(self):
        return tuple(row for row in self.occurrences if (
            (not self.include_files and not self.include_prefixes)
            or row.unit.file_rel_path in self.include_files
            or any(row.unit.file_rel_path.startswith(prefix) for prefix in self.include_prefixes))
            and (self.occurrence_scope is None or row.unit.id in self.occurrence_scope.item_ids))

    @cached_property
    def reuse(self):
        return group_events(self.project, self.selected_occurrences) if self.reuse_duplicate_events else None

    @cached_property
    def member_ids(self):
        return frozenset(x for ids in self.reuse.members.values() for x in ids) if self.reuse else frozenset()

    @cached_property
    def physical_tasks_by_file(self):
        tasks: dict[str, list] = {}
        target_json = {}
        for row in self.selected_occurrences:
            mirrors_match = True
            mirrors = row.locator.locator.get('mirror_paths') or []
            if mirrors:
                relative = row.unit.file_rel_path
                if relative not in target_json:
                    doc = next(doc for doc in self.project.target_documents if doc.file_rel_path == relative)
                    target_json[relative] = json.loads(doc.content.decode('utf-8-sig'))
                for path in mirrors:
                    value = target_json[relative]
                    for component in path:
                        value = value[component]
                    mirrors_match = mirrors_match and value == row.unit.current_translation
            if (row.unit.current_translation.strip()
                    and row.unit.current_translation != row.unit.source_text
                    and mirrors_match
                    and self.adapter.validate_translation(row, row.unit.current_translation).status == 'pass'):
                continue
            tasks.setdefault(row.unit.file_rel_path, []).append(
                translation_core.legacy_item_from_unit(self.enriched_unit(row)))
        return tasks

    @cached_property
    def pending_tasks_by_file(self):
        """Keep physical coverage independent of provider dispatch counts."""
        if not self.reuse:
            return self.physical_tasks_by_file
        if self.reuse.conflicts:
            raise ValueError("MV duplicate events have conflicting targets. Review them or disable reuse.")
        return {path: [task for task in tasks if task["id"] not in self.member_ids]
                for path, tasks in self.physical_tasks_by_file.items()}

    @cached_property
    def reuse_summary(self):
        if not self.reuse:
            return {}
        pending = sum(map(len, self.physical_tasks_by_file.values()))
        dispatch = None if self.reuse.conflicts else self.pending_task_count
        return dict(selected_positions=len(self.selected_occurrences), pending_positions=pending,
                    dispatch_items=dispatch, reused_positions=None if dispatch is None else pending - dispatch,
                    event_groups=self.reuse.event_groups, page_groups=self.reuse.page_groups,
                    map_count=self.reuse.map_count, conflict_groups=self.reuse.conflicts)

    @property
    def pending_task_count(self):
        return sum(len(items) for items in self.pending_tasks_by_file.values())


def build_snapshot(config: Mapping[str, Any], config_file: str | Path, *,
                   language: str = "schinese", require_review: bool = True) -> MvSyncSnapshot:
    """Audit full material before filtering files and enabled display positions.

    Unsupported structures remain visible as coverage attention. A current
    independent review authorizes only the selected text scope; it never
    turns that report into a whole-game coverage or runtime acceptance claim.
    """
    settings = read_mv_project_config(config, config_file)
    adapter = RpgMakerMvAdapter(settings.window, display_fields=settings.display_fields)
    project = adapter.discover_project(ProjectDiscoveryRequest(
        str(settings.source_root), str(settings.target_root), language))
    inventory = adapter.inventory_candidates(project, InventoryPolicy())
    report = build_coverage_report(project, inventory, adapter.audit_extraction(project, inventory),
                                   adapter_behavior_digest=adapter.behavior_digest())
    project = replace(project, coverage_digest=report.coverage_digest)
    review_error = ""
    try:
        record = load_review_record(default_coverage_review_path(settings.target_root))
        review = validate_review_record(record, report, inventory)
        project = replace(project, coverage_review_digest=review.coverage_review_digest)
        if not review.policy_satisfied:
            raise ValueError(f"MV scope review is {review.effective_status}; an independent current review is required.")
    except (OSError, ValueError) as exc:
        review_error = str(exc)
        if require_review:
            raise ValueError(f"MV scope review missing, invalid or stale: {exc}") from exc
    if report.coverage_status == "block":
        raise ValueError("MV narrative coverage is blocked; inspect coverage-status.")
    selected = [row.candidate_id for row in inventory.candidates if row.classification == "translatable"]
    occurrences = tuple(adapter.extract_occurrences(project, inventory, selected))
    def filters(key):
        values = config.get(key) or []
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise ValueError(f'MV {key} must be a list of relative paths.')
        normalized = tuple(sorted({value.strip().replace('\\', '/') for value in values if value.strip()}))
        if any(Path(value).is_absolute() or '..' in Path(value).parts or ':' in value for value in normalized):
            raise ValueError(f'MV {key} must stay within the content root.')
        return normalized
    include_files, include_prefixes = filters('include_files'), filters('include_prefixes')
    text_files = {doc.file_rel_path for doc in project.source_documents
                  if adapter.supports_text_file(doc.file_rel_path)}
    if (set(include_files) - text_files
            or any(not any(path.startswith(prefix) for path in text_files) for prefix in include_prefixes)):
        raise ValueError('MV include filters must select existing files with enabled text fields.')
    scope = (bind_occurrence_scope(settings.occurrence_scope_file, project, occurrences)
             if settings.occurrence_scope_file is not None else None)
    context_metadata = (bind_context_metadata(settings.context_metadata_file, project, occurrences)
                        if settings.context_metadata_file is not None else None)
    context_enrichment = build_mv_context_enrichment(occurrences, context_metadata)
    history_digest = reviewed_history_digest(settings.reviewed_history_file)
    from execution.sync_concurrency import strip_mv_concurrency_for_digest
    snapshot = MvSyncSnapshot(project, inventory, report, occurrences, adapter, review_error,
                              digest_json(strip_mv_concurrency_for_digest(config)),
                              include_files, include_prefixes, scope, context_metadata, history_digest,
                              str(settings.reviewed_history_file) if settings.reviewed_history_file is not None else '',
                              reuse_duplicate_events=settings.reuse_duplicate_events,
                              context_enrichment=context_enrichment)
    if scope is not None and len(snapshot.selected_occurrences) != len(scope.item_ids):
        raise ValueError('MV file filters conflict with the explicit occurrence scope.')
    return snapshot


def reviewed_history_digest(path: Path | None) -> str:
    """Bind an optional corpus including its missing state, without approving it."""
    if path is None:
        return ''
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return 'missing'


def material_identity(snapshot: MvSyncSnapshot) -> dict:
    """Return non-secret digests and roots bound into every MV durable plan."""
    project = snapshot.project
    identity = {
        "engine": project.engine,
        "adapter_version": project.adapter_version,
        "adapter_behavior_digest": snapshot.adapter.behavior_digest(),
        "display_fields": list(snapshot.adapter.display_fields),
        "reviewed_history_digest": snapshot.reviewed_history_digest,
        "preprocessing_contract_version": 1,
        "source_root": project.project_root,
        "target_root": project.localization_root,
        "support_window_digest": project.support_window_digest,
        "coverage_digest": project.coverage_digest,
        "coverage_review_digest": project.coverage_review_digest,
        "config_digest": snapshot.config_digest,
        "source_files": {doc.file_rel_path: doc.sha256 for doc in project.source_documents},
        "target_files": {doc.file_rel_path: doc.sha256 for doc in project.target_documents},
    }
    if snapshot.reuse:
        identity['event_reuse'] = snapshot.reuse.binding()
    if snapshot.occurrence_scope is not None:
        identity['occurrence_scope_digest'] = snapshot.occurrence_scope.digest
    if snapshot.context_metadata is not None:
        identity['context_metadata_digest'] = snapshot.context_metadata.digest
    return identity


def source_identity(snapshot: MvSyncSnapshot) -> translation_plan.SourceIdentity:
    """Extend the shared source identity only for separate MV source/target copies."""
    project = snapshot.project
    return translation_plan.SourceIdentity(
        engine=project.engine, adapter_version=project.adapter_version,
        project_identity_digest=project.project_snapshot_fingerprint,
        source_snapshot_fingerprint=source_snapshot_fingerprint(project.source_documents),
        file_digests={doc.file_rel_path: doc.sha256 for doc in project.source_documents},
        material_identity=material_identity(snapshot))


def live_material_identity(snapshot: MvSyncSnapshot, config: Mapping[str, Any], config_file: str | Path) -> dict:
    """Hash current material before each dispatch without reinterpreting events."""
    settings = read_mv_project_config(config, config_file)
    current = material_identity(snapshot)
    from execution.sync_concurrency import strip_mv_concurrency_for_digest
    current.update(source_root=str(settings.source_root), target_root=str(settings.target_root),
                   support_window_digest=settings.window.digest,
                   config_digest=digest_json(strip_mv_concurrency_for_digest(config)),
                   display_fields=list(settings.display_fields),
                   reviewed_history_digest=reviewed_history_digest(settings.reviewed_history_file),
                   adapter_version=RpgMakerMvAdapter.adapter_version,
                   adapter_behavior_digest=RpgMakerMvAdapter(
                       settings.window, display_fields=settings.display_fields).behavior_digest())
    current.pop('occurrence_scope_digest', None)
    if settings.occurrence_scope_file is not None:
        current['occurrence_scope_digest'] = read_occurrence_scope(settings.occurrence_scope_file)[0]
    current.pop('context_metadata_digest', None)
    if settings.context_metadata_file is not None:
        current['context_metadata_digest'] = read_context_metadata(settings.context_metadata_file)[0]
    review = validate_review_record(load_review_record(default_coverage_review_path(settings.target_root)),
                                    getattr(snapshot, 'review_report', None) or snapshot.report, snapshot.inventory)
    current['coverage_review_digest'] = review.coverage_review_digest
    for key, target in (('source_files', False), ('target_files', True)):
        current[key] = {doc.file_rel_path: doc.sha256 for doc in snapshot.adapter.read_live_documents(
            snapshot.project, target=target)}
    return current


def require_material_fresh(expected: Mapping[str, Any], current: Mapping[str, Any], *,
                           applied_files: Mapping[str, str] | None = None) -> None:
    """Allow only exact T0 material, or the checked bytes of an idempotent apply.

    Coverage identity includes the target snapshot, so after apply its old review
    is verified against the retained T0 snapshot by the caller. Everything else,
    including unmodified data, JS and the path set, still has to match exactly.
    """
    for key in ("source_root", "target_root", "support_window_digest", "source_files",
                "config_digest", "coverage_review_digest", "engine", "adapter_version", "occurrence_scope_digest",
                "context_metadata_digest",
                "adapter_behavior_digest", "display_fields", "reviewed_history_digest", "preprocessing_contract_version",
                "event_reuse"):
        if expected.get(key) != current.get(key):
            raise ValueError(f"MV frozen material changed: {key}.")
    before, live = dict(expected.get("target_files") or {}), dict(current.get("target_files") or {})
    if before.keys() != live.keys():
        raise ValueError("MV frozen target file set changed.")
    for path, digest in live.items():
        if digest not in {before[path], (applied_files or {}).get(path, "")}:
            raise ValueError(f"MV frozen target changed: {path}.")
    if not applied_files:
        for key in ("coverage_digest", "coverage_review_digest"):
            if not expected.get(key) or expected.get(key) != current.get(key):
                raise ValueError(f"MV frozen review changed: {key}.")


def build_plan(snapshot: MvSyncSnapshot, replacements: Mapping[str, Any]):
    """Expand checked representatives inside the existing dual-snapshot writer."""
    by_id = {row.unit.id: row for row in snapshot.selected_occurrences}
    groups = snapshot.reuse.members if snapshot.reuse else {}
    if snapshot.reuse and snapshot.reuse.conflicts:
        raise ValueError("MV duplicate events have conflicting targets.")
    validated = []
    for path, lines in replacements.items():
        for actions in lines.values():
            for action in actions:
                occurrence = by_id.get(str(action[6]))
                if (occurrence is None or occurrence.unit.id in snapshot.member_ids
                        or occurrence.unit.file_rel_path != path
                        or action[5] != occurrence.unit.text):
                    raise ValueError("MV result occurrence does not match the frozen source.")
                translated = action[2]
                for item_id in (occurrence.unit.id, *groups.get(occurrence.unit.id, ())):
                    member = by_id[item_id]
                    validated.append(ValidatedTranslation(member, translated,
                        snapshot.adapter.validate_translation(member, translated)))
    return snapshot.adapter.build_writeback_plan(
        snapshot.project, validated, snapshot.project.source_documents,
        live_targets=snapshot.project.target_documents)
