"""MV source occurrences and reviewed history for the shared context stores.

No Ren'Py scanner or target-translation inference is used here. Store formats,
embedding identities, locks, atomic writes, ranking and budgets remain owned by
the existing context engine. Bootstrap is explicit; query never rebuilds data.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from context_engine import advanced_context, embedding_runtime
from context_engine.embedding_backend import EmbeddingBatchRequest, check_persisted_store_query_compatibility
from context_engine.rag_memory import JsonRagStore, JsonSourceIndexStore
from engine_adapters.coverage import digest_json
from engine_adapters.project_config import read_mv_project_config, _load_json, _unique_object, _reject_constant
from execution.mv_sync import material_identity, live_material_identity, require_material_fresh
from execution.sync_rag_embedding import (
    SyncRagDispatchScopeChanged, SyncRagEmbeddingCheckpoint, SyncRagInvalidResponse,
    SyncRagRecovery, SyncRagRetryDeferred, SyncRagStaleConfirmation, SyncRagUnknownOutcome,
)
from execution.sync_run_contracts import SyncRunError
from foundation import cli_contract
from quality_review import translation_core


CONTEXT_SCHEMA_VERSION = 1
_HASH_CHUNK_BYTES = 1024 * 1024


class MvPlanPreparationDriftError(ValueError):
    """Raised when MV material or context stores change during plan preparation."""


def _file_sig(path: Path) -> tuple[int, int, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_path(path: str | Path) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(str(path))))


def _store_files(directory: str | Path, kind: str) -> tuple[Path, Path, Path]:
    base = Path(directory)
    if kind == 'history':
        return base / 'metadata.json', base / 'history.jsonl', base / '.history-rebuild.json'
    return base / 'source_metadata.json', base / 'source_segments.jsonl', base / '.source-index-rebuild.json'


def _store_settings_key(settings) -> str:
    return digest_json({
        'query_identity': settings.query_identity().to_dict(),
        'model': settings.model,
        'doc_task': settings.native_document_task_type,
        'dim': settings.output_dimension,
    })


@dataclass
class _SessionStoreEntry:
    kind: str
    directory: str
    stats: dict[str, Any]
    view: Any
    meta_path: Path
    data_path: Path
    journal_path: Path
    meta_sha256: str
    data_sha256: str
    meta_sig: tuple[int, int, int, int]
    data_sig: tuple[int, int, int, int]
    history_inputs: dict[str, str]
    history_input_sigs: dict[str, tuple[int, int, int, int] | None]
    settings_key: str
    binding_digest: str
    load_elapsed_seconds: float


@dataclass
class _CachedStoreSlot:
    canonical_dir: str
    settings_key: str
    enabled: bool
    stats: dict[str, Any]
    entry: _SessionStoreEntry | None


class MvPlanRetrievalSession:
    """Plan-scoped read-only MV context store and query cache.

    Bound strictly to one snapshot, execution strategy, config file and optional
    run ID. Never stored globally; closing clears all cached records, vectors
    and search matrices so memory is released once the plan is frozen.
    """

    def __init__(
        self,
        snapshot,
        *,
        execution: str = 'sync',
        config_file: str | Path | None = None,
        run_id: str = '',
        on_phase: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if execution not in {'sync', 'gemini_batch'}:
            raise ValueError('Unsupported MV context execution strategy.')
        self.session_id = uuid4().hex
        self.execution = execution
        self.config_file = _canonical_path(config_file) if config_file else ''
        self.run_id = str(run_id or '')
        self._snapshot = snapshot
        self._source_root = _canonical_path(snapshot.project.project_root)
        self._target_root = _canonical_path(snapshot.project.localization_root)
        self._source_binding_digest = digest_json(source_binding(snapshot))
        self._reviewed_history_selection = snapshot.reviewed_history_selection
        self._material_identity = copy.deepcopy(material_identity(snapshot))
        self._config_sha256: str = ''
        self._material_sigs: dict[str, tuple[int, int, int, int] | None] = {}
        self._material_dirs: dict[str, tuple[str, ...]] = {}
        self._material_snapshot_ready = False
        self._capture_material_sigs(snapshot, config_file)
        self._on_phase = on_phase
        self._lock = threading.RLock()
        self._closed = False
        self._entries: dict[str, _CachedStoreSlot] = {}
        self._occurrence_by_id: dict | None = None
        self._query_vector_cache: dict[tuple[str, str], list[float]] = {}
        self._loads: dict[str, int] = {'source': 0, 'history': 0}
        self._cache_hits: dict[str, int] = {'source': 0, 'history': 0}
        self._load_seconds: float = 0.0
        self._load_seconds_by_kind: dict[str, float] = {'source': 0.0, 'history': 0.0}
        self._query_embed_seconds: float = 0.0
        self._query_embed_calls: int = 0
        self._query_cache_hits: int = 0
        self._retrieve_seconds: float = 0.0
        self._retrieve_seconds_by_kind: dict[str, float] = {'source': 0.0, 'history': 0.0}
        self._hits_by_kind: dict[str, int] = {'source': 0, 'history': 0}

    def __enter__(self) -> 'MvPlanRetrievalSession':
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def close(self) -> None:
        """Release all cached store views, search matrices and query vectors."""
        with self._lock:
            self._closed = True
            for slot in self._entries.values():
                if slot.entry is not None and slot.entry.view is not None:
                    view = slot.entry.view
                    if hasattr(view, '_search_cache'):
                        view._search_cache.clear()
                    if hasattr(view, 'segments'):
                        view.segments.clear()
                    if hasattr(view, 'history'):
                        view.history.clear()
                    if hasattr(view, 'file_index'):
                        view.file_index.clear()
                    slot.entry.view = None
            self._entries.clear()
            self._query_vector_cache.clear()
            self._occurrence_by_id = None

    def occurrence_map(self) -> dict:
        """Share one evidence projection across source and history queries in this plan."""
        with self._lock:
            if self._closed:
                raise RuntimeError('MV retrieval session is closed.')
            if self._occurrence_by_id is None:
                self._occurrence_by_id = _enriched_occurrence_map(self._snapshot)
            return self._occurrence_by_id

    def _emit_phase(self, payload: dict[str, Any]) -> None:
        callback = self._on_phase
        if callback is None:
            return
        try:
            callback(dict(payload))
        except Exception:
            pass

    def _assert_binding(self, snapshot, execution: str, config_file: str | Path | None) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError('MV retrieval session is closed.')
        if execution != self.execution:
            raise ValueError('MV retrieval session cannot be reused across execution strategies.')
        if config_file and self.config_file and _canonical_path(config_file) != self.config_file:
            raise ValueError('MV retrieval session cannot be reused across configurations.')
        if (
            _canonical_path(snapshot.project.project_root) != self._source_root
            or _canonical_path(snapshot.project.localization_root) != self._target_root
            or digest_json(source_binding(snapshot)) != self._source_binding_digest
            or snapshot.reviewed_history_selection != self._reviewed_history_selection
            or material_identity(snapshot) != self._material_identity
        ):
            raise ValueError('MV retrieval session cannot be reused across projects, runs, or changed material.')

    def _verify_entry_fast(self, entry: _SessionStoreEntry) -> None:
        if entry.journal_path.exists():
            raise MvPlanPreparationDriftError(
                f'MV {entry.kind} store rebuild started during plan preparation.'
            )
        if not entry.meta_path.is_file():
            raise MvPlanPreparationDriftError(
                f'MV {entry.kind} store metadata disappeared during plan preparation.'
            )
        try:
            current_meta_sha = _file_sha256(entry.meta_path)
        except OSError as exc:
            raise MvPlanPreparationDriftError(
                f'MV {entry.kind} store metadata became unreadable during plan preparation.'
            ) from exc
        if current_meta_sha != entry.meta_sha256:
            raise MvPlanPreparationDriftError(
                f'MV {entry.kind} store metadata changed during plan preparation.'
            )
        if not entry.data_path.is_file() or _file_sig(entry.data_path) != entry.data_sig:
            raise MvPlanPreparationDriftError(
                f'MV {entry.kind} store records changed during plan preparation.'
            )
        if entry.kind == 'history':
            for path_str, expected_sig in entry.history_input_sigs.items():
                path = Path(path_str)
                if not path.is_file() or _file_sig(path) != expected_sig:
                    raise MvPlanPreparationDriftError(
                        'MV reviewed history input changed during plan preparation.'
                    )

    def _capture_material_sigs(self, snapshot, config_file: str | Path | None) -> None:
        if not config_file:
            return
        try:
            cfg_path = Path(config_file)
            cfg_data = _load_json(cfg_path)
            settings = read_mv_project_config(cfg_data, cfg_path)
            from engine_adapters.coverage import default_coverage_review_path

            self._config_sha256 = _file_sha256(cfg_path)
            tracked: list[Path] = [
                cfg_path,
                Path(settings.window_file),
                Path(default_coverage_review_path(settings.target_root)),
            ]
            if settings.occurrence_scope_file is not None:
                tracked.append(Path(settings.occurrence_scope_file))
            if settings.context_metadata_file is not None:
                tracked.append(Path(settings.context_metadata_file))
            if settings.reviewed_history_file is not None:
                tracked.append(Path(settings.reviewed_history_file))
            for doc in snapshot.project.source_documents:
                tracked.append(Path(settings.source_root) / doc.file_rel_path)
            for doc in snapshot.project.target_documents:
                tracked.append(Path(settings.target_root) / doc.file_rel_path)
            self._material_sigs = {str(p): _file_sig(p) for p in tracked}
            dir_candidates = [
                Path(settings.source_root) / 'data',
                Path(settings.source_root) / 'js',
                Path(settings.source_root) / 'js' / 'plugins',
                Path(settings.target_root) / 'data',
                Path(settings.target_root) / 'js',
                Path(settings.target_root) / 'js' / 'plugins',
            ]
            self._material_dirs = {
                str(d): (tuple(sorted(entry.name for entry in os.scandir(d))) if d.is_dir() else ())
                for d in dir_candidates
            }
            self._material_snapshot_ready = True
        except (OSError, ValueError, TypeError, KeyError):
            self._material_snapshot_ready = False

    def _verify_material_fast(self, snapshot, config_file: str | Path) -> None:
        if (
            not self._material_snapshot_ready
            or not self.config_file
            or _canonical_path(config_file) != self.config_file
        ):
            self._verify_material_live(snapshot, config_file)
            return
        try:
            if _file_sha256(Path(config_file)) != self._config_sha256:
                self._verify_material_live(snapshot, config_file)
                return
            for dir_str, expected_names in self._material_dirs.items():
                d = Path(dir_str)
                current_names = tuple(sorted(entry.name for entry in os.scandir(d))) if d.is_dir() else ()
                if current_names != expected_names:
                    self._verify_material_live(snapshot, config_file)
                    return
            for path_str, expected_sig in self._material_sigs.items():
                if _file_sig(Path(path_str)) != expected_sig:
                    self._verify_material_live(snapshot, config_file)
                    return
        except MvPlanPreparationDriftError:
            raise
        except OSError:
            self._verify_material_live(snapshot, config_file)

    def _verify_material_live(self, snapshot, config_file: str | Path) -> None:
        try:
            require_material_fresh(
                self._material_identity,
                live_material_identity(snapshot, _load_json(Path(config_file)), config_file),
            )
        except MvPlanPreparationDriftError:
            raise
        except (OSError, ValueError, TypeError) as exc:
            raise MvPlanPreparationDriftError(
                f'MV material changed during plan preparation: {exc}'
            ) from exc

    def prepare_store(self, runtime, snapshot, kind: str, *, execution: str | None = None,
                      config_file: str | Path | None = None) -> dict[str, Any]:
        """Eagerly load and validate one MV store before per-chunk retrieval begins."""
        effective_execution = execution or self.execution
        effective_config = config_file or self.config_file or runtime.TRANSLATOR_CONFIG
        self._assert_binding(snapshot, effective_execution, effective_config)
        batch = effective_execution == 'gemini_batch'
        settings = runtime.current_batch_embedding_settings() if batch else runtime.current_sync_embedding_settings()
        enabled = ((runtime.RAG_ENABLED if kind == 'history' else runtime.SOURCE_INDEX_ENABLED) if batch
                   else (runtime.SYNC_RAG_ENABLED if kind == 'history' else runtime.SYNC_SOURCE_INDEX_ENABLED))
        directory = store_paths(_load_json(Path(effective_config)), effective_config,
                                execution=effective_execution)[kind]
        slot = self.get_store_entry(kind, snapshot, directory, settings, enabled=enabled)
        return dict(slot.stats)

    def has_ready_store(self) -> bool:
        with self._lock:
            return any(
                slot.entry is not None and slot.stats.get('prepared') and slot.stats.get('record_count')
                for slot in self._entries.values()
            )

    def get_store_entry(self, kind: str, snapshot, directory, settings, *, enabled: bool = True) -> _CachedStoreSlot:
        canonical_dir = _canonical_path(directory)
        settings_key = _store_settings_key(settings)
        enabled_flag = bool(enabled)
        with self._lock:
            if self._closed:
                raise RuntimeError('MV retrieval session is closed.')
            existing = self._entries.get(kind)
            if existing is not None:
                if (existing.canonical_dir, existing.settings_key) != (canonical_dir, settings_key) or existing.enabled != enabled_flag:
                    raise MvPlanPreparationDriftError(
                        f'MV {kind} store path or embedding identity changed during plan preparation.'
                    )
                if existing.entry is not None:
                    self._verify_entry_fast(existing.entry)
                self._cache_hits[kind] = self._cache_hits.get(kind, 0) + 1
                return existing
            self._emit_phase({'phase': 'loading', 'store': kind})
            started = time.monotonic()
            stats, entry = _load_and_validate_store(
                snapshot, directory, settings, kind, enabled=enabled_flag, load_records=True,
            )
            elapsed = time.monotonic() - started
            self._load_seconds += elapsed
            self._load_seconds_by_kind[kind] = self._load_seconds_by_kind.get(kind, 0.0) + elapsed
            if entry is not None:
                entry.load_elapsed_seconds = elapsed
                self._loads[kind] = self._loads.get(kind, 0) + 1
            slot = _CachedStoreSlot(
                canonical_dir=canonical_dir,
                settings_key=settings_key,
                enabled=enabled_flag,
                stats=dict(stats),
                entry=entry,
            )
            self._entries[kind] = slot
            self._emit_phase({
                'phase': 'loaded',
                'store': kind,
                'status': stats.get('status', ''),
                'records': int(stats.get('record_count') or 0),
                'elapsed_seconds': elapsed,
                'loads': self._loads.get(kind, 0),
            })
            return slot

    def embed_query(self, runtime, snapshot, query: str, settings, *, batch: bool,
                    config_file: str | Path, query_embedder=None) -> list[float]:
        compact_query = advanced_context.compact_text(query)
        cache_key = (compact_query, settings.query_identity().fingerprint)
        with self._lock:
            if self._closed:
                raise RuntimeError('MV retrieval session is closed.')
            cached = self._query_vector_cache.get(cache_key)
            if cached is not None:
                self._query_cache_hits += 1
                return list(cached)
        self._verify_material_fast(snapshot, config_file)
        started = time.monotonic()
        if query_embedder is not None:
            vector = query_embedder(query)
        elif batch:
            vector = runtime.embed_query_text(query)
        else:
            vector = runtime.embed_sync_query_text(query)
        elapsed = time.monotonic() - started
        self._verify_material_fast(snapshot, config_file)
        materialized = list(vector)
        with self._lock:
            if self._closed:
                raise RuntimeError('MV retrieval session is closed.')
            self._query_embed_seconds += elapsed
            self._query_embed_calls += 1
            self._query_vector_cache[cache_key] = list(materialized)
        return materialized

    def record_search(self, kind: str, elapsed_seconds: float, hit_count: int) -> None:
        with self._lock:
            self._retrieve_seconds += elapsed_seconds
            self._retrieve_seconds_by_kind[kind] = self._retrieve_seconds_by_kind.get(kind, 0.0) + elapsed_seconds
            self._hits_by_kind[kind] = self._hits_by_kind.get(kind, 0) + int(hit_count)

    def verify_before_freeze(self, *, config_file: str | Path | None = None) -> None:
        """Run full SHA-256 verification on cached stores and live MV material."""
        effective_config = config_file or self.config_file
        with self._lock:
            if self._closed:
                raise RuntimeError('MV retrieval session is closed.')
            entries = [slot.entry for slot in self._entries.values() if slot.entry is not None]
        if effective_config:
            self._verify_material_live(self._snapshot, effective_config)
        for entry in entries:
            if entry.journal_path.exists():
                raise MvPlanPreparationDriftError(
                    f'MV {entry.kind} store rebuild started before plan freeze.'
                )
            try:
                if not entry.meta_path.is_file() or _file_sha256(entry.meta_path) != entry.meta_sha256:
                    raise MvPlanPreparationDriftError(
                        f'MV {entry.kind} store metadata changed before plan freeze.'
                    )
                if not entry.data_path.is_file() or _file_sha256(entry.data_path) != entry.data_sha256:
                    raise MvPlanPreparationDriftError(
                        f'MV {entry.kind} store records changed before plan freeze.'
                    )
                if entry.kind == 'history':
                    for path_str, expected_sha in entry.history_inputs.items():
                        path = Path(path_str)
                        if not path.is_file() or _file_sha256(path) != expected_sha:
                            raise MvPlanPreparationDriftError(
                                'MV reviewed history input changed before plan freeze.'
                            )
            except MvPlanPreparationDriftError:
                raise
            except OSError as exc:
                raise MvPlanPreparationDriftError(
                    f'MV {entry.kind} store became unreadable before plan freeze.'
                ) from exc

    def metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                'session_id': self.session_id,
                'execution': self.execution,
                'loads': dict(self._loads),
                'cache_hits': dict(self._cache_hits),
                'load_seconds': self._load_seconds,
                'load_seconds_by_kind': dict(self._load_seconds_by_kind),
                'query_embed_seconds': self._query_embed_seconds,
                'query_embed_calls': self._query_embed_calls,
                'query_cache_hits': self._query_cache_hits,
                'retrieve_seconds': self._retrieve_seconds,
                'retrieve_seconds_by_kind': dict(self._retrieve_seconds_by_kind),
                'hits_by_kind': dict(self._hits_by_kind),
            }


def store_paths(config, config_file, *, execution='sync') -> dict[str, Path]:
    """Resolve MV stores with the existing context-storage and asset-path rules."""
    import translator_runtime as runtime
    if execution not in {'sync', 'gemini_batch'}:
        raise ValueError('Unsupported MV context execution strategy.')
    scope = 'batch' if execution == 'gemini_batch' else 'sync'
    settings = read_mv_project_config(config, config_file)
    storage = config.get('context_storage') or {}
    location = runtime._normalize_context_storage_location(storage.get('location'))
    game_dir = runtime._normalize_context_storage_dir_name(storage.get('game_dir_name'))
    target = str(settings.target_root)
    root = (Path(runtime.resolve_project_root(target)) / game_dir if location == 'game'
            else Path(runtime.LOG_DIR))
    paths = {}
    for kind, section, name in (('history', 'rag', 'rag_store'), ('source', 'source_index', 'source_index_store')):
        configured = ((config.get(scope) or {}).get(section) or {}).get('store_dir')
        if configured:
            path = Path(configured)
            paths[kind] = (path if path.is_absolute() else settings.target_root / path).resolve()
        else:
            paths[kind] = root / name
            if location != 'game':
                paths[kind] /= runtime._project_slug_from_base_dir(target)
    if paths['history'].is_relative_to(paths['source']) or paths['source'].is_relative_to(paths['history']):
        raise ValueError('MV source-only and history stores must use separate, non-nested directories.')
    for path in paths.values():
        if (path.is_relative_to(settings.source_root)
                or path.is_relative_to(settings.target_root / 'data')
                or path.is_relative_to(settings.target_root / 'js')):
            raise ValueError('MV context stores cannot write inside frozen source or target data/js.')
    return paths


def context_execution(config, override=''):
    """Use the saved MV execution default, preserving Sync for legacy configs."""
    section = config.get('model_routing') or {}
    defaults = section.get('defaults') if isinstance(section, dict) else None
    if not isinstance(section, dict) or (defaults is not None and not isinstance(defaults, dict)):
        raise ValueError('Invalid MV context routing defaults.')
    strategy = override or (defaults or {}).get('execution_strategy') or 'sync'
    if strategy not in {'sync', 'gemini_batch'}:
        raise ValueError('Unsupported MV context execution strategy.')
    return strategy


def context_status(config, config_file, *, snapshot=None, execution='') -> dict:
    """Report actual MV preparation from bytes without mutable runtime setup or I/O providers."""
    import copy
    from foundation.project_context_settings import apply_project_context_settings_to_config, _coerce_bool
    from providers.model_routing_reader import read_embedding_settings, resolve_runtime_plan
    from providers.litellm_provider_config import custom_provider_registry
    from execution.mv_sync import build_snapshot
    effective = copy.deepcopy(config)
    apply_project_context_settings_to_config(effective, config.get('game_root'))
    snapshot = snapshot or build_snapshot(effective, config_file, require_review=False)
    execution = context_execution(effective, execution)
    scope = 'batch' if execution == 'gemini_batch' else 'sync'
    sync = effective.get(scope) or {}
    enabled = {'source_index': _coerce_bool((sync.get('source_index') or {}).get('enabled'), False),
               'history': _coerce_bool((sync.get('rag') or {}).get('enabled'), False)}
    try:
        profile_id = None
        if 'model_routing' in effective:
            plan = resolve_runtime_plan(effective, execution=execution, strict_override=False)
            profile_id = plan.routes['translation'].profile_id
        settings = read_embedding_settings(effective, execution=execution, profile_id=profile_id)
    except ValueError:
        if any(enabled.values()):
            return {name: {'enabled': value, 'prepared': False, 'status': 'failed' if value else 'disabled',
                          'record_count': None, 'reason': 'embedding_configuration_invalid'} for name, value in enabled.items()}
        settings = None
    if settings is not None and settings.backend == 'openai_compatible' and not settings.endpoint and 'model_routing' not in effective:
        registry = custom_provider_registry((effective.get(scope) or {}).get('custom_litellm_providers'), allow_import=False)
        if settings.provider in registry:
            settings = replace(settings, endpoint=registry[settings.provider].base_url)
    paths = store_paths(effective, config_file, execution=execution)
    return {'source_index': inspect_store(snapshot, paths['source'], settings, 'source',
                enabled=enabled['source_index']),
            'history': inspect_store(snapshot, paths['history'], settings, 'history',
                enabled=enabled['history']),
            'execution_strategy': execution,
            'coverage_review': 'required' if snapshot.review_error else 'current',
            'story_memory': {'status': 'unsupported'}, 'project_analysis': {'status': 'unsupported'}}


def preparation_revision(config, config_file) -> tuple:
    """Cheap GUI invalidation for preparations completed during a status scan."""
    try:
        paths = store_paths(config, config_file, execution=context_execution(config))
        revisions = []
        for kind, names in (('source', ('source_metadata.json', 'source_segments.jsonl')),
                            ('history', ('metadata.json', 'history.jsonl'))):
            for name in names:
                path = paths[kind] / name
                try:
                    stat = path.stat()
                    revisions.append((str(path), stat.st_mtime_ns, stat.st_size))
                except OSError:
                    revisions.append((str(path), None, None))
        return tuple(revisions)
    except (ValueError, TypeError, OSError) as exc:
        return ('invalid_mv_store_path', str(exc))


def source_binding(snapshot) -> dict:
    """Bind context to the frozen source/window/selection, independently of target text."""
    project = snapshot.project
    binding = {
        'schema_version': CONTEXT_SCHEMA_VERSION, 'engine': project.engine,
        'adapter_version': project.adapter_version,
        'project': project.project_snapshot_fingerprint,
        'support_window_digest': project.support_window_digest,
        'source_files': {doc.file_rel_path: doc.sha256 for doc in project.source_documents},
        'display_fields': list(snapshot.adapter.display_fields),
        'include_files': list(snapshot.include_files), 'include_prefixes': list(snapshot.include_prefixes),
        'occurrence_scope_digest': snapshot.occurrence_scope.digest if snapshot.occurrence_scope else '',
    }
    context_meta = getattr(snapshot, 'context_metadata', None)
    if context_meta is not None:
        binding['context_metadata_digest'] = context_meta.digest
    return binding


def _enriched_occurrence_map(snapshot) -> dict:
    """Project canonical MV occurrences to enriched unit views without mutation."""
    from types import SimpleNamespace

    enriched_fn = getattr(snapshot, 'enriched_unit', None)
    if not callable(enriched_fn):
        return {row.unit.id: row for row in snapshot.selected_occurrences}
    return {
        row.unit.id: SimpleNamespace(
            unit=enriched_fn(row),
            locator=row.locator,
            occurrence_id=row.occurrence_id,
        )
        for row in snapshot.selected_occurrences
    }


def source_records(snapshot) -> list[dict]:
    """Keep one source record per physical occurrence, including equal strings."""
    from engine_adapters.mv_context_evidence import UNKNOWN_VALUE

    binding = digest_json(source_binding(snapshot))
    enriched_fn = getattr(snapshot, 'enriched_unit', None)
    records = []
    for row in snapshot.selected_occurrences:
        unit = enriched_fn(row) if callable(enriched_fn) else row.unit
        mv_ctx = unit.metadata.get('mv_context_evidence') or unit.metadata.get('mv_context') or {}
        ev = mv_ctx.get('narrative_evidence') or {}
        records.append({
            'source_id': row.unit.id, 'occurrence_id': row.occurrence_id,
            'engine': 'rpgmaker_mv', 'file_rel_path': row.unit.file_rel_path,
            'json_path': list(row.locator.locator['json_path']), 'locator': row.locator.to_dict(),
            'source_text': row.unit.source_text,
            'source_checksum': hashlib.sha256(row.unit.source_text.encode('utf-8')).hexdigest(),
            'mv_source_binding': binding,
            'content_role': str(mv_ctx.get('content_role') or ''),
            'visible_text': str(mv_ctx.get('visible_text') or ''),
            'visible_dedup_key': str(mv_ctx.get('visible_dedup_key') or ''),
            'block_name': str(mv_ctx.get('block_name') or ''),
            'act': str(ev.get('act') or UNKNOWN_VALUE),
            'segment': str(ev.get('segment') or UNKNOWN_VALUE),
            'route': str(ev.get('route') or UNKNOWN_VALUE),
            'speaker_id': str(ev.get('speaker_id') or UNKNOWN_VALUE),
            'speaker_name': str(ev.get('speaker_name') or UNKNOWN_VALUE),
            'speaker_role': str(ev.get('speaker_role') or UNKNOWN_VALUE),
            'evidence_source': str(ev.get('evidence_source') or UNKNOWN_VALUE),
        })
    return records


def keyword_jobs(snapshot) -> list[dict]:
    """Project actual source occurrences into the existing keyword item contract."""
    jobs = {}
    for row in snapshot.selected_occurrences:
        item = translation_core.legacy_item_from_unit(row.unit)
        item.update(source_locator=row.locator.to_dict(), occurrence_id=row.occurrence_id)
        job = jobs.setdefault(row.unit.file_rel_path, {
            'file_rel_path': row.unit.file_rel_path, 'file_path': row.unit.file_path, 'items': []})
        job['items'].append(item)
    return [{**job, 'task_count': len(job['items'])} for job in jobs.values()]


def history_paths(runtime, extra=()) -> list[Path]:
    """Resolve only explicit reviewed corpus inputs; never scan the target copy."""
    from engine_adapters.project_config import read_project_configuration
    settings = read_mv_project_config(read_project_configuration(runtime.TRANSLATOR_CONFIG), runtime.TRANSLATOR_CONFIG)
    return list(dict.fromkeys([*([settings.reviewed_history_file] if settings.reviewed_history_file else []),
                              *(Path(path).resolve() for path in extra)]))


def read_reviewed_history(snapshot, paths) -> tuple[list[dict], dict]:
    """Accept reviewed MV JSONL records only at current typed source positions.

    Each row pins the complete source file, window and adapter plus exact source
    text. Pending/rejected rows are counted and excluded. Approved malformed or
    stale rows fail closed; approval is supplied by an identified human/agent,
    never manufactured from the current target or a successful structural check.
    """
    canonical = {(row.unit.file_rel_path, tuple(row.locator.locator['json_path'])): row
                 for row in snapshot.selected_occurrences}
    records, seen, inputs = [], set(), {}
    by_id = {record['source_id']: record for record in source_records(snapshot)}
    documents = snapshot.project.document_by_path()
    summary = {'reviewed_records': 0, 'unreviewed_records': 0, 'input_files': inputs}
    if not paths:
        return [], {**summary, 'status': 'missing', 'reason': 'reviewed_history_not_configured'}
    for path in paths:
        try:
            raw = Path(path).read_bytes()
        except OSError:
            return [], {**summary, 'status': 'missing', 'reason': 'reviewed_history_missing'}
        inputs[str(Path(path))] = hashlib.sha256(raw).hexdigest()
        for number, line in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
            if not line.strip():
                continue
            payload = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
            if not isinstance(payload, dict):
                raise ValueError(f'MV history row {number} must be an object.')
            review = payload.get('review')
            if not isinstance(review, dict) or review.get('status') != 'approved':
                summary['unreviewed_records'] += 1
                continue
            reviewer = review.get('reviewer') or {}
            try:
                reviewed_at = datetime.fromisoformat(str(review.get('reviewed_at', '')).replace('Z', '+00:00'))
                dated_review = reviewed_at.tzinfo is not None
            except ValueError:
                dated_review = False
            if (not isinstance(reviewer, dict) or reviewer.get('type') not in {'human', 'agent'}
                    or not isinstance(reviewer.get('id'), str) or not reviewer['id'].strip()
                    or not dated_review
                    or type(payload.get('schema_version')) is not int or payload['schema_version'] != 1
                    or payload.get('engine') != 'rpgmaker_mv'):
                raise ValueError(f'MV history row {number} has invalid review identity or schema.')
            path_parts = payload.get('json_path')
            if (not isinstance(payload.get('file_rel_path'), str)
                    or not isinstance(path_parts, list) or not path_parts
                    or any(not ((type(part) is int and part >= 0) or (type(part) is str and part)) for part in path_parts)):
                raise ValueError(f'MV history row {number} has an invalid typed JSON path.')
            row = canonical.get((payload.get('file_rel_path'), tuple(path_parts)))
            translated = payload.get('translation')
            if (row is None or payload.get('source') != row.unit.source_text
                    or payload.get('source_file_sha256') != documents[row.unit.file_rel_path].sha256
                    or payload.get('support_window_digest') != snapshot.project.support_window_digest
                    or payload.get('adapter_version') != snapshot.project.adapter_version
                    or not isinstance(translated, str) or not translated.strip()
                    or snapshot.adapter.validate_translation(row, translated).status != 'pass'):
                raise ValueError(f'MV history row {number} is stale, outside scope or structurally invalid.')
            if row.unit.id in seen:
                raise ValueError('Duplicate MV reviewed history occurrence; resolve it explicitly.')
            seen.add(row.unit.id)
            base = by_id[row.unit.id]
            records.append({**base, 'memory_id': row.unit.id,
                'translated_text': translated, 'quality_state': 'reviewed', 'record_scope': 'mv_reviewed_history',
                'review': review, 'history_input_sha256': inputs[str(Path(path))]})
    summary.update(reviewed_records=len(records), status='ready', reason='')
    if summary['unreviewed_records'] and not records:
        summary.update(status='missing', reason='no_reviewed_history')
    return records, summary


def require_keyword_material(runtime, manifest) -> None:
    """Reject drift before keyword dispatch/export without converting it to translation."""
    expected = manifest.get('mv_preprocessing_identity')
    if expected is None and runtime.current_project_engine() == 'rpgmaker_mv':
        raise ValueError('MV keyword reports require a matching MV preprocessing manifest.')
    if expected is not None:
        snapshot = runtime.current_mv_sync_snapshot()
        require_material_fresh(expected, material_identity(snapshot))


def keyword_material_checker(runtime, manifest, *, snapshot=None):
    """Audit once, then hash live material before dispatch without extracting events.

    The existing durable MV material check detects changed source/target bytes,
    file sets, support windows, review, adapter and configuration. It retains the
    full freshness contract without repeating occurrence extraction per request.
    """
    from engine_adapters.project_config import read_project_configuration
    from execution.mv_sync import live_material_identity
    expected = manifest.get('mv_preprocessing_identity')
    if expected is None:
        require_keyword_material(runtime, manifest)
        return lambda: None
    snapshot = snapshot or runtime.current_mv_sync_snapshot()
    require_material_fresh(expected, material_identity(snapshot))

    def check():
        config = read_project_configuration(runtime.TRANSLATOR_CONFIG)
        require_material_fresh(expected, live_material_identity(
            snapshot, config, runtime.TRANSLATOR_CONFIG))

    return check


def _stale_confirmation(kind):
    if kind == 'source':
        return cli_contract.MachineContractError(
            'The confirmation no longer matches a pending MV source index batch. Run bootstrap-source-index with its original inputs and strategy.',
            code_name='MV_SOURCE_INDEX_RETRY_CONFIRMATION_STALE',
            suggested_action='refresh_mv_source_index_bootstrap',
        )
    return cli_contract.MachineContractError(
        'The confirmation no longer matches a pending MV history batch. Run bootstrap-rag with its original inputs and strategy.',
        code_name='MV_RAG_RETRY_CONFIRMATION_STALE', suggested_action='refresh_mv_rag_bootstrap',
    )


def bootstrap(runtime, kind: str, *, seed_jsonl=(), prune=True, execution='sync', embedding_source=None,
              retry_token='') -> dict:
    """Resume durable MV batches, publishing only after all inputs pass validation."""
    batch = execution == 'gemini_batch'
    source = (embedding_source or runtime) if batch else runtime
    enabled = ((source.RAG_ENABLED if kind == 'history' else source.SOURCE_INDEX_ENABLED) if batch
               else (runtime.SYNC_RAG_ENABLED if kind == 'history' else runtime.SYNC_SOURCE_INDEX_ENABLED))
    if retry_token and (not enabled or not re.fullmatch(r'[0-9a-f]{64}', retry_token)):
        raise _stale_confirmation(kind)
    if not enabled:
        return {'enabled': False, 'status': 'disabled', 'prepared': False}
    if batch:
        source._require_batch_embedding_binding_for_retrieval()
    else:
        runtime._require_sync_embedding_binding_for_retrieval()
    snapshot = runtime.current_mv_sync_snapshot()
    settings = source.current_batch_embedding_settings() if batch else runtime.current_sync_embedding_settings()
    summary: dict[str, Any] = {'enabled': True, 'prepared': False, 'status': 'building',
        'scanned': 0, 'embedded': 0, 'upserted': 0, 'reused_embeddings': 0, 'pruned': 0,
        'checkpointed_embeddings': 0, 'resumed_embeddings': 0,
        'files_scanned': len({row.unit.file_rel_path for row in snapshot.selected_occurrences}),
        'scan_scope': 'mv_source_occurrences' if kind == 'source' else 'mv_reviewed_history'}
    records = source_records(snapshot)
    if kind == 'history':
        records, history = read_reviewed_history(snapshot, history_paths(runtime, seed_jsonl))
        summary.update(history)
        if history['status'] != 'ready':
            if retry_token:
                raise _stale_confirmation(kind)
            return summary
    directory = store_paths(_load_json(Path(runtime.TRANSLATOR_CONFIG)), runtime.TRANSLATOR_CONFIG,
                            execution=execution)[kind]
    store = JsonRagStore(directory) if kind == 'history' else JsonSourceIndexStore(directory)

    def build_adapter(*, single_attempt):
        if batch:
            return source.build_live_batch_embedding_adapter(settings, single_attempt=single_attempt)
        if settings.backend == embedding_runtime.BACKEND_GEMINI:
            runtime._require_gemini_api_key()
        return runtime.build_live_embedding_adapter(settings, single_attempt=single_attempt)

    with store.write_session('mv_bootstrap'):
        return _bootstrap_store(runtime, snapshot, settings, kind, records, summary, store, prune,
                                build_adapter=build_adapter, execution=execution, retry_token=retry_token)


def _bootstrap_store(runtime, snapshot, settings, kind, records, summary, store, prune, *,
                     build_adapter, execution, retry_token):
    started = phase_started = time.monotonic()
    failure_stage = 'store_load'
    batch_info = {}
    history = kind == 'history'
    preparation_started = False

    def enter_stage(name):
        nonlocal failure_stage, phase_started
        failure_stage, phase_started = name, time.monotonic()

    def failure_details(exc):
        now = time.monotonic()
        return dict(embedding_runtime.public_error_diagnostics(exc), failure_stage=failure_stage, **batch_info,
            phase_elapsed_seconds=round(now - phase_started, 3), elapsed_seconds=round(now - started, 3))

    def persist_unprepared(status, diagnostics):
        if not preparation_started:
            return
        try:
            store.set_metadata(mv_preparation={'status': status,
                'checkpointed_embeddings': summary['checkpointed_embeddings'], **diagnostics})
        except Exception as write_exc:
            # A disk error must not hide the original failure from CLI/JSON/GUI.
            summary['diagnostic_persistence_failed'] = True
            summary['diagnostic_write_exception'] = embedding_runtime.public_error_diagnostics(
                write_exc).get('exception_type', 'unknown')

    summary.update(store_dir=store.store_dir, scanned=len(records))
    try:
        store.load()
        enter_stage('store_identity')
        document_identity = settings.document_identity()
        data_file = Path(store.history_path if history else store.segments_path)
        replace_store = (
            not data_file.exists() or not store.embedding_compatibility(settings.query_identity()).compatible
        )
        previous_preparation = store.metadata.get('mv_preparation') or {}
        trusted_previous = (not replace_store and previous_preparation.get('status') == 'ready'
            and previous_preparation.get('data_sha256') == hashlib.sha256(data_file.read_bytes()).hexdigest())
        previous = store.history if history else store.segments
        upsert = store.upsert_history if history else store.upsert_segments
        remove = store.delete_history if history else store.delete_segments
        id_key = 'memory_id' if history else 'source_id'
        summary['history_records_before'] = len(previous)
        expected = material_identity(snapshot)
        enter_stage('checkpoint_load')
        checkpoint_path = Path(store.store_dir) / 'mv_embedding_checkpoint.jsonl'
        checkpoint_binding = digest_json({'kind': kind, 'binding': source_binding(snapshot),
            'source_root': snapshot.project.project_root, 'target_root': snapshot.project.localization_root,
            'embedding_identity': document_identity.to_dict(),
            'history_inputs': summary.get('input_files', {}),
            'history_selection': snapshot.reviewed_history_selection if history else None})
        request_identity = settings.request_identity(
            embedding_runtime.semantic_task_type(settings.native_document_task_type))
        recovery = SyncRagRecovery(
            digest_json([checkpoint_binding, execution, request_identity.fingerprint, settings.timeout_seconds]),
            retry_token=retry_token,
        )
        checkpoint = SyncRagEmbeddingCheckpoint(
            checkpoint_path, checkpoint_binding, settings.output_dimension, recovery=recovery, scope_dispatch=True)
        enter_stage('checkpoint_selection')
        ready, pending, preserved = [], [], []
        fingerprints = {record[id_key]: digest_json(record) for record in records}
        for record in records:
            existing = previous.get(record[id_key]) or {}
            cached = checkpoint.get(record[id_key], fingerprints[record[id_key]])
            if (trusted_previous and existing.get('source_checksum') == record['source_checksum']
                    and len(existing.get('embedding') or []) == settings.output_dimension
                    and existing.get('embedding_metadata') == {
                        'embedding_model': settings.model, 'embedding_task_type': settings.native_document_task_type,
                        'embedding_dim': settings.output_dimension}):
                ready.append({**record, 'embedding': existing['embedding'],
                              'embedding_metadata': existing.get('embedding_metadata', {})})
                summary['reused_embeddings'] += 1
                if cached is None:
                    preserved.append({'id': record[id_key], 'fingerprint': fingerprints[record[id_key]],
                                      'embedding': existing['embedding']})
            elif cached is not None:
                ready.append({**record, 'embedding': cached, 'embedding_metadata': {
                    'embedding_model': settings.model, 'embedding_task_type': settings.native_document_task_type,
                    'embedding_dim': settings.output_dimension}})
                summary['reused_embeddings'] += 1
                summary['resumed_embeddings'] += 1
            else:
                pending.append(record)
        enter_stage('checkpoint_save')
        checkpoint.save(preserved)
        summary['checkpointed_embeddings'] = len(ready)
        enter_stage('metadata_write')
        store.set_metadata(mv_preparation={'status': 'building'})
        preparation_started = True
        summary['embedding_pending'] = len(pending)
        print(f"MV context preparation: {len(records)} segments, "
              f"{summary['reused_embeddings']} reused, {len(pending)} pending.", flush=True)
        print(f"MV context checkpoint progress: {summary['checkpointed_embeddings']}/{len(records)} saved, "
              f"{summary['resumed_embeddings']} resumed.", flush=True)
        for start in range(0, len(pending), 16):
            batch = pending[start:start + 16]
            batch_info = {'batch_start': start + 1, 'batch_end': start + len(batch),
                          'batch_total': len(pending)}
            enter_stage('material_validation')
            require_material_fresh(expected, live_material_identity(snapshot,
                _load_json(Path(runtime.TRANSLATOR_CONFIG)), runtime.TRANSLATOR_CONFIG))
            enter_stage('embedding_request')
            print(f"MV context embedding batch: {start + 1}-{start + len(batch)}/{len(pending)}.", flush=True)
            request = EmbeddingBatchRequest(request_identity, tuple(row['source_text'] for row in batch),
                                            settings.timeout_seconds)
            before = checkpoint.replayed_embeddings
            vectors = checkpoint.receive_batch(request, build_adapter, record_fingerprints=[
                (row[id_key], fingerprints[row[id_key]]) for row in batch])
            replayed = checkpoint.replayed_embeddings - before
            completed = [
                {**row, 'embedding': vector, 'embedding_metadata': {
                    'embedding_model': settings.model, 'embedding_task_type': settings.native_document_task_type,
                    'embedding_dim': settings.output_dimension}}
                for row, vector in zip(batch, vectors)
            ]
            summary['embedded'] += len(completed) - replayed
            summary['resumed_embeddings'] += replayed
            summary['reused_embeddings'] += replayed
            enter_stage('checkpoint_save')
            checkpoint.save([{'id': row[id_key], 'fingerprint': fingerprints[row[id_key]],
                              'embedding': row['embedding']} for row in completed])
            ready.extend(completed)
            summary['checkpointed_embeddings'] += len(completed)
            print(f"MV context embedding progress: {start + len(batch)}/{len(pending)}", flush=True)
            print(f"MV context checkpoint progress: {summary['checkpointed_embeddings']}/{len(records)} saved, "
                  f"{summary['resumed_embeddings']} resumed.", flush=True)
        batch_info = {}
        if retry_token and not recovery.matched:
            raise SyncRagStaleConfirmation()
        checkpoint.require_no_dispatch()
        enter_stage('material_validation')
        print('MV context validation started.', flush=True)
        require_material_fresh(expected, live_material_identity(snapshot,
            _load_json(Path(runtime.TRANSLATOR_CONFIG)), runtime.TRANSLATOR_CONFIG))
        for path, digest in summary.get('input_files', {}).items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise ValueError('MV reviewed history changed during bootstrap.')
        enter_stage('store_write')
        print('MV context persistence started.', flush=True)
        stale = set(previous) - {row[id_key] for row in ready}
        summary['stale_count'] = len(stale)
        if replace_store and history:
            summary['upserted'] = store.replace_history_for_identity(
                ready, identity=document_identity, metadata={'mv_preparation': {'status': 'building'}})
        else:
            if replace_store:
                store.rebuild_document_identity(document_identity)
            summary['upserted'] = upsert(ready)
            if prune and stale and not replace_store:
                summary['pruned'] = remove(stale)
        binding = source_binding(snapshot)
        preparation = {'status': 'ready', 'kind': kind, 'binding': binding,
            'binding_digest': digest_json(binding), 'record_count': len(records),
            'data_sha256': hashlib.sha256(data_file.read_bytes()).hexdigest(),
            'history_inputs': summary.get('input_files', {}),
            **({'history_selection': snapshot.reviewed_history_selection} if kind == 'history' else {})}
        enter_stage('metadata_write')
        store.set_metadata(mv_preparation=preparation)
        summary.update(prepared=True, status='ready', current_records=len(records),
            history_records_after=len(store.history if kind == 'history' else store.segments))
        print(f'MV context preparation complete: {len(records)} segments.', flush=True)
    except SyncRagStaleConfirmation as exc:
        raise _stale_confirmation(kind) from exc
    except SyncRagUnknownOutcome as exc:
        diagnostics = failure_details(exc.__cause__) if exc.__cause__ is not None else dict(batch_info)
        diagnostics['retryable'] = False
        if exc.receipt_save_failed:
            diagnostics['failure_stage'] = 'receipt_save'
        summary.update(status='outcome_unknown', unknown_batches=1, confirmation_token=exc.confirmation_token,
                       error=str(exc), **diagnostics)
        if not history:
            persist_unprepared('outcome_unknown', diagnostics)
    except SyncRagRetryDeferred as exc:
        if not recovery.matched:
            raise _stale_confirmation(kind) from exc
        summary.update(status='resume_required', **batch_info)
    except Exception as exc:
        diagnostics = failure_details(exc)
        if isinstance(exc, SyncRagInvalidResponse):
            diagnostics.update(failure_stage='embedding_response_validation', failure_reason='saved_response_invalid',
                               receipt_name=exc.receipt_name)
        elif isinstance(exc, SyncRagDispatchScopeChanged):
            diagnostics.update(failure_reason='outstanding_dispatch_scope_changed')
        summary.update(status='failed', error=diagnostics.get('failure_reason') or 'context_prepare_failed', **diagnostics)
        persist_unprepared('failed', diagnostics)
    else:
        try:
            checkpoint.clear_published(checkpoint_path)
        except OSError:
            print('Warning: completed MV embedding checkpoint could not be removed.', flush=True)
    return summary


def _load_and_validate_store(
    snapshot,
    directory,
    settings,
    kind: str,
    *,
    enabled: bool = True,
    load_records: bool = False,
) -> tuple[dict[str, Any], _SessionStoreEntry | None]:
    """Validate an MV store in a single streaming pass; optionally return a read-only view."""
    result: dict[str, Any] = {
        'enabled': bool(enabled),
        'prepared': False,
        'store_dir': str(directory),
        'record_count': None,
    }
    if not enabled:
        return {**result, 'status': 'disabled', 'reason': 'disabled'}, None
    meta, data, journal = _store_files(directory, kind)
    if journal.exists():
        return {**result, 'status': 'stale', 'reason': 'preparation_changed'}, None
    if not meta.is_file():
        return {**result, 'status': 'missing', 'reason': 'missing_store'}, None
    try:
        meta_sig_before = _file_sig(meta) if load_records else None
        meta_bytes_before = meta.read_bytes()
        meta_sha256 = hashlib.sha256(meta_bytes_before).hexdigest()
        metadata = json.loads(
            meta_bytes_before.decode('utf-8-sig'),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
        if not isinstance(metadata, dict):
            return {**result, 'status': 'failed', 'reason': 'store_unreadable'}, None
        state = metadata.get('mv_preparation') or {}
        if state.get('status') != 'ready':
            return {**result, 'status': 'failed' if state.get('status') == 'failed' else 'missing',
                    'reason': 'preparation_not_complete'}, None
        if not data.is_file():
            return {**result, 'status': 'missing', 'reason': 'missing_store'}, None
        if state.get('binding_digest') != digest_json(state.get('binding')):
            return {**result, 'status': 'failed', 'reason': 'store_binding_changed'}, None
        if state.get('kind') != kind or state.get('binding') != source_binding(snapshot):
            return {**result, 'status': 'stale', 'reason': 'source_material_changed'}, None
        if kind == 'history' and state.get('history_selection') != snapshot.reviewed_history_selection:
            return {**result, 'status': 'stale', 'reason': 'reviewed_history_selection_changed'}, None
        history_inputs = dict(state.get('history_inputs') or {})
        history_input_sigs: dict[str, tuple[int, int, int, int] | None] = {}
        for path, digest in history_inputs.items():
            input_path = Path(path)
            if not input_path.is_file():
                return {**result, 'status': 'stale', 'reason': 'reviewed_history_changed'}, None
            if load_records:
                history_input_sigs[path] = _file_sig(input_path)
            if _file_sha256(input_path) != digest:
                return {**result, 'status': 'stale', 'reason': 'reviewed_history_changed'}, None
        compatibility = check_persisted_store_query_compatibility(
            metadata.get('embedding_identity'), settings.query_identity(),
        )
        if not compatibility.compatible:
            return {**result, 'status': 'incompatible', 'reason': 'rebuild_store',
                    'embedding_compatibility': compatibility.to_dict()}, None

        data_sig_before = _file_sig(data) if load_records else None
        binding_digest = state['binding_digest']
        id_key = 'memory_id' if kind == 'history' else 'source_id'
        filtered_records: dict[str, dict[str, Any]] | None = {} if load_records else None
        count = 0
        sha = hashlib.sha256()
        with open(data, 'rb') as handle:
            first_line = True
            for raw_line in handle:
                sha.update(raw_line)
                line_bytes = raw_line
                if first_line:
                    first_line = False
                    if line_bytes.startswith(b'\xef\xbb\xbf'):
                        line_bytes = line_bytes[3:]
                text = line_bytes.decode('utf-8').strip()
                if not text:
                    continue
                row = json.loads(text)
                if row.get('mv_source_binding') == binding_digest:
                    count += 1
                    if filtered_records is not None:
                        record_id = row.get(id_key)
                        if record_id:
                            filtered_records[record_id] = row
        data_sha256 = sha.hexdigest()
        if data_sha256 != state.get('data_sha256'):
            return {**result, 'status': 'failed', 'reason': 'store_records_changed'}, None
        if count != state.get('record_count'):
            return {**result, 'status': 'failed', 'reason': 'store_records_incomplete'}, None
        if load_records:
            if (
                journal.exists()
                or _file_sig(meta) != meta_sig_before
                or _file_sig(data) != data_sig_before
                or meta.read_bytes() != meta_bytes_before
            ):
                return {**result, 'status': 'stale', 'reason': 'preparation_changed'}, None
            if kind == 'history':
                for path, expected_sig in history_input_sigs.items():
                    if _file_sig(Path(path)) != expected_sig:
                        return {**result, 'status': 'stale', 'reason': 'reviewed_history_changed'}, None

        stats = {
            **result,
            'prepared': True,
            'status': 'ready',
            'reason': '',
            'record_count': count,
            'data_sha256': state['data_sha256'],
            'binding_digest': binding_digest,
            'embedding_compatibility': compatibility.to_dict(),
        }
        if not load_records or count == 0:
            return stats, None

        view = JsonRagStore(directory) if kind == 'history' else JsonSourceIndexStore(directory)
        view.metadata = metadata
        if kind == 'history':
            view.history = filtered_records if filtered_records is not None else {}
        else:
            view.segments = filtered_records if filtered_records is not None else {}
        view._search_cache = {}
        view._loaded = True
        view._disk_snapshot = (
            (meta_sig_before[0], meta_sig_before[2]) if meta_sig_before else None,
            (data_sig_before[0], data_sig_before[2]) if data_sig_before else None,
        )
        if kind == 'history':
            view._history_search_bundle()
        else:
            view._segment_search_bundle(
                embedding_model=settings.model,
                embedding_task_type=settings.native_document_task_type,
                embedding_dim=settings.output_dimension,
            )
        entry = _SessionStoreEntry(
            kind=kind,
            directory=str(directory),
            stats=dict(stats),
            view=view,
            meta_path=meta,
            data_path=data,
            journal_path=journal,
            meta_sha256=meta_sha256,
            data_sha256=data_sha256,
            meta_sig=meta_sig_before,
            data_sig=data_sig_before,
            history_inputs=history_inputs,
            history_input_sigs=history_input_sigs,
            settings_key=_store_settings_key(settings),
            binding_digest=binding_digest,
            load_elapsed_seconds=0.0,
        )
        return stats, entry
    except (OSError, ValueError, TypeError, AttributeError):
        return {**result, 'status': 'failed', 'reason': 'store_unreadable'}, None


def inspect_store(snapshot, directory, settings, kind: str, *, enabled=True) -> dict:
    """Read preparation status without writes or provider calls.

    History pins the configured corpus selection separately from its explicit
    seed inputs. A missing selection binding is stale, including seed-only
    stores, rather than inferring approval from the previous input file list.
    """
    stats, _entry = _load_and_validate_store(
        snapshot, directory, settings, kind, enabled=enabled, load_records=False,
    )
    return stats


def _build_mv_query_text(target_items, target_summary: dict, occurrence_by_id: dict) -> str:
    """Focus embedding query on narrative/choice lines when a chunk mixes menus and story."""
    from engine_adapters.mv_context_evidence import (
        NARRATIVE_ROLES,
        classify_mv_occurrence,
        mv_visible_text_key,
    )
    from engine_adapters.rpgmaker_mv_fields import DISPLAY_ROLES

    has_narrative = bool(target_summary.get('has_narrative_targets', True))
    filtered_items = []
    for item in target_items or []:
        row = None
        if isinstance(item, dict):
            item_id = str(item.get('id') or '')
            row = occurrence_by_id.get(item_id)
            meta = row.unit.metadata if row is not None else (item.get('metadata') or item)
            raw_text = str((row.unit.source_text if row is not None else (item.get('text') or item.get('source'))) or '')
        else:
            meta = getattr(item, 'metadata', None) or {}
            raw_text = str(getattr(item, 'source_text', None) or getattr(item, 'text', '') or '')
        mv_ctx = meta.get('mv_context_evidence') or meta.get('mv_context') or {}
        role = str(mv_ctx.get('content_role') or meta.get('mv_content_role') or '')
        if role not in {'narrative', 'menu', 'title', 'choice', 'display'}:
            role = classify_mv_occurrence(row if row is not None else item)
        if has_narrative and role not in NARRATIVE_ROLES:
            continue
        text_role = str(meta.get('mv_text_role') or '')
        visible_text, _ = mv_visible_text_key(
            raw_text,
            message_styles=bool(meta.get('mv_message_styles', False)),
            text_role=text_role if text_role in DISPLAY_ROLES else '',
        )
        text_for_query = visible_text or raw_text
        if isinstance(item, dict):
            filtered_items.append({**item, 'text': text_for_query})
        else:
            filtered_items.append(text_for_query)
    if not filtered_items:
        return advanced_context.build_source_only_query_text(target_items)
    return advanced_context.build_source_only_query_text(filtered_items)


def _apply_source_char_budget(hits: list[dict], char_limit: int, char_budget: int) -> tuple[list[dict], int, int]:
    """Enforce per-hit and aggregate source-context character budgets after MV filtering."""
    from context_engine.rag_memory import truncate_text

    remaining = max(0, int(char_budget or 0))
    bounded = remaining > 0
    per_hit_limit = int(char_limit or 0)
    truncated_count = 0
    total_chars = 0
    shaped: list[dict] = []
    for hit in hits:
        if bounded and remaining <= 0:
            break
        source_text = str(hit.get('source_text') or '')
        effective_limit = per_hit_limit
        if bounded:
            effective_limit = min(effective_limit, remaining) if effective_limit > 0 else remaining
        trimmed = truncate_text(source_text, effective_limit)
        was_truncated = trimmed != source_text
        if was_truncated:
            truncated_count += 1
        total_chars += len(trimmed)
        if bounded:
            remaining = max(0, remaining - len(trimmed))
        shaped.append({**hit, 'source_text': trimmed, 'source_text_truncated': was_truncated})
    return shaped, truncated_count, total_chars


def _run_mv_search(
    runtime,
    view,
    vector,
    settings,
    query: str,
    kind: str,
    *,
    batch: bool,
    snapshot=None,
    target_items=None,
    occurrence_by_id: dict | None = None,
    target_summary: dict | None = None,
):
    from engine_adapters.mv_context_evidence import mv_scope_diagnostics, postprocess_mv_hits, summarize_target_metadata

    occ_map = occurrence_by_id
    if occ_map is None and snapshot is not None:
        occ_map = _enriched_occurrence_map(snapshot)
    summary = target_summary if target_summary is not None else summarize_target_metadata(target_items or [], occ_map)
    context_meta = getattr(snapshot, 'context_metadata', None) if snapshot is not None else None
    act_order = context_meta.act_order if context_meta is not None else ()

    if kind == 'history':
        top_k = runtime.RAG_TOP_K_HISTORY if batch else runtime.SYNC_RAG_TOP_K_HISTORY
        min_sim = runtime.RAG_MIN_SIMILARITY if batch else runtime.SYNC_RAG_MIN_SIMILARITY
        char_limit = runtime.RAG_HISTORY_CHAR_LIMIT if batch else runtime.SYNC_RAG_HISTORY_CHAR_LIMIT
        candidate_top_k = max(top_k * 6, top_k + 20) if top_k > 0 else top_k
        raw_hits, diagnostics = advanced_context.retrieve_history_hits_compatible(
            view, vector, settings.query_identity(),
            top_k=candidate_top_k,
            min_similarity=min_sim,
            char_limit=char_limit,
            query_text=query,
        )
        if diagnostics.get('reason') == 'rebuild_store':
            return [], diagnostics
        kept_hits, mv_diag = postprocess_mv_hits(
            raw_hits, summary, occurrence_by_id=occ_map, act_order=act_order, top_k=top_k,
        )
        return kept_hits, {**diagnostics, 'hit_count': len(kept_hits), 'mv_context_diagnostics': mv_diag}

    top_k = runtime.SOURCE_INDEX_TOP_K if batch else runtime.SYNC_SOURCE_INDEX_TOP_K
    min_sim = runtime.SOURCE_INDEX_MIN_SIMILARITY if batch else runtime.SYNC_SOURCE_INDEX_MIN_SIMILARITY
    char_limit = runtime.SOURCE_INDEX_CHAR_LIMIT if batch else runtime.SYNC_SOURCE_INDEX_CHAR_LIMIT
    char_budget = runtime.get_source_index_char_budget() if batch else runtime.get_sync_source_index_char_budget()
    candidate_top_k = max(top_k * 6, top_k + 20) if top_k > 0 else top_k
    if top_k > 0:
        candidate_top_k += len(target_items or ())
    raw_hits, diagnostics = advanced_context.retrieve_source_hits_compatible(
        view, vector, settings.query_identity(),
        top_k=candidate_top_k,
        min_similarity=min_sim,
        char_limit=0,
        query_text=query,
        embedding_model=settings.model, embedding_task_type=settings.native_document_task_type,
        embedding_dim=settings.output_dimension,
        char_budget=0,
    )
    if diagnostics.get('reason') == 'rebuild_store':
        return [], diagnostics
    kept_hits, mv_diag = postprocess_mv_hits(
        raw_hits, summary, occurrence_by_id=occ_map, act_order=act_order, top_k=top_k,
    )
    budgeted_hits, truncated_count, total_chars = _apply_source_char_budget(kept_hits, char_limit, char_budget)
    try:
        normalized_budget = max(0, int(char_budget or 0))
    except (TypeError, ValueError):
        normalized_budget = 0
    if len(budgeted_hits) != len(kept_hits):
        mv_diag.update(mv_scope_diagnostics(budgeted_hits))
    return budgeted_hits, {
        **diagnostics,
        'hit_count': len(budgeted_hits),
        'truncated_count': truncated_count,
        'source_context_chars': total_chars,
        'source_context_char_budget': normalized_budget,
        'source_context_budget_dropped_count': len(kept_hits) - len(budgeted_hits),
        'source_context_budget_exhausted': bool(normalized_budget and total_chars >= normalized_budget),
        'mv_context_diagnostics': mv_diag,
    }


def retrieve(
    runtime,
    snapshot,
    target_items,
    kind: str,
    *,
    execution='sync',
    config_file=None,
    query_embedder=None,
    session: MvPlanRetrievalSession | None = None,
):
    """Gate material and embedding identity before using shared ranked retrieval."""
    from engine_adapters.mv_context_evidence import MENU_NOISE_ROLES, summarize_target_metadata

    batch = execution == 'gemini_batch'
    config_file = config_file or runtime.TRANSLATOR_CONFIG
    if session is not None:
        session._assert_binding(snapshot, execution, config_file)
    settings = runtime.current_batch_embedding_settings() if batch else runtime.current_sync_embedding_settings()
    enabled = ((runtime.RAG_ENABLED if kind == 'history' else runtime.SOURCE_INDEX_ENABLED) if batch
               else (runtime.SYNC_RAG_ENABLED if kind == 'history' else runtime.SYNC_SOURCE_INDEX_ENABLED))
    directory = store_paths(_load_json(Path(config_file)), config_file, execution=execution)[kind]
    provider_diag = advanced_context.embedding_provider_diagnostics(settings)
    occurrence_by_id = session.occurrence_map() if session is not None else _enriched_occurrence_map(snapshot)
    target_summary = summarize_target_metadata(target_items, occurrence_by_id)
    roles = target_summary['target_roles']
    if enabled and roles and MENU_NOISE_ROLES.issuperset(roles):
        return [], {'enabled': True, 'reason': 'menu_or_title', 'hit_count': 0,
                    'embedding_provider': provider_diag, 'source_context_chars': 0}
    if session is not None:
        slot = session.get_store_entry(kind, snapshot, directory, settings, enabled=enabled)
        stats = {**slot.stats, 'embedding_provider': provider_diag}
        if not stats['prepared'] or not stats['record_count']:
            if stats['prepared']:
                stats['reason'] = 'prepared_empty_store'
            return [], stats
        entry = slot.entry
        try:
            query = _build_mv_query_text(target_items, target_summary, occurrence_by_id)
            if not query:
                return [], {**stats, 'reason': 'empty_query'}
            vector = session.embed_query(
                runtime, snapshot, query, settings, batch=batch,
                config_file=config_file, query_embedder=query_embedder,
            )
            t_search = time.monotonic()
            hits, diagnostics = _run_mv_search(
                runtime, entry.view, vector, settings, query, kind, batch=batch,
                snapshot=snapshot, target_items=target_items,
                occurrence_by_id=occurrence_by_id, target_summary=target_summary,
            )
            session.record_search(kind, time.monotonic() - t_search, len(hits))
            return hits, {**stats, **diagnostics, 'reason': '' if hits else 'zero_hits'}
        except (SyncRunError, MvPlanPreparationDriftError):
            raise
        except Exception as exc:
            return [], {**stats, 'status': 'failed', 'reason': 'retrieval_failed',
                        **embedding_runtime.public_error_diagnostics(exc)}

    stats, entry = _load_and_validate_store(snapshot, directory, settings, kind, enabled=enabled, load_records=True)
    stats['embedding_provider'] = provider_diag
    if not stats['prepared'] or not stats['record_count'] or entry is None:
        if stats['prepared']:
            stats['reason'] = 'prepared_empty_store'
        return [], stats
    try:
        query = _build_mv_query_text(target_items, target_summary, occurrence_by_id)
        if not query:
            return [], {**stats, 'reason': 'empty_query'}
        expected = material_identity(snapshot)
        require_material_fresh(expected, live_material_identity(snapshot, _load_json(Path(config_file)), config_file))
        if query_embedder is not None:
            vector = query_embedder(query)
        elif batch:
            vector = runtime.embed_query_text(query)
        else:
            vector = runtime.embed_sync_query_text(query)
        require_material_fresh(expected, live_material_identity(snapshot, _load_json(Path(config_file)), config_file))
        hits, diagnostics = _run_mv_search(
            runtime, entry.view, vector, settings, query, kind, batch=batch,
            snapshot=snapshot, target_items=target_items,
            occurrence_by_id=occurrence_by_id, target_summary=target_summary,
        )
        return hits, {**stats, **diagnostics, 'reason': '' if hits else 'zero_hits'}
    except (SyncRunError, MvPlanPreparationDriftError):
        raise
    except Exception as exc:
        return [], {**stats, 'status': 'failed', 'reason': 'retrieval_failed',
                    **embedding_runtime.public_error_diagnostics(exc)}
