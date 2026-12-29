#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Offline benchmark comparing unshared MV Source Index retrieval vs plan-scoped session reuse.

Uses 100% original synthetic MV material and deterministic simulated unit vectors.
No private game data, credentials, or network/provider calls are used.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, redirect_stdout
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import tracemalloc
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine_adapters.coverage import build_review_template, default_coverage_review_path, digest_json  # noqa: E402
from engine_adapters.rpgmaker_mv import CORE_FILES  # noqa: E402
from execution import mv_preprocessing as mv  # noqa: E402
from execution.mv_sync import build_snapshot  # noqa: E402
import translator_runtime as runtime  # noqa: E402

try:
    _np: Any = importlib.import_module('numpy')
except ImportError:  # pragma: no cover
    _np = None


def _generate_unit_vectors(count: int, dim: int, seed: int) -> list[list[float]]:
    if _np is not None:
        rng = _np.random.default_rng(seed)
        mat = rng.standard_normal((count, dim), dtype=_np.float32)
        norms = _np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        mat = mat / norms
        # Round to 5 decimals so JSONL stays compact and fast to parse.
        return _np.round(mat, 5).tolist()
    rng = random.Random(seed)
    vectors: list[list[float]] = []
    for _ in range(count):
        raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        vectors.append([round(v / norm, 5) for v in raw])
    return vectors


def _process_peak_rss_mb() -> float:
    """Return process peak RSS (working set) in MiB without tracing overhead."""
    try:
        if sys.platform == 'win32':
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ('cb', wintypes.DWORD),
                    ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.K32GetProcessMemoryInfo.argtypes = (
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            )
            kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
            return 0.0
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage / (1024.0 * 1024.0 if sys.platform == 'darwin' else 1024.0)
    except Exception:
        return 0.0


def _build_synthetic_mv_project(
    root: Path,
    record_count: int,
    *,
    dim: int = 8,
    top_k: int = 4,
    min_similarity: float = 0.1,
) -> tuple[Path, dict[str, Any], Any]:
    source = root / 'source'
    target = root / 'target'
    (source / 'data').mkdir(parents=True, exist_ok=True)
    # Build minimal original Map001.json with a handful of events so snapshot discovery is fast.
    events: list[Any] = [None]
    sample_texts = min(max(record_count, 1), 64)
    event_list = []
    for idx in range(sample_texts):
        event_list.append({'code': 101, 'indent': 0, 'parameters': ['', 0, 0, 2]})
        event_list.append({'code': 401, 'indent': 0, 'parameters': [f'Synthetic lantern clue {idx}.']})
    event_list.append({'code': 0, 'indent': 0, 'parameters': []})
    events.append({
        'id': 1, 'name': 'EV001', 'note': '', 'x': 1, 'y': 1,
        'pages': [{
            'conditions': {
                'actorId': 1, 'actorValid': False, 'itemId': 1, 'itemValid': False,
                'selfSwitchCh': 'A', 'selfSwitchValid': False,
                'switch1Id': 1, 'switch1Valid': False, 'switch2Id': 1, 'switch2Valid': False,
                'variableId': 1, 'variableValid': False, 'variableValue': 0,
            },
            'directionFix': False, 'image': {'characterIndex': 0, 'characterName': '', 'direction': 2, 'pattern': 0, 'tileId': 0},
            'list': event_list, 'moveFrequency': 3, 'moveRoute': {'list': [{'code': 0}], 'repeat': True, 'skippable': False, 'wait': False},
            'moveSpeed': 3, 'moveType': 0, 'priorityType': 0, 'stepAnime': False, 'through': False, 'trigger': 0, 'walkAnime': True,
        }],
    })
    map_payload = {'autoplayBgm': False, 'autoplayBgs': False, 'data': [], 'displayName': '', 'events': events, 'height': 1, 'width': 1}
    (source / 'data' / 'Map001.json').write_text(json.dumps(map_payload, ensure_ascii=False), encoding='utf-8')
    (source / 'data' / 'CommonEvents.json').write_text('[null]', encoding='utf-8')
    (source / 'data' / 'Actors.json').write_text('[null]', encoding='utf-8')
    (source / 'data' / 'System.json').write_text(json.dumps({'gameTitle': 'Synthetic Bench', 'terms': {}}), encoding='utf-8')

    materials: dict[str, bytes] = {rel: f'// Synthetic marker: {rel}\n'.encode('utf-8') for rel in CORE_FILES}
    materials['js/rpg_core.js'] += b"Utils.RPGMAKER_NAME = 'MV';\n"
    materials['js/plugins.js'] = b'var $plugins = [{"name":"GALV_MessageStyles","status":true,"parameters":{}}];\n'
    materials['js/plugins/GALV_MessageStyles.js'] = b'// Synthetic inert plugin marker.\n'
    for rel, content in materials.items():
        path = source / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    shutil.copytree(source, target)
    window = root / 'approved-window.json'
    window.write_text(json.dumps({
        'schema_version': 1,
        'message_styles': True,
        'material_sha256': {rel: hashlib.sha256(content).hexdigest() for rel, content in materials.items()},
    }), encoding='utf-8')

    store_dir = root / 'source-index'
    config = {
        'engine': 'rpgmaker_mv',
        'game_root': str(target),
        'rpgmaker_mv': {
            'source_root': str(source),
            'support_window_file': str(window),
        },
        'prepare': {'enabled': False},
        'sync': {
            'backend': 'litellm',
            'model': 'openai/synthetic-bench-model',
            'rag': {
                'enabled': False,
                'embedding_backend': 'openai_compatible',
                'embedding_provider': 'openai',
                'embedding_model': 'synthetic-bench-embedding',
                'output_dimensionality': dim,
            },
            'source_index': {
                'enabled': True,
                'store_dir': str(store_dir),
                'top_k': top_k,
                'min_similarity': min_similarity,
                'char_limit': 220,
            },
            'story_memory': {'enabled': False},
            'project_analysis': {'inject_published_brief': False},
        },
    }
    config_file = root / 'translator_config.json'
    config_file.write_text(json.dumps(config), encoding='utf-8')
    snapshot = build_snapshot(config, config_file, require_review=False)
    review = build_review_template(snapshot.report)
    review.update(
        status='agent_reviewed',
        confirmed_at='2026-12-29T00:00:00Z',
        reviewer={'type': 'agent', 'id': 'synthetic-benchmark', 'tool': 'benchmark_mv_source_index'},
    )
    review_path = Path(default_coverage_review_path(target))
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(json.dumps(review), encoding='utf-8')
    snapshot = build_snapshot(config, config_file, require_review=True)
    return config_file, config, snapshot


def _write_synthetic_source_store(
    store_dir: Path,
    snapshot: Any,
    settings: Any,
    *,
    record_count: int,
    dim: int,
    seed: int,
) -> list[list[float]]:
    store_dir.mkdir(parents=True, exist_ok=True)
    binding = mv.source_binding(snapshot)
    binding_digest = digest_json(binding)
    vectors = _generate_unit_vectors(record_count, dim, seed)
    emb_meta = {
        'embedding_model': settings.model,
        'embedding_task_type': settings.native_document_task_type,
        'embedding_dim': settings.output_dimension,
    }
    data_path = store_dir / 'source_segments.jsonl'
    sha = hashlib.sha256()
    with open(data_path, 'wb') as handle:
        for idx in range(record_count):
            text = f'Synthetic passage line {idx} mentioning the brass astrolabe at watchtower {idx % 17}.'
            row = {
                'source_id': f'mv-bench-{idx:06d}',
                'occurrence_id': f'occ-bench-{idx:06d}',
                'engine': 'rpgmaker_mv',
                'file_rel_path': f'data/Map{(idx % 50) + 1:03d}.json',
                'json_path': ['events', (idx % 20) + 1, 'pages', 0, 'list', (idx % 10) + 1, 'parameters', 0],
                'source_text': text,
                'source_checksum': hashlib.sha256(text.encode('utf-8')).hexdigest(),
                'mv_source_binding': binding_digest,
                'embedding': vectors[idx],
                'embedding_metadata': emb_meta,
            }
            encoded = (json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8')
            handle.write(encoded)
            sha.update(encoded)
    metadata = {
        'schema_version': 2,
        'embedding_identity': settings.document_identity().to_dict(),
        'segment_count': record_count,
        'mv_preparation': {
            'status': 'ready',
            'kind': 'source',
            'binding': binding,
            'binding_digest': binding_digest,
            'record_count': record_count,
            'data_sha256': sha.hexdigest(),
            'history_inputs': {},
        },
    }
    (store_dir / 'source_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return vectors


def _canonical_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            'source_id': h.get('source_id', ''),
            'file_rel_path': h.get('file_rel_path', ''),
            'json_path': h.get('json_path'),
            'source_text': h.get('source_text', ''),
            'source_text_truncated': bool(h.get('source_text_truncated')),
            'score': float(h.get('score') or 0.0),
        }
        for h in hits
    ]


def _hits_equal(left: list[dict[str, Any]], right: list[dict[str, Any]], *, tol: float = 1e-10) -> bool:
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if (
            a['source_id'] != b['source_id']
            or a['file_rel_path'] != b['file_rel_path']
            or a['json_path'] != b['json_path']
            or a['source_text'] != b['source_text']
            or a['source_text_truncated'] != b['source_text_truncated']
            or abs(a['score'] - b['score']) > tol
        ):
            return False
    return True


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def run_benchmark(
    *,
    records: int,
    groups: int,
    dim: int,
    top_k: int,
    min_similarity: float,
    baseline_groups: int,
    seed: int,
) -> dict[str, Any]:
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        config_file, config, snapshot = _build_synthetic_mv_project(
            tmp, records, dim=dim, top_k=top_k, min_similarity=min_similarity,
        )
        saved = runtime.snapshot_runtime_config()
        stack.callback(runtime.apply_runtime_config, saved)
        stack.enter_context(mock.patch.object(runtime, 'TRANSLATOR_CONFIG', str(config_file)))
        stack.enter_context(mock.patch.object(runtime, 'load_config'))
        stack.enter_context(mock.patch.object(runtime, 'LOG_DIR', str(tmp / 'logs')))
        with redirect_stdout(io.StringIO()):
            runtime.load_translator_settings(persist_corrected_game_root=False)
        settings = runtime.current_sync_embedding_settings()
        store_dir = Path(config['sync']['source_index']['store_dir'])
        doc_vectors = _write_synthetic_source_store(
            store_dir, snapshot, settings, record_count=records, dim=dim, seed=seed,
        )
        rng = random.Random(seed + 1)
        query_vectors = [list(doc_vectors[rng.randrange(records)]) for _ in range(groups)]
        query_items = [[{'text': f'Synthetic query group {idx}.'}] for idx in range(groups)]

        actual_baseline_groups = min(max(baseline_groups, 0), groups)
        baseline_hits: list[list[dict[str, Any]]] = []
        baseline_stats: list[dict[str, Any]] = []
        baseline_latencies: list[float] = []
        baseline_peak_mb = 0.0
        baseline_source_loads = 0

        use_tracemalloc = records <= 5000
        if actual_baseline_groups > 0:
            if use_tracemalloc:
                tracemalloc.start()
            with redirect_stdout(io.StringIO()):
                for idx in range(actual_baseline_groups):
                    t0 = time.perf_counter()
                    hits, stats = mv.retrieve(
                        runtime, snapshot, query_items[idx], 'source',
                        execution='sync', config_file=config_file,
                        query_embedder=lambda _q, v=query_vectors[idx]: v,
                        session=None,
                    )
                    baseline_latencies.append(time.perf_counter() - t0)
                    baseline_source_loads += 1
                    baseline_hits.append(_canonical_hits(hits))
                    baseline_stats.append({
                        'hit_count': stats.get('hit_count', 0),
                        'source_context_chars': stats.get('source_context_chars', 0),
                    })
            if use_tracemalloc:
                _cur, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                baseline_peak_mb = peak / (1024.0 * 1024.0)
            else:
                baseline_peak_mb = _process_peak_rss_mb()

        # Plan-scoped session benchmark (wall-clock measured without tracemalloc overhead).
        session_latencies: list[float] = []
        session_hits: list[list[dict[str, Any]]] = []
        session_stats: list[dict[str, Any]] = []
        if use_tracemalloc:
            tracemalloc.start()
        t_total_start = time.perf_counter()
        with redirect_stdout(io.StringIO()):
            with mv.MvPlanRetrievalSession(snapshot, execution='sync', config_file=config_file) as session:
                for idx in range(groups):
                    t0 = time.perf_counter()
                    hits, stats = mv.retrieve(
                        runtime, snapshot, query_items[idx], 'source',
                        execution='sync', config_file=config_file,
                        query_embedder=lambda _q, v=query_vectors[idx]: v,
                        session=session,
                    )
                    session_latencies.append(time.perf_counter() - t0)
                    if not stats.get('prepared') or stats.get('status') != 'ready':
                        raise RuntimeError(f"Session retrieval failed for group {idx}")
                    session_hits.append(_canonical_hits(hits))
                    if idx < actual_baseline_groups:
                        session_stats.append({
                            'hit_count': stats.get('hit_count', 0),
                            'source_context_chars': stats.get('source_context_chars', 0),
                        })
                t_freeze = time.perf_counter()
                session.verify_before_freeze(config_file=config_file)
                freeze_seconds = time.perf_counter() - t_freeze
                metrics = session.metrics_snapshot()
        total_session_seconds = time.perf_counter() - t_total_start
        if use_tracemalloc:
            _cur, session_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            session_peak_mb = session_peak / (1024.0 * 1024.0)
        else:
            session_peak_mb = _process_peak_rss_mb()

        # Exclude the independent scalar replay from measured session time.
        # Even --baseline-groups 0 must verify every query and its ordering.
        scalar_matches = 0
        with (
            mock.patch('context_engine.rag_memory._np', None),
            mv.MvPlanRetrievalSession(snapshot, execution='sync', config_file=config_file) as session2,
        ):
            for idx in range(groups):
                hits2, stats2 = mv.retrieve(
                    runtime, snapshot, query_items[idx], 'source',
                    execution='sync', config_file=config_file,
                    query_embedder=lambda _q, v=query_vectors[idx]: v,
                    session=session2,
                )
                if stats2.get('prepared') and stats2.get('status') == 'ready' and session_hits[idx] == _canonical_hits(hits2):
                    scalar_matches += 1
            session2.verify_before_freeze(config_file=config_file)

        consistent = scalar_matches == groups and all(
            _hits_equal(baseline_hits[idx], session_hits[idx])
            and baseline_stats[idx] == session_stats[idx]
            for idx in range(actual_baseline_groups)
        )
        cold_seconds = session_latencies[0] if session_latencies else 0.0
        warm_latencies = session_latencies[1:] if len(session_latencies) > 1 else []
        baseline_mean = (sum(baseline_latencies) / len(baseline_latencies)) if baseline_latencies else 0.0
        warm_mean = (sum(warm_latencies) / len(warm_latencies)) if warm_latencies else 0.0
        store_file_mb = (store_dir / 'source_segments.jsonl').stat().st_size / (1024.0 * 1024.0)

        return {
            'records': records,
            'groups': groups,
            'dim': dim,
            'top_k': top_k,
            'min_similarity': min_similarity,
            'store_file_mb': round(store_file_mb, 2),
            'baseline_groups': actual_baseline_groups,
            'scalar_matches': scalar_matches,
            'baseline_source_loads': baseline_source_loads,
            'baseline_total_seconds': round(sum(baseline_latencies), 4),
            'baseline_mean_ms': round(baseline_mean * 1000.0, 2),
            'baseline_peak_mb': round(baseline_peak_mb, 2),
            'session_source_loads': int(metrics['loads'].get('source', 0)),
            'session_cache_hits': int(metrics['cache_hits'].get('source', 0)),
            'session_load_seconds': round(float(metrics['load_seconds']), 4),
            'session_cold_group_ms': round(cold_seconds * 1000.0, 2),
            'session_warm_total_seconds': round(sum(warm_latencies), 4),
            'session_warm_mean_ms': round(warm_mean * 1000.0, 2),
            'session_warm_p95_ms': round(_percentile(warm_latencies, 95.0) * 1000.0, 2),
            'session_freeze_seconds': round(freeze_seconds, 4),
            'session_total_seconds': round(total_session_seconds, 4),
            'session_peak_mb': round(session_peak_mb, 2),
            'speedup_vs_baseline_per_group': round(baseline_mean / warm_mean, 2) if warm_mean > 0 else None,
            'result_consistent': consistent,
            'peak_memory_mode': 'tracemalloc' if use_tracemalloc else 'process_peak_rss',
            'numpy_enabled': _np is not None,
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Offline benchmark for MV Source Index plan-scoped reuse (#741).',
    )
    parser.add_argument('--records', type=int, default=2000, help='Number of synthetic source records.')
    parser.add_argument('--groups', type=int, default=50, help='Number of query groups for session replay.')
    parser.add_argument('--dim', type=int, default=768, help='Simulated embedding vector dimension.')
    parser.add_argument('--top-k', type=int, default=4, help='Top-k results per query.')
    parser.add_argument('--min-similarity', type=float, default=0.1, help='Minimum cosine similarity threshold.')
    parser.add_argument('--baseline-groups', type=int, default=5, help='Groups measured with unshared session=None baseline.')
    parser.add_argument('--seed', type=int, default=42, help='Deterministic RNG seed.')
    parser.add_argument('--json', action='store_true', help='Emit machine-readable JSON output.')
    args = parser.parse_args()

    result = run_benchmark(
        records=max(1, args.records),
        groups=max(1, args.groups),
        dim=max(1, args.dim),
        top_k=max(1, args.top_k),
        min_similarity=args.min_similarity,
        baseline_groups=max(0, args.baseline_groups),
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print('# MV Source Index Benchmark (Offline Synthetic Data)')
        print()
        print('| Metric | Value |')
        print('|---|---|')
        for key, value in result.items():
            print(f'| `{key}` | `{value}` |')
    return 0 if result['result_consistent'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
