"""Local mock-server concurrency benchmark for keyword & MV durable Sync (#737).

Compares ``max_in_flight`` = 1, 2, 4 against a local ``ThreadingHTTPServer``
without calling any paid API. Reports throughput, P50/P95 request latency,
429 rate-limit count, error rate, retries, peak Python memory, and thread
counts. Real-provider traffic must be validated separately; linear speedup is
never assumed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import statistics
import sys
import threading
import time
import tracemalloc
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution.sync_concurrency import SharedConcurrencyGate  # noqa: E402
from providers.openai_compatible_sync_backend import OpenAICompatibleSyncBackend  # noqa: E402
from providers.sync_model_backend import SyncBackendError, SyncGenerationRequest  # noqa: E402


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def _start_mock_server(
    *,
    latency_ms: float = 25.0,
    rate_limit_every: int = 0,
) -> tuple[ThreadingHTTPServer, dict[str, int]]:
    lock = threading.Lock()
    stats = {"requests": 0, "rate_limited": 0, "errors": 0, "active": 0, "peak_active": 0}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            with lock:
                stats["requests"] += 1
                seq = stats["requests"]
                stats["active"] += 1
                if stats["active"] > stats["peak_active"]:
                    stats["peak_active"] = stats["active"]
                should_429 = rate_limit_every > 0 and seq % rate_limit_every == 0
            try:
                time.sleep(latency_ms / 1000.0)
                if should_429:
                    with lock:
                        stats["rate_limited"] += 1
                    body = json.dumps({"error": {"message": "rate limited"}}).encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "0.05")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                payload = {
                    "id": f"bench-{seq}",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps({"translations": [{"id": f"i{seq}", "translation": "ok"}]}),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
            finally:
                with lock:
                    stats["active"] -= 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    return server, stats


def benchmark_level(
    *,
    concurrency: int,
    total_requests: int = 12,
    latency_ms: float = 25.0,
    rate_limit_every: int = 0,
) -> dict[str, Any]:
    """Run one bounded concurrency level against a local mock HTTP server."""
    server, stats = _start_mock_server(
        latency_ms=latency_ms,
        rate_limit_every=rate_limit_every,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{int(server.server_address[1])}/v1"
    gate = SharedConcurrencyGate(concurrency, base_cooldown_seconds=0.05, cap_cooldown_seconds=0.2)
    latencies_ms: list[float] = []
    retries = 0
    errors = 0
    peak_threads = threading.active_count()

    def _one(req_id: int) -> tuple[bool, float, str, float | None]:
        backend = OpenAICompatibleSyncBackend(
            provider="custom",
            base_url=base_url,
            credential_ref={"kind": "none"},
            structured_output_mode="json_object",
        )
        t0 = time.perf_counter()
        try:
            backend.generate(SyncGenerationRequest(model="mock-model", contents=f"item-{req_id}"))
            return True, (time.perf_counter() - t0) * 1000.0, "ok", None
        except SyncBackendError as exc:
            return False, (time.perf_counter() - t0) * 1000.0, exc.category, exc.retry_after_seconds

    tracemalloc.start()
    wall_start = time.perf_counter()
    try:
        queue: list[tuple[int, int]] = [(idx, 0) for idx in range(total_requests)]
        completed = 0
        futures: dict[Any, tuple[int, int]] = {}
        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="bench-sync") as pool:
            while queue or futures:
                while queue:
                    allowed, wait_s = gate.can_dispatch(len(futures))
                    if not allowed:
                        if not futures and wait_s > 0:
                            time.sleep(min(wait_s, 0.2))
                            continue
                        break
                    req_id, attempt = queue.pop(0)
                    fut = pool.submit(_one, req_id)
                    futures[fut] = (req_id, attempt)
                    gate.record_in_flight(len(futures))
                    peak_threads = max(peak_threads, threading.active_count())
                if not futures:
                    continue
                done, _pending = wait(tuple(futures), timeout=0.05, return_when=FIRST_COMPLETED)
                for fut in done:
                    req_id, attempt = futures.pop(fut)
                    ok, latency, category, retry_after = fut.result()
                    latencies_ms.append(latency)
                    if ok:
                        completed += 1
                        gate.on_success()
                    elif category == "rate_limit" and attempt < 2:
                        retries += 1
                        gate.on_rate_limit(retry_after)
                        queue.append((req_id, attempt + 1))
                    else:
                        errors += 1
                        gate.on_timeout_or_transient()
        wall_seconds = max(1e-6, time.perf_counter() - wall_start)
        _current_mem, peak_mem = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        server.shutdown()
        server.server_close()

    return {
        "max_in_flight": concurrency,
        "completed_requests": completed,
        "total_http_calls": stats["requests"],
        "peak_in_flight_observed": stats["peak_active"],
        "wall_seconds": round(wall_seconds, 4),
        "throughput_rps": round(completed / wall_seconds, 2),
        "p50_latency_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_latency_ms": round(_percentile(latencies_ms, 95.0), 2),
        "rate_limit_429_count": stats["rate_limited"],
        "retries": retries,
        "error_rate": round(errors / max(1, total_requests), 4),
        "peak_memory_kib": round(peak_mem / 1024.0, 1),
        "peak_threads": peak_threads,
        "gate_snapshot": gate.snapshot(),
    }


def run_benchmark(
    *,
    levels: tuple[int, ...] = (1, 2, 4),
    total_requests: int = 12,
    latency_ms: float = 25.0,
    rate_limit_every: int = 0,
) -> dict[str, Any]:
    """Compare multiple bounded concurrency caps on a local mock HTTP server."""
    return {
        "mode": "local_mock_simulation",
        "note": "Simulated local results only; linear speedup is not promised and real provider limits must be tested separately.",
        "total_requests": total_requests,
        "latency_ms": latency_ms,
        "rate_limit_every": rate_limit_every,
        "results": [
            benchmark_level(
                concurrency=level,
                total_requests=total_requests,
                latency_ms=latency_ms,
                rate_limit_every=rate_limit_every,
            )
            for level in levels
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--latency-ms", type=float, default=25.0)
    parser.add_argument("--rate-limit-every", type=int, default=0)
    args = parser.parse_args(argv)
    report = run_benchmark(
        total_requests=max(1, args.requests),
        latency_ms=max(1.0, args.latency_ms),
        rate_limit_every=max(0, args.rate_limit_every),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
