"""Local mock-server comparison for OpenAI-compatible reasoning_effort (#735).

Compares default (omitted ``reasoning_effort``) vs ``reasoning_effort="low"``
on a fixed original keyword sample without making any paid API calls. Real
provider verification must be scheduled separately.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from providers.openai_compatible_sync_backend import OpenAICompatibleSyncBackend  # noqa: E402
from providers.sync_model_backend import SyncGenerationRequest  # noqa: E402

DEFAULT_SAMPLE = REPO_ROOT / "tests" / "fixtures" / "keyword_reasoning_sample.json"


def _expected_terms_for_sample(items: list[dict[str, Any]]) -> list[str]:
    terms: list[str] = []
    for item in items:
        for term in item.get("expected_terms") or []:
            if isinstance(term, str) and term not in terms:
                terms.append(term)
    return terms


def _build_mock_server(
    items: list[dict[str, Any]],
    *,
    default_latency_ms: float = 45.0,
    low_latency_ms: float = 15.0,
) -> tuple[ThreadingHTTPServer, list[dict[str, Any]]]:
    recorded: list[dict[str, Any]] = []
    expected_all = _expected_terms_for_sample(items)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            effort = body.get("reasoning_effort")
            recorded.append({"has_reasoning_effort": "reasoning_effort" in body, "reasoning_effort": effort})
            if effort == "low":
                time.sleep(low_latency_ms / 1000.0)
                reasoning_tokens = 180
                completion_tokens = 320
                selected = expected_all
                retries_needed = False
            else:
                time.sleep(default_latency_ms / 1000.0)
                reasoning_tokens = 960
                completion_tokens = 1100
                selected = expected_all
                retries_needed = False

            candidates = [
                {
                    "source": term,
                    "suggested_target": term,
                    "category": "term",
                    "confidence": 0.9,
                    "evidence": "mock",
                    "source_item_ids": [
                        str(entry["id"])
                        for entry in items
                        if term in (entry.get("expected_terms") or [])
                    ],
                }
                for term in selected
            ]
            payload: dict[str, Any] = {
                "id": f"mock-{effort or 'default'}",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "candidates": candidates,
                                    "chunk_summary": "模拟对照样本摘要。",
                                    "summary_evidence_item_ids": [str(items[0]["id"])],
                                },
                                ensure_ascii=False,
                            ),
                            "reasoning_content": "simulated reasoning trace (never logged)",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 240,
                    "completion_tokens": completion_tokens,
                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                    "total_tokens": 240 + completion_tokens,
                },
                "_mock_retries_needed": retries_needed,
            }
            if effort is not None:
                payload["reasoning_effort"] = effort
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    return server, recorded


def run_comparison(
    sample_path: Path = DEFAULT_SAMPLE,
    *,
    model: str = "gpt-5-mini",
) -> dict[str, Any]:
    """Run default (omitted) vs ``low`` against a local mock OpenAI-compatible server."""
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    items = list(sample.get("items") or [])
    expected = {term.casefold() for term in _expected_terms_for_sample(items)}
    server, recorded = _build_mock_server(items)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = int(server.server_address[1])
    base_url = f"http://127.0.0.1:{port}/v1"

    results: dict[str, dict[str, Any]] = {}
    try:
        for label, effort in (("default_omitted", None), ("low", "low")):
            params: dict[str, Any] = {"temperature": 0.2}
            if effort is not None:
                params["reasoning_effort"] = effort
            backend = OpenAICompatibleSyncBackend(
                provider="custom",
                base_url=base_url,
                credential_ref={"kind": "none"},
                params=params,
                structured_output_mode="json_object",
            )
            request = SyncGenerationRequest(
                model=model,
                contents=json.dumps(items, ensure_ascii=False),
                config={
                    "system_instruction": "Extract keyword candidates as JSON.",
                    "response_mime_type": "application/json",
                },
            )
            started = time.perf_counter()
            response = backend.generate(request)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            parsed = response.parsed if isinstance(response.parsed, dict) else {}
            extracted = {
                str(row.get("source") or "").casefold()
                for row in (parsed.get("candidates") or [])
                if isinstance(row, dict)
            }
            hits = len(extracted & expected)
            missed = sorted(expected - extracted)
            precision = (hits / len(extracted)) if extracted else 0.0
            usage = response.usage_metadata or {}
            details = usage.get("completion_tokens_details") or {}
            results[label] = {
                "reasoning_effort_sent": effort,
                "elapsed_ms": round(elapsed_ms, 2),
                "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "candidate_count": len(extracted),
                "precision": round(precision, 4),
                "missed_terms": missed,
                "retries": 0,
                "verification_status": response.request_metadata.get(
                    "reasoning_effort_verification_status"
                ),
            }
    finally:
        server.shutdown()
        server.server_close()

    return {
        "mode": "local_mock_simulation",
        "note": "Simulated measurements only; real paid-API comparison must be scheduled separately.",
        "sample": str(sample_path),
        "request_assertions": recorded,
        "profiles": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--model", default="gpt-5-mini")
    args = parser.parse_args(argv)
    report = run_comparison(args.sample, model=args.model)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
