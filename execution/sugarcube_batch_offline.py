"""Local Gemini Batch packaging from immutable SugarCube requests."""

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from engine_adapters.project_config import SUGARCUBE_BATCH_MANIFEST_KIND as MANIFEST_KIND
from execution.sync_run_contracts import payload_sha256
from foundation.atomic_io import atomic_write_text
from providers import batch_cost_estimate
from quality_review.translation_plan import canonical_json, validate_plan_fingerprint


MANIFEST_NAME = "manifest.json"
# The dense SugarCube JSON prompts in the local pilot used around 2.4
# serialized characters per input token. This is an estimate, not a quota check.
CHARS_PER_INPUT_TOKEN = 2.4
MAX_INPUT_FILE_BYTES = 2_000_000_000


@dataclass(frozen=True)
class _Row:
    key: str
    expected_ids: list[str]
    encoded: bytes
    estimated_enqueued_tokens: int
    output_tokens_max: int


def make_row(request):
    """Translate field names only; preserve the frozen model-visible values."""
    if set(request.generation_config) != {"temperature", "max_output_tokens"}:
        raise ValueError("Unsupported frozen SugarCube generation settings for offline Batch.")
    generation = {
        "responseMimeType": "application/json",
        "responseJsonSchema": request.response_schema,
        "temperature": request.generation_config["temperature"],
        "maxOutputTokens": request.generation_config["max_output_tokens"],
    }
    payload = {
        "key": request.request_id,
        "request": {
            "systemInstruction": {"parts": [{"text": request.system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": request.user_prompt}]}],
            "generationConfig": generation,
        },
    }
    return _Row(
        request.request_id, list(request.expected_ids), (canonical_json(payload) + "\n").encode("utf-8"),
        # 2.4 is 12/5. Integer arithmetic avoids rounding at shard boundaries.
        (5 * request.capability_requirements["context_budget_tokens"] + 11) // 12,
        generation["maxOutputTokens"],
    )


def estimate_batch_cost(package, model, config):
    """Price estimated queue input and the sum of the frozen output limits."""
    totals = package.manifest["totals"]
    pricing = batch_cost_estimate.load_pricing_config(config)
    rates = batch_cost_estimate.resolve_model_pricing(model, pricing) or {}
    known = all(rates.get(key) for key in ("input_per_million", "output_per_million"))
    costs = [batch_cost_estimate.estimate_usage_cost(
        model, prompt_tokens=totals["estimated_enqueued_tokens"], output_tokens=output,
        pricing_config=pricing,
    ) if known else None for output in (0, totals["output_tokens_max"])]
    return {
        "status": "known" if known else "unknown",
        "reason": "" if known else "pricing_unavailable",
        "model": model, "strategy": "gemini_batch", "currency": pricing["currency"],
        "input_tokens": totals["estimated_enqueued_tokens"],
        "output_tokens_max": totals["output_tokens_max"],
        "estimated_cost_min": costs[0], "estimated_cost_max": costs[1],
        "pricing_version": pricing["version"],
        "pricing_source": batch_cost_estimate.pricing_source(model, config),
        "scope": "current_plan", "excluded": ["重试", "缓存"],
    }


def _split(rows: Iterable[_Row], max_requests: int, max_tokens: int):
    part, tokens, size = [], 0, 0
    for row in rows:
        if row.estimated_enqueued_tokens > max_tokens or len(row.encoded) > MAX_INPUT_FILE_BYTES:
            raise ValueError(
                f"SugarCube Batch request {row.key} exceeds the single-package limit. "
                "Adjust the package budget and rebuild."
            )
        if part and (len(part) == max_requests or tokens + row.estimated_enqueued_tokens > max_tokens
                     or size + len(row.encoded) > MAX_INPUT_FILE_BYTES):
            yield part
            part, tokens, size = [], 0, 0
        part.append(row)
        tokens += row.estimated_enqueued_tokens
        size += len(row.encoded)
    if part:
        yield part


@dataclass
class OfflineBatch:
    manifest: dict
    parts: list[bytes]

    def summary(self):
        """Expose counts and bytes without including request text or item IDs."""
        return {
            **self.manifest["totals"],
            "part_count": len(self.parts),
            "limits": self.manifest["limits"],
            "parts": [{k: v for k, v in part.items() if k != "requests"}
                      for part in self.manifest["parts"]],
        }


def build_offline_batch(plan_build, snapshot, context_fingerprints, *, retry_of=None):
    """Shard the frozen plan without regrouping any translation target."""
    settings = snapshot.settings
    limits = {"max_requests": settings.batch_max_requests,
              "max_enqueued_tokens": settings.batch_max_enqueued_tokens,
              "max_jsonl_bytes": MAX_INPUT_FILE_BYTES}
    parts, descriptions = [], []
    for ordinal, rows in enumerate(_split(
        map(make_row, plan_build.requests), limits["max_requests"], limits["max_enqueued_tokens"],
    ), start=1):
        content = b"".join(row.encoded for row in rows)
        parts.append(content)
        descriptions.append({
            "file": f"part-{ordinal:04d}.jsonl",
            "sha256": sha256(content).hexdigest(),
            "request_count": len(rows),
            "jsonl_bytes": len(content),
            "estimated_enqueued_tokens": sum(row.estimated_enqueued_tokens for row in rows),
            "output_tokens_max": sum(row.output_tokens_max for row in rows),
            "requests": [{"key": row.key, "expected_ids": row.expected_ids} for row in rows],
        })
    totals = {key: sum(part[key] for part in descriptions) for key in (
        "request_count", "jsonl_bytes", "estimated_enqueued_tokens", "output_tokens_max",
    )}
    manifest = {
        "kind": MANIFEST_KIND,
        "schema_version": 1,
        "source_identity": snapshot.sync.source_identity,
        "coverage_review": "confirmed" if not snapshot.review_error else "unconfirmed",
        "scope_sha256": payload_sha256(sorted(snapshot.sync.occurrences)),
        "context_fingerprints": context_fingerprints,
        "plan": plan_build.plan.to_dict(),
        "chars_per_input_token": CHARS_PER_INPUT_TOKEN,
        "limits": limits,
        "parts": descriptions,
        "totals": totals,
    }
    if retry_of is not None:
        manifest["retry_of"] = retry_of
    manifest["manifest_sha256"] = payload_sha256(manifest)
    return OfflineBatch(manifest, parts)


def write_offline_batch(package, output_dir):
    """Publish a new directory. Its manifest is the completion marker."""
    path = Path(output_dir).resolve()
    path.mkdir(parents=False, exist_ok=False)
    created = []
    try:
        for entry, data in zip(package.manifest["parts"], package.parts, strict=True):
            part = path / entry["file"]
            created.append(part)
            part.write_bytes(data)
        manifest_path = path / MANIFEST_NAME
        created.append(manifest_path)
        atomic_write_text(manifest_path, canonical_json(package.manifest) + "\n")
    except OSError:
        for entry in reversed(created):
            entry.unlink(missing_ok=True)
        path.rmdir()
        raise
    return manifest_path


def read_manifest(path):
    """Verify the immutable package index without consulting the live project."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Invalid SugarCube Batch manifest; rebuild the offline package.")
    checksum = manifest.get("manifest_sha256")
    if (manifest.get("kind") != MANIFEST_KIND or manifest.get("schema_version") != 1
            or checksum != payload_sha256({k: v for k, v in manifest.items() if k != "manifest_sha256"})):
        raise ValueError("Invalid SugarCube Batch manifest; rebuild the offline package.")
    return manifest


def verify_offline_batch(manifest_path, snapshot, *, retry_of=None, allow_output_change=False):
    """Reject stale scope or altered package artifacts before any future use."""
    path = Path(manifest_path).resolve()
    manifest = read_manifest(path)
    if manifest.get("retry_of") != retry_of:
        raise ValueError("SugarCube Batch retry belongs to another parent package.")
    if (snapshot.review_error or manifest["coverage_review"] != "confirmed"
            or not snapshot.sync.matches_source_identity(manifest["source_identity"],
                                                         allow_output_change=allow_output_change)
            or manifest["scope_sha256"] != payload_sha256(sorted(snapshot.sync.occurrences))):
        raise ValueError("SugarCube Batch source or reviewed scope changed; rebuild the offline package.")
    plan = manifest["plan"]
    validate_plan_fingerprint(plan)
    if plan["source_identity"] != manifest["source_identity"]:
        raise ValueError("SugarCube Batch plan source changed; rebuild the offline package.")
    separated_targets = plan["context_policy"].get("prompt_version") == 2
    remaining = iter(zip(plan["request_summaries"], plan["chunks"], strict=True))
    keys, ids = set(), set()
    for ordinal, part in enumerate(manifest["parts"], start=1):
        if part["file"] != f"part-{ordinal:04d}.jsonl":
            raise ValueError("Invalid SugarCube Batch part name; rebuild the offline package.")
        artifact = path.parent / part["file"]
        if artifact.is_symlink():
            raise ValueError("SugarCube Batch part cannot be a symbolic link; rebuild the offline package.")
        data = artifact.read_bytes()
        if sha256(data).hexdigest() != part["sha256"] or len(data) != part["jsonl_bytes"]:
            raise ValueError("SugarCube Batch JSONL changed; rebuild the offline package.")
        lines = data.splitlines()
        if len(lines) != part["request_count"] or len(lines) != len(part["requests"]):
            raise ValueError("SugarCube Batch part count changed; rebuild the offline package.")
        for line, binding in zip(lines, part["requests"], strict=True):
            row = json.loads(line)
            expected = binding["expected_ids"]
            summary, chunk = next(remaining, ({}, {}))
            prompt = json.loads(row["request"]["contents"][0]["parts"][0]["text"])
            if (row["key"] != binding["key"] or row["key"] in keys
                    or row["key"] != summary.get("request_id") or expected != chunk.get("unit_ids")
                    or prompt["expected_ids"] != expected or not expected
                    or len(expected) != len(set(expected)) or ids.intersection(expected)):
                raise ValueError("SugarCube Batch request or target mapping changed; rebuild the offline package.")
            if separated_targets and (
                "texts" in prompt or [target.get("occurrence_id") for target in prompt.get("targets", [])] != expected
                or any({"id", "occurrence_id"}.intersection(context) for context in prompt.get("context", []))
                or any("trigger_id" in ref or any({"id", "occurrence_id"}.intersection(text) for text in ref["texts"])
                       for ref in prompt.get("references", []))
            ):
                raise ValueError("SugarCube Batch request or target mapping changed; rebuild the offline package.")
            keys.add(row["key"])
            ids.update(expected)
    valid_scope = bool(ids) and ids <= snapshot.sync.occurrences.keys() if retry_of else ids == snapshot.sync.occurrences.keys()
    if not valid_scope or len(keys) != manifest["totals"]["request_count"]:
        raise ValueError("SugarCube Batch target mapping incomplete; rebuild the offline package.")
    if next(remaining, None) is not None:
        raise ValueError("SugarCube Batch frozen plan is incomplete; rebuild the offline package.")
    return manifest
