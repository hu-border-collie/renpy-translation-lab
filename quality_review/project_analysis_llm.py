"""Project Analysis LLM map-reduce (#254 PR B).

Refines draft label / route / project brief summaries with an injectable
``SyncModelBackend``. Structure (routes/labels) still comes from
``project_analysis_routes`` + ``project_analysis_generate.build_structure_drafts``.

Does not write glossary.json, story_graph.json, or .rpy files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from foundation.atomic_io import (
    AtomicFileLockTimeoutError,
    AtomicFileLockUnavailableError,
    exclusive_file_lock,
)
from providers import model_usage_ledger

from quality_review.project_analysis import (
    KIND_LABEL,
    KIND_PROJECT_BRIEF,
    KIND_ROUTE,
    STATUS_DRAFT,
    STATUS_FAILED,
    STATUS_PUBLISHED,
    STATUS_STALE,
    ProjectAnalysisError,
    digest_upstream_artifacts,
    empty_lineage,
    evaluate_record_status,
    normalize_lineage,
    normalize_summary_record,
    resolve_project_analysis_store,
    sha256_text,
    stable_json_sha256,
    utc_now_iso,
)
from quality_review.project_analysis_checkpoint import AnalysisGenerationCheckpoint
from quality_review.sync_dispatch import ReviewRecoveryError
from providers.gemini_model_catalog import filter_gemini_generation_config
from providers.sync_model_backend import (
    DEFAULT_SYNC_TIMEOUT_SECONDS,
    SyncGenerationRequest,
    SyncGenerationResult,
    SyncModelBackend,
    normalize_sync_timeout_seconds,
)

PROMPT_SCHEMA_VERSION = "project-analysis-llm-v2"

GenerateFn = Callable[[SyncGenerationRequest], SyncGenerationResult]


class ProjectAnalysisResponseError(ProjectAnalysisError):
    """A provider response failed the analysis text contract."""

    category = "invalid_response"

    def __init__(self, reason_code: str) -> None:
        self.reason_code = str(reason_code or "empty_response_text")
        super().__init__(
            "analysis LLM returned no usable text "
            f"[{self.reason_code}]"
        )


def _result_output_diagnostics(
    result: SyncGenerationResult,
    *,
    max_output_tokens: Any,
) -> dict[str, Any]:
    """Return complete safe diagnostics even for a bare backend result."""
    diagnostics = model_usage_ledger.response_budget_diagnostics(
        response_text=getattr(result, "response_text", ""),
        finish_reason=getattr(result, "finish_reason", ""),
        usage_metadata=getattr(result, "usage_metadata", None) or {},
        max_output_tokens=max_output_tokens,
    )
    diagnostics.update(
        model_usage_ledger.normalize_response_diagnostics(
            getattr(result, "output_diagnostics", None) or {}
        )
    )
    return model_usage_ledger.normalize_response_diagnostics(diagnostics)


class AnalysisLlmConfig(Protocol):
    """Project-analysis request settings with a bounded per-request timeout.

    ``timeout_seconds`` follows the shared synchronous contract: it defaults to
    120 seconds and is normalized to the inclusive 5-600 second range.
    """

    model: str
    thinking_level: str
    max_label_summary_chars: int
    max_route_summary_chars: int
    max_brief_chars: int
    max_input_chars_per_request: int
    max_output_tokens: int
    timeout_seconds: int


def default_llm_config(
    *,
    model: str = "",
    thinking_level: str = "",
    max_label_summary_chars: int = 800,
    max_route_summary_chars: int = 1200,
    max_brief_chars: int = 4000,
    max_input_chars_per_request: int = 12000,
    max_output_tokens: int = 2048,
    timeout_seconds: int = DEFAULT_SYNC_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Build normalized analysis settings, including the bounded request timeout."""
    return {
        "model": str(model or "").strip(),
        "thinking_level": str(thinking_level or "").strip(),
        "max_label_summary_chars": int(max_label_summary_chars),
        "max_route_summary_chars": int(max_route_summary_chars),
        "max_brief_chars": int(max_brief_chars),
        "max_input_chars_per_request": int(max_input_chars_per_request),
        "max_output_tokens": int(max_output_tokens),
        "timeout_seconds": normalize_sync_timeout_seconds(timeout_seconds),
    }


def merge_llm_config(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge partial analysis settings while restoring timeout defaults and bounds."""
    raw = dict(config or {})
    return default_llm_config(
        model=str(raw.get("model") or ""),
        thinking_level=str(raw.get("thinking_level") or ""),
        max_label_summary_chars=int(raw.get("max_label_summary_chars") or 800),
        max_route_summary_chars=int(raw.get("max_route_summary_chars") or 1200),
        max_brief_chars=int(raw.get("max_brief_chars") or 4000),
        max_input_chars_per_request=int(raw.get("max_input_chars_per_request") or 12000),
        max_output_tokens=int(raw.get("max_output_tokens") or 2048),
        timeout_seconds=normalize_sync_timeout_seconds(
            raw.get("timeout_seconds"),
            DEFAULT_SYNC_TIMEOUT_SECONDS,
        ),
    )


def _clip(text: str, limit: int) -> str:
    text = str(text or "").strip()
    if limit > 0 and len(text) > limit:
        return text[: max(0, limit - 1)].rstrip() + "…"
    return text


def normalize_analysis_inputs(value: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Normalize bounded optional context layers and their provenance metadata."""
    normalized: dict[str, dict[str, Any]] = {}
    for name, raw in sorted(dict(value or {}).items()):
        if not isinstance(raw, Mapping):
            continue
        content = str(raw.get("content") or "").strip()
        if not content:
            continue
        provenance = (
            dict(raw.get("provenance") or {})
            if isinstance(raw.get("provenance"), Mapping)
            else {}
        )
        normalized[str(name)] = {
            "content": content,
            "content_sha256": sha256_text(content),
            "provenance": provenance,
        }
    return normalized


def analysis_inputs_digest(value: Mapping[str, Any] | None) -> str:
    """Digest optional inputs by content hash and provenance for cache invalidation.

    Raw context content is intentionally excluded from the serialized digest
    payload; its ``content_sha256`` binds the content without duplicating it.
    """
    normalized = normalize_analysis_inputs(value)
    payload = {
        name: {
            "content_sha256": item["content_sha256"],
            "provenance": item["provenance"],
        }
        for name, item in normalized.items()
    }
    return sha256_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def format_analysis_inputs(value: Mapping[str, Any] | None, *, max_chars: int) -> str:
    """Format optional context for prompts, clipped to the character budget."""
    normalized = normalize_analysis_inputs(value)
    if not normalized:
        return ""
    sections = [
        f"## {name}\nsource={json.dumps(item['provenance'], ensure_ascii=False, sort_keys=True)}\n{item['content']}"
        for name, item in normalized.items()
    ]
    return _clip(
        "Optional project context (use only when relevant):\n\n"
        + "\n\n".join(sections),
        max_chars,
    )


def _optional_context_and_primary_limit(
    cfg: Mapping[str, Any],
    analysis_inputs: Mapping[str, Any] | None,
) -> tuple[str, int]:
    """Allocate the request character budget between optional and primary material."""
    optional_context = format_analysis_inputs(
        analysis_inputs,
        max_chars=max(1000, int(cfg["max_input_chars_per_request"]) // 3),
    )
    primary_limit = max(1, int(cfg["max_input_chars_per_request"]) - len(optional_context))
    return optional_context, primary_limit


def _analysis_dependency_digest(
    artifact_ids: Sequence[str],
    analysis_inputs: Mapping[str, Any] | None,
) -> str:
    context_digest = analysis_inputs_digest(analysis_inputs)
    dependencies = list(artifact_ids or [])
    if context_digest:
        dependencies.append(f"analysis-context:{context_digest}")
    return digest_upstream_artifacts(dependencies)


def _build_request(
    *,
    model: str,
    system: str,
    user: str,
    thinking_level: str = "",
    max_output_tokens: int = 2048,
    timeout_seconds: int = DEFAULT_SYNC_TIMEOUT_SECONDS,
) -> SyncGenerationRequest:
    """Build one backend request with a normalized per-request timeout in seconds."""
    config: dict[str, Any] = {
        "system_instruction": system,
        "response_mime_type": "text/plain",
        "max_output_tokens": max_output_tokens,
        "temperature": 0.2,
        "timeout": normalize_sync_timeout_seconds(timeout_seconds),
    }
    if thinking_level:
        config["thinking_config"] = {"thinking_level": thinking_level}
    return SyncGenerationRequest(
        model=model,
        contents=[{"role": "user", "parts": [{"text": user}]}],
        config=filter_gemini_generation_config(model, config),
    )


def complete_analysis_text(
    generate: GenerateFn,
    *,
    model: str,
    system: str,
    user: str,
    thinking_level: str = "",
    max_output_tokens: int = 2048,
    timeout_seconds: int = DEFAULT_SYNC_TIMEOUT_SECONDS,
) -> tuple[str, Mapping[str, Any]]:
    """Call the backend with the bounded timeout and return text plus usage metadata."""
    if not model:
        raise ProjectAnalysisError("analysis LLM model is not configured")
    result = generate(
        _build_request(
            model=model,
            system=system,
            user=user,
            thinking_level=thinking_level,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )
    )
    text = str(getattr(result, "response_text", "") or "").strip()
    if not text:
        diagnostics = _result_output_diagnostics(
            result,
            max_output_tokens=max_output_tokens,
        )
        raise ProjectAnalysisResponseError(
            str(diagnostics.get("reason_code") or "empty_response_text")
        )
    usage = dict(getattr(result, "usage_metadata", None) or {})
    return text, usage


def _label_system() -> str:
    return (
        "你是 Ren'Py 视觉小说项目分析助手。根据给定的 label 结构与证据摘要，"
        "写一段简短中文 label 摘要。规则：\n"
        "1) 只使用提供的材料，不要编造未出现的情节、人物关系或结局；\n"
        "2) 保留分支/未解析跳转的不确定性，明确写 unresolved 时不要猜目标；\n"
        "3) 不要输出 JSON，不要写术语表或修改建议；\n"
        "4) 控制长度，聚焦该 label 的功能与关键选择。"
    )


def _route_system() -> str:
    return (
        "你是 Ren'Py 分支路线分析助手。根据路线上各 label 摘要，写该路线的中文概述。\n"
        "规则：只依据材料；不虚构单一真结局；shared label 与 unresolved 要点名；"
        "不要输出 JSON；不要编造人物关系。"
    )


def _brief_system() -> str:
    return (
        "你是 Ren'Py 项目 brief 撰写助手。根据各路线摘要，写一份中文项目 brief 草稿，"
        "供人工审核后发布。规则：\n"
        "1) 只依据材料；\n"
        "2) 说明主要路线/分支与 unresolved 风险；\n"
        "3) 不要自动写入术语表或关系图；\n"
        "4) 使用 Markdown 小标题；不要声称已发布。"
    )


def refine_label_record(
    record: Mapping[str, Any],
    *,
    generate: GenerateFn,
    config: Mapping[str, Any],
    source_fingerprint: str,
    provider: str = "",
    model: str = "",
    analysis_inputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rec = normalize_summary_record(record, default_kind=KIND_LABEL)
    cfg = merge_llm_config(config)
    model_name = model or cfg["model"]
    raw = rec.get("summary") or ""
    meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    optional_context, primary_limit = _optional_context_and_primary_limit(
        cfg, analysis_inputs
    )
    user = (
        f"Label id: {rec.get('label_id') or rec.get('id')}\n"
        f"Source files: {', '.join(rec.get('source_files') or [])}\n"
        f"Evidence item ids: {', '.join(rec.get('evidence_item_ids') or [])}\n"
        f"Unresolved outgoing: {meta.get('unresolved_outgoing')}\n"
        f"Outgoing targets: {meta.get('outgoing_targets')}\n\n"
        f"Current draft notes (may be mechanical):\n{_clip(str(raw), primary_limit)}\n"
        f"\n{optional_context}\n"
    )
    text, _usage = complete_analysis_text(
        generate,
        model=model_name,
        system=_label_system(),
        user=user,
        thinking_level=cfg["thinking_level"],
        max_output_tokens=cfg["max_output_tokens"],
        timeout_seconds=cfg["timeout_seconds"],
    )
    text = _clip(text, cfg["max_label_summary_chars"])
    out = dict(rec)
    out["summary"] = text
    out["status"] = STATUS_DRAFT
    out["source_checksum"] = sha256_text(text)
    out["lineage"] = empty_lineage(
        source_fingerprint=source_fingerprint
        or (normalize_lineage(rec.get("lineage")).get("source_fingerprint") or ""),
        prompt_schema_version=PROMPT_SCHEMA_VERSION,
        provider=provider,
        model=model_name,
        thinking_level=cfg["thinking_level"],
        upstream_dependency_digest=_analysis_dependency_digest(
            rec.get("upstream_artifact_ids") or [], analysis_inputs
        ),
        generated_at=utc_now_iso(),
    )
    return normalize_summary_record(out, default_kind=KIND_LABEL)


def refine_route_record(
    record: Mapping[str, Any],
    label_by_id: Mapping[str, Mapping[str, Any]],
    *,
    generate: GenerateFn,
    config: Mapping[str, Any],
    source_fingerprint: str,
    provider: str = "",
    model: str = "",
    analysis_inputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rec = normalize_summary_record(record, default_kind=KIND_ROUTE)
    cfg = merge_llm_config(config)
    model_name = model or cfg["model"]
    meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    parts: list[str] = []
    for lid in meta.get("label_ids") or []:
        label = label_by_id.get(f"label:{lid}") or label_by_id.get(str(lid))
        if label:
            parts.append(f"### {lid}\n{label.get('summary') or ''}")
        else:
            parts.append(f"### {lid}\n(missing label summary)")
    body = "\n\n".join(parts)
    optional_context, primary_limit = _optional_context_and_primary_limit(
        cfg, analysis_inputs
    )
    user = (
        f"Route id: {rec.get('id')}\n"
        f"Entry: {meta.get('entry_label')}\n"
        f"Unresolved: {meta.get('unresolved')}\n"
        f"Shared labels: {meta.get('shared_labels')}\n"
        f"Evidence item ids: {', '.join(rec.get('evidence_item_ids') or [])}\n\n"
        f"Label summaries:\n{_clip(body, primary_limit)}\n"
        f"\n{optional_context}\n"
    )
    text, _usage = complete_analysis_text(
        generate,
        model=model_name,
        system=_route_system(),
        user=user,
        thinking_level=cfg["thinking_level"],
        max_output_tokens=cfg["max_output_tokens"],
        timeout_seconds=cfg["timeout_seconds"],
    )
    text = _clip(text, cfg["max_route_summary_chars"])
    out = dict(rec)
    out["summary"] = text
    out["status"] = STATUS_DRAFT
    out["source_checksum"] = sha256_text(text)
    out["lineage"] = empty_lineage(
        source_fingerprint=source_fingerprint
        or (normalize_lineage(rec.get("lineage")).get("source_fingerprint") or ""),
        prompt_schema_version=PROMPT_SCHEMA_VERSION,
        provider=provider,
        model=model_name,
        thinking_level=cfg["thinking_level"],
        upstream_dependency_digest=_analysis_dependency_digest(
            rec.get("upstream_artifact_ids") or [], analysis_inputs
        ),
        generated_at=utc_now_iso(),
    )
    return normalize_summary_record(out, default_kind=KIND_ROUTE)


def refine_project_brief(
    routes: Sequence[Mapping[str, Any]],
    *,
    generate: GenerateFn,
    config: Mapping[str, Any],
    source_fingerprint: str,
    provider: str = "",
    model: str = "",
    unresolved_count: int = 0,
    analysis_inputs: Mapping[str, Any] | None = None,
) -> str:
    cfg = merge_llm_config(config)
    model_name = model or cfg["model"]
    parts = []
    for route in routes:
        rid = route.get("id") or ""
        meta = route.get("metadata") if isinstance(route.get("metadata"), dict) else {}
        parts.append(
            f"## {rid}\nentry={meta.get('entry_label')} unresolved={meta.get('unresolved')}\n"
            f"{route.get('summary') or ''}"
        )
    optional_context, primary_limit = _optional_context_and_primary_limit(
        cfg, analysis_inputs
    )
    user = (
        f"Unresolved dynamic edges (count): {unresolved_count}\n"
        f"Route count: {len(routes)}\n\n"
        f"{_clip(chr(10).join(parts), primary_limit)}\n"
        f"\n{optional_context}\n"
    )
    text, _usage = complete_analysis_text(
        generate,
        model=model_name,
        system=_brief_system(),
        user=user,
        thinking_level=cfg["thinking_level"],
        max_output_tokens=cfg["max_output_tokens"],
        timeout_seconds=cfg["timeout_seconds"],
    )
    return _clip(text, cfg["max_brief_chars"])


def generation_signature(
    *,
    source_fingerprint: str = "",
    provider: str = "",
    model: str = "",
    thinking_level: str = "",
    upstream_dependency_digest: str = "",
    prompt_schema_version: str = PROMPT_SCHEMA_VERSION,
) -> dict[str, str]:
    """Full generation signature used for cache/skip decisions."""
    return {
        "prompt_schema_version": str(prompt_schema_version or ""),
        "source_fingerprint": str(source_fingerprint or ""),
        "provider": str(provider or ""),
        "model": str(model or ""),
        "thinking_level": str(thinking_level or ""),
        "upstream_dependency_digest": str(upstream_dependency_digest or ""),
    }


def lineage_matches_generation_signature(
    lineage: Mapping[str, Any],
    expected: Mapping[str, str],
) -> bool:
    """Return True when stored lineage matches the full generation signature."""
    current = normalize_lineage(lineage)
    for key, value in expected.items():
        if not value:
            # Empty expected field is not a wildcard for model/provider/thinking:
            # only source_fingerprint may be empty when caller cannot compute it.
            if key == "source_fingerprint":
                continue
            if not str(current.get(key) or ""):
                continue
            return False
        if str(current.get(key) or "") != value:
            return False
    # Model must be non-empty for a cached LLM result.
    if not str(current.get("model") or ""):
        return False
    if str(current.get("prompt_schema_version") or "") != str(
        expected.get("prompt_schema_version") or PROMPT_SCHEMA_VERSION
    ):
        return False
    return True


def _needs_llm_refresh(
    record: Mapping[str, Any],
    *,
    expected_signature: Mapping[str, str],
    force: bool,
) -> bool:
    if force:
        return True
    status = str(record.get("status") or STATUS_DRAFT)
    lineage = normalize_lineage(record.get("lineage"))
    # Recompute expected upstream from the record when not provided by caller.
    expected = dict(expected_signature)
    if not expected.get("upstream_dependency_digest"):
        expected["upstream_dependency_digest"] = digest_upstream_artifacts(
            record.get("upstream_artifact_ids") or []
        )
    if status in {STATUS_STALE, STATUS_FAILED}:
        return True
    if status == STATUS_DRAFT:
        return not lineage_matches_generation_signature(lineage, expected)
    if status == STATUS_PUBLISHED:
        effective = evaluate_record_status(
            record,
            expected_source_fingerprint=expected.get("source_fingerprint") or "",
            expected_upstream_digest=expected.get("upstream_dependency_digest") or "",
            expected_prompt_schema_version=expected.get("prompt_schema_version") or "",
            expected_provider=expected.get("provider") or "",
            expected_model=expected.get("model") or "",
            expected_thinking_level=expected.get("thinking_level") or "",
        )
        return effective != STATUS_PUBLISHED
    return True


class _RetrySaved(Exception):
    """Stop before the next paid call when only one retry was authorized."""


def run_mapreduce_drafts(
    *,
    store_dir: str | None = None,
    base_dir: str | None = None,
    generate: GenerateFn | None = None,
    backend: SyncModelBackend | None = None,
    config: Mapping[str, Any] | None = None,
    force: bool = False,
    provider: str = "",
    model: str = "",
    progress: Callable[[Mapping[str, Any]], None] | None = None,
    usage_recorder: Callable[[Mapping[str, Any]], None] | None = None,
    pricing: Mapping[str, Any] | None = None,
    analysis_inputs: Mapping[str, Any] | Callable[[], Mapping[str, Any]] | None = None,
    routing_identity: str = "",
    retry_token: str = "",
) -> dict[str, Any]:
    """LLM-refine label → route → brief drafts in the analysis store.

    Requires structure drafts already present (run build-structure first).
    ``analysis_inputs`` supplies optional context to every label, route, and brief
    request. Its content hashes and provenance participate in each upstream
    dependency digest, so any change forces a full label → route → brief refresh.
    A callable defers context collection until after prepared-draft recovery.
    Prepared drafts resume with their original context.
    When provided, ``progress`` receives mappings with ``stage``, ``artifact_id``,
    ``completed``, ``total``, ``action``, and a ``usage`` mapping. ``pricing`` may
    provide ``currency``, ``input_per_million``, and ``output_per_million``; the
    final progress event, return value, and manifest then include estimated cost.
    Rerunning with the same inputs replays locally saved responses.
    A retry token permits only the matching call. If further calls are needed,
    the result is retry_saved and ordinary resume completes the remaining work.
    ``force`` starts a fresh generation when no dispatch is outstanding. ``routing_identity`` binds request
    receipts to backend settings outside the request itself.
    ``usage_recorder`` receives new and replayed responses with a stable
    receipt id so it can persist usage idempotently.
    """
    if force and retry_token:
        raise ReviewRecoveryError("Retry confirmation cannot be combined with --force.")
    store = resolve_project_analysis_store(store_dir, base_dir=base_dir)
    try:
        with exclusive_file_lock(store.path_for(".generation.lock"), timeout=0.1):
            return _run_mapreduce_drafts(
                store=store, base_dir=base_dir, generate=generate, backend=backend,
                config=config, force=force, provider=provider, model=model,
                progress=progress, usage_recorder=usage_recorder, pricing=pricing,
                analysis_inputs=analysis_inputs, routing_identity=routing_identity, retry_token=retry_token,
            )
    except _RetrySaved as exc:
        return exc.args[0]
    except AtomicFileLockTimeoutError as exc:
        raise ProjectAnalysisError("Another generation is running for this Project Analysis store.") from exc
    except AtomicFileLockUnavailableError as exc:
        raise ProjectAnalysisError("Project Analysis generation lock is unavailable.") from exc


def _run_mapreduce_drafts(
    *, store, base_dir, generate, backend, config, force, provider, model,
    progress, usage_recorder, pricing, analysis_inputs, routing_identity, retry_token,
):
    if generate is None:
        if backend is None:
            raise ProjectAnalysisError("run_mapreduce_drafts requires generate= or backend=")

        def generate(request: SyncGenerationRequest) -> SyncGenerationResult:
            return backend.generate(request)

    usage_summary: dict[str, Any] = {
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "reasoning_tokens_known_requests": 0,
        "text_output_tokens": 0,
        "text_output_tokens_known_requests": 0,
        "completion_tokens_known_requests": 0,
        "reasoning_budget_pressure_count": 0,
        "truncated_output_count": 0,
        "total_tokens": 0,
        "by_stage": {},
    }
    current_request = {"stage": "", "artifact_id": ""}
    raw_generate = generate
    resumed_responses = 0

    def _accumulate_usage(
        target: dict[str, Any],
        *,
        normalized: Mapping[str, Any],
        diagnostics: Mapping[str, Any],
        total_tokens: int,
    ) -> None:
        """Add one request's normalized usage fields to an aggregate mapping.

        Keeps per-stage and aggregate accumulators identical; request counting
        stays with the caller because aggregate and per-stage handling differ.
        """
        input_tokens = int(normalized.get("prompt_tokens") or 0)
        completion_tokens = int(normalized.get("completion_tokens") or 0)
        reasoning_tokens = int(normalized.get("reasoning_tokens") or 0)
        text_output_tokens = int(normalized.get("text_output_tokens") or 0)
        output_tokens = int(
            normalized.get("billable_output_tokens") or completion_tokens
        )
        target["input_tokens"] += input_tokens
        target["output_tokens"] += output_tokens
        target["completion_tokens"] += completion_tokens
        target["reasoning_tokens"] += reasoning_tokens
        target["text_output_tokens"] += text_output_tokens
        target["completion_tokens_known_requests"] += int(
            normalized.get("completion_tokens") is not None
        )
        target["reasoning_tokens_known_requests"] += int(
            normalized.get("reasoning_tokens") is not None
        )
        target["text_output_tokens_known_requests"] += int(
            normalized.get("text_output_tokens") is not None
        )
        target["reasoning_budget_pressure_count"] += int(
            diagnostics.get("reasoning_budget_pressure") is True
        )
        target["truncated_output_count"] += int(
            diagnostics.get("truncated") is True
        )
        target["total_tokens"] += total_tokens

    def _account_new_request(stage, metadata, diagnostics):
        normalized = model_usage_ledger.normalize_usage_metadata(metadata)
        completion_tokens = int(normalized.get("completion_tokens") or 0)
        output_tokens = int(
            normalized.get("billable_output_tokens") or completion_tokens
        )
        total_tokens = int(normalized.get("total_tokens") or 0)
        if not total_tokens:
            total_tokens = int(normalized.get("prompt_tokens") or 0) + output_tokens
        usage_summary["requests"] += 1
        _accumulate_usage(
            usage_summary,
            normalized=normalized,
            diagnostics=diagnostics,
            total_tokens=total_tokens,
        )
        usage_summary["estimated_cost"] = round(
            (usage_summary["input_tokens"] * input_rate
             + usage_summary["output_tokens"] * output_rate) / 1_000_000, 6,
        )
        stage_usage = usage_summary["by_stage"].setdefault(
            stage,
            {
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "completion_tokens": 0,
                "completion_tokens_known_requests": 0,
                "reasoning_tokens": 0,
                "reasoning_tokens_known_requests": 0,
                "text_output_tokens": 0,
                "text_output_tokens_known_requests": 0,
                "reasoning_budget_pressure_count": 0,
                "truncated_output_count": 0,
                "total_tokens": 0,
            },
        )
        stage_usage["requests"] += 1
        _accumulate_usage(
            stage_usage,
            normalized=normalized,
            diagnostics=diagnostics,
            total_tokens=total_tokens,
        )

    def _tracked_generate(request: SyncGenerationRequest) -> SyncGenerationResult:
        nonlocal resumed_responses
        stage = current_request["stage"]
        key = stage + "-" + stable_json_sha256([
            current_request["artifact_id"], request.model, request.contents, dict(request.config),
        ])
        saved = checkpoint.response(key, current_request["artifact_id"])
        if saved is None:
            if retry_token and not checkpoint.dispatch.pending:
                raise _RetrySaved({
                    "status": "retry_saved", "usage": usage_summary,
                    "resumed_responses": resumed_responses, "store_dir": store.store_dir,
                    "next_action": "Resume project-analysis-generate without --retry-unknown.",
                })
            receipt_id = checkpoint.dispatch.begin(current_request["artifact_id"], key)
            result = raw_generate(request)
            checkpoint.save_response(key, result, receipt_id)
        else:
            receipt_id, result = saved
            resumed_responses += 1
        metadata = dict(getattr(result, "usage_metadata", None) or {})
        diagnostics = _result_output_diagnostics(
            result,
            max_output_tokens=(request.config or {}).get("max_output_tokens"),
        )
        if saved is None:
            _account_new_request(stage, metadata, diagnostics)
        if usage_recorder is not None:
            try:
                usage_recorder(
                    {
                        "stage": stage,
                        "artifact_id": current_request["artifact_id"],
                        "run_id": checkpoint.run_id,
                        "receipt_id": receipt_id,
                        "resumed": saved is not None,
                        "result": result,
                        "usage_metadata": metadata,
                        "output_diagnostics": diagnostics,
                        "request_metadata": dict(
                            getattr(result, "request_metadata", None) or {}
                        ),
                    }
                )
            except Exception:
                # Accounting must never abort generation after tokens were spent.
                pass
        return result

    def _emit_progress(stage: str, completed: int, total: int, action: str) -> None:
        if progress is None:
            return
        progress(
            {
                "stage": stage,
                "artifact_id": current_request["artifact_id"],
                "completed": completed,
                "total": total,
                "action": action,
                "resumed_responses": resumed_responses,
                "usage": dict(usage_summary),
            }
        )

    generate = _tracked_generate
    cfg = merge_llm_config(config)
    if model:
        cfg["model"] = model
    if not cfg["model"]:
        raise ProjectAnalysisError(
            "analysis model is empty; set batch.project_analysis.model or --model"
        )

    labels = store.load_summaries(KIND_LABEL)
    routes = store.load_routes()
    previous_brief_text = store.load_brief_text(published=False)
    if not labels and not routes:
        raise ProjectAnalysisError(
            "no label/route drafts found; run project-analysis-build-structure first"
        )

    # The brief/injection contract uses the project-wide structure fingerprint.
    # Individual label/route records carry narrower fingerprints for cache reuse.
    source_fp = ""
    existing_manifest = store.load_manifest() or {}
    brief = (existing_manifest.get("artifacts") or {}).get(KIND_PROJECT_BRIEF) or {}
    source_fp = str(
        normalize_lineage(brief.get("lineage")).get("source_fingerprint") or ""
    )
    if not source_fp:
        raise ProjectAnalysisError(
            "project-wide structure fingerprint is missing; "
            "rerun project-analysis-build-structure before generation"
        )

    prov = provider or getattr(backend, "provider", "") or ""
    model_name = cfg["model"]
    identity = dict(existing_manifest.get("project_identity") or {})
    binding_inputs = {
        "store": str(Path(store.store_dir).resolve()),
        "project": str(Path(base_dir).resolve()) if base_dir else existing_manifest.get("project_identity"),
        "source_fingerprint": source_fp,
        "prompt_schema": PROMPT_SCHEMA_VERSION,
        "provider": prov,
        "routing_identity": routing_identity,
        "config": cfg,
    }
    publication_scope = stable_json_sha256([binding_inputs, identity])
    reference = Path(store.path_for(f".generation-checkpoints/{publication_scope}.prepared.json"))
    completed_run_id = (existing_manifest.get("generation") or {}).get("checkpoint_run_id", "")
    if force:
        reference.unlink(missing_ok=True)
        pending_publication = None
    else:
        pending_publication = AnalysisGenerationCheckpoint.resume_prepared(
            reference, completed_run_id=completed_run_id,
        )
    if pending_publication is None:
        normalized_inputs = normalize_analysis_inputs(
            analysis_inputs() if callable(analysis_inputs) else analysis_inputs,
        )
        binding = stable_json_sha256({
            **binding_inputs, "analysis_inputs": analysis_inputs_digest(normalized_inputs),
        })
        checkpoint = AnalysisGenerationCheckpoint(
            Path(store.path_for(f".generation-checkpoints/{binding}")),
            force=force,
            completed_run_id=completed_run_id, retry_token=retry_token,
        )
        prepared = checkpoint.prepared_drafts()
        if prepared is not None:
            checkpoint.index_prepared_drafts(reference)
    else:
        if retry_token:
            raise ReviewRecoveryError("Drafts are ready. Resume without --retry-unknown.")
        checkpoint, prepared = pending_publication
        original_inputs_digest = (prepared.get("generation") or {}).get("analysis_inputs_digest")
        if stable_json_sha256({
            **binding_inputs, "analysis_inputs": original_inputs_digest,
        }) != checkpoint.binding:
            raise ProjectAnalysisError("Prepared Project Analysis drafts do not match this generation.")
    force = checkpoint.force
    price = dict(pricing or {})
    try:
        input_rate = float(price.get("input_per_million") or 0.0)
        output_rate = float(price.get("output_per_million") or 0.0)
    except (TypeError, ValueError):
        input_rate = output_rate = 0.0
    usage_summary.update(
        currency=str(price.get("currency") or "USD"),
        input_per_million=input_rate,
        output_per_million=output_rate,
        estimated_cost=0.0,
        cost_is_estimate=True,
    )

    def _publish_drafts(drafts):
        if drafts.get("run_id") != checkpoint.run_id:
            raise ProjectAnalysisError("Prepared Project Analysis drafts belong to another generation.")
        live_manifest = store.load_manifest() or {}
        live_brief = (live_manifest.get("artifacts") or {}).get(KIND_PROJECT_BRIEF) or {}
        if (
            normalize_lineage(live_brief.get("lineage"))["source_fingerprint"] != source_fp
            or (live_manifest.get("project_identity") or {}) != identity
        ):
            raise ProjectAnalysisError("Project Analysis structure changed during generation.")
        live = [
            store.load_summaries(KIND_LABEL),
            store.load_routes(),
            store.load_brief_text(published=False),
        ]
        outputs = [drafts["labels"], drafts["routes"], drafts["brief_text"]]
        for current, proposed, original_digest in zip(live, outputs, drafts["before"], strict=True):
            if stable_json_sha256(current) not in {original_digest, stable_json_sha256(proposed)}:
                raise ProjectAnalysisError(
                    "Project Analysis drafts changed after generation. Review the current drafts before using --force."
                )
        store.save_summaries(KIND_LABEL, drafts["labels"])
        store.save_routes(drafts["routes"])
        if drafts["result"]["brief_refined"]:
            store.save_brief_text(drafts["brief_text"], published=False)
        manifest = store.rebuild_manifest(
            project_identity=identity,
            expected_source_fingerprint=source_fp,
        )
        brief_entry = dict((manifest.get("artifacts") or {}).get(KIND_PROJECT_BRIEF) or {})
        brief_entry.update(
            status=STATUS_DRAFT, draft_present=True, id="project_brief",
            lineage=drafts["brief_lineage"],
        )
        if identity:
            manifest["project_identity"] = identity
        manifest.setdefault("artifacts", {})[KIND_PROJECT_BRIEF] = brief_entry
        manifest["generation"] = drafts["generation"]
        store.save_manifest(manifest)
        checkpoint.finish(reference=reference)
        current_request.update(stage="complete", artifact_id="project_brief")
        _emit_progress("complete", 1, 1, "done")

    if prepared is not None:
        checkpoint.dispatch.require_resolved()
        result = dict(prepared["result"])
        resumed_responses = result["resumed_responses"] + result["usage"]["requests"]
        _publish_drafts(prepared)
        result.update(usage=usage_summary, resumed_responses=resumed_responses)
        return result

    base_sig = generation_signature(
        source_fingerprint="",
        provider=prov,
        model=model_name,
        thinking_level=cfg["thinking_level"],
        prompt_schema_version=PROMPT_SCHEMA_VERSION,
    )

    labels_out: list[dict[str, Any]] = []
    labels_refined = 0
    labels_skipped = 0
    for rec in labels:
        record_fp = str(
            normalize_lineage(rec.get("lineage")).get("source_fingerprint") or source_fp
        )
        record_sig = dict(
            base_sig,
            source_fingerprint=record_fp,
            upstream_dependency_digest=_analysis_dependency_digest(
                rec.get("upstream_artifact_ids") or [], normalized_inputs
            ),
        )
        if not _needs_llm_refresh(rec, expected_signature=record_sig, force=force):
            labels_out.append(normalize_summary_record(rec, default_kind=KIND_LABEL))
            labels_skipped += 1
            current_request.update(stage="label", artifact_id=str(rec.get("id") or ""))
            _emit_progress("label", labels_refined + labels_skipped, len(labels), "skipped")
            continue
        current_request.update(stage="label", artifact_id=str(rec.get("id") or ""))
        _emit_progress("label", labels_refined + labels_skipped, len(labels), "requesting")
        labels_out.append(
            refine_label_record(
                rec,
                generate=generate,
                config=cfg,
                source_fingerprint=record_fp,
                provider=prov,
                model=model_name,
                analysis_inputs=normalized_inputs,
            )
        )
        labels_refined += 1
        _emit_progress("label", labels_refined + labels_skipped, len(labels), "refined")

    label_by_id = {r["id"]: r for r in labels_out}
    for r in labels_out:
        if r.get("label_id"):
            label_by_id[str(r["label_id"])] = r

    routes_out: list[dict[str, Any]] = []
    routes_refined = 0
    routes_skipped = 0
    for rec in routes:
        record_fp = str(
            normalize_lineage(rec.get("lineage")).get("source_fingerprint") or source_fp
        )
        record_sig = dict(
            base_sig,
            source_fingerprint=record_fp,
            upstream_dependency_digest=_analysis_dependency_digest(
                rec.get("upstream_artifact_ids") or [], normalized_inputs
            ),
        )
        if not _needs_llm_refresh(rec, expected_signature=record_sig, force=force):
            routes_out.append(normalize_summary_record(rec, default_kind=KIND_ROUTE))
            routes_skipped += 1
            current_request.update(stage="route", artifact_id=str(rec.get("id") or ""))
            _emit_progress("route", routes_refined + routes_skipped, len(routes), "skipped")
            continue
        current_request.update(stage="route", artifact_id=str(rec.get("id") or ""))
        _emit_progress("route", routes_refined + routes_skipped, len(routes), "requesting")
        routes_out.append(
            refine_route_record(
                rec,
                label_by_id,
                generate=generate,
                config=cfg,
                source_fingerprint=record_fp,
                provider=prov,
                model=model_name,
                analysis_inputs=normalized_inputs,
            )
        )
        routes_refined += 1
        _emit_progress("route", routes_refined + routes_skipped, len(routes), "refined")

    unresolved = sum(
        1
        for r in routes_out
        if (r.get("metadata") or {}).get("unresolved")
    )
    upstream = [r["id"] for r in routes_out] + [r["id"] for r in labels_out]
    brief_upstream_digest = _analysis_dependency_digest(upstream, normalized_inputs)
    brief_sig = generation_signature(
        source_fingerprint=source_fp,
        provider=prov,
        model=model_name,
        thinking_level=cfg["thinking_level"],
        upstream_dependency_digest=brief_upstream_digest,
        prompt_schema_version=PROMPT_SCHEMA_VERSION,
    )

    previous_brief_entry = (
        (existing_manifest.get("artifacts") or {}).get(KIND_PROJECT_BRIEF) or {}
    )
    previous_brief_record = {
        "id": previous_brief_entry.get("id") or "project_brief",
        "kind": KIND_PROJECT_BRIEF,
        "status": previous_brief_entry.get("status") or STATUS_DRAFT,
        "source_files": [],
        "evidence_item_ids": [],
        "upstream_artifact_ids": list(upstream),
        "lineage": previous_brief_entry.get("lineage") or empty_lineage(),
        "summary": previous_brief_text,
    }
    brief_inputs_changed = labels_refined > 0 or routes_refined > 0
    brief_needs_refresh = force or brief_inputs_changed or _needs_llm_refresh(
        previous_brief_record,
        expected_signature=brief_sig,
        force=False,
    )
    # Empty previous draft must always rebuild.
    if not previous_brief_text.strip():
        brief_needs_refresh = True

    brief_refined = False
    if brief_needs_refresh:
        current_request.update(stage="brief", artifact_id="project_brief")
        _emit_progress("brief", 0, 1, "requesting")
        brief_text = refine_project_brief(
            routes_out,
            generate=generate,
            config=cfg,
            source_fingerprint=source_fp,
            provider=prov,
            model=model_name,
            unresolved_count=unresolved,
            analysis_inputs=normalized_inputs,
        )
        # Keep a short machine header so humans see LLM origin.
        if not brief_text.lstrip().startswith("#"):
            brief_text = "# Project Analysis Brief (LLM draft)\n\n" + brief_text
        brief_text = brief_text.replace("\r\n", "\n").replace("\r", "\n")
        brief_refined = True
        _emit_progress("brief", 1, 1, "refined")
        brief_lineage = empty_lineage(
            source_fingerprint=source_fp,
            prompt_schema_version=PROMPT_SCHEMA_VERSION,
            provider=prov,
            model=model_name,
            thinking_level=cfg["thinking_level"],
            upstream_dependency_digest=brief_upstream_digest,
            generated_at=utc_now_iso(),
        )
    else:
        brief_text = previous_brief_text
        brief_lineage = normalize_lineage(previous_brief_entry.get("lineage"))

    generation = {
        "checkpoint_run_id": checkpoint.run_id,
        "model": model_name,
        "provider": prov,
        "prompt_schema_version": PROMPT_SCHEMA_VERSION,
        "completed_at": utc_now_iso(),
        "labels_refined": labels_refined,
        "labels_skipped": labels_skipped,
        "routes_refined": routes_refined,
        "routes_skipped": routes_skipped,
        "brief_refined": brief_refined,
        "resumed_responses": resumed_responses,
        "usage": usage_summary,
        "analysis_inputs": {
            name: {
                "content_sha256": item["content_sha256"],
                "provenance": item["provenance"],
            }
            for name, item in normalized_inputs.items()
        },
        "analysis_inputs_digest": analysis_inputs_digest(normalized_inputs),
    }
    result = {
        "store_dir": store.store_dir,
        "source_fingerprint": source_fp,
        "prompt_schema_version": PROMPT_SCHEMA_VERSION,
        "model": model_name,
        "provider": prov,
        "labels_refined": labels_refined,
        "labels_skipped": labels_skipped,
        "routes_refined": routes_refined,
        "routes_skipped": routes_skipped,
        "brief_refined": brief_refined,
        "resumed_responses": resumed_responses,
        "brief_draft_chars": len(brief_text),
        "usage": usage_summary,
        "force": bool(force),
    }
    prepared = {
        "run_id": checkpoint.run_id,
        "before": [
            stable_json_sha256(value) for value in (labels, routes, previous_brief_text)
        ],
        "labels": labels_out,
        "routes": routes_out,
        "brief_text": brief_text.rstrip("\n") + "\n" if brief_refined else previous_brief_text,
        "brief_lineage": brief_lineage,
        "generation": generation,
        "result": result,
    }
    checkpoint.dispatch.require_resolved()
    checkpoint.save_prepared_drafts(prepared, reference=reference)
    _publish_drafts(prepared)
    return result
