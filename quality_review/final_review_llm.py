"""Final-review campaign execution: prompts, Batch requests, result ingest (#255 PR B).

Report-only: never writes ``.rpy``. Parses model findings into the campaign package
and updates unit status. Resume skips completed units whose ``input_digest`` is
unchanged; ``--force`` re-queues them. Parse/row failures mark units ``failed``
and never invent a clean ``done`` with zero findings.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Mapping, Sequence

from foundation.atomic_io import atomic_write_json, atomic_write_jsonl, atomic_write_text

from quality_review import glossary_matching, translation_quality
from providers.gemini_model_catalog import filter_gemini_generation_config, is_gemini_3_model
from quality_review.final_review import (
    FINAL_REVIEW_QUALITY_MAPPING_VERSION,
    FINDINGS_FILENAME,
    MANIFEST_FILENAME,
    PROMPT_SCHEMA_VERSION,
    QUALITY_FINDINGS_FILENAME,
    REPORT_MD_FILENAME,
    REQUESTS_JSONL_FILENAME,
    REVIEW_UNITS_FILENAME,
    adapt_findings_to_quality_schema,
    summarize_final_review_quality_gate,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_RUNNING,
    STATUS_STALE,
    FinalReviewError,
    FinalReviewSchemaError,
    assert_failure_not_done,
    classify_unit_error,
    collect_campaign_status,
    derive_campaign_status,
    format_campaign_report_markdown,
    load_campaign_package,
    mark_unit_done,
    mark_unit_failed,
    normalize_finding,
    should_skip_unit,
    summarize_unit_statuses,
    utc_now_iso,
)

RESULT_JSONL_FILENAME = "results.jsonl"
PROMPT_CONTEXT_MACRO_LIMIT = 8000
PROMPT_CONTEXT_BRIEF_LIMIT = 8000
PROMPT_CONTEXT_GLOSSARY_HITS_LIMIT = 40

# Finding types accepted from the model (unknown → needs_confirmation via normalize_finding).
FINDING_TYPE_ENUM = [
    "omission",
    "mistranslation",
    "addition",
    "format",
    "terminology",
    "address",
    "style_drift",
    "needs_confirmation",
]

SEVERITY_ENUM = ["high", "medium", "low", "info"]

# Stable unit error classifications (#486). ``error`` remains the human-readable
# detail; status summaries and GUI copy aggregate by these prefixes.
ERROR_JSON_PARSE = "failed_to_parse_model_json"
ERROR_MISSING_FINDINGS = "missing_findings"
ERROR_SCHEMA = "schema"
ERROR_DUPLICATE_ITEM = "duplicate_item"


def build_system_instruction() -> str:
    return (
        "你是 Ren'Py 视觉小说中文译文的最终审校助手。根据给定的原文/当前译文对照，"
        "报告明确的问题；不确定时标记为 needs_confirmation，不要伪装成确定错误。\n"
        "规则：\n"
        "1) 只依据提供的条目与简要上下文，不要编造未给出的剧情或术语；\n"
        "2) 问题类型仅使用：omission（漏译）、mistranslation（误译）、addition（增译）、"
        "format（格式/占位符/标签）、terminology（术语）、address（人物称谓/代词）、"
        "style_drift（明显文体漂移）、needs_confirmation（需人工确认）；\n"
        "3) 无问题则返回空 findings 列表；\n"
        "4) 不要声称 fixed / applied / done；不要直接改写游戏脚本；\n"
        "5) 严格输出 JSON，符合给定 schema。"
    )


def _truncate_text(text: str, limit: int) -> str:
    body = str(text or "")
    if limit <= 0 or len(body) <= limit:
        return body
    return body[: max(0, limit - 1)] + "…"


def glossary_hits_for_unit(
    unit: Mapping[str, Any],
    glossary_terms: Sequence[Mapping[str, Any]] | None,
    *,
    limit: int = PROMPT_CONTEXT_GLOSSARY_HITS_LIMIT,
) -> list[dict[str, str]]:
    """Pick glossary terms that appear in the unit's source text."""
    if not glossary_terms:
        return []
    sources: list[str] = []
    for item in unit.get("items") or []:
        if isinstance(item, Mapping):
            sources.append(str(item.get("source") or item.get("text") or ""))
    combined = "\n".join(sources)
    if not combined:
        return []
    terms = {}
    for term in glossary_terms:
        if not isinstance(term, Mapping):
            continue
        source = str(term.get("source") or "").strip()
        if not source:
            continue
        target = str(term.get("target") or source).strip() or source
        kind = str(term.get('kind') or 'normalize')
        override = term.get('case_sensitive')
        terms.setdefault(source, glossary_matching.GlossaryTerm(
            source, target, kind, override if isinstance(override, bool) else None,
        ))
    hits = glossary_matching.matched_terms(combined, list(terms.values()))
    return [{'source': term.source, 'target': term.target} for term in hits[:max(1, int(limit))]]


def format_shared_review_context(
    unit: Mapping[str, Any],
    shared_context: Mapping[str, Any] | None = None,
) -> str:
    """Compact digest-aligned context block for the review prompt."""
    ctx = dict(shared_context or {})
    sections: list[str] = []

    glossary_hits = glossary_hits_for_unit(unit, ctx.get("glossary_terms") or [])
    if glossary_hits:
        term_lines = []
        for hit in glossary_hits:
            source = hit["source"]
            target = hit["target"]
            if source == target:
                term_lines.append(f"- Keep unchanged: {source}")
            else:
                term_lines.append(f"- {source} -> {target}")
        sections.append("术语（本 unit 命中）：\n" + "\n".join(term_lines))

    macro = _truncate_text(
        str(ctx.get("macro_setting") or ctx.get("macro_setting_text") or ""),
        PROMPT_CONTEXT_MACRO_LIMIT,
    ).strip()
    if macro:
        sections.append("宏设定 / 风格约束：\n" + macro)

    brief = _truncate_text(
        str(
            ctx.get("project_analysis_brief")
            or ctx.get("project_analysis_brief_text")
            or ""
        ),
        PROMPT_CONTEXT_BRIEF_LIMIT,
    ).strip()
    if brief:
        sections.append("项目分析简报：\n" + brief)

    return "\n\n".join(sections)


def build_user_prompt(
    unit: Mapping[str, Any],
    shared_context: Mapping[str, Any] | None = None,
) -> str:
    items = list(unit.get("items") or [])
    lines = [
        f"Review unit: {unit.get('unit_id') or ''}",
        f"File: {unit.get('file_rel_path') or ''}",
        f"Chunk index: {unit.get('chunk_index') or 0}",
        f"Item count: {len(items)}",
    ]
    context_block = format_shared_review_context(unit, shared_context)
    if context_block:
        lines.extend(["", "简要上下文：", context_block])
    lines.extend(
        [
            "",
            "对照条目（source → current_translation）：",
        ]
    )
    for index, item in enumerate(items, start=1):
        if not isinstance(item, Mapping):
            continue
        item_id = str(item.get("id") or item.get("identity_v2") or f"item-{index}")
        source = str(item.get("source") or item.get("text") or "")
        current = str(item.get("current_translation") or item.get("translation") or "")
        speaker = str(item.get("speaker_id") or "").strip()
        speaker_part = f" speaker={speaker}" if speaker else ""
        lines.append(f"[{index}] id={item_id}{speaker_part}")
        lines.append(f"  source: {source}")
        lines.append(f"  current_translation: {current}")
    lines.extend(
        [
            "",
            "请输出 JSON：{\"findings\":[...]}。",
            "每条 finding 必须包含 item_id（对应该条目 id）、finding_type、severity、"
            "reason；可选 evidence、suggested_revision。",
            "若无问题：{\"findings\":[]}。",
        ]
    )
    return "\n".join(lines)


def build_response_json_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string"},
                        "finding_type": {"type": "string", "enum": FINDING_TYPE_ENUM},
                        "severity": {"type": "string", "enum": SEVERITY_ENUM},
                        "evidence": {"type": "string"},
                        "reason": {"type": "string"},
                        "suggested_revision": {"type": "string"},
                    },
                    "required": ["item_id", "finding_type", "severity", "reason"],
                },
            }
        },
        "required": ["findings"],
    }


def build_generation_config(
    *,
    temperature: float = 0.2,
    max_output_tokens: int = 8192,
    thinking_level: str = "",
    model: str = "",
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "temperature": float(temperature),
        "max_output_tokens": int(max_output_tokens),
        "response_mime_type": "application/json",
        "response_json_schema": build_response_json_schema(),
    }
    if thinking_level and is_gemini_3_model(model):
        config["thinking_config"] = {"thinking_level": str(thinking_level).upper()}
    return filter_gemini_generation_config(model, config)


def build_batch_request(
    unit: Mapping[str, Any],
    *,
    temperature: float = 0.2,
    max_output_tokens: int = 8192,
    thinking_level: str = "",
    model: str = "",
    safety_settings: Sequence[Mapping[str, Any]] | None = None,
    shared_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Gemini Batch JSONL row: ``{key, request}`` keyed by unit_id."""
    unit_id = str(unit.get("unit_id") or "").strip()
    if not unit_id:
        raise FinalReviewSchemaError("unit_id is required to build a batch request")
    request: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": build_system_instruction()}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": build_user_prompt(unit, shared_context=shared_context),
                    }
                ],
            }
        ],
        "generation_config": build_generation_config(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_level=thinking_level,
            model=model or str(unit.get("model") or ""),
        ),
    }
    if safety_settings:
        request["safety_settings"] = list(safety_settings)
    return {"key": unit_id, "request": request}


def write_requests_jsonl(
    path: str | os.PathLike[str],
    units: Sequence[Mapping[str, Any]],
    *,
    temperature: float = 0.2,
    max_output_tokens: int = 8192,
    thinking_level: str = "",
    model: str = "",
    safety_settings: Sequence[Mapping[str, Any]] | None = None,
    shared_context: Mapping[str, Any] | None = None,
) -> int:
    rows = [
        build_batch_request(
            unit,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_level=thinking_level,
            model=model,
            safety_settings=safety_settings,
            shared_context=shared_context,
        )
        for unit in units
    ]
    atomic_write_jsonl(path, rows, ensure_ascii=False)
    return len(rows)


def plan_units_for_run(
    units: Sequence[Mapping[str, Any]],
    *,
    force: bool = False,
    live_context_digest: str = "",
) -> dict[str, Any]:
    """Split units into skip / run lists for resume.

    Done units with matching digest are skipped unless *force*.
    Failed / stale / pending always run (failed re-queues).
    """
    to_run: list[dict[str, Any]] = []
    to_skip: list[dict[str, Any]] = []
    refreshed: list[dict[str, Any]] = []

    for unit in units or []:
        row = dict(unit)
        live = live_context_digest or str(row.get("context_digest") or "")
        # Recompute digest from stored items + live context when possible.
        items = row.get("items") or []
        if items and live:
            from quality_review.final_review import compute_unit_input_digest, digest_translation_items

            items_digest = digest_translation_items(items)
            item_ids = [
                str(i.get("id") or "") if isinstance(i, Mapping) else "" for i in items
            ]
            live_digest = compute_unit_input_digest(
                item_ids=item_ids,
                items_digest=items_digest,
                context_digest=live,
                model=str(row.get("model") or ""),
                prompt_schema_version=str(
                    row.get("prompt_schema_version") or PROMPT_SCHEMA_VERSION
                ),
                chunk_index=int(row.get("chunk_index") or 0),
                file_rel_path=str(row.get("file_rel_path") or ""),
            )
        else:
            live_digest = str(row.get("input_digest") or "")

        if force:
            row["status"] = STATUS_PENDING
            row["error"] = ""
            row["live_input_digest"] = live_digest
            row["live_context_digest"] = live
            to_run.append(row)
            refreshed.append(row)
            continue

        if should_skip_unit(row, live_input_digest=live_digest, force=False):
            row["live_input_digest"] = live_digest
            row["live_context_digest"] = live
            to_skip.append(row)
            refreshed.append(row)
            continue

        # Stale done/failed → pending for re-run.
        stored = str(row.get("input_digest") or "")
        status = str(row.get("status") or STATUS_PENDING)
        if stored and live_digest and stored != live_digest:
            row["status"] = STATUS_STALE
            row["error"] = row.get("error") or "input_digest_mismatch"
        if status in {STATUS_DONE, STATUS_FAILED, STATUS_STALE, STATUS_RUNNING}:
            # Queue for re-run (except pure skip done handled above).
            if status == STATUS_DONE and stored and live_digest and stored == live_digest:
                # should_skip already handled; defensive
                to_skip.append(row)
                refreshed.append(row)
                continue
            row["status"] = STATUS_PENDING
            if status != STATUS_FAILED:
                row["error"] = ""
        row["live_input_digest"] = live_digest
        row["live_context_digest"] = live
        to_run.append(row)
        refreshed.append(row)

    return {
        "to_run": to_run,
        "to_skip": to_skip,
        "units": refreshed,
        "run_count": len(to_run),
        "skip_count": len(to_skip),
    }


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def parse_json_payload(text: str) -> Any:
    body = str(text or "").strip()
    if not body:
        raise FinalReviewSchemaError("empty model response")
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        match = _JSON_FENCE_RE.search(body)
        if match:
            return json.loads(match.group(1).strip())
        # Try first object slice.
        start = body.find("{")
        end = body.rfind("}")
        if start >= 0 and end > start:
            return json.loads(body[start : end + 1])
        raise


def extract_text_from_response_payload(response_payload: Any) -> str:
    """Best-effort text extraction from Gemini-style response payloads."""
    if response_payload is None:
        return ""
    if isinstance(response_payload, str):
        return response_payload.strip()
    if not isinstance(response_payload, Mapping):
        return str(response_payload).strip()

    # Common shapes: {candidates:[{content:{parts:[{text:…}]}}]}, {text:…}, {response_text:…}
    for key in ("response_text", "text", "output_text"):
        value = response_payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    candidates = response_payload.get("candidates")
    if isinstance(candidates, list):
        texts: list[str] = []
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            content = candidate.get("content") or {}
            if not isinstance(content, Mapping):
                continue
            parts = content.get("parts") or []
            if not isinstance(parts, list):
                continue
            for part in parts:
                if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
                elif isinstance(part, str):
                    texts.append(part)
        joined = "\n".join(t for t in texts if t).strip()
        if joined:
            return joined
    return ""


def _effective_field(
    record: Mapping[str, Any],
    keys: Sequence[str],
) -> tuple[bool, Any]:
    """Resolve canonical field plus legacy aliases with old ``or`` precedence.

    Returns ``(present, value)`` where the first truthy candidate wins. Falsy
    candidates keep alias compatibility (for example ``{"reason": null,
    "detail": "x"}`` still resolves to ``"x"``), but a truthy non-string value
    is returned for strict type validation instead of being silently coerced.
    """
    present = False
    value: Any = None
    for key in keys:
        if key not in record:
            continue
        candidate = record.get(key)
        if candidate:
            return True, candidate
        present = True
        value = candidate
    return present, value


def _safe_error_value(value: Any, *, limit: int = 80) -> str:
    """Render a bounded, printable detail value without provider payload text."""
    text = "".join(ch if ch.isprintable() else " " for ch in str(value or "")).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _finding_duplicate_key(finding: Mapping[str, Any]) -> tuple[str, ...]:
    """Identity of a normalized finding for exact-duplicate rejection (#486).

    Different problems on the same item stay valid; only a repeated tuple of
    item + normalized finding content counts as an exact duplicate.
    """
    return (
        str(finding.get("identity_v2") or ""),
        str(finding.get("finding_type") or ""),
        str(finding.get("severity") or ""),
        str(finding.get("reason") or ""),
        str(finding.get("evidence") or ""),
        str(finding.get("suggested_revision") or ""),
    )


def parse_unit_findings(
    response_text: str,
    unit: Mapping[str, Any],
    *,
    provider: str = "",
    model: str = "",
) -> tuple[list[dict[str, Any]], str]:
    """Parse model JSON into normalized findings with strict schema checks.

    Returns ``(findings, error)``. On success *error* is empty (findings may be []).
    On failure *findings* is empty and *error* carries a stable classification:

    - ``failed_to_parse_model_json`` — JSON syntax / root container failure;
    - ``missing_findings`` — no canonical ``findings`` (or ``issues`` alias) array;
    - ``schema`` — shape, required field, type, enum or unknown item reference;
    - ``duplicate_item`` — the same normalized finding repeats for one item.

    Legacy soft aliases remain accepted when the canonical field is absent or
    falsy: ``issues``, ``id`` / ``identity_v2``, ``type``, ``detail`` and
    ``suggestion``. A truthy canonical field wins over aliases. Unknown extra
    response fields are ignored for forward compatibility (no completion
    receipt contract is introduced here).
    """
    unit_id = str(unit.get("unit_id") or "")
    unit_digest = str(unit.get("input_digest") or "")
    item_by_id: dict[str, Mapping[str, Any]] = {}
    for item in unit.get("items") or []:
        if not isinstance(item, Mapping):
            continue
        for key in ("id", "identity_v2"):
            iid = str(item.get(key) or "").strip()
            if iid:
                item_by_id.setdefault(iid, item)

    try:
        payload = parse_json_payload(response_text)
    except Exception as exc:  # noqa: BLE001 — surface as unit failure
        return [], f"{ERROR_JSON_PARSE}: {exc}"

    if not isinstance(payload, Mapping):
        return [], f"{ERROR_JSON_PARSE}: root is not an object"

    raw_findings = payload.get("findings")
    if raw_findings is None:
        # Allow alternate key "issues" as soft alias, else fail (not silent zero).
        raw_findings = payload.get("issues")
    if raw_findings is None:
        return [], f"{ERROR_MISSING_FINDINGS}: missing findings array"
    if not isinstance(raw_findings, list):
        return [], f"{ERROR_SCHEMA}: findings is not an array"

    findings: list[dict[str, Any]] = []
    seen_duplicates: dict[tuple[str, ...], int] = {}
    for index, raw in enumerate(raw_findings):
        if not isinstance(raw, Mapping):
            return [], f"{ERROR_SCHEMA}: finding[{index}] is not an object"

        has_ref, item_ref = _effective_field(raw, ("item_id", "id", "identity_v2"))
        if not has_ref:
            return [], f"{ERROR_SCHEMA}: finding[{index}] missing required field 'item_id'"
        if not isinstance(item_ref, str) or not item_ref.strip():
            return [], (
                f"{ERROR_SCHEMA}: finding[{index}] field 'item_id' must be a non-empty string"
            )
        item_id = item_ref.strip()
        item = item_by_id.get(item_id)
        if item is None:
            return [], (
                f"{ERROR_SCHEMA}: finding[{index}] references unknown item_id "
                f"'{_safe_error_value(item_id)}'"
            )

        has_type, raw_type = _effective_field(raw, ("finding_type", "type"))
        if not has_type:
            return [], f"{ERROR_SCHEMA}: finding[{index}] missing required field 'finding_type'"
        if not isinstance(raw_type, str):
            return [], f"{ERROR_SCHEMA}: finding[{index}] field 'finding_type' must be a string"
        finding_type = raw_type.strip().lower()
        if finding_type not in FINDING_TYPE_ENUM:
            return [], (
                f"{ERROR_SCHEMA}: finding[{index}] field 'finding_type' has unsupported value"
            )

        if "severity" not in raw:
            return [], f"{ERROR_SCHEMA}: finding[{index}] missing required field 'severity'"
        raw_severity = raw.get("severity")
        if not isinstance(raw_severity, str):
            return [], f"{ERROR_SCHEMA}: finding[{index}] field 'severity' must be a string"
        severity = raw_severity.strip().lower()
        if severity not in SEVERITY_ENUM:
            return [], (
                f"{ERROR_SCHEMA}: finding[{index}] field 'severity' has unsupported value"
            )

        has_reason, raw_reason = _effective_field(raw, ("reason", "detail"))
        if not has_reason:
            return [], f"{ERROR_SCHEMA}: finding[{index}] missing required field 'reason'"
        if not isinstance(raw_reason, str):
            return [], f"{ERROR_SCHEMA}: finding[{index}] field 'reason' must be a string"

        optional_text: dict[str, str] = {}
        for canonical, aliases in (
            ("evidence", ()),
            ("suggested_revision", ("suggestion",)),
        ):
            has_value, raw_value = _effective_field(raw, (canonical, *aliases))
            if not has_value or raw_value is None:
                optional_text[canonical] = ""
                continue
            if not isinstance(raw_value, str):
                return [], (
                    f"{ERROR_SCHEMA}: finding[{index}] field '{canonical}' must be a string"
                )
            optional_text[canonical] = raw_value

        record = {
            "identity_v2": item_id,
            "file_rel_path": item.get("file_rel_path") or unit.get("file_rel_path") or "",
            "source": item.get("source") or "",
            "current_translation": item.get("current_translation") or "",
            "finding_type": finding_type,
            "severity": severity,
            "evidence": optional_text["evidence"],
            "reason": raw_reason,
            "suggested_revision": optional_text["suggested_revision"],
            # Strip model-claimed applied/fixed in normalize_finding.
            "revision_state": raw.get("revision_state") or "none",
        }
        normalized = normalize_finding(
            record,
            review_unit_id=unit_id,
            review_unit_digest=unit_digest,
            provider=provider,
            model=model or str(unit.get("model") or ""),
            prompt_schema_version=str(
                unit.get("prompt_schema_version") or PROMPT_SCHEMA_VERSION
            ),
        )
        duplicate_key = _finding_duplicate_key(normalized)
        if duplicate_key in seen_duplicates:
            first_index = seen_duplicates[duplicate_key]
            return [], (
                f"{ERROR_DUPLICATE_ITEM}: finding[{index}] repeats finding[{first_index}] "
                f"for item '{_safe_error_value(item_id)}'"
            )
        seen_duplicates[duplicate_key] = index
        findings.append(normalized)
    return findings, ""


def apply_unit_result(
    unit: Mapping[str, Any],
    *,
    response_text: str = "",
    row_error: Any = None,
    provider: str = "",
    model: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Update one unit from a result row. Returns (unit, findings)."""
    if row_error:
        # Sync runners already pass a stable ``sync_<category>`` code; keep it
        # visible to classify_unit_error instead of burying it under row_error.
        error_text = str(row_error or "").strip() or "row_error"
        if not error_text.startswith("sync_"):
            error_text = f"row_error: {error_text}"
        failed = mark_unit_failed(unit, error_text)
        assert_failure_not_done(failed)
        return failed, []

    text = str(response_text or "").strip()
    if not text:
        failed = mark_unit_failed(unit, "missing_response_text")
        assert_failure_not_done(failed)
        return failed, []

    findings, error = parse_unit_findings(
        text, unit, provider=provider, model=model
    )
    if error:
        failed = mark_unit_failed(unit, error)
        assert_failure_not_done(failed)
        return failed, []

    done = mark_unit_done(unit, finding_count=len(findings))
    # After a stale re-run (or any run with a live digest), pin the digests that
    # were actually reviewed so the next plan can skip instead of re-queueing forever.
    live_digest = str(unit.get("live_input_digest") or "").strip()
    if live_digest:
        done["input_digest"] = live_digest
    live_context = str(unit.get("live_context_digest") or "").strip()
    if live_context:
        done["context_digest"] = live_context
    return done, findings


def ingest_result_rows(
    units: Sequence[Mapping[str, Any]],
    result_rows: Sequence[Mapping[str, Any]],
    *,
    provider: str = "",
    model: str = "",
    extract_text: Callable[[Any], str] | None = None,
) -> dict[str, Any]:
    """Merge Batch/sync result rows into units and aggregate findings.

    Units with no matching result row that were expected to run remain pending
    (or become failed if they were running). Already-done skipped units stay done.
    """
    extract = extract_text or extract_text_from_response_payload
    unit_map = {str(u.get("unit_id") or ""): dict(u) for u in units if u.get("unit_id")}
    findings_all: list[dict[str, Any]] = []
    processed: set[str] = set()
    summary = {
        "result_rows": 0,
        "processed_units": 0,
        "done_units": 0,
        "failed_units": 0,
        "finding_count": 0,
        "missing_units": 0,
        "unknown_keys": 0,
        "reason_counts": {},
    }

    def bump(reason: str) -> None:
        counts = summary["reason_counts"]
        counts[reason] = int(counts.get(reason) or 0) + 1

    for row in result_rows or []:
        if not isinstance(row, Mapping):
            bump("invalid_result_row")
            continue
        summary["result_rows"] += 1
        key = str(row.get("key") or row.get("unit_id") or "").strip()
        if not key or key not in unit_map:
            summary["unknown_keys"] += 1
            bump("unknown_chunk_key")
            continue
        processed.add(key)
        unit = unit_map[key]
        if row.get("error"):
            updated, findings = apply_unit_result(
                unit, row_error=row.get("error"), provider=provider, model=model
            )
        else:
            response_payload = row.get("response", row.get("response_payload", {}))
            # Allow pre-extracted text for tests.
            text = str(row.get("response_text") or "").strip()
            if not text:
                text = extract(response_payload)
            updated, findings = apply_unit_result(
                unit,
                response_text=text,
                provider=provider,
                model=model or str(row.get("model") or unit.get("model") or ""),
            )
        unit_map[key] = updated
        summary["processed_units"] += 1
        if updated.get("status") == STATUS_DONE:
            summary["done_units"] += 1
            findings_all.extend(findings)
            summary["finding_count"] += len(findings)
        elif updated.get("status") == STATUS_FAILED:
            summary["failed_units"] += 1
            bump(classify_unit_error(updated.get("error")))

    # Units that were running but missing from results → failed (not silent done).
    for unit_id, unit in list(unit_map.items()):
        if unit_id in processed:
            continue
        status = str(unit.get("status") or "")
        if status == STATUS_RUNNING:
            unit_map[unit_id] = mark_unit_failed(unit, "missing_result_row")
            summary["missing_units"] += 1
            summary["failed_units"] += 1
            bump("missing_result_row")

    ordered = []
    for unit in units:
        uid = str(unit.get("unit_id") or "")
        ordered.append(unit_map.get(uid, dict(unit)))

    for unit in ordered:
        assert_failure_not_done(unit)

    status_counts = summarize_unit_statuses(ordered)
    return {
        "units": ordered,
        "findings": findings_all,
        "summary": {
            **summary,
            "status_counts": status_counts,
            "campaign_status": derive_campaign_status(status_counts),
        },
    }


def load_result_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    if not os.path.isfile(path):
        raise FinalReviewError(f"result JSONL not found: {path}")
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_no, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise FinalReviewSchemaError(
                    f"invalid result JSONL at {path}:{line_no}: {exc}"
                ) from exc
            if isinstance(row, dict):
                rows.append(row)
    return rows


def persist_campaign_state(
    package_dir: str,
    *,
    manifest: Mapping[str, Any],
    snapshot: Mapping[str, Any] | None = None,
    units: Sequence[Mapping[str, Any]],
    findings: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """Rewrite units/findings/manifest/report after ingest or resume."""
    root = os.path.abspath(package_dir)
    for unit in units:
        assert_failure_not_done(unit)

    status_counts = summarize_unit_statuses(units)
    campaign_status = derive_campaign_status(status_counts)
    finding_rows = [normalize_finding(f) for f in findings]
    quality_finding_rows = adapt_findings_to_quality_schema(finding_rows)
    quality_gate = summarize_final_review_quality_gate(finding_rows)

    manifest_out = dict(manifest)
    manifest_out["status"] = campaign_status
    manifest_out["package_dir"] = root
    manifest_out["_package_dir"] = root
    manifest_path = os.path.join(root, MANIFEST_FILENAME)
    manifest_out["_manifest_path"] = manifest_path
    unit_list = list(units)
    prior_summary = dict(manifest_out.get("summary") or {})
    chunk_count = int(
        prior_summary.get("chunk_count")
        or prior_summary.get("request_count")
        or manifest_out.get("request_count")
        or len(unit_list)
        or 0
    )
    manifest_out["summary"] = {
        **prior_summary,
        "unit_count": len(unit_list),
        "item_count": sum(int(u.get("item_count") or 0) for u in unit_list),
        "finding_count": len(finding_rows),
        "quality_findings_count": len(quality_finding_rows),
        "quality_gate": quality_gate,
        "quality_mapping_version": FINAL_REVIEW_QUALITY_MAPPING_VERSION,
        "status_counts": status_counts,
        "chunk_count": chunk_count,
    }
    manifest_out["last_ingest_at"] = utc_now_iso()
    manifest_out["quality_findings_path"] = QUALITY_FINDINGS_FILENAME

    units_path = os.path.join(root, REVIEW_UNITS_FILENAME)
    findings_path = os.path.join(root, FINDINGS_FILENAME)
    quality_findings_path = os.path.join(root, QUALITY_FINDINGS_FILENAME)
    report_path = os.path.join(root, REPORT_MD_FILENAME)

    atomic_write_jsonl(units_path, list(units), ensure_ascii=False)
    atomic_write_jsonl(findings_path, finding_rows, ensure_ascii=False)
    translation_quality.write_findings(quality_findings_path, quality_finding_rows)
    atomic_write_text(
        report_path,
        format_campaign_report_markdown(manifest_out, units, finding_rows),
    )
    if snapshot is not None:
        from quality_review.final_review import SNAPSHOT_FILENAME

        atomic_write_json(
            os.path.join(root, SNAPSHOT_FILENAME),
            dict(snapshot),
            ensure_ascii=False,
            indent=2,
        )
    atomic_write_json(manifest_path, manifest_out, ensure_ascii=False, indent=2)

    return {
        "package_dir": root,
        "manifest": manifest_path,
        "review_units": units_path,
        "findings": findings_path,
        "quality_findings": quality_findings_path,
        "report": report_path,
    }


def merge_findings_preserve_selection(
    existing: Sequence[Mapping[str, Any]],
    new_findings: Sequence[Mapping[str, Any]],
    *,
    replaced_unit_ids: set[str],
) -> list[dict[str, Any]]:
    """Keep findings from units not re-run; replace findings for re-ingested units."""
    kept = [
        normalize_finding(f)
        for f in existing
        if str(f.get("review_unit_id") or "") not in replaced_unit_ids
    ]
    kept.extend(normalize_finding(f) for f in new_findings)
    return kept


def _safe_filename_stamp(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value or ""))[:48] or "ts"


def invalidate_package_download_artifacts(
    package_dir: str,
    manifest: dict[str, Any],
) -> list[str]:
    """Clear submit/download fields and quarantine prior results.jsonl.

    After resume rewrites requests, a subsequent download must not short-circuit
    on the previous job's local results + SHA.
    """
    moved: list[str] = []
    stamp = _safe_filename_stamp(utc_now_iso())
    results_path = os.path.join(package_dir, RESULT_JSONL_FILENAME)
    for path in (results_path, f"{results_path}.sha256"):
        if not os.path.isfile(path):
            continue
        backup = f"{path}.pre_resume_{stamp}"
        try:
            os.replace(path, backup)
            moved.append(backup)
        except OSError:
            try:
                os.remove(path)
                moved.append(path)
            except OSError:
                pass

    manifest["job_name"] = ""
    manifest["job_state"] = "LOCAL_ONLY"
    manifest["result_jsonl_path"] = ""
    manifest["result_jsonl_sha256"] = ""
    manifest["result_file_name"] = ""
    manifest["uploaded_file_name"] = ""
    if isinstance(manifest.get("uploaded_file_names"), list):
        manifest["uploaded_file_names"] = []
    manifest.pop("cost_estimate", None)
    manifest.pop("downloaded_at", None)
    return moved


def _iso_or_empty(value: Any) -> str:
    return str(value or "").strip()


def _result_is_stale_after_resume(
    manifest: Mapping[str, Any],
    *,
    explicit_result: bool,
    allow_stale_results: bool,
) -> bool:
    if allow_stale_results or explicit_result:
        return False
    last_resume = _iso_or_empty(manifest.get("last_resume_at"))
    if not last_resume:
        return False
    last_resume_meta = manifest.get("last_resume")
    run_count = 0
    if isinstance(last_resume_meta, Mapping):
        run_count = int(last_resume_meta.get("run_count") or 0)
    if run_count <= 0:
        return False
    downloaded_at = _iso_or_empty(manifest.get("downloaded_at"))
    # ISO timestamps from utc_now_iso / datetime.isoformat compare lexicographically.
    if downloaded_at and downloaded_at >= last_resume:
        return False
    return True


def prepare_resume_requests(
    package_dir: str,
    *,
    force: bool = False,
    live_context_digest: str = "",
    shared_context: Mapping[str, Any] | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 8192,
    thinking_level: str = "",
    model: str = "",
    safety_settings: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Plan resume, rewrite requests.jsonl for units to run, update unit statuses."""
    package = load_campaign_package(package_dir)
    manifest = dict(package["manifest"])
    units = list(package["units"])
    findings = list(package["findings"])
    snapshot = dict(package.get("snapshot") or {})

    context = live_context_digest or str(
        snapshot.get("context_digest") or manifest.get("context_digest") or ""
    )
    prompt_context = dict(shared_context) if shared_context is not None else dict(
        snapshot.get("prompt_context") or {}
    )
    plan = plan_units_for_run(units, force=force, live_context_digest=context)
    to_run = plan["to_run"]

    # Mark running for units about to be submitted.
    updated_units: list[dict[str, Any]] = []
    run_ids = {str(u.get("unit_id") or "") for u in to_run}
    for unit in plan["units"]:
        row = dict(unit)
        if str(row.get("unit_id") or "") in run_ids:
            row["status"] = STATUS_RUNNING if to_run else STATUS_PENDING
            if force:
                row["error"] = ""
        updated_units.append(row)

    requests_path = os.path.join(package_dir, REQUESTS_JSONL_FILENAME)
    request_count = write_requests_jsonl(
        requests_path,
        to_run,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        thinking_level=thinking_level,
        model=model or str(manifest.get("model") or ""),
        safety_settings=safety_settings,
        shared_context=prompt_context,
    )

    manifest["input_jsonl_path"] = requests_path
    manifest["last_resume_at"] = utc_now_iso()
    manifest["last_resume"] = {
        "force": bool(force),
        "run_count": request_count,
        "skip_count": plan["skip_count"],
        "live_context_digest": context,
    }
    if request_count:
        invalidate_package_download_artifacts(package_dir, manifest)
        manifest["job_state"] = "LOCAL_ONLY"
        # Keep summary.chunk_count aligned with the new request set for cost estimate.
        summary = dict(manifest.get("summary") or {})
        summary["chunk_count"] = request_count
        summary["request_count"] = request_count
        manifest["summary"] = summary
        manifest["request_count"] = request_count
    else:
        manifest["job_state"] = "NO_PENDING_UNITS"
        manifest["job_name"] = ""
        manifest["result_jsonl_path"] = ""

    paths = persist_campaign_state(
        package_dir,
        manifest=manifest,
        snapshot=snapshot,
        units=updated_units,
        findings=findings,
    )
    return {
        "paths": paths,
        "run_count": request_count,
        "skip_count": plan["skip_count"],
        "to_run_unit_ids": [str(u.get("unit_id") or "") for u in to_run],
        "status": collect_campaign_status(
            package={
                "manifest": {**manifest, **{"_package_dir": package_dir}},
                "units": updated_units,
                "findings": findings,
                "snapshot": snapshot,
            }
        ),
    }


def ingest_results_into_package(
    package_dir: str,
    *,
    result_path: str = "",
    provider: str = "",
    model: str = "",
    extract_text: Callable[[Any], str] | None = None,
    allow_stale_results: bool = False,
) -> dict[str, Any]:
    """Load result JSONL, update units/findings, persist package."""
    package = load_campaign_package(package_dir)
    manifest = dict(package["manifest"])
    units = list(package["units"])
    existing_findings = list(package["findings"])
    snapshot = dict(package.get("snapshot") or {})

    explicit_result = bool(str(result_path or "").strip())
    stale_after_resume = _result_is_stale_after_resume(
        manifest,
        explicit_result=explicit_result,
        allow_stale_results=allow_stale_results,
    )

    resolved_result = result_path.strip() if result_path else ""
    if not resolved_result:
        candidate = manifest.get("result_jsonl_path") or ""
        if candidate and not os.path.isabs(str(candidate)):
            candidate = os.path.join(package_dir, str(candidate))
        # After resume with pending work, only accept a download that set
        # downloaded_at (>= last_resume_at). manifest.result_jsonl_path alone
        # from a previous job is insufficient.
        if candidate and os.path.isfile(str(candidate)) and not stale_after_resume:
            resolved_result = str(candidate)
        if not resolved_result:
            fallback = os.path.join(package_dir, RESULT_JSONL_FILENAME)
            if os.path.isfile(fallback) and (
                allow_stale_results or not stale_after_resume
            ):
                resolved_result = fallback
    if not resolved_result:
        if stale_after_resume and not explicit_result:
            raise FinalReviewError(
                "stale results after resume: run download (or pass --result / "
                "--allow-stale-results) before final-review-ingest-results; "
                "pre-resume results.jsonl is not accepted automatically"
            )
        raise FinalReviewError(
            "result JSONL not found; pass --result or run download first"
        )

    rows = load_result_jsonl(resolved_result)
    # Only replace findings for units present in this result set.
    result_keys = {
        str(r.get("key") or r.get("unit_id") or "")
        for r in rows
        if isinstance(r, Mapping)
    }
    # Also treat running units as candidates for replacement on missing-row fail.
    for unit in units:
        if str(unit.get("status") or "") == STATUS_RUNNING:
            result_keys.add(str(unit.get("unit_id") or ""))

    ingested = ingest_result_rows(
        units,
        rows,
        provider=provider,
        model=model or str(manifest.get("model") or ""),
        extract_text=extract_text,
    )
    merged_findings = merge_findings_preserve_selection(
        existing_findings,
        ingested["findings"],
        replaced_unit_ids={k for k in result_keys if k},
    )

    manifest["result_jsonl_path"] = resolved_result
    manifest["job_state"] = "RESULTS_INGESTED"
    paths = persist_campaign_state(
        package_dir,
        manifest=manifest,
        snapshot=snapshot,
        units=ingested["units"],
        findings=merged_findings,
    )
    return {
        "paths": paths,
        "summary": {
            **ingested["summary"],
            "finding_count": len(merged_findings),
        },
        "status": collect_campaign_status(
            package={
                "manifest": {**manifest, "_package_dir": package_dir},
                "units": ingested["units"],
                "findings": merged_findings,
                "snapshot": snapshot,
            }
        ),
    }


def run_units_with_generate(
    units: Sequence[Mapping[str, Any]],
    generate: Callable[[str, str], str],
    *,
    force: bool = False,
    live_context_digest: str = "",
    shared_context: Mapping[str, Any] | None = None,
    provider: str = "mock",
    model: str = "",
) -> dict[str, Any]:
    """Sync helper for tests: *generate(system, user) -> response_text*."""
    plan = plan_units_for_run(
        units, force=force, live_context_digest=live_context_digest
    )
    result_rows: list[dict[str, Any]] = []
    for unit in plan["to_run"]:
        system = build_system_instruction()
        user = build_user_prompt(unit, shared_context=shared_context)
        try:
            text = generate(system, user)
            result_rows.append(
                {
                    "key": unit.get("unit_id"),
                    "response_text": text,
                    "model": model or unit.get("model") or "",
                }
            )
        except Exception as exc:  # noqa: BLE001
            result_rows.append({"key": unit.get("unit_id"), "error": str(exc)})

    # Merge skip units as-is with run results.
    return ingest_result_rows(
        plan["units"],
        result_rows,
        provider=provider,
        model=model,
        extract_text=lambda payload: str(payload or ""),
    )
