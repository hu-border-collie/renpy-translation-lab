# -*- coding: utf-8 -*-
from context_engine.rag_memory import truncate_text
from context_engine import story_memory
from foundation.source_location import json_source_location


def format_glossary_hits_block(hits, empty_label="(none)"):
    if not hits:
        return empty_label
    lines = []
    for hit in hits:
        source = hit.get("source", "")
        target = hit.get("target", "")
        if not source:
            continue
        if source == target:
            lines.append(f"- Keep unchanged: {source}")
        else:
            lines.append(f"- {source} -> {target}")
    return "\n".join(lines) if lines else empty_label


def _mv_hit_provenance_lines(hit):
    if not isinstance(hit, dict):
        return []
    if hit.get("engine") != "rpgmaker_mv" and not hit.get("mv_scope") and not hit.get("content_role"):
        return []
    scope = str(hit.get("mv_scope") or "timeline_unknown")
    role = str(hit.get("content_role") or "unknown")
    act = str(hit.get("act") or "unknown")
    segment = str(hit.get("segment") or "unknown")
    route = str(hit.get("route") or "unknown")
    speaker_name = str(hit.get("speaker_name") or "unknown")
    speaker_id = str(hit.get("speaker_id") or "unknown")
    if speaker_name != "unknown" and speaker_id != "unknown":
        speaker_label = f"{speaker_name} (id={speaker_id})"
    else:
        speaker_label = speaker_name if speaker_name != "unknown" else speaker_id
    evidence = str(hit.get("evidence_source") or "unknown")
    lines = [
        f"  Provenance: scope={scope} | role={role} | act={act} | segment={segment} | route={route} | speaker={speaker_label} | evidence={evidence}"
    ]
    if hit.get("cross_act_warning") or scope in {"later_act", "cross_act", "other_route"}:
        lines.append(
            "  Boundary: cross-scene reference only; do not leak later-act, cross-act, or other-route identity, relationship, or outcome into current target."
        )
    return lines


def format_history_hits_block(
    hits,
    empty_label="(none)",
    char_limit=220,
    include_source_text=True,
):
    if not hits:
        return empty_label
    lines = []
    for hit in hits:
        file_rel_path = hit.get("file_rel_path", "")
        line_start = hit.get("line_start", "")
        line_end = hit.get("line_end", "")
        score = float(hit.get("score", 0.0))
        quality = hit.get("quality_state", "")
        raw_source_text = hit.get("source_text", "")
        raw_translated_text = hit.get("translated_text", "") or raw_source_text
        source_text = truncate_text(raw_source_text, char_limit)
        translated_text = truncate_text(raw_translated_text, char_limit)
        location = json_source_location(hit) or f"{file_rel_path}:{line_start}-{line_end}"
        prefix = f"- [{location} score={score:.3f} quality={quality}]"
        if include_source_text and source_text and translated_text and raw_source_text != raw_translated_text:
            lines.append(f"{prefix} Source: {source_text} -> Translation: {translated_text}")
        else:
            lines.append(f"{prefix} Translation: {translated_text}")
        lines.extend(_mv_hit_provenance_lines(hit))
    return "\n".join(lines) if lines else empty_label


def format_source_hits_block(hits, empty_label="(none)"):
    if not hits:
        return empty_label
    lines = []
    for hit in hits:
        file_rel_path = hit.get("file_rel_path", "")
        line_start = hit.get("line_start", "")
        line_end = hit.get("line_end", "")
        score = float(hit.get("score", 0.0))
        source_text = hit.get("source_text", "")
        location = json_source_location(hit) or f"{file_rel_path}:{line_start}-{line_end}"
        prefix = f"- [{location} score={score:.3f}]"
        lines.append(f"{prefix} Source excerpt: {source_text}")
        lines.extend(_mv_hit_provenance_lines(hit))
    return "\n".join(lines) if lines else empty_label


def format_project_brief_block(brief_text, *, diagnostics="", empty_label="(none)"):
    text = str(brief_text or "").strip()
    if not text:
        return empty_label
    if diagnostics:
        return f"{text}\n\n[{diagnostics}]"
    return text


def format_project_local_context_block(labels=None, routes=None, diagnostics=""):
    sections = []
    for label in labels or []:
        label_id = str((label or {}).get("label_id") or (label or {}).get("id") or "")
        summary = str((label or {}).get("summary") or "").strip()
        if summary:
            sections.append(f"### Label: {label_id}\n{summary}")
    for route in routes or []:
        route_id = str((route or {}).get("route_id") or (route or {}).get("id") or "")
        summary = str((route or {}).get("summary") or "").strip()
        if summary:
            sections.append(f"### Route: {route_id}\n{summary}")
    if diagnostics and sections:
        sections.append(f"[{diagnostics}]")
    return "\n\n".join(sections)


def build_reference_blocks(
    *,
    include_translation_memory=True,
    glossary_hits=None,
    history_hits=None,
    story_hits=None,
    source_hits=None,
    project_brief_text="",
    project_brief_diagnostics="",
    project_local_labels=None,
    project_local_routes=None,
    project_local_diagnostics="",
    history_char_limit=220,
    story_char_limit=1200,
    include_source_text=True,
    empty_label="(none)",
    story_block_suffix="\n\n",
):
    blocks = []
    if include_translation_memory:
        blocks.append(
            "LOCKED TERMS:\n"
            f"{format_glossary_hits_block(glossary_hits or [], empty_label)}\n\n"
            "RETRIEVED MEMORY:\n"
            f"{format_history_hits_block(history_hits or [], empty_label, history_char_limit, include_source_text)}\n\n"
        )
    brief = str(project_brief_text or "").strip()
    if brief:
        blocks.append(
            "PROJECT BRIEF:\n"
            f"{format_project_brief_block(brief, diagnostics=project_brief_diagnostics, empty_label=empty_label)}\n\n"
        )
    local_context = format_project_local_context_block(
        project_local_labels,
        project_local_routes,
        project_local_diagnostics,
    )
    if local_context:
        blocks.append(f"PROJECT LOCAL CONTEXT:\n{local_context}\n\n")
    if source_hits:
        blocks.append(
            "RELATED PROJECT CONTEXT:\n"
            f"{format_source_hits_block(source_hits, empty_label)}\n\n"
        )
    if story_memory.has_story_hits(story_hits):
        blocks.append(
            "STORY MEMORY:\n"
            f"{story_memory.format_story_hits_block(story_hits, story_char_limit)}"
            f"{story_block_suffix}"
        )
    return "".join(blocks)
