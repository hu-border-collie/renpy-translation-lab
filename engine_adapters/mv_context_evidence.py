"""Evidence-backed MV narrative context, content-role isolation, and anti-spoiler checks.

All timeline (act/segment/route) and speaker attributions default to ``unknown``.
This module forbids deriving narrative timeline or speaker identity solely from
map numbers (e.g. ``Map001.json``), event IDs, face indices (``message_settings``),
or popup bubble IDs (``\\pop[N]``).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .project_config import _reject_constant, _unique_object
from .rpgmaker_mv_controls import control_spans
from .rpgmaker_mv_fields import DISPLAY_ROLES

CONTEXT_METADATA_SCHEMA_VERSION = 1
UNKNOWN_VALUE = "unknown"

VALID_CONTENT_ROLES = frozenset({"narrative", "menu", "title", "choice", "display"})
NARRATIVE_ROLES = frozenset({"narrative", "choice"})
MENU_NOISE_ROLES = frozenset({"menu", "title"})
VALID_EPISTEMIC_KINDS = frozenset({"identity", "relationship", "outcome"})

FORBIDDEN_EVIDENCE_SOURCES = frozenset({
    "map_number_only",
    "face_id_only",
    "popup_id_only",
    "bubble_id_only",
    "heuristic_guess",
    "map_index",
    "message_face",
    "event_id_only",
})

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_DISPLAY_ARG_RE = re.compile(r"^\\[IiCc]\[[0-9]+\]$")
_SEMANTIC_ARG_RE = re.compile(r"^\\[VvNnPp]\[[0-9]+\]$")
_DISPLAY_SINGLE_RE = re.compile(r"^\\[\$.|!><^{}]$")
_SEMANTIC_SINGLE_RE = re.compile(r"^\\[Gg]$")
_POPUP_RE = re.compile(r"^\\pop\[-?[0-9]+\]$")
_PERCENT_RE = re.compile(r"^%[0-9]+$")
_FALLBACK_TOKEN_RE = re.compile(
    r"\\pop\[-?[0-9]+\]|\\[VvNnPpIiCc]\[[0-9]+\]|\\\\|\\ |\\[Gg$.|!><^{}]|%[0-9]+"
)
_WHITESPACE_RE = re.compile(r"\s+")

_UI_MENU_TOKEN_RE = re.compile(
    r"^(?:"
    r"save|load|cancel|back|return|exit|quit|close|status|equip|equipment|item|items|"
    r"skill|skills|option|options|config|settings|menu|shop|buy|sell|yes|no|confirm|"
    r"skip|log|title|help|archive|gallery|continue|new game|next|previous|ok|retry|"
    r"保存|存档|读档|读取|取消|返回|退出|关闭|状态|装备|道具|物品|技能|设置|选项|"
    r"菜单|商店|购买|出售|是|否|确认|确定|跳过|履历|标题|帮助|图鉴|继续|新游戏|下一项|上一项|重试"
    r")$",
    re.IGNORECASE,
)
_BANNER_BRACKET_RE = re.compile(r"^(?:【[^】]{1,28}】|\[[^\]]{1,28}\]|={2,}[^=]{1,28}={2,}|─{2,}[^─]{1,28}─{2,})$")
_SENTENCE_PUNCT_RE = re.compile(r"[。！？.!?…—]")


@dataclass(frozen=True)
class MvSpeakerEvidence:
    """Verified speaker attribution backed by an explicit non-heuristic source."""

    speaker_id: str = UNKNOWN_VALUE
    name: str = UNKNOWN_VALUE
    role: str = UNKNOWN_VALUE
    evidence_source: str = UNKNOWN_VALUE
    evidence_note: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "speaker_id": self.speaker_id,
            "name": self.name,
            "role": self.role,
            "evidence_source": self.evidence_source,
            "evidence_note": self.evidence_note,
        }


@dataclass(frozen=True)
class MvEpistemicGuard:
    """Explicit early-reveal guard preventing future identity/relationship/outcome leaks."""

    guard_id: str
    kind: str
    forbidden_terms: tuple[str, ...]
    source_act: str = UNKNOWN_VALUE
    source_route: str = UNKNOWN_VALUE
    blocked_before_acts: tuple[str, ...] = ()
    blocked_routes: tuple[str, ...] = ()
    allowed_acts: tuple[str, ...] = ()
    evidence_source: str = UNKNOWN_VALUE
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "guard_id": self.guard_id,
            "kind": self.kind,
            "forbidden_terms": list(self.forbidden_terms),
            "source_act": self.source_act,
            "source_route": self.source_route,
            "blocked_before_acts": list(self.blocked_before_acts),
            "blocked_routes": list(self.blocked_routes),
            "allowed_acts": list(self.allowed_acts),
            "evidence_source": self.evidence_source,
            "note": self.note,
        }


@dataclass(frozen=True)
class MvOccurrenceContext:
    """Normalized narrative position and speaker metadata for one MV occurrence."""

    act: str = UNKNOWN_VALUE
    segment: str = UNKNOWN_VALUE
    route: str = UNKNOWN_VALUE
    content_role: str = UNKNOWN_VALUE
    speaker_id: str = UNKNOWN_VALUE
    speaker_name: str = UNKNOWN_VALUE
    speaker_role: str = UNKNOWN_VALUE
    evidence_source: str = UNKNOWN_VALUE
    evidence_note: str = ""

    def to_evidence_dict(self) -> dict[str, str]:
        return {
            "act": self.act,
            "segment": self.segment,
            "route": self.route,
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "speaker_role": self.speaker_role,
            "evidence_source": self.evidence_source,
            "evidence_note": self.evidence_note,
        }


UNKNOWN_OCCURRENCE_CONTEXT = MvOccurrenceContext()


@dataclass(frozen=True)
class MvContextMetadata:
    """Digest-bound external metadata map and epistemic guards for an MV snapshot."""

    digest: str
    path: str
    act_order: tuple[str, ...]
    entry_by_unit_id: dict[str, MvOccurrenceContext]
    epistemic_guards: tuple[MvEpistemicGuard, ...] = ()

    def for_unit(self, unit_id: str) -> MvOccurrenceContext:
        return self.entry_by_unit_id.get(unit_id, UNKNOWN_OCCURRENCE_CONTEXT)


def _clean_text_field(value: Any, *, field_name: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"MV context metadata field {field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned and not allow_empty:
        raise ValueError(f"MV context metadata field {field_name} cannot be empty.")
    return cleaned


def _validate_evidence(evidence: Any, *, label: str) -> tuple[str, str]:
    if not isinstance(evidence, dict):
        raise ValueError(f"MV context metadata {label} requires an explicit evidence object.")
    source = _clean_text_field(evidence.get("source"), field_name=f"{label}.evidence.source")
    normalized = source.lower()
    if normalized in FORBIDDEN_EVIDENCE_SOURCES:
        raise ValueError(
            f"MV context metadata {label} uses forbidden sole evidence source '{source}'. "
            "Map numbers, event IDs, face indices, and popup bubble IDs cannot assert timeline or speaker identity."
        )
    note = evidence.get("note", "")
    if not isinstance(note, str):
        raise ValueError(f"MV context metadata {label}.evidence.note must be a string.")
    return source, note.strip()


def _validate_string_list(value: Any, *, field_name: str, allow_empty: bool = True) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"MV context metadata {field_name} must be a list of strings.")
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = _clean_text_field(item, field_name=f"{field_name}[]")
        if text not in seen:
            seen.add(text)
            result.append(text)
    if not allow_empty and not result:
        raise ValueError(f"MV context metadata {field_name} cannot be empty.")
    return tuple(result)


def _validate_json_path(value: Any, *, field_name: str) -> tuple[int | str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"MV context metadata {field_name} must be a non-empty JSON path list.")
    parts: list[int | str] = []
    for part in value:
        if (type(part) is int and part >= 0) or (type(part) is str and part):
            parts.append(part)
        else:
            raise ValueError(f"Invalid path component in MV context metadata {field_name}.")
    return tuple(parts)


def read_context_metadata(path: Path) -> tuple[str, dict[str, Any]]:
    """Read and strictly validate a schema-1 MV context metadata JSON file."""
    try:
        raw = path.read_bytes()
        payload = json.loads(
            raw.decode("utf-8-sig"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"MV context metadata cannot be read: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("MV context metadata must be a JSON object.")
    allowed_top = {
        "schema_version", "engine", "source_files", "act_order", "entries", "epistemic_guards",
    }
    extra_top = set(payload) - allowed_top
    if extra_top:
        raise ValueError(f"Unexpected MV context metadata keys: {', '.join(sorted(extra_top))}.")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != CONTEXT_METADATA_SCHEMA_VERSION:
        raise ValueError("Invalid MV context metadata schema_version; expected integer 1.")
    if payload.get("engine") != "rpgmaker_mv":
        raise ValueError("Invalid MV context metadata engine; expected 'rpgmaker_mv'.")

    files = payload.get("source_files")
    if not isinstance(files, dict) or not files:
        raise ValueError("MV context metadata requires a non-empty source_files digest map.")
    for rel_path, digest in files.items():
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ValueError("MV context metadata source_files keys must be non-empty relative paths.")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise ValueError(f"MV context metadata requires SHA-256 hex digest for {rel_path}.")

    act_order = _validate_string_list(payload.get("act_order"), field_name="act_order", allow_empty=True)
    if UNKNOWN_VALUE in {a.lower() for a in act_order}:
        raise ValueError("MV context metadata act_order cannot contain 'unknown'.")
    if len(act_order) != len(payload.get("act_order") or []):
        raise ValueError("MV context metadata act_order contains duplicate acts.")

    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError("MV context metadata entries must be a list.")
    allowed_entry_keys = {
        "file_rel_path", "occurrence_id", "json_path", "event_id", "page_index",
        "common_event_id", "command_index_range", "act", "segment", "route",
        "content_role", "speaker", "evidence",
    }
    for idx, entry in enumerate(entries):
        label = f"entries[{idx}]"
        if not isinstance(entry, dict):
            raise ValueError(f"MV context metadata {label} must be an object.")
        extra_keys = set(entry) - allowed_entry_keys
        if extra_keys:
            raise ValueError(f"Unexpected keys in MV context metadata {label}: {', '.join(sorted(extra_keys))}.")
        rel_path = _clean_text_field(entry.get("file_rel_path"), field_name=f"{label}.file_rel_path")
        if rel_path not in files:
            raise ValueError(f"MV context metadata {label}.file_rel_path '{rel_path}' is missing from source_files.")
        has_selector = any(
            key in entry for key in ("occurrence_id", "json_path", "event_id", "common_event_id")
        )
        if not has_selector:
            raise ValueError(
                f"MV context metadata {label} must specify at least one locator selector "
                "(occurrence_id, json_path, event_id, or common_event_id)."
            )
        if "occurrence_id" in entry:
            _clean_text_field(entry["occurrence_id"], field_name=f"{label}.occurrence_id")
        if "json_path" in entry:
            _validate_json_path(entry["json_path"], field_name=f"{label}.json_path")
        if "event_id" in entry and (type(entry["event_id"]) is not int or entry["event_id"] < 1):
            raise ValueError(f"MV context metadata {label}.event_id must be a positive integer.")
        if "page_index" in entry and (type(entry["page_index"]) is not int or entry["page_index"] < 0):
            raise ValueError(f"MV context metadata {label}.page_index must be a non-negative integer.")
        if "common_event_id" in entry and (type(entry["common_event_id"]) is not int or entry["common_event_id"] < 1):
            raise ValueError(f"MV context metadata {label}.common_event_id must be a positive integer.")
        if "command_index_range" in entry:
            rng = entry["command_index_range"]
            if (
                not isinstance(rng, list) or len(rng) != 2
                or type(rng[0]) is not int or type(rng[1]) is not int
                or rng[0] < 0 or rng[1] < rng[0]
            ):
                raise ValueError(f"MV context metadata {label}.command_index_range must be [start, end] integers.")
        for text_key in ("act", "segment", "route"):
            if text_key in entry:
                _clean_text_field(entry[text_key], field_name=f"{label}.{text_key}")
        if "content_role" in entry:
            role = _clean_text_field(entry["content_role"], field_name=f"{label}.content_role")
            if role not in VALID_CONTENT_ROLES:
                raise ValueError(f"MV context metadata {label}.content_role '{role}' is invalid.")
        _validate_evidence(entry.get("evidence"), label=label)
        if "speaker" in entry and entry["speaker"] is not None:
            speaker = entry["speaker"]
            if not isinstance(speaker, dict):
                raise ValueError(f"MV context metadata {label}.speaker must be an object.")
            extra_speaker = set(speaker) - {"speaker_id", "name", "role", "evidence"}
            if extra_speaker:
                raise ValueError(f"Unexpected keys in {label}.speaker: {', '.join(sorted(extra_speaker))}.")
            _clean_text_field(speaker.get("speaker_id"), field_name=f"{label}.speaker.speaker_id")
            _clean_text_field(speaker.get("name"), field_name=f"{label}.speaker.name")
            if "role" in speaker:
                _clean_text_field(speaker["role"], field_name=f"{label}.speaker.role")
            if "evidence" in speaker:
                _validate_evidence(speaker["evidence"], label=f"{label}.speaker")

    guards = payload.get("epistemic_guards", [])
    if not isinstance(guards, list):
        raise ValueError("MV context metadata epistemic_guards must be a list.")
    allowed_guard_keys = {
        "guard_id", "kind", "forbidden_terms", "source_act", "source_route",
        "blocked_before_acts", "blocked_routes", "allowed_acts", "evidence", "note",
    }
    seen_guards: set[str] = set()
    for idx, guard in enumerate(guards):
        label = f"epistemic_guards[{idx}]"
        if not isinstance(guard, dict):
            raise ValueError(f"MV context metadata {label} must be an object.")
        extra_guard = set(guard) - allowed_guard_keys
        if extra_guard:
            raise ValueError(f"Unexpected keys in {label}: {', '.join(sorted(extra_guard))}.")
        guard_id = _clean_text_field(guard.get("guard_id"), field_name=f"{label}.guard_id")
        if guard_id in seen_guards:
            raise ValueError(f"Duplicate MV epistemic guard_id: {guard_id}.")
        seen_guards.add(guard_id)
        kind = _clean_text_field(guard.get("kind"), field_name=f"{label}.kind")
        if kind not in VALID_EPISTEMIC_KINDS:
            raise ValueError(
                f"MV context metadata {label}.kind '{kind}' must be one of {sorted(VALID_EPISTEMIC_KINDS)}."
            )
        _validate_string_list(guard.get("forbidden_terms"), field_name=f"{label}.forbidden_terms", allow_empty=False)
        for opt_key in ("source_act", "source_route"):
            if opt_key in guard:
                _clean_text_field(guard[opt_key], field_name=f"{label}.{opt_key}")
        for list_key in ("blocked_before_acts", "blocked_routes", "allowed_acts"):
            if list_key in guard:
                _validate_string_list(guard[list_key], field_name=f"{label}.{list_key}", allow_empty=True)
        _validate_evidence(guard.get("evidence"), label=label)
        if "note" in guard and not isinstance(guard["note"], str):
            raise ValueError(f"MV context metadata {label}.note must be a string.")

    return hashlib.sha256(raw).hexdigest(), payload


def _entry_specificity(entry: Mapping[str, Any]) -> int:
    if "occurrence_id" in entry:
        return 60
    if "json_path" in entry:
        return 50
    if "command_index_range" in entry:
        if "page_index" in entry:
            return 42
        return 40
    if "event_id" in entry and "page_index" in entry:
        return 30
    if "event_id" in entry or "common_event_id" in entry:
        return 20
    return 10


def _entry_matches_occurrence(entry: Mapping[str, Any], row: Any) -> bool:
    addr = row.locator.locator
    if entry.get("file_rel_path") != addr.get("file_rel_path"):
        return False
    if "occurrence_id" in entry and entry["occurrence_id"] != row.occurrence_id:
        return False
    if "json_path" in entry and tuple(entry["json_path"]) != tuple(addr.get("json_path") or ()):
        return False
    if "event_id" in entry and entry["event_id"] != addr.get("event_id"):
        return False
    if "page_index" in entry and entry["page_index"] != addr.get("page_index"):
        return False
    if "common_event_id" in entry and entry["common_event_id"] != addr.get("common_event_id"):
        return False
    if "command_index_range" in entry:
        cmd_idx = addr.get("command_index")
        start, end = entry["command_index_range"]
        if type(cmd_idx) is not int or not (start <= cmd_idx <= end):
            return False
    return True


def _build_occurrence_context(entry: Mapping[str, Any]) -> MvOccurrenceContext:
    evidence_source, evidence_note = _validate_evidence(entry.get("evidence"), label="entry")
    speaker = entry.get("speaker")
    speaker_id = UNKNOWN_VALUE
    speaker_name = UNKNOWN_VALUE
    speaker_role = UNKNOWN_VALUE
    if isinstance(speaker, dict):
        speaker_id = speaker["speaker_id"].strip()
        speaker_name = speaker["name"].strip()
        speaker_role = str(speaker.get("role") or UNKNOWN_VALUE).strip() or UNKNOWN_VALUE
        if isinstance(speaker.get("evidence"), dict):
            sp_source, sp_note = _validate_evidence(speaker["evidence"], label="speaker")
            evidence_source = f"{evidence_source};speaker:{sp_source}"
            if sp_note:
                evidence_note = f"{evidence_note}; {sp_note}".strip("; ")
    return MvOccurrenceContext(
        act=str(entry.get("act") or UNKNOWN_VALUE).strip() or UNKNOWN_VALUE,
        segment=str(entry.get("segment") or UNKNOWN_VALUE).strip() or UNKNOWN_VALUE,
        route=str(entry.get("route") or UNKNOWN_VALUE).strip() or UNKNOWN_VALUE,
        content_role=str(entry.get("content_role") or UNKNOWN_VALUE).strip() or UNKNOWN_VALUE,
        speaker_id=speaker_id,
        speaker_name=speaker_name,
        speaker_role=speaker_role,
        evidence_source=evidence_source,
        evidence_note=evidence_note,
    )


def bind_context_metadata(path: Path, project: Any, occurrences: Sequence[Any]) -> MvContextMetadata:
    """Validate source digests and resolve evidence entries onto current occurrences."""
    digest, payload = read_context_metadata(path)
    documents = project.document_by_path()
    for rel_path, expected_sha in payload["source_files"].items():
        if rel_path not in documents or documents[rel_path].sha256 != expected_sha:
            raise ValueError(f"MV context metadata source file changed or missing: {rel_path}.")

    act_order = tuple(payload.get("act_order") or ())
    matched_by_unit: dict[str, list[tuple[int, MvOccurrenceContext]]] = {}
    for entry in payload["entries"]:
        spec = _entry_specificity(entry)
        ctx = _build_occurrence_context(entry)
        for row in occurrences:
            if _entry_matches_occurrence(entry, row):
                matched_by_unit.setdefault(row.unit.id, []).append((spec, ctx))

    entry_by_unit_id: dict[str, MvOccurrenceContext] = {}
    for unit_id, candidates in matched_by_unit.items():
        max_spec = max(spec for spec, _ in candidates)
        top = [ctx for spec, ctx in candidates if spec == max_spec]
        if len(top) > 1 and any(item != top[0] for item in top[1:]):
            raise ValueError(
                f"Conflicting MV context metadata entries at equal specificity for unit {unit_id}."
            )
        entry_by_unit_id[unit_id] = top[0]

    guards: list[MvEpistemicGuard] = []
    for raw_guard in payload.get("epistemic_guards") or []:
        ev_source, _ = _validate_evidence(raw_guard.get("evidence"), label=f"guard:{raw_guard['guard_id']}")
        guards.append(
            MvEpistemicGuard(
                guard_id=raw_guard["guard_id"].strip(),
                kind=raw_guard["kind"].strip(),
                forbidden_terms=tuple(t.strip() for t in raw_guard["forbidden_terms"] if t.strip()),
                source_act=str(raw_guard.get("source_act") or UNKNOWN_VALUE).strip() or UNKNOWN_VALUE,
                source_route=str(raw_guard.get("source_route") or UNKNOWN_VALUE).strip() or UNKNOWN_VALUE,
                blocked_before_acts=tuple(raw_guard.get("blocked_before_acts") or ()),
                blocked_routes=tuple(raw_guard.get("blocked_routes") or ()),
                allowed_acts=tuple(raw_guard.get("allowed_acts") or ()),
                evidence_source=ev_source,
                note=str(raw_guard.get("note") or "").strip(),
            )
        )

    return MvContextMetadata(
        digest=digest,
        path=str(path),
        act_order=act_order,
        entry_by_unit_id=entry_by_unit_id,
        epistemic_guards=tuple(guards),
    )


def mv_block_name(addr: Mapping[str, Any]) -> str:
    """Return a canonical event/page boundary name for local context isolation."""
    rel_path = str(addr.get("file_rel_path") or "")
    if "event_id" in addr and "page_index" in addr:
        return f"map:{rel_path}:event:{addr['event_id']}:page:{addr['page_index']}"
    if "event_id" in addr:
        return f"map:{rel_path}:event:{addr['event_id']}"
    if "common_event_id" in addr:
        return f"common_event:{addr['common_event_id']}"
    if "troop_id" in addr and "page_index" in addr:
        return f"troop:{addr['troop_id']}:page:{addr['page_index']}"
    return f"file:{rel_path}"


def _classify_control_token(token: str) -> str:
    if _POPUP_RE.fullmatch(token):
        return "display"
    if _DISPLAY_ARG_RE.fullmatch(token):
        return "display"
    if _DISPLAY_SINGLE_RE.fullmatch(token):
        return "display"
    if token == "\\ ":
        return "display"
    if _SEMANTIC_ARG_RE.fullmatch(token):
        return "semantic"
    if _SEMANTIC_SINGLE_RE.fullmatch(token):
        return "semantic"
    if _PERCENT_RE.fullmatch(token):
        return "semantic"
    if token == "\\\\":
        return "semantic"
    return "text"


def _canonicalize_semantic_token(token: str) -> str:
    if _SEMANTIC_ARG_RE.fullmatch(token) or _SEMANTIC_SINGLE_RE.fullmatch(token):
        return token.lower()
    return token


def mv_visible_text_key(
    text: str,
    *,
    message_styles: bool = False,
    text_role: str = "",
) -> tuple[str, str]:
    """Compute ``(visible_text, dedup_key)`` without mutating the original source text.

    Display-only control codes (``\\C[n]``, ``\\I[n]``, ``\\pop[n]``, ``\\{``,
    ``\\}``, wait/speed codes, ``\\ ``) are stripped ONLY from the returned
    visible text and dedup key. Semantic placeholders (``\\V[n]``, ``\\N[n]``,
    ``\\P[n]``, ``\\G``, ``%N``, ``\\\\``) are preserved so distinct variables
    or actors never collapse into the same dedup key.
    """
    raw = str(text or "")
    if not raw:
        return "", ""
    visible_parts: list[str] = []
    key_parts: list[str] = []
    try:
        spans = control_spans(raw, message_styles=message_styles, text_role=text_role)
    except ValueError:
        spans = []
        cursor = 0
        for match in _FALLBACK_TOKEN_RE.finditer(raw):
            spans.append((match.start(), match.end(), "fallback"))
            cursor = match.end()
        _ = cursor

    cursor = 0
    for start, end, kind in spans:
        if start > cursor:
            segment = raw[cursor:start]
            visible_parts.append(segment)
            key_parts.append(segment)
        token = raw[start:end]
        if kind == "boundary":
            visible_parts.append(" ")
            key_parts.append(" ")
        else:
            token_class = _classify_control_token(token)
            if token_class == "display":
                pass
            elif token_class == "semantic":
                visible_parts.append(token)
                key_parts.append(_canonicalize_semantic_token(token))
            else:
                visible_parts.append(token)
                key_parts.append(token)
        cursor = end
    if cursor < len(raw):
        tail = raw[cursor:]
        visible_parts.append(tail)
        key_parts.append(tail)

    visible_text = _WHITESPACE_RE.sub(" ", "".join(visible_parts)).strip()
    dedup_key = _WHITESPACE_RE.sub(" ", "".join(key_parts)).strip().casefold()
    # Preserve exact placeholder spelling if original text contained %1/%2 even in narrative.
    if not text_role and "%" in visible_text:
        dedup_key = re.sub(r"%([0-9]+)", r"%\1", dedup_key)
    return visible_text, dedup_key


def _extract_mv_meta_and_text(unit_or_row: Any) -> tuple[Mapping[str, Any], str, bool, str]:
    unit = getattr(unit_or_row, "unit", unit_or_row)
    metadata = getattr(unit, "metadata", None)
    if isinstance(metadata, Mapping):
        mv_context = metadata.get("mv_context") or {}
        text = str(getattr(unit, "source_text", None) or getattr(unit, "text", "") or "")
        message_styles = bool(metadata.get("mv_message_styles", False))
        text_role = str(metadata.get("mv_text_role") or "")
        return mv_context, text, message_styles, text_role
    if isinstance(unit_or_row, Mapping):
        mv_context = unit_or_row.get("mv_context") or unit_or_row
        text = str(unit_or_row.get("source_text") or unit_or_row.get("text") or "")
        message_styles = bool(unit_or_row.get("mv_message_styles", False))
        text_role = str(unit_or_row.get("mv_text_role") or mv_context.get("text_role") or "")
        return mv_context, text, message_styles, text_role
    return {}, "", False, ""


def _is_ui_menu_token(visible_text: str) -> bool:
    stripped = visible_text.strip(" \t\u3000:：-—[]【】()（）<>")
    if not stripped:
        return False
    return bool(_UI_MENU_TOKEN_RE.fullmatch(stripped))


def _is_banner_header(visible_text: str) -> bool:
    if not visible_text or _SENTENCE_PUNCT_RE.search(visible_text):
        return False
    if len(visible_text) > 40:
        return False
    return bool(_BANNER_BRACKET_RE.fullmatch(visible_text))


def classify_mv_occurrence(
    unit_or_row: Any,
    *,
    explicit_role: str = "",
    siblings: Sequence[Any] = (),
) -> str:
    """Classify one MV occurrence strictly per-occurrence without whole-block drops."""
    if explicit_role in VALID_CONTENT_ROLES:
        return explicit_role

    mv_context, source_text, message_styles, text_role = _extract_mv_meta_and_text(unit_or_row)
    role_hint = text_role or str(mv_context.get("kind") or "")
    if role_hint == "map_display_name":
        return "title"
    if role_hint in {"system_term", "system_message"}:
        return "menu"
    if role_hint in DISPLAY_ROLES:
        return "display"

    visible_text, _ = mv_visible_text_key(
        source_text, message_styles=message_styles, text_role=text_role if text_role in DISPLAY_ROLES else ""
    )
    cmd_index = mv_context.get("command_index")
    kind = str(mv_context.get("kind") or "")

    # Choice commands (102): distinguish UI menu choices from story choices.
    if kind == "choice":
        same_choice_texts: list[str] = [visible_text]
        preceded_by_menu_banner = False
        for sib in siblings:
            s_ctx, s_text, s_styles, s_role = _extract_mv_meta_and_text(sib)
            s_visible, _ = mv_visible_text_key(
                s_text, message_styles=s_styles, text_role=s_role if s_role in DISPLAY_ROLES else ""
            )
            if s_ctx.get("kind") == "choice" and s_ctx.get("command_index") == cmd_index:
                if s_visible != visible_text:
                    same_choice_texts.append(s_visible)
            elif (
                s_ctx.get("kind") == "message"
                and type(cmd_index) is int
                and type(s_ctx.get("command_index")) is int
                and s_ctx["command_index"] == cmd_index - 1
                and _is_banner_header(s_visible)
            ):
                preceded_by_menu_banner = True
        if preceded_by_menu_banner:
            return "menu"
        if same_choice_texts and all(_is_ui_menu_token(t) for t in same_choice_texts):
            return "menu"
        return "choice"

    # Message commands (401): ONLY classify standalone short menu/title banners.
    # Narrative dialogue inside 402 choice branches or after a banner MUST stay "narrative".
    if kind == "message":
        message_lines = mv_context.get("message_lines")
        is_single_line = (
            isinstance(message_lines, (list, tuple)) and len(message_lines) == 1
        ) or message_lines is None
        if is_single_line and _is_banner_header(visible_text):
            followed_by_choice = False
            for sib in siblings:
                s_ctx, _, _, _ = _extract_mv_meta_and_text(sib)
                if (
                    s_ctx.get("kind") == "choice"
                    and type(cmd_index) is int
                    and type(s_ctx.get("command_index")) is int
                    and s_ctx["command_index"] == cmd_index + 1
                ):
                    followed_by_choice = True
                    break
            if followed_by_choice or "menu" in visible_text.lower() or "菜单" in visible_text:
                return "menu"
            return "title"
        return "narrative"

    return "narrative"


def build_mv_context_enrichment(
    occurrences: Sequence[Any],
    context_metadata: MvContextMetadata | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute canonical block names, visible-text keys, roles, and evidenced metadata.

    Pure helper: never mutates ``Occurrence`` or ``TranslationUnit`` objects so
    strict canonical writeback identity checks remain intact.
    """
    by_block: dict[str, list[Any]] = {}
    for row in occurrences:
        addr = row.locator.locator
        block = mv_block_name(addr)
        by_block.setdefault(block, []).append(row)

    enrichment: dict[str, dict[str, Any]] = {}
    for block, rows in by_block.items():
        for row in rows:
            unit = row.unit
            ev = context_metadata.for_unit(unit.id) if context_metadata is not None else UNKNOWN_OCCURRENCE_CONTEXT
            explicit_role = ev.content_role if ev.content_role in VALID_CONTENT_ROLES else ""
            content_role = classify_mv_occurrence(row, explicit_role=explicit_role, siblings=rows)
            text_role = str(unit.metadata.get("mv_text_role") or "")
            message_styles = bool(unit.metadata.get("mv_message_styles", False))
            visible_text, dedup_key = mv_visible_text_key(
                unit.source_text,
                message_styles=message_styles,
                text_role=text_role if text_role in DISPLAY_ROLES else "",
            )
            info: dict[str, Any] = {
                "block_name": block,
                "content_role": content_role,
                "visible_text": visible_text,
                "visible_dedup_key": dedup_key,
                "narrative_evidence": ev.to_evidence_dict(),
                "scene_boundary": (
                    f"{ev.act}|{ev.segment}|{ev.route}"
                    if (ev.act != UNKNOWN_VALUE or ev.segment != UNKNOWN_VALUE or ev.route != UNKNOWN_VALUE)
                    else ""
                ),
                "route_id": ev.route if ev.route != UNKNOWN_VALUE else "",
                # Only populate speaker fields when explicitly evidenced (never from face/popup IDs).
                "speaker": ev.speaker_name if ev.speaker_name != UNKNOWN_VALUE else "",
                "speaker_name": ev.speaker_name if ev.speaker_name != UNKNOWN_VALUE else "",
                "speaker_id": (
                    ev.speaker_id if (ev.speaker_name != UNKNOWN_VALUE and ev.speaker_id != UNKNOWN_VALUE) else ""
                ),
            }
            enrichment[unit.id] = info
    return enrichment


def apply_enrichment_to_unit(unit: Any, info: Mapping[str, Any] | None) -> Any:
    """Return a shallow copy of ``unit`` carrying additive MV context enrichment.

    Leaves canonical ``metadata['mv_context']`` untouched so frozen manifest items
    continue to match ``adapter.extract_occurrences(...)`` verbatim during check/apply.
    """
    if not info:
        return unit
    from dataclasses import replace as dc_replace

    meta = dict(getattr(unit, "metadata", None) or {})
    meta["mv_context_evidence"] = {
        "block_name": info["block_name"],
        "content_role": info["content_role"],
        "visible_text": info["visible_text"],
        "visible_dedup_key": info["visible_dedup_key"],
        "narrative_evidence": dict(info["narrative_evidence"]),
    }
    meta["mv_content_role"] = info["content_role"]
    meta["mv_block_name"] = info["block_name"]
    meta["block_name"] = info["block_name"]
    meta["mv_visible_dedup_key"] = info["visible_dedup_key"]
    if info.get("scene_boundary"):
        meta["scene_boundary"] = info["scene_boundary"]
    if info.get("route_id"):
        meta["route_id"] = info["route_id"]
    return dc_replace(
        unit,
        speaker=str(info.get("speaker") or ""),
        speaker_name=str(info.get("speaker_name") or ""),
        speaker_id=str(info.get("speaker_id") or ""),
        metadata=meta,
    )


def enrich_mv_occurrences(
    occurrences: Sequence[Any],
    context_metadata: MvContextMetadata | None = None,
) -> dict[str, dict[str, Any]]:
    """Return the enrichment map without mutating canonical ``Occurrence`` objects."""
    return build_mv_context_enrichment(occurrences, context_metadata)


def classify_hit_relation(
    target_meta: Mapping[str, Any],
    hit_meta: Mapping[str, Any],
    *,
    act_order: Sequence[str] = (),
) -> str:
    """Classify scope between a target chunk and a retrieved hit without map-number guessing."""
    target_file = str(target_meta.get("file_rel_path") or "")
    target_block = str(target_meta.get("block_name") or "")
    target_act = str(target_meta.get("act") or UNKNOWN_VALUE)
    target_route = str(target_meta.get("route") or UNKNOWN_VALUE)

    hit_file = str(hit_meta.get("file_rel_path") or "")
    hit_block = str(hit_meta.get("block_name") or "")
    hit_act = str(hit_meta.get("act") or UNKNOWN_VALUE)
    hit_route = str(hit_meta.get("route") or UNKNOWN_VALUE)

    if (
        target_route != UNKNOWN_VALUE
        and hit_route != UNKNOWN_VALUE
        and hit_route != target_route
    ):
        return "other_route"

    if (
        target_act != UNKNOWN_VALUE
        and hit_act != UNKNOWN_VALUE
        and hit_act != target_act
    ):
        order_list = list(act_order)
        if target_act in order_list and hit_act in order_list:
            return "later_act" if order_list.index(hit_act) > order_list.index(target_act) else "earlier_act"
        return "cross_act"

    if (
        target_file
        and hit_file
        and target_file == hit_file
        and target_block
        and hit_block
        and target_block == hit_block
    ):
        return "same_scene"

    if target_act == UNKNOWN_VALUE or hit_act == UNKNOWN_VALUE:
        return "timeline_unknown"

    return "cross_scene"


def summarize_target_metadata(
    target_items: Sequence[Any],
    occurrence_by_id: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize target roles and evidenced narrative metadata for a chunk."""
    role_counts: dict[str, int] = {}
    target_keys: set[str] = set()
    acts: set[str] = set()
    segments: set[str] = set()
    routes: set[str] = set()
    files: set[str] = set()
    blocks: set[str] = set()
    for item in target_items or []:
        item_id = ""
        row = None
        if isinstance(item, Mapping):
            item_id = str(item.get("id") or "")
            if occurrence_by_id and item_id in occurrence_by_id:
                row = occurrence_by_id[item_id]
            meta = row.unit.metadata if row is not None else (item.get("metadata") or item)
            file_rel = str((row.unit.file_rel_path if row is not None else item.get("file_rel_path")) or "")
        else:
            meta = getattr(item, "metadata", None) or {}
            file_rel = str(getattr(item, "file_rel_path", "") or "")
        mv_ctx = meta.get("mv_context_evidence") or meta.get("mv_context") or {}
        ev = mv_ctx.get("narrative_evidence") or {}
        role = str(mv_ctx.get("content_role") or meta.get("mv_content_role") or "")
        if role not in VALID_CONTENT_ROLES:
            role = classify_mv_occurrence(row if row is not None else item)
        role_counts[role] = role_counts.get(role, 0) + 1
        key = mv_ctx.get("visible_dedup_key")
        if not key:
            _, text, styles, text_role = _extract_mv_meta_and_text(row if row is not None else item)
            if not text and isinstance(item, Mapping):
                text = str(item.get("source") or "")
            _, key = mv_visible_text_key(
                text, message_styles=styles, text_role=text_role if text_role in DISPLAY_ROLES else "",
            )
        if key:
            target_keys.add(key)
        if file_rel:
            files.add(file_rel)
        block = str(mv_ctx.get("block_name") or meta.get("mv_block_name") or "")
        if block:
            blocks.add(block)
        for bucket, key in ((acts, "act"), (segments, "segment"), (routes, "route")):
            val = str(ev.get(key) or UNKNOWN_VALUE)
            if val != UNKNOWN_VALUE:
                bucket.add(val)

    return {
        "target_roles": role_counts,
        "target_visible_keys": sorted(target_keys),
        "has_narrative_targets": any(role_counts.get(r, 0) > 0 for r in NARRATIVE_ROLES),
        "file_rel_path": next(iter(files)) if len(files) == 1 else "",
        "block_name": next(iter(blocks)) if len(blocks) == 1 else "",
        "act": next(iter(acts)) if len(acts) == 1 else UNKNOWN_VALUE,
        "segment": next(iter(segments)) if len(segments) == 1 else UNKNOWN_VALUE,
        "route": next(iter(routes)) if len(routes) == 1 else UNKNOWN_VALUE,
    }


def _dedup_role_group(content_role: str) -> str:
    if content_role in MENU_NOISE_ROLES:
        return "menu_title"
    return "narrative_choice"


def postprocess_mv_hits(
    matches: Sequence[Mapping[str, Any]],
    target_summary: Mapping[str, Any],
    *,
    occurrence_by_id: Mapping[str, Any] | None = None,
    act_order: Sequence[str] = (),
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Isolate menu noise, dedup by visible text, and tag cross-scene/cross-act scopes.

    Cross-act hits are intentionally preserved with explicit ``scope`` provenance
    and boundary flags rather than dropped.
    """
    has_narrative = bool(target_summary.get("has_narrative_targets", True))
    kept: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    menu_filtered = 0
    dedup_dropped = 0
    target_keys = set(target_summary.get("target_visible_keys") or ())

    for match in matches or []:
        rec = dict(match)
        hit_id = str(rec.get("source_id") or rec.get("memory_id") or "")
        row = occurrence_by_id.get(hit_id) if occurrence_by_id and hit_id else None
        row_meta = (getattr(row.unit, "metadata", None) or {}) if row is not None else {}
        row_mv_ctx = row_meta.get("mv_context_evidence") or row_meta.get("mv_context") or {}
        row_ev = row_mv_ctx.get("narrative_evidence") or {}

        content_role = str(rec.get("content_role") or row_mv_ctx.get("content_role") or "")
        if content_role not in VALID_CONTENT_ROLES:
            content_role = classify_mv_occurrence(row if row is not None else rec)

        if has_narrative and content_role in MENU_NOISE_ROLES:
            menu_filtered += 1
            continue

        visible_text = rec.get("visible_text") or row_mv_ctx.get("visible_text")
        dedup_key = rec.get("visible_dedup_key") or row_mv_ctx.get("visible_dedup_key")
        if not dedup_key:
            text_role = str(rec.get("mv_text_role") or (row.unit.metadata.get("mv_text_role") if row is not None else "") or "")
            message_styles = bool(row.unit.metadata.get("mv_message_styles", False)) if row is not None else False
            visible_text, dedup_key = mv_visible_text_key(
                str(rec.get("source_text") or ""),
                message_styles=message_styles,
                text_role=text_role if text_role in DISPLAY_ROLES else "",
            )

        pair = (_dedup_role_group(content_role), str(dedup_key))
        # A reviewed bilingual history match can supply a useful translation.
        # Only source-only references duplicate the TARGET without adding one.
        is_target_copy = not rec.get("memory_id") and dedup_key in target_keys
        if dedup_key and (pair in seen_keys or is_target_copy):
            dedup_dropped += 1
            continue
        if dedup_key:
            seen_keys.add(pair)

        act = str(rec.get("act") or row_ev.get("act") or UNKNOWN_VALUE)
        segment = str(rec.get("segment") or row_ev.get("segment") or UNKNOWN_VALUE)
        route = str(rec.get("route") or row_ev.get("route") or UNKNOWN_VALUE)
        speaker_id = str(rec.get("speaker_id") or row_ev.get("speaker_id") or UNKNOWN_VALUE)
        speaker_name = str(rec.get("speaker_name") or row_ev.get("speaker_name") or UNKNOWN_VALUE)
        speaker_role = str(rec.get("speaker_role") or row_ev.get("speaker_role") or UNKNOWN_VALUE)
        evidence_source = str(rec.get("evidence_source") or row_ev.get("evidence_source") or UNKNOWN_VALUE)
        block_name = str(rec.get("block_name") or row_mv_ctx.get("block_name") or mv_block_name(rec))

        hit_meta = {
            "file_rel_path": str(rec.get("file_rel_path") or ""),
            "block_name": block_name,
            "act": act,
            "segment": segment,
            "route": route,
        }
        scope = classify_hit_relation(target_summary, hit_meta, act_order=act_order)
        cross_act_warning = scope in {"later_act", "cross_act", "other_route"}

        rec.update({
            "engine": "rpgmaker_mv",
            "content_role": content_role,
            "visible_text": str(visible_text or ""),
            "visible_dedup_key": str(dedup_key or ""),
            "block_name": block_name,
            "act": act,
            "segment": segment,
            "route": route,
            "speaker_id": speaker_id,
            "speaker_name": speaker_name,
            "speaker_role": speaker_role,
            "evidence_source": evidence_source,
            "mv_scope": scope,
            "cross_act_warning": cross_act_warning,
        })
        kept.append(rec)
        if top_k > 0 and len(kept) >= top_k:
            break

    diagnostics: dict[str, Any] = {
        "target_roles": dict(target_summary.get("target_roles") or {}),
        "menu_hits_filtered_count": menu_filtered,
        "dedup_dropped_count": dedup_dropped,
        **mv_scope_diagnostics(kept),
    }
    return kept, diagnostics


def mv_scope_diagnostics(kept: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit only evidence actually retained for the prompt, including partial excerpts."""
    scope_counts = Counter(row["mv_scope"] for row in kept)
    return {
        "same_scene_hit_count": scope_counts["same_scene"],
        "cross_scene_hit_count": scope_counts["cross_scene"],
        "cross_act_hit_count": scope_counts["cross_act"],
        "later_act_hit_count": scope_counts["later_act"],
        "earlier_act_hit_count": scope_counts["earlier_act"],
        "other_route_hit_count": scope_counts["other_route"],
        "unknown_timeline_hit_count": scope_counts["timeline_unknown"],
        "cross_act_spoiler_risk": bool(
            scope_counts["later_act"] > 0
            or scope_counts["cross_act"] > 0
            or scope_counts["other_route"] > 0
        ),
        "kept_hit_scopes": [
            {
                "id": str(row.get("source_id") or row.get("memory_id") or ""),
                "scope": row["mv_scope"],
                "content_role": row["content_role"],
                "act": row["act"],
                "route": row["route"],
                "speaker_id": row["speaker_id"],
                "speaker_name": row["speaker_name"],
            }
            for row in kept
        ],
    }


def _subject_local_text(subject: Mapping[str, Any], chunk: Mapping[str, Any] | None) -> str:
    parts: list[str] = [str(subject.get("source") or "")]
    if isinstance(chunk, Mapping):
        for key in ("context_past", "context_future", "context_between"):
            for entry in chunk.get(key) or []:
                if isinstance(entry, Mapping):
                    parts.append(str(entry.get("text") or entry.get("source") or ""))
                elif isinstance(entry, str):
                    parts.append(entry)
    return "\n".join(parts)


def _guard_applies(
    guard: MvEpistemicGuard,
    target_act: str,
    target_route: str,
    act_order: Sequence[str],
) -> bool:
    if target_act != UNKNOWN_VALUE and target_act in guard.allowed_acts:
        return False
    if target_act != UNKNOWN_VALUE and target_act in guard.blocked_before_acts:
        return True
    if target_route != UNKNOWN_VALUE and target_route in guard.blocked_routes:
        return True
    if (
        target_act != UNKNOWN_VALUE
        and guard.source_act != UNKNOWN_VALUE
        and target_act != guard.source_act
    ):
        order_list = list(act_order)
        if target_act in order_list and guard.source_act in order_list:
            if order_list.index(target_act) < order_list.index(guard.source_act):
                return True
    return False


def _term_matches(term: str, haystack: str) -> bool:
    if not term or not haystack:
        return False
    return term.casefold() in haystack.casefold()


def audit_mv_epistemic_leakage(
    subjects: Sequence[Mapping[str, Any]],
    *,
    snapshot: Any = None,
    manifest: Mapping[str, Any] | None = None,
    policy: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Detect early identity, relationship, or outcome leakage in MV translations."""
    from quality_review import translation_quality

    effective_policy = translation_quality.normalize_policy(policy)
    if (
        not effective_policy.get("enabled", True)
        or translation_quality.disposition_for(
            effective_policy, translation_quality.REASON_MV_EPISTEMIC_LEAK
        )
        == translation_quality.DISPOSITION_OFF
    ):
        return []

    context_meta: MvContextMetadata | None = getattr(snapshot, "context_metadata", None) if snapshot is not None else None
    guards = context_meta.epistemic_guards if context_meta is not None else ()
    act_order = context_meta.act_order if context_meta is not None else ()

    chunk_by_item_id: dict[str, Mapping[str, Any]] = {}
    if isinstance(manifest, Mapping):
        for chunk in manifest.get("chunks") or []:
            if not isinstance(chunk, Mapping):
                continue
            for item in chunk.get("items") or []:
                if isinstance(item, Mapping) and item.get("id"):
                    chunk_by_item_id[str(item["id"])] = chunk

    findings: list[dict[str, Any]] = []
    for subject in subjects or []:
        item_id = str(subject.get("item_id") or subject.get("id") or "")
        translated = str(subject.get("translation") or subject.get("translated") or "")
        if not translated.strip():
            continue
        ev = context_meta.for_unit(item_id) if context_meta is not None else UNKNOWN_OCCURRENCE_CONTEXT
        target_act = ev.act
        target_route = ev.route
        chunk = chunk_by_item_id.get(item_id)
        local_text = _subject_local_text(subject, chunk)

        # 1. Explicit epistemic guards (identity, relationship, outcome)
        for guard in guards:
            if not _guard_applies(guard, target_act, target_route, act_order):
                continue
            matched = [
                term
                for term in guard.forbidden_terms
                if _term_matches(term, translated) and not _term_matches(term, local_text)
            ]
            if matched:
                findings.append(
                    translation_quality.make_mv_epistemic_leak_finding(
                        subject,
                        policy=policy,
                        details={
                            "leak_kind": guard.kind,
                            "guard_id": guard.guard_id,
                            "matched_terms": matched,
                            "target_act": target_act,
                            "target_route": target_route,
                            "source_act": guard.source_act,
                            "source_route": guard.source_route,
                            "evidence_source": guard.evidence_source,
                            "note": guard.note,
                        },
                    )
                )

        # 2. Cross-act / later-act / other-route retrieved speaker-name leakage
        if isinstance(chunk, Mapping):
            kept_scopes: list[Any] = []
            for stats_key in ("retrieval_diagnostics", "source_index_stats", "rag_stats"):
                req_diag = chunk.get(stats_key)
                if not isinstance(req_diag, Mapping):
                    continue
                if isinstance(req_diag.get("kept_hit_scopes"), list):
                    kept_scopes.extend(req_diag["kept_hit_scopes"])
                mv_sub = req_diag.get("mv_context_diagnostics")
                if isinstance(mv_sub, Mapping) and isinstance(mv_sub.get("kept_hit_scopes"), list):
                    kept_scopes.extend(mv_sub["kept_hit_scopes"])
                si_sub = req_diag.get("source_index")
                if isinstance(si_sub, Mapping):
                    if isinstance(si_sub.get("kept_hit_scopes"), list):
                        kept_scopes.extend(si_sub["kept_hit_scopes"])
                    si_mv = si_sub.get("mv_context_diagnostics")
                    if isinstance(si_mv, Mapping) and isinstance(si_mv.get("kept_hit_scopes"), list):
                        kept_scopes.extend(si_mv["kept_hit_scopes"])
            seen_leak_terms: set[str] = set()
            for hit in kept_scopes:
                if not isinstance(hit, Mapping):
                    continue
                if hit.get("scope") not in {"later_act", "cross_act", "other_route"}:
                    continue
                sp_name = str(hit.get("speaker_name") or UNKNOWN_VALUE)
                if sp_name == UNKNOWN_VALUE or len(sp_name) < 2:
                    continue
                key = sp_name.casefold()
                if key in seen_leak_terms:
                    continue
                if _term_matches(sp_name, translated) and not _term_matches(sp_name, local_text):
                    seen_leak_terms.add(key)
                    findings.append(
                        translation_quality.make_mv_epistemic_leak_finding(
                            subject,
                            policy=policy,
                            details={
                                "leak_kind": "cross_act_term",
                                "guard_id": "",
                                "matched_terms": [sp_name],
                                "target_act": target_act,
                                "target_route": target_route,
                                "source_act": str(hit.get("act") or UNKNOWN_VALUE),
                                "source_route": str(hit.get("route") or UNKNOWN_VALUE),
                                "scope": str(hit.get("scope") or ""),
                                "evidence_source": "kept_hit_scopes",
                            },
                        )
                    )
    return findings
