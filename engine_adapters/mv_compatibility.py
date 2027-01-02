"""Read-only static RPG Maker MV compatibility investigation and review drafts.

This module inspects an MV game directory without executing game scripts or
modifying game/source/target materials or existing approval files. It separates
investigation reports and pending-review drafts from approved schema-1
``support_window_file`` inputs so unknown, conflicted, changed, or unreviewed
materials can never silently become approved.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import json
import re
from typing import Any, Mapping, Sequence
import unicodedata

from foundation.atomic_io import atomic_write_json, atomic_write_text

from .coverage import digest_json
from .project_config import (
    _reject_constant,
    _unique_object,
    detect_project_material,
    load_approved_support_window,
)
from .rpgmaker_mv import CORE_FILES


REPORT_KIND = "mv_compatibility_report"
REPORT_SCHEMA_VERSION = 1
DRAFT_KIND = "mv_support_window_draft"
DRAFT_SCHEMA_VERSION = 1

STATUS_VERIFIED = "verified"
STATUS_UNKNOWN = "unknown"
STATUS_MATERIAL_CHANGED = "material_changed"
STATUS_UNSUPPORTED = "unsupported"

MZ_CORE_FILES = tuple(
    f"js/rmmz_{name}.js"
    for name in ("core", "managers", "objects", "scenes", "sprites", "windows")
)

COMPATIBILITY_REPORT_FILENAME = "compatibility_report.json"
SUPPORT_WINDOW_DRAFT_FILENAME = "support_window_draft.json"
COMPATIBILITY_REVIEW_FILENAME = "compatibility_review.md"

_MAP_PATTERN = re.compile(r"data/Map[0-9]+\.json")
_MAP_FILENAME_PATTERN = re.compile(r"Map[0-9]+\.json")
_PLUGIN_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
_PLUGINS_ASSIGN_PATTERN = re.compile(r"\s*var\s+\$plugins\s*=\s*(\[.*\])\s*;?\s*", re.DOTALL)
_HEADER_CORE_VERSION = re.compile(
    r"\b(?P<kind>rpg|rmmz)_(?:core|managers|objects|scenes|sprites|windows)\.js\s+v?(?P<ver>\d+\.\d+(?:\.\d+)*(?:[A-Za-z0-9._-]*)?)",
    re.IGNORECASE,
)
_AT_VERSION = re.compile(
    r"@version\s+v?(?P<ver>\d+\.\d+(?:\.\d+)*(?:[A-Za-z0-9._-]*)?)",
    re.IGNORECASE,
)
_AT_TARGET = re.compile(r"(?:^|[ \t])@target[ \t]+([^@\r\n*;]+)", re.IGNORECASE)
_AT_AUTHOR = re.compile(r"@author\s+([^\r\n*]+)", re.IGNORECASE)
_AT_PLUGINDESC = re.compile(r"@plugindesc\s+([^\r\n*]+)", re.IGNORECASE)
_AT_HELP_OR_PARAM = re.compile(r"(?:^|[\s*/])@(?:help|param)\b", re.IGNORECASE)
_AT_HELP_ONLY = re.compile(r"(?:^|[ \t])@help(?=$|[ \t:])", re.IGNORECASE)
_PLUGIN_HEADER_OPEN = re.compile(r"^/\*:[A-Za-z0-9_-]*(?=$|\s|\*/)")
_TARGET_LINE_START = re.compile(r"^@target[ \t]+", re.IGNORECASE)
_LEADING_COMMENT_STARS = re.compile(r"^[ \t]*\*+[ \t]*")
_ENGINE_VERSION_PREFIX = re.compile(r"(?:rpg\s*maker\s*(?:mv|mz)|\b(?:mv|mz))\s*$", re.IGNORECASE)
_HEADER_COMMENT_VERSION = re.compile(
    r"(?:\bversion\b|\bver\.?|\bv(?=\d))[\s:=]*v?(?P<ver>\d+\.\d+(?:\.\d+)*(?:[A-Za-z0-9._-]*)?)",
    re.IGNORECASE,
)
_MAX_PLUGIN_METADATA_BYTES = 262_144
_UNICODE_IDENT_START_CATEGORIES = frozenset({"Lu", "Ll", "Lt", "Lm", "Lo", "Nl"})
_UNICODE_IDENT_CONTINUE_CATEGORIES = frozenset({"Lu", "Ll", "Lt", "Lm", "Lo", "Nl", "Mn", "Mc", "Nd", "Pc"})
_JS_NUMBER = re.compile(r"(?:0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)")
_JS_MULTI_PUNCT = (
    ">>>=", "===", "!==", ">>>", "<<=", ">>=", "**=", "&&=", "||=", "??=", "...",
    "==", "!=", "<=", ">=", "++", "--", "&&", "||", "??", "?.", "=>", "**",
    "<<", ">>", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
)
_REGEX_PREFIX_KEYWORDS = frozenset({
    "return", "case", "throw", "in", "of", "typeof", "void", "delete",
    "new", "else", "do", "yield", "await", "instanceof",
})
_REGEX_BLOCKING_PUNCT = frozenset({")", "]", "++", "--", "."})
_CONDITION_KEYWORDS = frozenset({"if", "while", "for", "with"})
_GLOBAL_OBJECTS = frozenset({"window", "globalThis", "self"})
_BOUNDARY_PUNCT = frozenset({";", ",", ")", "}"})
_CONTINUATION_PUNCT = frozenset({
    "+", ".", "?.", "[", "(", "?", "&&", "||", "??", "-", "*", "/", "%", "**",
    "==", "!=", "===", "!==", "<", "<=", ">", ">=", "&", "|", "^", "<<", ">>", ">>>",
})
_HEX_ESCAPE = re.compile(r"[0-9a-fA-F]+")
_STATIC_CLUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("message_window", re.compile(r"\bWindow_Message\b|\bGame_Message\b")),
    ("choice_window", re.compile(r"\bWindow_ChoiceList\b|\bsetupChoices\b")),
    ("text_escape", re.compile(r"\bconvertEscapeCharacters\b|\bprocessEscapeCharacter\b")),
    ("plugin_command", re.compile(r"\bpluginCommand\b|\bregisterCommand\b")),
    ("save_load", re.compile(r"\bDataManager\.(?:saveGame|loadGame)\b|\bScene_Save\b|\bScene_Load\b")),
    ("title_or_menu", re.compile(r"\bScene_Title\b|\bScene_Menu\b|\bWindow_TitleCommand\b")),
    ("text_manager", re.compile(r"\bTextManager\b")),
    ("mz_core_reference", re.compile(r"\brmmz_(?:core|managers|objects|scenes|sprites|windows)\.js\b|\bPluginManager\.registerCommand\b")),
)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _finding(
    code: str,
    severity: str,
    category: str,
    message: str,
    *,
    file_rel_path: str = "",
    line: int | None = None,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "category": category,
        "file_rel_path": file_rel_path,
        "line": line,
        "message": message,
        "details": dict(details or {}),
    }


def _resolve_input_path(raw: str | Path, config_file: str | Path | None = None) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute() and config_file is not None:
        path = Path(config_file).resolve().parent / path
    return path.resolve()


def _bounded_candidates(root: Path) -> list[Path]:
    candidates = [root, root / "www"]
    if (root / "original").is_dir() and (root / "work").is_dir():
        candidates.extend((root / "work", root / "work" / "www"))
    return candidates


def locate_mv_content_root(
    input_root: str | Path,
    *,
    config_file: str | Path | None = None,
) -> dict[str, Any]:
    """Locate the MV content root read-only, reusing ``detect_project_material``."""
    raw = str(input_root or "").strip()
    if not raw:
        raise ValueError("MV compatibility target directory is required.")
    resolved_input = _resolve_input_path(raw, config_file=config_file)
    if not resolved_input.is_dir():
        raise ValueError(f"MV compatibility target directory does not exist: {resolved_input}")

    material = detect_project_material(resolved_input)
    if material and material["engine"] in {"rpgmaker_mv", "rpgmaker_mz"}:
        return {
            "input_root": str(resolved_input),
            "content_root": material["content_root"],
            "detection_engine": material["engine"],
            "detection_source": "detect_project_material",
        }

    for candidate in _bounded_candidates(resolved_input):
        if not candidate.is_dir():
            continue
        js_dir = candidate / "js"
        has_mv_or_mz_js = js_dir.is_dir() and (
            (js_dir / "plugins.js").exists()
            or any(js_dir.glob("rpg_*.js"))
            or any(js_dir.glob("rmmz_*.js"))
        )
        if has_mv_or_mz_js or ((candidate / "data").is_dir() and js_dir.is_dir()):
            return {
                "input_root": str(resolved_input),
                "content_root": str(candidate.resolve()),
                "detection_engine": "unknown",
                "detection_source": "mv_layout_fallback",
            }

    return {
        "input_root": str(resolved_input),
        "content_root": str(resolved_input),
        "detection_engine": "none",
        "detection_source": "direct_fallback",
    }


def _read_contained_file(
    content_root: Path,
    rel_path: str,
) -> tuple[dict[str, Any], str]:
    path = content_root / rel_path
    info: dict[str, Any] = {
        "file_rel_path": rel_path,
        "exists": False,
        "path_valid": True,
        "size": None,
        "sha256": None,
        "encoding_ok": True,
        "error": "",
    }
    if not path.exists() and not path.is_symlink():
        return info, ""
    if path.is_symlink():
        info["path_valid"] = False
        info["error"] = "symlink_not_allowed"
        return info, ""
    try:
        resolved = path.resolve()
    except OSError as exc:
        info["path_valid"] = False
        info["error"] = str(exc)
        return info, ""
    if not resolved.is_relative_to(content_root):
        info["path_valid"] = False
        info["error"] = "path_escapes_content_root"
        return info, ""
    if not path.is_file():
        info["path_valid"] = False
        info["error"] = "not_a_regular_file"
        return info, ""
    try:
        content = path.read_bytes()
    except OSError as exc:
        info["error"] = str(exc)
        return info, ""
    info["exists"] = True
    info["size"] = len(content)
    info["sha256"] = _sha256(content)
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        info["encoding_ok"] = False
        text = content.decode("utf-8", errors="replace")
    return info, text


def _validate_contained_dir(
    content_root: Path,
    rel_dir: str,
) -> tuple[bool, bool, str]:
    """Return ``(exists, path_valid, error)`` for a subdirectory under ``content_root``."""
    path = content_root / rel_dir
    if not path.exists() and not path.is_symlink():
        return False, True, ""
    if path.is_symlink():
        return True, False, "symlink_not_allowed"
    try:
        resolved = path.resolve()
    except OSError as exc:
        return True, False, str(exc)
    if not resolved.is_relative_to(content_root):
        return True, False, "path_escapes_content_root"
    if not path.is_dir():
        return True, False, "not_a_directory"
    return True, True, ""


@dataclass(frozen=True)
class _JsToken:
    kind: str
    value: str
    start: int
    end: int
    line: int


def _count_newlines(chunk: str) -> int:
    count = 0
    idx = 0
    n = len(chunk)
    while idx < n:
        ch = chunk[idx]
        if ch == "\r":
            count += 1
            if idx + 1 < n and chunk[idx + 1] == "\n":
                idx += 2
                continue
        elif ch == "\n":
            count += 1
        idx += 1
    return count


def _is_js_ident_start(ch: str) -> bool:
    if ch.isascii():
        return ch in "_$" or "A" <= ch <= "Z" or "a" <= ch <= "z"
    return unicodedata.category(ch) in _UNICODE_IDENT_START_CATEGORIES


def _is_js_ident_continue(ch: str) -> bool:
    if ch.isascii():
        return ch in "_$" or "A" <= ch <= "Z" or "a" <= ch <= "z" or "0" <= ch <= "9"
    return ch in {"\u200c", "\u200d"} or unicodedata.category(ch) in _UNICODE_IDENT_CONTINUE_CATEGORIES


def _can_start_regex(
    prev_code: _JsToken | None,
    last_paren_allows_regex: bool,
    *,
    prev_is_property: bool = False,
) -> tuple[bool, bool]:
    """Return ``(allow_regex, mandatory_regex)`` for a ``/`` token."""
    if prev_code is None:
        return True, True
    if prev_code.kind == "IDENT":
        if prev_is_property:
            return False, False
        if prev_code.value in _REGEX_PREFIX_KEYWORDS:
            return True, True
        return False, False
    if prev_code.kind == "PUNCT":
        if prev_code.value == ")":
            return (True, True) if last_paren_allows_regex else (False, False)
        if prev_code.value == "}":
            # After a block `}` a regex may begin a new statement, or `/` may
            # divide an object/function expression. Try regex speculatively.
            return True, False
        if prev_code.value in _REGEX_BLOCKING_PUNCT:
            return False, False
        return True, True
    return False, False


def _scan_js_regex(text: str, start: int) -> tuple[int, bool]:
    """Scan a single-line JS regex literal starting at ``start`` (pointing at ``/``)."""
    n = len(text)
    i = start + 1
    in_class = False
    while i < n:
        ch = text[i]
        if ch in "\r\n":
            return start, False
        if ch == "\\":
            if i + 1 >= n or text[i + 1] in "\r\n":
                return start, False
            i += 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
        else:
            if ch == "[":
                in_class = True
            elif ch == "/":
                i += 1
                while i < n and text[i].isascii() and text[i].isalpha():
                    i += 1
                return i, True
        i += 1
    return start, False


def _scan_js_template_segment(
    text: str,
    start: int,
    *,
    opening_backtick: bool,
) -> tuple[int, bool, bool, int]:
    """Scan a template literal chunk until closing `` ` `` or ``${``.

    Returns ``(end_pos, opened_expr, terminated, newline_delta)``.
    """
    n = len(text)
    i = start + (1 if opening_backtick else 0)
    newlines = 0
    while i < n:
        ch = text[i]
        if ch == "\\":
            if i + 1 < n:
                nxt = text[i + 1]
                if nxt == "\r":
                    newlines += 1
                    if i + 2 < n and text[i + 2] == "\n":
                        i += 3
                        continue
                elif nxt == "\n":
                    newlines += 1
                i += 2
                continue
            return n, False, False, newlines
        if ch == "`":
            return i + 1, False, True, newlines
        if ch == "$" and i + 1 < n and text[i + 1] == "{":
            return i, True, True, newlines
        if ch == "\r":
            newlines += 1
            if i + 1 < n and text[i + 1] == "\n":
                i += 2
                continue
        elif ch == "\n":
            newlines += 1
        i += 1
    return n, False, False, newlines


def _scan_js_tokens(text: str) -> tuple[list[_JsToken], str]:
    """Bounded, deterministic, non-recursive static JS lexer (never executes JS).

    Distinguishes comments, strings, template literals (including ``${...}``),
    regex literals (with ``[...]`` classes and ``\\/`` escapes), identifiers,
    numbers, and punctuation in O(N) time.
    """
    tokens: list[_JsToken] = []
    lex_error = ""
    n = len(text)
    i = 0
    line = 1
    prev_code: _JsToken | None = None
    prev_prev_code: _JsToken | None = None
    paren_allows_regex_stack: list[bool] = []
    last_paren_allows_regex = False
    template_brace_stack: list[int] = []

    def emit_code(kind: str, start: int, end: int, tok_line: int) -> None:
        nonlocal prev_code, prev_prev_code
        tok = _JsToken(kind, text[start:end], start, end, tok_line)
        tokens.append(tok)
        prev_prev_code = prev_code
        prev_code = tok

    while i < n:
        ch = text[i]
        if ch in " \t\f\v\u00a0\ufeff":
            i += 1
            continue
        if ch == "\r":
            line += 1
            i += 2 if i + 1 < n and text[i + 1] == "\n" else 1
            continue
        if ch == "\n":
            line += 1
            i += 1
            continue

        # Comments
        if ch == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "/":
                start = i
                tok_line = line
                i += 2
                while i < n and text[i] not in "\r\n":
                    i += 1
                tokens.append(_JsToken("COMMENT_LINE", text[start:i], start, i, tok_line))
                continue
            if nxt == "*":
                start = i
                tok_line = line
                i += 2
                closed = False
                while i < n:
                    if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                        i += 2
                        closed = True
                        break
                    if text[i] == "\r":
                        line += 1
                        i += 2 if i + 1 < n and text[i + 1] == "\n" else 1
                        continue
                    if text[i] == "\n":
                        line += 1
                    i += 1
                if not closed and not lex_error:
                    lex_error = "unterminated_block_comment"
                tokens.append(_JsToken("COMMENT_BLOCK", text[start:i], start, i, tok_line))
                continue

        # Single/double-quoted string literals
        if ch in {"'", '"'}:
            start = i
            tok_line = line
            quote = ch
            i += 1
            closed = False
            while i < n:
                cur = text[i]
                if cur == "\\":
                    if i + 1 < n:
                        esc = text[i + 1]
                        if esc == "\r":
                            line += 1
                            i += 3 if i + 2 < n and text[i + 2] == "\n" else 2
                            continue
                        if esc == "\n":
                            line += 1
                        i += 2
                        continue
                    i += 1
                    break
                if cur == quote:
                    i += 1
                    closed = True
                    break
                if cur in "\r\n":
                    break
                i += 1
            if not closed and not lex_error:
                lex_error = "unterminated_string"
            emit_code("STRING", start, i, tok_line)
            continue

        # Backtick template literals
        if ch == "`":
            start = i
            tok_line = line
            end, opened_expr, terminated, nl_delta = _scan_js_template_segment(
                text, i, opening_backtick=True
            )
            line += nl_delta
            if not terminated and not lex_error:
                lex_error = "unterminated_template"
            if opened_expr:
                emit_code("TEMPLATE_HEAD", start, end, tok_line)
                expr_tok_line = line
                emit_code("PUNCT", end, end + 2, expr_tok_line)
                template_brace_stack.append(0)
                i = end + 2
            else:
                emit_code("TEMPLATE", start, end, tok_line)
                i = end
            continue

        # Closing brace may resume an enclosing template literal
        if ch == "}" and template_brace_stack:
            if template_brace_stack[-1] > 0:
                template_brace_stack[-1] -= 1
                emit_code("PUNCT", i, i + 1, line)
                i += 1
                continue
            template_brace_stack.pop()
            emit_code("PUNCT", i, i + 1, line)
            seg_start = i + 1
            seg_line = line
            end, opened_expr, terminated, nl_delta = _scan_js_template_segment(
                text, seg_start, opening_backtick=False
            )
            line += nl_delta
            if not terminated and not lex_error:
                lex_error = "unterminated_template"
            if opened_expr:
                emit_code("TEMPLATE_MIDDLE", seg_start, end, seg_line)
                emit_code("PUNCT", end, end + 2, line)
                template_brace_stack.append(0)
                i = end + 2
            else:
                emit_code("TEMPLATE_TAIL", seg_start, end, seg_line)
                i = end
            continue

        # Opening brace inside a template expression increments nested depth
        if ch == "{" and template_brace_stack:
            template_brace_stack[-1] += 1
            emit_code("PUNCT", i, i + 1, line)
            i += 1
            continue

        # Regex literal vs division operator
        prev_is_property = (
            prev_prev_code is not None
            and prev_prev_code.kind == "PUNCT"
            and prev_prev_code.value in {".", "?."}
        )
        if ch == "/":
            allow_regex, mandatory_regex = _can_start_regex(
                prev_code,
                last_paren_allows_regex,
                prev_is_property=prev_is_property,
            )
            if allow_regex:
                end, matched = _scan_js_regex(text, i)
                if matched:
                    emit_code("REGEX", i, end, line)
                    i = end
                    continue
                if mandatory_regex and not lex_error:
                    lex_error = "unterminated_regex"

        # Identifiers / keywords (ECMAScript Unicode start/continue categories)
        if _is_js_ident_start(ch):
            start = i
            i += 1
            while i < n and _is_js_ident_continue(text[i]):
                i += 1
            emit_code("IDENT", start, i, line)
            continue

        # Numeric literals (ASCII digits only)
        if (ch.isascii() and ch.isdigit()) or (
            ch == "." and i + 1 < n and text[i + 1].isascii() and text[i + 1].isdigit()
        ):
            match = _JS_NUMBER.match(text, i)
            if match is not None:
                emit_code("NUMBER", match.start(), match.end(), line)
                i = match.end()
                continue

        # Multi-character punctuation
        matched_multi = ""
        for op in _JS_MULTI_PUNCT:
            if text.startswith(op, i):
                matched_multi = op
                break
        if matched_multi:
            emit_code("PUNCT", i, i + len(matched_multi), line)
            i += len(matched_multi)
            continue

        # Track parenthesis context for if/while/for/with regex disambiguation
        if ch == "(":
            allows = (
                prev_code is not None
                and prev_code.kind == "IDENT"
                and prev_code.value in _CONDITION_KEYWORDS
                and not prev_is_property
            )
            paren_allows_regex_stack.append(allows)
        elif ch == ")":
            last_paren_allows_regex = paren_allows_regex_stack.pop() if paren_allows_regex_stack else False
        emit_code("PUNCT", i, i + 1, line)
        i += 1

    if template_brace_stack and not lex_error:
        lex_error = "unterminated_template"
    return tokens, lex_error


def _decode_js_string_literal(raw: str) -> str:
    """Decode a quoted JS string or static template literal without executing JS."""
    if len(raw) < 2:
        return ""
    quote = raw[0]
    if quote not in {"'", '"', "`"} or raw[-1] != quote:
        return ""
    inner = raw[1:-1]
    out: list[str] = []
    i = 0
    n = len(inner)
    simple_escapes = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "b": "\b",
        "f": "\f",
        "v": "\v",
        "0": "\0",
        "\\": "\\",
        "'": "'",
        '"': '"',
        "`": "`",
    }
    while i < n:
        ch = inner[i]
        if ch != "\\" or i + 1 >= n:
            out.append(ch)
            i += 1
            continue
        nxt = inner[i + 1]
        if nxt == "\r":
            i += 3 if i + 2 < n and inner[i + 2] == "\n" else 2
            continue
        if nxt == "\n":
            i += 2
            continue
        if nxt in simple_escapes:
            out.append(simple_escapes[nxt])
            i += 2
            continue
        if nxt == "x" and i + 3 < n:
            hex_part = inner[i + 2:i + 4]
            if _HEX_ESCAPE.fullmatch(hex_part):
                out.append(chr(int(hex_part, 16)))
                i += 4
                continue
        if nxt == "u" and i + 2 < n:
            if inner[i + 2] == "{":
                close = inner.find("}", i + 3)
                if close != -1:
                    hex_part = inner[i + 3:close]
                    if _HEX_ESCAPE.fullmatch(hex_part):
                        codepoint = int(hex_part, 16)
                        if 0 <= codepoint <= 0x10FFFF:
                            out.append(chr(codepoint))
                            i = close + 1
                            continue
            elif i + 5 < n:
                hex_part = inner[i + 2:i + 6]
                if _HEX_ESCAPE.fullmatch(hex_part):
                    out.append(chr(int(hex_part, 16)))
                    i += 6
                    continue
        out.append(nxt)
        i += 2
    return "".join(out)


def _strip_js_comments_preserve_lines(text: str, *, strict: bool = False) -> str:
    """Replace JS ``//`` and ``/* */`` comments with spaces, keeping lines, strings, and regexes intact."""
    tokens, lex_error = _scan_js_tokens(text)
    if strict and lex_error:
        raise ValueError(lex_error)
    comment_tokens = [tok for tok in tokens if tok.kind in {"COMMENT_LINE", "COMMENT_BLOCK"}]
    if not comment_tokens:
        return text
    out: list[str] = []
    pos = 0
    for tok in comment_tokens:
        if tok.start > pos:
            out.append(text[pos:tok.start])
        out.append("".join(ch if ch in "\r\n" else " " for ch in text[tok.start:tok.end]))
        pos = tok.end
    if pos < len(text):
        out.append(text[pos:])
    return "".join(out)


def extract_plugins_registry_json(text: str) -> list[Any]:
    """Strictly parse a comment-only-wrapped ``var $plugins = [...]`` registry.

    Strips JS comments first and rejects commented-out arrays, unterminated
    lexical constructs, leading/trailing non-comment executable statements,
    duplicate JSON keys, non-finite numbers, non-list values, and excessive nesting.
    """
    stripped = _strip_js_comments_preserve_lines(text, strict=True)
    match = _PLUGINS_ASSIGN_PATTERN.fullmatch(stripped)
    if not match:
        raise ValueError("missing_var_plugins_array_or_unexpected_code")
    try:
        parsed = json.loads(
            match.group(1),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except RecursionError as exc:
        raise ValueError("plugins_registry_recursion_limit") from exc
    if not isinstance(parsed, list):
        raise ValueError("registry_not_a_list")
    return parsed


def _is_rhs_boundary(tokens: list[_JsToken], rhs_index: int) -> bool:
    if rhs_index + 1 >= len(tokens):
        return True
    nxt = tokens[rhs_index + 1]
    if nxt.kind == "PUNCT" and nxt.value in _BOUNDARY_PUNCT:
        return True
    if nxt.line > tokens[rhs_index].line:
        if nxt.kind == "PUNCT" and nxt.value in _CONTINUATION_PUNCT:
            return False
        return True
    return False


def inspect_core_script_declarations(text: str, rel_path: str) -> dict[str, Any]:
    """Statically inspect a core JS file using the deterministic lexer.

    Header versions are read only from leading JS comment tokens (lines 1..80).
    ``Utils.RPGMAKER_NAME`` and ``Utils.RPGMAKER_VERSION`` are matched only on
    real code assignments with literal string RHS values; non-literal
    ``RPGMAKER_NAME`` assignments and lexical failures are reported conservatively.
    """
    tokens, lex_error = _scan_js_tokens(text)
    version_decls: list[dict[str, Any]] = []
    engine_names: list[dict[str, Any]] = []
    unresolvable_engine_assignments: list[dict[str, Any]] = []

    for tok in tokens:
        if tok.kind not in {"COMMENT_LINE", "COMMENT_BLOCK"}:
            continue
        if tok.line > 80:
            break
        for offset, raw_line in enumerate(tok.value.splitlines()):
            line_no = tok.line + offset
            if line_no > 80:
                break
            for match in _HEADER_CORE_VERSION.finditer(raw_line):
                source = "mz_header_comment" if match.group("kind").lower() == "rmmz" else "header_comment"
                version_decls.append({
                    "file_rel_path": rel_path,
                    "source": source,
                    "value": match.group("ver"),
                    "line": line_no,
                })
            for match in _AT_VERSION.finditer(raw_line):
                version_decls.append({
                    "file_rel_path": rel_path,
                    "source": "header_tag:@version",
                    "value": match.group("ver"),
                    "line": line_no,
                })

    code_tokens = [tok for tok in tokens if tok.kind not in {"COMMENT_LINE", "COMMENT_BLOCK"}]
    count = len(code_tokens)
    for idx in range(count - 3):
        t0, t1, t2, t3 = code_tokens[idx], code_tokens[idx + 1], code_tokens[idx + 2], code_tokens[idx + 3]
        if (
            t0.kind != "IDENT"
            or t0.value != "Utils"
            or t1.kind != "PUNCT"
            or t1.value != "."
            or t2.kind != "IDENT"
            or t2.value not in {"RPGMAKER_NAME", "RPGMAKER_VERSION"}
            or t3.kind != "PUNCT"
            or t3.value != "="
        ):
            continue
        if idx > 0 and code_tokens[idx - 1].kind == "PUNCT" and code_tokens[idx - 1].value == ".":
            is_global_prefix = (
                idx >= 2
                and code_tokens[idx - 2].kind == "IDENT"
                and code_tokens[idx - 2].value in _GLOBAL_OBJECTS
            )
            if not is_global_prefix:
                continue

        rhs_idx = idx + 4
        if rhs_idx >= count:
            if t2.value == "RPGMAKER_NAME":
                unresolvable_engine_assignments.append({
                    "file_rel_path": rel_path,
                    "line": t2.line,
                    "reason": "missing_rhs",
                })
            continue
        rhs = code_tokens[rhs_idx]
        if rhs.kind in {"STRING", "TEMPLATE"} and _is_rhs_boundary(code_tokens, rhs_idx):
            decoded = _decode_js_string_literal(rhs.value)
            if t2.value == "RPGMAKER_NAME":
                engine_names.append({
                    "file_rel_path": rel_path,
                    "source": "runtime_constant:Utils.RPGMAKER_NAME",
                    "value": decoded,
                    "line": t2.line,
                })
            else:
                version_decls.append({
                    "file_rel_path": rel_path,
                    "source": "runtime_constant:Utils.RPGMAKER_VERSION",
                    "value": decoded,
                    "line": t2.line,
                })
        elif t2.value == "RPGMAKER_NAME":
            unresolvable_engine_assignments.append({
                "file_rel_path": rel_path,
                "line": t2.line,
                "reason": "non_literal_assignment",
            })

    return {
        "version_declarations": version_decls,
        "engine_declarations": engine_names,
        "lex_error": lex_error,
        "unresolvable_engine_assignments": unresolvable_engine_assignments,
    }


def extract_core_engine_and_version_declarations(
    text: str,
    rel_path: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract header version declarations and active (non-commented) core constants."""
    info = inspect_core_script_declarations(text, rel_path)
    return info["version_declarations"], info["engine_declarations"]


def _slice_leading_utf8_bytes(text: str, max_bytes: int = _MAX_PLUGIN_METADATA_BYTES) -> str:
    raw_bytes = text.encode("utf-8", errors="replace")
    if len(raw_bytes) > max_bytes:
        return raw_bytes[:max_bytes].decode("utf-8", errors="ignore")
    return text


def _iter_plugin_header_blocks(text: str, max_bytes: int = _MAX_PLUGIN_METADATA_BYTES) -> list[tuple[int, str]]:
    """Yield ``(start_line, inner_text)`` for genuine RPG Maker ``/*: ... */`` header blocks."""
    bounded = _slice_leading_utf8_bytes(text, max_bytes)
    tokens, _lex_error = _scan_js_tokens(bounded)
    blocks: list[tuple[int, str]] = []
    for tok in tokens:
        if tok.kind != "COMMENT_BLOCK":
            continue
        open_match = _PLUGIN_HEADER_OPEN.match(tok.value)
        if not open_match:
            continue
        inner = tok.value[open_match.end():]
        if inner.endswith("*/"):
            inner = inner[:-2]
        blocks.append((tok.line, inner))
    return blocks


def extract_plugin_target_declarations(text: str, rel_path: str) -> list[dict[str, Any]]:
    """Extract ``@target`` engine tags solely from valid ``/*: ... */`` plugin headers.

    Ignores ordinary comments, JS string/template/regex literals, ``@help`` prose,
    and ``@target`` mentions embedded inside non-opening description lines.
    Supports opening-line inline tags (including multiple blocks on one line),
    lines without leading ``*``, and unclosed trailing ``/*:`` blocks.
    """
    target_decls: list[dict[str, Any]] = []
    for start_line, inner in _iter_plugin_header_blocks(text, _MAX_PLUGIN_METADATA_BYTES):
        in_help = False
        for line_offset, raw_line in enumerate(inner.splitlines()):
            if in_help:
                continue
            cleaned = _LEADING_COMMENT_STARS.sub("", raw_line).strip()
            if not cleaned:
                continue
            help_match = _AT_HELP_ONLY.search(cleaned)
            if help_match is not None:
                scan_line = cleaned[:help_match.start()].rstrip()
                in_help = True
            else:
                scan_line = cleaned
            if not scan_line:
                continue
            if line_offset != 0 and not _TARGET_LINE_START.match(scan_line):
                continue
            line_no = start_line + line_offset
            for match in _AT_TARGET.finditer(scan_line):
                raw_target = match.group(1).strip()
                tokens = [tok.upper() for tok in re.findall(r"[A-Za-z0-9]+", raw_target)]
                if not tokens:
                    continue
                target_decls.append({
                    "file_rel_path": rel_path,
                    "source": "plugin_tag:@target",
                    "value": raw_target,
                    "tokens": tokens,
                    "line": line_no,
                })
    return target_decls


def plugin_target_tokens(target_decls: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return sorted unique target tokens merged across all valid header declarations."""
    return sorted({
        str(tok).upper()
        for decl in target_decls
        for tok in (decl.get("tokens") or ())
        if str(tok).strip()
    })


def is_mz_only_plugin_target(target_decls: Sequence[Mapping[str, Any]]) -> bool:
    """Return True only when merged valid ``@target`` headers declare MZ without MV."""
    tokens = set(plugin_target_tokens(target_decls))
    return "MZ" in tokens and "MV" not in tokens


def _count_string_leaves(value: Any) -> int:
    count = 0
    stack: list[Any] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            count += 1
        elif isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return count


def _index_contained_dir(content_root: Path, rel_dir: str) -> dict[str, Any]:
    """Validate and list a single directory level under ``content_root``."""
    exists, valid, error = _validate_contained_dir(content_root, rel_dir)
    entries: list[Path] = []
    exact_names: set[str] = set()
    by_casefold: dict[str, list[str]] = {}
    if exists and valid:
        try:
            entries = sorted((content_root / rel_dir).iterdir())
        except OSError as exc:
            valid = False
            error = str(exc)
        else:
            for item in entries:
                exact_names.add(item.name)
                by_casefold.setdefault(item.name.casefold(), []).append(item.name)
    return {
        "exists": exists,
        "valid": valid,
        "error": error,
        "entries": entries,
        "exact_names": exact_names,
        "by_casefold": by_casefold,
    }


def check_exact_disk_filename(
    dir_index: Mapping[str, Any],
    expected_name: str,
) -> tuple[bool, list[str]]:
    """Return ``(is_case_mismatch, actual_disk_names)`` for one directory listing."""
    if not dir_index.get("exists") or not dir_index.get("valid"):
        return False, []
    exact_names = dir_index.get("exact_names") or set()
    by_casefold = dir_index.get("by_casefold") or {}
    if expected_name not in exact_names and expected_name.casefold() in by_casefold:
        return True, list(by_casefold[expected_name.casefold()])
    return False, []


def validate_mv_material_layout_safety(
    content_root: Path,
    registered_plugin_names: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Validate containment and exact disk filenames shared by survey and adapter.

    Rejects symlinked/escaped ``js/`` and ``js/plugins/`` directories, Windows
    disk filename case mismatches for cores, ``js/plugins.js``, and registered
    plugins, and any symlinked/escaped/non-regular ``.js`` entry inside
    ``js/plugins/`` (registered or unregistered) without reading outside
    ``content_root``. Regular unregistered ``.js`` files inside ``js/plugins/``
    remain non-blocking.
    """
    issues: list[dict[str, Any]] = []
    root = content_root.resolve()
    js_index = _index_contained_dir(root, "js")
    if not js_index["exists"] or not js_index["valid"]:
        issues.append({
            "code": "js_dir_invalid",
            "file_rel_path": "js",
            "detail": js_index["error"] or "missing",
        })
        return issues

    for rel_path in (*CORE_FILES, "js/plugins.js"):
        expected = Path(rel_path).name
        mismatch, actual = check_exact_disk_filename(js_index, expected)
        if mismatch:
            issues.append({
                "code": "filename_case_mismatch",
                "file_rel_path": rel_path,
                "detail": f"Expected {expected}, found {', '.join(actual)}",
            })

    plugins_index = _index_contained_dir(root, "js/plugins")
    if plugins_index["exists"] and not plugins_index["valid"]:
        issues.append({
            "code": "plugins_dir_invalid",
            "file_rel_path": "js/plugins",
            "detail": plugins_index["error"],
        })
        return issues

    registered_files: set[str] = set()
    registered_casefolded: set[str] = set()
    for name in registered_plugin_names:
        expected = f"{name}.js"
        rel_path = f"js/plugins/{expected}"
        registered_files.add(expected)
        registered_casefolded.add(expected.casefold())
        mismatch, actual = check_exact_disk_filename(plugins_index, expected)
        if mismatch:
            issues.append({
                "code": "filename_case_mismatch",
                "file_rel_path": rel_path,
                "detail": f"Expected {expected}, found {', '.join(actual)}",
            })
            continue
        target = root / rel_path
        if target.is_symlink():
            issues.append({
                "code": "plugin_path_invalid",
                "file_rel_path": rel_path,
                "detail": "symlink_not_allowed",
            })
        elif target.exists():
            try:
                resolved = target.resolve()
            except OSError as exc:
                issues.append({
                    "code": "plugin_path_invalid",
                    "file_rel_path": rel_path,
                    "detail": str(exc),
                })
            else:
                if not resolved.is_relative_to(root) or not target.is_file():
                    issues.append({
                        "code": "plugin_path_invalid",
                        "file_rel_path": rel_path,
                        "detail": "not_a_contained_regular_file",
                    })

    for entry in plugins_index["entries"]:
        if entry.suffix.lower() != ".js":
            continue
        if entry.name in registered_files or entry.name.casefold() in registered_casefolded:
            continue
        rel_path = f"js/plugins/{entry.name}"
        if entry.is_symlink():
            issues.append({
                "code": "unregistered_plugin_path_invalid",
                "file_rel_path": rel_path,
                "detail": "symlink_not_allowed",
            })
            continue
        try:
            resolved = entry.resolve()
        except OSError as exc:
            issues.append({
                "code": "unregistered_plugin_path_invalid",
                "file_rel_path": rel_path,
                "detail": str(exc),
            })
            continue
        if not resolved.is_relative_to(root) or not entry.is_file():
            issues.append({
                "code": "unregistered_plugin_path_invalid",
                "file_rel_path": rel_path,
                "detail": "not_a_contained_regular_file",
            })
    return issues


def _inspect_core_files(
    content_root: Path,
    findings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    all_version_decls: list[dict[str, Any]] = []
    engine_name_decls: list[dict[str, Any]] = []
    mz_header_decls: list[dict[str, Any]] = []

    js_index = _index_contained_dir(content_root, "js")
    if js_index["exists"] and not js_index["valid"]:
        js_error = js_index["error"]
        findings.append(
            _finding(
                "core.path_invalid",
                "unsupported",
                "core",
                f"js/ 目录无效或越界：{js_error}",
                file_rel_path="js",
                details={"error": js_error},
            )
        )
        for rel_path in CORE_FILES:
            records.append({
                "file_rel_path": rel_path,
                "exists": False,
                "path_valid": False,
                "size": None,
                "sha256": None,
                "encoding_ok": True,
                "error": js_error,
                "status": STATUS_UNSUPPORTED,
                "version_declarations": [],
                "engine_declarations": [],
                "version_conflict": False,
                "resolved_version": "unknown",
            })
        return records, {
            "expected_count": len(CORE_FILES),
            "present_count": 0,
            "missing_files": list(CORE_FILES),
            "version_declarations": [],
            "distinct_versions": [],
            "version_conflict": False,
            "resolved_version": "unknown",
            "upstream_byte_equivalence": "unknown",
            "engine_declarations": [],
            "core_mz_signal": False,
        }

    for rel_path in CORE_FILES:
        expected_name = Path(rel_path).name
        case_mismatch, actual_names = check_exact_disk_filename(js_index, expected_name)
        decls: list[dict[str, Any]] = []
        engine_names: list[dict[str, Any]] = []
        if case_mismatch:
            info: dict[str, Any] = {
                "file_rel_path": rel_path,
                "exists": False,
                "path_valid": False,
                "size": None,
                "sha256": None,
                "encoding_ok": True,
                "error": "filename_case_mismatch",
            }
            text = ""
            findings.append(
                _finding(
                    "core.filename_case_mismatch",
                    "unsupported",
                    "core",
                    f"核心文件磁盘大小写不一致：期望 {expected_name}，实际 {', '.join(actual_names)}",
                    file_rel_path=rel_path,
                    details={
                        "expected_filename": expected_name,
                        "actual_disk_filenames": actual_names,
                    },
                )
            )
        else:
            info, text = _read_contained_file(content_root, rel_path)
            if not info["path_valid"]:
                findings.append(
                    _finding(
                        "core.path_invalid",
                        "unsupported",
                        "core",
                        f"核心文件路径无效或越界：{rel_path}（{info['error']}）",
                        file_rel_path=rel_path,
                        details={"error": info["error"]},
                    )
                )
            elif not info["exists"]:
                findings.append(
                    _finding(
                        "core.file_missing",
                        "unsupported",
                        "core",
                        f"缺失 MV 核心文件：{rel_path}",
                        file_rel_path=rel_path,
                    )
                )
            else:
                if not info["encoding_ok"]:
                    findings.append(
                        _finding(
                            "material.non_utf8_text",
                            "warning",
                            "core",
                            f"核心文件不是有效 UTF-8，仅按替换解码做静态元数据扫描：{rel_path}",
                            file_rel_path=rel_path,
                        )
                    )
                core_decl_info = inspect_core_script_declarations(text, rel_path)
                decls = core_decl_info["version_declarations"]
                engine_names = core_decl_info["engine_declarations"]
                all_version_decls.extend(decls)
                engine_name_decls.extend(engine_names)
                if core_decl_info["lex_error"]:
                    findings.append(
                        _finding(
                            "core.js_lex_unreliable",
                            "unsupported",
                            "core",
                            f"核心文件 {rel_path} 存在无法可靠静态解析的 JS 词法结构：{core_decl_info['lex_error']}",
                            file_rel_path=rel_path,
                            details={"lex_error": core_decl_info["lex_error"]},
                        )
                    )
                for unres in core_decl_info["unresolvable_engine_assignments"]:
                    findings.append(
                        _finding(
                            "core.engine_declaration_unresolvable",
                            "unsupported",
                            "core",
                            f"核心文件 {rel_path} 存在非常量 Utils.RPGMAKER_NAME 赋值，保守标记为不支持。",
                            file_rel_path=rel_path,
                            line=unres["line"],
                            details=unres,
                        )
                    )
                file_mz_headers = [d for d in decls if d["source"] == "mz_header_comment"]
                if file_mz_headers:
                    mz_header_decls.extend(file_mz_headers)
                    findings.append(
                        _finding(
                            "engine.mv_mz_mixed",
                            "unsupported",
                            "engine",
                            f"核心文件 {rel_path} 头部声明为 MZ 核心（rmmz_*）：v{file_mz_headers[0]['value']}",
                            file_rel_path=rel_path,
                            line=file_mz_headers[0]["line"],
                            details={"mz_header_declarations": file_mz_headers},
                        )
                    )
                if (
                    rel_path == "js/rpg_core.js"
                    and not engine_names
                    and not core_decl_info["unresolvable_engine_assignments"]
                ):
                    findings.append(
                        _finding(
                            "core.engine_declaration_missing",
                            "unsupported",
                            "core",
                            "js/rpg_core.js 未找到有效的 Utils.RPGMAKER_NAME 声明（注释或字符串中的声明不生效）。",
                            file_rel_path=rel_path,
                        )
                    )

        distinct_file_versions = sorted({d["value"] for d in decls})
        records.append({
            **info,
            "status": STATUS_UNKNOWN,
            "version_declarations": decls,
            "engine_declarations": engine_names,
            "version_conflict": len(distinct_file_versions) > 1,
            "resolved_version": distinct_file_versions[0] if len(distinct_file_versions) == 1 else "unknown",
        })

    core_mz_signal = bool(mz_header_decls)
    if engine_name_decls:
        distinct_names = sorted({item["value"] for item in engine_name_decls})
        if len(distinct_names) > 1:
            if "MZ" in distinct_names:
                core_mz_signal = True
                findings.append(
                    _finding(
                        "engine.mv_mz_mixed",
                        "unsupported",
                        "engine",
                        f"MV 核心文件存在冲突的 Utils.RPGMAKER_NAME 声明（含 MZ）：{', '.join(distinct_names)}",
                        file_rel_path=engine_name_decls[0]["file_rel_path"],
                        line=engine_name_decls[0]["line"],
                        details={"values": distinct_names, "declarations": engine_name_decls},
                    )
                )
            else:
                findings.append(
                    _finding(
                        "core.engine_declaration_conflict",
                        "unsupported",
                        "core",
                        f"核心文件存在冲突的 Utils.RPGMAKER_NAME 声明：{', '.join(distinct_names)}",
                        file_rel_path=engine_name_decls[0]["file_rel_path"],
                        line=engine_name_decls[0]["line"],
                        details={"values": distinct_names, "declarations": engine_name_decls},
                    )
                )
        elif distinct_names[0] != "MV":
            if distinct_names[0] == "MZ":
                core_mz_signal = True
                code = "engine.mv_mz_mixed" if any(row["exists"] for row in records) else "engine.mz_unsupported"
            else:
                code = "core.engine_not_mv"
            findings.append(
                _finding(
                    code,
                    "unsupported",
                    "engine",
                    f"核心文件 {engine_name_decls[0]['file_rel_path']} 声明的引擎为 "
                    f"{distinct_names[0]!r}，不属于受支持的 MV。",
                    file_rel_path=engine_name_decls[0]["file_rel_path"],
                    line=engine_name_decls[0]["line"],
                    details={"declared_engine": distinct_names[0], "declarations": engine_name_decls},
                )
            )

    distinct_versions = sorted({d["value"] for d in all_version_decls})
    version_conflict = len(distinct_versions) > 1
    if version_conflict:
        findings.append(
            _finding(
                "core.version_declaration_conflict",
                "warning",
                "core",
                "MV 核心版本声明存在冲突："
                + ", ".join(distinct_versions)
                + "；准确上游版本与字节等价性均保持 unknown，须按实际文件摘要复核。"
                + "（此声明分歧不等同于 MV/MZ 混用，也不证明为官方原版或已批准版本。）",
                file_rel_path=all_version_decls[0]["file_rel_path"],
                line=all_version_decls[0]["line"],
                details={
                    "distinct_versions": distinct_versions,
                    "declarations": all_version_decls,
                },
            )
        )

    summary = {
        "expected_count": len(CORE_FILES),
        "present_count": sum(1 for row in records if row["exists"]),
        "missing_files": [row["file_rel_path"] for row in records if not row["exists"]],
        "version_declarations": all_version_decls,
        "distinct_versions": distinct_versions,
        "version_conflict": version_conflict,
        "resolved_version": distinct_versions[0] if len(distinct_versions) == 1 else "unknown",
        "upstream_byte_equivalence": "unknown",
        "engine_declarations": engine_name_decls,
        "core_mz_signal": core_mz_signal,
    }
    return records, summary


def _detect_mz_markers(
    content_root: Path,
    mv_present_count: int,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    found_mz_cores: list[str] = []
    for rel_path in MZ_CORE_FILES:
        path = content_root / rel_path
        if path.exists() or path.is_symlink():
            found_mz_cores.append(rel_path)

    mv_mz_mixed = bool(found_mz_cores and mv_present_count > 0)
    mz_only = bool(found_mz_cores and mv_present_count == 0)
    if mv_mz_mixed:
        findings.append(
            _finding(
                "engine.mv_mz_mixed",
                "unsupported",
                "engine",
                f"检测到 MV 与 MZ 核心文件混用：{', '.join(found_mz_cores)}",
                file_rel_path=found_mz_cores[0],
                details={"mz_core_files": found_mz_cores},
            )
        )
    elif mz_only:
        findings.append(
            _finding(
                "engine.mz_unsupported",
                "unsupported",
                "engine",
                f"检测到 RPG Maker MZ 核心文件（不支持 MZ）：{', '.join(found_mz_cores)}",
                file_rel_path=found_mz_cores[0],
                details={"mz_core_files": found_mz_cores},
            )
        )
    return {
        "mz_core_files": found_mz_cores,
        "mv_mz_mixed": mv_mz_mixed,
        "mz_only": mz_only,
    }


def _inspect_plugins_registry(
    content_root: Path,
    findings: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rel_path = "js/plugins.js"
    js_index = _index_contained_dir(content_root, "js")
    case_mismatch, actual_names = check_exact_disk_filename(js_index, "plugins.js")
    if case_mismatch:
        info: dict[str, Any] = {
            "file_rel_path": rel_path,
            "exists": False,
            "path_valid": False,
            "size": None,
            "sha256": None,
            "encoding_ok": True,
            "error": "filename_case_mismatch",
        }
        text = ""
    else:
        info, text = _read_contained_file(content_root, rel_path)
    registry: dict[str, Any] = {
        **info,
        "status": STATUS_UNKNOWN,
        "parse_ok": False,
        "parse_error": "",
        "registered_count": 0,
        "valid_entry_count": 0,
        "enabled_count": 0,
        "disabled_count": 0,
        "registration_order": [],
        "enabled_order": [],
        "disabled_names": [],
        "duplicate_names": [],
        "case_collisions": [],
        "invalid_entries": [],
    }
    if case_mismatch:
        registry["parse_error"] = "filename_case_mismatch"
        findings.append(
            _finding(
                "plugins_registry.filename_case_mismatch",
                "unsupported",
                "plugins_registry",
                f"插件注册表磁盘大小写不一致：期望 plugins.js，实际 {', '.join(actual_names)}",
                file_rel_path=rel_path,
                details={
                    "expected_filename": "plugins.js",
                    "actual_disk_filenames": actual_names,
                },
            )
        )
        return registry, []
    if not info["path_valid"]:
        registry["parse_error"] = info["error"]
        findings.append(
            _finding(
                "plugins_registry.path_invalid",
                "unsupported",
                "plugins_registry",
                f"插件注册表路径无效或越界：{rel_path}（{info['error']}）",
                file_rel_path=rel_path,
                details={"error": info["error"]},
            )
        )
        return registry, []
    if not info["exists"]:
        registry["parse_error"] = "missing"
        findings.append(
            _finding(
                "plugins_registry.missing",
                "unsupported",
                "plugins_registry",
                "缺失插件注册表：js/plugins.js",
                file_rel_path=rel_path,
            )
        )
        return registry, []
    if not info["encoding_ok"]:
        findings.append(
            _finding(
                "material.non_utf8_text",
                "warning",
                "plugins_registry",
                "js/plugins.js 不是有效 UTF-8，仅按替换解码做静态解析。",
                file_rel_path=rel_path,
            )
        )

    try:
        parsed = extract_plugins_registry_json(text)
    except (ValueError, RecursionError) as exc:
        registry["parse_error"] = str(exc)
        findings.append(
            _finding(
                "plugins_registry.parse_error",
                "unsupported",
                "plugins_registry",
                f"无法从 js/plugins.js 严格静态解析纯 var $plugins = [...] 注册数组：{exc}",
                file_rel_path=rel_path,
                details={"reason": str(exc)},
            )
        )
        return registry, []

    registry["registered_count"] = len(parsed)
    seen_names: set[str] = set()
    seen_casefolded: dict[str, list[dict[str, Any]]] = {}
    duplicates: list[str] = []
    case_collision_keys: set[str] = set()
    invalid_entries: list[dict[str, Any]] = []
    valid_entries: list[dict[str, Any]] = []
    for index, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            invalid_entries.append({"index": index, "reason": "entry_not_object"})
            findings.append(
                _finding(
                    "plugin.invalid_entry",
                    "unsupported",
                    "plugins_registry",
                    f"js/plugins.js 第 {index} 项不是 JSON 对象。",
                    file_rel_path=rel_path,
                    details={"index": index},
                )
            )
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not _PLUGIN_NAME_PATTERN.fullmatch(name):
            invalid_entries.append({"index": index, "name": name, "reason": "invalid_plugin_name"})
            findings.append(
                _finding(
                    "plugin.invalid_name",
                    "unsupported",
                    "plugins_registry",
                    f"js/plugins.js 第 {index} 项插件名非法：{name!r}",
                    file_rel_path=rel_path,
                    details={"index": index, "name": name},
                )
            )
            continue
        status = entry.get("status")
        if name in seen_names:
            duplicates.append(name)
            invalid_entries.append({"index": index, "name": name, "reason": "duplicate_plugin_name"})
            findings.append(
                _finding(
                    "plugin.duplicate_registration",
                    "unsupported",
                    "plugins_registry",
                    f"js/plugins.js 存在重复注册插件：{name}",
                    file_rel_path=rel_path,
                    details={"index": index, "name": name, "enabled": status if type(status) is bool else None},
                )
            )
            continue
        seen_names.add(name)
        cf_key = name.casefold()
        cf_bucket = seen_casefolded.setdefault(cf_key, [])
        prior_distinct = [item for item in cf_bucket if item["name"] != name]
        cf_bucket.append({
            "name": name,
            "index": index,
            "enabled": status if type(status) is bool else None,
        })
        if prior_distinct:
            case_collision_keys.add(cf_key)
            invalid_entries.append({
                "index": index,
                "name": name,
                "reason": "case_collision",
                "collides_with": [item["name"] for item in prior_distinct],
            })
            findings.append(
                _finding(
                    "plugin.case_collision",
                    "unsupported",
                    "plugins_registry",
                    f"js/plugins.js 存在插件名大小写冲突：{', '.join(item['name'] for item in cf_bucket)}",
                    file_rel_path=rel_path,
                    details={
                        "canonical": cf_key,
                        "names": [item["name"] for item in cf_bucket],
                        "indices": [item["index"] for item in cf_bucket],
                        "enabled_states": [item["enabled"] for item in cf_bucket],
                    },
                )
            )
            continue
        if type(status) is not bool:
            invalid_entries.append({"index": index, "name": name, "reason": "non_boolean_status"})
            findings.append(
                _finding(
                    "plugin.invalid_status",
                    "unsupported",
                    "plugins_registry",
                    f"插件 {name} 的启用状态 status 不是布尔值：{status!r}",
                    file_rel_path=rel_path,
                    details={"index": index, "name": name, "status": status},
                )
            )
            continue
        parameters = entry.get("parameters")
        parameter_count = 0
        string_leaf_count = 0
        if parameters is not None:
            if isinstance(parameters, dict):
                parameter_count = len(parameters)
                string_leaf_count = _count_string_leaves(parameters)
            else:
                findings.append(
                    _finding(
                        "plugin.invalid_parameters",
                        "warning",
                        "plugins_registry",
                        f"插件 {name} 的 parameters 不是 JSON 对象，参数计数记为未知。",
                        file_rel_path=rel_path,
                        details={"index": index, "name": name},
                    )
                )
                parameter_count = -1
                string_leaf_count = -1
        try:
            entry_sha256 = digest_json({
                "name": name,
                "enabled": status,
                "description": str(entry.get("description") or ""),
                "parameters": parameters,
            })
        except (ValueError, TypeError, RecursionError) as exc:
            invalid_entries.append({"index": index, "name": name, "reason": "entry_digest_failed"})
            findings.append(
                _finding(
                    "plugins_registry.parse_error",
                    "unsupported",
                    "plugins_registry",
                    f"插件 {name} 注册条目嵌套过深或无法摘要：{exc}",
                    file_rel_path=rel_path,
                    details={"index": index, "name": name, "reason": str(exc)},
                )
            )
            continue
        valid_entries.append({
            "index": index,
            "registration_index": index,
            "name": name,
            "enabled": status,
            "description": str(entry.get("description") or "")[:160],
            "parameter_count": parameter_count if parameter_count >= 0 else None,
            "string_parameter_leaf_count": string_leaf_count if string_leaf_count >= 0 else None,
            "entry_sha256": entry_sha256,
        })

    case_collisions = [
        {
            "canonical": cf_key,
            "names": [item["name"] for item in seen_casefolded[cf_key]],
            "indices": [item["index"] for item in seen_casefolded[cf_key]],
            "enabled_states": [item["enabled"] for item in seen_casefolded[cf_key]],
        }
        for cf_key in sorted(case_collision_keys)
    ]
    registry["valid_entry_count"] = len(valid_entries)
    registry["enabled_count"] = sum(1 for row in valid_entries if row["enabled"])
    registry["disabled_count"] = sum(1 for row in valid_entries if not row["enabled"])
    registry["registration_order"] = [row["name"] for row in valid_entries]
    registry["enabled_order"] = [row["name"] for row in valid_entries if row["enabled"]]
    registry["disabled_names"] = [row["name"] for row in valid_entries if not row["enabled"]]
    registry["duplicate_names"] = sorted(set(duplicates))
    registry["case_collisions"] = case_collisions
    registry["invalid_entries"] = invalid_entries
    registry["parse_ok"] = not invalid_entries
    return registry, valid_entries


def _comment_lines_from_tokens(text: str, max_bytes: int = _MAX_PLUGIN_METADATA_BYTES) -> list[tuple[int, str]]:
    """Yield comment lines with exact 1-based line numbers using the static JS lexer."""
    bounded = _slice_leading_utf8_bytes(text, max_bytes)
    tokens, _lex_error = _scan_js_tokens(bounded)
    result: list[tuple[int, str]] = []
    for tok in tokens:
        if tok.kind not in {"COMMENT_LINE", "COMMENT_BLOCK"}:
            continue
        for offset, raw_line in enumerate(tok.value.splitlines()):
            result.append((tok.line + offset, raw_line))
    return result


def _inspect_plugin_metadata(text: str, rel_path: str) -> dict[str, Any]:
    version_decls: list[dict[str, Any]] = []
    target_decls = extract_plugin_target_declarations(text, rel_path)
    targets = plugin_target_tokens(target_decls)
    author = ""
    plugindesc = ""
    comment_lines = _comment_lines_from_tokens(text, _MAX_PLUGIN_METADATA_BYTES)
    in_help_or_param = False
    for line_no, line in comment_lines:
        if not author and (match := _AT_AUTHOR.search(line)):
            author = match.group(1).strip()[:120]
        if not plugindesc and (match := _AT_PLUGINDESC.search(line)):
            plugindesc = match.group(1).strip()[:160]
        if match := _AT_VERSION.search(line):
            version_decls.append({
                "file_rel_path": rel_path,
                "source": "plugin_tag:@version",
                "value": match.group("ver"),
                "line": line_no,
            })
            continue
        if _AT_HELP_OR_PARAM.search(line):
            in_help_or_param = True
            continue
        if not in_help_or_param and line_no <= 80:
            for match in _HEADER_COMMENT_VERSION.finditer(line):
                prefix = line[: match.start()].rstrip()
                if _ENGINE_VERSION_PREFIX.search(prefix):
                    continue
                version_decls.append({
                    "file_rel_path": rel_path,
                    "source": "header_comment",
                    "value": match.group("ver"),
                    "line": line_no,
                })

    deduped_versions: list[dict[str, Any]] = []
    seen_ver_keys: set[tuple[str, str, int]] = set()
    for decl in version_decls:
        key = (decl["source"], decl["value"], decl["line"])
        if key not in seen_ver_keys:
            seen_ver_keys.add(key)
            deduped_versions.append(decl)

    distinct_versions = sorted({d["value"] for d in deduped_versions})
    static_clues = [
        clue_name for clue_name, pattern in _STATIC_CLUE_PATTERNS if pattern.search(text)
    ]
    return {
        "version_declarations": deduped_versions,
        "distinct_versions": distinct_versions,
        "version_conflict": len(distinct_versions) > 1,
        "resolved_version": distinct_versions[0] if len(distinct_versions) == 1 else "unknown",
        "target_declarations": target_decls,
        "target_tokens": targets,
        "author": author,
        "plugindesc": plugindesc,
        "static_clues": static_clues,
    }


def _inspect_registered_plugins(
    content_root: Path,
    entries: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    plugins: list[dict[str, Any]] = []
    registered_rel_paths: set[str] = set()
    accounted_casefolded: set[str] = set()
    mz_plugin_target_detected = False

    plugins_index = _index_contained_dir(content_root, "js/plugins")
    plugins_dir_exists = bool(plugins_index["exists"])
    plugins_dir_valid = bool(plugins_index["valid"])
    plugins_dir_error = str(plugins_index["error"])
    disk_entries: list[Path] = list(plugins_index["entries"])
    if plugins_dir_exists and not plugins_dir_valid:
        findings.append(
            _finding(
                "plugins_dir.path_invalid",
                "unsupported",
                "plugin",
                f"js/plugins 目录无效或越界（{plugins_dir_error}），已拒绝枚举。",
                file_rel_path="js/plugins",
                details={"error": plugins_dir_error},
            )
        )

    for entry in entries:
        name = entry["name"]
        enabled = entry["enabled"]
        expected_filename = f"{name}.js"
        rel_path = f"js/plugins/{expected_filename}"
        registered_rel_paths.add(rel_path)
        accounted_casefolded.add(expected_filename.casefold())
        disk_case_mismatch = False
        actual_disk_filename = ""
        actual_disk_filenames: list[str] = []

        if plugins_dir_exists and not plugins_dir_valid:
            info = {
                "file_rel_path": rel_path,
                "exists": False,
                "path_valid": False,
                "size": None,
                "sha256": None,
                "encoding_ok": True,
                "error": plugins_dir_error,
            }
            text = ""
        else:
            disk_case_mismatch, actual_disk_filenames = check_exact_disk_filename(
                plugins_index, expected_filename
            )
            if disk_case_mismatch:
                actual_disk_filename = actual_disk_filenames[0]
                info = {
                    "file_rel_path": rel_path,
                    "exists": False,
                    "path_valid": False,
                    "size": None,
                    "sha256": None,
                    "encoding_ok": True,
                    "error": "filename_case_mismatch",
                }
                text = ""
            else:
                info, text = _read_contained_file(content_root, rel_path)

        metadata: dict[str, Any] = {
            "version_declarations": [],
            "distinct_versions": [],
            "version_conflict": False,
            "resolved_version": "unknown",
            "target_declarations": [],
            "target_tokens": [],
            "author": "",
            "plugindesc": "",
            "static_clues": [],
        }
        known_ext = "galv_message_styles_numeric_popup" if name == "GALV_MessageStyles" else None
        if known_ext is not None:
            impact_scope = (
                "message_control_popup_subset_requires_review"
                if enabled
                else "disabled_in_registry_requires_verification"
            )
        else:
            impact_scope = "unknown"

        if disk_case_mismatch:
            findings.append(
                _finding(
                    "plugin.filename_case_mismatch",
                    "unsupported",
                    "plugin",
                    f"插件 {name} 注册名与磁盘文件名大小写不一致：期望 {expected_filename}，实际 {actual_disk_filename}",
                    file_rel_path=rel_path,
                    details={
                        "registered_name": name,
                        "expected_filename": expected_filename,
                        "actual_disk_filenames": actual_disk_filenames,
                        "enabled": enabled,
                    },
                )
            )
        elif not info["path_valid"]:
            findings.append(
                _finding(
                    "plugin.path_invalid",
                    "unsupported",
                    "plugin",
                    f"插件文件路径无效或越界：{rel_path}（{info['error']}）",
                    file_rel_path=rel_path,
                    details={"name": name, "enabled": enabled, "error": info["error"]},
                )
            )
        elif not info["exists"]:
            state_text = "启用" if enabled else "禁用"
            findings.append(
                _finding(
                    "plugin.file_missing",
                    "unsupported",
                    "plugin",
                    f"已注册插件文件缺失（{state_text}）：{rel_path}",
                    file_rel_path=rel_path,
                    details={"name": name, "enabled": enabled},
                )
            )
        else:
            if not info["encoding_ok"]:
                findings.append(
                    _finding(
                        "material.non_utf8_text",
                        "warning",
                        "plugin",
                        f"插件文件不是有效 UTF-8，仅按替换解码做静态元数据扫描：{rel_path}",
                        file_rel_path=rel_path,
                        details={"name": name, "enabled": enabled},
                    )
                )
            metadata = _inspect_plugin_metadata(text, rel_path)
            if metadata["version_conflict"]:
                findings.append(
                    _finding(
                        "plugin.version_declaration_conflict",
                        "warning",
                        "plugin",
                        f"插件 {name} 存在冲突的版本声明："
                        + ", ".join(metadata["distinct_versions"])
                        + "；版本保持 unknown。",
                        file_rel_path=rel_path,
                        line=metadata["version_declarations"][0]["line"],
                        details={
                            "name": name,
                            "enabled": enabled,
                            "distinct_versions": metadata["distinct_versions"],
                            "declarations": metadata["version_declarations"],
                        },
                    )
                )
            if is_mz_only_plugin_target(metadata["target_declarations"]):
                mz_plugin_target_detected = True
                findings.append(
                    _finding(
                        "plugin.mz_target_unsupported",
                        "unsupported",
                        "engine",
                        f"插件 {name} 的 @target 仅声明 MZ（不支持 MZ 混用）。",
                        file_rel_path=rel_path,
                        line=metadata["target_declarations"][0]["line"],
                        details={
                            "name": name,
                            "enabled": enabled,
                            "target_tokens": metadata["target_tokens"],
                        },
                    )
                )

        if impact_scope == "unknown":
            if enabled:
                message = f"插件 {name}（启用）影响范围无法静态推断，已标记 unknown，需人工核对。"
            else:
                message = (
                    f"插件 {name}（禁用）在 plugins.js 中已禁用，仅作静态文件与注册核对、"
                    "不代表运行时实际执行；影响范围无法静态推断，已标记 unknown，需人工核对。"
                )
            findings.append(
                _finding(
                    "plugin.unknown_impact_scope",
                    "review_required",
                    "plugin",
                    message,
                    file_rel_path=rel_path,
                    details={
                        "name": name,
                        "enabled": enabled,
                        "runtime_execution_assumed": False,
                        "static_clues": metadata["static_clues"],
                    },
                )
            )

        plugins.append({
            **info,
            "name": name,
            "enabled": enabled,
            "registration_index": entry["registration_index"],
            "entry_sha256": entry["entry_sha256"],
            "disk_filename_case_mismatch": disk_case_mismatch,
            "actual_disk_filename": actual_disk_filename,
            "runtime_execution_assumed": False,
            "execution_note": (
                "enabled_in_plugins_js_static_inspection_only"
                if enabled
                else "disabled_in_plugins_js_not_executed_static_inspection_only"
            ),
            "status": STATUS_UNKNOWN,
            "known_adapter_extension": known_ext,
            "impact_scope": impact_scope,
            "description": entry["description"],
            "parameter_count": entry["parameter_count"],
            "string_parameter_leaf_count": entry["string_parameter_leaf_count"],
            **metadata,
        })

    unregistered: list[dict[str, Any]] = []
    if plugins_dir_exists and plugins_dir_valid:
        for path in disk_entries:
            if path.suffix.lower() != ".js":
                continue
            rel_path = f"js/plugins/{path.name}"
            if rel_path in registered_rel_paths or path.name.casefold() in accounted_casefolded:
                continue
            info, _ = _read_contained_file(content_root, rel_path)
            if not info["path_valid"]:
                findings.append(
                    _finding(
                        "plugin.path_invalid",
                        "unsupported",
                        "plugin",
                        f"插件目录内存在无效或越界文件：{rel_path}（{info['error']}）",
                        file_rel_path=rel_path,
                        details={"error": info["error"]},
                    )
                )
                continue
            unregistered.append(info)

    return plugins, unregistered, mz_plugin_target_detected


def _inspect_data_baseline(
    content_root: Path,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    data_exists, data_valid, data_error = _validate_contained_dir(content_root, "data")
    if data_exists and not data_valid:
        findings.append(
            _finding(
                "data.path_invalid",
                "unsupported",
                "data",
                f"data/ 目录无效或越界（{data_error}），已拒绝枚举。",
                file_rel_path="data",
                details={"error": data_error},
            )
        )
        return {
            "data_dir_exists": False,
            "common_events_present": False,
            "map_count": 0,
        }
    if not data_exists:
        findings.append(
            _finding(
                "data.baseline_missing",
                "unsupported",
                "data",
                "缺失 data/ 目录，无法确认 MV 数据基线。",
                file_rel_path="data",
            )
        )
        return {
            "data_dir_exists": False,
            "common_events_present": False,
            "map_count": 0,
        }

    common_events_info, _ = _read_contained_file(content_root, "data/CommonEvents.json")
    map_files: list[str] = []
    data_dir = content_root / "data"
    try:
        entries = sorted(data_dir.iterdir())
    except OSError as exc:
        findings.append(
            _finding(
                "data.path_invalid",
                "unsupported",
                "data",
                f"无法枚举 data/ 目录：{exc}",
                file_rel_path="data",
                details={"error": str(exc)},
            )
        )
        return {
            "data_dir_exists": True,
            "common_events_present": bool(common_events_info["exists"]),
            "map_count": 0,
        }

    for entry in entries:
        if not _MAP_FILENAME_PATTERN.fullmatch(entry.name):
            continue
        rel = f"data/{entry.name}"
        if entry.is_symlink():
            findings.append(
                _finding(
                    "data.path_invalid",
                    "unsupported",
                    "data",
                    f"地图文件为符号链接，已拒绝计入基线：{rel}",
                    file_rel_path=rel,
                    details={"error": "symlink_not_allowed"},
                )
            )
            continue
        try:
            resolved = entry.resolve()
        except OSError as exc:
            findings.append(
                _finding(
                    "data.path_invalid",
                    "unsupported",
                    "data",
                    f"地图文件路径无法解析：{rel}（{exc}）",
                    file_rel_path=rel,
                    details={"error": str(exc)},
                )
            )
            continue
        if not resolved.is_relative_to(content_root) or not entry.is_file():
            findings.append(
                _finding(
                    "data.path_invalid",
                    "unsupported",
                    "data",
                    f"地图文件不是内容根内的普通文件：{rel}",
                    file_rel_path=rel,
                    details={"error": "not_a_contained_regular_file"},
                )
            )
            continue
        map_files.append(rel)

    if not common_events_info["path_valid"]:
        findings.append(
            _finding(
                "data.path_invalid",
                "unsupported",
                "data",
                f"data/CommonEvents.json 路径无效或越界：{common_events_info['error']}",
                file_rel_path="data/CommonEvents.json",
                details={"error": common_events_info["error"]},
            )
        )
    elif not common_events_info["exists"]:
        findings.append(
            _finding(
                "data.baseline_missing",
                "unsupported",
                "data",
                "缺失 data/CommonEvents.json，不能按零条公共事件处理。",
                file_rel_path="data/CommonEvents.json",
            )
        )
    if not map_files:
        findings.append(
            _finding(
                "data.baseline_missing",
                "unsupported",
                "data",
                "data/ 顶层未找到任何有效的 MapNNN.json 地图文件。",
                file_rel_path="data",
            )
        )
    return {
        "data_dir_exists": True,
        "common_events_present": bool(common_events_info["exists"]),
        "map_count": len(map_files),
    }


def _compute_window_diff(
    approved_materials: Mapping[str, str],
    approved_message_styles: bool,
    current_materials: Mapping[str, str],
    current_message_styles: bool,
    findings: list[dict[str, Any]],
    *,
    plugins_registry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    unchanged: list[str] = []
    changed: list[dict[str, str]] = []
    added: list[dict[str, str]] = []
    removed: list[dict[str, str]] = []

    all_paths = sorted(set(approved_materials) | set(current_materials))
    for rel_path in all_paths:
        old_sha = approved_materials.get(rel_path)
        new_sha = current_materials.get(rel_path)
        if old_sha is not None and new_sha is not None:
            if old_sha == new_sha:
                unchanged.append(rel_path)
            else:
                changed.append({
                    "file_rel_path": rel_path,
                    "approved_sha256": old_sha,
                    "current_sha256": new_sha,
                })
        elif old_sha is None and new_sha is not None:
            added.append({"file_rel_path": rel_path, "current_sha256": new_sha})
        elif old_sha is not None and new_sha is None:
            removed.append({"file_rel_path": rel_path, "approved_sha256": old_sha})

    renamed_plugins: list[dict[str, str]] = []
    used_added: set[str] = set()
    used_removed: set[str] = set()
    added_plugins = [row for row in added if row["file_rel_path"].startswith("js/plugins/")]
    removed_plugins = [row for row in removed if row["file_rel_path"].startswith("js/plugins/")]
    for rem in removed_plugins:
        for add in added_plugins:
            if add["file_rel_path"] in used_added:
                continue
            if rem["approved_sha256"] == add["current_sha256"]:
                renamed_plugins.append({
                    "old_path": rem["file_rel_path"],
                    "new_path": add["file_rel_path"],
                    "sha256": rem["approved_sha256"],
                })
                used_removed.add(rem["file_rel_path"])
                used_added.add(add["file_rel_path"])
                break

    message_styles_changed = bool(approved_message_styles != current_message_styles)

    for row in changed:
        findings.append(
            _finding(
                "material.sha256_changed",
                "material_changed",
                "diff",
                f"材料摘要与已批准支持窗口不一致：{row['file_rel_path']}",
                file_rel_path=row["file_rel_path"],
                details=row,
            )
        )
    for row in renamed_plugins:
        findings.append(
            _finding(
                "plugin.renamed_from_approved",
                "material_changed",
                "diff",
                f"插件疑似改名（内容摘要相同）：{row['old_path']} -> {row['new_path']}",
                file_rel_path=row["new_path"],
                details=row,
            )
        )
    for row in added:
        if row["file_rel_path"] in used_added:
            continue
        findings.append(
            _finding(
                "plugin.added_since_approved",
                "material_changed",
                "diff",
                f"相对已批准支持窗口新增材料：{row['file_rel_path']}",
                file_rel_path=row["file_rel_path"],
                details=row,
            )
        )
    for row in removed:
        if row["file_rel_path"] in used_removed:
            continue
        findings.append(
            _finding(
                "plugin.removed_since_approved",
                "material_changed",
                "diff",
                f"相对已批准支持窗口缺失/移除材料：{row['file_rel_path']}",
                file_rel_path=row["file_rel_path"],
                details=row,
            )
        )
    if message_styles_changed:
        findings.append(
            _finding(
                "plugin.message_styles_profile_changed",
                "material_changed",
                "diff",
                f"GALV_MessageStyles 启用状态变化：approved={approved_message_styles}, current={current_message_styles}",
                file_rel_path="js/plugins.js",
                details={
                    "approved_message_styles": approved_message_styles,
                    "current_message_styles": current_message_styles,
                },
            )
        )

    changed_paths = {row["file_rel_path"] for row in changed}
    plugins_registry_changed = "js/plugins.js" in changed_paths
    reg_info = plugins_registry or {}
    current_reg_order = list(reg_info.get("registration_order") or [])
    current_enabled_order = list(reg_info.get("enabled_order") or [])
    current_disabled = list(reg_info.get("disabled_names") or [])
    plugin_file_changes = any(
        row["file_rel_path"].startswith("js/plugins/") for row in changed
    ) or bool(added_plugins or removed_plugins)
    if plugins_registry_changed and not plugin_file_changes and not message_styles_changed:
        findings.append(
            _finding(
                "plugins_registry.order_or_entry_changed",
                "material_changed",
                "diff",
                "js/plugins.js 内容已变化，但插件脚本文件未增删改（可能为启用顺序交换、禁用行变更或参数/状态调整）；"
                "禁用插件仅作静态核对、不代表运行时实际执行。",
                file_rel_path="js/plugins.js",
                details={
                    "registration_order": current_reg_order,
                    "enabled_order": current_enabled_order,
                    "disabled_plugins": current_disabled,
                    "runtime_execution_assumed": False,
                },
            )
        )

    has_changes = bool(changed or added or removed or message_styles_changed)
    return {
        "unchanged_materials": unchanged,
        "changed_materials": changed,
        "added_materials": added,
        "removed_materials": removed,
        "renamed_plugins": renamed_plugins,
        "message_styles_changed": message_styles_changed,
        "approved_message_styles": approved_message_styles,
        "current_message_styles": current_message_styles,
        "plugins_registry_changed": plugins_registry_changed,
        "current_registration_order": current_reg_order,
        "current_enabled_order": current_enabled_order,
        "current_disabled_plugins": current_disabled,
        "has_changes": has_changes,
        "summary_counts": {
            "unchanged": len(unchanged),
            "changed": len(changed),
            "added": len(added),
            "removed": len(removed),
            "renamed": len(renamed_plugins),
        },
    }


def diff_plugin_registrations(
    previous_report: Mapping[str, Any],
    current_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare plugin ordering, enabled states, and disabled entries between two reports."""
    prev_reg = previous_report.get("plugins_registry") or {}
    curr_reg = current_report.get("plugins_registry") or {}
    prev_plugins = list(previous_report.get("plugins") or [])
    curr_plugins = list(current_report.get("plugins") or [])

    prev_by_name = {row["name"]: row for row in prev_plugins if isinstance(row.get("name"), str)}
    curr_by_name = {row["name"]: row for row in curr_plugins if isinstance(row.get("name"), str)}

    prev_reg_order = list(prev_reg.get("registration_order") or [row["name"] for row in prev_plugins if row.get("name")])
    curr_reg_order = list(curr_reg.get("registration_order") or [row["name"] for row in curr_plugins if row.get("name")])
    prev_enabled_order = list(
        prev_reg.get("enabled_order")
        or [row["name"] for row in prev_plugins if row.get("name") and row.get("enabled")]
    )
    curr_enabled_order = list(
        curr_reg.get("enabled_order")
        or [row["name"] for row in curr_plugins if row.get("name") and row.get("enabled")]
    )

    enabled_order_changed = prev_enabled_order != curr_enabled_order
    registration_order_changed = prev_reg_order != curr_reg_order
    status_toggled_plugins: list[dict[str, Any]] = []
    disabled_entry_changes: list[dict[str, Any]] = []

    for name in sorted(set(prev_by_name) | set(curr_by_name)):
        prev = prev_by_name.get(name)
        curr = curr_by_name.get(name)
        prev_enabled = bool(prev.get("enabled")) if prev is not None else None
        curr_enabled = bool(curr.get("enabled")) if curr is not None else None
        prev_idx = prev.get("registration_index") if prev is not None else None
        curr_idx = curr.get("registration_index") if curr is not None else None
        if prev is not None and curr is not None and prev_enabled != curr_enabled:
            status_toggled_plugins.append({
                "name": name,
                "previous_enabled": prev_enabled,
                "current_enabled": curr_enabled,
            })

        involves_disabled = (prev is not None and not prev_enabled) or (curr is not None and not curr_enabled)
        if not involves_disabled:
            continue
        change_types: list[str] = []
        if prev is None and curr is not None:
            change_types.append("added")
        elif prev is not None and curr is None:
            change_types.append("removed")
        else:
            assert prev is not None and curr is not None
            if prev_enabled != curr_enabled:
                change_types.append("status_toggled")
            if prev_idx != curr_idx:
                change_types.append("order_moved")
            prev_entry_sha = prev.get("entry_sha256")
            curr_entry_sha = curr.get("entry_sha256")
            if (prev_entry_sha and curr_entry_sha and prev_entry_sha != curr_entry_sha) or (
                not (prev_entry_sha and curr_entry_sha)
                and (
                    prev.get("description") != curr.get("description")
                    or prev.get("parameter_count") != curr.get("parameter_count")
                    or prev.get("string_parameter_leaf_count") != curr.get("string_parameter_leaf_count")
                )
            ):
                change_types.append("entry_changed")
            if prev.get("sha256") != curr.get("sha256"):
                change_types.append("file_sha256_changed")
        if change_types:
            disabled_entry_changes.append({
                "name": name,
                "change_types": change_types,
                "previous_index": prev_idx,
                "current_index": curr_idx,
                "previous_enabled": prev_enabled,
                "current_enabled": curr_enabled,
                "runtime_execution_assumed": False,
            })

    has_changes = bool(
        enabled_order_changed
        or registration_order_changed
        or status_toggled_plugins
        or disabled_entry_changes
    )
    return {
        "previous_registration_order": prev_reg_order,
        "current_registration_order": curr_reg_order,
        "registration_order_changed": registration_order_changed,
        "previous_enabled_order": prev_enabled_order,
        "current_enabled_order": curr_enabled_order,
        "enabled_order_changed": enabled_order_changed,
        "status_toggled_plugins": status_toggled_plugins,
        "disabled_entry_changes": disabled_entry_changes,
        "runtime_execution_assumed": False,
        "has_changes": has_changes,
    }


def _assign_item_statuses(
    core_files: list[dict[str, Any]],
    plugins_registry: dict[str, Any],
    plugins: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    approved_loaded: bool,
    diff: dict[str, Any] | None,
) -> None:
    unsupported_by_path = {
        f["file_rel_path"]
        for f in findings
        if f["severity"] == "unsupported" and f["file_rel_path"]
    }
    changed_paths = set()
    unchanged_paths = set()
    if diff is not None:
        changed_paths.update(row["file_rel_path"] for row in diff["changed_materials"])
        changed_paths.update(row["new_path"] for row in diff["renamed_plugins"])
        if diff["message_styles_changed"]:
            changed_paths.add("js/plugins.js")
        unchanged_paths.update(diff["unchanged_materials"])

    for row in [*core_files, plugins_registry, *plugins]:
        rel_path = row["file_rel_path"]
        if rel_path in unsupported_by_path:
            row["status"] = STATUS_UNSUPPORTED
        elif approved_loaded and diff is not None:
            if rel_path in changed_paths:
                row["status"] = STATUS_MATERIAL_CHANGED
            elif rel_path in unchanged_paths:
                row["status"] = STATUS_VERIFIED
            else:
                row["status"] = STATUS_UNKNOWN
        else:
            row["status"] = STATUS_UNKNOWN


def build_support_window_draft(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a non-approving pending-review draft from an investigation report."""
    compat_status = str(report.get("compatibility_status") or STATUS_UNKNOWN)
    core_files = list(report.get("core_files") or [])
    plugins_registry = dict(report.get("plugins_registry") or {})
    plugins = list(report.get("plugins") or [])
    findings = list(report.get("findings") or [])

    all_cores_present = len(core_files) == len(CORE_FILES) and all(
        bool(row.get("exists") and row.get("path_valid") and row.get("sha256"))
        for row in core_files
    )
    registry_ready = bool(
        plugins_registry.get("exists")
        and plugins_registry.get("path_valid")
        and plugins_registry.get("parse_ok")
        and plugins_registry.get("sha256")
    )
    all_plugins_present = all(
        bool(row.get("exists") and row.get("path_valid") and row.get("sha256"))
        for row in plugins
    )
    candidate_ready = (
        compat_status != STATUS_UNSUPPORTED
        and all_cores_present
        and registry_ready
        and all_plugins_present
    )

    candidate_window: dict[str, Any] | None = None
    if candidate_ready:
        materials: dict[str, str] = {}
        for row in core_files:
            materials[row["file_rel_path"]] = row["sha256"]
        materials["js/plugins.js"] = plugins_registry["sha256"]
        for row in plugins:
            materials[row["file_rel_path"]] = row["sha256"]
        message_styles = any(
            row.get("name") == "GALV_MessageStyles" and bool(row.get("enabled"))
            for row in plugins
        )
        candidate_window = {
            "schema_version": 1,
            "material_sha256": dict(sorted(materials.items())),
            "message_styles": message_styles,
        }

    blocking_reasons = [
        f"{item['code']}: {item['message']}"
        for item in findings
        if item.get("severity") == "unsupported"
    ]
    review_required_items = [
        {
            "code": item["code"],
            "severity": item["severity"],
            "file_rel_path": item.get("file_rel_path") or "",
            "line": item.get("line"),
            "message": item["message"],
        }
        for item in findings
        if item.get("severity") in {"warning", "review_required", "material_changed", "unsupported"}
    ]
    return {
        "kind": DRAFT_KIND,
        "draft_schema_version": DRAFT_SCHEMA_VERSION,
        "approval_status": "pending_review",
        "approved": False,
        "may_be_used_as_support_window": False,
        "report_digest": str(report.get("report_digest") or ""),
        "compatibility_status": compat_status,
        "content_root": str(report.get("content_root") or ""),
        "candidate_ready_for_review": candidate_ready,
        "candidate_support_window": candidate_window,
        "review_required_items": review_required_items,
        "blocking_reasons": blocking_reasons,
        "approved_window_diff": report.get("approved_window_diff"),
        "previous_report_diff": report.get("previous_report_diff"),
        "review_instructions": [
            "此文件仅为待审阅草稿，不能直接作为 support_window_file 使用。",
            "请人工或独立审阅核对核心版本声明冲突、全部启用/禁用插件及与旧批准版本的差异。",
            "明确批准后，另存仅含 schema_version=1、material_sha256、message_styles 的独立批准文件，并在配置中引用。",
            "支持窗口批准不代替覆盖审阅，导入后仍需执行 coverage-status、coverage-review-import 与 doctor。",
        ],
    }


def inspect_mv_compatibility(
    input_root: str | Path,
    *,
    approved_window_file: str | Path | None = None,
    previous_report_file: str | Path | None = None,
    config_file: str | Path | None = None,
) -> dict[str, Any]:
    """Statically investigate an MV directory and return a structured report.

    Reads core scripts, ``js/plugins.js``, registered plugin files (enabled and
    disabled), and data baseline markers without executing JavaScript or writing
    any files. Never marks unknown, conflicted, changed, or unreviewed inputs
    as verified.
    """
    location = locate_mv_content_root(input_root, config_file=config_file)
    content_root = Path(location["content_root"])
    findings: list[dict[str, Any]] = []

    core_files, core_summary = _inspect_core_files(content_root, findings)
    mz_info = _detect_mz_markers(content_root, core_summary["present_count"], findings)
    plugins_registry, valid_entries = _inspect_plugins_registry(content_root, findings)
    plugins, unregistered_plugins, mz_plugin_target = _inspect_registered_plugins(
        content_root, valid_entries, findings
    )
    data_baseline = _inspect_data_baseline(content_root, findings)

    mv_mz_mixed = bool(mz_info["mv_mz_mixed"] or mz_plugin_target or core_summary.get("core_mz_signal"))
    current_message_styles = any(
        row["name"] == "GALV_MessageStyles" and row["enabled"] for row in plugins
    )
    current_materials: dict[str, str] = {}
    for row in core_files:
        if row["exists"] and row["path_valid"] and row["sha256"]:
            current_materials[row["file_rel_path"]] = row["sha256"]
    if plugins_registry["exists"] and plugins_registry["path_valid"] and plugins_registry["sha256"]:
        current_materials["js/plugins.js"] = plugins_registry["sha256"]
    for row in plugins:
        if row["exists"] and row["path_valid"] and row["sha256"]:
            current_materials[row["file_rel_path"]] = row["sha256"]

    approved_window_info: dict[str, Any] = {
        "path": "",
        "status": "not_provided",
        "digest": "",
        "message_styles": None,
        "error": "",
    }
    approved_window_diff: dict[str, Any] | None = None
    if approved_window_file is not None and str(approved_window_file).strip():
        resolved_window = _resolve_input_path(approved_window_file, config_file=config_file)
        approved_window_info["path"] = str(resolved_window)
        if not resolved_window.is_file():
            approved_window_info["status"] = "missing"
            approved_window_info["error"] = f"Approved support window file not found: {resolved_window}"
            findings.append(
                _finding(
                    "approved_window.missing",
                    "unsupported",
                    "approved_window",
                    f"指定的已批准支持窗口文件不存在：{resolved_window}",
                    file_rel_path=str(resolved_window),
                )
            )
        else:
            try:
                loaded_window = load_approved_support_window(resolved_window)
            except (ValueError, RecursionError) as exc:
                msg = str(exc)
                is_draft_rejected = "draft or report cannot be used directly" in msg
                approved_window_info["status"] = "draft_rejected" if is_draft_rejected else "invalid"
                approved_window_info["error"] = msg
                findings.append(
                    _finding(
                        "approved_window.draft_rejected" if is_draft_rejected else "approved_window.invalid",
                        "unsupported",
                        "approved_window",
                        msg,
                        file_rel_path=str(resolved_window),
                    )
                )
            else:
                approved_window_info["status"] = "loaded"
                approved_window_info["digest"] = loaded_window.digest
                approved_window_info["message_styles"] = loaded_window.message_styles
                approved_window_diff = _compute_window_diff(
                    dict(loaded_window.material_sha256),
                    loaded_window.message_styles,
                    current_materials,
                    current_message_styles,
                    findings,
                    plugins_registry=plugins_registry,
                )

    previous_report_info: dict[str, Any] = {
        "path": "",
        "status": "not_provided",
        "digest": "",
        "error": "",
    }
    previous_report_diff: dict[str, Any] | None = None
    if previous_report_file is not None and str(previous_report_file).strip():
        resolved_prev = _resolve_input_path(previous_report_file, config_file=config_file)
        previous_report_info["path"] = str(resolved_prev)
        if not resolved_prev.is_file():
            previous_report_info["status"] = "missing"
            previous_report_info["error"] = f"Previous compatibility report not found: {resolved_prev}"
            findings.append(
                _finding(
                    "previous_report.missing",
                    "unsupported",
                    "previous_report",
                    f"指定的上一版兼容性报告不存在：{resolved_prev}",
                    file_rel_path=str(resolved_prev),
                )
            )
        else:
            try:
                prev_payload = json.loads(
                    resolved_prev.read_text(encoding="utf-8-sig"),
                    object_pairs_hook=_unique_object,
                    parse_constant=_reject_constant,
                )
                if not isinstance(prev_payload, dict) or prev_payload.get("kind") != REPORT_KIND:
                    raise ValueError(f"Expected JSON object with kind={REPORT_KIND!r}.")
                prev_reg = prev_payload.get("plugins_registry")
                prev_plugins = prev_payload.get("plugins")
                if not isinstance(prev_reg, dict):
                    raise ValueError("Previous report plugins_registry must be a JSON object.")
                if not isinstance(prev_plugins, list) or any(not isinstance(item, dict) for item in prev_plugins):
                    raise ValueError("Previous report plugins must be a JSON array of objects.")
                for order_key in ("registration_order", "enabled_order"):
                    if order_key in prev_reg and (
                        not isinstance(prev_reg[order_key], list)
                        or any(not isinstance(name, str) for name in prev_reg[order_key])
                    ):
                        raise ValueError(f"Previous report plugins_registry.{order_key} must be a list of strings.")
                computed_diff = diff_plugin_registrations(
                    prev_payload,
                    {"plugins_registry": plugins_registry, "plugins": plugins},
                )
            except (OSError, UnicodeError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
                previous_report_info["status"] = "invalid"
                previous_report_info["error"] = str(exc)
                findings.append(
                    _finding(
                        "previous_report.invalid",
                        "unsupported",
                        "previous_report",
                        f"无法解析上一版兼容性报告：{exc}",
                        file_rel_path=str(resolved_prev),
                    )
                )
            else:
                previous_report_info["status"] = "loaded"
                previous_report_info["digest"] = str(prev_payload.get("report_digest") or "")
                previous_report_diff = computed_diff
                if previous_report_diff["enabled_order_changed"]:
                    findings.append(
                        _finding(
                            "plugin.enabled_order_changed",
                            "material_changed",
                            "diff",
                            "启用插件加载顺序已变化："
                            f"{previous_report_diff['previous_enabled_order']} -> "
                            f"{previous_report_diff['current_enabled_order']}",
                            file_rel_path="js/plugins.js",
                            details={
                                "previous_enabled_order": previous_report_diff["previous_enabled_order"],
                                "current_enabled_order": previous_report_diff["current_enabled_order"],
                            },
                        )
                    )
                for toggle in previous_report_diff["status_toggled_plugins"]:
                    findings.append(
                        _finding(
                            "plugin.status_toggled",
                            "material_changed",
                            "diff",
                            f"插件 {toggle['name']} 启用状态变化："
                            f"{toggle['previous_enabled']} -> {toggle['current_enabled']}"
                            "（禁用项仅作静态核对、不代表运行时实际执行）。",
                            file_rel_path=f"js/plugins/{toggle['name']}.js",
                            details=toggle,
                        )
                    )
                for entry_change in previous_report_diff["disabled_entry_changes"]:
                    if "status_toggled" in entry_change["change_types"]:
                        continue
                    findings.append(
                        _finding(
                            "plugin.disabled_entry_changed",
                            "material_changed",
                            "diff",
                            f"禁用插件登记项变化：{entry_change['name']} "
                            f"({', '.join(entry_change['change_types'])})；"
                            "仅作静态核对、不代表运行时实际执行。",
                            file_rel_path="js/plugins.js",
                            details=entry_change,
                        )
                    )

    approved_loaded = approved_window_info["status"] == "loaded"
    _assign_item_statuses(
        core_files, plugins_registry, plugins, findings, approved_loaded, approved_window_diff
    )

    if any(item["severity"] == "unsupported" for item in findings):
        compatibility_status = STATUS_UNSUPPORTED
    elif (approved_loaded and approved_window_diff is not None and approved_window_diff["has_changes"]) or (
        previous_report_diff is not None and previous_report_diff["has_changes"]
    ):
        compatibility_status = STATUS_MATERIAL_CHANGED
    elif approved_loaded and approved_window_diff is not None:
        compatibility_status = STATUS_VERIFIED
    else:
        compatibility_status = STATUS_UNKNOWN

    engine_assessment = {
        "detected_engine": location["detection_engine"],
        "detection_source": location["detection_source"],
        "mv_core_present_count": core_summary["present_count"],
        "mz_core_files": mz_info["mz_core_files"],
        "mz_plugin_target_detected": mz_plugin_target,
        "mv_mz_mixed": mv_mz_mixed,
        "mz_only": mz_info["mz_only"],
    }

    report_core: dict[str, Any] = {
        "kind": REPORT_KIND,
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "may_be_used_as_support_window": False,
        "input_root": location["input_root"],
        "content_root": location["content_root"],
        "compatibility_status": compatibility_status,
        "engine_assessment": engine_assessment,
        "core_files": core_files,
        "core_summary": core_summary,
        "plugins_registry": plugins_registry,
        "plugins": plugins,
        "unregistered_plugin_files": unregistered_plugins,
        "data_baseline": data_baseline,
        "approved_window": approved_window_info,
        "approved_window_diff": approved_window_diff,
        "previous_report": previous_report_info,
        "previous_report_diff": previous_report_diff,
        "findings": findings,
        "static_inspection_only": True,
        "game_scripts_executed": False,
        "provider_requests_made": False,
    }
    report_digest = digest_json(report_core)
    report: dict[str, Any] = {
        **report_core,
        "report_digest": report_digest,
        "generated_at": _utc_now_iso(),
    }
    report["draft"] = build_support_window_draft(report)
    return report


def render_compatibility_review_markdown(report: Mapping[str, Any]) -> str:
    """Render a concise human-review Markdown checklist for one report."""
    status = str(report.get("compatibility_status") or STATUS_UNKNOWN)
    core_summary = report.get("core_summary") or {}
    registry = report.get("plugins_registry") or {}
    engine_info = report.get("engine_assessment") or {}
    approved = report.get("approved_window") or {}
    diff = report.get("approved_window_diff")
    findings = list(report.get("findings") or [])
    plugins = list(report.get("plugins") or [])
    unregistered = list(report.get("unregistered_plugin_files") or [])

    lines = [
        "# RPG Maker MV 兼容性调查待审阅清单",
        "",
        "> **重要提示**：本清单和同目录 `support_window_draft.json` / `compatibility_report.json`",
        "> 均为只读静态调查产物，**不可直接当作已批准的 `support_window_file` 使用**。",
        "> 未知、冲突、材料变化和未审阅项均未自动放行。",
        "",
        "## 概览",
        "",
        f"- 调查状态：`{status}`",
        f"- 内容根：`{report.get('content_root') or ''}`",
        f"- 报告摘要：`{report.get('report_digest') or ''}`",
        f"- 核心文件：{core_summary.get('present_count', 0)}/{core_summary.get('expected_count', len(CORE_FILES))}",
        f"- 核心版本结论：`{core_summary.get('resolved_version', 'unknown')}`"
        f"（冲突：{'是' if core_summary.get('version_conflict') else '否'}；上游字节等价：unknown）",
        f"- MV/MZ 混用：{'是' if engine_info.get('mv_mz_mixed') else '否'}",
        f"- 插件注册表解析：{'通过' if registry.get('parse_ok') else '失败'}"
        f"（共 {registry.get('valid_entry_count', 0)} 项，启用 {registry.get('enabled_count', 0)}，禁用 {registry.get('disabled_count', 0)}）",
        f"- 启用插件顺序：{', '.join(registry.get('enabled_order') or []) or '（无）'}",
        f"- 已批准窗口状态：`{approved.get('status', 'not_provided')}`",
        f"- 执行游戏脚本：否（纯静态读取；禁用插件仅作静态核对、不代表运行时实际执行）；调用付费服务：否",
        "",
        "## 核心文件（6 项）",
        "",
        "| 文件 | 状态 | 大小 | SHA-256 | 版本声明来源 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in report.get("core_files") or []:
        decls = ", ".join(
            f"{d['source']}={d['value']} (L{d['line']})"
            for d in (row.get("version_declarations") or [])
        ) or "none"
        sha = (row.get("sha256") or "missing")[:16]
        lines.append(
            f"| `{row['file_rel_path']}` | `{row.get('status', STATUS_UNKNOWN)}` | "
            f"{row.get('size') if row.get('size') is not None else '-'} | `{sha}` | {decls} |"
        )

    lines.extend([
        "",
        "## 已注册插件（含禁用，禁用项仅静态核对不代表执行）",
        "",
        "| 顺序 | 插件 | 启用 | 状态 | 影响范围 | 版本声明 | 静态线索 | SHA-256 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for row in plugins:
        decls = ", ".join(
            f"{d['source']}={d['value']} (L{d['line']})"
            for d in (row.get("version_declarations") or [])
        ) or "unknown"
        clues = ", ".join(row.get("static_clues") or []) or "-"
        sha = (row.get("sha256") or "missing")[:16]
        idx = row.get("registration_index")
        lines.append(
            f"| {idx if idx is not None else '-'} | `{row['name']}` | {'启用' if row.get('enabled') else '禁用（未执行）'} | "
            f"`{row.get('status', STATUS_UNKNOWN)}` | `{row.get('impact_scope', 'unknown')}` | "
            f"{decls} | {clues} | `{sha}` |"
        )

    dup_names = list(registry.get("duplicate_names") or [])
    case_collisions = list(registry.get("case_collisions") or [])
    if dup_names or case_collisions:
        lines.extend(["", "## 注册表重复与大小写冲突", ""])
        for name in dup_names:
            lines.append(f"- 重复注册：`{name}`")
        for collision in case_collisions:
            lines.append(f"- 大小写冲突：`{', '.join(collision.get('names') or [])}`")

    if unregistered:
        lines.extend(["", "## 未注册插件文件（仅供参考，不纳入支持窗口）", ""])
        for row in unregistered:
            sha = (row.get("sha256") or "-")[:16]
            lines.append(f"- `{row['file_rel_path']}` (`{sha}`)")

    if isinstance(diff, Mapping):
        counts = diff.get("summary_counts") or {}
        lines.extend([
            "",
            "## 与已批准窗口的差异",
            "",
            f"- 未变更：{counts.get('unchanged', 0)}",
            f"- 内容变更：{counts.get('changed', 0)}",
            f"- 新增：{counts.get('added', 0)}",
            f"- 移除/缺失：{counts.get('removed', 0)}",
            f"- 疑似改名（同 SHA-256）：{counts.get('renamed', 0)}",
            f"- GALV_MessageStyles 状态变化：{'是' if diff.get('message_styles_changed') else '否'}",
        ])

    prev_diff = report.get("previous_report_diff")
    if isinstance(prev_diff, Mapping):
        lines.extend([
            "",
            "## 与上一版调查报告的注册差异",
            "",
            f"- 启用插件顺序变化：{'是' if prev_diff.get('enabled_order_changed') else '否'}"
            f"（{prev_diff.get('previous_enabled_order') or []} -> {prev_diff.get('current_enabled_order') or []}）",
            f"- 登记顺序变化：{'是' if prev_diff.get('registration_order_changed') else '否'}",
            f"- 启停状态切换：{len(prev_diff.get('status_toggled_plugins') or [])} 项",
            f"- 禁用项变更（仅静态核对，未执行）：{len(prev_diff.get('disabled_entry_changes') or [])} 项",
        ])
        for item in prev_diff.get("disabled_entry_changes") or []:
            lines.append(
                f"  - `{item['name']}`: {', '.join(item.get('change_types') or [])} "
                f"(index {item.get('previous_index')} -> {item.get('current_index')})"
            )

    lines.extend(["", "## 发现与定位证据", ""])
    if findings:
        for item in findings:
            loc = item.get("file_rel_path") or "-"
            if item.get("line") is not None:
                loc = f"{loc}:L{item['line']}"
            lines.append(f"- `[{item['severity']}]` `{item['code']}` (`{loc}`): {item['message']}")
    else:
        lines.append("- 未发现额外问题；如尚未完成覆盖审阅，仍需继续导出并导入独立覆盖核对记录。")

    lines.extend([
        "",
        "## 人工审阅与后续步骤",
        "",
        "1. 核对上述核心文件、版本声明冲突、禁用与未知插件及与旧批准版本的差异。",
        "2. 确认无阻断项且范围可接受后，另存独立批准文件（仅含 `schema_version: 1`、`material_sha256`、`message_styles`）。",
        "3. 在项目配置或「准备 MV 项目」中选择该批准文件，继续运行 `coverage-status --export-dir <DIR>`、`coverage-review-import` 与 `doctor`。",
        "",
    ])
    return "\n".join(lines)


def _is_within_or_equal(child: Path, parent: Path) -> bool:
    return child == parent or child.is_relative_to(parent)


def _read_raw_config_mv_paths(
    config_file: str | Path | None = None,
    raw_config: Mapping[str, Any] | None = None,
) -> tuple[list[Path], list[Path]]:
    """Extract raw declared MV directory roots and window/config files before shrinking.

    Never lets ``resolve_project_configuration`` erase an outer package directory
    (e.g. ``pkg/`` vs ``pkg/www``) or an ``original/work`` project container.
    """
    dir_roots: list[Path] = []
    file_paths: list[Path] = []
    cfg_path: Path | None = None
    if config_file is not None and str(config_file).strip():
        try:
            cfg_path = Path(config_file).expanduser().resolve()
        except OSError:
            cfg_path = None
        if cfg_path is not None:
            file_paths.append(cfg_path)
    base_dir = cfg_path.parent if cfg_path is not None else None

    sources: list[Mapping[str, Any]] = []
    if isinstance(raw_config, Mapping):
        sources.append(raw_config)
    if cfg_path is not None and cfg_path.is_file():
        try:
            loaded = json.loads(
                cfg_path.read_text(encoding="utf-8-sig"),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
        except (OSError, UnicodeError, ValueError, RecursionError):
            loaded = None
        if isinstance(loaded, Mapping):
            sources.append(loaded)

    def resolve_entry(value: Any) -> Path | None:
        if not isinstance(value, (str, Path)):
            return None
        text = str(value).strip()
        if not text:
            return None
        try:
            candidate = Path(text).expanduser()
            if not candidate.is_absolute() and base_dir is not None:
                candidate = base_dir / candidate
            return candidate.resolve()
        except OSError:
            return None

    for cfg in sources:
        game_root = resolve_entry(cfg.get("game_root"))
        if game_root is not None:
            dir_roots.append(game_root)
        mv_section = cfg.get("rpgmaker_mv")
        if isinstance(mv_section, Mapping):
            src_root = resolve_entry(mv_section.get("source_root"))
            if src_root is not None:
                dir_roots.append(src_root)
            win_path = resolve_entry(mv_section.get("support_window_file"))
            if win_path is not None:
                file_paths.append(win_path)
    return dir_roots, file_paths


def collect_mv_protected_roots(
    raw_paths: Sequence[str | Path] = (),
    *,
    config_file: str | Path | None = None,
    raw_config: Mapping[str, Any] | None = None,
) -> list[Path]:
    """Collect raw declared roots, resolved content roots, and outer MV package roots.

    Expands at most two ancestors above each resolved content root only when
    bounded MV/MZ detection maps the ancestor back to that exact content root
    (protecting ``pkg/`` for ``pkg/www`` and ``proj/`` + ``proj/work/`` for
    ``proj/work/www`` or ``proj/original``). Plain parent folders containing
    sibling ``source/`` and ``target/`` directories are never added.
    """
    roots: list[Path] = []
    seen: set[Path] = set()

    def add_dir(path: Path) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            return
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            roots.append(resolved)

    def expand_root(raw_dir: Path) -> None:
        add_dir(raw_dir)
        if not raw_dir.is_dir():
            return
        try:
            loc = locate_mv_content_root(raw_dir)
        except (ValueError, OSError):
            return
        content = Path(loc["content_root"]).resolve()
        add_dir(content)
        if loc["detection_source"] == "direct_fallback":
            return
        for anc in tuple(content.parents)[:2]:
            try:
                anc_loc = locate_mv_content_root(anc)
            except (ValueError, OSError):
                continue
            if anc_loc["detection_source"] == "direct_fallback":
                continue
            anc_content = Path(anc_loc["content_root"]).resolve()
            if anc_content == content:
                add_dir(anc)
                continue
            if (anc / "original").is_dir() and (anc / "work").is_dir():
                orig = (anc / "original").resolve()
                orig_www = (orig / "www").resolve()
                if content in {orig, orig_www}:
                    add_dir(anc)
                    add_dir(orig)
                    add_dir(anc / "work")

    for item in raw_paths:
        text = str(item or "").strip()
        if not text:
            continue
        try:
            resolved = _resolve_input_path(text, config_file=config_file)
        except OSError:
            continue
        if resolved.is_dir():
            expand_root(resolved)

    cfg_dirs, _cfg_files = _read_raw_config_mv_paths(config_file=config_file, raw_config=raw_config)
    for cfg_dir in cfg_dirs:
        if cfg_dir.is_dir():
            expand_root(cfg_dir)

    return roots


def export_mv_compatibility_package(
    report: Mapping[str, Any],
    output_dir: str | Path,
    *,
    protected_paths: Sequence[str | Path] = (),
    config_file: str | Path | None = None,
    raw_config: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Export report, pending-review draft, and Markdown checklist safely.

    Refuses to write inside the game/source/target roots (including outer
    package and ``original/work`` containers), refuses to overwrite any
    existing report/draft/review file, and refuses to touch an approved
    support window or config file. Relative ``protected_paths`` resolve against
    ``config_file`` when supplied, otherwise the current working directory.
    """
    raw_dir = str(output_dir or "").strip()
    if not raw_dir:
        raise ValueError("MV compatibility export directory is required.")
    out_dir = Path(raw_dir).expanduser().resolve()

    dir_candidates: list[str | Path] = []
    for key in ("content_root", "input_root"):
        value = str(report.get(key) or "").strip()
        if value:
            dir_candidates.append(value)

    approved_files: list[Path] = []
    approved_info = report.get("approved_window")
    if isinstance(approved_info, Mapping) and str(approved_info.get("path") or "").strip():
        approved_files.append(Path(str(approved_info["path"])).expanduser().resolve())
    prev_info = report.get("previous_report")
    if isinstance(prev_info, Mapping) and str(prev_info.get("path") or "").strip():
        approved_files.append(Path(str(prev_info["path"])).expanduser().resolve())

    for item in protected_paths:
        text = str(item or "").strip()
        if not text:
            continue
        candidate = _resolve_input_path(text, config_file=config_file)
        if candidate.is_dir():
            dir_candidates.append(candidate)
        else:
            approved_files.append(candidate)

    _cfg_dirs, cfg_files = _read_raw_config_mv_paths(config_file=config_file, raw_config=raw_config)
    approved_files.extend(cfg_files)

    protected_roots = collect_mv_protected_roots(
        dir_candidates,
        config_file=config_file,
        raw_config=raw_config,
    )

    for root in protected_roots:
        if _is_within_or_equal(out_dir, root):
            raise ValueError(
                f"MV compatibility export directory must be independent of game/material root: {root}"
            )

    targets = {
        "report_path": out_dir / COMPATIBILITY_REPORT_FILENAME,
        "draft_path": out_dir / SUPPORT_WINDOW_DRAFT_FILENAME,
        "review_markdown_path": out_dir / COMPATIBILITY_REVIEW_FILENAME,
    }
    for target in targets.values():
        if target in approved_files:
            raise ValueError(
                f"MV compatibility export refuses to overwrite approved support window file: {target}"
            )
        if target.exists() or target.is_symlink():
            raise ValueError(
                f"MV compatibility export refuses to overwrite existing file: {target}"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    report_payload = dict(report)
    draft_payload = dict(report.get("draft") or build_support_window_draft(report))
    report_payload.pop("draft", None)

    atomic_write_json(targets["report_path"], report_payload)
    atomic_write_json(targets["draft_path"], draft_payload)
    atomic_write_text(targets["review_markdown_path"], render_compatibility_review_markdown(report))
    return {
        "export_dir": str(out_dir),
        "report_path": str(targets["report_path"]),
        "draft_path": str(targets["draft_path"]),
        "review_markdown_path": str(targets["review_markdown_path"]),
    }


def summarize_mv_compatibility_for_doctor(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact doctor-facing summary from a compatibility report."""
    core_summary = report.get("core_summary") or {}
    engine_info = report.get("engine_assessment") or {}
    registry = report.get("plugins_registry") or {}
    plugins = list(report.get("plugins") or [])
    approved = report.get("approved_window") or {}
    diff = report.get("approved_window_diff")
    draft = report.get("draft") or {}
    return {
        "compatibility_status": str(report.get("compatibility_status") or STATUS_UNKNOWN),
        "content_root": str(report.get("content_root") or ""),
        "detection_engine": str(engine_info.get("detected_engine") or "unknown"),
        "approved_window_status": str(approved.get("status") or "not_provided"),
        "core_present_count": int(core_summary.get("present_count") or 0),
        "core_expected_count": int(core_summary.get("expected_count") or len(CORE_FILES)),
        "core_version_resolved": str(core_summary.get("resolved_version") or "unknown"),
        "core_version_conflict": bool(core_summary.get("version_conflict")),
        "mv_mz_mixed": bool(engine_info.get("mv_mz_mixed")),
        "plugins_registry_ok": bool(registry.get("parse_ok")),
        "plugin_count": len(plugins),
        "enabled_plugin_count": int(registry.get("enabled_count") or 0),
        "disabled_plugin_count": int(registry.get("disabled_count") or 0),
        "duplicate_plugin_count": len(registry.get("duplicate_names") or []),
        "case_collision_count": len(registry.get("case_collisions") or []),
        "unknown_impact_plugin_count": sum(
            1 for row in plugins if row.get("impact_scope") == "unknown"
        ),
        "candidate_ready_for_review": bool(draft.get("candidate_ready_for_review")),
        "diff_summary": dict(diff.get("summary_counts") or {}) if isinstance(diff, Mapping) else None,
        "findings": [
            {
                "code": item["code"],
                "severity": item["severity"],
                "category": item["category"],
                "file_rel_path": item.get("file_rel_path") or "",
                "line": item.get("line"),
                "message": item["message"],
            }
            for item in (report.get("findings") or [])
        ],
        "suggested_command": "mv-compatibility --export-dir <OUTPUT_DIR> --output json",
    }
