"""Read the bounded SugarCube 2.37.3 markup used by the HTML adapter."""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, replace
from html import escape, unescape
from html.entities import html5
from html.parser import HTMLParser

FORMAT_VERSION = "2.37.3"


@dataclass(frozen=True)
class Passage:
    attributes: dict[str, str]
    offset: int
    raw: str


@dataclass(frozen=True)
class Story:
    attributes: dict[str, str]
    passages: tuple[Passage, ...]
    assets: tuple[tuple[str, int], ...]
    runtime_scripts: tuple[tuple[int, int] | None, ...] = ()


class _ExportParser(HTMLParser):
    def __init__(self, text: str):
        super().__init__(convert_charrefs=False)
        self.text = text
        self.line_starts = [0, *(m.end() for m in re.finditer("\n", text))]
        self.attributes: dict[str, str] | None = None
        self.in_story = False
        self.active: tuple[dict[str, str], int] | None = None
        self.passages: list[Passage] = []
        self.assets: list[tuple[str, int]] = []
        self.runtime_scripts: list[tuple[int, int] | None] = []
        self.runtime_start: int | None = None

    def absolute_position(self) -> int:
        line, column = self.getpos()
        return self.line_starts[line - 1] + column

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.active is not None:
            raise ValueError("sugarcube.export.unescaped_passage_markup")
        attributes = {key: value or "" for key, value in attrs}
        if tag in {"tw-storydata", "tw-passagedata"} and len(attributes) != len(attrs):
            raise ValueError("sugarcube.export.duplicate_attribute")
        if tag == "tw-storydata":
            if self.attributes is not None:
                raise ValueError("sugarcube.export.multiple_stories")
            self.attributes = attributes
            self.in_story = True
        elif tag == "tw-passagedata":
            if not self.in_story:
                raise ValueError("sugarcube.export.passage_outside_story")
            raw_tag = self.get_starttag_text()
            assert raw_tag is not None
            self.active = (attributes, self.absolute_position() + len(raw_tag))
        elif tag in {"script", "style"}:
            asset_id = attributes.get("id", "")
            if asset_id in {"twine-user-script", "twine-user-stylesheet"}:
                self.assets.append((asset_id, self.absolute_position()))
            if tag == "script" and ("id", "script-sugarcube") in attrs:
                self.runtime_scripts.append(None)
                script_type = attributes.get("type", "").strip().lower()
                if (not self.in_story and len(attributes) == len(attrs)
                        and not attributes.keys() & {"src", "nomodule"}
                        and script_type in {"", "text/javascript", "application/javascript"}):
                    raw_tag = self.get_starttag_text()
                    assert raw_tag is not None
                    self.runtime_start = self.absolute_position() + len(raw_tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.active is not None or tag in {"tw-storydata", "tw-passagedata"}:
            raise ValueError("sugarcube.export.invalid_structure")
        if tag == "script" and ("id", "script-sugarcube") in attrs:
            self.runtime_scripts.append(None)

    def handle_endtag(self, tag: str) -> None:
        if tag == "tw-passagedata" and self.active is not None:
            attributes, start = self.active
            self.passages.append(
                Passage(attributes, start, self.text[start : self.absolute_position()])
            )
            self.active = None
        elif self.active is not None:
            raise ValueError("sugarcube.export.unescaped_passage_markup")
        elif tag == "tw-storydata":
            if not self.in_story:
                raise ValueError("sugarcube.export.invalid_structure")
            self.in_story = False
        elif tag == "tw-passagedata":
            raise ValueError("sugarcube.export.invalid_structure")
        elif tag == "script" and self.runtime_start is not None:
            self.runtime_scripts[-1] = (self.runtime_start, self.absolute_position())
            self.runtime_start = None

    def handle_comment(self, data: str) -> None:
        if self.active is not None:
            raise ValueError("sugarcube.export.unescaped_passage_markup")

    def handle_decl(self, decl: str) -> None:
        if self.active is not None:
            raise ValueError("sugarcube.export.unescaped_passage_markup")


def read_story(text: str) -> Story:
    """Return story metadata and original passage ranges, without executing the export."""
    parser = _ExportParser(text)
    parser.feed(text)
    parser.close()
    attrs = parser.attributes
    if attrs is None or parser.in_story or parser.active is not None or not parser.passages:
        raise ValueError("sugarcube.export.invalid_structure")
    if (
        attrs.get("creator") != "Twine"
        or not attrs.get("creator-version", "").startswith("2.")
        or attrs.get("format") != "SugarCube"
        or attrs.get("format-version") != FORMAT_VERSION
    ):
        raise ValueError("sugarcube.export.unsupported_format")
    if not attrs.get("ifid", "").strip():
        raise ValueError("sugarcube.export.missing_ifid")
    names = {p.attributes.get("name", "") for p in parser.passages}
    ids = {p.attributes.get("pid", "") for p in parser.passages}
    if (
        "" in names
        or "" in ids
        or attrs.get("startnode") not in ids
        or len(names) != len(parser.passages)
        or len(ids) != len(parser.passages)
    ):
        raise ValueError("sugarcube.export.invalid_passage_identity")
    return Story(attrs, tuple(parser.passages), tuple(parser.assets), tuple(parser.runtime_scripts))


_SPECIAL_PASSAGES = {
    "PassageDone",
    "PassageFooter",
    "PassageHeader",
    "PassageReady",
    "StoryBanner",
    "StoryCaption",
    "StoryDisplayTitle",
    "StoryInit",
    "StoryInterface",
    "StoryMenu",
    "StoryShare",
    "StorySubtitle",
    "StoryTitle",
}
_NON_PROSE_TAGS = {"init", "widget", "twine.audio", "twine.image", "twine.video", "twine.vtt"}
_ENTITY = re.compile(r"&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]+);")
_VARIABLE = re.compile(r"[$]|(?<![\w_])_[A-Za-z_]")
_TEMPLATE_START = re.compile(r"\?[A-Za-z]")
# SugarCube's identifiers use ASCII characters, so CJK prose can touch a
# placeholder. Do not backtrack into a name to accept part of a complex form.
_PROTECTED_LITERAL = (
    r"\{\{sc:[1-9][0-9]*:(?:open|close|entity:(?P<entity>[^{}\r\n])"
    r"|reference:(?P<reference>[$?][A-Za-z][A-Za-z0-9_-]*))\}\}"
)
_PROTECTED_TOKEN = re.compile(_PROTECTED_LITERAL)
_FORMAT_TOKEN_SUFFIXES = (":open}}", ":close}}")
_PROSE_QUOTE_CHARACTERS = {"'", '"'}
_SOURCE_PLACEHOLDER = re.compile(
    r"(?<![A-Za-z0-9_$?])\$[A-Za-z][A-Za-z0-9_]*+(?![$\[]|\.[A-Za-z_$])"
    r"|(?<!\?)\?[A-Za-z][A-Za-z0-9_-]*+(?!\[|\.[A-Za-z_])"
)
_PLACEHOLDER = re.compile(f"{_SOURCE_PLACEHOLDER.pattern}|{_PROTECTED_LITERAL}")
_INLINE_MARKUP = re.compile(r"''|//|__|@@|==|\^\^|~~|%%%|&(?:#|[A-Za-z])")
_PAIRED_FORMAT = re.compile(r"''|//|__|==|\^\^|~~")
_TERMINAL_PREFIX = re.compile(r"\\>[ \t]*")
_URL_SLASHES = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://|//(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b|//[^/\s]+/(?!/)")
_SYNTAX = re.compile(
    r"<<|<|\[\[|\[(?:[<>]?img)\[|/\*|/%|\"\"\"|\{\{\{|"
    r"(?m:^[ \t]*(?:[!#*|;:]|----|<<<|>))",
    re.IGNORECASE,
)
_DQ = r'"(?:\\[^\r\n]|[^"\\\r\n])*"'
_SQ = r"'(?:\\[^\r\n]|[^'\\\r\n])*'"
_MACRO = re.compile(
    rf"<<(?P<closing>/)?(?P<name>[a-zA-Z][\w-]*|[=-])"
    rf"(?P<args>(?:{_DQ}|{_SQ}|[^'\"<>\x60]|>(?!>)|<(?!<))*)>>"
)
_MACRO_ARGUMENT_BOUNDARY = re.compile(
    rf"{_DQ}|{_SQ}|(?P<ambiguous>/[/*]|\[(?:[<>]?img)?\[)", re.IGNORECASE,
)
_LINK_TARGET_REFERENCE = r"[$_][A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
_QUALITY_VARIABLE = re.compile(rf"(?<![A-Za-z0-9_$]){_LINK_TARGET_REFERENCE}", re.ASCII)
_LINK_MACRO_ARGS = re.compile(
    rf"\s*(?P<label>{_DQ}|{_SQ})(?:\s+(?P<target>{_DQ}|{_SQ}|{_LINK_TARGET_REFERENCE}))?\s*"
)
_ESCAPED_LABEL_QUOTE = re.compile(r"""\\(['"])""")
_QUOTED_ARGUMENT = re.compile(r"""(['"])([^'"\\\r\n]+)\1""")
_STATIC_SELECTOR = re.compile(r"#[A-Za-z_][\w-]*")
_STATIC_REPLACE_INCLUDE = re.compile(
    rf"\s*<<include[ \t]+{_QUOTED_ARGUMENT.pattern}[ \t]*>>\s*<</replace[ \t]*>>"
)
_REPLACE_SCAN_ERRORS = {"sugarcube.markup.unsupported_replace", "sugarcube.markup.replace_target_unresolved"}
_HTML_ID = re.compile(r"""(?i)\s+id\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))""")
_TAG = re.compile(rf"</?(?P<name>[a-zA-Z][\w-]*)(?:\s+(?:{_DQ}|{_SQ}|[^'\"<>])*?)?\s*/?>")
_WIKI_LINK_END = rf"(?:\]\[(?:{_DQ}|{_SQ}|[^'\"\[\]\r\n])*)?\]\]"
_WIKI_LINK = re.compile(rf"\[\[(?P<body>[^\[\]\r\n]+){_WIKI_LINK_END}")
_WIKI_CLOSE = re.compile(_WIKI_LINK_END)
_WIKI_LINE_END = re.compile(r"[\r\n]")
_LINK_SEPARATOR = re.compile(r"->|<-|\|")
_WIKI_TEMPLATE = r"\x60(?:\\[^\r\n]|[^\x60\\\r\n])*\x60"
_WIKI_BRACKET_TOKEN = re.compile(rf"{_DQ}|(?<!\w){_SQ}|{_WIKI_TEMPLATE}|[\[\]]")
_WIKI_QUOTED_LABEL = "sugarcube.markup.wiki_quoted_label"
_WIKI_PROSE = re.compile(r"""(?:[^\W_]|[ \t!?,.…"'‘’“”–—\u2600-\u27BF\uFE0F\U0001F300-\U0001FAFF-])+""")
_WIKI_CODE_PREFIX = re.compile(
    r"^(?:if|for|while|switch|new|return|function|class|delete|typeof|void|await|yield|"
    r"throw|let|const|var|import|export|else|do|try|catch|with|case)\b"
)
_WIKI_CODE_WORD = re.compile(
    r"\b(?:if|for|while|switch|new|return|function|class|typeof|void|delete|await|yield|in|instanceof|"
    r"and|or|not|to|is|isnot|eq|neq|lt|lte|gt|gte|def|ndef)\b"
)
_WIKI_OPERATOR_VALUE = re.compile(
    r"\b(?:to|is|isnot|eq|neq|lt|lte|gt|gte|and|or)\s+(?:[0-9]|(?:true|false|null|undefined)\b)"
)
_WIKI_EXPRESSION_OPERAND = (
    rf"(?:(?:not|def|ndef)[ \t]+|[-!][ \t]*)*(?:\w+(?:[ \t]*\.[ \t]*\w+)*|{_DQ}|{_SQ})"
)
_WIKI_EXPRESSION_OPERATOR = (
    r"(?:[ \t]*[-,][ \t]*|[ \t]+(?:and|or|to|is(?:[ \t]+not)?|isnot|eq|neq|lt|lte|gt|gte|in|instanceof)[ \t]+)"
)
_WIKI_AMBIGUOUS_EXPRESSION = re.compile(
    rf"{_WIKI_EXPRESSION_OPERAND}(?:{_WIKI_EXPRESSION_OPERATOR}{_WIKI_EXPRESSION_OPERAND})*"
)
WIKI_AMBIGUOUS_LABEL = "sugarcube.wiki_label.ambiguous_expression"
_WIKI_HONORIFIC = re.compile(r"\b(Mr|Mrs|Ms|Dr|Prof|St|Fr|Rev|Capt|Gen|Lt|Sgt)\.(?=[ \t]+[A-Z])")
_WIKI_PERIOD = re.compile(r"(?<!\.)\.(?!\.)")
_WIKI_NEXT_SENTENCE = re.compile(r"[ \t]+[A-Z][^\W_]*[ \t]+[^\W\d_]")
_WIKI_PAREN_NOTE = re.compile(r"([^()]+?)[ \t]+\(([^\W_]+(?:[ \t]+[^\W_]+)*)\)")
_WIKI_PROSE_WORD = r"(?:[^\W_]+(?:['’\-][^\W_]+)*|" + _DQ + ")"
_WIKI_MULTIWORD_PROSE = re.compile(rf"{_WIKI_PROSE_WORD}(?:[ \t]+{_WIKI_PROSE_WORD})+")
_WIKI_NUMERIC_DASH = re.compile(r"^(?:[^\W_]+-)+\d+$|\s-\s*\d|-\s+\d")
_PLAIN_TAGS = set(
    "a b blockquote br center div em h1 h2 h3 h4 h5 h6 hr i img li ol p s small span strong "
    "sub sup table tbody td th thead tr u ul".split()
)
_OPAQUE_TAGS = {"code", "nowiki", "pre", "script", "style", "textarea"}
_CONTAINERS = {"if", "link", "nobr", "replace", "switch"}
_IF_ARMS = {"elseif", "else"}
_SWITCH_ARMS = {"case", "default"}
_BRANCH_TAGS = _IF_ARMS | _SWITCH_ARMS
_SWITCH_BOUNDARY = re.compile(r"<<(?:/?switch|endswitch|case|default)(?![\w-])")
_SCRIPT_CONTAINERS = {"script", "widget"}
_REPLACE_NESTED_CONTAINERS = _CONTAINERS | _SCRIPT_CONTAINERS
_CONTROL = {"-", "=", "goto", "include", "print", "run", "set", "unset"}
_OUTPUT_MACROS = {"-", "=", "print"}


@dataclass(frozen=True)
class BranchArm:
    """One mutually exclusive arm of an if or switch macro at a source offset."""

    group: int
    arm: int
    kind: str
    condition: str
    earlier_conditions: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarkupEvent:
    offset: int
    kind: str
    argument: str
    branches: tuple[BranchArm, ...]
    action: int | None
    selector: str
    trigger: int | None


@dataclass(frozen=True)
class Region:
    start: int
    end: int
    kind: str
    text: str = ""
    quote: str = ""
    detail: str = ""
    branches: tuple[BranchArm, ...] = ()
    action: int | None = None
    selector: str = ""
    destination: str = ""
    trigger: int | None = None
    protected_raw: tuple[str, ...] = ()
    standalone_format: tuple[int, int] | None = None
    wiki_link_span: tuple[int, int] | None = None

    @property
    def translatable(self) -> bool:
        return self.kind in {"body", "wiki_label", "wiki_bare", "macro_label"}


@dataclass(frozen=True)
class PassageScan:
    regions: tuple[Region, ...]
    events: tuple[MarkupEvent, ...] = ()


@dataclass
class _Frame:
    name: str
    offset: int
    branch: BranchArm | None = None
    selector: str = ""
    switch_expression: str = ""


def _container_frame(match: re.Match[str]) -> _Frame:
    name, args = match["name"], match["args"].strip()
    if (name in {"if", "switch"} and not args) or (name == "nobr" and args):
        raise ValueError("sugarcube.markup.invalid_macro_args")
    branch = BranchArm(match.start(), 0, name, args) if name == "if" else None
    return _Frame(name, match.start(), branch, switch_expression=args if name == "switch" else "")


def _next_if_arm(previous: BranchArm | None, name: str, args: str) -> BranchArm:
    condition = args.strip()
    if previous is None or previous.kind == "else" or bool(condition) != (name == "elseif"):
        raise ValueError("sugarcube.markup.unbalanced_macro")
    return BranchArm(previous.group, previous.arm + 1, name, condition,
                     (*previous.earlier_conditions, previous.condition))


def _advance_branch(frame: _Frame, name: str, args: str) -> None:
    if frame.name == "if" and name in _IF_ARMS:
        frame.branch = _next_if_arm(frame.branch, name, args)
        return
    values = args.strip()
    previous = frame.branch
    if (frame.name != "switch" or name not in _SWITCH_ARMS
            or bool(values) != (name == "case") or (previous and previous.kind == "default")):
        raise ValueError("sugarcube.markup.unbalanced_macro")
    # A value list is the source's case arguments, not an if predicate.
    case = f"{name} {values}" if values else name
    frame.branch = BranchArm(
        frame.offset,
        previous.arm + 1 if previous else 0,
        name,
        f"switch ({frame.switch_expression}) {case}",
        (*previous.earlier_conditions, previous.condition) if previous else (),
    )


def _close_container(stack: list[_Frame], tag: re.Match[str]) -> None:
    if tag["args"].strip() or not stack or stack[-1].name != tag["name"]:
        raise ValueError("sugarcube.markup.unbalanced_macro")
    frame = stack.pop()
    if frame.name == "switch" and frame.branch is None:
        raise ValueError("sugarcube.markup.unbalanced_macro")


def _check_macro_tag_boundary(tag: re.Match[str]) -> None:
    # A comment or bracketed argument can legally contain >> in SugarCube.
    # The narrower tag lexer cannot certify where those arguments end.
    if any(token["ambiguous"] for token in _MACRO_ARGUMENT_BOUNDARY.finditer(tag["args"])):
        raise ValueError("sugarcube.markup.unsupported_syntax")


def placeholders(text: str) -> tuple[str, ...]:
    """Return supported literal placeholders, in source order."""
    return tuple(match[0] for match in _PLACEHOLDER.finditer(text))


def placeholder_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Return the character ranges of supported SugarCube placeholders."""
    return tuple(match.span() for match in _PLACEHOLDER.finditer(text))


def quality_placeholder_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Identify SugarCube code and placeholders that lexical checks should ignore."""
    return tuple(match.span() for pattern in (_PLACEHOLDER, _QUALITY_VARIABLE, _MACRO)
                 for match in pattern.finditer(text))


def _literal_issue(text: str) -> str:
    if _VARIABLE.search(text) or _TEMPLATE_START.search(text):
        return "dynamic"
    if any(c in "<>[]{}\\\x85\u2028\u2029" or ord(c) < 32 for c in text) or _INLINE_MARKUP.search(
        text
    ):
        return "unsupported"
    return ""


def _wiki_plain_prose(value: str) -> bool:
    leading = value.lstrip("\"'‘“")[:1]
    if (
        not leading.isalpha() or not _WIKI_PROSE.fullmatch(value)
        or _WIKI_CODE_PREFIX.match(value)
        or any(symbol in value for symbol in ("--", "??", "?."))
        or _WIKI_OPERATOR_VALUE.search(value) or _WIKI_NUMERIC_DASH.search(value)
        or '"' in re.sub(_DQ, "", value)
    ):
        return False
    text = _WIKI_HONORIFIC.sub(r"\1", value)
    for period in _WIKI_PERIOD.finditer(text):
        tail = text[period.end():]
        if tail.strip(" \t\"'’”!?") and (
            text[period.start() - 1].isspace() or not _WIKI_NEXT_SENTENCE.match(tail)
        ):
            return False
    return True


def _wiki_literal_prose(value: str) -> bool:
    """Require prose where an unquoted label could otherwise evaluate at runtime."""
    if note := _WIKI_PAREN_NOTE.fullmatch(value):
        label, explanation = note.groups()
        # Adjacent prose words leave no valid callee or argument expression.
        return _wiki_plain_prose(label) and (
            (len(explanation.split()) > 1 and not _WIKI_CODE_WORD.search(explanation))
            or (_WIKI_MULTIWORD_PROSE.fullmatch(label) is not None and not _WIKI_CODE_WORD.search(label))
        )
    # Any identifier can come from the browser or story script. Infix operators
    # can also join otherwise literal-looking names and quoted strings.
    return _wiki_plain_prose(value) and not _WIKI_AMBIGUOUS_EXPRESSION.fullmatch(value)


def safe_translation(
    text: str, kind: str, expected_placeholders: tuple[str, ...] = (),
    protected_raw: tuple[str, ...] = (),
    format_wrapper: tuple[str, ...] = (),
) -> bool:
    """Allow literal replacements only, with the delimiters of each context protected."""
    if not (
        bool(text)
        and text == text.strip()
        and any(c.isalpha() for c in text)
        and placeholders(text) == expected_placeholders
        and not _literal_issue(_PLACEHOLDER.sub(" ", text) if expected_placeholders else text)
        and not (kind.startswith("wiki_") and "|" in text)
    ):
        return False
    tokens = tuple(_PROTECTED_TOKEN.finditer(text))
    if tokens or format_wrapper:
        expected_references = []
        for placeholder in expected_placeholders:
            token = _PROTECTED_TOKEN.fullmatch(placeholder)
            if not token or token["reference"]:
                expected_references.append(token["reference"] if token else placeholder)
        # Restored delimiters can join a reference, notably `$name` followed by `__`.
        rendered = render_protected_body(text, protected_raw)
        expected_marks = [
            unescape(raw).strip() for token, raw in zip(tokens, protected_raw, strict=True)
            if token[0].endswith(_FORMAT_TOKEN_SUFFIXES)
        ]
        if format_wrapper:
            opening, closing = format_wrapper
            rendered = opening + rendered + closing
            expected_marks = [unescape(opening).strip(), *expected_marks, unescape(closing).strip()]
        decoded = unescape(rendered)
        if _SOURCE_PLACEHOLDER.findall(decoded) != expected_references:
            return False
        # The restored text must retain the same delimiters. In particular,
        # a protected slash can join new prose to form an extra emphasis pair.
        if expected_marks:
            return (
                _PAIRED_FORMAT.findall(decoded) == expected_marks
                and _MarkupScan(decoded, set()).formatted_body(0, decoded)
            )
        # A protected ampersand and translated prose can form an entity only
        # after their raw spans are joined.
        return not _literal_issue(_SOURCE_PLACEHOLDER.sub(" ", decoded))
    return True


def render_protected_body(text: str, protected_raw: tuple[str, ...]) -> str:
    """Escape model prose and restore only the canonical raw bytes behind each token."""
    pieces, cursor = [], 0
    for token, raw in zip(_PROTECTED_TOKEN.finditer(text), protected_raw, strict=True):
        pieces.extend((escape(text[cursor:token.start()], quote=False), raw))
        cursor = token.end()
    return "".join((*pieces, escape(text[cursor:], quote=False)))


def _decode_with_offsets(raw: str) -> tuple[str, list[int], list[int]]:
    ends, shifts = [], []
    shift = 0
    for match in _ENTITY.finditer(raw):
        entity = match[0]
        if not (entity.startswith("&#") or entity[1:] in html5):
            continue
        if len(unescape(entity)) != 1:
            raise ValueError("sugarcube.markup.unsupported_entity")
        shift += len(entity) - 1
        ends.append(match.end() - shift)
        shifts.append(shift)
    decoded = unescape(raw)
    if len(decoded) != len(raw) - shift:
        raise ValueError("sugarcube.markup.unsupported_entity")
    return decoded, ends, shifts


class _MarkupScan:
    def __init__(self, text: str, names: set[str], *, opaque_replace_includes: bool = False):
        self.text = text
        self.names = names
        self.opaque_replace_includes = opaque_replace_includes
        self.regions: list[Region] = []
        self.events: list[MarkupEvent] = []
        self.stack: list[_Frame] = []
        self.html_ids: set[str] = set()
        self.replacements: set[str] = set()
        self.protected_body: dict[int, tuple[tuple[int, int, str], ...]] = {}

    def context(self) -> tuple[tuple[BranchArm, ...], int | None, str, int | None]:
        branches = tuple(frame.branch for frame in self.stack if frame.branch is not None)
        actions = [frame.offset for frame in self.stack if frame.name == "link"]
        selector = next((frame.selector for frame in reversed(self.stack) if frame.selector), "")
        return branches, actions[0] if actions else None, selector, actions[-1] if actions else None

    def add(self, region: Region) -> None:
        branches, action, selector, trigger = self.context()
        self.regions.append(
            replace(
                region,
                branches=branches,
                action=action if action is not None else region.action,
                selector=selector,
                trigger=region.action if region.action is not None else trigger,
            )
        )

    def literal(
        self, start: int, end: int, kind: str, quote: str = "", destination: str = ""
    ) -> None:
        raw = self.text[start:end]
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip())
        value = raw[left:right]
        if kind == "macro_label":
            value = _ESCAPED_LABEL_QUOTE.sub(r"\1", value)
        # Action result prose may contain a statically delimited variable or
        # template field. Character properties, expressions and labels stay opaque.
        prose = _SOURCE_PLACEHOLDER.sub(" ", value) if kind == "body" else value
        issue = _literal_issue(prose)
        if issue and kind == "body" and self.formatted_body(start + left, value):
            return
        if issue or any(c.isalpha() for c in prose):
            self.add(
                Region(
                    start + left,
                    start + right,
                    issue or kind,
                    value,
                    quote,
                    destination=destination,
                )
            )

    def formatted_body(self, start: int, value: str) -> bool:
        """Recover one literal span without moving its slot or absorbing its wrappers."""
        if prefix := _TERMINAL_PREFIX.match(value):
            line_start = max(self.text.rfind("\n", 0, start), self.text.rfind("\r", 0, start)) + 1
            if self.text[line_start:start].strip():
                return False
            start += prefix.end()
            value = value[prefix.end():]
        marks = list(_PAIRED_FORMAT.finditer(value))
        if not marks and not prefix:
            return False
        protected = []
        standalone_format = None
        plain = value
        if marks:
            if len(marks) % 2 or _URL_SLASHES.search(value):
                return False
            parts = []
            cursor = 0
            # Each pair must close before another style opens.
            for opening, closing in zip(marks[::2], marks[1::2], strict=True):
                delimiter = opening[0][0]
                if opening[0] != closing[0] or any(
                    value[mark.start() - 1:mark.start()] == delimiter
                    or value[mark.end():mark.end() + 1] == delimiter
                    for mark in (opening, closing)
                ):
                    return False
                inner = value[opening.end():closing.start()]
                visible = inner.strip()
                if not any(character.isalpha() for character in _SOURCE_PLACEHOLDER.sub(" ", visible)):
                    return False
                parts.extend((value[cursor:opening.start()], visible))
                cursor = closing.end()
                inner_left = opening.end() + len(inner) - len(inner.lstrip())
                inner_right = opening.end() + len(inner.rstrip())
                protected.extend((
                    (start + opening.start(), start + inner_left, "open"),
                    (start + inner_right, start + closing.end(), "close"),
                ))
            parts.append(value[cursor:])
            plain = " ".join(parts).strip()
            if _SOURCE_PLACEHOLDER.findall(value) != _SOURCE_PLACEHOLDER.findall(plain):
                return False
            if len(marks) == 2 and marks[0].start() == 0 and marks[1].end() == len(value):
                standalone_format = (start, start + len(value))
                left, right = protected[0][1], protected[1][0]
                value = value[left - start:right - start]
                start = left
                protected.clear()
        prose = _SOURCE_PLACEHOLDER.sub(" ", plain)
        if _literal_issue(prose) or not any(character.isalpha() for character in prose):
            return False
        self.protected_body[start] = tuple(protected)
        self.add(Region(start, start + len(value), "body", value, standalone_format=standalone_format))
        return True

    def body(self, start: int, end: int) -> None:
        for line in re.finditer(r"[^\r\n]+", self.text[start:end]):
            self.literal(start + line.start(), start + line.end(), "body")

    def wiki(self, match: re.Match[str]) -> None:
        body = match["body"]
        separator = list(_LINK_SEPARATOR.finditer(body))
        if not separator:
            target = body.strip()
            label, stop = match.span("body")
            kind = "wiki_bare"
        elif len(separator) == 1:
            split = separator[0]
            origin = match.start("body")
            if split[0] == "<-":
                target, label, stop = (
                    body[: split.start()].strip(),
                    origin + split.end(),
                    match.end("body"),
                )
            else:
                target, label, stop = body[split.end() :].strip(), origin, origin + split.start()
            kind = "wiki_label"
        else:
            self.add(Region(*match.span(), "dynamic"))
            return
        if target not in self.names:
            self.add(Region(*match.span(), "dynamic"))
            return
        raw = self.text[label:stop]
        value = raw.strip()
        label += len(raw) - len(raw.lstrip())
        stop = label + len(value)
        detail = ""
        if kind == "wiki_label":
            if re.fullmatch(rf"{_DQ}|{_SQ}", value):
                detail = _WIKI_QUOTED_LABEL
                value = _ESCAPED_LABEL_QUOTE.sub(r"\1", value[1:-1])
            elif not _wiki_literal_prose(value):
                if (
                    _WIKI_AMBIGUOUS_EXPRESSION.fullmatch(value)
                    and _wiki_plain_prose(value)
                    and not _literal_issue(value)
                    and not _literal_issue(target)
                ):
                    self.add(Region(
                        label, stop, "dynamic", value, detail=WIKI_AMBIGUOUS_LABEL,
                        action=match.start(), destination=target, wiki_link_span=match.span(),
                    ))
                else:
                    self.add(Region(*match.span(), "dynamic"))
                return
        issue = _literal_issue(value)
        if issue or any(c.isalpha() for c in value):
            self.add(
                Region(label, stop, issue or kind, value, action=match.start(), destination=target, detail=detail)
            )

    def indexed_wiki(self, start: int) -> int:
        """Keep bracketed index expressions opaque without skipping the surrounding passage."""
        if self.text.startswith("[[[", start):
            raise ValueError("sugarcube.markup.unsupported_syntax")
        line_end = _WIKI_LINE_END.search(self.text, start + 2)
        stop = line_end.start() if line_end else len(self.text)
        depth = 0
        indexed = False
        for token in _WIKI_BRACKET_TOKEN.finditer(self.text, start + 2, stop):
            if token[0] == "[":
                depth += 1
                indexed = True
            elif token[0] == "]":
                if depth:
                    depth -= 1
                else:
                    if indexed and (closing := _WIKI_CLOSE.match(self.text, token.start(), stop)):
                        self.add(Region(start, closing.end(), "dynamic"))
                        return closing.end()
                    break
        raise ValueError("sugarcube.markup.unsupported_syntax")

    def macro(self, match: re.Match[str]) -> int:
        name, args = match["name"], match["args"]
        if name == "switch" or any(frame.name == "switch" for frame in self.stack):
            _check_macro_tag_boundary(match)
        if match["closing"]:
            _close_container(self.stack, match)
        elif name in _BRANCH_TAGS:
            if not self.stack:
                raise ValueError("sugarcube.markup.unbalanced_macro")
            _advance_branch(self.stack[-1], name, args)
        elif name in _CONTAINERS:
            frame = _container_frame(match)
            if name == "replace":
                context = self.context()
                if context[1] is None:
                    return self.isolate_replace(match, frame)
                argument = args.strip()
                quoted = _QUOTED_ARGUMENT.fullmatch(argument)
                selector = quoted[2] if quoted else argument
                if not _STATIC_SELECTOR.fullmatch(selector):
                    raise ValueError("sugarcube.markup.unsupported_replace")
                if self.opaque_replace_includes and (payload := _STATIC_REPLACE_INCLUDE.match(self.text, match.end())):
                    if payload[2] in self.names:
                        # Keep both the external selector and the include bytes outside the translation spans.
                        self.add(Region(match.start(), payload.end(), "unsupported",
                                        detail="sugarcube.markup.opaque_replace_include"))
                        self.events.append(MarkupEvent(match.start(), "opaque", "", *context))
                        return payload.end()
                if not quoted:
                    raise ValueError("sugarcube.markup.unsupported_replace")
                frame.selector = selector
                self.replacements.add(selector[1:])
            self.stack.append(frame)
            if name == "link":
                self.link_label(match, args)
            elif name == "switch":
                return self.switch_prelude(match.end())
        elif name in _SCRIPT_CONTAINERS:
            self.events.append(MarkupEvent(match.start(), "opaque", "", *self.context()))
            end = self.opaque(match.end(), f"<</{name}>>", match.start())
            self.check_skipped_switch_tags(match.end(), end)
            return end
        elif name in _OUTPUT_MACROS:
            self.add(Region(*match.span(), "dynamic"))
            self.events.append(MarkupEvent(match.start(), "opaque", "", *self.context()))
        elif name not in _CONTROL:
            raise ValueError("sugarcube.markup.unsupported_macro")
        else:
            self.events.append(MarkupEvent(match.start(), name, args.strip(), *self.context()))
        return match.end()

    def switch_prelude(self, start: int) -> int:
        """Preserve the unevaluated prefix up to the first direct case or default."""
        stop = self.text.find("<<", start)
        if stop < 0 or not (first := _MACRO.match(self.text, stop)) or (
            first["closing"] or first["name"] not in _SWITCH_ARMS
        ):
            raise ValueError("sugarcube.markup.unbalanced_macro")
        if self.text[start:stop].strip():
            self.add(Region(start, stop, "excluded", detail="sugarcube.markup.switch_prelude"))
        return stop

    def check_skipped_switch_tags(self, start: int, end: int) -> None:
        # The runtime looks for arm tags even in raw markup that the text
        # scanner would ordinarily skip, such as an HTML comment.
        if _SWITCH_BOUNDARY.search(self.text, start, end) and any(frame.name == "switch" for frame in self.stack):
            raise ValueError("sugarcube.markup.unsupported_syntax")

    def isolate_replace(self, opening: re.Match[str], frame: _Frame) -> int:
        """Consume a noninteractive replace span without extracting or resolving its payload."""
        if not opening["args"].strip():
            raise ValueError("sugarcube.markup.invalid_macro_args")
        _check_macro_tag_boundary(opening)
        stack = [frame]
        cursor = opening.end()
        # SugarCube searches macro tags inside container bodies, including
        # those inside raw HTML. A valid tag consumes its whole argument list.
        while (start := self.text.find("<<", cursor)) >= 0:
            tag = _MACRO.match(self.text, start)
            if not tag:
                raise ValueError("sugarcube.markup.unsupported_syntax")
            _check_macro_tag_boundary(tag)
            cursor = tag.end()
            name, args = tag["name"], tag["args"]
            if tag["closing"]:
                _close_container(stack, tag)
                if not stack:
                    self.add(Region(opening.start(), cursor, "unsupported",
                                    detail="sugarcube.markup.opaque_replace"))
                    self.events.append(MarkupEvent(opening.start(), "opaque", "", *self.context()))
                    return cursor
            elif name in _REPLACE_NESTED_CONTAINERS:
                stack.append(_container_frame(tag))
            elif name in _BRANCH_TAGS:
                _advance_branch(stack[-1], name, args)
            elif name.startswith("end") and name[3:] in _REPLACE_NESTED_CONTAINERS:
                # The runtime also recognizes legacy end tags. Do not look
                # past one for a slash closer and accidentally extend the span.
                raise ValueError("sugarcube.markup.unbalanced_macro")
        raise ValueError("sugarcube.markup.unbalanced_macro")

    def link_label(self, match: re.Match[str], args: str) -> None:
        if not (label_args := _LINK_MACRO_ARGS.fullmatch(args)):
            self.add(Region(*match.span(), "dynamic"))
            return
        destination = ""
        target = label_args["target"]
        if target and target[0] in "\"'":
            destination = _ESCAPED_LABEL_QUOTE.sub(r"\1", target[1:-1])
            if destination not in self.names:
                self.add(Region(*match.span(), "dynamic"))
                return
        start, end = label_args.span("label")
        offset = match.start("args")
        self.literal(offset + start + 1, offset + end - 1, "macro_label", label_args["label"][0], destination)

    def opaque(self, start: int, closing: str, origin: int, *, report: bool = True) -> int:
        end = self.text.find(closing, start)
        if end < 0:
            raise ValueError("sugarcube.markup.unclosed_region")
        end += len(closing)
        if report:
            self.add(Region(origin, end, "unsupported"))
        return end

    def scan(self) -> None:
        cursor = 0
        while (marker := _SYNTAX.search(self.text, cursor)) is not None:
            start = marker.start()
            self.body(cursor, start)
            if self.text.startswith("<!--", start):
                cursor = self.opaque(start + 4, "-->", start, report=False)
            elif self.text.startswith("<<", start) and (match := _MACRO.match(self.text, start)):
                cursor = self.macro(match)
                continue
            elif self.text.startswith("[[", start):
                if match := _WIKI_LINK.match(self.text, start):
                    self.wiki(match)
                    cursor = match.end()
                else:
                    cursor = self.indexed_wiki(start)
            elif (tag := _TAG.match(self.text, start)) and tag["name"].lower() in _PLAIN_TAGS:
                if attr := _HTML_ID.search(tag[0]):
                    self.html_ids.add(next(value for value in attr.groups() if value is not None))
                if tag["name"].lower() == "img" or re.search(
                    r"\b(?:alt|title|aria-label)\s*=", tag[0], re.I
                ):
                    self.add(
                        Region(start, tag.end(), "asset", detail="sugarcube.markup.html_asset")
                    )
                cursor = tag.end()
            elif tag and tag["name"] in _OPAQUE_TAGS and not self.text.startswith("</", start):
                if tag["name"] == "script":
                    self.events.append(MarkupEvent(start, "opaque", "", *self.context()))
                cursor = self.opaque(tag.end(), f"</{tag['name']}>", start)
            else:
                raise ValueError("sugarcube.markup.unsupported_syntax")
            self.check_skipped_switch_tags(start, cursor)
        self.body(cursor, len(self.text))
        if self.stack:
            raise ValueError("sugarcube.markup.unbalanced_macro")
        if self.replacements - self.html_ids:
            raise ValueError("sugarcube.markup.replace_target_unresolved")


def scan_passage(
    passage: Passage, names: set[str], *,
    confirmed_wiki_labels: frozenset[tuple[int, int]] = frozenset(),
) -> PassageScan:
    """Index original spans and promote eligible labels at verified absolute offsets."""
    raw = passage.raw
    tags = set(passage.attributes.get("tags", "").lower().split())
    if tags & _NON_PROSE_TAGS or passage.attributes["name"] in _SPECIAL_PASSAGES:
        return PassageScan((Region(0, len(raw), "excluded"),))
    try:
        text, ends, shifts = _decode_with_offsets(raw)
        scan = _MarkupScan(text, names)
        try:
            scan.scan()
        except ValueError as exc:
            if str(exc) not in _REPLACE_SCAN_ERRORS:
                raise
            # Preserve the original action and reference model for supported passages.
            scan = _MarkupScan(text, names, opaque_replace_includes=True)
            scan.scan()
    except ValueError as exc:
        return PassageScan((Region(0, len(raw), "unsupported", detail=str(exc)),))

    def position(offset: int) -> int:
        index = bisect_right(ends, offset)
        return offset + (shifts[index - 1] if index else 0)

    def position_span(span: tuple[int, int] | None) -> tuple[int, int] | None:
        return (position(span[0]), position(span[1])) if span is not None else None

    def branch_offsets(branches: tuple[BranchArm, ...]) -> tuple[BranchArm, ...]:
        return tuple(replace(arm, group=position(arm.group)) for arm in branches)

    def protected_body_text(region: Region) -> tuple[str, tuple[str, ...]]:
        if region.start not in scan.protected_body or region.kind != "body":
            return region.text, ()
        markers = scan.protected_body[region.start]
        entity_ends = ends[bisect_right(ends, region.start):bisect_right(ends, region.end)]
        protected = list(markers)
        cursor = region.start
        for start, end, _ in (*markers, (region.end, region.end, "")):
            for source_reference in _SOURCE_PLACEHOLDER.finditer(text[cursor:start]):
                left, right = (cursor + offset for offset in source_reference.span())
                if bisect_right(entity_ends, left) < bisect_right(entity_ends, right):
                    protected.append((left, right, f"reference:{source_reference[0]}"))
            cursor = end
        intervals = sorted((*protected, *(
            (end - 1, end, f"entity:{text[end - 1]}")
            for end in entity_ends
            if text[end - 1] not in _PROSE_QUOTE_CHARACTERS
            and not any(start < end <= stop for start, stop, _ in protected)
        )))
        pieces, protected, cursor = [], [], region.start
        for index, (start, end, role) in enumerate(intervals, 1):
            pieces.extend((text[cursor:start], "{{sc:" + str(index) + ":" + role + "}}"))
            protected.append(raw[position(start):position(end)])
            cursor = end
        return "".join((*pieces, text[cursor:region.end])), tuple(protected)

    return PassageScan(
        tuple(
            replace(
                region,
                kind="wiki_label" if region.wiki_link_span and (
                    passage.offset + position(region.start), passage.offset + position(region.end),
                ) in confirmed_wiki_labels else region.kind,
                start=position(region.start),
                end=position(region.end),
                action=position(region.action) if region.action is not None else None,
                trigger=position(region.trigger) if region.trigger is not None else None,
                branches=branch_offsets(region.branches),
                text=protected_text,
                protected_raw=protected_raw,
                standalone_format=position_span(region.standalone_format),
                wiki_link_span=position_span(region.wiki_link_span),
            )
            for region in scan.regions
            for protected_text, protected_raw in (protected_body_text(region),)
        ),
        tuple(
            replace(
                event,
                offset=position(event.offset),
                action=position(event.action) if event.action is not None else None,
                trigger=position(event.trigger) if event.trigger is not None else None,
                branches=branch_offsets(event.branches),
            )
            for event in scan.events
        ),
    )


def passage_regions(passage: Passage, names: set[str]) -> tuple[Region, ...]:
    """Find source substrings with safe literal spans, reporting unsupported material separately."""
    return scan_passage(passage, names).regions


def passage_html_for_resource_scan(passage: Passage) -> str:
    """Expose static HTML while excluding resource-like text in macro arguments."""
    return _MACRO.sub(" ", unescape(passage.raw))


def structure_signature(
    passage: Passage, names: set[str], *, changed_wiki_labels: frozenset[tuple[int, int]] = frozenset(),
    confirmed_wiki_labels: frozenset[tuple[int, int]] = frozenset(),
) -> str:
    """Mask prose and mask quoted or confirmed Wiki labels only at modified spans."""
    pieces = []
    cursor = 0
    for region in scan_passage(passage, names, confirmed_wiki_labels=confirmed_wiki_labels).regions:
        if not region.translatable:
            continue
        if region.detail in {_WIKI_QUOTED_LABEL, WIKI_AMBIGUOUS_LABEL}:
            span = (passage.offset + region.start, passage.offset + region.end)
            if span not in changed_wiki_labels:
                continue
        start, end = region.standalone_format or (region.start, region.end)
        # Compare the same raw delimiters when they enclose part or all of the prose.
        # Rendering already preserves source entity bytes and padding. New prose
        # entities and spaces do not change which formatting delimiters are present.
        format_markers = (
            raw.strip() for token, raw in zip(_PROTECTED_TOKEN.finditer(region.text), region.protected_raw, strict=True)
            if token[0].endswith(_FORMAT_TOKEN_SUFFIXES)
        )
        pieces.extend((
            passage.raw[cursor:start], "\0", passage.raw[start:region.start].rstrip(),
            *format_markers, passage.raw[region.end:end].lstrip(),
        ))
        if region.kind == "wiki_bare":
            pieces.extend(("|", passage.raw[region.start : region.end]))
        cursor = end
    pieces.append(passage.raw[cursor:])
    return "".join(pieces)
