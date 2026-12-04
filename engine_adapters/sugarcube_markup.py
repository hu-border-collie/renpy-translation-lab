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

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.active is not None or tag in {"tw-storydata", "tw-passagedata"}:
            raise ValueError("sugarcube.export.invalid_structure")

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
    return Story(attrs, tuple(parser.passages), tuple(parser.assets))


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
_LINK_TARGET_REFERENCE = r"[$_][A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
_LINK_MACRO_ARGS = re.compile(
    rf"\s*(?P<label>{_DQ}|{_SQ})(?:\s+(?P<target>{_DQ}|{_SQ}|{_LINK_TARGET_REFERENCE}))?\s*"
)
_ESCAPED_LABEL_QUOTE = re.compile(r"""\\(['"])""")
_QUOTED_ARGUMENT = re.compile(r"""(['"])([^'"\\\r\n]+)\1""")
_STATIC_SELECTOR = re.compile(r"#[A-Za-z_][\w-]*")
_HTML_ID = re.compile(r"""(?i)\s+id\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))""")
_TAG = re.compile(rf"</?(?P<name>[a-zA-Z][\w-]*)(?:\s+(?:{_DQ}|{_SQ}|[^'\"<>])*?)?\s*/?>")
_WIKI_LINK_END = rf"(?:\]\[(?:{_DQ}|{_SQ}|[^'\"\[\]\r\n])*)?\]\]"
_WIKI_LINK = re.compile(rf"\[\[(?P<body>[^\[\]\r\n]+){_WIKI_LINK_END}")
_WIKI_CLOSE = re.compile(_WIKI_LINK_END)
_WIKI_LINE_END = re.compile(r"[\r\n]")
_LINK_SEPARATOR = re.compile(r"->|<-|\|")
_WIKI_TEMPLATE = r"\x60(?:\\[^\r\n]|[^\x60\\\r\n])*\x60"
_WIKI_GROUP_TOKEN = re.compile(rf"{_DQ}|(?<!\w){_SQ}|{_WIKI_TEMPLATE}|[()\[\]{{}}]")
_WIKI_GROUP_END = {"(": ")", "[": "]", "{": "}"}
_WIKI_IDENTIFIER = r"(?!\d)[\w$]+"
_WIKI_PRIMARY = rf"(?:{_WIKI_IDENTIFIER}|\d+(?:\.\d+)?|\x00|\(\)|\[\]|\{{\}})"
_WIKI_SUFFIX = rf"(?:(?:\?\.|\.)\s*{_WIKI_IDENTIFIER}|(?:\?\.\s*)?(?:\(\)|\[\]))"
_WIKI_OPERAND = rf"{_WIKI_PRIMARY}(?:\s*{_WIKI_SUFFIX})*"
_WIKI_CHAIN = re.compile(rf"(?:new\s+)?{_WIKI_PRIMARY}(?:\s*{_WIKI_SUFFIX})+")
_WIKI_SCRIPT_SYNTAX = re.compile(
    r"""["+=*/:;&<>\x60]|[A-Za-z_$]\w*\.[A-Za-z_$]"""
    r"""|\?\?|(?:^|\w)\(|(?:^|[ \t(])[!?]"""
)
_WIKI_SPACED_CALL = re.compile(rf"{_WIKI_IDENTIFIER}\s+\(\)")
_WIKI_PROSE_DOT = re.compile(r"[A-Za-z]+(?:\. +[A-Z][A-Za-z]*)+")
_WIKI_TITLE_DASH = re.compile(r"[A-Z][a-z]+\s+-\s+[A-Z][a-z]+")
_WIKI_WORD_OPERATOR = r"to|eq|neq|is|isnot|gt|gte|lt|lte|and|or|in|instanceof"
_WIKI_UNARY_WORD = r"not|def|ndef|new|typeof|void|delete|await|yield"
_WIKI_UNARY_EXPRESSION = re.compile(rf"(?:(?:{_WIKI_UNARY_WORD})\s+|[-~]\s*)+{_WIKI_OPERAND}")
_WIKI_POSTFIX_UPDATE = re.compile(rf"{_WIKI_OPERAND}\s*--")
_WIKI_SYMBOL_EXPRESSION = re.compile(rf"{_WIKI_OPERAND}(?:(?:\s+-\s*|-\s+|\s*[%^]\s*){_WIKI_OPERAND})+")
_WIKI_WORD_EXPRESSION = re.compile(rf"{_WIKI_OPERAND}(?:\s+(?:{_WIKI_WORD_OPERATOR})\s+{_WIKI_OPERAND})+")
_WIKI_CODE_OPERAND = re.compile(
    r"[$_0-9.()\[\]{}\x00]|\b(?:eq|neq|isnot|gt|gte|lt|lte|instanceof|true|false|null|undefined|NaN|Infinity)\b"
)
_WIKI_PROSE_NOTE = re.compile(r"(?:[A-Za-z]+|[0-9]+(?:\.[0-9]+)?)(?:\s+[A-Za-z]+)+")
_WIKI_EXPRESSION_WORD = re.compile(rf"\b(?:{_WIKI_WORD_OPERATOR}|{_WIKI_UNARY_WORD})\b")
_WIKI_PARENTHETICAL = re.compile(r"\([^()]*\)")
_PLAIN_TAGS = set(
    "a b blockquote br center div em h1 h2 h3 h4 h5 h6 hr i img li ol p s small span strong "
    "sub sup table tbody td th thead tr u ul".split()
)
_OPAQUE_TAGS = {"code", "nowiki", "pre", "script", "style", "textarea"}
_CONTAINERS = {"if", "link", "nobr", "replace"}
_CONTROL = {"-", "=", "goto", "include", "print", "run", "set", "unset"}
_OUTPUT_MACROS = {"-", "=", "print"}


@dataclass(frozen=True)
class BranchArm:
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


def placeholders(text: str) -> tuple[str, ...]:
    """Return supported literal placeholders, in source order."""
    return tuple(match[0] for match in _PLACEHOLDER.finditer(text))


def placeholder_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Return the character ranges of supported SugarCube placeholders."""
    return tuple(match.span() for match in _PLACEHOLDER.finditer(text))


def _literal_issue(text: str) -> str:
    if _VARIABLE.search(text) or _TEMPLATE_START.search(text):
        return "dynamic"
    if any(c in "<>[]{}\\\x85\u2028\u2029" or ord(c) < 32 for c in text) or _INLINE_MARKUP.search(
        text
    ):
        return "unsupported"
    return ""


def _wiki_call_has_prose(arguments: str) -> bool:
    # Mask quoted arguments before splitting so commas in strings do not
    # turn their contents into apparent prose. A note such as `50 credits`
    # has adjacent words with no operator and cannot be a call argument.
    arguments = re.sub(rf"{_DQ}|(?<!\w){_SQ}|{_WIKI_TEMPLATE}", " ", arguments)
    return any(
        _WIKI_PROSE_NOTE.fullmatch(part.strip()) and not _WIKI_EXPRESSION_WORD.search(part)
        for part in arguments.split(",")
    )


def _wiki_expression_shape(label: str) -> str | None:
    """Keep expression delimiters while collapsing balanced arguments and quoted strings."""
    stack, parts, cursor = [], [], 0
    for token in _WIKI_GROUP_TOKEN.finditer(label):
        value = token[0]
        if not stack:
            parts.append(label[cursor:token.start()])
        if value in _WIKI_GROUP_END:
            if not stack:
                parts.append(value)
            stack.append(_WIKI_GROUP_END[value])
        elif value in (")", "]", "}"):
            if not stack or stack.pop() != value:
                return None
            if not stack:
                parts.append(value)
        elif not stack:
            parts.append("\0")
        cursor = token.end()
    if stack:
        return None
    return "".join((*parts, label[cursor:]))


def _wiki_label_is_expression(label: str) -> bool:
    unquoted = re.sub(_DQ, " ", label)
    if _WIKI_SCRIPT_SYNTAX.search(unquoted):
        return True
    shape = _wiki_expression_shape(label)
    if shape is None:
        return True
    if _WIKI_SPACED_CALL.fullmatch(shape):
        return not _wiki_call_has_prose(label[label.index("(") + 1 : -1])
    if _WIKI_CHAIN.fullmatch(shape) and not _WIKI_PROSE_DOT.fullmatch(label):
        return True
    return bool(
        _WIKI_UNARY_EXPRESSION.fullmatch(shape)
        or _WIKI_POSTFIX_UPDATE.fullmatch(shape)
        or (_WIKI_SYMBOL_EXPRESSION.fullmatch(shape) and not _WIKI_TITLE_DASH.fullmatch(label))
        # English labels like "Stop and listen" use operator words as prose.
        or (_WIKI_WORD_EXPRESSION.fullmatch(shape) and _WIKI_CODE_OPERAND.search(shape))
        or shape in {"true", "false", "null", "undefined", "NaN", "Infinity"}
        or re.search(r"[()]", _WIKI_PARENTHETICAL.sub("", unquoted))
    )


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
        if format_wrapper:
            opening, closing = format_wrapper
            rendered = opening + rendered + closing
        decoded = unescape(rendered)
        if _SOURCE_PLACEHOLDER.findall(decoded) != expected_references:
            return False
    pair = [token for token in tokens if token[0].endswith(_FORMAT_TOKEN_SUFFIXES)]
    if not pair:
        return True
    if len(pair) != 2:
        return False
    inner = _PROTECTED_TOKEN.sub(lambda token: token["entity"] or " ", text[pair[0].end():pair[1].start()])
    return any(character.isalpha() for character in _PLACEHOLDER.sub(" ", inner))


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
    def __init__(self, text: str, names: set[str]):
        self.text = text
        self.names = names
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
        protected = ()
        standalone_format = None
        plain = value
        if marks:
            if len(marks) != 2 or marks[0][0] != marks[1][0] or _URL_SLASHES.search(value):
                return False
            opening, closing = marks
            delimiter = opening[0][0]
            if any(value[mark.start() - 1:mark.start()] == delimiter
                   or value[mark.end():mark.end() + 1] == delimiter for mark in marks):
                return False
            inner = value[opening.end():closing.start()]
            visible = inner.strip()
            if not any(character.isalpha() for character in _SOURCE_PLACEHOLDER.sub(" ", visible)):
                return False
            plain = " ".join((value[:opening.start()], visible, value[closing.end():])).strip()
            if _SOURCE_PLACEHOLDER.findall(value) != _SOURCE_PLACEHOLDER.findall(plain):
                return False
            inner_left = opening.end() + len(inner) - len(inner.lstrip())
            inner_right = opening.end() + len(inner.rstrip())
            if opening.start() == 0 and closing.end() == len(value):
                standalone_format = (start, start + len(value))
                start += inner_left
                value = visible
            else:
                protected = (
                    (start + opening.start(), start + inner_left, "open"),
                    (start + inner_right, start + closing.end(), "close"),
                )
        prose = _SOURCE_PLACEHOLDER.sub(" ", plain)
        if _literal_issue(prose) or not any(character.isalpha() for character in prose):
            return False
        self.protected_body[start] = protected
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
        if kind == "wiki_label":
            if re.fullmatch(rf"{_DQ}|{_SQ}", value):
                value = _ESCAPED_LABEL_QUOTE.sub(r"\1", value[1:-1])
            elif _wiki_label_is_expression(value):
                self.add(Region(*match.span(), "dynamic"))
                return
        issue = _literal_issue(value)
        if issue or any(c.isalpha() for c in value):
            self.add(
                Region(label, stop, issue or kind, value, action=match.start(), destination=target)
            )

    def indexed_wiki(self, start: int) -> int:
        """Keep bracketed index expressions opaque without skipping the surrounding passage."""
        if self.text.startswith("[[[", start):
            raise ValueError("sugarcube.markup.unsupported_syntax")
        line_end = _WIKI_LINE_END.search(self.text, start + 2)
        stop = line_end.start() if line_end else len(self.text)
        depth = 0
        indexed = False
        for token in _WIKI_GROUP_TOKEN.finditer(self.text, start + 2, stop):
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
        if match["closing"]:
            if args.strip() or not self.stack or self.stack.pop().name != name:
                raise ValueError("sugarcube.markup.unbalanced_macro")
        elif name in {"elseif", "else"}:
            previous = self.stack[-1].branch if self.stack else None
            if (
                previous is None
                or previous.kind == "else"
                or bool(args.strip()) != (name == "elseif")
            ):
                raise ValueError("sugarcube.markup.unbalanced_macro")
            self.stack[-1].branch = BranchArm(
                previous.group,
                previous.arm + 1,
                name,
                args.strip(),
                (*previous.earlier_conditions, previous.condition),
            )
        elif name in _CONTAINERS:
            if name == "if" and not args.strip() or name == "nobr" and args.strip():
                raise ValueError("sugarcube.markup.invalid_macro_args")
            frame = _Frame(name, match.start())
            if name == "if":
                frame.branch = BranchArm(match.start(), 0, name, args.strip())
            if name == "replace":
                arg = _QUOTED_ARGUMENT.fullmatch(args.strip())
                if not arg or not _STATIC_SELECTOR.fullmatch(arg[2]) or self.context()[1] is None:
                    raise ValueError("sugarcube.markup.unsupported_replace")
                frame.selector = arg[2]
                self.replacements.add(arg[2][1:])
            self.stack.append(frame)
            if name == "link":
                self.link_label(match, args)
        elif name in {"script", "widget"}:
            self.events.append(MarkupEvent(match.start(), "opaque", "", *self.context()))
            return self.opaque(match.end(), f"<</{name}>>", match.start())
        elif name in _OUTPUT_MACROS:
            self.add(Region(*match.span(), "dynamic"))
            self.events.append(MarkupEvent(match.start(), "opaque", "", *self.context()))
        elif name not in _CONTROL:
            raise ValueError("sugarcube.markup.unsupported_macro")
        else:
            self.events.append(MarkupEvent(match.start(), name, args.strip(), *self.context()))
        return match.end()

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
        self.body(cursor, len(self.text))
        if self.stack:
            raise ValueError("sugarcube.markup.unbalanced_macro")
        if self.replacements - self.html_ids:
            raise ValueError("sugarcube.markup.replace_target_unresolved")


def scan_passage(passage: Passage, names: set[str]) -> PassageScan:
    """Index safe spans and static structure with offsets in the original passage."""
    raw = passage.raw
    tags = set(passage.attributes.get("tags", "").lower().split())
    if tags & _NON_PROSE_TAGS or passage.attributes["name"] in _SPECIAL_PASSAGES:
        return PassageScan((Region(0, len(raw), "excluded"),))
    try:
        text, ends, shifts = _decode_with_offsets(raw)
        scan = _MarkupScan(text, names)
        scan.scan()
    except ValueError as exc:
        return PassageScan((Region(0, len(raw), "unsupported", detail=str(exc)),))

    def position(offset: int) -> int:
        index = bisect_right(ends, offset)
        return offset + (shifts[index - 1] if index else 0)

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
            if not any(start < end <= stop for start, stop, _ in protected)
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
                start=position(region.start),
                end=position(region.end),
                action=position(region.action) if region.action is not None else None,
                trigger=position(region.trigger) if region.trigger is not None else None,
                branches=branch_offsets(region.branches),
                text=protected_text,
                protected_raw=protected_raw,
                standalone_format=tuple(map(position, region.standalone_format)) if region.standalone_format else None,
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


def structure_signature(passage: Passage, names: set[str]) -> str:
    """Mask text but retain all structure, including the target of an implicit wiki link."""
    pieces = []
    cursor = 0
    for region in passage_regions(passage, names):
        if not region.translatable:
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
