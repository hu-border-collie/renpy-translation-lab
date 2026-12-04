"""Parse Wiki label expressions without evaluating story code."""

from __future__ import annotations

import re
from dataclasses import dataclass


_WORD_BINARY = {
    "or": "||", "and": "&&", "eq": "==", "neq": "!=", "is": "===", "isnot": "!==",
    "lt": "<", "lte": "<=", "gt": ">", "gte": ">=",
}
_BINARY_LEVELS = (
    ("||", "??"), ("&&",), ("|",), ("^",), ("&",), ("==", "!=", "===", "!=="),
    ("<", "<=", ">", ">=", "in", "instanceof"), ("<<", ">>", ">>>"),
    ("+", "-"), ("*", "/", "%"), ("**",),
)
_PRECEDENCE = {op: level for level, group in enumerate(_BINARY_LEVELS, 1) for op in group}
_ASSIGNMENT = set("= += -= *= /= %= **= <<= >>= >>>= &= ^= |= &&= ||= ??=".split())
_PREFIX = set("! ~ + - typeof void delete await".split())
_TWINE_PREFIX = {"not", "def", "ndef"}
# Bare words alone cannot distinguish English prose from Twine's word operators.
_TWINE_CONTEXT = re.compile(r"""[$"'`()\[\]{}=+*%!&|^~<>0-9]|(?<!\w)_\w|\b(?:true|false|null|undefined|NaN|Infinity)\b""")
_UPDATE = {"++", "--"}
_CONSTANTS = {"null", "true", "false", "undefined", "NaN", "Infinity", "this"}
_RESERVED = set(
    "break case catch class const continue debugger default do else enum export extends finally for "
    "function if import let return super switch throw try var while with yield".split()
)
_BACKTICK = "\x60"
_OPERATORS = set("... ( ) [ ] { } . , : ? ! ~ ; \x60 =>".split()) | _UPDATE | _ASSIGNMENT | _PRECEDENCE.keys()
_SYMBOLS = "|".join(
    re.escape(op) for op in sorted(_OPERATORS - {"in", "instanceof"}, key=lambda op: (-len(op), op))
)
_DIGITS = r"[0-9](?:_?[0-9])*"
_DECIMAL = rf"(?:{_DIGITS}(?:\.(?:{_DIGITS})?)?|\.{_DIGITS})(?:[eE][+-]?{_DIGITS})?"
_TOKEN = re.compile(
    rf"(?P<number>0(?:[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*|[bB][01](?:_?[01])*|[oO][0-7](?:_?[0-7])*)n?"
    rf"|(?:0|[1-9](?:_?[0-9])*)n|{_DECIMAL})"
    r"""|(?P<string>"(?:\\[^\r\n]|[^"\\\r\n])*"|'(?:\\[^\r\n]|[^'\\\r\n])*')"""
    r"|(?P<name>(?:[^\W\d]|[$])[\w$\u200c\u200d]*)"
    rf"|(?P<symbol>\?\.(?![0-9])|{_SYMBOLS})"
)
_TRIVIA = re.compile(r"(?:\s+|//[^\r\n]*|/\*[\s\S]*?\*/)*")
_REGEXP = re.compile(r"/(?:\\[^\r\n]|\[(?:\\[^\r\n]|[^\]\\\r\n])*\]|[^/\\[\r\n])+/([A-Za-z]*)")
_TEMPLATE_MARKER = re.compile(r"\\[\s\S]|\$\{|\x60")
_HONORIFICS = set("Mr Mrs Ms Dr Prof St Fr Rev Capt Gen Lt Sgt".split())
_GLOBAL_NAMES = set(
    "window document self top parent name status globalThis frames opener location navigator history "
    "screen localStorage sessionStorage console State setup Config Engine Dialog Story SugarCube "
    "Wikifier Scripting Macro Setting settings UIBar UI Save LoadScreen L10n Math JSON Date Number "
    "String Array Object RegExp Promise Boolean Map Set Symbol BigInt Function Error eval either "
    "random passage visited tags variables temporary importScripts importStyles jQuery".split()
) | {"$", "_"}


@dataclass(frozen=True, slots=True)
class _Expression:
    kind: str
    value: str = ""
    children: tuple[_Expression, ...] = ()
    spaced: bool = False

    def ungrouped(self) -> _Expression:
        node = self
        while node.kind == "group":
            node = node.children[0]
        return node


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str
    value: str
    start: int
    end: int


class _SyntaxError(ValueError):
    pass


class _Parser:
    def __init__(self, source: str, *, twine: bool):
        self.source = source
        self.twine = twine
        self.position = 0
        self.lookahead: _Token | None = None

    def peek(self) -> _Token:
        if self.lookahead is None:
            start = _TRIVIA.match(self.source, self.position).end()
            if start == len(self.source):
                self.lookahead = _Token("eof", "", start, start)
            elif match := _TOKEN.match(self.source, start):
                self.lookahead = _Token(match.lastgroup, match[0], start, match.end())
            else:
                raise _SyntaxError()
        return self.lookahead

    def seek(self, position: int) -> None:
        self.position = position
        self.lookahead = None

    def take(self) -> _Token:
        token = self.peek()
        self.seek(token.end)
        return token

    def accept(self, value: str) -> bool:
        if self.peek().value != value:
            return False
        self.take()
        return True

    def expect(self, value: str) -> None:
        if not self.accept(value):
            raise _SyntaxError()

    def parse(self) -> _Expression:
        expression = self.sequence()
        if self.peek().kind != "eof":
            raise _SyntaxError()
        return expression

    def sequence(self) -> _Expression:
        first = self.assignment()
        if not self.accept(","):
            return first
        children = [first, self.assignment()]
        while self.accept(","):
            children.append(self.assignment())
        return _Expression("sequence", children=tuple(children))

    def assignment(self) -> _Expression:
        left = self.binary()
        if self.accept("?"):
            yes = self.assignment()
            self.expect(":")
            left = _Expression("conditional", children=(left, yes, self.assignment()))
        operator = self.peek().value
        if operator not in _ASSIGNMENT and not (self.twine and operator == "to"):
            return left
        self.take()
        pattern = operator in {"=", "to"} and left.ungrouped().kind in {"array", "object"}
        if not pattern and not self.assignable(left):
            raise _SyntaxError()
        return _Expression("assignment", operator, (left, self.assignment()))

    def binary(self, minimum: int = 1) -> _Expression:
        left = self.unary()
        while True:
            token = self.peek()
            operator = self.binary_operator(token.value)
            level = _PRECEDENCE.get(operator, 0)
            if level < minimum:
                return left
            self.take()
            if operator == "**" and left.kind == "unary":
                raise _SyntaxError()
            right = self.binary(level + (operator != "**"))
            other = {self.binary_operator(node.value) for node in (left, right) if node.kind == "binary"}
            if (operator == "??" and other & {"&&", "||"}) or (operator in {"&&", "||"} and "??" in other):
                raise _SyntaxError()
            left = _Expression("binary", token.value, (left, right))

    def binary_operator(self, operator: str) -> str:
        return _WORD_BINARY.get(operator, operator) if self.twine else operator

    def unary(self) -> _Expression:
        operator = self.peek().value
        if operator in _PREFIX or (self.twine and operator in _TWINE_PREFIX):
            self.take()
            return _Expression("unary", operator, (self.unary(),))
        if operator in _UPDATE:
            self.take()
            return self.update(operator, self.unary())
        node = self.postfix(self.constructor())
        if self.peek().value in _UPDATE:
            return self.update(self.take().value, node)
        return node

    @staticmethod
    def assignable(node: _Expression) -> bool:
        node = node.ungrouped()
        if node.kind in {"name", "variable"}:
            return True
        if node.kind not in {"member", "index"}:
            return False
        while node.kind in {"member", "index", "call"}:
            if node.value == "?.":
                return False
            node = node.children[0]
        return True

    def update(self, operator: str, target: _Expression) -> _Expression:
        if not self.assignable(target):
            raise _SyntaxError()
        return _Expression("update", operator, (target,))

    def constructor(self) -> _Expression:
        if not self.accept("new"):
            return self.primary()
        if self.accept("."):
            self.expect("target")
            return _Expression("meta")
        target = self.postfix(self.constructor(), constructor_target=True)
        arguments = self.items(")") if self.accept("(") else ()
        return _Expression("new", children=(target, *arguments))

    def postfix(self, node: _Expression, *, constructor_target: bool = False) -> _Expression:
        while True:
            optional = self.accept("?.")
            if optional and constructor_target:
                raise _SyntaxError()
            operator = "?." if optional else ""
            if self.accept("["):
                node = _Expression("index", operator, (node, self.sequence()))
                self.expect("]")
            elif not constructor_target and self.accept("("):
                node = _Expression("call", operator, (node, *self.items(")")))
            elif optional or self.peek().value == ".":
                previous_end = self.position
                dot = None if optional else self.take()
                property_name = self.take()
                if property_name.kind != "name":
                    raise _SyntaxError()
                title_spacing = dot is not None and dot.start == previous_end and property_name.start > dot.end
                node = _Expression("member", operator, (node, _Expression("key", property_name.value)), title_spacing)
            elif not constructor_target and self.accept(_BACKTICK):
                node = _Expression("call", children=(node, self.template()))
            else:
                return node

    def items(self, closing: str, *, holes: bool = False) -> tuple[_Expression, ...]:
        items = []
        while not self.accept(closing):
            if holes and self.accept(","):
                continue
            spread = self.accept("...")
            item = self.assignment()
            items.append(_Expression("spread", children=(item,)) if spread else item)
            if not self.accept(","):
                self.expect(closing)
                break
        return tuple(items)

    def object(self) -> _Expression:
        properties = []
        while not self.accept("}"):
            if self.accept("..."):
                properties.append(_Expression("spread", children=(self.assignment(),)))
            else:
                if self.accept("["):
                    key = _Expression("key", children=(self.assignment(),))
                    self.expect("]")
                else:
                    token = self.take()
                    if token.kind not in {"name", "string", "number"}:
                        raise _SyntaxError()
                    key = _Expression(token.kind, token.value)
                if self.accept(":"):
                    properties.append(_Expression("property", children=(key, self.assignment())))
                elif key.kind == "name" and key.value not in _RESERVED | _CONSTANTS:
                    kind = "variable" if _is_variable(key.value) else "name"
                    properties.append(_Expression(kind, key.value))
                else:
                    raise _SyntaxError()
            if not self.accept(","):
                self.expect("}")
                break
        return _Expression("object", children=tuple(properties))

    def template(self) -> _Expression:
        substitutions = []
        while marker := _TEMPLATE_MARKER.search(self.source, self.position):
            self.seek(marker.end())
            if marker[0] == _BACKTICK:
                return _Expression("template", children=tuple(substitutions))
            if marker[0] == "${":
                substitutions.append(self.sequence())
                self.expect("}")
        raise _SyntaxError()

    def primary(self) -> _Expression:
        token = self.take()
        if token.value == "(":
            inner = self.sequence()
            self.expect(")")
            return _Expression("group", children=(inner,))
        if token.value == "[":
            return _Expression("array", children=self.items("]", holes=True))
        if token.value == "{":
            return self.object()
        if token.value == _BACKTICK:
            return self.template()
        if token.value in {"/", "/="}:
            match = _REGEXP.match(self.source, token.start)
            if not match:
                raise _SyntaxError()
            flags = set(match[1])
            if flags - set("dgimsuvy") or len(flags) != len(match[1]) or {"u", "v"} <= flags:
                raise _SyntaxError()
            self.seek(match.end())
            return _Expression("regexp")
        if token.kind in {"number", "string"}:
            return _Expression(token.kind, token.value)
        if token.value == "import" and self.accept("("):
            arguments = self.items(")")
            if not 1 <= len(arguments) <= 2 or any(item.kind == "spread" for item in arguments):
                raise _SyntaxError()
            return _Expression("call", "import", arguments)
        if token.kind == "name" and token.value not in _RESERVED:
            if token.value in _CONSTANTS:
                return _Expression("constant", token.value)
            if _is_variable(token.value):
                return _Expression("variable", token.value)
            return _Expression("name", token.value)
        raise _SyntaxError()


def _is_variable(name: str) -> bool:
    return len(name) > 1 and name[0] in "$_"


def parse_expression(source: str, *, twine: bool = False) -> _Expression | None:
    """Return an AST only for a complete expression in the selected grammar."""
    try:
        return _Parser(source, twine=twine).parse()
    except _SyntaxError:
        return None


def _ordinary_name(node: _Expression) -> bool:
    return node.kind == "name" and node.value not in _GLOBAL_NAMES


def _is_prose_expression(root: _Expression) -> bool:
    if root.kind == "member" and root.spaced:
        owner, key = root.children
        return (
            _ordinary_name(owner) and owner.value in _HONORIFICS
            and key.value[0].isupper() and key.value not in _GLOBAL_NAMES
        )

    pending = [root]
    while pending:
        node = pending.pop()
        if _ordinary_name(node):
            continue
        if node.kind != "sequence" and not (node.kind == "binary" and node.value in {"-", "/"}):
            return False
        pending.extend(node.children)
    return True


def is_script_label(source: str, *, opaque_if_unparsed: bool = False) -> bool:
    """Keep complete expressions opaque except for the supported prose shapes."""
    try:
        root = parse_expression(source)
        if root is None and _TWINE_CONTEXT.search(source):
            root = parse_expression(source, twine=True)
    except RecursionError:
        # An input too deeply nested to classify is kept opaque.
        return True
    return opaque_if_unparsed if root is None else not _is_prose_expression(root)
