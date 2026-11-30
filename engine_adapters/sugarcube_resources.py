"""Identify static resource URLs whose meaning changes when an HTML export moves."""

from html.parser import HTMLParser
import re

from .sugarcube_markup import passage_html_for_resource_scan, read_story


_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)
_URL_TAGS = {
    "src": frozenset("audio embed frame iframe img input script source track video".split()),
    "href": frozenset("a area base feimage image link lineargradient mpath pattern radialgradient textpath use".split()),
    "xlink:href": frozenset("a feimage image lineargradient mpath pattern radialgradient textpath use".split()),
    "poster": frozenset({"video"}),
    "background": frozenset({"body", "table", "td", "th"}),
    "action": frozenset({"form"}),
    "formaction": frozenset({"button", "input"}),
    "data": frozenset({"object"}),
}
_SRCSET_TAGS = {"srcset": frozenset({"img", "source"}), "imagesrcset": frozenset({"link"})}
_CSS_TOKENS = re.compile(
    r"""/\*.*?\*/"""
    r"""|(?<![\w-])url\(\s*(?:"([^"]*)"|'([^']*)'|([^)\s]+))\s*\)"""
    r"""|@import\s+(?:"([^"]*)"|'([^']*)')"""
    r"""|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""",
    re.IGNORECASE | re.DOTALL,
)
_SPACE = re.compile(r"[ \t\n\f\r]+")


def _relocates(value: str) -> bool:
    url = value.strip()
    return bool(url and not url.startswith("#") and not _SCHEME.match(url))


def _srcset_urls(value: str):
    """Collect source-set URLs, keeping commas that belong to data URLs."""
    while value := value.lstrip(" ,\t\n\f\r"):
        parts = _SPACE.split(value, maxsplit=1)
        url = parts[0]
        yield url.rstrip(",")
        if len(parts) == 1:
            break
        value = parts[1] if url.endswith(",") else parts[1].partition(",")[2]


class _ResourceParser(HTMLParser):
    def __init__(self, kinds: set[str], location: str):
        super().__init__(convert_charrefs=True)
        self.kinds = kinds
        self.location = location
        self.stylesheet = False

    def _css(self, css: str, label: str) -> None:
        if any(_relocates(url) for match in _CSS_TOKENS.finditer(css)
               for url in match.groups() if url is not None):
            self.kinds.add(f"{self.location} {label}")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for attr, value in attrs:
            if not value:
                continue
            label = f"<{tag}> {attr}"
            if tag in _URL_TAGS.get(attr, ()):
                if _relocates(value):
                    self.kinds.add(f"{self.location} {label}")
            elif tag in _SRCSET_TAGS.get(attr, ()):
                if any(_relocates(url) for url in _srcset_urls(value)):
                    self.kinds.add(f"{self.location} {label}")
            elif attr == "style":
                self._css(value, label)
        if tag == "style":
            self.stylesheet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "style":
            self.stylesheet = False

    def handle_data(self, data: str) -> None:
        if self.stylesheet:
            self._css(data, "<style>")


def relative_resource_kinds(html: str) -> tuple[str, ...]:
    """Report static HTML and CSS paths that a relocated preview cannot preserve."""
    kinds: set[str] = set()
    outer = _ResourceParser(kinds, "export")
    outer.feed(html)
    outer.close()
    for passage in read_story(html).passages:
        inner = _ResourceParser(kinds, "passage")
        inner.feed(passage_html_for_resource_scan(passage))
        inner.close()
    return tuple(sorted(kinds))
