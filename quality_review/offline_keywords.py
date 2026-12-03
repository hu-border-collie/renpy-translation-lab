"""Offline term screening over grouped text."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
import re
import unicodedata


_WORD = re.compile(r"[^\W\d_]+(?:[’'\-][^\W\d_]+)*", re.UNICODE)
_INITIAL_STUTTER = re.compile(r"^([^\W\d_])-\1", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.?!…\n]")
_GLUE = frozenset({"of", "the", "de", "di", "van", "von"})
_COMMON = frozenset("""
a about after again all am an and any are as at back be because been before being but by can close come
continue could did do does done down edit end enter exit fall first for from game go good had has have he
hello her here hey him his home how i if in is it its just last leave left let's like load look may me menu
more most my never new next no nope now of off oh ok okay on one only open or other our out over perhaps please quit
really return right said save see select settings she so some start stop sure take than thank thanks that the
their them then there these they this those through time to too two up us use very wait was we well were
what when where which while who why will with would yes yet you your
ah aye huh hmm mm mmm uh ugh um whoa wow yeah yep ain't aren't can't couldn't didn't doesn't don't hadn't hasn't
haven't isn't mustn't shouldn't wasn't weren't won't wouldn't
""".split())
_NAVIGATION = _COMMON & {"back", "close", "continue", "enter", "exit", "home", "leave", "load", "menu",
                         "next", "open", "quit", "return", "save", "select", "settings", "start", "stop"}
_TITLES = frozenset({"captain", "doctor", "dr", "king", "lady", "lord", "major", "mr", "mrs", "ms", "queen", "sir"})
_CONTRACTIONS = frozenset({"d", "ll", "m", "re", "ve"})
_EXCLAMATIONS = frozenset({"damn", "god", "gods", "heck", "hell", "jeez", "oops"})


def _word(text):
    return re.sub(r"[’']s$", "", text, flags=re.IGNORECASE)


def _key(text):
    return unicodedata.normalize("NFKC", text).replace("’", "'").casefold()


def _named(word):
    key = _key(word)
    stem, _, ending = key.partition("'")
    return (len(word) > 1 and word[0].isupper() and key not in _COMMON and not _INITIAL_STUTTER.match(word)
            and not (stem in _COMMON and ending in _CONTRACTIONS))


def _phrase_end(text, tokens, words, start):
    """Return the maximal short title-cased run, keeping an internal connector."""
    end = start + 1
    pending = end
    while pending < min(len(words), start + 5):
        gap = text[tokens[pending - 1].end():tokens[pending].start()]
        if not (gap.isspace() or (gap == ". " and _key(words[pending - 1]) in _TITLES)):
            break
        if _named(words[pending]):
            end = pending + 1
        elif _key(words[pending]) not in _GLUE:
            break
        pending += 1
    return end


@dataclass(frozen=True)
class ScreeningText:
    """One evidence text with a caller-defined group and optional scan text.

    Scan text must preserve character offsets so excerpts can use the original.
    """

    text: str
    group_id: str
    scan_text: str | None = None


@dataclass(frozen=True)
class TermEvidence:
    """Original excerpt and its zero-based index in the screening input."""

    line_index: int
    excerpt: str


@dataclass(frozen=True)
class ScreenedTerm:
    """A ranked term with evidence from up to three distinct groups."""

    source: str
    occurrences: int
    group_count: int
    evidence: tuple[TermEvidence, ...]


@dataclass
class _Term:
    phrase: bool
    forms: Counter = field(default_factory=Counter)
    groups: set = field(default_factory=set)
    standalone: set = field(default_factory=set)
    interior: bool = False
    evidence: dict[str, TermEvidence] = field(default_factory=dict)

    def add(self, spelling, line, line_index, *, offset, standalone=True, interior=False):
        self.forms[spelling] += 1
        self.groups.add(line.group_id)
        if standalone:
            self.standalone.add(line.group_id)
        self.interior |= interior
        if line.group_id not in self.evidence and len(self.evidence) < 3:
            text = line.text
            start = max(0, offset - 42)
            end = min(len(text), start + 150)
            excerpt = ("…" if start else "") + " ".join(text[start:end].split()) + ("…" if end < len(text) else "")
            self.evidence[line.group_id] = TermEvidence(line_index, excerpt)

    def candidate(self):
        source = min(self.forms, key=lambda spelling: (-self.forms[spelling], spelling))
        return ScreenedTerm(source, sum(self.forms.values()), len(self.groups), tuple(self.evidence.values()))


def screen_terms(lines: Iterable[ScreeningText]) -> list[ScreenedTerm]:
    """Rank cased terms by group coverage, occurrences, then normalized spelling."""
    terms, lowercase = {}, defaultdict(set)
    for line_index, line in enumerate(lines):
        text = line.text if line.scan_text is None else line.scan_text
        tokens = list(_WORD.finditer(text))
        words = [_word(token.group()) for token in tokens]
        if not words or all(_key(word) in _NAVIGATION for word in words):
            continue
        index = 0
        while index < len(words):
            word = words[index]
            if not _named(word):
                if word.islower() and _key(word) not in _COMMON:
                    lowercase[_key(word)].add(line.group_id)
                index += 1
                continue
            end = _phrase_end(text, tokens, words, index)
            phrase = end > index + 1
            if phrase:
                spelling = _word(" ".join(text[tokens[index].start():tokens[end - 1].end()].split()))
                terms.setdefault(_key(spelling), _Term(True)).add(
                    spelling, line, line_index, offset=tokens[index].start(),
                )
            for position in range(index, end):
                word = words[position]
                key = _key(word)
                if not _named(word) or key in _TITLES or key in _EXCLAMATIONS:
                    continue
                interior = position > 0 and not _SENTENCE_END.search(text[tokens[position - 1].end():tokens[position].start()])
                terms.setdefault(key, _Term(False)).add(
                    word, line, line_index, offset=tokens[position].start(), standalone=not phrase, interior=interior,
                )
            index = end
    candidates = [term.candidate() for key, term in terms.items() if len(term.groups) >= 2 and (
        term.phrase or (term.interior and len(term.standalone) >= 2 and len(lowercase[key]) < len(term.groups))
    )]
    return sorted(candidates, key=lambda term: (-term.group_count, -term.occurrences, _key(term.source)))
