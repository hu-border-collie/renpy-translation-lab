"""Offline term candidates from reviewed SugarCube occurrences."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import re
import unicodedata

from engine_adapters.sugarcube_markup import placeholder_spans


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


def _mask_placeholders(text):
    result = list(text)
    for start, stop in placeholder_spans(text):
        result[start:stop] = "\0" * (stop - start)
    return "".join(result)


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


@dataclass
class _Term:
    phrase: bool
    forms: Counter = field(default_factory=Counter)
    passages: set = field(default_factory=set)
    standalone: set = field(default_factory=set)
    interior: bool = False
    evidence: dict = field(default_factory=dict)

    def add(self, spelling, occurrence, *, offset, standalone=True, interior=False):
        self.forms[spelling] += 1
        passage = occurrence.locator.locator["passage_id"]
        self.passages.add(passage)
        if standalone:
            self.standalone.add(passage)
        self.interior |= interior
        if passage not in self.evidence and len(self.evidence) < 3:
            text = occurrence.unit.text
            start = max(0, offset - 42)
            end = min(len(text), start + 150)
            excerpt = ("…" if start else "") + " ".join(text[start:end].split()) + ("…" if end < len(text) else "")
            self.evidence[passage] = (occurrence, excerpt)

    def candidate(self):
        source = min(self.forms, key=lambda spelling: (-self.forms[spelling], spelling))
        locations, excerpts = [], []
        for row, excerpt in self.evidence.values():
            location = row.locator.locator
            locations.append({"occurrence_id": row.occurrence_id, "source_locator": row.locator.to_dict(),
                              "passage_id": location["passage_id"], "passage_name": location["passage_name"]})
            excerpts.append(f"{location['passage_name']} · {excerpt}")
        return {
            "source": source, "suggested_target": "", "decision": "pending",
            "category": "other", "confidence": 0.0,
            "occurrences": sum(self.forms.values()), "passage_count": len(self.passages),
            "evidence": " / ".join(excerpts), "evidence_items": excerpts, "source_locations": locations,
            "source_files": list(dict.fromkeys(row.unit.file_rel_path for row, _ in self.evidence.values())),
            "source_item_ids": [row.occurrence_id for row, _ in self.evidence.values()],
        }


def screen_candidates(occurrences):
    """Rank recurring named terms by distinct passage coverage, using cased text."""
    terms, lowercase = {}, defaultdict(set)
    for occurrence in occurrences:
        text = _mask_placeholders(occurrence.unit.text)
        tokens = list(_WORD.finditer(text))
        words = [_word(token.group()) for token in tokens]
        if not words or all(_key(word) in _NAVIGATION for word in words):
            continue
        passage = occurrence.locator.locator["passage_id"]
        index = 0
        while index < len(words):
            word = words[index]
            if not _named(word):
                if word.islower() and _key(word) not in _COMMON:
                    lowercase[_key(word)].add(passage)
                index += 1
                continue
            end = _phrase_end(text, tokens, words, index)
            phrase = end > index + 1
            if phrase:
                spelling = _word(" ".join(text[tokens[index].start():tokens[end - 1].end()].split()))
                terms.setdefault(_key(spelling), _Term(True)).add(spelling, occurrence, offset=tokens[index].start())
            for position in range(index, end):
                word = words[position]
                key = _key(word)
                if not _named(word) or key in _TITLES or key in _EXCLAMATIONS:
                    continue
                interior = position > 0 and not _SENTENCE_END.search(text[tokens[position - 1].end():tokens[position].start()])
                terms.setdefault(key, _Term(False)).add(word, occurrence, offset=tokens[position].start(),
                                                       standalone=not phrase, interior=interior)
            index = end
    candidates = [term.candidate() for key, term in terms.items() if len(term.passages) >= 2 and (
        term.phrase or (term.interior and len(term.standalone) >= 2 and len(lowercase[key]) < len(term.passages))
    )]
    return sorted(candidates, key=lambda row: (-row["passage_count"], -row["occurrences"], _key(row["source"])))
