"""Section-anchored menu facts from canonical dish headings and a source gazetteer.

Canonical dish names split each menu into dish sections. Ingredient and
technique terms come only from source text: names proposed by the provider that
literally occur in some source document, plus technique headings of the cooking
manual. A dish fact is kept iff its term occurs, boundary-aware, inside that
dish's own section without a nearby negation or hedge. A single-word term must
also be capitalised there unless the provider proposed it for that dish, so
generic prose words are not facts. Provider records are candidates and
per-fact diagnostics, never sufficient evidence; rejection diagnostics carry
reasons, never source values.

A dietary label is a menu mark: the menu's own legend binds a symbol to a
culinary order and the dish title line carries that symbol. It says nothing
about ingredients, and provider-proposed labels never create it.

A dish list is complete only when its section holds one explicit list block for
that field, every non-empty line of the block names one distinct stored fact,
and no stored fact or hedged mention of that kind is left out of the block.
"""
import bisect
import difflib
import functools
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pydantic import Field, ValidationError
from hackapizza.extract.metadata import menu_metadata, restaurant_title
from hackapizza.extract.schema import (Dish, Ingredient, Licence, StrictModel, Technique,
                                       ValidatedMenu, salvage_menu)

APOSTROPHES = {"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'", "\u00b4": "'"}
# Menu layout labels, not facts. Derived from the source format only; "techniques" is how one menu spells it.
LIST_HEADINGS = {"ingredienti": "ingredients", "tecniche": "techniques", "techniques": "techniques"}
STRUCTURAL_LABELS = frozenset({*LIST_HEADINGS, "menu"})
NEGATION_CUES = frozenset({"senza", "non", "né", "privo", "priva", "privi", "prive", "nessun", "nessuna",
                           "nessuno", "niente", "assenza", "eccetto", "tranne", "without", "no", "not"})
HEDGE_CUES = frozenset({"potrebbe", "potrebbero", "forse", "opzionale", "opzionalmente", "eventualmente",
                        "alternativa", "ipotetico", "ipotetica", "ipotesi", "optional", "could", "might"})
# Positive idioms such as "non solo X" keep the mention positive.
POSITIVE_AFTER_NEGATION = frozenset({"solo", "soltanto", "unicamente", "only", "just"})
# Hedges written as a phrase ("può contenere X", "tracce di X"): the mention may be present.
HEDGE_PHRASES = ("può contenere", "puo contenere", "può anche contenere", "possono contenere",
                 "possono anche contenere", "tracce di", "traccia di")
# Praise idioms carry a negation word without negating anything ("senza pari", "non si limita a").
PRAISE_IDIOMS = re.compile(r"(?<!\w)(?:senza (?:pari|eguali|uguali|rivali|precedenti|limiti|confini|fine)|"
                           r"non (?:si limita|è solo|è soltanto|solo|soltanto))(?!\w)")
CLAUSE_BREAK = r"[.!?;:,]"
CUE_WINDOW = 3
GUEST_CUES = re.compile(r"(?<!\w)(?:ospite|ospiti|guest|guests|invitat[oa]|visitatore)(?!\w)")
ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}
# Ordinals are grades only before a grade noun ("di quarto livello"), never alone
# ("secondo la sua volontà"). Roman tokens need original upper case or a grade cue,
# so the Italian article "i" is never read as grade 1.
ORDINALS = {"zero": 0, "primo": 1, "prima": 1, "secondo": 2, "seconda": 2, "terzo": 3, "terza": 3,
            "quarto": 4, "quarta": 4, "quinto": 5, "quinta": 5, "sesto": 6, "sesta": 6, "settimo": 7,
            "settima": 7, "ottavo": 8, "ottava": 8, "nono": 9, "nona": 9, "decimo": 10, "decima": 10}
GRADE_NOUNS = frozenset({"livello", "grado", "intensità", "level"})
ROMAN_CUES = frozenset({"livello", "licenza", "level", "grado"})
GRADE_WINDOW = 5
# An open bound ("LTK ben oltre superiore al VI") states no exact grade, like the "VI+" notation.
OPEN_BOUND = frozenset({"oltre", "superiore", "superiori", "sopra", "beyond", "above"})
HEADING_EDGE = re.compile(r"[\W_]*")
HEADING_TAIL = re.compile(r"[\W_]*|[ \t]+[-–—:][ \t].*")


@dataclass(frozen=True)
class Folded:
    """Comparison text with the original [start, end) of every folded char."""
    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def original(self, start: int, end: int) -> tuple[int, int]:
        return self.starts[start], self.ends[end - 1]


def fold(text: str) -> Folded:
    """NFC, casefold, apostrophe and whitespace normalization; joins hyphenation.

    A hyphen at a line end followed by a lowercase letter is a typographic
    break ("profonda-\\nmente"); before an uppercase letter it is a compound
    hyphen whose line break is dropped ("Magneto-\\nCinetica").
    """
    out, starts, ends = [], [], []

    def emit(char, start, end):
        out.append(char)
        starts.append(start)
        ends.append(end)

    i, n = 0, len(text)
    while i < n:
        char = text[i]
        if char.isspace():
            j = i
            while j < n and text[j].isspace():
                j += 1
            if out and out[-1] != " ":
                emit(" ", i, j)
            i = j
            continue
        if char == "-":
            j = i + 1
            while j < n and text[j] in " \t":
                j += 1
            if j < n and text[j] in "\r\n":
                k = j
                while k < n and text[k].isspace():
                    k += 1
                if k < n and text[k].islower() and out and out[-1].isalpha():
                    i = k
                    continue
                emit("-", i, i + 1)
                i = k
                continue
        j = i + 1
        while j < n and unicodedata.combining(text[j]):
            j += 1
        for composed in unicodedata.normalize("NFC", text[i:j]):
            for folded in APOSTROPHES.get(composed, composed).casefold():
                emit(folded, i, j)
        i = j
    return Folded("".join(out), tuple(starts), tuple(ends))


@functools.lru_cache(maxsize=65536)
def fold_term(value: str) -> str:
    return fold(value).text.strip()


_PATTERNS: dict[str, re.Pattern] = {}


def term_pattern(term: str) -> re.Pattern:
    if term not in _PATTERNS:
        _PATTERNS[term] = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
    return _PATTERNS[term]


def _word(char: str) -> bool:
    return char.isalnum() or char == "_"


def occurrences(folded: Folded, terms) -> list[tuple[int, int, str]]:
    """Every boundary-aware occurrence (folded offsets) of every term.

    Same boundaries as ``term_pattern``; plain search keeps large
    gazetteers fast.
    """
    text, found = folded.text, []
    for term in terms:
        start = text.find(term) if term else -1
        while start >= 0:
            end = start + len(term)
            if not (start and _word(text[start - 1])) and not (end < len(text) and _word(text[end])):
                found.append((start, end, term))
            start = text.find(term, start + 1)
    return found


def longest_first(spans) -> list[tuple[int, int, str]]:
    """Deterministic non-overlapping selection: longer, then earlier, then lexical."""
    chosen, taken = [], []
    for start, end, term in sorted(spans, key=lambda s: (s[0] - s[1], s[0], s[2])):
        if all(end <= a or start >= b for a, b in taken):
            chosen.append((start, end, term))
            taken.append((start, end))
    return sorted(chosen)


def canonical_names(mapping: dict[str, int]) -> dict[str, int]:
    names = {}
    for name, dish_id in mapping.items():
        key = fold_term(name)
        if not key or names.get(key, dish_id) != dish_id:
            raise ValueError("Canonical dish names collide after folding")
        names[key] = dish_id
    return names


@dataclass
class Section:
    key: str
    dish_id: int
    start: int
    heading_end: int
    end: int = 0


@dataclass
class Segmentation:
    sections: list[Section]
    dish_spans: list[tuple[int, int, str]]  # folded spans of every canonical name occurrence
    diagnostics: dict = field(default_factory=dict)

    @property
    def header_end(self) -> int:
        return self.sections[0].start if self.sections else 0


def _is_heading(text: str, start: int, end: int) -> bool:
    """Name alone on its line(s), not a quoted mention broken out by the PDF layout."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line_end = len(text) if line_end < 0 else line_end
    if not HEADING_EDGE.fullmatch(text[line_start:start]) or not HEADING_TAIL.fullmatch(text[end:line_end]):
        return False
    following = text[line_end + 1:line_end + 2]
    previous = text[line_start - 2:line_start - 1] if line_start >= 2 else ""
    continued = bool(following) and (following.islower() or following in " \t" or following in ",.;:!?)")
    return not continued and previous not in {" ", "\t"}


def segment(text: str, mapping: dict[str, int]) -> Segmentation:
    """Split a menu at canonical dish headings.

    Overlapping names resolve to the longest match. Only the first heading of
    a repeated name opens a section; later ones stay inside it. A document
    without standalone headings falls back to names that occur exactly once.
    """
    names = canonical_names(mapping)
    folded = fold(text)
    raw = occurrences(folded, names)
    spans = longest_first(raw)
    diagnostics = {"name_occurrences": len(spans), "overlap_suppressed": len(raw) - len(spans),
                   "repeated_headings": 0, "ambiguous_inline_names": 0, "inline_fallback": False}
    located = [(term, *folded.original(a, b)) for a, b, term in spans]
    headings = [item for item in located if _is_heading(text, item[1], item[2])]
    if not headings:
        counts = Counter(term for term, _, _ in located)
        diagnostics["inline_fallback"] = True
        diagnostics["ambiguous_inline_names"] = sum(1 for count in counts.values() if count > 1)
        headings = [item for item in located if counts[item[0]] == 1]
    sections, seen = [], set()
    for term, start, end in headings:
        if term in seen:
            diagnostics["repeated_headings"] += 1
            continue
        seen.add(term)
        sections.append(Section(term, names[term], start, end))
    for section, following in zip(sections, sections[1:] + [None]):
        section.end = following.start if following else len(text)
    diagnostics["sections"] = len(sections)
    return Segmentation(sections, spans, diagnostics)


# --- Vocabulary -----------------------------------------------------------

def manual_techniques(text: str) -> list[str]:
    """Technique headings: a line immediately followed by a 'Come funziona:' line."""
    lines = [" ".join(line.split()) for line in unicodedata.normalize("NFC", text).splitlines()]
    names = [lines[i - 1] for i in range(1, len(lines))
             if fold_term(lines[i]).startswith("come funziona:") and lines[i - 1]]
    return list(dict.fromkeys(names))


def manual_licences(text: str) -> dict[str, dict]:
    """Licence categories declared as 'Name (Abbreviation)' heading lines."""
    result = {}
    for line in unicodedata.normalize("NFC", text).splitlines():
        match = re.fullmatch(r"\s*([^\W\d][^\W\d ]*(?: [^\W\d][^\W\d ]*){0,3})\s*\(([^()\s]{1,5})\)\s*", line)
        if match:
            result[fold_term(match.group(1))] = {"name": _display(match.group(1)),
                                                 "abbreviation": fold_term(match.group(2)), "aliases": []}
    # An explicit equivalence "<Phrase> III (LTK III)" names a category by a
    # longer phrase. Its head noun varies in number (Grado/Gradi), so the phrase
    # without its first word is matched as well.
    flat = " ".join(unicodedata.normalize("NFC", text).split())
    abbreviations = {entry["abbreviation"]: category for category, entry in result.items()}
    for match in re.finditer(r"([A-ZÀ-Ý][^\W\d]*(?: [^\W\d]+){1,6}) (\w+\+?) \((\w+\+?) \2\)", flat):
        category = abbreviations.get(fold_term(match.group(3)))
        if category is not None:
            phrase = fold_term(match.group(1))
            for alias in (phrase, phrase.split(" ", 1)[1]):
                if alias not in result[category]["aliases"]:
                    result[category]["aliases"].append(alias)
    return result


def _display(value: str) -> str:
    return " ".join("".join(APOSTROPHES.get(c, c) for c in unicodedata.normalize("NFC", value)).split())


@dataclass
class Vocabulary:
    terms: dict[str, dict]  # folded term -> {"name", "kind", "origins"}
    exclusions: Counter
    licences: dict[str, dict]  # folded licence name -> {"name", "abbreviation", "aliases"}

    def export(self) -> dict:
        return {"terms": [{"name": value["name"], "kind": value["kind"], "origins": value["origins"]}
                          for _, value in sorted(self.terms.items())],
                "licences": [self.licences[key]["name"] for key in sorted(self.licences)],
                "exclusions": dict(sorted(self.exclusions.items()))}


def _named(text: str, folded: Folded, start: int, end: int) -> bool:
    """A multi-word term is specific; a single word must be capitalised as a name."""
    if " " in folded.text[start:end]:
        return True
    a, b = folded.original(start, end)
    return any(char.isupper() for char in text[a:b])


CLOSE_MATCH = 0.9


def close_match(key: str, candidates) -> str | None:
    """The one candidate spelled closely like ``key`` (ratio >= 0.9, runner-up below), else None."""
    scored = sorted(((difflib.SequenceMatcher(None, key, term).ratio(), term) for term in candidates), reverse=True)
    if scored and scored[0][0] >= CLOSE_MATCH and (len(scored) == 1 or scored[1][0] < CLOSE_MATCH):
        return scored[0][1]
    return None


def _standalone_line(text: str, start: int, end: int) -> bool:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    return not text[line_start:start].strip() and not text[end:len(text) if line_end < 0 else line_end].strip()


def _generic_candidate(term, kind, found, named, documents, folded_docs, restaurants, corpus) -> str | None:
    """Reason a provider-only candidate is prose or a title rather than a fact name.

    Techniques are multi-word procedures, so a single-word one needs the manual.
    Restaurant titles are never facts. With a corpus (``corpus``: two or more
    menus), a single word written mostly in lower case is a common noun
    ("zuppa"), and a name seen once must be a list item on its own line; once in
    prose it is a dish component ("Risotto Galattico"). A one-menu pilot manifest
    has no corpus frequencies, so these two tests do not apply to it.
    """
    if term in restaurants:
        return "restaurant_name"
    if " " not in term and kind == "technique":
        return "single_word_technique"
    if not corpus:
        return None
    if " " not in term and 2 * len(named) <= len(found):
        return "generic_word"
    if len(found) == 1:
        source, start, end = found[0]
        if not _standalone_line(documents[source], *folded_docs[source].original(start, end)):
            return "unlisted_singleton"
    return None


def build_vocabulary(candidates, documents: dict[str, str], mapping: dict[str, int]) -> Vocabulary:
    """Gazetteer from provider candidates verified in source text and manual headings.

    ``candidates`` holds (kind, name) pairs from every provider menu response,
    including records rejected later. A candidate is kept only if it occurs,
    boundary-aware, in some source document. The kind is the manual's when
    listed there, else the majority of provider votes; ties are excluded
    rather than guessed. Provider-only generic words, singletons in prose and
    restaurant titles are excluded (``_generic_candidate``). Excluded names are
    counted. The vocabulary covers exactly the documents passed: a one-menu
    pilot manifest yields that menu's subset vocabulary, never the corpus one,
    and skips the frequency-based exclusions.
    """
    dishes = canonical_names(mapping)
    folded_docs = {source: fold(text) for source, text in documents.items()}
    restaurants = set()
    corpus = sum(1 for source in documents if source.startswith("Menu/")) > 1
    for source, text in documents.items():
        if source.startswith("Menu/"):
            title = restaurant_title(text[:segment(text, mapping).header_end])
            if title:
                restaurants.add(fold_term(title[0]))
    manual, licences = {}, {}
    for source, text in documents.items():
        if not source.startswith("Menu/"):
            for name in manual_techniques(text):
                manual.setdefault(fold_term(name), _display(name))
            licences.update(manual_licences(text))
    votes, spellings = {}, {}
    for kind, name in candidates:
        if kind not in {"ingredient", "technique"} or not isinstance(name, str):
            continue
        term = fold_term(name)
        votes.setdefault(term, Counter())[kind] += 1
        spellings.setdefault(term, Counter())[_display(name)] += 1
    exclusions, terms, hits = Counter(), {}, {}
    for term in sorted(set(votes) | set(manual)):
        if not term:
            exclusions["empty_name"] += 1
            continue
        if term in dishes:
            exclusions["dish_name"] += 1
            continue
        if term in STRUCTURAL_LABELS:
            exclusions["structural_label"] += 1
            continue
        found = [(source, start, end) for source, folded in folded_docs.items()
                 for start, end, _ in occurrences(folded, [term])]
        hits[term] = [(source, start, end) for source, start, end in found
                      if _named(documents[source], folded_docs[source], start, end)]
        if not found:
            exclusions["not_in_source"] += 1
            continue
        if term in manual:
            kind, name = "technique", manual[term]
        else:
            ranked = votes[term].most_common()
            if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
                exclusions["ambiguous_kind"] += 1
                continue
            kind = ranked[0][0]
            name = min(spellings[term].items(), key=lambda item: (-item[1], item[0]))[0]
        origins = (["manual"] if term in manual else []) + (["provider"] if term in votes else [])
        if term not in manual:
            # A spelling variant of a manual technique is merged below, never excluded.
            reason = None if kind == "technique" and close_match(term, manual) else _generic_candidate(
                term, kind, found, hits[term], documents, folded_docs, restaurants, corpus)
            if reason:
                exclusions[reason] += 1
                continue
        terms[term] = {"name": name, "kind": kind, "origins": origins}
    # A provider term found mostly inside longer vocabulary terms is a fragment
    # of them ("Kraken" in "Carne di Kraken"), not a name in its own right.
    containers = {}
    for term in terms:
        for source, start, end in hits[term]:
            containers.setdefault(source, []).append((start, end))
    for spans in containers.values():
        spans.sort()
    longest = max((len(term) for term in terms), default=0)

    def contained(source, start, end):
        spans = containers[source]
        low = bisect.bisect_left(spans, (start - longest, 0))
        high = bisect.bisect_right(spans, (start, len(documents[source]) + 1))
        return any(end <= b and b - a > end - start for a, b in spans[low:high])

    fragments = [term for term in terms if "manual" not in terms[term]["origins"] and
                 2 * sum(contained(*hit) for hit in hits[term]) > len(hits[term])]
    for term in fragments:
        del terms[term]
        exclusions["fragment"] += 1
    # A provider spelling variant of one manual technique ("Elettro-" for
    # "Eletro-") takes the manual name, so dish facts join the manual and code rules.
    manual_names = {term: entry["name"] for term, entry in terms.items() if "manual" in entry["origins"]}
    for term, entry in terms.items():
        if entry["kind"] == "technique" and "manual" not in entry["origins"]:
            best = close_match(term, manual_names)
            if best:
                entry["name"] = manual_names[best]
                exclusions["merged_spelling_variant"] += 1
    return Vocabulary(terms, exclusions, licences)


# --- Dish facts -----------------------------------------------------------

class IngredientUse(Ingredient):
    proposed: bool = False
    evidence: list[dict] = Field(default_factory=list)


class TechniqueUse(Technique):
    proposed: bool = False
    evidence: list[dict] = Field(default_factory=list)


class HedgedMention(StrictModel):
    """A source mention of a vocabulary term worded as possible ("può contenere", "tracce di")."""
    name: str
    kind: str
    cue: str
    evidence: list[dict] = Field(default_factory=list)


class SectionDish(Dish):
    dish_id: int
    # The dish heading with its symbols; None when the dish was not located by a heading line.
    title_quote: str | None = None
    section: list[int] = Field(min_length=2, max_length=2)
    ingredients: list[IngredientUse] = Field(default_factory=list)
    techniques: list[TechniqueUse] = Field(default_factory=list)
    hedged: list[HedgedMention] = Field(default_factory=list)


class SectionMenu(ValidatedMenu):
    dishes: list[SectionDish] = Field(default_factory=list)
    # field -> {"span": [start, end], "text"}: the header source span of each bound value.
    metadata_evidence: dict[str, dict] = Field(default_factory=dict)
    # {"name": order, "quote": legend line} for each symbol the menu's legend defines.
    dietary_legend: list[dict] = Field(default_factory=list)


def legend_orders(text: str) -> dict[str, tuple[str, str]]:
    """symbol -> (order name, legend line), from the lines under an order legend heading.

    A symbol bound to two different names is ambiguous and dropped. A line with several symbols
    defines no order, so its orders stay unknown.
    """
    found, inside = {}, False
    for line in text.splitlines():
        term = fold_term(line)
        if term.startswith("legenda") and "ordini" in term:
            inside = True
        elif inside and term:
            # A zero-width joiner builds one emoji out of several symbol characters.
            if sum(unicodedata.category(c) == "So" for c in line) - line.count("\u200d") > 1:
                continue
            match = re.fullmatch(r"\s*([^\w\s]+)\s+(\w.*?)\s*", line)
            if match and unicodedata.category(match.group(1)[0]) == "So":
                found.setdefault(match.group(1).replace("\ufe0f", ""), {})[_display(match.group(2))] = line.strip()
            else:
                inside = False
    return {symbol: next(iter(names.items())) for symbol, names in found.items() if len(names) == 1}


def dish_title(text: str, section: Section, legend: dict) -> tuple[str, list[str]]:
    """The heading line(s) accepted by the segmentation, and the legend orders their symbols mark."""
    start = text.rfind("\n", 0, section.start) + 1
    end = text.find("\n", section.heading_end)
    end = len(text) if end < 0 else end
    symbols = (text[start:section.start] + text[section.heading_end:end]).replace("\ufe0f", "")
    return (text[start:end].strip(),
            sorted({name for symbol, (name, _) in legend.items() if symbol in symbols}))


def _cue(folded: Folded, start: int) -> str | None:
    """Negation/hedge in the few words before a mention, within its sentence."""
    window = folded.text[max(0, start - 80):start]
    window = re.split(r"[.!?;]", window)[-1]
    tokens = re.findall(r"\w+", window)[-CUE_WINDOW:]
    for i, token in enumerate(tokens):
        if token in NEGATION_CUES and not (i + 1 < len(tokens) and tokens[i + 1] in POSITIVE_AFTER_NEGATION):
            return "negated_mention"
        if token in HEDGE_CUES:
            return "hedged_mention"
    joined = " " + " ".join(tokens) + " "
    return "hedged_mention" if any(f" {phrase} " in joined for phrase in HEDGE_PHRASES) else None


def section_terms(text: str, segmentation: Segmentation, vocabulary: Vocabulary):
    """Accepted, weak, rejected and hedged term mentions per section index.

    Canonical dish names mask the terms inside them, so a dish title never
    supports its own ingredient. An uncapitalised single word is prose unless
    the provider proposed it for that dish, so it is returned separately as a
    weak mention. Nested terms both count ("Filetto di Carne di Xenodonte" also
    mentions "Carne di Xenodonte"); fragments were removed from the vocabulary. A hedged
    mention ("può contenere X") is rejected as a fact but its source spans are returned
    per term, because the term may be present.
    """
    folded = fold(text)
    masks = segmentation.dish_spans
    accepted = [{} for _ in segmentation.sections]
    weak = [{} for _ in segmentation.sections]
    rejected = [Counter() for _ in segmentation.sections]
    hedged = [{} for _ in segmentation.sections]
    starts = [section.start for section in segmentation.sections]
    for a, b, term in sorted(occurrences(folded, vocabulary.terms)):
        if any(a < y and x < b for x, y, _ in masks):
            continue
        start, end = folded.original(a, b)
        index = next((i for i in range(len(starts) - 1, -1, -1) if starts[i] <= start), None)
        if index is None or end > segmentation.sections[index].end:
            continue
        cue = _cue(folded, a)
        if cue:
            rejected[index][(term, cue)] += 1
            if cue == "hedged_mention":
                hedged[index].setdefault(term, []).append((start, end))
        else:
            (accepted if _named(text, folded, a, b) else weak)[index].setdefault(term, []).append((start, end))
    return accepted, weak, rejected, hedged


def _explicit_number(number, quote: str) -> bool:
    tokens = re.findall(r"(?<!\w)\d+(?:[.,]\d+)?(?!\d)", quote)
    return bool(tokens) and all(float(token.replace(",", ".")) == number for token in tokens)


def grade_value(token: str, before: str = "", after: str = "", original: str = "") -> int | None:
    """Grade of one folded token given its neighbouring words and original spelling.

    Digits are grades; a Roman numeral needs upper case in the original text or a
    preceding grade cue (livello/licenza/grado or "("); an ordinal needs a following
    grade noun. An open grade such as "VI+" is not a number and returns None.
    """
    if token.isdigit():
        return int(token)
    if token in ROMAN:
        return ROMAN[token] if (original.isupper() or before in ROMAN_CUES or before == "(") else None
    if token in ORDINALS and after in GRADE_NOUNS:
        return ORDINALS[token]
    return None


def _clause(folded: Folded, start: int, end: int) -> str:
    """The clause around a mention (up to the nearest punctuation), without praise idioms."""
    before = re.split(CLAUSE_BREAK, folded.text[:start])[-1]
    after = re.split(CLAUSE_BREAK, folded.text[end:])[0]
    return PRAISE_IDIOMS.sub(" ", before + folded.text[start:end] + after)


def _uncertain_clause(sentence: str) -> bool:
    tokens = re.findall(r"\w+", sentence)
    for i, token in enumerate(tokens):
        if token in NEGATION_CUES and not (i + 1 < len(tokens) and tokens[i + 1] in POSITIVE_AFTER_NEGATION):
            return True
        if token in HEDGE_CUES or token in {"se", "if"}:
            return True
    return bool(GUEST_CUES.search(sentence))


def _licence_terms(licences: dict[str, dict]) -> dict[str, list[str]]:
    """Folded header terms per category: name, multi-letter abbreviation, manual aliases."""
    return {category: [category] + ([entry["abbreviation"]] if len(entry["abbreviation"]) >= 2 else []) +
            list(entry.get("aliases", [])) for category, entry in licences.items()}


def header_licences(header: str, licences: dict[str, dict]):
    """Licence grades stated next to their category in a menu header, from source only.

    Each mention of a category (manual name, multi-letter abbreviation or manual
    alias) in a positive, guest-free clause (negation, hedge and guest cues apply
    only to the clause holding the category; praise idioms such as "senza pari"
    are not negations) is read with the first grade within a few following
    words, stopping at punctuation, another category, or a line break that starts
    a new sentence ("Luce\\nI piatti" is not grade 1). A category
    binds only if exactly one distinct grade results. Returns ({category: (grade,
    start, end)}, {category: reason}) with spans into ``header``.
    """
    folded = fold(header)
    terms = _licence_terms(licences)
    bound, reasons = {}, {}
    for category, names in terms.items():
        others = [term_pattern(term) for other, values in terms.items() if other != category for term in values]
        grades, quotes = set(), {}
        for term in names:
            for match in term_pattern(term).finditer(folded.text):
                if _uncertain_clause(_clause(folded, match.start(), match.end())):
                    continue
                tail = re.split(r"[.;,]", folded.text[match.end():match.end() + 80])[0]
                cut = min((m.start() for pattern in others for m in [pattern.search(tail)] if m), default=len(tail))
                tokens = list(re.finditer(r"\w+\+?", tail[:cut]))
                previous_end = folded.original(match.start(), match.end())[1]
                for i, token in enumerate(tokens[:GRADE_WINDOW]):
                    if token.group().endswith("+") or token.group() in OPEN_BOUND:
                        break
                    a, b = folded.original(match.end() + token.start(), match.end() + token.end())
                    # After a line break a capitalised word that is neither a grade cue nor closed by
                    # punctuation or the line end ("Luce\nI piatti") opens a new sentence and ends the window;
                    # a lowercase continuation or "Magnetica\nI)" keeps it.
                    line_end = header.find("\n", b)
                    rest = header[b:len(header) if line_end < 0 else line_end]
                    closed = not rest.strip(" \t)+.,;:") or rest[:1] in ").,;:"
                    cued = token.group() in ROMAN_CUES | GRADE_NOUNS or (i > 0 and tokens[i - 1].group() in ROMAN_CUES | GRADE_NOUNS)
                    if "\n" in header[previous_end:a] and header[a].isupper() and not closed and not cued:
                        break
                    previous_end = b
                    previous = tail[tokens[i - 1].start():tokens[i - 1].end()] if i else ""
                    if tail[:token.start()].rstrip().endswith("("):
                        previous = "("
                    following = tokens[i + 1].group() if i + 1 < len(tokens) else ""
                    grade = grade_value(token.group(), previous, following, header[a:b])
                    if grade is not None:
                        grades.add(grade)
                        quotes.setdefault(grade, folded.original(match.start(), match.end() + token.end()))
                        break
        if len(grades) > 1:
            reasons[category] = "ambiguous_licence_grade"
        elif grades:
            grade = grades.pop()
            bound[category] = (grade, *quotes[grade])
    return bound, reasons


def licence_category(name: str, licences: dict[str, dict]) -> str | None:
    """The one manual category named inside a provider licence name, else None."""
    folded = fold_term(name)
    categories = {category for category, values in _licence_terms(licences).items()
                  if any(term_pattern(term).search(folded) for term in values)}
    return categories.pop() if len(categories) == 1 else None


def licence_from_header(licence: Licence, header: str, licences: dict[str, dict]):
    """Bind a provider licence to the grade ``header_licences`` reads for its category.

    The category must be the one manual licence name (or a multi-letter
    abbreviation or alias) inside the provider name, and the provider grade must
    equal the single source grade. Returns (Licence | None, reason).
    """
    category = licence_category(licence.name, licences)
    if category is None:
        return None, "unknown_licence"
    bound, reasons = header_licences(header, licences)
    if category in reasons:
        return None, reasons[category]
    if category not in bound or bound[category][0] != licence.grade:
        return None, "unsupported_holder_or_grade"
    _, start, end = bound[category]
    return Licence(name=licences[category]["name"], grade=licence.grade, quote=header[start:end]), None


def _parse(model, value, location, reject):
    try:
        return model.model_validate(value, strict=True)
    except ValidationError as error:
        fields = set(model.model_fields)
        for item in error.errors(include_url=False, include_input=False, include_context=False):
            reject(location + [part if type(part) is int or part in fields else "<field>" for part in item["loc"]],
                   item["type"])
        return None


def list_gaps(scope: str, terms, hedged, vocabulary: Vocabulary) -> dict[str, str]:
    """Why each list field of a dish section is not proven complete; a proven field is absent.

    A block runs from its heading line to the next list heading or the section
    end, so trailing prose or a line broken by the layout leaves it unproven.
    ``terms`` are the folded terms stored as facts of the dish, ``hedged`` those
    only worded as possible.
    """
    blocks = {field_name: [] for field_name in LIST_HEADINGS.values()}
    current = None
    for line in scope.splitlines():
        term = fold_term(line)
        heading = LIST_HEADINGS.get(term.rstrip(" :"))
        if heading:
            current = []
            blocks[heading].append(current)
        elif term and current is not None:
            current.append(term)
    gaps = {}
    for field_name, kind in (("ingredients", "ingredient"), ("techniques", "technique")):
        found = blocks[field_name]
        if len(found) != 1:
            gaps[field_name] = "repeated_list_heading" if found else "no_list_block"
            continue
        names = [vocabulary.terms[term]["name"] if term in terms and vocabulary.terms[term]["kind"] == kind else None
                 for term in found[0]]
        if not names:
            gaps[field_name] = "empty_list"
        elif None in names:
            gaps[field_name] = "unmatched_line"
        elif len(set(names)) != len(names):
            gaps[field_name] = "duplicate_line"
        else:
            for reason, others in (("fact_outside_list", terms), ("hedged_mention", hedged)):
                if any(vocabulary.terms[term]["kind"] == kind and vocabulary.terms[term]["name"] not in names
                       for term in others):
                    gaps[field_name] = reason
                    break
    return gaps


def validate_menu(raw, text: str, mapping: dict[str, int], vocabulary: Vocabulary, planets=()):
    """Section-anchored menu validation; ``raw`` is None when no response exists.

    Returns (SectionMenu, provider-record rejections, section diagnostics).
    Restaurant, planet and chef are bound from the header section alone
    (``menu_metadata``); provider metadata is never evidence, so its salvage
    rejections are superseded rather than reported. Licences are read from the
    header for every manual category (``header_licences``); a provider licence
    adds only a category the header leaves unread, and only through the strict
    holder salvage. Dish facts come only from the dish's own section. A rejected
    dish record carries the number of facts nested in it (``nested_facts``).
    """
    rejected = []

    def reject(location, reason, nested_facts=0):
        rejected.append({"location": location, "reason": reason, **({"nested_facts": nested_facts} if nested_facts else {})})

    segmentation = segment(text, mapping)
    header = text[:segmentation.header_end] if segmentation.sections else text
    values, evidence, unresolved = menu_metadata(text, len(header), planets)
    menu = SectionMenu(**values, metadata_evidence=evidence)
    if evidence:
        # The earliest bound span (the title line), never a min-max span across the header prose.
        first = min(evidence.values(), key=lambda item: tuple(item["span"]))
        menu.metadata_quote = text[first["span"][0]:first["span"][1]]
    bound, licence_reasons = header_licences(header, vocabulary.licences)
    menu.licences = [Licence(name=vocabulary.licences[category]["name"], grade=grade, quote=header[a:b])
                     for category, (grade, a, b) in sorted(bound.items())]
    raw_dishes = []
    if raw is not None and not isinstance(raw, dict):
        reject([], "model_type")
    elif raw is not None:
        meta, meta_rejects = salvage_menu({**raw, "dishes": []}, text, mapping)
        for item in meta_rejects:
            location = item["location"]
            if location[:1] == ["licences"] and len(location) == 2 and item["reason"] == "unsupported_holder_or_grade":
                licence = _parse(Licence, raw["licences"][location[1]], location, reject)
                _, reason = licence_from_header(licence, header, vocabulary.licences) if licence else (None, None)
                if reason:
                    reject(location, reason)
            elif location not in (["restaurant"], ["planet"], ["chef"], ["metadata_quote"]):
                rejected.append(item)
        categories = {fold_term(licence.name) for licence in menu.licences}
        for licence in meta.licences:
            category = licence_category(licence.name, vocabulary.licences)
            if category in bound:
                if bound[category][0] != licence.grade:
                    reject(["licences"], "conflicting_licence_grade")
                continue
            name = vocabulary.licences[category]["name"] if category else licence.name
            if fold_term(name) in categories:
                reject(["licences"], "duplicate_licence")
                continue
            categories.add(fold_term(name))
            menu.licences.append(Licence(name=name, grade=licence.grade, quote=licence.quote))
        raw_dishes = raw.get("dishes", [])
        if not isinstance(raw_dishes, list):
            reject(["dishes"], "list_type")
            raw_dishes = []

    accepted, weak, mention_rejects, hedged = section_terms(text, segmentation, vocabulary)
    names = canonical_names(mapping)
    by_dish = {section.dish_id: i for i, section in enumerate(segmentation.sections)}
    proposals = [{"ingredient": {}, "technique": {}} for _ in segmentation.sections]
    legend = legend_orders(text)
    menu.dietary_legend = [{"name": name, "quote": quote} for name, quote in legend.values()]
    # Without heading lines (inline fallback) no title was matched, so no mark is read or ruled out.
    titles = [(None, []) if segmentation.diagnostics["inline_fallback"] else dish_title(text, section, legend)
              for section in segmentation.sections]
    for i, value in enumerate(raw_dishes):
        location = ["dishes", i]
        if not isinstance(value, dict):
            reject(location, "model_type")
            continue
        key = fold_term(value["name"]) if isinstance(value.get("name"), str) else ""
        nested = sum(len(value[field]) for field in ("ingredients", "techniques") if isinstance(value.get(field), list))
        if key not in names:
            reject(location, "untrusted_dish_identity", nested)
            continue
        if names[key] not in by_dish:
            reject(location, "dish_section_not_found", nested)
            continue
        index = by_dish[names[key]]
        section = segmentation.sections[index]
        folded_scope = fold(text[section.start:section.end])
        scope = folded_scope.text
        for field_name, model, kind in (("ingredients", Ingredient, "ingredient"), ("techniques", Technique, "technique")):
            facts = value.get(field_name, [])
            if not isinstance(facts, list):
                reject(location + [field_name], "list_type")
                continue
            for j, fact in enumerate(facts):
                fact_location = location + [field_name, j]
                if not isinstance(fact, dict):
                    reject(fact_location, "model_type")
                    continue
                term = fold_term(fact["name"]) if isinstance(fact.get("name"), str) else ""
                entry = vocabulary.terms.get(term)
                if entry is None:
                    reject(fact_location, "term_not_in_vocabulary")
                elif entry["kind"] != kind:
                    reject(fact_location, "kind_mismatch")
                elif term not in accepted[index] and term not in weak[index]:
                    reason = next((cue for (t, cue) in mention_rejects[index] if t == term), "not_in_dish_section")
                    reject(fact_location, reason)
                else:
                    if term not in accepted[index]:
                        accepted[index][term] = weak[index].pop(term)
                    # The term is already supported by the section. A schema-valid
                    # record may add attributes, each checked against its quote.
                    attributes = proposals[index][kind].setdefault(term, {})
                    record = _parse(model, fact, fact_location, reject)
                    if record is None:
                        continue
                    quote = fold_term(record.quote)
                    quoted = bool(quote) and quote in scope and bool(term_pattern(term).search(quote))
                    if isinstance(record, Ingredient) and record.quantity is not None:
                        if quoted and _explicit_number(record.quantity, record.quote):
                            attributes["quantity"] = record.quantity
                            if record.unit is not None and re.search(
                                    r"\d\s*" + re.escape(fold_term(record.unit)) + r"(?!\w)", quote):
                                attributes["unit"] = record.unit
                            elif record.unit is not None:
                                reject(fact_location + ["unit"], "unsupported_unit")
                        else:
                            reject(fact_location + ["quantity"], "unsupported_quantity")
                    elif isinstance(record, Ingredient) and record.unit is not None:
                        reject(fact_location + ["unit"], "unsupported_unit")
                    if isinstance(record, Technique) and record.count > 1:
                        cue = r"(?<!\w)(?:" + str(record.count) + r"(?:\s+volte)?" + (
                            r"|doppia|doppio|due volte|twice|double" if record.count == 2 else "") + r")(?!\w)"
                        if quoted and re.search(cue, quote):
                            attributes["count"] = record.count
                        else:
                            reject(fact_location + ["count"], "unsupported_multiplicity")
        dish_labels = value.get("dietary_labels", [])
        if not isinstance(dish_labels, list):
            reject(location + ["dietary_labels"], "list_type")
            continue
        for j, label in enumerate(dish_labels):
            term = fold_term(label) if isinstance(label, str) else ""
            hits = list(term_pattern(term).finditer(scope)) if term else []
            if not (hits and any(_cue(folded_scope, m.start()) is None for m in hits)):
                reject(location + ["dietary_labels", j], "unsupported_dietary_label")
            elif term not in {fold_term(name) for name in titles[index][1]}:
                reject(location + ["dietary_labels", j], "not_a_legend_mark")

    diagnostics = dict(segmentation.diagnostics)
    mentions, incomplete = Counter(), Counter()
    for i, section in enumerate(segmentation.sections):
        for (term, cue), count in mention_rejects[i].items():
            if term not in accepted[i]:
                mentions[cue] += 1
        dish = SectionDish(name=" ".join(text[section.start:section.heading_end].split()),
                           quote=text[section.start:section.heading_end], dish_id=section.dish_id,
                           section=[section.start, section.end], title_quote=titles[i][0], dietary_labels=titles[i][1])
        merged = {}
        for term, spans in sorted(accepted[i].items(), key=lambda item: item[1][0]):
            entry = vocabulary.terms[term]
            start, end = spans[0]
            proposed = term in proposals[i][entry["kind"]]
            attributes = proposals[i][entry["kind"]].get(term, {})
            evidence = [{"document_span": [a, b], "text": text[a:b]} for a, b in spans]
            previous = merged.get((entry["kind"], entry["name"]))
            if previous is not None:  # spelling variants of one name share a fact
                previous.evidence.extend(evidence)
                previous.proposed = previous.proposed or proposed
                continue
            common = {"name": entry["name"], "quote": text[start:end], "proposed": proposed, "evidence": evidence}
            if entry["kind"] == "ingredient":
                dish.ingredients.append(IngredientUse(**common, quantity=attributes.get("quantity"),
                                                      unit=attributes.get("unit")))
            else:
                dish.techniques.append(TechniqueUse(**common, count=attributes.get("count", 1)))
            merged[(entry["kind"], entry["name"])] = (dish.ingredients if entry["kind"] == "ingredient"
                                                      else dish.techniques)[-1]
        hedged_by_name = {}
        for term, spans in sorted(hedged[i].items(), key=lambda item: item[1][0]):
            entry = vocabulary.terms[term]
            mention = hedged_by_name.get((entry["kind"], entry["name"]))
            if mention is None:  # spelling variants of one name share a mention
                mention = hedged_by_name[(entry["kind"], entry["name"])] = HedgedMention(
                    name=entry["name"], kind=entry["kind"], cue="hedged_mention")
                dish.hedged.append(mention)
            mention.evidence.extend({"document_span": [a, b], "text": text[a:b]} for a, b in spans)
        gaps = list_gaps(text[section.heading_end:section.end], accepted[i], hedged[i], vocabulary)
        dish.ingredients_complete = "ingredients" not in gaps
        dish.techniques_complete = "techniques" not in gaps
        incomplete.update(f"{field_name}.{reason}" for field_name, reason in gaps.items())
        menu.dishes.append(dish)
    diagnostics["rejected_mentions"] = dict(sorted(mentions.items()))
    diagnostics["incomplete_lists"] = dict(sorted(incomplete.items()))
    diagnostics["metadata_unresolved"] = sorted(unresolved)
    diagnostics["licence_unresolved"] = sorted(licence_reasons.values())
    return menu, rejected, diagnostics
