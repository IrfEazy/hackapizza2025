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
"""
import bisect
import functools
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pydantic import Field, ValidationError
from hackapizza.extract.schema import (Dish, Ingredient, Licence, Technique,
                                       ValidatedMenu, salvage_menu)

APOSTROPHES = {"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'", "\u00b4": "'"}
# Menu layout labels, not facts. Derived from the source format only.
STRUCTURAL_LABELS = frozenset({"ingredienti", "tecniche", "menu"})
NEGATION_CUES = frozenset({"senza", "non", "né", "privo", "priva", "privi", "prive", "nessun", "nessuna",
                           "nessuno", "niente", "assenza", "eccetto", "tranne", "without", "no", "not"})
HEDGE_CUES = frozenset({"potrebbe", "potrebbero", "forse", "opzionale", "opzionalmente", "eventualmente",
                        "alternativa", "ipotetico", "ipotetica", "ipotesi", "optional", "could", "might"})
# Positive idioms such as "non solo X" keep the mention positive.
POSITIVE_AFTER_NEGATION = frozenset({"solo", "soltanto", "unicamente", "only", "just"})
CUE_WINDOW = 3
GUEST_CUES = re.compile(r"(?<!\w)(?:ospite|ospiti|guest|guests|invitat[oa]|visitatore)(?!\w)")
ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}
GRADE_WINDOW = 5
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
                                                 "abbreviation": fold_term(match.group(2))}
    return result


def _display(value: str) -> str:
    return " ".join("".join(APOSTROPHES.get(c, c) for c in unicodedata.normalize("NFC", value)).split())


@dataclass
class Vocabulary:
    terms: dict[str, dict]  # folded term -> {"name", "kind", "origins"}
    exclusions: Counter
    licences: dict[str, dict]  # folded licence name -> {"name", "abbreviation"}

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


def build_vocabulary(candidates, documents: dict[str, str], mapping: dict[str, int]) -> Vocabulary:
    """Gazetteer from provider candidates verified in source text and manual headings.

    ``candidates`` holds (kind, name) pairs from every provider menu response,
    including records rejected later. A candidate is kept only if it occurs,
    boundary-aware, in some source document. The kind is the manual's when
    listed there, else the majority of provider votes; ties are excluded
    rather than guessed. Excluded names are counted.
    """
    dishes = canonical_names(mapping)
    folded_docs = {source: fold(text) for source, text in documents.items()}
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
    return Vocabulary(terms, exclusions, licences)


# --- Dish facts -----------------------------------------------------------

class IngredientUse(Ingredient):
    proposed: bool = False
    evidence: list[dict] = Field(default_factory=list)


class TechniqueUse(Technique):
    proposed: bool = False
    evidence: list[dict] = Field(default_factory=list)


class SectionDish(Dish):
    dish_id: int
    section: list[int] = Field(min_length=2, max_length=2)
    ingredients: list[IngredientUse] = Field(default_factory=list)
    techniques: list[TechniqueUse] = Field(default_factory=list)


class SectionMenu(ValidatedMenu):
    dishes: list[SectionDish] = Field(default_factory=list)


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
    return None


def section_terms(text: str, segmentation: Segmentation, vocabulary: Vocabulary):
    """Accepted and rejected term mentions per section index.

    Canonical dish names mask the terms inside them, so a dish title never
    supports its own ingredient. An uncapitalised single word is prose unless
    the provider proposed it for that dish, so it is returned separately as a
    weak mention. Nested terms both count ("Filetto di Carne di Xenodonte" also
    mentions "Carne di Xenodonte"); fragments were removed from the vocabulary.
    """
    folded = fold(text)
    masks = segmentation.dish_spans
    accepted = [{} for _ in segmentation.sections]
    weak = [{} for _ in segmentation.sections]
    rejected = [Counter() for _ in segmentation.sections]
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
        else:
            (accepted if _named(text, folded, a, b) else weak)[index].setdefault(term, []).append((start, end))
    return accepted, weak, rejected


def _explicit_number(number, quote: str) -> bool:
    tokens = re.findall(r"(?<!\w)\d+(?:[.,]\d+)?(?!\d)", quote)
    return bool(tokens) and all(float(token.replace(",", ".")) == number for token in tokens)


def _grade_token(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    return ROMAN.get(token)


def _sentence(folded: Folded, start: int, end: int) -> str:
    before = re.split(r"[.!?;]", folded.text[:start])[-1]
    after = re.split(r"[.!?;]", folded.text[end:])[0]
    return before + folded.text[start:end] + after


def _uncertain_clause(sentence: str) -> bool:
    tokens = re.findall(r"\w+", sentence)
    for i, token in enumerate(tokens):
        if token in NEGATION_CUES and not (i + 1 < len(tokens) and tokens[i + 1] in POSITIVE_AFTER_NEGATION):
            return True
        if token in HEDGE_CUES or token in {"se", "if"}:
            return True
    return bool(GUEST_CUES.search(sentence))


def licence_from_header(licence: Licence, header: str, licences: dict[str, dict]):
    """Bind a provider licence to a grade stated next to its category in the header.

    The category must be the one manual licence name (or a multi-letter
    abbreviation) inside the provider name. Each header mention of that
    category in a positive, guest-free sentence is read with the first grade
    within a few following words, stopping at punctuation or another category.
    Exactly one distinct grade must result. Returns (Licence | None, reason).
    """
    name = fold_term(licence.name)
    categories = {category for category, entry in licences.items()
                  if term_pattern(category).search(name) or
                  (len(entry["abbreviation"]) >= 2 and term_pattern(entry["abbreviation"]).search(name))}
    if len(categories) != 1:
        return None, "unknown_licence"
    category = categories.pop()
    folded = fold(header)
    abbreviation = licences[category]["abbreviation"]
    names = [category] + ([abbreviation] if len(abbreviation) >= 2 else [])
    others = [term_pattern(other) for other in licences if other != category]
    grades, quotes = set(), {}
    for term in names:
        for match in term_pattern(term).finditer(folded.text):
            if _uncertain_clause(_sentence(folded, match.start(), match.end())):
                continue
            tail = re.split(r"[.;,]", folded.text[match.end():match.end() + 80])[0]
            cut = min((m.start() for pattern in others for m in [pattern.search(tail)] if m), default=len(tail))
            for token in re.finditer(r"\w+\+?", tail[:cut]):
                if len(re.findall(r"\w+", tail[:token.start()])) >= GRADE_WINDOW:
                    break
                grade = _grade_token(token.group())
                if grade is not None:
                    grades.add(grade)
                    quotes.setdefault(grade, folded.original(match.start(), match.end() + token.end()))
                    break
    if len(grades) > 1:
        return None, "ambiguous_licence_grade"
    if grades != {licence.grade}:
        return None, "unsupported_holder_or_grade"
    start, end = quotes[licence.grade]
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


def validate_menu(raw, text: str, mapping: dict[str, int], vocabulary: Vocabulary):
    """Section-anchored menu validation; ``raw`` is None when no response exists.

    Returns (SectionMenu, provider-record rejections, section diagnostics).
    Metadata keeps the strict header salvage; licences may also bind via the
    header section; dish facts come only from the dish's own section.
    """
    rejected = []

    def reject(location, reason):
        rejected.append({"location": location, "reason": reason})

    segmentation = segment(text, mapping)
    header = text[:segmentation.header_end] if segmentation.sections else text
    menu = SectionMenu()
    raw_dishes = []
    if raw is not None and not isinstance(raw, dict):
        reject([], "model_type")
    elif raw is not None:
        meta, meta_rejects = salvage_menu({**raw, "dishes": []}, text, mapping)
        menu = SectionMenu(**{**meta.model_dump(), "dishes": []})
        for item in meta_rejects:
            location = item["location"]
            if location[:1] == ["licences"] and len(location) == 2 and item["reason"] == "unsupported_holder_or_grade":
                licence = _parse(Licence, raw["licences"][location[1]], location, reject)
                bound, reason = licence_from_header(licence, header, vocabulary.licences) if licence else (None, None)
                if bound is not None:
                    menu.licences.append(bound)
                elif reason:
                    reject(location, reason)
            else:
                rejected.append(item)
        seen, unique = set(), []
        for licence in menu.licences:
            key = (fold_term(licence.name), licence.grade)
            if key in seen:
                reject(["licences"], "duplicate_licence")
                continue
            seen.add(key)
            unique.append(licence)
        menu.licences = unique
        raw_dishes = raw.get("dishes", [])
        if not isinstance(raw_dishes, list):
            reject(["dishes"], "list_type")
            raw_dishes = []

    accepted, weak, mention_rejects = section_terms(text, segmentation, vocabulary)
    names = canonical_names(mapping)
    by_key = {section.key: i for i, section in enumerate(segmentation.sections)}
    proposals = [{"ingredient": {}, "technique": {}} for _ in segmentation.sections]
    labels = [[] for _ in segmentation.sections]
    for i, value in enumerate(raw_dishes):
        location = ["dishes", i]
        if not isinstance(value, dict):
            reject(location, "model_type")
            continue
        key = fold_term(value["name"]) if isinstance(value.get("name"), str) else ""
        if key not in names:
            reject(location, "untrusted_dish_identity")
            continue
        if key not in by_key:
            reject(location, "dish_section_not_found")
            continue
        index = by_key[key]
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
            if hits and any(_cue(folded_scope, m.start()) is None for m in hits):
                if label not in labels[index]:
                    labels[index].append(label)
            else:
                reject(location + ["dietary_labels", j], "unsupported_dietary_label")

    diagnostics = dict(segmentation.diagnostics)
    mentions = Counter()
    for i, section in enumerate(segmentation.sections):
        for (term, cue), count in mention_rejects[i].items():
            if term not in accepted[i]:
                mentions[cue] += 1
        dish = SectionDish(name=" ".join(text[section.start:section.heading_end].split()),
                           quote=text[section.start:section.heading_end], dish_id=section.dish_id,
                           section=[section.start, section.end], dietary_labels=labels[i])
        for term, spans in sorted(accepted[i].items(), key=lambda item: item[1][0]):
            entry = vocabulary.terms[term]
            start, end = spans[0]
            proposed = term in proposals[i][entry["kind"]]
            attributes = proposals[i][entry["kind"]].get(term, {})
            common = {"name": entry["name"], "quote": text[start:end], "proposed": proposed,
                      "evidence": [{"document_span": [a, b], "text": text[a:b]} for a, b in spans]}
            if entry["kind"] == "ingredient":
                dish.ingredients.append(IngredientUse(**common, quantity=attributes.get("quantity"),
                                                      unit=attributes.get("unit")))
            else:
                dish.techniques.append(TechniqueUse(**common, count=attributes.get("count", 1)))
        menu.dishes.append(dish)
    diagnostics["rejected_mentions"] = dict(sorted(mentions.items()))
    return menu, rejected, diagnostics
