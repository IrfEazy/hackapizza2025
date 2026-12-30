"""Rules from the cooking manual and the legal code, parsed deterministically.

Provider rule records are only candidates: each is validated per record
(``salvage_rules``) and dropped as confirmed when a source-parsed rule of the
same kind comes from the same source line. Documents never fail as a whole.
"""
import re
import unicodedata
from hackapizza.extract.schema import Rule, RuleCoverage, StrictModel
from hackapizza.extract.sections import ORDINALS, ROMAN, close_match, fold, fold_term, term_pattern
from pydantic import Field, ValidationError

HEADING = re.compile(r"^[ \t]*(\d+(?:\.\d+)*)[ \t]+([A-ZÀ-Ý][^\n]*?)[ \t]*$", re.MULTILINE)
CHAPTER = re.compile(r"Capitolo\s+\d+\s*:\s*(.+)")
CATEGORY_PREFIX = re.compile(r"^tecniche di\s+", re.IGNORECASE)
ARTICLE = re.compile(r"^(?:il|lo|la|i|gli|le|l['\u2019])\s*", re.IGNORECASE)
NUMBER = r"\d+(?:[.,]\d+)?"


class ValidatedRules(StrictModel):
    rules: list[Rule] = Field(default_factory=list)
    coverage: list[RuleCoverage] = Field(default_factory=list)
    # Source-parsed tables; every row carries its exact source line as "quote".
    licence_categories: list[dict] = Field(default_factory=list)
    technique_categories: list[dict] = Field(default_factory=list)
    licence_requirements: list[dict] = Field(default_factory=list)
    quantity_rules: list[dict] = Field(default_factory=list)
    regulated_substances: list[dict] = Field(default_factory=list)
    # Quantities a blog review states about a dish (extract/quantities.py), not menu facts.
    reviewed_quantities: list[dict] = Field(default_factory=list)


def _lines(text: str):
    """(start, end, stripped line) with offsets into ``text``."""
    offset = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped:
            start = offset + line.find(stripped)
            yield start, start + len(stripped), stripped
        offset += len(line) + 1


def _clean(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).replace("\u2019", "'").replace("\u02bc", "'").split())


def numbered_headings(text: str) -> list[dict]:
    """Numbered section headings ("4.1 Marinatura") with the extent of their section."""
    headings = [{"number": m.group(1), "title": _clean(m.group(2)), "start": m.start(1), "end": len(text)}
                for m in HEADING.finditer(text) if len(m.group(2).split()) <= 8]
    for i, heading in enumerate(headings):
        depth = heading["number"].count(".")
        heading["end"] = next((later["start"] for later in headings[i + 1:]
                               if later["number"].count(".") <= depth), len(text))
    return headings


def enclosing_heading(headings: list[dict], start: int, end: int) -> dict | None:
    inside = [h for h in headings if h["start"] <= start and end <= h["end"]]
    return max(inside, key=lambda h: h["number"].count("."), default=None)


def category_name(title: str) -> str:
    return CATEGORY_PREFIX.sub("", _clean(title))


def _source_span(quote: str, text: str, folded) -> tuple[int, int] | None:
    """Exact source span of a quote, tolerant only of fold() normalization."""
    start = text.find(quote)
    if start >= 0:
        return start, start + len(quote)
    needle = fold_term(quote)
    position = folded.text.find(needle) if needle else -1
    return folded.original(position, position + len(needle)) if position >= 0 else None


def _mentions(value: str, quote: str) -> bool:
    term = fold_term(value)
    return bool(term) and bool(term_pattern(term).search(fold_term(quote)))


def _number_in(number, quote: str) -> bool:
    tokens = [token.replace(",", ".") for token in re.findall(r"(?<!\w)\d+(?:[.,]\d+)?(?!\d)", quote)]
    return any(float(token) == number for token in tokens)


def _grade_in(grade: int, quote: str) -> bool:
    roman = {value: key for key, value in ROMAN.items()}.get(grade)
    folded = fold_term(quote)
    return _number_in(grade, quote) or bool(roman and term_pattern(roman).search(folded))


def salvage_rules(raw, text: str) -> tuple[ValidatedRules, list[dict]]:
    """Keep each rule whose quote is a source span naming its subject and value.

    A rule whose subject is the numbered section heading enclosing its quote
    ("4.1 Marinatura") binds to that heading's title instead of being rejected;
    coverage still needs a quote naming its subject. ``value`` must be quoted
    unless it is the normalized per-dish scope ``dish`` of an ingredient limit.
    Unquoted grade, amount or unit become unknown and are counted; they are never
    repaired from context.
    """
    headings = numbered_headings(text)
    rejected = []

    def reject(location, reason):
        rejected.append({"location": location, "reason": reason})

    result = ValidatedRules()
    if not isinstance(raw, dict):
        reject([], "model_type")
        return result, rejected
    if any(key not in ("rules", "coverage") for key in raw):
        reject(["<field>"], "extra_forbidden")
        return result, rejected
    folded = fold(text)
    for field, model in (("rules", Rule), ("coverage", RuleCoverage)):
        values = raw.get(field, [])
        if not isinstance(values, list):
            reject([field], "list_type")
            continue
        for i, value in enumerate(values):
            location = [field, i]
            try:
                record = model.model_validate(value, strict=True)
            except ValidationError as error:
                fields = set(model.model_fields)
                for item in error.errors(include_url=False, include_input=False, include_context=False):
                    reject(location + [part if type(part) is int or part in fields else "<field>"
                                       for part in item["loc"]], item["type"])
                continue
            span = _source_span(record.quote, text, folded)
            if span is None:
                reject(location, "unsupported_rule_evidence")
                continue
            record.quote = text[span[0]:span[1]]
            if not _mentions(record.subject, record.quote):
                heading = enclosing_heading(headings, *span) if model is Rule else None
                if heading is None or fold_term(record.subject) not in {
                        fold_term(heading["title"]), fold_term(heading["number"] + " " + heading["title"])}:
                    reject(location, "unsupported_rule_subject")
                    continue
                record.subject = heading["title"]
            if model is Rule:
                if not (record.kind == "ingredient_limit" and record.value == "dish") and not _mentions(
                        record.value, record.quote):
                    reject(location, "unsupported_rule_value")
                    continue
                if record.grade is not None and not _grade_in(record.grade, record.quote):
                    reject(location + ["grade"], "unsupported_rule_grade")
                    record.grade = None
                if record.amount is not None and not _number_in(record.amount, record.quote):
                    reject(location + ["amount"], "unsupported_rule_amount")
                    record.amount = None
                if record.unit is not None and not (_mentions(record.unit, record.quote) or re.search(
                        r"\d\s*" + re.escape(fold_term(record.unit)) + r"(?!\w)", fold_term(record.quote))):
                    reject(location + ["unit"], "unsupported_rule_unit")
                    record.unit = None
            getattr(result, field).append(record)
    return result, rejected


# --- Deterministic source rules -------------------------------------------

PROPERTY = re.compile(r"([^\W\d]\w{0,3})\s*:\s*(" + NUMBER + r")")
EXHAUSTIVE = re.compile(r"tassativ\w*\s+ed?\s+esaustiv", re.IGNORECASE)


def _number(value: str) -> float:
    return float(value.replace(",", "."))


def _numeral(token: str):
    """Grade of a token that already follows an explicit grade cue; "VI+" is open."""
    token = token.casefold()
    if token.endswith("+"):
        return "open"
    if token.isdigit():
        return int(token)
    return ROMAN.get(token, ORDINALS.get(token))


def resolve_technique(subject: str, terms: dict[str, dict]):
    """(display name, match) of a technique phrase against the technique vocabulary.

    Exact folded match first, else one close spelling variant (``close_match``);
    otherwise the source phrase itself with match "unmatched".
    """
    return resolve_term(subject, terms, "technique")


def resolve_term(subject: str, terms: dict[str, dict], kind: str):
    """(display name, "exact"|"fuzzy"|"unmatched") of a phrase against one vocabulary kind."""
    key = fold_term(subject)
    names = {term: entry["name"] for term, entry in terms.items() if entry["kind"] == kind}
    if key in names:
        return names[key], "exact"
    best = close_match(key, names)
    return (names[best], "fuzzy") if best else (_clean(subject), "unmatched")


def technique_categories(text: str, terms: dict[str, dict]) -> list[dict]:
    """Technique -> category and chapter from the manual's heading structure.

    Inside a "Capitolo N: Tecniche ..." chapter a technique heading is a line
    followed by "Come funziona:"; a category heading is a short capitalised line
    without final punctuation that is followed by prose. Each technique belongs
    to the nearest preceding category heading. "Tecniche di" prefixes are dropped
    ("Tecniche di Taglio" -> "Taglio").
    """
    lines = list(_lines(text))
    rows, seen, chapter, category = [], set(), None, None
    for i, (start, end, line) in enumerate(lines):
        following = fold_term(lines[i + 1][2]) if i + 1 < len(lines) else ""
        chapter_match = CHAPTER.fullmatch(line)
        if chapter_match:
            title = chapter_match.group(1).strip()
            chapter = category_name(title) if fold_term(title).startswith("tecniche") else None
            category = None
        elif chapter is None:
            continue
        elif following.startswith("come funziona:"):
            name, match = resolve_technique(line, terms)
            if category is not None and fold_term(name) not in seen:
                seen.add(fold_term(name))
                rows.append({"technique": name, "category": category["name"], "chapter": chapter,
                             "subject_match": match, "quote": line, "category_quote": category["quote"]})
        elif (line[:1].isupper() and line[-1] not in ".,;:!?)" and len(line.split()) <= 4
              and len(following) > 40):
            category = {"name": category_name(line), "quote": line}
    return rows


def _clause_licence(clause: str, abbreviations: dict[str, str]):
    """(category, end offset) of the licence a requirement clause names."""
    for match in re.finditer(r"\(([^()]{1,5})\)", clause):
        category = abbreviations.get(fold_term(match.group(1)))
        if category:
            return category, match.end()
    for match in re.finditer(r"\w+\+?", clause):
        category = abbreviations.get(fold_term(match.group()))
        if category and len(match.group()) >= 2:
            return category, match.end()
    return None, 0


def _clause_grade(tail: str):
    """(grade, reason) from "livello II", "terzo (III) livello", "livello zero (0)"."""
    tokens = [m.group(1) for pattern in (r"\((\w+\+?)\)", r"livello\s+(\w+\+?)", r"(\w+)\s+(?:\(\w+\+?\)\s*)?livello")
              for m in re.finditer(pattern, tail, re.IGNORECASE)]
    values = {value for value in (_numeral(token) for token in tokens) if value is not None}
    if "open" in values:
        return None, "open_grade"
    if len(values) > 1:
        return None, "conflicting_grade"
    if not values:
        return None, "grade_not_stated"
    return values.pop(), None


def _quantity_rules(text: str, symbols: list[str]) -> list[dict]:
    """Percentage limits stated per coefficient threshold, plus the default limit."""
    rows = []
    for _, _, line in _lines(text):
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý])", line):
            limits = re.findall(r"(" + NUMBER + r")\s*%", sentence)
            if len(limits) != 1 or not re.search(r"limit|non superiore", sentence, re.IGNORECASE):
                continue
            coefficient = next((symbol for symbol in symbols
                                if re.search(r"(?<!\w)" + re.escape(symbol) + r"(?!\w)", sentence)), None)
            if coefficient is None and not re.search(r"tutte le sostanze", sentence, re.IGNORECASE):
                continue
            thresholds = [m for m in re.finditer(NUMBER, sentence)
                          if not re.match(r"\s*%", sentence[m.end():])]
            comparator, lower, upper = None, None, None
            between = re.search(r"\btra\s+(" + NUMBER + r")\s+e\s+(" + NUMBER + r")", sentence)
            above = re.search(r"\bsuperior[ei]\b", sentence)
            below = re.search(r"\binferior[ei]\b", sentence)
            if coefficient is not None and between:
                comparator, lower, upper = "between", _number(between.group(1)), _number(between.group(2))
            elif coefficient is not None and above:
                after = [m for m in thresholds if m.start() > above.end()]
                comparator, lower = "above", (_number(after[0].group()) if after else None)
            elif coefficient is not None and below:
                after = [m for m in thresholds if m.start() > below.end()]
                # "con CDT inferiore" refers back to the threshold just stated for it.
                previous = next((row["lower"] for row in reversed(rows) if row["coefficient"] == coefficient), None)
                comparator, upper = "below", (_number(after[0].group()) if after else previous)
            elif coefficient is not None:
                continue
            basis = " o ".join(word for word in ("massa", "volume") if re.search(word, sentence, re.IGNORECASE))
            rows.append({"coefficient": coefficient, "comparator": comparator, "lower": lower, "upper": upper,
                         "limit_percent": _number(limits[0]), "basis": basis or None, "quote": sentence})
    return rows


def _substances(text: str, terms: dict[str, dict]) -> list[dict]:
    """Regulated substance table: category line, substance line, "SYMBOL: value" lines.

    Substance names resolve to the ingredient vocabulary like technique subjects.
    """
    lines = list(_lines(text))
    is_property = [bool(PROPERTY.fullmatch(line)) for _, _, line in lines]
    rows, category, substance = [], None, None
    for i, (start, end, line) in enumerate(lines):
        if is_property[i]:
            if substance is not None:
                symbol, value = PROPERTY.fullmatch(line).groups()
                rows.append({"name": substance[0], "subject_match": substance[1], "category": category, "coefficient": symbol,
                             "value": _number(value), "quote": text[substance[2]:end]})
        elif i + 1 < len(lines) and is_property[i + 1] and len(line.split()) <= 5:
            name, match = resolve_term(line, terms, "ingredient")
            substance = (name, match, start)
        elif i + 2 < len(lines) and not is_property[i + 1] and is_property[i + 2] and len(line.split()) <= 6:
            category, substance = _clean(line), None
        else:
            substance = None
    return rows


def source_rules(text: str, licences: dict[str, dict], terms: dict[str, dict]) -> tuple[ValidatedRules, dict]:
    """Rules parsed from a manual or legal-code text without any provider output.

    * licence categories "Name (Abbr)" (manual) with ope legis base grades (code);
    * technique -> category/chapter (manual structure), as ``family`` rules, with ``family``
      coverage for each listed technique (the chapter listing is its complete family statement);
    * per technique licence requirements "<Technique> richiede una licenza <name>
      (<abbr>) di livello <grade>[, ...] e un grado tecnologico LTK di livello <g>"
      within numbered sections, as ``licence_requirement`` rules valued with the
      category name; an open ("VI+") or conflicting grade stays unknown;
    * ``licence_alias`` rules in both directions so name and abbreviation join;
    * ``licence_requirement`` coverage only when the enclosing section states the
      list is exhaustive ("tassativa ed esaustiva"): for each listed technique and
      for every manual technique it leaves out (no requirement beyond ope legis);
    * percentage quantity limits per coefficient threshold and the regulated
      substance table.
    Returns (ValidatedRules, counts of unresolved items by reason).
    """
    result, counts = ValidatedRules(), {}

    def count(reason):
        counts[reason] = counts.get(reason, 0) + 1

    def rule(kind, subject, value, quote, grade=None):
        result.rules.append(Rule(kind=kind, subject=subject, value=value, grade=grade, quote=quote))

    abbreviations = {entry["abbreviation"]: category for category, entry in licences.items()}
    headings = numbered_headings(text)
    lines = list(_lines(text))
    for start, end, line in lines:
        match = re.fullmatch(r"([^\W\d][^\W\d ]*(?: [^\W\d][^\W\d ]*){0,3})\s*\(([^()\s]{1,5})\)", line)
        if match and fold_term(match.group(1)) in licences:
            entry = licences[fold_term(match.group(1))]
            result.licence_categories.append({"name": entry["name"], "abbreviation": match.group(2),
                                              "base_grade": None, "quote": line})
            rule("licence_alias", entry["name"], match.group(2), line)
            rule("licence_alias", match.group(2), entry["name"], line)
    for row in technique_categories(text, terms):
        result.technique_categories.append(row)
        count("technique_" + row["subject_match"])
        for value in dict.fromkeys((row["category"], row["chapter"])):
            rule("family", row["technique"], value, row["quote"])
        # The manual's chapter listing assigns every technique its category and chapter, so the
        # families of a listed technique are enumerated completely by these rules.
        result.coverage.append(RuleCoverage(kind="family", subject=row["technique"], quote=row["quote"]))

    exhaustive = next(((start, end, line) for start, end, line in lines if EXHAUSTIVE.search(line)), None)
    scope = enclosing_heading(headings, exhaustive[0], exhaustive[1]) if exhaustive else None
    base_list = False
    for start, end, line in lines:
        if "ope legis" in line.casefold():
            base_list = True
            continue
        if base_list and re.match(r"[a-z]\)\s", line):
            category, offset = _clause_licence(line, abbreviations)
            grade, reason = _clause_grade(line[offset:])
            if category is None or reason:
                count("base_" + (reason or "unknown_licence"))
                continue
            result.licence_categories.append({"name": licences[category]["name"],
                                              "abbreviation": licences[category]["abbreviation"],
                                              "base_grade": grade, "quote": line})
            continue
        base_list = False
        split = re.search(r"\s+richiede\s+(?=.*(?:licenz|grado tecnologico))", line, re.IGNORECASE)
        heading = enclosing_heading(headings, start, end) if split else None
        if heading is None:
            continue
        technique, match = resolve_technique(ARTICLE.sub("", line[:split.start()]).strip(), terms)
        count("technique_" + match)
        for clause in re.split(r",\s*|\s+e\s+(?=una?\s)", line[split.end():]):
            category, offset = _clause_licence(clause, abbreviations)
            if category is None:
                count("unknown_licence")
                continue
            grade, reason = _clause_grade(clause[offset:])
            if reason:
                count(reason)
            licence = licences[category]["name"]
            result.licence_requirements.append({
                "technique": technique, "licence": licence, "grade": grade, "subject_match": match,
                "section": category_name(heading["title"]) if heading else None, "quote": line})
            rule("licence_requirement", technique, licence, line, grade)
        if scope is not None and scope["start"] <= start and end <= scope["end"] and technique not in {
                coverage.subject for coverage in result.coverage if coverage.kind == "licence_requirement"}:
            result.coverage.append(RuleCoverage(kind="licence_requirement", subject=technique, quote=exhaustive[2]))

    if any(coverage.kind == "licence_requirement" for coverage in result.coverage):
        # The list is exhaustive for every methodology: a manual technique it does
        # not name requires no licence beyond the ope legis grades.
        for entry in terms.values():
            if entry["kind"] == "technique" and "manual" in entry.get("origins", []) and entry["name"] not in {
                    coverage.subject for coverage in result.coverage if coverage.kind == "licence_requirement"}:
                result.coverage.append(RuleCoverage(kind="licence_requirement", subject=entry["name"],
                                                    quote=exhaustive[2]))
                count("coverage_unlisted_technique")
    substances = _substances(text, terms)
    result.regulated_substances.extend(substances)
    result.quantity_rules.extend(_quantity_rules(text, list(dict.fromkeys(row["coefficient"] for row in substances))))
    return result, counts
