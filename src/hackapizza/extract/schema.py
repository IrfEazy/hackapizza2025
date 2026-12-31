"""Typed, evidence-bound facts. Unknown facts are never negative evidence."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from hackapizza.entities import normalize_name


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Evidence(StrictModel):
    quote: str = Field(min_length=1)


class Ingredient(Evidence):
    name: str = Field(min_length=1)
    quantity: float | None = Field(default=None, ge=0)
    unit: str | None = None


class Technique(Evidence):
    name: str = Field(min_length=1)
    count: int = Field(default=1, ge=1)


class Licence(Evidence):
    name: str = Field(min_length=1)
    grade: int = Field(ge=0)


class Dish(Evidence):
    name: str = Field(min_length=1)
    ingredients: list[Ingredient] = Field(default_factory=list)
    techniques: list[Technique] = Field(default_factory=list)
    ingredients_complete: bool = False
    techniques_complete: bool = False
    dietary_labels: list[str] = Field(default_factory=list)


class Menu(StrictModel):
    restaurant: str
    planet: str | None = None
    chef: str | None = None
    metadata_quote: str
    licences: list[Licence] = Field(default_factory=list)
    licences_complete: bool = False
    dishes: list[Dish] = Field(default_factory=list)


class Rule(Evidence):
    kind: Literal["family", "licence_requirement", "ingredient_limit", "dietary_forbid", "dietary_allow", "licence_alias"]
    subject: str
    value: str
    grade: int | None = None
    amount: float | None = Field(default=None, ge=0)
    unit: str | None = None


class RuleCoverage(Evidence):
    kind: Literal["family", "licence_requirement", "ingredient_limit"]
    subject: str


class Rules(StrictModel):
    rules: list[Rule] = Field(default_factory=list)
    # Only an explicit exhaustive statement can establish closed-world rules.
    coverage: list[RuleCoverage] = Field(default_factory=list)


def strict_json_schema(model: type[BaseModel]) -> dict:
    """Fresh native structured-output schema; local model defaults stay intact."""
    def convert(node):
        if isinstance(node, list):
            return [convert(item) for item in node]
        if not isinstance(node, dict):
            return node
        result = {}
        for key, value in node.items():
            if key in {"default", "title"}:
                continue
            # Property and definition names are data, including names like 'title'.
            result[key] = ({name: convert(item) for name, item in value.items()}
                           if key in {"properties", "$defs"} else convert(value))
        if "const" in result:  # not a strict-mode keyword; pydantic emits it for one-value literals
            result["enum"] = [result.pop("const")]
        if result.get("type") == "object":
            result["required"] = list(result.get("properties", {}))
            result["additionalProperties"] = False
        return result

    return convert(model.model_json_schema())


def validate_evidence(value: Menu | Rules, source_text: str) -> None:
    """Exact substring evidence, not an LLM assertion that a source supports it."""
    quotes = []
    if isinstance(value, Menu):
        quotes.append(value.metadata_quote)
        quotes.extend(item.quote for item in value.licences)
        for dish in value.dishes:
            quotes.append(dish.quote)
            # Canonical punctuation normalization is permitted; invented names are not.
            for item in [dish, *dish.ingredients, *dish.techniques]:
                if normalize_name(item.name) not in normalize_name(item.quote):
                    raise ValueError("Fact name is not present in its supporting quote")
            if any(normalize_name(label) not in normalize_name(dish.quote) for label in dish.dietary_labels):
                raise ValueError("Dietary label is not present in dish evidence")
            quotes.extend(item.quote for item in dish.ingredients + dish.techniques)
    else:
        quotes.extend(item.quote for item in [*value.rules, *value.coverage])
    if any(not quote or quote not in source_text for quote in quotes):
        raise ValueError("Extraction evidence is not an exact source span")


class ValidatedMenu(StrictModel):
    """Derived facts; raw Menu remains the immutable native request contract."""
    restaurant: str | None = None
    planet: str | None = None
    chef: str | None = None
    metadata_quote: str | None = None
    licences: list[Licence] = Field(default_factory=list)
    licences_complete: bool = False
    dishes: list[Dish] = Field(default_factory=list)


VALIDATION_VERSION = "metadata-rules-v11"


def salvage_menu(raw: dict, source_text: str, mapping: dict) -> tuple[ValidatedMenu, list[dict]]:
    """Dependency-first validation without source values in rejection diagnostics.

    Canonical dish headings partition the source, including dishes omitted by the
    provider. Exact quotes must occur inside the owning partition. This is a
    conservative local gate, not a claim of complete semantic understanding.
    """
    import re
    from pydantic import ValidationError
    from hackapizza.entities import resolve_name

    rejected = []

    def reject(location, reason):
        rejected.append({"location": location, "reason": reason})

    def supported(name, quote, scope):
        return (isinstance(name, str) and bool(normalize_name(name)) and
                isinstance(quote, str) and bool(quote) and quote in source_text and
                bool(re.search(r"(?<!\w)" + re.escape(normalize_name(name)) + r"(?!\w)", normalize_name(quote))) and quote in scope)

    def parse(model, value, location):
        try:
            return model.model_validate(value, strict=True)
        except ValidationError as error:
            fields = set(model.model_fields)
            for item in error.errors(include_url=False, include_input=False, include_context=False):
                reject(location + [part if type(part) is int or part in fields else "<field>"
                                   for part in item["loc"]], item["type"])
            return None

    def positive_clause(clause):
        return not re.search(
            r"\b(?:senza|non|assente|ipotetico|ipotetica|ipotesi|potrebbe|alternativa|"
            r"forse|se|senonché|without|absent|not|could|would|might|if|optional|hypothetical)\b",
            normalize_name(clause))

    def source_clause_occurrences(quote, scope):
        # Preserve source context around every exact occurrence. Splitting the
        # selected quote would let a provider remove a guest role or negation.
        # A line break can be PDF wrapping inside a guest/negative clause.
        clauses = list(re.finditer(r"[^.!?;]+", scope))
        occurrences = []
        start = scope.find(quote)
        while start >= 0:
            occurrences.append([clause for clause in clauses
                                if clause.start() < start + len(quote) and clause.end() > start])
            start = scope.find(quote, start + 1)
        return occurrences

    def usage_supported(quote, scope, owner):
        # A name-only quote must not hide negation/hypothetical surrounding text.
        for literal_sentence in re.split(r"[.!?;]", scope):
            sentence = normalize_name(literal_sentence)
            exact_occurrence = bool(re.search(r"(?<!\w)" + re.escape(quote) + r"(?!\w)", literal_sentence))
            other_dish = any(normalize_name(name) != normalize_name(owner) and re.search(
                r"(?<!\w)" + re.escape(normalize_name(name)) + r"(?!\w)", sentence) for name in mapping)
            if exact_occurrence and not other_dish and not re.search(
                    r"\b(?:senza|non|assente|ipotetico|potrebbe|alternativa|without|absent|not|could|optional)\b", sentence):
                return True
        return False

    def explicit_number(number, quote):
        tokens = re.findall(r"(?<!\w)\d+(?:[.,]\d+)?(?!\d)", quote)
        return bool(tokens) and all(float(token.replace(",", ".")) == number for token in tokens)

    def quantity_supported(fact):
        # Attribute the numeric phrase to this named ingredient, not a sibling.
        text = normalize_name(fact.quote)
        name = r"(?<!\w)" + re.escape(normalize_name(fact.name)) + r"(?!\w)"
        number = r"(?<!\w)\d+(?:[.,]\d+)?(?!\d)"
        unit = re.escape(normalize_name(fact.unit)) if fact.unit else r"(?:[^\W\d_]+)?"
        amount = number + r"\s*" + unit + r"(?!\w)"
        return (explicit_number(fact.quantity, fact.quote) and bool(re.search(
            name + r"\s*[:=,-]?\s*" + amount + "|" + amount + r"\s+(?:di\s+)?" + name, text)))

    def multiplicity_supported(fact):
        text = normalize_name(fact.quote)
        name = r"(?<!\w)" + re.escape(normalize_name(fact.name)) + r"(?!\w)"
        count = str(fact.count) + r"(?:\s+volte)?"
        if fact.count == 2:
            count += r"|doppia|doppio|due volte|twice|double"
        return bool(re.search(name + r"\s*[:,=-]?\s*(?:" + count + r")(?!\w)|(?<!\w)(?:" + count + r")\s+" + name, text))

    def holder_supported(licence, chef, header, restaurant):
        # Require a positive direct holder statement in the containing source
        # clause, not just in a selected substring that can hide its context.
        holder = r"(?<!\w)" + re.escape(normalize_name(chef)) + r"(?!\w)"
        relation = r"\s*[:,;-]?\s*(?:possiede|ha|holds|detiene|licenze?\s*:|licenses?\s*:|è titolare di)\s+"
        target = r"(?:la\s+|una\s+|licenza\s+|license\s+)*" + re.escape(normalize_name(licence.name)) + r"(?!\w)"
        roman = {0: "0", 1: "i", 2: "ii", 3: "iii", 4: "iv", 5: "v", 6: "vi", 7: "vii", 8: "viii", 9: "ix", 10: "x"}
        grade = r"\s*(?:di grado\s*|grado\s*|grade\s*|livello\s*|level\s*|:\s*)?(?:" + str(licence.grade) + "|" + roman.get(licence.grade, "(?!)") + r")(?!\w)"
        parent = (r"(?:(?:ristorante\s+|restaurant\s+)?" + re.escape(normalize_name(restaurant)) + r"\s+)?"
                  if restaurant else "")
        binding = parent + r"(?:chef\s+)?" + holder + relation + target + grade + r"(?:\W.*)?"
        occurrences = source_clause_occurrences(licence.quote, header)
        return bool(occurrences) and all(any(
            positive_clause(clause.group()) and re.fullmatch(binding, normalize_name(clause.group()))
            for clause in clauses) for clauses in occurrences)

    def metadata_role_supported(field, value, quote, header, restaurant):
        # A header can mention guests, their origins and their licences. Only a
        # direct menu role label or a clause bound to this restaurant is evidence.
        name = re.escape(normalize_name(value)) + r"(?!\w)"
        role = {"restaurant": r"(?:ristorante|restaurant)",
                "chef": r"(?:(?:lo|il|la)\s+)?(?:chef|cuoco|cuoca)",
                "planet": r"(?:pianeta|planet)"}[field]
        binding = role + r"(?!\w)\s*(?::\s*|(?:è|is)\s+)?" + name
        location = r"\s*[,]?\s*(?:(?:situato|located)\s+)?(?:sul|nel|on)\s+"

        def bound(clause):
            text = normalize_name(clause.group())
            if not positive_clause(text):
                return False
            # Match the entire source clause: even punctuation followed by a
            # qualifier can change a menu role into a guest role or origin.
            if re.fullmatch(binding, text):
                return True
            if field == "restaurant":
                planet = raw.get("planet")
                if isinstance(planet, str) and normalize_name(planet):
                    planet_binding = (r"(?:pianeta|planet)\s*(?::\s*|(?:è|is)\s+)?" +
                                      re.escape(normalize_name(planet)) + r"(?!\w)")
                    if re.fullmatch(binding + location + planet_binding, text):
                        return True
                # Bare restaurant titles are allowed only at the opening of the
                # source header, never at the start of a cherry-picked quote.
                return not header[:clause.start()].strip() and bool(re.fullmatch(name, text))
            if restaurant:
                parent = r"(?:ristorante\s+|restaurant\s+)?" + re.escape(normalize_name(restaurant)) + r"(?!\w)"
                relation = r"\s*[,–—:-]?\s*" if field == "chef" else location
                if re.fullmatch(parent + relation + binding, text):
                    return True
            return False

        occurrences = source_clause_occurrences(quote, header)
        return bool(occurrences) and all(any(bound(clause) for clause in clauses) for clauses in occurrences)

    # Unknown root fields invalidate its structure rather than bypassing extra=forbid.
    if any(key not in Menu.model_fields for key in raw):
        reject(["<field>"], "extra_forbidden")
        return ValidatedMenu(), rejected

    if "licences_complete" in raw and type(raw["licences_complete"]) is not bool:
        reject(["licences_complete"], "bool_type")

    # Match normalized canonical names with word boundaries, never nearest names.
    positions = {}
    offset = 0
    for line in source_text.splitlines(keepends=True):
        name = normalize_name(line)
        # Strip only heading decoration at the edges, preserving punctuation
        # inside canonical names. Omitted, punctuated siblings still terminate.
        heading = name.strip(" \t:#*•–—-.")
        canonical = name if name in mapping else heading
        if canonical in mapping:
            positions.setdefault(canonical, []).append(offset)
        offset += len(line)
    # Tiny inline fixtures and prose menus may have no standalone headings.
    # Accept only unique literal identities in that case; ambiguity is unknown.
    if not positions:
        positions = {normalize_name(name): [match.start() for match in re.finditer(
            r"(?<!\w)" + r"\s+".join(re.escape(token).replace("'", "['’]") for token in normalize_name(name).split()) + r"(?!\w)", source_text, re.IGNORECASE)] for name in mapping}
    headings = sorted({pos for values in positions.values() for pos in values})
    header = source_text[:headings[0]] if headings else source_text
    result = ValidatedMenu()
    quote = raw.get("metadata_quote")
    if isinstance(quote, str) and quote and quote in header:
        result.metadata_quote = quote
        for field in ("restaurant", "planet", "chef"):
            value = raw.get(field)
            if value is None:
                continue
            if (supported(value, quote, header) and
                    metadata_role_supported(field, value, quote, header, result.restaurant)):
                setattr(result, field, value)
            else:
                reject([field], "unsupported_metadata")
    else:
        reject(["metadata_quote"], "unsupported_metadata")

    licence_values = raw.get("licences", [])
    if not isinstance(licence_values, list):
        reject(["licences"], "list_type")
        licence_values = []
    for i, value in enumerate(licence_values):
        location = ["licences", i]
        licence = parse(Licence, value, location)
        if licence is None:
            continue
        roman = {0: "0", 1: "i", 2: "ii", 3: "iii", 4: "iv", 5: "v", 6: "vi", 7: "vii", 8: "viii", 9: "ix", 10: "x"}
        grade_supported = (explicit_number(licence.grade, licence.quote) or
                           bool(re.search(r"(?<!\w)" + roman.get(licence.grade, "(?!)") + r"(?!\w)", normalize_name(licence.quote))))
        if (not result.chef or not supported(result.chef, licence.quote, header) or
                not supported(licence.name, licence.quote, header) or not grade_supported or
                not holder_supported(licence, result.chef, header, result.restaurant)):
            reject(location, "unsupported_holder_or_grade")
        else:
            result.licences.append(licence)
    # No independent source-list parser currently proves exhaustive coverage.
    # Provider flags and headings cannot establish negative evidence, even when
    # every supplied fact is supported. All derived lists remain incomplete.

    dishes = raw.get("dishes", [])
    if not isinstance(dishes, list):
        reject(["dishes"], "list_type")
        return result, rejected
    # Count canonical ancestors before processing children. Dropping a later
    # duplicate cannot leave the first fragment claiming a closed-world list.
    identities = [resolve_name(value["name"], mapping) for value in dishes
                  if isinstance(value, dict) and isinstance(value.get("name"), str)]
    duplicates = {identity for identity in identities if identity is not None and identities.count(identity) > 1}
    seen = set()
    for i, value in enumerate(dishes):
        location = ["dishes", i]
        if not isinstance(value, dict):
            reject(location, "model_type")
            continue
        skeleton = parse(Dish, {**value, "ingredients": [], "techniques": [], "dietary_labels": []}, location)
        if skeleton is None:
            continue
        name, quote = skeleton.name, skeleton.quote
        identity = resolve_name(name, mapping) if isinstance(name, str) else None
        if identity in duplicates:
            reject(location, "duplicate_dish_identity")
        matches = positions.get(normalize_name(name), []) if identity is not None else []
        if len(matches) != 1 or identity in seen:
            reject(location, "untrusted_dish_identity")
            continue
        start = matches[0]
        end = next((pos for pos in headings if pos > start), len(source_text))
        scope = source_text[start:end]
        if not supported(name, quote, scope):
            reject(location + ["quote"], "unsupported_dish_evidence")
            continue
        seen.add(identity)
        dish = Dish(name=name, quote=quote)
        for field, model in (("ingredients", Ingredient), ("techniques", Technique)):
            values = value.get(field, [])
            if not isinstance(values, list):
                reject(location + [field], "list_type")
                values = []
            names = set()
            for j, fact in enumerate(values):
                fact_location = location + [field, j]
                if model is Ingredient and isinstance(fact, dict):
                    # Identity/use survives an invalid optional quantity/unit.
                    cleaned = {**fact, "quantity": None, "unit": None}
                    parsed = parse(model, cleaned, fact_location)
                    if parsed is not None:
                        for optional in ("quantity", "unit"):
                            probe = parse(model, {**cleaned, optional: fact.get(optional)}, fact_location)
                            if probe is not None:
                                setattr(parsed, optional, getattr(probe, optional))
                else:
                    parsed = parse(model, fact, fact_location)
                if parsed is None:
                    continue
                fact_name = normalize_name(parsed.name)
                if (not supported(parsed.name, parsed.quote, scope) or fact_name in names or
                        not usage_supported(parsed.quote, scope, name)):
                    reject(fact_location, "unsupported_dish_relationship")
                    continue
                if isinstance(parsed, Ingredient):
                    if parsed.quantity is not None and not quantity_supported(parsed):
                        reject(fact_location + ["quantity"], "unsupported_quantity")
                        parsed.quantity, parsed.unit = None, None
                    if parsed.unit is not None and (parsed.quantity is None or not re.search(r"(?<!\w)\d+(?:[.,]\d+)?\s*" + re.escape(parsed.unit) + r"(?!\w)", parsed.quote)):
                        reject(fact_location + ["unit"], "unsupported_unit")
                        parsed.unit = None
                elif parsed.count > 1 and not multiplicity_supported(parsed):
                    reject(fact_location + ["count"], "unsupported_multiplicity")
                    continue
                names.add(fact_name)
                getattr(dish, field).append(parsed)
        labels = value.get("dietary_labels", [])
        if isinstance(labels, list):
            for j, label in enumerate(labels):
                if isinstance(label, str) and supported(label, quote, scope) and usage_supported(quote, scope, name):
                    dish.dietary_labels.append(label)
                else:
                    reject(location + ["dietary_labels", j], "unsupported_dietary_label")
        else:
            reject(location + ["dietary_labels"], "list_type")
        result.dishes.append(dish)
    return result, rejected
