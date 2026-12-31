"""Deterministic entity resolution and bounded catalogues; no model or labels involved.

Plan values resolve to store vocabulary in a fixed order: exact, normalized
(`normalize_name`), then one unambiguous fuzzy match above a configured ratio.
Ambiguous or below-threshold values stay unresolved, and the executor abstains
(SQL NULL) for that predicate only.
"""
import difflib
import json
import re
import sqlite3

from hackapizza.entities import normalize_name

# Defaults mirror config/experiments.json "resolution"; thresholds are never tuned per question.
DEFAULT_RESOLUTION = {"threshold": 0.88, "margin": 0.05, "catalogue_max_bytes": 60000, "catalogue_max_terms": 60}
VOCABULARY_FIELD = {"ingredient": "ingredients", "technique": "techniques", "restaurant": "restaurants",
                    "planet": "planets", "chef": "chefs", "family": "families",
                    "chef_licence": "licences", "required_licence": "licences", "dietary": "orders"}
COUNTING_OPERATORS = {"at_least", "exact"}
VARIANT_MIN_LENGTH, VARIANT_MAX_DISTANCE = 6, 2
NICKNAME = re.compile(r"\s*[\"“”«»]([^\"“”«»]{1,40})[\"“”«»]\s*")
ORDER_PREFIX = re.compile(r"^ordine (?:dei |degli |delle |della |del |di |dell')")
ENTITY_LISTS = ("ingredients", "techniques", "restaurants", "planets", "chefs", "families", "licences", "orders")


def resolution_policy(config=None):
    return {**DEFAULT_RESOLUTION, **((config or {}).get("resolution") or {})}


def _column(connection, sql):
    try:
        return [r[0] for r in connection.execute(sql) if r[0] is not None]
    except sqlite3.OperationalError:  # table or column absent in an older store
        return []


def strip_nickname(name):
    """The name without its quoted nicknames ('aurelio "starweaver" celestini' -> 'aurelio celestini')."""
    return " ".join(NICKNAME.sub(" ", name).split())


def chef_aliases(chefs, strip=strip_nickname):
    """Nickname-stripped variant -> sorted stored chefs it can denote (``strip`` also serves order names).

    A variant identical to another stored chef's own name, or shared by chefs with different
    nicknames, denotes several chefs, so resolution treats it as ambiguous; it never picks one.
    """
    owners = {}
    for chef in chefs:
        stripped = strip(chef)
        if stripped and stripped != chef:
            owners.setdefault(stripped, set()).add(chef)
    for chef in chefs:
        if chef in owners:
            owners[chef].add(chef)
    return {variant: sorted(chefs_) for variant, chefs_ in owners.items()}


def store_vocabulary(connection):
    """Entity lists from facts, the extracted vocabulary and metadata that may be absent."""
    def terms(*queries):
        return sorted({normalize_name(v) for q in queries for v in _column(connection, q)} - {""})

    chefs = terms("SELECT chef FROM restaurants")
    orders = terms("SELECT name FROM dietary")
    return {
        "orders": orders,
        # "Armonisti" names "ordine degli armonisti".
        "order_aliases": chef_aliases(orders, lambda name: ORDER_PREFIX.sub("", name)),
        "chef_aliases": chef_aliases(chefs),
        "ingredients": terms("SELECT name FROM ingredients", "SELECT name FROM vocabulary WHERE kind='ingredient'"),
        "techniques": terms("SELECT name FROM techniques", "SELECT name FROM vocabulary WHERE kind='technique'"),
        "restaurants": terms("SELECT name FROM restaurants"),
        "planets": terms("SELECT origin FROM distances", "SELECT destination FROM distances",
                         "SELECT planet FROM restaurants"),
        "chefs": chefs,
        "families": terms("SELECT value FROM rules WHERE kind='family'"),
        "licences": terms("SELECT name FROM licences", "SELECT value FROM rules WHERE kind='licence_requirement'",
                          "SELECT subject FROM rules WHERE kind='licence_alias'",
                          "SELECT value FROM rules WHERE kind='licence_alias'"),
    }


def resolve_value(value, terms, policy, aliases=None, prefix=None):
    """Return (term or None, status) for one plan value against sorted store terms.

    ``aliases`` maps extra accepted spellings (nickname-stripped chef names) to the stored terms they
    can denote. An alias resolves to its one stored term, or is ambiguous when it denotes several; two
    spellings of the same stored term never make a fuzzy match ambiguous. ``prefix`` is a pattern
    shared by the names of a kind; fuzzy scores ignore it on both sides.
    """
    aliases = aliases or {}
    owners = {t: aliases.get(t, [t]) if t not in terms else sorted({t, *aliases.get(t, [])}) for t in [*terms, *aliases]}

    def settle(term, status):
        denoted = owners.get(term, [term])
        return (denoted[0], status) if len(denoted) == 1 else (None, "ambiguous")

    candidates = sorted({*terms, *aliases})
    if value in candidates:
        return settle(value, "exact")
    key = normalize_name(value)
    if not key:
        return None, "empty"
    matches = [t for t in candidates if normalize_name(t) == key]
    if len(matches) == 1:
        return settle(matches[0], "normalized")
    if matches:
        return None, "ambiguous"
    def bare(name):
        return prefix.sub("", name) if prefix else name

    best = {}
    for t in candidates:
        score = difflib.SequenceMatcher(None, bare(key), bare(normalize_name(t))).ratio()
        for owner in owners[t]:
            if (-score, t) < best.get(owner, (1, "")):
                best[owner] = (-score, t)
    scored = sorted(((-negative, owner) for owner, (negative, _) in best.items()), key=lambda item: (-item[0], item[1]))
    if not scored or scored[0][0] < policy["threshold"]:
        return None, "below_threshold" if scored else "empty_vocabulary"
    if len(scored) > 1 and scored[0][0] - scored[1][0] <= policy["margin"]:
        return None, "ambiguous"
    return scored[0][1], "fuzzy"


def edit_distance(a, b):
    """Character Levenshtein distance."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]


def is_near_variant(term, other):
    """Spelling variant of the same name: same word count, total edit distance <= 2 and no single
    word differing by more than one edit, on normalized forms of length >= 6. A changed or added
    word ("farina lunare" vs "farina solare" / "farina lunare bianca") is a different entity."""
    a, b = normalize_name(term), normalize_name(other)
    if a == b or min(len(a), len(b)) < VARIANT_MIN_LENGTH:
        return False
    words_a, words_b = a.split(), b.split()
    if len(words_a) != len(words_b) or edit_distance(a, b) > VARIANT_MAX_DISTANCE:
        return False
    return all(edit_distance(x, y) <= 1 for x, y in zip(words_a, words_b))


def near_variants(resolved, terms):
    """Same-kind vocabulary terms that are near spelling variants of a resolved term, not the term itself."""
    return sorted({t for term in resolved for t in terms if t not in resolved and is_near_variant(term, t)})


def category_as_family(condition, vocabulary):
    """The family name when `technique has` names a category and no stored technique, else None."""
    if (condition.field, condition.operator, condition.number, len(condition.values)) != ("technique", "has", None, 1):
        return None
    name, techniques = normalize_name(condition.values[0]), vocabulary.get("techniques", [])
    if name not in vocabulary.get("families", []) or name in techniques or near_variants([name], techniques):
        return None
    return name


def resolve_plan(plan, vocabulary, policy):
    """Rewrite entity values to store terms; return (plan, unresolved leaf ordinals, records).

    Leaf ordinals follow the depth-first order used by the compiler and evidence.
    A condition with any unresolved value (including blank or repeated values) is abstained as a
    whole, never partially applied, and recorded so that sibling branches stay evaluable.
    """
    unresolved, records = set(), []
    ordinal = 0

    def visit(node):
        nonlocal ordinal
        if node.kind != "condition":
            return node.model_copy(update={"conditions": [visit(child) for child in node.conditions]})
        index, ordinal = ordinal, ordinal + 1
        condition, read_as = node.condition, {}
        if category_as_family(condition, vocabulary):
            condition, read_as = condition.model_copy(update={"field": "family"}), {"read_from": "technique"}
        collection = VOCABULARY_FIELD.get(condition.field)
        if condition.field == "distance":
            collection = "planets"
        if collection is None or not condition.values:
            # Blank or repeated values on any predicate make that leaf unknown (never a plan rejection).
            keys = [normalize_name(v) for v in condition.values]
            if any(not k for k in keys) or len(set(keys)) != len(keys):
                details = [{"given": v, "resolved": None, "status": "empty" if not k else "duplicate_value"}
                           for v, k in zip(condition.values, keys)]
                records.append({"leaf": index, "field": condition.field, "operator": condition.operator,
                                "values": details, "unresolved": True})
                unresolved.add(index)
            return node
        terms = vocabulary.get(collection, [])
        resolved, details = [], []
        for given in condition.values:
            term, status = resolve_value(given, terms, policy, vocabulary.get({"chefs": "chef_aliases", "orders": "order_aliases"}.get(collection)),
                                         ORDER_PREFIX if collection == "orders" else None)
            detail = {"given": given, "resolved": term, "status": status}
            if term is not None and term in resolved:
                # Two given values naming one term: harmless for ANY/none-of operators, but it changes
                # the meaning of distinct-count operators, which therefore abstain instead of deduplicating.
                detail["duplicate_of"] = term
                if condition.operator in COUNTING_OPERATORS:
                    detail.update(resolved=None, status="ambiguous_duplicate")
            details.append(detail)
            if detail["resolved"] is not None and term not in resolved:
                resolved.append(term)
        failed = any(d["resolved"] is None for d in details)
        record = {"leaf": index, "field": condition.field, "operator": condition.operator,
                  "values": details, "unresolved": failed, **read_as}
        records.append(record)
        if failed:
            unresolved.add(index)
            return node
        if condition.operator == "not_has" and condition.field in {"ingredient", "technique"}:
            # A dish naming only a near spelling variant of the excluded term is not provably free of it:
            # the compiler evaluates that leaf UNKNOWN for such dishes instead of silently excluding them.
            record["variant_unknown"] = near_variants(resolved, terms)
        return node.model_copy(update={"condition": condition.model_copy(update={"values": resolved})})

    return plan.model_copy(update={"root": visit(plan.root)}), frozenset(unresolved), records


def _tokens(text):
    return {t for t in re.findall(r"\w+", normalize_name(text)) if len(t) >= 3}


def _relevance(term, question, question_tokens, policy):
    parts = _tokens(term)
    overlap = sum(1 for part in parts if any(
        part == t or (min(len(part), len(t)) >= 4 and difflib.SequenceMatcher(None, part, t).ratio() >= policy["threshold"])
        for t in question_tokens))
    return (normalize_name(term) in question, overlap / len(parts) if parts else 0.0)


def bounded_catalogue(catalogue, question, policy):
    """Full catalogue when it fits, else terms preselected from the question text only."""
    size = len(json.dumps(catalogue, ensure_ascii=False).encode())
    info = {"mode": "full", "bytes": size, "max_bytes": policy["catalogue_max_bytes"]}
    if size <= policy["catalogue_max_bytes"]:
        return catalogue, info
    normalized, tokens = normalize_name(question), _tokens(question)
    selected = dict(catalogue)
    for name in ENTITY_LISTS:
        ranked = sorted(((_relevance(t, normalized, tokens, policy), t) for t in catalogue.get(name, [])),
                        key=lambda item: (not item[0][0], -item[0][1], item[1]))
        selected[name] = [t for score, t in ranked if score[0] or score[1] > 0][:policy["catalogue_max_terms"]]
    info.update(mode="preselected", selected_bytes=len(json.dumps(selected, ensure_ascii=False).encode()),
                terms={name: len(selected[name]) for name in ENTITY_LISTS})
    return selected, info
