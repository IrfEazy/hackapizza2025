"""Bounded plans compile to parameterized SELECT predicates, never model SQL."""
from typing import Literal, Union
from pydantic import Field, model_validator
from hackapizza.entities import normalize_name
from hackapizza.extract.schema import StrictModel


ConditionField = Literal["ingredient", "technique", "restaurant", "planet", "chef", "chef_licence", "required_licence", "family", "distance", "dietary", "known_quantities_legal", "chef_licensed"]
ConditionOperator = Literal["has", "not_has", "only", "at_least", "exact", "within", "above_base"]
# Author of the manual that defines the technique categories: questions cite him, he is no restaurant or chef.
MANUAL_AUTHOR = "Sirius Cosmo"


class Condition(StrictModel):
    field: ConditionField
    operator: ConditionOperator = "has"
    values: list[str] = Field(default_factory=list, max_length=20)
    number: int | None = Field(default=None, ge=0, le=100000)


class Node(StrictModel):
    kind: Literal["all", "any", "not", "condition", "unsupported"]
    conditions: list["Node"] = Field(default_factory=list, max_length=20)
    condition: Condition | None = None
    slot_id: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    constraint: str | None = Field(default=None, min_length=1, max_length=1000)

    @model_validator(mode="after")
    def well_formed(self):
        if self.kind == "unsupported":
            if self.condition is None or self.conditions or self.slot_id is None or self.constraint is None:
                raise ValueError("Unsupported slot requires predicate skeleton, identifier and original constraint")
            return self
        if self.slot_id is not None or self.constraint is not None:
            raise ValueError("Supported nodes cannot contain repair slot metadata")
        if self.kind == "condition":
            if self.condition is None or self.conditions:
                raise ValueError("Condition node requires exactly one predicate")
        elif self.condition is not None:
            raise ValueError("Group or negation node cannot carry a condition")
        elif not self.conditions:
            raise ValueError("Empty boolean group")
        elif self.kind == "not" and len(self.conditions) != 1:
            raise ValueError("Negation requires exactly one child")
        return self


class QueryPlan(StrictModel):
    supported: bool
    reason: str = ""
    root: Node | None = None


# Planner output leaves: one model per value/number shape that compile_plan supports.
class MembershipLeaf(StrictModel):
    field: Literal["ingredient", "technique"]
    operator: Literal["has", "not_has", "only"]
    values: list[str] = Field(min_length=1, max_length=20)
    number: None


class MembershipCountLeaf(StrictModel):
    field: Literal["ingredient", "technique"]
    operator: Literal["at_least"]
    values: list[str] = Field(min_length=1, max_length=20)
    number: int = Field(ge=1, le=100000)


class MetadataLeaf(StrictModel):
    field: Literal["restaurant", "planet", "chef"]
    operator: Literal["has"]
    values: list[str] = Field(min_length=1, max_length=20)
    number: None


class DistanceLeaf(StrictModel):
    field: Literal["distance"]
    operator: Literal["within"]
    values: list[str] = Field(min_length=1, max_length=1)
    number: int = Field(ge=0, le=100000)


class LicenceLeaf(StrictModel):
    field: Literal["chef_licence", "required_licence"]
    operator: Literal["has", "at_least", "exact"]
    values: list[str] = Field(max_length=1)
    number: int = Field(ge=0, le=100000)


class LicenceBaseLeaf(StrictModel):
    field: Literal["chef_licence", "required_licence"]
    operator: Literal["above_base"]
    values: list[str] = Field(min_length=1, max_length=1)
    number: None


class FamilyLeaf(StrictModel):
    field: Literal["family"]
    operator: Literal["has"]
    values: list[str] = Field(min_length=1, max_length=20)
    number: None


class FamilyCountLeaf(StrictModel):
    field: Literal["family"]
    operator: Literal["at_least"]
    values: list[str] = Field(min_length=1, max_length=1)
    number: int = Field(ge=1, le=100000)


class DietaryLeaf(StrictModel):
    field: Literal["dietary"]
    operator: Literal["has"]
    values: list[str] = Field(min_length=1, max_length=1)
    number: None


class FlagLeaf(StrictModel):
    field: Literal["known_quantities_legal", "chef_licensed"]
    operator: Literal["has"]
    values: list[str] = Field(max_length=0)
    number: None


PlannerCondition = Union[MembershipLeaf, MembershipCountLeaf, MetadataLeaf, DistanceLeaf, LicenceLeaf,
                         LicenceBaseLeaf, FamilyLeaf, FamilyCountLeaf, DietaryLeaf, FlagLeaf]


class PlannerGroup(StrictModel):
    kind: Literal["all", "any"]
    conditions: list["PlannerNode"] = Field(min_length=1, max_length=20)
    condition: None


class PlannerNot(StrictModel):
    kind: Literal["not"]
    conditions: list["PlannerNode"] = Field(min_length=1, max_length=1)
    condition: None


class PlannerLeafNode(StrictModel):
    kind: Literal["condition"]
    conditions: list["PlannerNode"] = Field(max_length=0)
    condition: PlannerCondition


# Entity-repair slots are never requested from the planner.
PlannerNode = Union[PlannerGroup, PlannerNot, PlannerLeafNode]


class PlannerPlan(StrictModel):
    """Native structured-output contract of the planner call (recursive via $ref).

    Its JSON validates as QueryPlan as is. A strict schema cannot require a root when
    `supported` is true, compare `number` with the count of values or forbid repeated
    values, and `validate_plan_bounds` bounds the tree: these are checked locally and a
    payload failing them is an invalid_plan.
    """
    supported: bool
    reason: str
    root: PlannerNode | None


class UnsupportedPlan(ValueError):
    pass


class MissingBaseGrade(UnsupportedPlan):
    pass


def validate_plan_bounds(raw):
    """Bound raw trees before recursive schema validation, retrieval or execution."""
    if not isinstance(raw, dict):
        raise UnsupportedPlan("Plan must be an object")
    stack = [(raw.get("root"), 0)]
    count = 0
    while stack:
        node, depth = stack.pop()
        if node is None and count == 0:
            return
        count += 1
        if depth > 6 or count > 60:
            raise UnsupportedPlan("Plan exceeds execution bound")
        if not isinstance(node, dict):
            raise UnsupportedPlan("Invalid node")
        children = node.get("conditions", [])
        if not isinstance(children, list) or len(children) > 20:
            raise UnsupportedPlan("Invalid or oversized child list")
        stack.extend((child, depth + 1) for child in children)


def canonicalise_plan(plan: QueryPlan) -> QueryPlan:
    """Rewrite not[ingredient/technique has V] (no number) to the closed-world `not_has` form.

    Both spellings mean "none of V"; without this the `not` form would inherit the abstaining
    membership semantics and disagree with `not_has`. `only`, `at_least`, `exact` and numeric
    `has` are never rewritten. Leaf order is unchanged, so leaf ordinals stay valid.
    """
    def visit(node):
        if node.kind == "not" and len(node.conditions) == 1:
            child = node.conditions[0]
            leaf = child.condition
            if child.kind == "condition" and leaf.field in {"ingredient", "technique"} and leaf.operator == "has" and leaf.number is None:
                return child.model_copy(update={"condition": leaf.model_copy(update={"operator": "not_has"})})
        if node.conditions:
            return node.model_copy(update={"conditions": [visit(child) for child in node.conditions]})
        return node

    if plan.root is None:
        return plan
    return plan.model_copy(update={"root": visit(plan.root)})


# Frozen treatment of dishes whose root evaluates UNKNOWN (SQL NULL). `true_only`: the predicted set is
# exactly the dishes evaluating TRUE; UNKNOWN dishes are never predicted, but are counted and listed as
# `unknown_ids` so the TRUE set is the lower bound and TRUE + UNKNOWN the upper bound of the answer.
UNKNOWN_POLICIES = ("true_only",)
DEFAULT_UNKNOWN_POLICY = "true_only"


def unknown_policy(config=None):
    name = (config or {}).get("unknown_policy", DEFAULT_UNKNOWN_POLICY)
    if name not in UNKNOWN_POLICIES:
        raise ValueError(f"Unknown outcome policy {name!r} is not one of {UNKNOWN_POLICIES}")
    return name


def applicable_limits(name):
    """FROM/WHERE of the code's limits `r` for the substance `name`: every matching class rule, else
    the default, which needs every class of the substance to be resolved."""
    def matches(rule):
        return (f"EXISTS (SELECT 1 FROM regulated_substances s WHERE s.name={name} AND s.coefficient={rule}.coefficient AND "
                f"(({rule}.comparator='above' AND s.value>{rule}.lower) OR ({rule}.comparator='below' AND s.value<{rule}.upper) "
                f"OR ({rule}.comparator='between' AND s.value BETWEEN {rule}.lower AND {rule}.upper)))")

    return (f"FROM quantity_rules r WHERE CASE WHEN r.coefficient IS NULL THEN NOT {unresolved_class(name)} AND NOT EXISTS "
            f"(SELECT 1 FROM quantity_rules c WHERE {matches('c')}) ELSE {matches('r')} END")


def unresolved_class(name):
    return (f"EXISTS (SELECT 1 FROM regulated_substances s JOIN quantity_rules u ON u.coefficient=s.coefficient WHERE s.name={name} "
            "AND (s.value IS NULL OR NOT COALESCE((u.comparator='above' AND u.lower IS NOT NULL) OR (u.comparator='below' AND "
            "u.upper IS NOT NULL) OR (u.comparator='between' AND u.lower IS NOT NULL AND u.upper IS NOT NULL),0)))")


def licence_named(column, slot):
    """`column` is the licence class `slot` or an alias of it (name or abbreviation)."""
    return f"({column}={slot} OR {column} IN (SELECT value FROM rules WHERE kind='licence_alias' AND subject={slot}))"


def base_grade(slot):
    return f"(SELECT b.base_grade FROM licence_categories b WHERE {licence_named('b.name', slot)})"


# An unstated basis is compared as is (documented assumption); two different explicit ones are not.
COMPARABLE = "(q.basis IS NULL OR r.basis IS NULL OR q.basis=r.basis OR 'massa o volume' IN (q.basis,r.basis))"


def compile_plan(plan: QueryPlan, *, unresolved=frozenset(), sections=True, variants=None, hedged=False):
    """Project SQL TRUE/FALSE/NULL for every canonical dish; never filter early.

    `unresolved` lists depth-first leaf ordinals whose entity values did not resolve:
    they compile to NULL (abstain). `sections` enables closed-world ingredient and
    technique exclusion for dishes with a parsed menu section (`fact_spans`). `variants` maps
    a not_has leaf ordinal to near-spelling-variant vocabulary terms: a dish holding one of them
    (and none of the excluded terms) evaluates UNKNOWN for that leaf instead of TRUE. `hedged` enables the
    `hedged_mentions` table: a dish whose section hedges an excluded term ("può contenere X") evaluates
    UNKNOWN for that not_has leaf, because the hedged term may be present.
    """
    variants = variants or {}
    if not plan.supported or plan.root is None:
        raise UnsupportedPlan("Unsupported or missing plan")
    plan = canonicalise_plan(plan)
    parameters = []
    nodes = 0
    leaves = 0

    def bind(value):
        parameters.append(value)
        return f"?{len(parameters)}"

    def membership(match, complete):
        return f"(CASE WHEN {match} THEN 1 WHEN {complete}=1 THEN 0 ELSE NULL END)"

    def coverage(kind, subject):
        return f"EXISTS (SELECT 1 FROM coverage cv WHERE cv.kind='{kind}' AND cv.subject={subject})"

    def all_facts(table, complete, fact):
        # A known violation wins over another unknown; completeness only closes truth.
        return f"(CASE WHEN EXISTS (SELECT 1 FROM {table} f WHERE f.dish_id=d.id AND ({fact})=0) THEN 0 WHEN d.{complete}=1 AND EXISTS (SELECT 1 FROM {table} f WHERE f.dish_id=d.id) AND NOT EXISTS (SELECT 1 FROM {table} f WHERE f.dish_id=d.id AND ({fact}) IS NULL) THEN 1 ELSE NULL END)"

    def visit(node, depth=0):
        nonlocal nodes, leaves
        nodes += 1
        if depth > 6 or nodes > 60:
            raise UnsupportedPlan("Plan exceeds execution bound")
        if node.kind == "unsupported":
            raise UnsupportedPlan("Unresolved constraint slot")
        if node.kind == "not":
            return "(NOT " + visit(node.conditions[0], depth + 1) + ")"
        if node.kind != "condition":
            join = " AND " if node.kind == "all" else " OR "
            return "(" + join.join(visit(c, depth + 1) for c in node.conditions) + ")"
        c = node.condition
        leaf, leaves = leaves, leaves + 1
        values = [normalize_name(v) for v in c.values]
        clean = all(values) and len(set(values)) == len(values)
        if clean and values and c.field in {"ingredient", "technique"} and c.operator == "at_least" and c.number is not None and not 1 <= c.number <= len(values):
            raise UnsupportedPlan("Count must be from 1 to the number of named values")
        if leaf in unresolved:  # blank/duplicate/unresolved values: unknown, never a plan rejection
            return "NULL"
        if not clean:
            raise UnsupportedPlan("Empty or duplicate predicate values")
        if c.number is not None and not (c.field in {"chef_licence", "required_licence", "distance"} or (c.field in {"ingredient", "technique", "family"} and c.operator == "at_least") or (c.field == "technique" and c.operator == "has" and c.number == 1)):
            raise UnsupportedPlan("Numeric argument is not supported for this predicate")
        if c.field in {"ingredient", "technique"}:
            if not values:
                raise UnsupportedPlan("Empty membership values")
            table = "ingredients" if c.field == "ingredient" else "techniques"
            complete = "ingredients_complete" if c.field == "ingredient" else "techniques_complete"
            slots = ",".join(bind(v) for v in values)
            match = f"EXISTS (SELECT 1 FROM {table} f WHERE f.dish_id=d.id AND f.name IN ({slots}))"
            if c.operator == "has":
                return membership(match, f"d.{complete}")
            if c.operator == "not_has":
                # Closed world for a dish with complete lists or its own parsed section (a fact_spans
                # row, proposed or not: every span is source text located in the dish section). A
                # resolved term with no stored fact is absent. Extraction drops negated mentions (absent) and
                # keeps hedged ones apart (`hedged_mentions`): a hedged mention counts as present for the
                # exclusion, so the leaf is UNKNOWN (hedged_mention), never TRUE. Dishes without a section
                # row abstain, including sections that yielded no accepted fact. A dish holding only a
                # near spelling variant of the term abstains too (variant_unknown).
                section = "EXISTS (SELECT 1 FROM fact_spans s WHERE s.dish_id=d.id)" if sections else "0"
                near = variants.get(leaf)
                variant = f"EXISTS (SELECT 1 FROM {table} f WHERE f.dish_id=d.id AND f.name IN ({','.join(bind(v) for v in near)}))" if near else "0"
                hedge = f"EXISTS (SELECT 1 FROM hedged_mentions h WHERE h.dish_id=d.id AND h.kind='{c.field}' AND h.name IN ({','.join(bind(v) for v in values)}))" if hedged else "0"
                return f"(CASE WHEN {match} THEN 0 WHEN {hedge} THEN NULL WHEN {variant} THEN NULL WHEN d.{complete}=1 OR {section} THEN 1 ELSE NULL END)"
            if c.operator == "at_least" and c.number is not None:
                count = f"(SELECT COUNT(DISTINCT f.name) FROM {table} f WHERE f.dish_id=d.id AND f.name IN ({slots})) >= {bind(c.number)}"
                return membership(count, f"d.{complete}")
            if c.operator == "only":
                others = f"EXISTS (SELECT 1 FROM {table} f WHERE f.dish_id=d.id AND f.name NOT IN ({slots}))"
                return f"(CASE WHEN {others} THEN 0 WHEN d.{complete}=1 THEN {match} ELSE NULL END)"
            raise UnsupportedPlan("Unsupported membership operator")
        if c.field in {"restaurant", "planet", "chef"}:
            if c.operator != "has" or not values:
                raise UnsupportedPlan("Unsupported metadata predicate")
            return f"r.{c.field if c.field != 'restaurant' else 'name'} IN ({','.join(bind(v) for v in values)})"
        if c.field == "distance":
            if c.operator != "within" or len(values) != 1 or c.number is None:
                raise UnsupportedPlan("Invalid direct-distance predicate")
            return f"(SELECT z.distance<={bind(c.number)} FROM distances z WHERE z.origin={bind(values[0])} AND z.destination=r.planet)"
        if c.field in {"chef_licence", "required_licence"}:
            above_base = c.operator == "above_base"
            if c.operator not in {"at_least", "exact", "has", "above_base"} or (c.number is None) != above_base or len(values) > 1 or (above_base and not values):
                raise UnsupportedPlan("Invalid licence predicate")
            slot = bind(values[0]) if values else None
            threshold = f"> {base_grade(slot)}" if above_base else f"{'=' if c.operator == 'exact' else '>='} {bind(c.number)}"
            if c.field == "chef_licence":
                name = f"AND {licence_named('l.name', slot)}" if slot else ""
                match = f"EXISTS (SELECT 1 FROM licences l WHERE l.restaurant_id=r.id {name} AND l.grade {threshold})"
                return membership(match, "r.licences_complete")
            name = f"AND {licence_named('z.value', slot)}" if slot else ""
            applicable = f"FROM techniques t JOIN rules z ON z.kind='licence_requirement' AND z.subject=t.name WHERE t.dish_id=d.id {name}"
            match = f"EXISTS (SELECT 1 {applicable} AND z.grade {threshold})"
            # Exhaustive rule coverage cannot resolve a witnessed missing grade.
            uncertain = f"EXISTS (SELECT 1 {applicable} AND z.grade IS NULL)"
            complete = f"(d.techniques_complete=1 AND NOT EXISTS (SELECT 1 FROM techniques t WHERE t.dish_id=d.id AND NOT {coverage('licence_requirement', 't.name')}) AND NOT {uncertain})"
            return membership(match, complete)
        if c.field == "family" and values and (c.operator == "has" or (c.operator == "at_least" and c.number and len(values) == 1)):
            members = f"FROM techniques t JOIN rules z ON z.kind='family' AND z.subject=t.name WHERE t.dish_id=d.id AND z.value IN ({','.join(bind(v) for v in values)})"
            # DISTINCT: repeated facts or rules of one technique count once.
            match = f"EXISTS (SELECT 1 {members})" if c.operator == "has" else f"(SELECT COUNT(DISTINCT t.name) {members}) >= {bind(c.number)}"
            complete = f"(d.techniques_complete=1 AND NOT EXISTS (SELECT 1 FROM techniques t WHERE t.dish_id=d.id AND NOT {coverage('family', 't.name')}))"
            return membership(match, complete)
        if c.field == "dietary" and c.operator == "has" and len(values) == 1:
            # A menu mark, not an ingredient check: NULL without a legend for the order or a matched title.
            return f"(SELECT MAX(x.marked) FROM dietary x WHERE x.dish_id=d.id AND x.name={bind(values[0])})"
        if c.field == "known_quantities_legal" and c.operator == "has" and not values:
            # Only known regulated ingredients and reviewed quantities: not proof of legality.
            regulated = "SELECT 1 FROM ingredients f WHERE f.dish_id=d.id AND EXISTS (SELECT 1 FROM regulated_substances g WHERE g.name=f.name)"
            stated = "SELECT 1 FROM reviewed_quantities q WHERE q.dish_id=d.id AND q.name=f.name"
            limits = applicable_limits("f.name")
            violation = f"EXISTS ({stated} AND EXISTS (SELECT 1 {limits} AND {COMPARABLE} AND q.percent>r.limit_percent))"
            # A near spelling of a regulated name may be that substance: it blocks TRUE, never proves FALSE.
            near = ("SELECT 1 FROM ingredients f WHERE f.dish_id=d.id AND NOT EXISTS (SELECT 1 FROM regulated_substances g "
                    "WHERE g.name=f.name) AND EXISTS (SELECT 1 FROM regulated_substances g WHERE near_variant(f.name,g.name))")
            verified = (f"(NOT {unresolved_class('f.name')} AND EXISTS (SELECT 1 {limits}) AND "
                        f"EXISTS ({stated} AND NOT EXISTS (SELECT 1 {limits} AND NOT {COMPARABLE})))")
            return (f"(CASE WHEN EXISTS ({regulated} AND {violation}) THEN 0 WHEN EXISTS ({regulated}) AND NOT EXISTS "
                    f"({regulated} AND NOT {verified}) AND NOT EXISTS ({near}) THEN 1 ELSE NULL END)")
        if c.field == "chef_licensed" and c.operator == "has" and not values:
            def same_class(column):
                return f"({column}=z.value OR EXISTS (SELECT 1 FROM rules a WHERE a.kind='licence_alias' AND ((a.subject={column} AND a.value=z.value) OR (a.subject=z.value AND a.value={column}))))"

            # Open world: only a grade the restaurant states can prove a shortfall. The code's base
            # grants (`licence_categories`) can only satisfy a requirement, and stay out of `chef_licence`.
            stated = f"SELECT 1 FROM licences l WHERE l.restaurant_id=r.id AND {same_class('l.name')}"
            sufficient = f"(EXISTS ({stated} AND l.grade>=z.grade) OR EXISTS (SELECT 1 FROM licence_categories b WHERE {same_class('b.name')} AND b.base_grade>=z.grade))"
            required = "z.kind='licence_requirement' AND z.subject=f.name"
            # A shortfall needs a stated lower grade and no ungraded statement of the same class (NULL grade is unknown).
            lower = f"SELECT 1 FROM licences l WHERE l.restaurant_id=r.id AND {same_class('l.name')} AND l.grade IS NOT NULL AND l.grade<z.grade"
            ungraded = f"SELECT 1 FROM licences l WHERE l.restaurant_id=r.id AND {same_class('l.name')} AND l.grade IS NULL"
            violation = f"EXISTS (SELECT 1 FROM rules z WHERE {required} AND z.grade IS NOT NULL AND z.value!='' AND EXISTS ({lower}) AND NOT EXISTS ({ungraded}) AND NOT {sufficient})"
            uncertain = f"EXISTS (SELECT 1 FROM rules z WHERE {required} AND (z.grade IS NULL OR z.value IS NULL OR z.value='' OR NOT {sufficient}))"
            fact = f"CASE WHEN {violation} THEN 0 WHEN NOT {coverage('licence_requirement', 'f.name')} OR NOT EXISTS (SELECT 1 FROM rules z WHERE {required}) OR {uncertain} THEN NULL ELSE 1 END"
            return all_facts("techniques", "techniques_complete", fact)
        raise UnsupportedPlan("Unsupported field and operator pair or value count")

    expression = visit(plan.root)
    return "SELECT c.id,c.name,d.quote,d.ingredients_complete,d.techniques_complete,r.licences_complete,r.source,r.source_sha256,r.quote AS restaurant_quote,(" + expression + ") AS truth FROM canonical_dishes c LEFT JOIN dishes d ON d.id=c.id LEFT JOIN restaurants r ON d.restaurant_id=r.id ORDER BY c.id", parameters


def reject_manual_author(node, vocabulary):
    """A planner reading of the manual's author as a restaurant or chef, unless the store has one so named."""
    author, leaf = normalize_name(MANUAL_AUTHOR), node.condition
    if leaf and leaf.field in {"restaurant", "chef"} and author in map(normalize_name, leaf.values) and author not in vocabulary[f"{leaf.field}s"]:
        raise UnsupportedPlan("The manual author is not a restaurant or chef")
    for child in node.conditions:
        reject_manual_author(child, vocabulary)


def require_base_grades(connection, node):
    """`above_base` compares with a grade the code states; a class without one cannot be answered."""
    leaf = node.condition
    if leaf and leaf.operator == "above_base":
        for value in leaf.values:
            if connection.execute(f"SELECT {base_grade('?1')}", (normalize_name(value),)).fetchone()[0] is None:
                raise MissingBaseGrade("No base grade is stored for this licence name")
    for child in node.conditions:
        require_base_grades(connection, child)


def execute_plan(connection, plan: QueryPlan, *, config=None) -> dict:
    from hackapizza.qa.evidence import collect_evidence
    from hackapizza.qa.resolve import is_near_variant, resolution_policy, resolve_plan, store_vocabulary

    if not plan.supported:
        raise UnsupportedPlan("Unsupported or missing plan")
    if plan.root is None:
        raise UnsupportedPlan("Supported plan has no root node")
    policy = unknown_policy(config)
    connection.create_function("near_variant", 2, is_near_variant, deterministic=True)
    vocabulary = store_vocabulary(connection)
    reject_manual_author(plan.root, vocabulary)
    plan, unresolved, resolution = resolve_plan(canonicalise_plan(plan), vocabulary, resolution_policy(config))
    variants = {record["leaf"]: record["variant_unknown"] for record in resolution if record.get("variant_unknown")}
    sections = connection.execute("SELECT 1 FROM sqlite_master WHERE name='fact_spans'").fetchone() is not None
    hedged = connection.execute("SELECT 1 FROM sqlite_master WHERE name='hedged_mentions'").fetchone() is not None
    sql, parameters = compile_plan(plan, unresolved=unresolved, sections=sections, variants=variants, hedged=hedged)
    require_base_grades(connection, plan.root)
    rows = [dict(row) for row in connection.execute(sql, parameters)]
    ids = [row["id"] for row in rows if row["truth"] == 1]
    excluded = [row["id"] for row in rows if row["truth"] == 0]
    unresolved_ids = [row["id"] for row in rows if row["truth"] is None]
    metadata = dict(connection.execute("SELECT key,value FROM metadata"))
    diagnostics = []
    if metadata.get("universe_complete") != "1":
        diagnostics.append("canonical_universe_not_provided")
    unknown = {"policy": policy, "predicted": "root TRUE only", "unknown_ids": unresolved_ids,
               "lower_bound": len(ids), "upper_bound": len(ids) + len(unresolved_ids)}
    return {"ids": ids, "excluded_ids": excluded, "unresolved_ids": unresolved_ids, "unknown_ids": unresolved_ids,
            "unknown_policy": policy, "unknown": unknown,
            "status": "partial" if unresolved_ids or diagnostics else "complete",
            "diagnostics": diagnostics, "resolution": resolution,
            "evidence": collect_evidence(connection, plan, rows, unresolved=unresolved, sections=sections, resolution=resolution, unknown_policy=policy, hedged=hedged),
            "sql_template": sql, "parameters": parameters}
