"""Bounded plans compile to parameterized SELECT predicates, never model SQL."""
from typing import Literal
from pydantic import Field, model_validator
from hackapizza.entities import normalize_name
from hackapizza.extract.schema import StrictModel


class Condition(StrictModel):
    field: Literal["ingredient", "technique", "restaurant", "planet", "chef", "chef_licence", "required_licence", "family", "distance", "dietary", "legal_quantities", "chef_licensed"]
    operator: Literal["has", "not_has", "only", "at_least", "exact", "within"] = "has"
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
        elif self.condition is not None or not self.conditions or (self.kind == "not" and len(self.conditions) != 1):
            raise ValueError("Boolean node requires children")
        return self


class QueryPlan(StrictModel):
    supported: bool
    reason: str = ""
    root: Node | None = None


class UnsupportedPlan(ValueError):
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


def compile_plan(plan: QueryPlan):
    """Project SQL TRUE/FALSE/NULL for every canonical dish; never filter early."""
    if not plan.supported or plan.root is None:
        raise UnsupportedPlan("Unsupported or missing plan")
    parameters = []
    nodes = 0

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
        nonlocal nodes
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
        values = [normalize_name(v) for v in c.values]
        if any(not value for value in values) or len(set(values)) != len(values):
            raise UnsupportedPlan("Empty or duplicate predicate values")
        if c.number is not None and not (c.field in {"chef_licence", "required_licence", "distance"} or (c.field in {"ingredient", "technique"} and c.operator == "at_least") or (c.field == "technique" and c.operator == "has")):
            raise UnsupportedPlan("Numeric argument is not supported for this predicate")
        if c.field in {"ingredient", "technique"}:
            if not values:
                raise UnsupportedPlan("Empty membership values")
            table = "ingredients" if c.field == "ingredient" else "techniques"
            complete = "ingredients_complete" if c.field == "ingredient" else "techniques_complete"
            slots = ",".join(bind(v) for v in values)
            match = f"EXISTS (SELECT 1 FROM {table} f WHERE f.dish_id=d.id AND f.name IN ({slots}))"
            if c.operator == "has":
                if c.number not in {None, 1}:
                    if table != "techniques" or len(values) != 1 or c.number == 0:
                        raise UnsupportedPlan("Multiplicity only supported for a single technique")
                    match = f"EXISTS (SELECT 1 FROM techniques f WHERE f.dish_id=d.id AND f.name IN ({slots}) AND f.count >= {bind(c.number)})"
                return membership(match, f"d.{complete}")
            if c.operator == "not_has":
                return f"(NOT {membership(match, f'd.{complete}')})"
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
            if c.operator not in {"at_least", "exact", "has"} or c.number is None or len(values) > 1:
                raise UnsupportedPlan("Invalid licence predicate")
            comparison = "=" if c.operator == "exact" else ">="
            if c.field == "chef_licence":
                slot = bind(values[0]) if values else None
                name = f"AND (l.name={slot} OR l.name IN (SELECT value FROM rules WHERE kind='licence_alias' AND subject={slot}))" if slot else ""
                match = f"EXISTS (SELECT 1 FROM licences l WHERE l.restaurant_id=r.id {name} AND l.grade {comparison} {bind(c.number)})"
                return membership(match, "r.licences_complete")
            slot = bind(values[0]) if values else None
            name = f"AND (z.value={slot} OR z.value IN (SELECT value FROM rules WHERE kind='licence_alias' AND subject={slot}))" if slot else ""
            applicable = f"FROM techniques t JOIN rules z ON z.kind='licence_requirement' AND z.subject=t.name WHERE t.dish_id=d.id {name}"
            match = f"EXISTS (SELECT 1 {applicable} AND z.grade {comparison} {bind(c.number)})"
            # Exhaustive rule coverage cannot resolve a witnessed missing grade.
            uncertain = f"EXISTS (SELECT 1 {applicable} AND z.grade IS NULL)"
            complete = f"(d.techniques_complete=1 AND NOT EXISTS (SELECT 1 FROM techniques t WHERE t.dish_id=d.id AND NOT {coverage('licence_requirement', 't.name')}) AND NOT {uncertain})"
            return membership(match, complete)
        if c.field == "family" and c.operator == "has" and values:
            match = f"EXISTS (SELECT 1 FROM techniques t JOIN rules z ON z.kind='family' AND z.subject=t.name WHERE t.dish_id=d.id AND z.value IN ({','.join(bind(v) for v in values)}))"
            complete = f"(d.techniques_complete=1 AND NOT EXISTS (SELECT 1 FROM techniques t WHERE t.dish_id=d.id AND NOT {coverage('family', 't.name')}))"
            return membership(match, complete)
        if c.field == "dietary" and c.operator == "has" and len(values) == 1:
            match = f"EXISTS (SELECT 1 FROM dietary x WHERE x.dish_id=d.id AND x.name={bind(values[0])})"
            return membership(match, "0")
        if c.field == "legal_quantities" and c.operator == "has" and not values:
            applicable = "z.kind='ingredient_limit' AND z.subject=f.name"
            compatible = "z.value='dish' AND z.unit=f.unit AND z.amount IS NOT NULL"
            violation = f"EXISTS (SELECT 1 FROM rules z WHERE {applicable} AND {compatible} AND f.quantity>z.amount)"
            uncertain = f"EXISTS (SELECT 1 FROM rules z WHERE {applicable} AND (z.value IS NULL OR z.value!='dish' OR z.unit IS NULL OR z.unit!=f.unit OR z.amount IS NULL))"
            known_limit = f"EXISTS (SELECT 1 FROM rules z WHERE {applicable} AND {compatible})"
            fact = f"CASE WHEN {violation} THEN 0 WHEN f.quantity IS NULL OR f.unit IS NULL OR NOT {coverage('ingredient_limit', 'f.name')} OR NOT {known_limit} OR {uncertain} THEN NULL ELSE 1 END"
            return all_facts("ingredients", "ingredients_complete", fact)
        if c.field == "chef_licensed" and c.operator == "has" and not values:
            sufficient = "EXISTS (SELECT 1 FROM licences l WHERE l.restaurant_id=r.id AND (l.name=z.value OR EXISTS (SELECT 1 FROM rules a WHERE a.kind='licence_alias' AND ((a.subject=l.name AND a.value=z.value) OR (a.subject=z.value AND a.value=l.name)))) AND l.grade>=z.grade)"
            required = "z.kind='licence_requirement' AND z.subject=f.name"
            violation = f"EXISTS (SELECT 1 FROM rules z WHERE {required} AND z.grade IS NOT NULL AND z.value!='' AND r.licences_complete=1 AND NOT {sufficient})"
            uncertain = f"EXISTS (SELECT 1 FROM rules z WHERE {required} AND (z.grade IS NULL OR z.value IS NULL OR z.value='' OR NOT {sufficient}))"
            fact = f"CASE WHEN {violation} THEN 0 WHEN NOT {coverage('licence_requirement', 'f.name')} OR NOT EXISTS (SELECT 1 FROM rules z WHERE {required}) OR {uncertain} THEN NULL ELSE 1 END"
            return all_facts("techniques", "techniques_complete", fact)
        raise UnsupportedPlan("Unsupported predicate")

    expression = visit(plan.root)
    return "SELECT c.id,c.name,d.quote,d.ingredients_complete,d.techniques_complete,r.licences_complete,r.source,r.source_sha256,r.quote AS restaurant_quote,(" + expression + ") AS truth FROM canonical_dishes c LEFT JOIN dishes d ON d.id=c.id LEFT JOIN restaurants r ON d.restaurant_id=r.id ORDER BY c.id", parameters


def execute_plan(connection, plan: QueryPlan) -> dict:
    from hackapizza.qa.evidence import collect_evidence

    sql, parameters = compile_plan(plan)
    rows = [dict(row) for row in connection.execute(sql, parameters)]
    ids = [row["id"] for row in rows if row["truth"] == 1]
    excluded = [row["id"] for row in rows if row["truth"] == 0]
    unresolved = [row["id"] for row in rows if row["truth"] is None]
    metadata = dict(connection.execute("SELECT key,value FROM metadata"))
    diagnostics = []
    if metadata.get("universe_complete") != "1":
        diagnostics.append("canonical_universe_not_provided")
    return {"ids": ids, "excluded_ids": excluded, "unresolved_ids": unresolved,
            "status": "partial" if unresolved or diagnostics else "complete",
            "diagnostics": diagnostics, "evidence": collect_evidence(connection, plan, rows),
            "sql_template": sql, "parameters": parameters}
