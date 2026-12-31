"""Trace predicate truth to menu facts, rule statements and direct matrix cells."""
import json

from hackapizza.entities import normalize_name


def collect_evidence(connection, plan, rows, *, unresolved=frozenset(), sections=True, resolution=(), unknown_policy=None, hedged=False):
    from hackapizza.qa.plan import COMPARABLE, QueryPlan, applicable_limits, compile_plan, unresolved_class

    leaves = []

    def walk(node):
        if node.kind == "condition":
            leaves.append(node)
        else:
            for child in node.conditions:
                walk(child)

    walk(plan.root)
    variants = {record["leaf"]: record["variant_unknown"] for record in resolution if record.get("variant_unknown")}
    evaluations = []
    for ordinal, leaf in enumerate(leaves):
        sql, params = compile_plan(QueryPlan(supported=True, root=leaf), unresolved={0} if ordinal in unresolved else (), sections=sections, variants={0: variants[ordinal]} if ordinal in variants else None, hedged=hedged)
        evaluations.append((leaf.condition.model_dump(), {r["id"]: r["truth"] for r in connection.execute(sql, params)}))

    def fact(kind, record, source=None, source_hash=None):
        result = {"kind": kind, **dict(record)}
        result.setdefault("source", source)
        result.setdefault("source_sha256", source_hash)
        locations = connection.execute("SELECT locations FROM source_locations WHERE source=? AND source_sha256=? AND quote=?", (result["source"], result["source_sha256"], result.get("quote"))).fetchone()
        result["locations"] = json.loads(locations[0]) if locations else []
        if not locations:
            result["provenance_diagnostic"] = "source_location_unavailable"
        return result

    def regulated(dish_id, name):
        """One regulated ingredient: its reviewed quantities, the code's limits and what is missing."""
        quantities = [fact("reviewed_quantity", r) for r in connection.execute("SELECT * FROM reviewed_quantities WHERE dish_id=? AND name=?", (dish_id, name))]
        limits = [fact("quantity_limit", r) for r in connection.execute(f"SELECT r.* {applicable_limits('?1')}", (name,))]
        missing = []
        if connection.execute(f"SELECT {unresolved_class('?1')}", (name,)).fetchone()[0]:
            missing.append("substance_class_unresolved")
        if not limits:
            missing.append("limit_missing")
        if not quantities:
            missing.append("quantity_missing")
        elif not connection.execute(f"SELECT EXISTS (SELECT 1 FROM reviewed_quantities q WHERE q.dish_id=?2 AND q.name=?1 AND NOT EXISTS (SELECT 1 {applicable_limits('?1')} AND NOT {COMPARABLE}))", (name, dish_id)).fetchone()[0]:
            missing.append("basis_not_comparable")
        return {"name": name, "substance": [fact("regulated_substance", r) for r in connection.execute("SELECT * FROM regulated_substances WHERE name=?", (name,))],
                "quantities": quantities, "limits": limits, "missing": missing}

    for row in rows:
        row["outcome"] = {1: "true", 0: "false", None: "unknown"}[row["truth"]]
        row["unknown_policy"] = unknown_policy
        row["predicted"] = row["truth"] == 1  # unknown_policy true_only: UNKNOWN is never predicted
        row["predicates"] = [{"condition": c, "truth": values[row["id"]], "diagnostic": "missing_or_incomplete_facts_rules_scope_units_or_coverage" if values[row["id"]] is None else None} for c, values in evaluations]
        for ordinal, predicate in enumerate(row["predicates"]):
            condition = predicate["condition"]
            if ordinal in unresolved:
                predicate["diagnostic"] = "entity_unresolved"
            elif condition["field"] == "family" and condition["operator"] == "at_least":
                predicate["counted_techniques"] = [r[0] for r in connection.execute("SELECT DISTINCT t.name FROM techniques t JOIN rules z ON z.kind='family' AND z.subject=t.name WHERE t.dish_id=? AND z.value=? ORDER BY t.name", (row["id"], normalize_name(condition["values"][0])))]
            if condition["field"] in {"ingredient", "technique"} and condition["operator"] == "not_has":
                # A "section" is a fact_spans row for the dish: a source-text span of an accepted term,
                # whether or not the provider proposed it (proposed spans are still located in the dish's
                # own text). A parsed section that yielded no accepted fact leaves no row and abstains.
                kind = condition["field"]
                spans = connection.execute("SELECT source, COUNT(*), COALESCE(SUM(proposed),0) FROM fact_spans WHERE dish_id=? GROUP BY source", (row["id"],)).fetchall() if sections else []
                complete = row["ingredients_complete" if kind == "ingredient" else "techniques_complete"] == 1
                predicate["closed_world_section"] = bool(spans)
                predicate["closed_world_basis"] = {
                    "complete_list": complete, "section_spans": sum(r[1] for r in spans), "proposed_spans": sum(r[2] for r in spans),
                    "span_sources": sorted(r[0] for r in spans),
                    "branch": "complete_list" if complete else "section_spans" if spans else "none"}
                if ordinal in variants:
                    present = sorted(r[0] for r in connection.execute(f"SELECT name FROM {'ingredients' if kind == 'ingredient' else 'techniques'} WHERE dish_id=? AND name IN ({','.join('?' * len(variants[ordinal]))})", (row["id"], *variants[ordinal])))
                    predicate["variant_unknown"] = {"terms": variants[ordinal], "present": present}
                    if present and predicate["truth"] is None and predicate["diagnostic"] != "entity_unresolved":
                        predicate["diagnostic"] = "variant_unknown"
                if hedged and ordinal not in unresolved and condition["values"]:
                    mentioned = sorted(r[0] for r in connection.execute(f"SELECT DISTINCT name FROM hedged_mentions WHERE dish_id=? AND kind=? AND name IN ({','.join('?' * len(condition['values']))})", (row["id"], kind, *condition["values"])))
                    if mentioned:
                        predicate["hedged_mention"] = {"terms": mentioned}
                        if predicate["truth"] is None:
                            predicate["diagnostic"] = "hedged_mention"
        row["diagnostics"] = []
        if row["quote"] is None:
            row["diagnostics"].append("canonical_dish_not_extracted")
        facts = []
        if row["quote"] is not None:
            facts.append(fact("dish", {"quote": row["quote"], "ingredients_complete": row["ingredients_complete"], "techniques_complete": row["techniques_complete"]}, row["source"], row["source_sha256"]))
            facts.append(fact("restaurant", {"quote": row["restaurant_quote"], "licences_complete": row["licences_complete"]}, row["source"], row["source_sha256"]))
        subjects = set()
        for table in ("ingredients", "techniques"):
            for record in connection.execute(f"SELECT * FROM {table} WHERE dish_id=?", (row["id"],)):
                subjects.add(record["name"])
                facts.append(fact(table, record, row["source"], row["source_sha256"]))
        if hedged:
            for record in connection.execute("SELECT * FROM hedged_mentions WHERE dish_id=?", (row["id"],)):
                subjects.add(record["name"])
                facts.append({"kind": "hedged_mention", **dict(record)})
        for record in connection.execute("SELECT l.* FROM licences l JOIN dishes d ON l.restaurant_id=d.restaurant_id WHERE d.id=?", (row["id"],)):
            subjects.add(record["name"])
            facts.append(fact("licence", record, row["source"], row["source_sha256"]))
        for record in connection.execute("SELECT * FROM dietary WHERE dish_id=?", (row["id"],)):
            facts.append(fact("dietary", {**dict(record), "basis": "menu_mark"}, row["source"], row["source_sha256"]))
            facts.append(fact("dietary_legend", {"name": record["name"], "quote": record["legend"]}, row["source"], row["source_sha256"]))
        for condition, _ in evaluations:
            subjects.update(normalize_name(v) for v in condition["values"])
            if condition["field"] == "distance":
                for record in connection.execute("SELECT z.* FROM distance_evidence z JOIN restaurants r ON z.destination=r.planet JOIN dishes d ON d.restaurant_id=r.id WHERE d.id=? AND z.origin=?", (row["id"], normalize_name(condition["values"][0]))):
                    evidence = {"kind": "distance", **dict(record)}
                    evidence["locations"] = json.loads(evidence["locations"])
                    if not evidence["source_sha256"]:
                        evidence["provenance_diagnostic"] = "matrix_source_hash_unavailable"
                    facts.append(evidence)
        rules = list(connection.execute("SELECT * FROM rules"))
        techniques = {f["name"] for f in facts if f["kind"] == "techniques"}
        held_licences = {f["name"] for f in facts if f["kind"] == "licence"}
        required_licences = {r["value"] for r in rules if r["kind"] == "licence_requirement" and r["subject"] in techniques}
        alias_pairs = set()
        base = []
        checks_chef = any(condition["field"] == "chef_licensed" for condition, _ in evaluations)
        above_base = {normalize_name(v) for condition, _ in evaluations if condition["operator"] == "above_base" for v in condition["values"]}
        if checks_chef or above_base:
            base = list(connection.execute("SELECT name,base_grade,base_source,base_source_sha256,base_quote FROM licence_categories WHERE base_grade IS NOT NULL"))
        for condition, _ in evaluations:
            values = {normalize_name(v) for v in condition["values"]}
            if condition["field"] == "chef_licensed":
                for required in required_licences:
                    for held in held_licences | {b["name"] for b in base}:
                        alias_pairs.update(((required, held), (held, required)))
            elif condition["field"] == "chef_licence":
                alias_pairs.update((value, held) for value in values for held in held_licences)
            elif condition["field"] == "required_licence":
                alias_pairs.update((value, required) for value in values for required in required_licences)
            if condition["operator"] == "above_base":
                alias_pairs.update((value, b["name"]) for value in values for b in base)
        # Match the alias directions supported by SQL, without implying transitive truth.
        for table, records in (("rules", rules), ("coverage", connection.execute("SELECT * FROM coverage"))):
            for record in records:
                applicable = record["subject"] in subjects
                if record["kind"] == "licence_alias":
                    applicable = table == "rules" and (record["subject"], record["value"]) in alias_pairs
                if applicable:
                    item = fact(table, record)
                    item["record_type"] = table
                    facts.append(item)
        # Base grants the code gives every chef, for the classes compared with them or required by this dish.
        aliases = {(r["subject"], r["value"]) for r in rules if r["kind"] == "licence_alias"}
        for b in base:
            classes = above_base | (required_licences if checks_chef else set())
            if any(b["name"] == name or {(name, b["name"]), (b["name"], name)} & aliases for name in classes):
                facts.append(fact("base_licence", {"name": b["name"], "grade": b["base_grade"], "quote": b["base_quote"]},
                                  b["base_source"], b["base_source_sha256"]))
        # Deduplication affects presentation only; SQL truth uses existential/distinct facts.
        row["facts"] = list({json.dumps(item, sort_keys=True): item for item in facts}.values())
        for predicate in row["predicates"]:
            if predicate["condition"]["field"] == "known_quantities_legal":
                predicate["scope"] = "only known regulated ingredients are checked; not proof of legality"
                predicate["regulated_ingredients"] = [regulated(row["id"], name) for name, in connection.execute(
                    "SELECT DISTINCT f.name FROM ingredients f JOIN regulated_substances g ON g.name=f.name WHERE f.dish_id=? ORDER BY f.name", (row["id"],)).fetchall()]
                predicate["unresolved_ingredients"] = [dict(r) for r in connection.execute(
                    "SELECT DISTINCT f.name,g.name AS near_substance FROM ingredients f JOIN regulated_substances g ON near_variant(f.name,g.name) "
                    "WHERE f.dish_id=? AND NOT EXISTS (SELECT 1 FROM regulated_substances x WHERE x.name=f.name) ORDER BY 1,2", (row["id"],))]
            if predicate["truth"] is not None:
                continue
            field = predicate["condition"]["field"]
            missing = list(row["diagnostics"])
            if predicate["diagnostic"] in {"entity_unresolved", "variant_unknown", "hedged_mention"}:
                missing.append(predicate["diagnostic"])
            for name, flag in (("ingredients", "ingredients_complete"), ("techniques", "techniques_complete"), ("licences", "licences_complete")):
                if row[flag] != 1:
                    missing.append(f"{name}_incomplete")
            if field == "known_quantities_legal":
                if not predicate["regulated_ingredients"]:
                    missing.append("no_regulated_ingredient")
                missing.extend(f"near_spelling:{entry['name']}" for entry in predicate["unresolved_ingredients"])
                missing.extend(f"{item}:{entry['name']}" for entry in predicate["regulated_ingredients"] for item in entry["missing"])
            if field == "distance":
                missing.append("direct_matrix_entry_or_planet_missing")
            if field == "dietary":
                missing.append("menu_legend_or_dish_title_missing")
            predicate["unknown_facts"] = sorted(set(missing)) or ["rule_or_metadata_coverage_unresolved"]
    return rows
