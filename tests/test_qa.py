import tempfile
import unittest
from pathlib import Path
from test_store import dataset as store_dataset
from hackapizza.qa.plan import QueryPlan, UnsupportedPlan, compile_plan, execute_plan
from hackapizza.qa.pipeline import answer_structured
from hackapizza.qa.retrieval import retrieve
from hackapizza.llm import LLMResult
from hackapizza.store.sqlite import build_store, connect_readonly


def dataset():
    """Store fixture whose vocabulary also names ingredients no dish uses."""
    data = store_dataset()
    data["vocabulary"] = {"terms": [{"kind": "ingredient", "name": name} for name in ("B", "missing")]}
    return data


def condition(field, operator="has", values=None, number=None):
    return {"kind": "condition", "condition": {"field": field, "operator": operator, "values": values or [], "number": number}}


def plan(node):
    return QueryPlan.model_validate({"supported": True, "root": node})


class RecordedGateway:
    config = {"default_chat_model": "fixture-model", "models": {"fixture-model": {"reasoning_effort": "minimal"}}}

    def invoke(self, request, **kwargs):
        import json
        response = {"supported": True, "root": condition("ingredient", values=["A"])}
        return LLMResult({"choices": [{"message": {"content": json.dumps(response)}}]}, {"cache_hit": True, "cost_usd": "0"})


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "s.sqlite"
        build_store(dataset(), {("Asgard", "Asgard"): 0, ("Asgard", "Namecc"): 10}, path)
        self.db = connect_readonly(path)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def ids(self, node):
        return execute_plan(self.db, plan(node))["ids"]

    def test_negation_does_not_treat_unknown_as_absent(self):
        self.assertEqual(self.ids(condition("ingredient", "not_has", ["B"])), [1])
        self.assertEqual(self.ids(condition("ingredient", "not_has", ["A"])), [])

    def test_boolean_and_direct_inclusive_distance(self):
        node = {"kind": "all", "conditions": [condition("distance", "within", ["Asgard"], 0), {"kind": "any", "conditions": [condition("ingredient", values=["A"]), condition("ingredient", values=["B"])]}]}
        self.assertEqual(self.ids(node), [1])

    def test_licence_required_not_chef_grade_family_and_multiplicity(self):
        self.assertEqual(self.ids(condition("required_licence", "exact", ["Q"], 2)), [1])
        self.assertEqual(self.ids(condition("chef_licence", "exact", ["Q"], 2)), [])
        self.assertEqual(self.ids(condition("family", values=["taglio"])), [1])
        self.assertEqual(self.ids(condition("technique", values=["T"], number=1)), [1])
        for number in (0, 2, 3):  # repeated use of one technique is not offered
            with self.assertRaises(UnsupportedPlan):
                self.ids(condition("technique", values=["T"], number=number))

    def test_quantity_and_chef_compliance_require_positive_rules(self):
        self.assertEqual(self.ids(condition("known_quantities_legal")), [1])
        self.assertEqual(self.ids(condition("chef_licensed")), [1])

    def test_sql_injection_remains_a_bound_value(self):
        value = "x'); DROP TABLE dishes; --"
        sql, params = compile_plan(plan(condition("ingredient", values=[value])))
        self.assertNotIn(value, sql)
        self.assertEqual(len(params), 1)
        self.assertEqual(self.ids(condition("ingredient", values=[value])), [])
        self.assertEqual(self.db.execute("SELECT count(*) FROM dishes").fetchone()[0], 2)

    def test_unsupported_arguments_are_not_silently_dropped(self):
        for node in [condition("planet", "not_has", ["Asgard"]), condition("ingredient", "has", ["A"], 2), condition("ingredient", "only", ["A"], 2), condition("family", values=["taglio"], number=3)]:
            with self.assertRaises(UnsupportedPlan):
                self.ids(node)

    def test_only_and_distinct_count(self):
        self.assertEqual(self.ids(condition("ingredient", "only", ["A"])), [1])
        self.assertEqual(self.ids(condition("ingredient", "at_least", ["A", "B"], 2)), [])
        self.assertEqual(self.ids(condition("ingredient", "at_least", ["A", "B"], 1)), [1])

    def test_recorded_offline_planner(self):
        result = answer_structured("synthetic question", self.db, RecordedGateway())
        self.assertEqual(result["ids"], [1])
        self.assertTrue(result["calls"][0]["cache_hit"])

    def test_rrf_can_promote_exact_terms_over_vector_only(self):
        index = {"chunks": [{"text": "alpha"}, {"text": "beta beta"}], "vectors": [[0.9, 0.1], [0.1, 0.9]]}
        self.assertEqual(retrieve(index, "beta", [1, 0], top_k=1)[0]["text"], "alpha")
        self.assertEqual(len(retrieve(index, "beta", [1, 0], hybrid=True)), 2)


class SafetyRegressionTests(unittest.TestCase):
    def execute(self, node, data=None, distances=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "store.sqlite"
            build_store(data or dataset(), distances or {}, path)
            with connect_readonly(path) as db:
                return execute_plan(db, plan(node))

    def test_unknown_and_proven_empty_are_distinct(self):
        node = condition("ingredient", "not_has", ["A"])
        result = self.execute(node)
        self.assertEqual(result["ids"], [])
        self.assertEqual(result["excluded_ids"], [1])
        self.assertEqual(result["unresolved_ids"], [2])
        self.assertEqual(result["status"], "partial")
        data = dataset()
        data["menus"][0]["value"]["dishes"][1]["ingredients_complete"] = True
        result = self.execute(condition("ingredient", values=["B"]), data)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["unresolved_ids"], [])
        self.assertEqual(result["excluded_ids"], [1, 2])

    def test_missing_canonical_dish_and_missing_universe_are_partial(self):
        data = dataset()
        data["canonical_dishes"]["Not extracted"] = 3
        result = self.execute(condition("ingredient", values=["A"]), data)
        self.assertEqual(result["ids"], [1])
        self.assertEqual(result["unresolved_ids"], [2, 3])
        self.assertIn("canonical_dish_not_extracted", result["evidence"][2]["diagnostics"])
        del data["canonical_dishes"]
        result = self.execute(condition("planet", values=["Asgard"]), data)
        self.assertEqual(result["status"], "partial")
        self.assertIn("canonical_universe_not_provided", result["diagnostics"])

    def test_sql_three_valued_nested_boolean_and_not(self):
        unknown = condition("ingredient", values=["missing"])
        true = condition("planet", values=["Asgard"])
        false = {"kind": "not", "conditions": [true]}  # resolvable value, proven false for both dishes
        cases = [
            ({"kind": "any", "conditions": [unknown, true]}, [1, 2], []),
            ({"kind": "all", "conditions": [unknown, false]}, [], []),
            ({"kind": "any", "conditions": [unknown, false]}, [], [2]),
            ({"kind": "all", "conditions": [unknown, true]}, [], [2]),
            ({"kind": "not", "conditions": [unknown]}, [1], [2]),
            ({"kind": "not", "conditions": [{"kind": "any", "conditions": [unknown, false]}]}, [1], [2]),
        ]
        for node, ids, unresolved in cases:
            with self.subTest(node=node):
                result = self.execute(node)
                self.assertEqual(result["ids"], ids)
                self.assertEqual(result["unresolved_ids"], unresolved)

    def test_family_at_least_counts_distinct_techniques_of_one_category(self):
        first, second, other = "cottura sottovuoto bioma sintetico", "cottura sottovuoto pulsar magnetica", "taglio sinaptico biomimetico"
        categories = {first: "sottovuoto", second: "sottovuoto", other: "taglio"}

        def run(names, number=2, complete=True, covered=categories, negate=False):
            data = dataset()
            dish = data["menus"][0]["value"]["dishes"][0]
            dish["techniques"] = [{"name": name, "count": 2, "quote": "q"} for name in names]
            dish["techniques_complete"] = complete
            data["rules"][0]["value"] = {
                "coverage": [{"kind": "family", "subject": name, "quote": "q"} for name in covered],
                "rules": [{"kind": "family", "subject": name, "value": value, "grade": None, "amount": None, "unit": None, "quote": f"{name}: {value}"}
                          for name, value in categories.items()] * 2}
            node = condition("family", "at_least", ["sottovuoto"], number)
            return self.execute({"kind": "not", "conditions": [node]} if negate else node, data)

        cases = [
            (([first, second],), {}, "true"),
            (([first, second],), {"complete": False}, "true"),
            (([first, other],), {"number": 1}, "true"),
            (([first, first.upper(), other],), {}, "false"),  # one technique, repeated: counts once
            (([first, second],), {"number": 3}, "false"),
            (([first, other],), {"complete": False}, "unknown"),
            (([first, other],), {"covered": [first]}, "unknown"),
        ]
        negated = {"true": "false", "false": "true", "unknown": "unknown"}
        for args, kwargs, outcome in cases:
            with self.subTest(args=args, kwargs=kwargs):
                self.assertEqual(run(*args, **kwargs)["evidence"][0]["outcome"], outcome)
                self.assertEqual(run(*args, **kwargs, negate=True)["evidence"][0]["outcome"], negated[outcome])
        row = run([first, second, other])["evidence"][0]
        self.assertEqual(row["predicates"][0]["counted_techniques"], [first, second])
        self.assertLessEqual({f"{first}: sottovuoto", f"{second}: sottovuoto"}, {f["quote"] for f in row["facts"] if f["kind"] == "family"})

    def test_family_at_least_needs_one_category_and_a_positive_number(self):
        for values, number in ((["taglio"], None), (["taglio"], 0), (["taglio", "impasto"], 2), ([], 1)):
            data = dataset()
            data["rules"][0]["value"]["rules"].append(dict(data["rules"][0]["value"]["rules"][0], value="impasto"))
            with self.subTest(values=values, number=number), self.assertRaises(UnsupportedPlan):
                self.execute(condition("family", "at_least", values, number), data)

    def test_or_branch_legal_unknown_does_not_veto_independent_true(self):
        data = dataset()
        data["rules"] = []
        result = self.execute({"kind": "any", "conditions": [condition("planet", values=["Asgard"]), condition("known_quantities_legal")]}, data)
        self.assertEqual(result["ids"], [1, 2])
        self.assertEqual(result["status"], "complete")

    def test_required_licence_unknown_grade_survives_complete_coverage_and_not(self):
        for operator in ("exact", "at_least", "has"):
            for values in (["Q"], []):
                with self.subTest(operator=operator, values=values):
                    data = dataset()
                    data["rules"][0]["value"]["rules"][1]["grade"] = None
                    node = condition("required_licence", operator, values, 2)
                    for predicate in (node, {"kind": "not", "conditions": [node]}):
                        result = self.execute(predicate, data)
                        self.assertEqual(result["ids"], [])
                        self.assertEqual(result["excluded_ids"], [])
                        self.assertEqual(result["unresolved_ids"], [1, 2])

    def test_required_licence_known_matches_win_and_unrelated_unknowns_do_not_veto(self):
        cases = [
            ([("Q", 2), ("Q", None)], ["Q"], "exact", 2, 1),
            ([("Q", 3), ("Q", None)], ["Q"], "at_least", 2, 1),
            ([("Q", 3), ("Q", None)], ["Q"], "has", 2, 1),
            ([("Q", 1), ("Q", None)], ["Q"], "exact", 2, None),
            ([("Q", 1), ("Q", None)], ["Q"], "at_least", 2, None),
            ([("Q", 1), ("Q", None)], ["Q"], "has", 2, None),
            ([("Q", 1), ("Other", None)], ["Q"], "exact", 2, 0),
            ([("Q", 1), ("Other", None)], [], "exact", 2, None),
            ([("Other", None)], ["Q"], "exact", 2, 0),
            ([("Q", 3)], ["Q"], "exact", 2, 0),
            ([("Q", 1)], ["Q"], "at_least", 2, 0),
            ([("Q", 1)], ["Q"], "has", 2, 0),
        ]
        for requirements, values, operator, number, truth in cases:
            with self.subTest(requirements=requirements, values=values, operator=operator):
                data = dataset()
                rules = data["rules"][0]["value"]["rules"]
                template = rules.pop(1)
                rules.extend(dict(template, value=value, grade=grade, quote=f"T needs {value} {grade}")
                             for value, grade in requirements)
                node = condition("required_licence", operator, values, number)
                for predicate, expected in ((node, truth), ({"kind": "not", "conditions": [node]}, None if truth is None else 1 - truth)):
                    result = self.execute(predicate, data)
                    self.assertEqual(result["ids"], [1] if expected == 1 else [])
                    self.assertEqual(result["excluded_ids"], [1] if expected == 0 else [])
                    self.assertEqual(result["unresolved_ids"], [1, 2] if expected is None else [2])

    def test_required_licence_alias_preserves_unknown_grade(self):
        data = dataset()
        rules = data["rules"][0]["value"]["rules"]
        requirement = rules[1]
        requirement["grade"] = None
        rules.append(dict(requirement, kind="licence_alias", subject="Quantistica", value="Q", quote="Quantistica is Q"))
        node = condition("required_licence", "exact", ["Quantistica"], 2)
        result = self.execute(node, data)
        self.assertEqual(result["ids"], [])
        self.assertEqual(result["excluded_ids"], [])
        self.assertEqual(result["unresolved_ids"], [1, 2])

    def test_chef_compliance_known_violation_wins_unknown_requirement(self):
        for grade, expected in ((2, None), (4, 0)):
            with self.subTest(grade=grade):
                data = dataset()
                rules = data["rules"][0]["value"]["rules"]
                requirement = rules[1]
                requirement["grade"] = grade
                rules.append(dict(requirement, grade=None, quote="T needs Q, grade unknown"))
                result = self.execute(condition("chef_licensed"), data)
                self.assertEqual(result["ids"], [])
                self.assertEqual(result["excluded_ids"], [1] if expected == 0 else [])
                self.assertEqual(result["unresolved_ids"], [1, 2] if expected is None else [2])

    def legal(self, percent=2, basis=None, substances=(("K", 1),), rules=(("K", "above", 0.5, None, 3, "massa"),), negate=False, ingredients=None, name="A", also=None):
        """Outcome of dish 1; rules are (coefficient, comparator, lower, upper, limit, basis)."""
        data = dataset()
        value = data["rules"][0]["value"]
        value["regulated_substances"] = [{"name": name, "subject_match": "exact", "category": "c", "coefficient": symbol,
                                          "value": number, "quote": f"{symbol}: {number}"} for symbol, number in substances]
        if also:
            value["regulated_substances"].append(dict(value["regulated_substances"][0], name=also))
        value["quantity_rules"] = [dict(zip(("coefficient", "comparator", "lower", "upper", "limit_percent", "basis"), row),
                                        quote=f"limit {row}") for row in rules]
        value["reviewed_quantities"] = [] if percent is None else [
            {"dish_id": 1, "name": name, "percent": percent, "basis": basis, "quote": f"A ({percent}%)"}]
        if ingredients is not None:
            data["menus"][0]["value"]["dishes"][0]["ingredients"] = ingredients
        node = condition("known_quantities_legal")
        row = self.execute({"kind": "not", "conditions": [node]} if negate else node, data)["evidence"][0]
        return row["outcome"], row["predicates"][0]

    def test_quantity_limits_boundaries_classes_and_bases(self):
        default = (None, None, None, None, 5, "massa o volume")
        above = ("K", "above", 0.5, None, 3, "massa")
        strict = ("H", "between", 0.2, 0.9, 1, None)
        below = ("K", "below", None, 2, 3, None)
        broken = ("K", "above", None, None, 3, "massa")
        both = (("K", 1), ("H", 0.5))
        cases = [
            ({}, "true", []),
            ({"percent": 3}, "true", []),
            ({"percent": 3.01}, "false", []),
            ({"percent": 3, "basis": "massa"}, "true", []),
            ({"basis": "volume"}, "unknown", ["basis_not_comparable"]),
            ({"percent": 4, "basis": "volume"}, "unknown", ["basis_not_comparable"]),
            ({"percent": 6, "basis": "volume", "rules": [default], "substances": (("K", 1),)}, "false", []),
            ({"percent": None}, "unknown", ["quantity_missing"]),
            ({"substances": both, "rules": [above, strict, default]}, "false", []),  # strictest class wins
            ({"percent": 1, "substances": both, "rules": [above, strict]}, "true", []),
            ({"percent": 3, "rules": [below, default]}, "true", []),
            ({"percent": 4, "rules": [default, above], "substances": (("K", 0.5),)}, "true", []),  # no class: 5%
            ({"percent": 5.1, "rules": [default, above], "substances": (("K", 0.5),)}, "false", []),
            ({"percent": 9, "rules": [default, broken]}, "unknown", ["substance_class_unresolved", "limit_missing"]),
            ({"percent": 1, "rules": [default, above], "substances": (("K", None),)}, "unknown",
             ["substance_class_unresolved", "limit_missing"]),
            ({"percent": 1, "substances": both, "rules": [above, ("H", None, None, None, 1, None)]}, "unknown",
             ["substance_class_unresolved"]),
            ({"percent": 4, "substances": both, "rules": [above, ("H", None, None, None, 1, None)]}, "false", []),
            ({"rules": []}, "unknown", ["limit_missing"]),
        ]
        negated = {"true": "false", "false": "true", "unknown": "unknown"}
        for kwargs, outcome, missing in cases:
            with self.subTest(**kwargs):
                result, predicate = self.legal(**kwargs)
                self.assertEqual(result, outcome)
                self.assertEqual(self.legal(**kwargs, negate=True)[0], negated[outcome])
                if outcome == "unknown":
                    self.assertEqual(predicate["regulated_ingredients"][0]["missing"], missing)

    def test_quantity_limits_at_coefficient_thresholds(self):
        above = ("K", "above", 0.9, None, 0.5, None)
        between = ("K", "between", 0.65, 0.9, 1, None)
        below = ("K", "below", None, 0.7, 3, None)
        default = (None, None, None, None, 5, None)
        for value, percent, rules, outcome in (
                (0.65, 2, [between, default], "false"), (0.9, 2, [between, default], "false"),
                (0.9, 1, [above, between], "true"), (0.7, 4, [below, default], "true")):
            with self.subTest(value=value, percent=percent):
                self.assertEqual(self.legal(percent=percent, substances=(("K", value),), rules=rules)[0], outcome)

    def test_near_spelling_of_a_substance_blocks_true_only(self):
        def ingredient(name):
            return {"name": name, "quantity": None, "unit": None, "quote": name}

        substances = (("K", 1),)
        data = {"substances": substances, "ingredients": [ingredient("Uova di fenice"), ingredient("Uovo di fenice")]}
        for percent, outcome in ((2, "unknown"), (4, "false")):
            result, predicate = self.legal(percent=percent, name="Uova di fenice", **data)
            self.assertEqual(result, outcome)
            self.assertEqual(predicate["unresolved_ingredients"],
                             [{"name": "uovo di fenice", "near_substance": "uova di fenice"}])
        self.assertIn("near_spelling:uovo di fenice", self.legal(name="Uova di fenice", **data)[1]["unknown_facts"])
        # Two stored substances with near names are distinct, not unresolved.
        result, predicate = self.legal(name="Uova di fenice", also="Uovo di fenice", **data)
        self.assertEqual((result, predicate["unresolved_ingredients"]), ("unknown", []))
        self.assertEqual(predicate["unknown_facts"].count("quantity_missing:uovo di fenice"), 1)

    def test_quantity_evidence_names_sources_scope_and_missing_item(self):
        _, predicate = self.legal()
        self.assertIn("not proof of legality", predicate["scope"])
        entry, = predicate["regulated_ingredients"]
        self.assertEqual((entry["name"], entry["quantities"][0]["percent"], entry["quantities"][0]["source"]), ("a", 2, "manual"))
        self.assertEqual((entry["limits"][0]["limit_percent"], entry["limits"][0]["source_sha256"]), (3, "def"))
        _, predicate = self.legal(percent=None)
        self.assertIn("quantity_missing:a", predicate["unknown_facts"])
        outcome, predicate = self.legal(substances=())
        self.assertEqual((outcome, predicate["regulated_ingredients"]), ("unknown", []))
        self.assertIn("no_regulated_ingredient", predicate["unknown_facts"])

    def test_empty_fact_lists_do_not_establish_compliance(self):
        data = dataset()
        dish = data["menus"][0]["value"]["dishes"][0]
        dish["ingredients"] = []
        dish["techniques"] = []
        for field in ("known_quantities_legal", "chef_licensed"):
            self.assertEqual(self.execute(condition(field), data)["unresolved_ids"], [1, 2])

    def test_known_legal_violation_wins_other_unknown_facts(self):
        data = dataset()
        dish = data["menus"][0]["value"]["dishes"][0]
        dish["ingredients_complete"] = False
        dish["ingredients"].append({"name": "B", "quantity": None, "unit": None, "quote": "B"})
        value = data["rules"][0]["value"]
        value["regulated_substances"].append(dict(value["regulated_substances"][0], name="B"))
        value["reviewed_quantities"][0]["percent"] = 4
        result = self.execute(condition("known_quantities_legal"), data)
        self.assertEqual(result["excluded_ids"], [1])
        self.assertEqual(result["unresolved_ids"], [2])
        value["reviewed_quantities"][0]["percent"] = 2  # B has no quantity: not provable
        self.assertEqual(self.execute(condition("known_quantities_legal"), data)["unresolved_ids"], [1, 2])

    def test_decisive_nonmenu_provenance_and_matrix_cell(self):
        data = dataset()
        data["rules"][0]["evidence_locations"] = {"T needs Q 2": [{"page": 3, "span": [10, 21]}]}
        result = self.execute({"kind": "all", "conditions": [condition("required_licence", "exact", ["Q"], 2), condition("distance", "within", ["Asgard"], 0)]}, data, {("Asgard", "Asgard"): 0})
        facts = result["evidence"][0]["facts"]
        rule = next(f for f in facts if f.get("quote") == "T needs Q 2")
        self.assertEqual(rule["source_sha256"], "def")
        self.assertEqual(rule["locations"], [{"page": 3, "span": [10, 21]}])
        cell = next(f for f in facts if f["kind"] == "distance")
        self.assertEqual(cell["source_sha256"], "matrix-hash")
        self.assertEqual(cell["locations"][0]["value"], 0)
        self.assertEqual(cell["locations"][0]["origin"], "Asgard")

    def test_missing_distance_and_dietary_are_unknown(self):
        self.assertEqual(self.execute(condition("distance", "within", ["Asgard"], 5))["unresolved_ids"], [1, 2])
        self.assertEqual(self.execute(condition("dietary", values=["vegan"]))["unresolved_ids"], [1, 2])

    def test_chef_compliance_traces_deciding_cross_document_alias(self):
        for subject, value in [(" Quantistica ", " Q "), (" Q ", " Quantistica ")]:
            with self.subTest(subject=subject):
                data = dataset()
                manual = data["rules"][0]
                requirement = manual["value"]["rules"][1]
                requirement.update(value=" quantistica ", quote="T needs quantistica 2")
                manual["evidence_locations"] = {requirement["quote"]: [{"page": 3, "span": [10, 31]}]}
                quote = f"{subject.strip()} is {value.strip()}"
                alias = {"kind": "licence_alias", "subject": subject, "value": value, "grade": None, "amount": None, "unit": None, "quote": quote}
                data["rules"].append({
                    "source": "code.docx", "source_sha256": "codehash",
                    "evidence_locations": {quote: [{"span": [0, len(quote)]}]},
                    "value": {"coverage": [], "rules": [alias,
                        dict(alias, subject="Q", value="unrelated", quote="Q is unrelated"),
                        dict(alias, subject="Quantistica", value="other", quote="Quantistica is other")]},
                })
                result = self.execute(condition("chef_licensed"), data)
                self.assertEqual(result["ids"], [1])
                facts = result["evidence"][0]["facts"]
                aliases = [f for f in facts if f["kind"] == "licence_alias"]
                self.assertEqual(len(aliases), 1)
                self.assertEqual(aliases[0]["source"], "code.docx")
                self.assertEqual(aliases[0]["source_sha256"], "codehash")
                self.assertEqual(aliases[0]["quote"], quote)
                self.assertEqual(aliases[0]["locations"], [{"span": [0, len(quote)]}])
                rule = next(f for f in facts if f["kind"] == "licence_requirement")
                self.assertEqual(rule["source"], "manual")
                self.assertEqual(rule["source_sha256"], "def")
                self.assertEqual(rule["quote"], "T needs quantistica 2")
                self.assertEqual(rule["locations"], [{"page": 3, "span": [10, 31]}])
                held = next(f for f in facts if f["kind"] == "licence")
                self.assertEqual((held["name"], held["grade"], held["quote"]), ("q", 3, "Q 3"))
                self.assertFalse(any(f["kind"] == "licence_alias" for f in result["evidence"][1]["facts"]))

    def test_duplicate_rules_do_not_change_truth(self):
        data = dataset()
        before = self.execute(condition("known_quantities_legal"), data)
        data["rules"] *= 3
        dish = data["menus"][0]["value"]["dishes"][0]
        dish["ingredients"] *= 3
        dish["techniques"] *= 3
        after = self.execute(condition("known_quantities_legal"), data)
        for key in ["ids", "excluded_ids", "unresolved_ids", "status"]:
            self.assertEqual(before[key], after[key])
        self.assertEqual(before["evidence"][0]["facts"], after["evidence"][0]["facts"])

    def base_licence_data(self, base, held=3, required=2):
        data = dataset()
        data["menus"][0]["value"]["licences"][0]["grade"] = held
        value = data["rules"][0]["value"]
        value["rules"][1]["grade"] = required
        value["rules"] += [{"kind": "licence_alias", "subject": subject, "value": other, "grade": None, "amount": None,
                            "unit": None, "quote": "Quantistica (Q)"} for subject, other in (("Q", "Quantistica"), ("Quantistica", "Q"))]
        value["licence_categories"] = [{"name": "Quantistica", "abbreviation": "Q", "base_grade": None, "quote": "Quantistica (Q)"}]
        if base is not None:
            value["licence_categories"].append({"name": "Quantistica", "abbreviation": "Q", "base_grade": base, "quote": "base grant"})
        return data

    def test_above_base_compares_with_the_stored_base_grade_by_name_or_abbreviation(self):
        for field, grade, expected in [("chef_licence", 3, [1, 2]), ("required_licence", 2, [1])]:
            for base, ids in ((grade - 1, expected), (grade, []), (grade + 1, [])):
                for name in ("Q", "Quantistica"):
                    with self.subTest(field=field, base=base, name=name):
                        result = self.execute(condition(field, "above_base", [name]), self.base_licence_data(base))
                        self.assertEqual(result["ids"], ids)
                        if ids:
                            grants = [f for f in result["evidence"][0]["facts"] if f["kind"] == "base_licence"]
                            self.assertEqual([f["grade"] for f in grants], [base])

        # A class no held or required licence names still traces its alias.
        data = self.base_licence_data(1)
        data["rules"][0]["value"]["rules"] += [{"kind": "licence_alias", "subject": "G", "value": "Gravitazionale", "grade": None,
                                                "amount": None, "unit": None, "quote": "Gravitazionale (G)"}]
        data["rules"][0]["value"]["licence_categories"].append(
            {"name": "Gravitazionale", "abbreviation": "G", "base_grade": 1, "quote": "base grant"})
        result = self.execute({"kind": "not", "conditions": [condition("required_licence", "above_base", ["G"])]}, data)
        self.assertIn("Gravitazionale (G)", [f["quote"] for f in result["evidence"][0]["facts"] if f["kind"] == "licence_alias"])

    def test_above_base_with_a_missing_grade_is_unknown(self):
        data = self.base_licence_data(1, held=None, required=None)
        data["menus"][0]["value"]["licences_complete"] = False
        for field in ("chef_licence", "required_licence"):
            with self.subTest(field=field):
                result = self.execute(condition(field, "above_base", ["Q"]), data)
                self.assertEqual((result["ids"], result["excluded_ids"]), ([], []))

    def test_above_base_without_a_stored_base_grade_is_unsupported_even_when_nested(self):
        node = {"kind": "not", "conditions": [{"kind": "any", "conditions": [
            condition("ingredient", values=["A"]), condition("required_licence", "above_base", ["Q"])]}]}
        response = {"supported": True, "reason": "", "root": node}

        class Gateway(RecordedGateway):
            def invoke(self, request, **kwargs):
                import json
                return LLMResult({"choices": [{"message": {"content": json.dumps(response)}}]}, {"cache_hit": True, "cost_usd": "0"})

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "store.sqlite"
            build_store(self.base_licence_data(None), {}, path)
            with connect_readonly(path) as db:
                answer = answer_structured("q", db, Gateway())
        self.assertEqual((answer["status"], answer["ids"]), ("unsupported", []))
        self.assertIn("No base grade", answer["reason"])

    def test_named_licence_alias_evidence_uses_sql_direction(self):
        for subject, value, expected in [("Quantistica", "Q", [1]), ("Q", "Quantistica", [])]:
            data = dataset()
            data["rules"].append({
                "source": "code.docx", "source_sha256": "codehash",
                "value": {"coverage": [], "rules": [{"kind": "licence_alias", "subject": subject, "value": value, "grade": None, "amount": None, "unit": None, "quote": "synthetic alias"}]},
            })
            for field, grade in [("chef_licence", 3), ("required_licence", 2)]:
                with self.subTest(field=field, subject=subject):
                    result = self.execute(condition(field, "at_least", ["Quantistica"], grade), data)
                    self.assertEqual(result["ids"], [1, 2] if expected and field == "chef_licence" else expected)
                    aliases = [f for f in result["evidence"][0]["facts"] if f["kind"] == "licence_alias"]
                    self.assertEqual(len(aliases), 1 if expected else 0)

    def test_unsupported_fallback_returns_hybrid_answer_without_certifying_structured_result(self):
        from unittest.mock import patch
        from hackapizza.qa.pipeline import answer_question
        unsupported = {"ids": [], "evidence": [], "status": "unsupported", "calls": []}
        hybrid = {"ids": [1], "evidence": [], "calls": [], "method": "hybrid"}
        with patch("hackapizza.qa.pipeline.answer_structured", return_value=unsupported), patch("hackapizza.qa.pipeline.answer_retrieval", return_value=hybrid) as retrieve_mock:
            result = answer_question("legal, dietary or licence unsupported", variant="structured_fallback", gateway=object(), mapping={"dish": 1}, connection=object(), index={})
        self.assertEqual(result["ids"], [1])
        self.assertEqual(result["method"], "hybrid_fallback")
        self.assertEqual(result["primary"]["status"], "unsupported")
        self.assertNotIn("fallback_blocked", result)
        self.assertTrue(retrieve_mock.call_args.kwargs["hybrid"])
