import difflib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from test_qa import condition, plan
from hackapizza.qa.plan import QueryPlan, UnsupportedPlan, compile_plan, execute_plan, unknown_policy
from hackapizza.qa.resolve import ORDER_PREFIX, bounded_catalogue, chef_aliases, is_near_variant, near_variants, resolution_policy, resolve_plan, resolve_value, store_vocabulary
from hackapizza.store.sqlite import build_store, connect_readonly

POLICY = resolution_policy()


def fact(name, **extra):
    return {"name": name, "quantity": None, "unit": None, "quote": name, "evidence": [{"span": [0, 4], "text": name}], **extra}


def dataset():
    """Dish 1: complete list with A. Dish 2: incomplete lists but a parsed section with A.
    Dish 3: incomplete lists and no section at all."""
    def dish(dish_id, complete, ingredients, techniques=()):
        return {"dish_id": dish_id, "name": f"Dish{dish_id}", "quote": "q", "ingredients_complete": complete,
                "techniques_complete": complete, "ingredients": ingredients, "techniques": techniques, "dietary_labels": []}

    value = {"restaurant": "R", "planet": "Asgard", "chef": "C", "metadata_quote": "m", "licences_complete": True,
             "licences": [{"name": "Q", "grade": 3, "quote": "Q 3"}],
             "dishes": [dish(1, True, [fact("Polvere di Stelle")], [{"name": "Cottura al Vapore", "count": 1, "quote": "v"}]), dish(2, False, [fact("Basilico")]), dish(3, False, [])]}
    terms = [{"kind": "ingredient", "name": n} for n in ("Polvere di Stelle", "Basilico", "Farina Lunare", "Farina Solare")]
    terms.append({"kind": "technique", "name": "Cottura al Vapore"})
    return {"canonical_dishes": {"Dish1": 1, "Dish2": 2, "Dish3": 3}, "vocabulary": {"terms": terms},
            "menus": [{"source": "s", "source_sha256": "h", "value": value}], "rules": []}


class ResolveValueTests(unittest.TestCase):
    TERMS = ["farina lunare", "farina solare", "polvere di stelle"]

    def test_exact_normalized_fuzzy(self):
        self.assertEqual(resolve_value("polvere di stelle", self.TERMS, POLICY), ("polvere di stelle", "exact"))
        self.assertEqual(resolve_value("Polvere  di Stelle", self.TERMS, POLICY), ("polvere di stelle", "normalized"))
        self.assertEqual(resolve_value("polvere di stele", self.TERMS, POLICY), ("polvere di stelle", "fuzzy"))

    def test_ambiguous_and_below_threshold_stay_unresolved(self):
        self.assertEqual(resolve_value("farina", self.TERMS, POLICY)[0], None)
        self.assertEqual(resolve_value("farina lunare", ["farina lunare", "farina lunari"], POLICY)[1], "exact")
        self.assertEqual(resolve_value("farina lunara", ["farina lunare", "farina lunari"], POLICY), (None, "ambiguous"))
        self.assertEqual(resolve_value("tartufo", self.TERMS, POLICY), (None, "below_threshold"))
        self.assertEqual(resolve_value("tartufo", [], POLICY), (None, "empty_vocabulary"))


class OrderPrefixTests(unittest.TestCase):
    def test_the_shared_order_prefix_does_not_make_two_orders_alike(self):
        orders = ["ordine degli armonisti"]
        aliases = chef_aliases(orders, lambda name: ORDER_PREFIX.sub("", name))

        def resolve(value):
            return resolve_value(value, orders, POLICY, aliases, ORDER_PREFIX)[0]

        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE dietary(name TEXT)")
            db.execute("INSERT INTO dietary VALUES ('Ordine degli Armonisti')")
            leaf = {"kind": "condition", "condition": {"field": "dietary", "operator": "has",
                                                       "values": ["Ordine degli Atomisti"], "number": None}}
            plan = QueryPlan.model_validate({"supported": True, "root": leaf})
            self.assertEqual(resolve_plan(plan, store_vocabulary(db), POLICY)[1], {0})
        for name in ("Ordine degli Armonisti", "Armonisti", "ordine degli armonsti", "Armonsti"):
            self.assertEqual(resolve(name), "ordine degli armonisti", name)


class MarginTests(unittest.TestCase):
    def test_exact_score_tie_is_ambiguous_even_without_margin(self):
        terms = ["farina lunare", "farina lunari"]
        self.assertEqual(resolve_value("farina lunara", terms, {**POLICY, "margin": 0.0}), (None, "ambiguous"))

    def test_margin_boundary(self):
        terms = ["polvere di stelle", "polvere di stella"]
        scores = sorted(difflib.SequenceMatcher(None, "polvere di stele", t).ratio() for t in terms)
        gap = scores[1] - scores[0]
        self.assertGreater(gap, 0)
        self.assertEqual(resolve_value("polvere di stele", terms, {**POLICY, "margin": gap})[1], "ambiguous")
        self.assertEqual(resolve_value("polvere di stele", terms, {**POLICY, "margin": gap / 2}), ("polvere di stelle", "fuzzy"))


class CategoryNamedAsTechniqueTests(unittest.TestCase):
    VOCABULARY = {"techniques": ["cottura al vapore", "marinature", "affumicatura"],
                  "families": ["vapore", "marinatura", "taglio", "affumicatura"]}

    def resolve(self, node):
        resolved, _, records = resolve_plan(plan(node), self.VOCABULARY, POLICY)
        return resolved.root, records

    def test_category_becomes_family_also_when_nested(self):
        root, records = self.resolve({"kind": "any", "conditions": [{"kind": "all", "conditions": [condition("technique", values=["Taglio"])]}]})
        leaf = root.conditions[0].conditions[0].condition
        self.assertEqual((leaf.field, leaf.values), ("family", ["taglio"]))
        self.assertEqual((records[0]["field"], records[0]["read_from"]), ("family", "technique"))

    def test_stored_techniques_and_other_conditions_stay(self):
        # "vapore" is part of a stored technique's name yet is not that technique; "Marinatura" is a near variant of one.
        self.assertEqual(self.resolve(condition("technique", values=["Vapore"]))[0].condition.field, "family")
        for node in (condition("technique", values=["Cottura al Vapore"]), condition("technique", values=["Marinatura"]), condition("technique", values=["Affumicatura"]), condition("technique", values=["Sferificazione"]),
                     condition("technique", "not_has", ["Taglio"]), condition("technique", "only", ["Taglio"]),
                     condition("technique", "at_least", ["Taglio"], 1), condition("technique", "has", ["Taglio"], 1),
                     condition("technique", "has", ["Taglio", "Vapore"])):
            root, records = self.resolve(node)
            self.assertEqual(root.condition.field, "technique", node)
            self.assertNotIn("read_from", records[0])


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "s.sqlite"
        build_store(dataset(), {("Asgard", "Asgard"): 0}, path)
        self.db = connect_readonly(path)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def run_plan(self, node):
        return execute_plan(self.db, plan(node))

    def test_vocabulary_includes_terms_without_facts(self):
        vocabulary = store_vocabulary(self.db)
        self.assertIn("farina lunare", vocabulary["ingredients"])
        self.assertEqual(vocabulary["techniques"], ["cottura al vapore"])
        self.assertEqual(vocabulary["planets"], ["asgard"])

    def test_fuzzy_value_resolves_and_is_recorded(self):
        result = self.run_plan(condition("ingredient", values=["polvere di stele"]))
        self.assertEqual(result["ids"], [1])
        self.assertEqual(result["resolution"][0]["values"][0]["status"], "fuzzy")

    def test_closed_world_exclusion_with_and_without_section(self):
        result = self.run_plan(condition("ingredient", "not_has", ["Farina Lunare"]))
        self.assertEqual(result["ids"], [1, 2])          # dish 2 has a section, no stored fact
        self.assertEqual(result["unresolved_ids"], [3])  # dish 3 has no section: abstain
        evidence = {row["id"]: row for row in result["evidence"]}
        self.assertTrue(evidence[2]["predicates"][0]["closed_world_section"])
        self.assertFalse(evidence[3]["predicates"][0]["closed_world_section"])

    def test_present_term_excludes_even_when_lists_incomplete(self):
        result = self.run_plan(condition("ingredient", "not_has", ["Basilico"]))
        self.assertEqual(result["ids"], [1])
        self.assertEqual(result["excluded_ids"], [2])

    def test_unresolved_exclusion_abstains_for_all_dishes(self):
        result = self.run_plan(condition("ingredient", "not_has", ["Tartufo"]))
        self.assertEqual(result["ids"], [])
        self.assertEqual(result["unresolved_ids"], [1, 2, 3])
        self.assertEqual(result["evidence"][0]["predicates"][0]["diagnostic"], "entity_unresolved")
        self.assertTrue(result["resolution"][0]["unresolved"])

    def test_unresolved_branch_does_not_reject_resolvable_alternative(self):
        node = {"kind": "any", "conditions": [condition("ingredient", values=["Tartufo"]), condition("ingredient", values=["Basilico"])]}
        result = self.run_plan(node)
        self.assertEqual(result["ids"], [2])
        self.assertEqual(result["unresolved_ids"], [1, 3])

    def test_not_over_has_matches_not_has_and_stays_closed_world(self):
        for name in ("Farina Lunare", "Basilico", "Tartufo"):
            direct = self.run_plan(condition("ingredient", "not_has", [name]))
            wrapped = self.run_plan({"kind": "not", "conditions": [condition("ingredient", values=[name])]})
            for key in ("ids", "excluded_ids", "unresolved_ids"):
                self.assertEqual(direct[key], wrapped[key], (name, key))
        wrapped = self.run_plan({"kind": "not", "conditions": [condition("technique", values=["Cottura al Vapore"])]})
        self.assertEqual((wrapped["ids"], wrapped["excluded_ids"]), ([2], [1]))
        self.assertTrue(wrapped["evidence"][1]["predicates"][0]["closed_world_section"])

    def test_only_at_least_exact_and_numeric_have_are_not_closed_world(self):
        for leaf in (condition("ingredient", "only", ["Basilico"]), condition("ingredient", "at_least", ["Basilico"], 1),
                     condition("technique", "has", ["Cottura al Vapore"], 1)):
            sql, _ = compile_plan(plan({"kind": "not", "conditions": [leaf]}))
            self.assertNotIn("fact_spans", sql)
        result = self.run_plan({"kind": "not", "conditions": [condition("ingredient", "at_least", ["Basilico"], 1)]})
        self.assertNotIn(2, result["ids"])  # incomplete list, no proof of absence

    def test_closed_world_evidence_records_basis(self):
        result = self.run_plan(condition("ingredient", "not_has", ["Farina Lunare"]))
        basis = {row["id"]: row["predicates"][0]["closed_world_basis"] for row in result["evidence"]}
        self.assertEqual(basis[1]["branch"], "complete_list")
        self.assertEqual((basis[2]["branch"], basis[2]["section_spans"], basis[2]["proposed_spans"], basis[2]["span_sources"]), ("section_spans", 1, 0, ["s"]))
        self.assertEqual(basis[3], {"complete_list": False, "section_spans": 0, "proposed_spans": 0, "span_sources": [], "branch": "none"})

    def test_duplicate_targets_abstain_for_counting_operators_only(self):
        values = ["Polvere di Stelle", "polvere di stele"]
        counted = self.run_plan(condition("ingredient", "at_least", values, 2))
        self.assertEqual(counted["ids"], [])
        self.assertEqual(counted["unresolved_ids"], [1, 2, 3])
        self.assertEqual(counted["resolution"][0]["values"][1]["status"], "ambiguous_duplicate")
        self.assertTrue(counted["resolution"][0]["unresolved"])
        anyof = self.run_plan(condition("ingredient", "has", values))
        self.assertEqual(anyof["ids"], [1])
        self.assertEqual(anyof["resolution"][0]["values"][1]["duplicate_of"], "polvere di stelle")

    def test_entity_unresolved_evidence_on_mixed_any_all_tree(self):
        node = {"kind": "all", "conditions": [
            {"kind": "any", "conditions": [condition("ingredient", values=["Tartufo"]), condition("ingredient", values=["Basilico"])]},
            condition("ingredient", "not_has", ["Farina Lunare"])]}
        result = self.run_plan(node)
        self.assertEqual(result["ids"], [2])
        self.assertEqual([r["leaf"] for r in result["resolution"] if r["unresolved"]], [0])
        predicates = {row["id"]: row["predicates"] for row in result["evidence"]}
        self.assertEqual([p["diagnostic"] for p in predicates[1]], ["entity_unresolved", None, None])
        self.assertIn("entity_unresolved", predicates[1][0]["unknown_facts"])
        self.assertEqual([p["truth"] for p in predicates[2]], [None, 1, 1])
        self.assertIsNone(predicates[2][1]["diagnostic"])
        self.assertEqual(predicates[1][2]["truth"], 1)

    def test_licence_exclusion_still_abstains_when_unproven(self):
        node = {"kind": "not", "conditions": [condition("required_licence", "exact", ["Q"], 2)]}
        result = self.run_plan(node)
        self.assertEqual(result["ids"], [])
        self.assertEqual(result["unresolved_ids"], [1, 2, 3])


class VariantTests(unittest.TestCase):
    def test_variant_rule_is_conservative(self):
        near = [("uovo di fenice", "uova di fenice"), ("polvere di stelle", "polvere di stele"), ("funghi", "fungho"), ("basilico", "basilicos")]
        for a, b in near:
            self.assertTrue(is_near_variant(a, b), (a, b))
            self.assertTrue(is_near_variant(b, a), (b, a))
        far = [("farina lunare", "farina solare"),           # changed suffix word
               ("salsa di mele", "salsa di pere"),
               ("farina lunare", "farina lunare bianca"),    # different word count
               ("uovo di fenice", "uovo fenice"),
               ("riso", "rise"), ("pasta", "pasti"),         # shorter than 6 characters
               ("uovo di fenice", "Uovo  di  Fenice"),       # same normalized form is the term itself
               ("uovo di fenice", "uavo di fanice")]         # one edit in each of two words is fine, but three would not be
        for a, b in far[:-1]:
            self.assertFalse(is_near_variant(a, b), (a, b))
        self.assertTrue(is_near_variant(*far[-1]))
        self.assertFalse(is_near_variant("uovo di fenice", "uavo di fanice!"))
        self.assertEqual(near_variants(["uovo di fenice"], ["uova di fenice", "uovo di fenice", "farina lunare", "uovi di fenici", "uava di fenice"]),
                         ["uova di fenice", "uovi di fenici"])  # uava: two edits inside one word

    def test_not_has_marks_variant_dishes_unknown_not_excluded(self):
        data = dataset()
        data["vocabulary"]["terms"] += [{"kind": "ingredient", "name": n} for n in ("Uovo di Fenice", "Uova di Fenice")]
        data["menus"][0]["value"]["dishes"][0]["ingredients"] = [fact("Uova di Fenice")]
        data["menus"][0]["value"]["dishes"][1]["ingredients"] = [fact("Uovo di Fenice"), fact("Uova di Fenice")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.sqlite"
            build_store(data, {("Asgard", "Asgard"): 0}, path)
            db = connect_readonly(path)
            try:
                result = execute_plan(db, plan(condition("ingredient", "not_has", ["Uovo di Fenice"])))
                wrapped = execute_plan(db, plan({"kind": "not", "conditions": [condition("ingredient", values=["Uovo di Fenice"])]}))
                other = execute_plan(db, plan(condition("ingredient", "not_has", ["Farina Lunare"])))
            finally:
                db.close()
        # dish 1 holds only the variant (unknown), dish 2 holds the term itself (false), dish 3 has no section
        self.assertEqual((result["ids"], result["excluded_ids"], result["unknown_ids"]), ([], [2], [1, 3]))
        self.assertEqual(wrapped["unknown_ids"], [1, 3])
        self.assertEqual(result["resolution"][0]["variant_unknown"], ["uova di fenice"])
        predicate = result["evidence"][0]["predicates"][0]
        self.assertEqual(predicate["variant_unknown"], {"terms": ["uova di fenice"], "present": ["uova di fenice"]})
        self.assertEqual(predicate["diagnostic"], "variant_unknown")
        self.assertIn("variant_unknown", predicate["unknown_facts"])
        self.assertEqual(result["evidence"][2]["predicates"][0]["variant_unknown"]["present"], [])
        # farina lunare / farina solare differ in a whole suffix word: not variants, nothing extra unknown
        self.assertEqual(other["resolution"][0]["variant_unknown"], [])
        self.assertEqual((other["ids"], other["unknown_ids"]), ([1, 2], [3]))


class HedgedMentionTests(unittest.TestCase):
    def test_hedged_mention_makes_not_has_unknown_and_is_stored_with_its_span(self):
        data = dataset()
        data["menus"][0]["value"]["dishes"][1]["hedged"] = [{"name": "Farina Lunare", "kind": "ingredient", "cue": "hedged_mention",
                                                             "evidence": [{"document_span": [5, 18], "text": "tracce di Farina"}]}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.sqlite"
            build_store(data, {("Asgard", "Asgard"): 0}, path)
            db = connect_readonly(path)
            try:
                row = tuple(db.execute("SELECT dish_id,kind,name,cue,span_start,span_end,text FROM hedged_mentions").fetchone())
                absent = execute_plan(db, plan(condition("ingredient", "not_has", ["Farina Lunare"])))
                wrapped = execute_plan(db, plan({"kind": "not", "conditions": [condition("ingredient", values=["Farina Lunare"])]}))
                other = execute_plan(db, plan(condition("ingredient", "not_has", ["Farina Solare"])))
            finally:
                db.close()
        self.assertEqual(row, (2, "ingredient", "farina lunare", "hedged_mention", 5, 18, "tracce di Farina"))
        # dish 2 may contain the term: UNKNOWN, never TRUE; dish 3 still has no section.
        self.assertEqual((absent["ids"], absent["unknown_ids"], absent["excluded_ids"]), ([1], [2, 3], []))
        self.assertEqual(wrapped["unknown_ids"], [2, 3])
        self.assertEqual((other["ids"], other["unknown_ids"]), ([1, 2], [3]))
        predicate = absent["evidence"][1]["predicates"][0]
        self.assertEqual(predicate["diagnostic"], "hedged_mention")
        self.assertEqual(predicate["hedged_mention"], {"terms": ["farina lunare"]})


class ChefNicknameTests(unittest.TestCase):
    CHEFS = ['aurelio "starweaver" celestini', "bo ra", "ada lux", 'ada "nova" lux', 'ada "luna" lux']

    def test_nickname_free_spelling_resolves_to_the_unique_chef(self):
        aliases = chef_aliases(self.CHEFS)
        self.assertEqual(resolve_value("Aurelio Celestini", self.CHEFS, POLICY, aliases)[0], 'aurelio "starweaver" celestini')
        self.assertEqual(resolve_value('aurelio "starweaver" celestini', self.CHEFS, POLICY, aliases),
                         ('aurelio "starweaver" celestini', "exact"))
        self.assertEqual(resolve_value("bo ra", self.CHEFS, POLICY, aliases), ("bo ra", "exact"))

    def test_shared_variants_are_ambiguous_never_picked(self):
        aliases = chef_aliases(self.CHEFS)
        self.assertEqual(aliases["ada lux"], ['ada "luna" lux', 'ada "nova" lux', "ada lux"])
        self.assertEqual(resolve_value("ada lux", self.CHEFS, POLICY, aliases), (None, "ambiguous"))
        self.assertEqual(resolve_value("ada lux", self.CHEFS, POLICY), ("ada lux", "exact"))  # no aliases: unchanged

    def test_store_vocabulary_exposes_aliases_and_chef_leaves_resolve(self):
        data = dataset()
        data["menus"][0]["value"]["chef"] = 'Aurelio "Starweaver" Celestini'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.sqlite"
            build_store(data, {("Asgard", "Asgard"): 0}, path)
            db = connect_readonly(path)
            try:
                self.assertEqual(store_vocabulary(db)["chef_aliases"], {"aurelio celestini": ['aurelio "starweaver" celestini']})
                result = execute_plan(db, plan(condition("chef", values=["Aurelio Celestini"])))
            finally:
                db.close()
        self.assertEqual(result["ids"], [1, 2, 3])
        self.assertEqual(result["resolution"][0]["values"][0]["resolved"], 'aurelio "starweaver" celestini')


class FamilyCoverageTests(unittest.TestCase):
    def run_plans(self, coverage):
        data = dataset()
        rules = [{"kind": "family", "subject": "Cottura al Vapore", "value": value, "grade": None, "amount": None,
                  "unit": None, "quote": "q"} for value in ("Cottura", "Preparazione")]
        rules.append({**rules[0], "subject": "Taglio Classico Lunare", "value": "Taglio"})
        data["rules"] = [{"source": "m", "source_sha256": "h", "value": {"rules": rules, "coverage": coverage}}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.sqlite"
            build_store(data, {("Asgard", "Asgard"): 0}, path)
            db = connect_readonly(path)
            try:
                return [execute_plan(db, plan({"kind": "not", "conditions": [condition("family", values=[family])]}))
                        for family in ("Taglio", "Cottura")]
            finally:
                db.close()

    def test_not_family_is_true_only_for_dishes_whose_techniques_are_all_covered(self):
        covered = [{"kind": "family", "subject": "Cottura al Vapore", "quote": "q"}]
        taglio, cottura = self.run_plans(covered)
        self.assertEqual((taglio["ids"], taglio["unknown_ids"]), ([1], [2, 3]))  # incomplete lists abstain
        self.assertEqual((cottura["ids"], cottura["excluded_ids"]), ([], [1]))
        uncovered_taglio, _ = self.run_plans([])
        self.assertEqual((uncovered_taglio["ids"], uncovered_taglio["unknown_ids"]), ([], [1, 2, 3]))


class BlankAndDuplicateLeafTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "s.sqlite"
        build_store(dataset(), {("Asgard", "Asgard"): 0}, path)
        self.db = connect_readonly(path)
        self.basilico = condition("ingredient", values=["Basilico"])

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def sibling_survives(self, bad, kind="any"):
        result = execute_plan(self.db, plan({"kind": kind, "conditions": [bad, self.basilico]}))
        self.assertTrue(result["resolution"][0]["unresolved"], bad)
        return result

    def test_unresolved_duplicate_values_do_not_void_siblings(self):
        result = self.sibling_survives(condition("ingredient", values=["Tartufo", "Tartufo"]))
        self.assertEqual((result["ids"], result["unknown_ids"]), ([2], [1, 3]))

    def test_blank_values_are_unknown_not_rejected(self):
        for field in ("ingredient", "technique", "planet"):
            result = self.sibling_survives(condition(field, values=["  "]))
            self.assertEqual(result["resolution"][0]["values"][0]["status"], "empty")
            self.assertEqual(result["ids"], [2], field)
        result = self.sibling_survives(condition("dietary", values=[""]))
        self.assertEqual((result["ids"], result["resolution"][0]["values"][0]["status"]), ([2], "empty"))

    def test_repeated_values_on_a_store_without_orders_are_unknown(self):
        result = self.sibling_survives(condition("dietary", values=["vegan", "Vegan"]))
        self.assertEqual((result["ids"], result["resolution"][0]["values"][1]["status"]), ([2], "empty_vocabulary"))

    def test_counting_duplicates_after_normalisation_are_unknown(self):
        for node in (condition("ingredient", "exact", ["Basilico", "basilico"], 2), condition("ingredient", "at_least", ["Basilico", "basilico"], 2)):
            result = self.sibling_survives(node)
            self.assertEqual(result["ids"], [2])
            self.assertEqual(result["resolution"][0]["values"][1]["status"], "ambiguous_duplicate")

    def test_all_branch_keeps_known_false_and_unknown_true(self):
        result = self.sibling_survives(condition("ingredient", values=["  "]), kind="all")
        self.assertEqual((result["ids"], result["excluded_ids"], result["unknown_ids"]), ([], [1], [2, 3]))

    def test_compile_still_rejects_blank_when_not_marked_unresolved(self):
        with self.assertRaises(UnsupportedPlan):
            compile_plan(plan(condition("ingredient", values=["  "])))


class UnknownPolicyTests(unittest.TestCase):
    """Dish 1 has the complete list {Polvere di Stelle}: has(Polvere)=TRUE, has(Farina Lunare)=FALSE."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "s.sqlite"
        build_store(dataset(), {("Asgard", "Asgard"): 0}, path)
        self.db = connect_readonly(path)
        self.true = condition("ingredient", values=["Polvere di Stelle"])
        self.false = condition("ingredient", values=["Farina Lunare"])
        self.unknown = condition("ingredient", values=["Tartufo"])  # unresolved value: NULL for every dish

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def outcome(self, node):
        result = execute_plan(self.db, plan(node))
        return {row["id"]: row["outcome"] for row in result["evidence"]}[1], result

    def test_three_valued_operators(self):
        cases = [
            ({"kind": "all", "conditions": [self.true, self.unknown]}, "unknown"),
            ({"kind": "all", "conditions": [self.false, self.unknown]}, "false"),
            ({"kind": "any", "conditions": [self.false, self.unknown]}, "unknown"),
            ({"kind": "any", "conditions": [self.true, self.unknown]}, "true"),
            ({"kind": "not", "conditions": [self.unknown]}, "unknown"),
            ({"kind": "not", "conditions": [{"kind": "any", "conditions": [self.false, self.unknown]}]}, "unknown"),
            ({"kind": "not", "conditions": [self.false]}, "true"),
            (condition("ingredient", "at_least", ["Tartufo", "Polvere di Stelle"], 1), "unknown"),
            (condition("ingredient", "exact", ["Tartufo", "Polvere di Stelle"], 1), "unknown"),
            (condition("ingredient", "at_least", ["Polvere di Stelle", "Farina Lunare"], 1), "true"),
        ]
        for node, expected in cases:
            self.assertEqual(self.outcome(node)[0], expected, node)

    def test_true_only_prediction_and_bounds(self):
        _, result = self.outcome({"kind": "any", "conditions": [self.true, self.unknown]})
        self.assertEqual(result["unknown_policy"], "true_only")
        self.assertEqual(result["ids"], [1])
        self.assertEqual(result["unknown_ids"], [2, 3])
        self.assertEqual(result["unknown_ids"], result["unresolved_ids"])
        self.assertEqual(result["unknown"], {"policy": "true_only", "predicted": "root TRUE only", "unknown_ids": [2, 3],
                                             "lower_bound": 1, "upper_bound": 3})
        rows = {row["id"]: row for row in result["evidence"]}
        self.assertEqual({i: (r["outcome"], r["predicted"], r["unknown_policy"]) for i, r in rows.items()},
                         {1: ("true", True, "true_only"), 2: ("unknown", False, "true_only"), 3: ("unknown", False, "true_only")})
        self.assertEqual(result["status"], "partial")

    def test_policy_is_frozen_in_config(self):
        config = json.loads((Path(__file__).parents[1] / "config" / "experiments.json").read_text(encoding="utf-8"))
        self.assertEqual(config["unknown_policy"], "true_only")
        self.assertEqual(unknown_policy(config), "true_only")
        self.assertEqual(unknown_policy({}), "true_only")
        with self.assertRaises(ValueError):
            execute_plan(self.db, plan(self.true), config={"unknown_policy": "upper_bound"})


class CatalogueTests(unittest.TestCase):
    def test_full_catalogue_when_it_fits(self):
        catalogue = {"ingredients": ["a"]}
        self.assertEqual(bounded_catalogue(catalogue, "q", POLICY), (catalogue, {"mode": "full", "bytes": 22, "max_bytes": 60000}))

    def test_oversized_catalogue_is_preselected_from_question_only(self):
        ingredients = [f"ingrediente{i:04d} raro" for i in range(2000)] + ["polvere di stelle"]
        catalogue = {"ingredients": ingredients, "techniques": [], "restaurants": [], "planets": [], "chefs": [],
                     "families": [], "licences": []}
        policy = {**POLICY, "catalogue_max_bytes": 2000, "catalogue_max_terms": 5}
        selected, info = bounded_catalogue(catalogue, "Quali piatti usano la Polvere di Stelle?", policy)
        self.assertEqual(info["mode"], "preselected")
        self.assertEqual(selected["ingredients"][0], "polvere di stelle")
        self.assertLessEqual(len(selected["ingredients"]), 5)
        again = bounded_catalogue(catalogue, "Quali piatti usano la Polvere di Stelle?", policy)[0]
        self.assertEqual(again, selected)


if __name__ == "__main__":
    unittest.main()
