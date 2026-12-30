"""Offline adversarial fixtures for the single bounded hybrid repair attempt."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from hackapizza.llm import LLMResult
from hackapizza.qa.pipeline import answer_question, answer_structured
from hackapizza.qa.plan import QueryPlan, UnsupportedPlan, compile_plan, execute_plan, validate_plan_bounds
from hackapizza.qa.repair import assemble_repair, planner_catalogue, repair_plan, repair_slots
from hackapizza.store.sqlite import build_store, connect_readonly
from test_qa import condition
from test_qa import dataset


QUESTION = "con alias A oppure T, senza B, entro limiti legali"
CHUNK = {"source": "synthetic", "source_sha256": "abc", "page": 1, "start": 0,
         "text": "alias A è noto anche come A. Dish with A and T. R on Asgard. C è il chef."}
INDEX = {"chunks": [CHUNK], "vectors": [[1.0, 0.0]], "source_identity": "source-fixture"}


def slot(slot_id="s1", field="ingredient", values=None, operator="has", number=None):
    return {"kind": "unsupported", "slot_id": slot_id, "constraint": "alias A",
            "condition": {"field": field, "operator": operator, "values": values or ["alias A"], "number": number}}


def partial_plan():
    return {"supported": False, "reason": "unresolved entity alias", "root": {"kind": "all", "conditions": [
        {"kind": "any", "conditions": [slot(), condition("technique", values=["T"])]},
        {"kind": "not", "conditions": [condition("ingredient", values=["B"])]},
        condition("known_quantities_legal"), condition("chef_licensed"),
        condition("chef_licence", "at_least", ["Q"], 2)]}}


def patch_response():
    return {"patches": [{"slot_id": "s1", "condition": {"field": "ingredient", "operator": "has",
                         "values": ["a"], "number": None},
                         "evidence": [{"value_index": 0, "source": "synthetic", "source_sha256": "abc",
                                       "page": 1, "quote": "alias A è noto anche come A."}]}]}


def slot_repair_answer(question, gateway, connection, index, config=None):
    """Slot-repair orchestration exercised directly; no variant dispatches it any more.

    The native planner schema cannot emit `unsupported` slot nodes, so structured_fallback now answers
    invalid_plan/unsupported statuses with hybrid retrieval (tests/test_fallback.py). repair.py stays a
    tested library for plans that carry explicit slots.
    """
    answer = answer_structured(question, connection, gateway, config=config)
    if answer["status"] not in {"unsupported", "invalid_plan"}:
        return answer
    primary = {key: answer[key] for key in ("status", "reason", "error_type", "plan", "calls") if key in answer}
    try:
        validate_plan_bounds(answer.get("plan"))
        plan = QueryPlan.model_validate(answer["plan"])
    except (ValueError, KeyError, TypeError):
        return {**answer, "primary": primary, "repair": {"status": "ineligible", "attempts": 0}}
    repaired, record, calls = repair_plan(question, plan, connection, index, gateway, config=config)
    if repaired is None:
        return {**answer, "primary": primary, "repair": record, "calls": answer["calls"] + calls}
    return {**execute_plan(connection, repaired, config=config), "primary": primary,
            "plan": repaired.model_dump(), "repair": record, "calls": answer["calls"] + calls}


class FixtureGateway:
    config = {"default_chat_model": "fixture-model", "embedding_model": "fixture-embedding",
              "models": {"fixture-model": {"reasoning_effort": "minimal"}}}

    def __init__(self, primary, secondary=None):
        self.primary, self.secondary = primary, secondary
        self.requests = []

    def invoke(self, request, **kwargs):
        self.requests.append((request, kwargs))
        if kwargs.get("endpoint") == "embeddings":
            response = {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}
        else:
            value = self.primary if kwargs["stage"] == "query_plan" else self.secondary
            content = value if isinstance(value, str) else json.dumps(value)
            response = {"choices": [{"message": {"content": content}}]}
        return LLMResult(response, {"cache_hit": True, "cache_key": f"fixture-{len(self.requests)}",
                                    "cost_usd": "0", "request_id": f"request-{len(self.requests)}"})


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = self.store(dataset())

    def store(self, data):
        path = Path(self.tmp.name) / f"store-{len(list(Path(self.tmp.name).glob('*.sqlite')))}.sqlite"
        build_store(data, {("Asgard", "Asgard"): 0}, path)
        return connect_readonly(path)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def answer(self, primary=None, secondary=None, **kwargs):
        gateway = FixtureGateway(primary if primary is not None else partial_plan(),
                                 secondary if secondary is not None else patch_response())
        result = slot_repair_answer(QUESTION, gateway, self.db, kwargs.pop("index", INDEX), **kwargs)
        return result, gateway

    def test_success_preserves_nested_not_or_and_every_protected_leaf(self):
        original = partial_plan()
        result, gateway = self.answer(original)
        self.assertEqual(result["ids"], [1])
        self.assertEqual(result["unresolved_ids"], [2])
        self.assertEqual(result["repair"]["status"], "accepted")
        self.assertEqual(result["repair"]["attempts"], 1)
        self.assertEqual(result["primary"]["status"], "unsupported")
        self.assertEqual(result["primary"]["reason"], original["reason"])
        self.assertEqual(result["plan"]["root"]["kind"], "all")
        self.assertEqual(result["plan"]["root"]["conditions"][0]["kind"], "any")
        expected = QueryPlan.model_validate(original).model_dump()["root"]
        actual = result["plan"]["root"]
        self.assertEqual(actual["conditions"][1:], expected["conditions"][1:])
        self.assertEqual(actual["conditions"][0]["conditions"][1], expected["conditions"][0]["conditions"][1])
        stages = [kwargs["stage"] for _, kwargs in gateway.requests]
        self.assertEqual(stages, ["query_plan", "embedding", "query_plan_repair"])
        self.assertEqual([call["stage"] for call in result["calls"]], stages)
        self.assertTrue(all(call["cache_hit"] and call["request_hash"] for call in result["calls"]))
        self.assertEqual(result["repair"]["retrieval"]["hybrid"], True)
        self.assertTrue(result["repair"]["context_hash"])
        self.assertTrue(result["evidence"])
        self.assertEqual(gateway.requests[-1][0]["model"], gateway.requests[0][0]["model"])
        self.assertEqual(gateway.requests[-1][0]["max_completion_tokens"], 4000)

    def test_hybrid_retrieval_is_requested_exactly_once(self):
        from hackapizza.qa.retrieval import retrieve
        with patch("hackapizza.qa.repair.retrieve", wraps=retrieve) as mocked:
            self.answer()
        mocked.assert_called_once()
        self.assertTrue(mocked.call_args.kwargs["hybrid"])

    def test_repair_keeps_legal_unknown_when_coverage_missing(self):
        data = dataset()
        data["rules"][0]["value"]["coverage"] = []
        data["rules"][0]["value"]["reviewed_quantities"] = []
        self.db.close()
        self.db = self.store(data)
        result, _ = self.answer()
        self.assertEqual(result["repair"]["status"], "accepted")
        self.assertEqual(result["ids"], [])
        self.assertEqual(result["unresolved_ids"], [1, 2])
        self.assertEqual(result["status"], "partial")

    def test_dietary_supported_leaf_remains_unknown_after_entity_repair(self):
        primary = partial_plan()
        primary["root"]["conditions"].append(condition("dietary", values=["vegan"]))
        result, _ = self.answer(primary)
        self.assertEqual(result["repair"]["status"], "accepted")
        self.assertEqual(result["ids"], [])
        self.assertEqual(result["unresolved_ids"], [1, 2])

    def test_valid_complete_empty_and_partial_do_not_trigger_repair(self):
        absent_planet = {"kind": "not", "conditions": [condition("planet", values=["Asgard"])]}
        for root, status in [(absent_planet, "complete"), (condition("ingredient", values=["missing"]), "partial")]:
            with self.subTest(root=root["kind"]):
                result, gateway = self.answer({"supported": True, "root": root})
                self.assertEqual(result["ids"], [])
                self.assertEqual(result["status"], status)
                self.assertEqual(len(gateway.requests), 1)
                self.assertNotIn("repair", result)

    def test_structured_ablation_never_repairs_an_entity_slot(self):
        gateway = FixtureGateway(partial_plan(), patch_response())
        result = answer_question(QUESTION, variant="structured", gateway=gateway, mapping={},
                                 connection=self.db, index=INDEX)
        self.assertEqual(result["status"], "unsupported")
        self.assertEqual(len(gateway.requests), 1)

    def test_rootless_invalid_json_schema_and_whole_semantics_never_retrieve(self):
        for primary in [{"supported": False, "reason": "unknown legal semantics", "root": None},
                        "invalid-json", {"supported": False, "root": {"kind": "bad"}},
                        {"supported": False, "root": condition("known_quantities_legal")}]:
            with self.subTest(primary=primary):
                result, gateway = self.answer(primary)
                self.assertEqual(result["ids"], [])
                self.assertEqual(result["repair"]["status"], "ineligible")
                self.assertEqual(len(gateway.requests), 1)
                self.assertEqual(len(result["calls"]), 1)
                self.assertEqual(result["calls"][0]["request_id"], "request-1")

    def test_schema_and_json_failure_retains_both_paid_chat_call_records(self):
        for secondary in ["invalid-json", {"patches": [{"slot_id": "s1"}]}, {"patches": []}]:
            with self.subTest(secondary=secondary):
                result, gateway = self.answer(secondary=secondary)
                self.assertEqual(result["ids"], [])
                self.assertEqual(result["repair"]["status"], "rejected")
                self.assertEqual(result["repair"]["attempts"], 1)
                self.assertEqual(len(gateway.requests), 3)
                self.assertEqual(len(result["calls"]), 3)
                self.assertEqual(result["calls"][-1]["request_id"], "request-3")
                self.assertEqual(result["primary"]["calls"][0], result["calls"][0])

    def test_compiler_refuses_unresolved_slots_even_with_supported_flag(self):
        primary = partial_plan()
        primary["supported"] = True
        with self.assertRaises(UnsupportedPlan):
            compile_plan(QueryPlan.model_validate(primary))
        result, _ = self.answer(primary)
        self.assertEqual(result["repair"]["status"], "accepted")

    def test_protected_slots_invalid_operators_and_duplicate_ids_are_ineligible(self):
        invalid = []
        for field in ["known_quantities_legal", "chef_licensed", "dietary", "chef_licence", "required_licence", "distance"]:
            invalid.append({"supported": False, "root": slot(field=field)})
        invalid.extend([
            {"supported": False, "root": slot(operator="within")},
            {"supported": False, "root": slot(number=2)},
            {"supported": False, "root": {"kind": "all", "conditions": [slot(), slot()]}},
            {"supported": False, "root": {"kind": "all", "conditions": [slot(), condition("planet", "only", ["Asgard"])]}},
        ])
        invented = {"supported": False, "root": slot()}
        invented["root"]["constraint"] = "not in the question"
        invalid.append(invented)
        for primary in invalid:
            with self.subTest(primary=primary):
                result, gateway = self.answer(primary)
                self.assertEqual(result["ids"], [])
                self.assertEqual(result["repair"]["status"], "ineligible")
                self.assertEqual(len(gateway.requests), 1)

    def test_malicious_patches_cannot_rewrite_drop_move_or_expand_the_tree(self):
        catalogue = planner_catalogue(self.db)
        primary = QueryPlan.model_validate(partial_plan())
        candidates = []
        for key, value in [("root", {"kind": "condition"}), ("ids", [1]), ("supported", True)]:
            response = patch_response()
            response[key] = value
            candidates.append(response)
        for key, value in [("field", "known_quantities_legal"), ("operator", "not_has"), ("number", 1),
                           ("values", []), ("values", ["a", "b"]), ("values", ["fabricated"])]:
            response = patch_response()
            response["patches"][0]["condition"][key] = value
            candidates.append(response)
        response = patch_response()
        response["patches"][0]["slot_id"] = "another-position"
        candidates.append(response)
        response = patch_response()
        response["patches"].append(copy.deepcopy(response["patches"][0]))
        candidates.append(response)
        candidates.append({"patches": []})
        response = patch_response()
        response["patches"][0]["conditions"] = [condition("ingredient", values=["a"])]
        candidates.append(response)
        for response in candidates:
            with self.subTest(response=response), self.assertRaises((UnsupportedPlan, ValidationError)):
                assemble_repair(primary, response, catalogue, [CHUNK])

    def test_quotes_require_exact_source_identity_and_original_canonical_association(self):
        for key, value in [("quote", "invented quote alias A means A"), ("quote", "Dish with A and T."),
                           ("source", "wrong"), ("source_sha256", "wrong"), ("page", 2), ("value_index", 1)]:
            response = patch_response()
            response["patches"][0]["evidence"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(UnsupportedPlan):
                assemble_repair(QueryPlan.model_validate(partial_plan()), response, planner_catalogue(self.db), [CHUNK])
        response = patch_response()
        response["patches"][0]["evidence"].append(copy.deepcopy(response["patches"][0]["evidence"][0]))
        with self.assertRaises(UnsupportedPlan):
            assemble_repair(QueryPlan.model_validate(partial_plan()), response, planner_catalogue(self.db), [CHUNK])

    def test_cooccurrence_negation_and_cross_clause_mentions_cannot_create_an_alias(self):
        for text, quote in [
            ("alias A e A sono ingredienti diversi.", "alias A e A sono ingredienti diversi."),
            ("alias A non è noto anche come A.", "alias A non è noto anche come A."),
            ("Non è vero che alias A è noto anche come A.", "alias A è noto anche come A."),
            ("alias A è presente, mentre A è un ingrediente.", "alias A è presente, mentre A è un ingrediente."),
            ("alias A è noto anche come A se e solo se vietato.", "alias A è noto anche come A"),
        ]:
            source = {**CHUNK, "text": text}
            response = patch_response()
            response["patches"][0]["evidence"][0]["quote"] = quote
            with self.subTest(text=text), self.assertRaises(UnsupportedPlan):
                assemble_repair(QueryPlan.model_validate(partial_plan()), response, planner_catalogue(self.db), [source])

    def test_full_pipeline_rejects_wrapped_negation_qualifiers_and_unknown_boundaries(self):
        quote = "alias A è noto anche come A."
        sources = [
            {**CHUNK, "text": prefix + quote}
            for prefix in ("Non è vero che\n", "Non è vero che\r\n", "alias negato: non\n",
                           "Non\nè\nvero che\n", "A è un ingrediente, mentre\n")
        ] + [
            {**CHUNK, "text": quote, "start": 80},
            {**CHUNK, "text": quote, "page": 2},
            {**CHUNK, "text": quote, "page": 0},
            {k: v for k, v in {**CHUNK, "text": quote}.items() if k != "start"},
            {**CHUNK, "text": quote + " Non è vero che\n" + quote},
            {**CHUNK, "text": "Non è vero che\n" + quote + " " + quote},
        ]
        for source in sources:
            with self.subTest(source=source):
                response = patch_response()
                response["patches"][0]["evidence"][0]["page"] = source["page"]
                result, gateway = self.answer(secondary=response, index={**INDEX, "chunks": [source]})
                self.assertEqual(result["ids"], [])
                self.assertEqual(result["repair"]["status"], "rejected")
                self.assertEqual(len(gateway.requests), 3)
        for suffix in ("\nse e solo se vietato.", "\r\nma questa affermazione è falsa.", ""):
            response = patch_response()
            response["patches"][0]["evidence"][0]["quote"] = quote[:-1]
            source = {**CHUNK, "text": quote[:-1] + suffix}
            result, _ = self.answer(secondary=response, index={**INDEX, "chunks": [source]})
            self.assertEqual(result["ids"], [])
            self.assertEqual(result["repair"]["status"], "rejected")

    def test_full_pipeline_checks_every_matching_context(self):
        quote = "alias A è noto anche come A."
        chunks = [{**CHUNK, "text": quote},
                  {**CHUNK, "text": "Non è vero che\n" + quote}]
        result, _ = self.answer(index={**INDEX, "chunks": chunks, "vectors": [[1, 0], [1, 0]]})
        self.assertEqual(result["ids"], [])
        self.assertEqual(result["repair"]["status"], "rejected")

    def test_full_pipeline_accepts_explicit_statement_after_real_boundary(self):
        for source in ({**CHUNK, "text": "\r\nalias A è noto anche come A."},
                       {**CHUNK, "start": 80, "page": 2,
                        "text": "Previous sentence.\nalias A è noto anche come A."}):
            response = patch_response()
            response["patches"][0]["evidence"][0]["page"] = source["page"]
            result, _ = self.answer(secondary=response, index={**INDEX, "chunks": [source]})
            self.assertEqual(result["repair"]["status"], "accepted")
            self.assertEqual(result["ids"], [1])

    def test_selected_policy_is_the_policy_read_by_repair(self):
        selected = Path(self.tmp.name) / "selected-policy.json"
        selected.write_text(json.dumps({"statement_templates": [], "bidirectional": False}))
        result, _ = self.answer(config={"repair_policy": str(selected)})
        self.assertEqual(result["repair"]["status"], "rejected")
        self.assertEqual(result["ids"], [])

    def test_normalized_identity_and_reversed_explicit_alias_are_accepted(self):
        primary = partial_plan()
        primary["root"]["conditions"][0]["conditions"][0]["condition"]["values"] = ["A"]
        response = patch_response()
        response["patches"][0]["evidence"][0]["quote"] = "Dish with A and T."
        assembled, _ = assemble_repair(QueryPlan.model_validate(primary), response, planner_catalogue(self.db), [CHUNK])
        self.assertEqual(assembled.root.conditions[0].conditions[0].condition.values, ["a"])
        source = {**CHUNK, "text": "A è anche chiamata alias A."}
        response["patches"][0]["evidence"][0]["quote"] = source["text"]
        assembled, _ = assemble_repair(QueryPlan.model_validate(partial_plan()), response, planner_catalogue(self.db), [source])
        self.assertEqual(assembled.root.conditions[0].conditions[0].condition.values, ["a"])

    def test_depth_node_child_and_slot_bounds_are_enforced_before_retrieval(self):
        deep = slot()
        for _ in range(7):
            deep = {"kind": "not", "conditions": [deep]}
        wide = {"kind": "all", "conditions": [slot(str(i)) for i in range(21)]}
        many_nodes = {"kind": "all", "conditions": [
            {"kind": "all", "conditions": [condition("ingredient", values=["a"]) for _ in range(20)]}
            for _ in range(3)]}
        many_slots = {"kind": "all", "conditions": [
            {"kind": "all", "conditions": [slot(f"s{i}-{j}") for j in range(11)]} for i in range(2)]}
        for root in [deep, wide, many_nodes, many_slots]:
            primary = {"supported": False, "root": root}
            with self.subTest(root=root):
                result, gateway = self.answer(primary)
                self.assertEqual(result["ids"], [])
                self.assertEqual(result["repair"]["status"], "ineligible")
                self.assertEqual(len(gateway.requests), 1)
        with self.assertRaises(UnsupportedPlan):
            validate_plan_bounds({"supported": False, "root": deep})
        with self.assertRaises(UnsupportedPlan):
            repair_slots(QueryPlan.model_validate({"supported": False, "root": many_slots}))


if __name__ == "__main__":
    unittest.main()
