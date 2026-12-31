import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from typing import get_args
from pydantic import TypeAdapter
from hackapizza.cache import digest
from hackapizza.extract.pipeline import chat_json
from hackapizza.extract.schema import Menu, Rules, strict_json_schema
from hackapizza.llm import LLMResult, OpenAIGateway, ProviderError
from hackapizza.qa import pipeline as qa_pipeline
from hackapizza.qa.plan import (MANUAL_AUTHOR, Condition, PlannerCondition, PlannerNode, PlannerPlan, QueryPlan,
                                compile_plan, validate_plan_bounds)
from hackapizza.store.sqlite import build_store, connect_readonly
from test_qa import dataset

LEAF = {"kind": "condition", "conditions": [], "condition": {"field": "ingredient", "operator": "has", "values": ["A"], "number": None}}
KEYWORDS_NOT_SENT = {"minLength", "maxLength", "pattern", "const", "oneOf", "discriminator", "allOf", "not", "default", "title"}
LEAF_ADAPTER, NODE_ADAPTER = TypeAdapter(PlannerCondition), TypeAdapter(PlannerNode)


def walk(node):
    yield node
    for value in node.values() if isinstance(node, dict) else node if isinstance(node, list) else ():
        yield from walk(value)


class CapturingGateway:
    config = {"default_chat_model": "fixture-model", "models": {"fixture-model": {"reasoning_effort": "minimal"}}}

    def __init__(self, response):
        self.response, self.requests = response, []

    def invoke(self, request, **kwargs):
        self.requests.append((request, kwargs))
        return LLMResult({"choices": [{"message": {"content": json.dumps(self.response)}}]}, {"cache_hit": True, "cost_usd": "0"})


class PlannerSchemaTests(unittest.TestCase):
    def setUp(self):
        self.schema = strict_json_schema(PlannerPlan)
        self.defs = self.schema["$defs"]

    def test_strict_shape_enums_and_recursion(self):
        for node in walk(self.schema):
            if isinstance(node, dict) and node.get("type") == "object":
                self.assertEqual(node["required"], list(node["properties"]))
                self.assertIs(node["additionalProperties"], False)
        self.assertFalse(KEYWORDS_NOT_SENT & {key for node in walk(self.schema) if isinstance(node, dict) for key in node if key not in ("properties", "$defs")})
        self.assertNotIn("anyOf", self.schema)
        self.assertEqual(set(self.schema["properties"]), {"supported", "reason", "root"})
        leaves = [self.defs[ref["$ref"].rsplit("/", 1)[1]] for ref in self.defs["PlannerLeafNode"]["properties"]["condition"]["anyOf"]]
        for leaf in leaves:
            self.assertEqual(set(leaf["properties"]), set(Condition.model_fields))
        for name in ("field", "operator"):
            self.assertEqual({value for leaf in leaves for value in leaf["properties"][name]["enum"]},
                             set(get_args(Condition.model_fields[name].annotation)))
        refs = [{"$ref": f"#/$defs/{name}"} for name in ("PlannerGroup", "PlannerNot", "PlannerLeafNode")]
        for name in ("PlannerGroup", "PlannerNot", "PlannerLeafNode"):
            self.assertEqual(self.defs[name]["properties"]["conditions"]["items"], {"anyOf": refs})

    def test_extraction_schemas_are_unchanged(self):
        # Their hashes are part of the paid cache keys.
        self.assertEqual([digest(strict_json_schema(model)) for model in (Menu, Rules)],
                         ["931c78aea90f06fdf86b6fddccc6fcab0ea7597b19bf2576470fe58aced6d49d",
                          "8c3c58e4bf0283358d2458f87d0dadecda9c5ab47b63f4c9c84a28b361a07655"])

    def test_leaf_contract_accepts_exactly_what_the_executor_compiles(self):
        def accepted(check):
            try:
                check()
            except ValueError:
                return False
            return True

        fields, operators = (get_args(Condition.model_fields[name].annotation) for name in ("field", "operator"))
        for field, operator, count, number in itertools.product(fields, operators, range(3), (None, 0, 1, 2, 3)):
            leaf = {"field": field, "operator": operator, "values": ["a", "b"][:count], "number": number}
            plan = {"supported": True, "root": {"kind": "condition", "condition": leaf}}
            contract = accepted(lambda: LEAF_ADAPTER.validate_python(leaf))
            executor = accepted(lambda: compile_plan(QueryPlan.model_validate(plan)))
            if (field, operator, number) == ("technique", "has", 1) and count:
                expected = (False, True)  # redundant spelling the executor tolerates, never offered
            elif field in {"ingredient", "technique"} and operator == "at_least" and count and (number or 0) > count:
                expected = (True, False)  # a strict schema cannot compare a number with a list length
            else:
                expected = (executor, executor)
            self.assertEqual((contract, executor), expected, leaf)

    def test_malformed_nodes_are_impossible(self):
        condition = LEAF["condition"]
        for node in ({"kind": "all", "condition": None, "conditions": []},
                     {"kind": "any", "condition": condition, "conditions": [LEAF]},
                     {"kind": "not", "condition": None, "conditions": [LEAF, LEAF]},
                     {"kind": "condition", "condition": condition, "conditions": [LEAF]},
                     {"kind": "condition", "condition": None, "conditions": []},
                     {**LEAF, "kind": "unsupported"}, {**LEAF, "slot_id": "s1"}):
            with self.assertRaises(ValueError, msg=node):
                NODE_ADAPTER.validate_python(node)

    def test_invalid_field_and_operator_names_are_impossible(self):
        for field, operator in (("techniques", "has"), ("ingredient", "contains"), ("Ingredient", "has")):
            leaf = {**LEAF, "condition": {**LEAF["condition"], "field": field, "operator": operator}}
            with self.assertRaises(ValueError):
                PlannerPlan.model_validate({"supported": True, "reason": "", "root": leaf})

    def test_planner_payloads_are_valid_query_plans(self):
        root = {"kind": "all", "condition": None, "conditions": [LEAF, {"kind": "not", "condition": None, "conditions": [LEAF]}]}
        raw = PlannerPlan.model_validate({"supported": True, "reason": "", "root": root}).model_dump()
        validate_plan_bounds(raw)
        self.assertEqual(QueryPlan.model_validate(raw).root.conditions[1].kind, "not")
        refusal = PlannerPlan.model_validate({"supported": False, "reason": "x", "root": None}).model_dump()
        self.assertFalse(QueryPlan.model_validate(refusal).supported)

    def test_prompt_never_turns_unresolved_names_into_unsupported_plans(self):
        text = qa_pipeline.PLANNER_INSTRUCTION
        for forbidden in ("slot_id", "kind:'unsupported'", "is unresolved", "repair slot"):
            self.assertNotIn(forbidden, text)
        self.assertIn("question's own wording", text)
        self.assertIn("never a reason", text)
        self.assertIn("supported=false", text)

    def test_prompt_offers_distinct_category_counts_not_repeated_techniques(self):
        text = qa_pipeline.PLANNER_INSTRUCTION
        self.assertNotIn("technique has number=2", text)
        self.assertIn("family at_least ['surgelamento'] number2", text)
        self.assertIn("'una doppia cottura a vapore' is family at_least ['vapore'] number2", text)
        self.assertIn("not repetitions of one technique", text)

    def test_prompt_negates_other_fields_and_grades_an_ungraded_licence_as_zero(self):
        text = qa_pipeline.PLANNER_INSTRUCTION
        self.assertIn("'non su Asgard' not[planet has Asgard]", text)
        self.assertIn("Otherwise a licence named without a grade is at_least with number 0", text)
        root = node("not", leaf("planet", "has", ["Asgard"]))
        raw = PlannerPlan.model_validate({"supported": True, "reason": "", "root": root}).model_dump()
        compile_plan(QueryPlan.model_validate(raw))

    def test_prompt_compares_non_base_licences_and_ignores_generic_and_descriptive_words(self):
        text = qa_pipeline.PLANNER_INSTRUCTION
        self.assertIn("A licence with a stated grade is always supported; 'non base' without a grade is above_base", text)
        self.assertNotIn("give supported=false", text)
        self.assertIn("set a theme, add no condition; every named entity and verifiable condition stays mandatory", text)
        self.assertIn("only a proper name is a value: a generic noun such as 'un ristorante', 'un pianeta' or 'uno chef' adds no condition", text)

    def test_prompt_limits_the_quantity_predicate_to_known_ingredients(self):
        text = qa_pipeline.PLANNER_INSTRUCTION
        self.assertIn("known_quantities_legal has values=[] checks only the known regulated ingredients", text)
        self.assertIn("never proof that the dish is legal", text)
        self.assertIn("known_quantities_legal has []]", text)
        self.assertNotIn("legal_quantities", text)

    def test_versions(self):
        self.assertEqual(qa_pipeline.PLAN_VERSION, "bounded-plan-v12-base-licences")
        self.assertEqual(qa_pipeline.EXTRACTION_PIPELINE_VERSION, "bounded-plan-v3-entity-repair")

    def test_prompt_reads_the_manual_author_as_the_source_of_categories(self):
        text = qa_pipeline.PLANNER_INSTRUCTION
        for phrase in ("descritta nel di Sirius Cosmo", "dal nostro fidato di Sirius Cosmo", "adds no restaurant, chef or other condition", "family condition"):
            self.assertIn(phrase, text)


def node(kind, *children):
    return {"kind": kind, "condition": None, "conditions": list(children)}


def leaf(field, operator, values, number=None):
    return {"kind": "condition", "conditions": [], "condition": {"field": field, "operator": operator, "values": values, "number": number}}


class PlannerRequestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "s.sqlite"
        build_store(dataset(), {("Asgard", "Asgard"): 0, ("Asgard", "Namecc"): 10, ("Asgard", "Cybertron"): 20}, path)
        self.db = connect_readonly(path)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def answer(self, root, supported=True, db=None):
        gateway = CapturingGateway({"supported": supported, "reason": "", "root": root})
        return qa_pipeline.answer_structured("q", db or self.db, gateway)

    def test_recorded_public_plans_execute_or_name_the_violated_rule(self):
        # Recorded planner outputs of Public rows 26, 68, 94 and 100 (earlier contract), trees only.
        cut = "taglio a risonanza sonica rigenerativa"
        steam = "cottura a vapore ecodinamico bilanciato"
        smoke, grill = "affumicatura polarizzata a freddo iperbarico", "grigliatura plasma sintetico risonante"
        recorded = [
            (26, node("all", {**leaf("technique", "has", [cut]), "kind": "all", "conditions": [
                {**leaf("technique", "has", [steam]), "kind": "all"}]}), True,
             "Group or negation node cannot carry a condition"),
            (26, node("all", leaf("technique", "has", [cut]), leaf("technique", "at_least", [steam], 2)), True,
             "Count must be from 1 to the number of named values"),
            (68, node("all", leaf("technique", "within", [smoke, grill])), False, "unsupported"),
            (68, node("all", node("all", leaf("planet", "has", ["Namecc"]),
                                  node("any", leaf("technique", "has", [grill]), leaf("technique", "has", [smoke]))),
                      node("all")), True, "Empty boolean group"),
            (94, node("all", node("all", leaf("restaurant", "has", ["Cybe rtron"]))), False, "unsupported"),
            (94, node("all", node("all", leaf("planet", "within", ["cybertron"], 83), leaf("restaurant", "has", ["*"]),
                                  leaf("ingredient", "not_has", ["farina di nettuno"]))), True,
             "Numeric argument is not supported for this predicate"),
            (100, node("all", leaf("ingredient", "has", ["teste di idra"])), True, "executes"),
            (100, node("all", leaf("ingredient", "has", ["Teste di Idra"]),
                       leaf("technique", "has", ["Marinatura a Infusione Gravitazionale"]),
                       leaf("chef_licensed", "within", [])), True,
             "Unsupported field and operator pair or value count"),
        ]
        for row, root, supported, expected in recorded:
            result = self.answer(root, supported)
            if expected == "executes":
                self.assertIn(result["status"], {"complete", "partial"}, row)
            elif expected == "unsupported":
                self.assertEqual(result["status"], "unsupported", row)
            else:
                self.assertEqual((result["status"], result.get("rejection")), ("invalid_plan", expected), row)

    def test_rejections_carry_fixed_text_without_plan_values(self):
        self.assertEqual(self.answer(None)["rejection"], "Supported plan has no root node")
        self.assertEqual(self.answer(node("not", LEAF, LEAF))["rejection"], "Negation requires exactly one child")
        secret = self.answer({**LEAF, "secret-value": 1})
        self.assertNotIn("secret-value", secret["rejection"])
        fallback_primary = qa_pipeline.answer_question("q", variant="structured", gateway=CapturingGateway([]),
                                                       mapping={}, connection=self.db)
        self.assertEqual(fallback_primary["rejection"], "Plan must be an object")

    def test_manual_author_is_no_restaurant_or_chef_unless_stored(self):
        for field in ("restaurant", "chef"):
            result = self.answer(node("all", leaf(field, "has", [MANUAL_AUTHOR.upper()])))
            self.assertEqual(result.get("rejection"), "The manual author is not a restaurant or chef")
        data = dataset()
        data["menus"][0]["value"]["chef"] = MANUAL_AUTHOR
        path = Path(self.tmp.name) / "author.sqlite"
        build_store(data, {("Asgard", "Asgard"): 0}, path)
        with connect_readonly(path) as db:
            self.assertEqual(self.answer(leaf("chef", "has", [MANUAL_AUTHOR]), db=db)["ids"], [1, 2])

    def test_request_is_native_strict_schema_and_passes_gateway_allow_list(self):
        gateway = CapturingGateway({"supported": True, "reason": "", "root": LEAF})
        result = qa_pipeline.answer_structured("synthetic question", self.db, gateway)
        self.assertEqual(result["ids"], [1])
        (request, kwargs), = gateway.requests
        form = request["response_format"]
        self.assertEqual(form["type"], "json_schema")
        self.assertIs(form["json_schema"]["strict"], True)
        self.assertEqual(form["json_schema"]["schema"], strict_json_schema(PlannerPlan))
        self.assertEqual(kwargs["stage"], "query_plan")
        self.assertEqual(request["messages"][0]["content"], qa_pipeline.PLANNER_INSTRUCTION)
        with tempfile.TemporaryDirectory() as directory:
            real = OpenAIGateway(Path(directory) / "cache", Path(directory) / "ledger.sqlite", offline=True)
            model = real.config["default_chat_model"]
            real_request = {**request, "model": model, "reasoning_effort": real.config["models"][model]["reasoning_effort"]}
            real._bounds("chat/completions", real_request)

    def test_message_puts_names_only_catalogue_before_the_question(self):
        self.assertTrue(self.db.execute("SELECT 1 FROM rules").fetchone())
        gateway = CapturingGateway({"supported": True, "reason": "", "root": LEAF})
        for question in ("first question", "another one"):
            qa_pipeline.answer_structured(question, self.db, gateway)
        first, second = (request["messages"][1]["content"] for request, _ in gateway.requests)
        self.assertEqual(list(json.loads(first)), ["catalogue", "question"])
        self.assertNotIn("rules", json.loads(first)["catalogue"])
        self.assertEqual(first.split('"first question"')[0], second.split('"another one"')[0])

    def test_extraction_chat_model_stays_out_of_the_answer_request_identity(self):
        gateway = CapturingGateway({"supported": True, "reason": "", "root": LEAF})
        for config in ({}, {"extraction_chat_model": "other"}):
            qa_pipeline.answer_structured("q", self.db, gateway, config=config)
        (first, second) = [(request, kwargs["config_hash"]) for request, kwargs in gateway.requests]
        self.assertEqual(first, second)

    def planner_identities(self, *configs):
        gateway = CapturingGateway({"supported": True, "reason": "", "root": LEAF})
        for config in configs:
            qa_pipeline.answer_structured("q", self.db, gateway, config=config)
        return [(request, kwargs["config_hash"]) for request, kwargs in gateway.requests]

    def test_reasoning_effort_and_repeat_change_only_what_they_name(self):
        plain, effort, repeated, again, third = self.planner_identities(
            {}, {"reasoning_effort": "high"}, {"repeat": 2}, {"repeat": 2}, {"repeat": 3})
        # Without the keys the identity is the one recorded before they existed.
        catalogue = json.loads(plain[0]["messages"][1]["content"])["catalogue"]
        self.assertEqual(plain[1], digest({"planner_version": qa_pipeline.PLAN_VERSION, "catalogue_hash": digest(catalogue),
                                           "chat_model": "fixture-model", "schema_hash": digest(strict_json_schema(PlannerPlan))}))
        self.assertEqual(plain[0]["reasoning_effort"], "minimal")
        self.assertEqual(effort, ({**plain[0], "reasoning_effort": "high"}, plain[1]))
        self.assertEqual(repeated[0], plain[0])
        self.assertEqual(repeated, again)
        self.assertEqual(len({plain[1], repeated[1], third[1]}), 3)

    def test_invalid_repeat_is_an_error_not_an_abstention(self):
        gateway = CapturingGateway({"supported": False, "reason": "x", "root": None})
        for repeat in (1, 0, True, "2", 2.0, None):
            with self.assertRaisesRegex(ProviderError, "repeat"):
                qa_pipeline.answer_question("q", variant="structured", gateway=gateway, mapping={},
                                            connection=self.db, config={"repeat": repeat})
        self.assertFalse(gateway.requests)

    def test_planner_keys_stay_out_of_retrieval_requests(self):
        class Gateway(CapturingGateway):
            config = {**CapturingGateway.config, "embedding_model": "fake-embed"}

            def invoke(self, request, **kwargs):
                if "input" not in request:
                    return super().invoke(request, **kwargs)
                self.requests.append((request, kwargs))
                return LLMResult({"data": [{"index": 0, "embedding": [1.0, 0.0]}]}, {})

        index = {"vectors": [[1.0, 0.0]], "chunks": [{"source": "s", "page": 1, "start": 0, "text": "t"}]}
        runs = []
        for config in ({}, {"reasoning_effort": "high", "repeat": 2}):
            gateway = Gateway({"answers": []})
            qa_pipeline.answer_question("q", variant="hybrid", gateway=gateway, mapping={}, index=index, config=config)
            runs.append([(request, kwargs["config_hash"]) for request, kwargs in gateway.requests])
        self.assertEqual(len(runs[0]), 2)
        self.assertEqual(*runs)

    def test_planner_keys_stay_out_of_the_extraction_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            config, ingested = Path(directory) / "config.json", Path(directory) / "ingested.json"
            config.write_text(json.dumps({"chat_model": "m", "reasoning_effort": "high", "repeat": 2}))
            ingested.write_text("{}")
            args = SimpleNamespace(config=config, ingested=ingested, online=False, out=Path(directory) / "out.json")
            with patch.object(qa_pipeline, "extract_corpus", return_value={"menus": [], "rules": [], "failures": []}) as extract:
                qa_pipeline.run_extract(args)
        self.assertEqual(extract.call_args.kwargs["config"], {"chat_model": "m"})

    def test_schema_keys_the_request_identity(self):
        gateway = CapturingGateway({"supported": False, "reason": "x", "root": None})
        config = {"chat_model": "fixture-model"}
        chat_json(gateway, "s", "u", config=config, stage="query_plan", schema=PlannerPlan)
        chat_json(gateway, "s", "u", config=config, stage="query_plan")
        (_, structured), (_, plain) = gateway.requests
        self.assertNotEqual(structured["config_hash"], plain["config_hash"])
        self.assertEqual(structured["config_hash"], digest({**config, "schema_hash": digest(strict_json_schema(PlannerPlan))}))

    def test_unsupported_reply_is_an_abstention_not_a_failure(self):
        gateway = CapturingGateway({"supported": False, "reason": "semantics", "root": None})
        self.assertEqual(qa_pipeline.answer_structured("q", self.db, gateway)["status"], "unsupported")


if __name__ == "__main__":
    unittest.main()
