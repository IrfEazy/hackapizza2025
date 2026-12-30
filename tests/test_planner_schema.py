import json
import tempfile
import unittest
from pathlib import Path
from typing import get_args
from hackapizza.cache import digest
from hackapizza.extract.pipeline import chat_json
from hackapizza.extract.schema import strict_json_schema
from hackapizza.llm import LLMResult, OpenAIGateway
from hackapizza.qa import pipeline as qa_pipeline
from hackapizza.qa.plan import Condition, PlannerCondition, PlannerNode, PlannerPlan, QueryPlan, validate_plan_bounds
from hackapizza.store.sqlite import build_store, connect_readonly
from test_qa import dataset

LEAF = {"kind": "condition", "conditions": [], "condition": {"field": "ingredient", "operator": "has", "values": ["A"], "number": None}}
KEYWORDS_NOT_SENT = {"minLength", "maxLength", "pattern", "minItems", "maxItems", "maximum", "minimum", "default", "title"}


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
        condition, node = self.defs["PlannerCondition"]["properties"], self.defs["PlannerNode"]["properties"]
        self.assertEqual(condition["field"]["enum"], list(get_args(Condition.model_fields["field"].annotation)))
        self.assertEqual(condition["operator"]["enum"], list(get_args(Condition.model_fields["operator"].annotation)))
        self.assertEqual(node["kind"]["enum"], ["all", "any", "not", "condition"])
        self.assertEqual(node["conditions"]["items"], {"$ref": "#/$defs/PlannerNode"})
        self.assertEqual(set(node), {"kind", "conditions", "condition"})
        self.assertEqual(set(self.schema["properties"]), {"supported", "reason", "root"})
        self.assertEqual(set(condition), {"field", "operator", "values", "number"})

    def test_invalid_field_and_operator_names_are_impossible(self):
        for field, operator in (("techniques", "has"), ("ingredient", "contains"), ("Ingredient", "has")):
            leaf = {**LEAF, "condition": {**LEAF["condition"], "field": field, "operator": operator}}
            with self.assertRaises(ValueError):
                PlannerPlan.model_validate({"supported": True, "reason": "", "root": leaf})
        with self.assertRaises(ValueError):
            PlannerNode.model_validate({**LEAF, "kind": "unsupported"})
        with self.assertRaises(ValueError):
            PlannerNode.model_validate({**LEAF, "slot_id": "s1"})
        self.assertEqual(set(PlannerCondition.model_fields), set(Condition.model_fields))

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

    def test_prompt_limits_the_quantity_predicate_to_known_ingredients(self):
        text = qa_pipeline.PLANNER_INSTRUCTION
        self.assertIn("known_quantities_legal has values=[] checks only the known regulated ingredients", text)
        self.assertIn("never proof that the dish is legal", text)
        self.assertIn("known_quantities_legal has []]", text)
        self.assertNotIn("legal_quantities", text)

    def test_versions(self):
        self.assertNotEqual(qa_pipeline.PLAN_VERSION, "bounded-plan-v7-distinct-category-techniques")
        self.assertEqual(qa_pipeline.EXTRACTION_PIPELINE_VERSION, "bounded-plan-v3-entity-repair")


class PlannerRequestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "s.sqlite"
        build_store(dataset(), {("Asgard", "Asgard"): 0, ("Asgard", "Namecc"): 10}, path)
        self.db = connect_readonly(path)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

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
