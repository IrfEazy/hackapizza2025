"""structured_fallback answers with hybrid retrieval only for invalid_plan or unsupported structured statuses."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hackapizza.cache import digest
from hackapizza.llm import LLMResult
from hackapizza.qa import retrieval
from hackapizza.qa.pipeline import answer_question
from hackapizza.store.sqlite import build_store, connect_readonly
from test_qa import condition, dataset

CHUNK = {"source": "synthetic", "source_sha256": "abc", "page": 1, "start": 0, "text": "Dish with A and T."}
INDEX = {"chunks": [CHUNK], "vectors": [[1.0, 0.0]], "source_identity": "fixture"}
MAPPING = {"Dish": 1, "Unknown": 2}


class Gateway:
    config = {"default_chat_model": "fixture-model", "embedding_model": "fixture-embedding",
              "models": {"fixture-model": {"reasoning_effort": "minimal"}}}

    def __init__(self, plan):
        self.plan, self.requests = plan, []

    def invoke(self, request, **kwargs):
        self.requests.append((request, kwargs))
        n = len(self.requests)
        if kwargs.get("endpoint") == "embeddings":
            response = {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}
        else:
            value = self.plan if kwargs["stage"] == "query_plan" else {"answers": [{"name": "Dish"}]}
            response = {"choices": [{"message": {"content": value if isinstance(value, str) else json.dumps(value)}}]}
        return LLMResult(response, {"cache_hit": True, "cache_key": f"k{n}", "cost_usd": "0", "request_id": f"r{n}"})

    def stages(self):
        return [kwargs["stage"] for _, kwargs in self.requests]


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "store.sqlite"
        build_store(dataset(), {("Asgard", "Asgard"): 0}, path)
        self.db = connect_readonly(path)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def answer(self, plan, variant="structured_fallback", **kwargs):
        gateway = Gateway(plan)
        result = answer_question("domanda", variant=variant, gateway=gateway, mapping=MAPPING, connection=self.db,
                                 index=kwargs.pop("index", INDEX), **kwargs)
        return result, gateway

    def assert_fallback(self, result, gateway, status):
        self.assertEqual(result["method"], "hybrid_fallback")
        self.assertEqual(result["ids"], [1])
        self.assertEqual(result["primary"]["status"], status)
        self.assertEqual(gateway.stages(), ["query_plan", "embedding", "retrieval_answer"])
        self.assertEqual(len(result["calls"]), 3)
        self.assertEqual(result["calls"][0]["stage"], "query_plan")
        self.assertEqual([call["request_id"] for call in result["calls"]], ["r1", "r2", "r3"])

    def test_invalid_plan_falls_back_to_hybrid_retrieval(self):
        for plan in ("not-json", {"supported": True, "reason": "x", "root": {"kind": "bad"}}):
            with self.subTest(plan=plan):
                result, gateway = self.answer(plan)
                self.assert_fallback(result, gateway, "invalid_plan")
                self.assertIn("error_type", result["primary"])

    def test_unsupported_falls_back_and_records_the_failed_plan(self):
        plan = {"supported": False, "reason": "semantica non rappresentabile", "root": None}
        result, gateway = self.answer(plan)
        self.assert_fallback(result, gateway, "unsupported")
        self.assertEqual(result["primary"]["reason"], plan["reason"])
        self.assertEqual(result["primary"]["plan"], plan)
        self.assertEqual(len(result["primary"]["calls"]), 1)

    def test_fallback_uses_the_hybrid_answer_path(self):
        plan = {"supported": False, "reason": "x", "root": None}
        with patch("hackapizza.qa.pipeline.answer_retrieval", wraps=retrieval.answer_retrieval) as mocked:
            self.answer(plan)
        self.assertTrue(mocked.call_args.kwargs["hybrid"])

    def test_structured_variant_never_falls_back(self):
        result, gateway = self.answer({"supported": False, "reason": "x", "root": None}, variant="structured")
        self.assertEqual(result["status"], "unsupported")
        self.assertEqual(result["method"], "structured")
        self.assertEqual(gateway.stages(), ["query_plan"])

    def test_partial_empty_and_unknown_keep_the_structured_result(self):
        absent = {"kind": "not", "conditions": [condition("planet", values=["Asgard"])]}
        cases = [(absent, "complete"), (condition("ingredient", values=["missing"]), "partial")]
        for root, status in cases:
            with self.subTest(status=status):
                result, gateway = self.answer({"supported": True, "reason": "x", "root": root})
                self.assertEqual(result["status"], status)
                self.assertEqual(result["ids"], [])
                self.assertEqual(result["method"], "structured")
                self.assertEqual(gateway.stages(), ["query_plan"])
        data = dataset()
        data["rules"][0]["value"]["reviewed_quantities"] = []
        path = Path(self.tmp.name) / "unknown.sqlite"
        build_store(data, {("Asgard", "Asgard"): 0}, path)
        with connect_readonly(path) as unknown_db:
            gateway = Gateway({"supported": True, "reason": "x", "root": condition("known_quantities_legal")})
            result = answer_question("domanda", variant="structured_fallback", gateway=gateway, mapping=MAPPING,
                                     connection=unknown_db, index=INDEX)
        self.assertEqual(result["method"], "structured")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["ids"], [])
        self.assertTrue(result.get("unknown_ids") or result.get("unresolved_ids"))
        self.assertEqual(gateway.stages(), ["query_plan"])

    def test_fallback_requires_an_index(self):
        with self.assertRaises(ValueError):
            self.answer({"supported": False, "reason": "x", "root": None}, index=None)

    def test_embedding_identity_is_independent_of_retrieval_version(self):
        self.assertEqual(retrieval.EMBEDDING_VERSION, "raw-source-rrf-v2")
        expected = digest({"embedding_version": "raw-source-rrf-v2", "dimensions": 512})
        hashes = []
        for version in (retrieval.RETRIEVAL_VERSION, "raw-source-rrf-v99-other"):
            gateway = Gateway(None)
            with patch.object(retrieval, "RETRIEVAL_VERSION", version):
                retrieval.answer_retrieval(INDEX, "domanda", MAPPING, gateway, hybrid=True)
            hashes.append(gateway.requests[0][1]["config_hash"])
        self.assertEqual(hashes, [expected, expected])
        self.assertNotEqual(retrieval.RETRIEVAL_VERSION, retrieval.EMBEDDING_VERSION)


if __name__ == "__main__":
    unittest.main()
