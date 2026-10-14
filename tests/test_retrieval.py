import json
import unittest
from hackapizza.llm import LLMResult
from hackapizza.qa import retrieval
from hackapizza.qa.retrieval import DEFAULT_TOP_K, RETRIEVAL_VERSION, answer_retrieval

CHUNKS = [{"source": "Menu/a.pdf", "source_sha256": "h%d" % i, "page": 1, "start": i, "text": "Piatto %d: Pizza Uno con basilico" % i} for i in range(30)]
INDEX = {"chunks": CHUNKS, "vectors": [[1.0, float(i) / 100] for i in range(30)]}
MAPPING = {"pizza uno": 1, "pizza due": 2}


class FakeGateway:
    config = {"embedding_model": "fake-embed", "default_chat_model": "fake-chat", "models": {"fake-chat": {"reasoning_effort": "minimal"}}}

    def __init__(self, answers):
        self.answers, self.requests = answers, []

    def invoke(self, request, **kwargs):
        self.requests.append(request)
        if "input" in request:
            return LLMResult({"data": [{"index": 0, "embedding": [1.0, 0.0]}]}, {"cache_hit": True, "cost_usd": "0"})
        return LLMResult({"choices": [{"message": {"content": json.dumps({"answers": self.answers})}}]}, {"cache_hit": True, "cost_usd": "0"})

    def sources(self):
        return json.loads(self.requests[-1]["messages"][1]["content"])["sources"]


class RetrievalAnswerTests(unittest.TestCase):
    def run_answers(self, answers, **config):
        gateway = FakeGateway(answers)
        return answer_retrieval(INDEX, "q", MAPPING, gateway, config=config or None), gateway

    def test_accepts_resolved_name_without_quote_and_records_support(self):
        result, _ = self.run_answers([
            {"name": "Pizza Uno"},
            {"name": "PIZZA DUE", "source": "Menu/a.pdf", "quote": "Piatto 3: Pizza Uno con basilico"},
            {"name": "Pizza Uno", "source": "Menu/a.pdf", "quote": "invented quote"}])
        self.assertEqual(result["ids"], [1, 2])
        flags = [(e["id"], e["supported"]) for e in result["evidence"]]
        self.assertEqual(flags, [(1, False), (2, True), (1, False)])
        self.assertEqual(result["rejected_answers"], 0)

    def test_rejects_unresolved_and_malformed_by_reason(self):
        result, _ = self.run_answers([{"name": "Pizza Tre", "quote": "Pizza Tre"}, "text", {"quote": "x"}, {"name": 5}, {"name": "Pizza Uno"}])
        self.assertEqual(result["ids"], [1])
        self.assertEqual(result["rejected_by_reason"], {"malformed": 3, "unresolved_name": 1})
        self.assertEqual(result["rejected_answers"], 4)

    def test_top_k_default_and_configurable(self):
        self.assertGreaterEqual(DEFAULT_TOP_K, 20)
        result, gateway = self.run_answers([])
        self.assertEqual(len(gateway.sources()), DEFAULT_TOP_K)
        self.assertEqual(result["top_k"], DEFAULT_TOP_K)
        result, gateway = self.run_answers([], top_k=5)
        self.assertEqual(len(gateway.sources()), 5)
        self.assertEqual(result["top_k"], 5)

    def test_version_bumped_and_no_structured_facts_in_prompt(self):
        self.assertNotEqual(RETRIEVAL_VERSION, "raw-source-rrf-v1")
        _, gateway = self.run_answers([])
        payload = json.loads(gateway.requests[-1]["messages"][1]["content"])
        self.assertEqual(set(payload), {"question", "canonical_dishes", "sources"})
        self.assertEqual(payload["canonical_dishes"], list(MAPPING))


if __name__ == "__main__":
    unittest.main()
