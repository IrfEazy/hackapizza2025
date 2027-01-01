import copy
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from hackapizza.budget import BudgetError, SpendLedger
from hackapizza.cache import CacheError, OfflineCacheMiss, canonical, digest
from hackapizza.llm import OpenAIGateway, ProviderError


MODEL = "gpt-5-nano-2025-08-07"
REQUEST = {"model": MODEL, "messages": [{"role": "user", "content": "Fixture question"}], "max_completion_tokens": 100, "reasoning_effort": "minimal"}
RESPONSE = {"model": MODEL, "choices": [{"message": {"content": "[]"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 5}, "completion_tokens_details": {"reasoning_tokens": 2}}}


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.calls = []

    def tearDown(self):
        self.temporary.cleanup()

    def gateway(self, offline=False, transport=None):
        def fixture(endpoint, request, key):
            self.calls.append((endpoint, request))
            return copy.deepcopy(RESPONSE), "fixture-request-id"
        return OpenAIGateway(self.root / "cache", self.root / "ledger.sqlite", offline=offline, transport=transport or fixture)

    def invoke(self, gateway, request=None, **kwargs):
        return gateway.invoke(request or REQUEST, run_id="fixture-run", stage="test", config_hash="fixture-config", **kwargs)

    def test_usage_and_free_offline_replay(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            result = self.invoke(self.gateway())
        self.assertEqual(result.metadata["usage"], {"input_tokens": 15, "cached_input_tokens": 5, "output_tokens": 10, "reasoning_tokens": 2})
        self.assertEqual(result.metadata["cost_usd"], "0.000004775")
        self.assertLess(float(result.metadata["cost_usd"]), float(result.metadata["reserved_usd"]))
        with patch.dict(os.environ, {}, clear=True):
            replay = self.invoke(self.gateway(offline=True))
        self.assertTrue(replay.metadata["cache_hit"])
        self.assertEqual(replay.metadata["incremental_cost_usd"], "0")
        self.assertEqual(len(self.calls), 1)

    def test_text_parts_and_breakpoints(self):
        mark = {"prompt_cache_breakpoint": {"mode": "explicit"}}
        part = {"type": "text", "text": "Fixture"}

        def request(*contents):
            return dict(REQUEST, messages=[{"role": "user", "content": content} for content in contents])

        gateway = self.gateway(offline=True)
        accepted = request([part], [part, {**part, **mark}], [{**part, **mark}], [{**part, **mark}], "plain")
        # The byte bound is taken over the whole request, list text included.
        self.assertEqual(gateway._bounds("chat/completions", accepted)[1],
                         len(canonical(accepted)) + gateway.config["limits"]["prompt_protocol_tokens"])
        refused = [[], ["Fixture"], part, [{"text": "x"}], [{"type": "text"}], [{**part, "text": 1}],
                   [{**part, "type": "image_url"}], [{**part, "extra": 1}], [{**part, "prompt_cache_breakpoint": None}],
                   [{**part, "prompt_cache_breakpoint": {"mode": "implicit"}}],
                   [{**part, "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "1h"}}]]
        for content in refused:
            with self.subTest(content=content), self.assertRaisesRegex(ProviderError, "Only text messages"):
                gateway._bounds("chat/completions", request(content))
        with self.assertRaisesRegex(ProviderError, "breakpoints"):
            gateway._bounds("chat/completions", request([{**part, **mark}] * 2, [{**part, **mark}] * 2))

    def test_string_request_is_sent_and_keyed_unchanged(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            gateway = self.gateway()
            result = self.invoke(gateway)
        self.assertEqual(canonical(self.calls[0][1]), canonical(REQUEST))
        self.assertEqual(result.metadata["cache_key"], gateway.cache.key(
            "chat/completions", REQUEST, {"config_hash": "fixture-config", "model_config": digest(gateway.config)}))

    def test_offline_miss_and_corrupt_cache_never_dispatch(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(OfflineCacheMiss):
                self.invoke(self.gateway(offline=True))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            result = self.invoke(self.gateway())
            path = self.root / "cache" / (result.metadata["cache_key"] + ".json")
            path.write_text("invalid json")
            with self.assertRaises(CacheError):
                self.invoke(self.gateway())
        self.assertEqual(len(self.calls), 1)

    def test_timeout_keeps_exposure_and_no_retry(self):
        def timeout(endpoint, request, key):
            self.calls.append(endpoint)
            raise TimeoutError("Sensitive exception must not propagate")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            gateway = self.gateway(transport=timeout)
            with self.assertRaises(ProviderError) as raised:
                self.invoke(gateway)
            self.assertNotIn("Sensitive", str(raised.exception))
            with self.assertRaises(BudgetError):
                self.invoke(gateway)
            ledger = SpendLedger(self.root / "ledger.sqlite", {"budget": gateway.config["budget"], "prices": gateway.config["models"], "project_cap_usd": gateway.config["budget"]["project_cap_usd"]})
            self.assertEqual(ledger.summary()["statuses"], {"unknown_exposure": 1})
            self.assertGreater(float(ledger.summary()["accounted_usd"]), 0)
        self.assertEqual(len(self.calls), 1)

    def test_one_retry_allows_exactly_one_new_attempt(self):
        def timeout(endpoint, request, key):
            self.calls.append(endpoint)
            raise TimeoutError
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            gateway = self.gateway(transport=timeout)
            with self.assertRaises(ProviderError):
                self.invoke(gateway)
            with self.assertRaisesRegex(BudgetError, "hackapizza retry") as refused:
                self.invoke(gateway)
            gateway.ledger().retry(str(refused.exception).split()[-1])
            with self.assertRaises(ProviderError):
                self.invoke(gateway)
            with self.assertRaisesRegex(BudgetError, "hackapizza retry"):
                self.invoke(gateway)
        self.assertEqual(len(self.calls), 2)

    def test_failed_save_is_unknown_exposure_not_complete(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            gateway = self.gateway()
            with patch.object(gateway.cache, "put", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(ProviderError, "lost"):
                    self.invoke(gateway)
        summary = gateway.ledger().summary()
        self.assertEqual(summary["statuses"], {"unknown_exposure": 1})
        with closing(sqlite3.connect(gateway.ledger_path)) as db:
            self.assertEqual(db.execute("SELECT charged=reserved, metadata FROM requests").fetchone(), (1, "{}"))

    def test_failed_settlement_keeps_saved_response(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            gateway = self.gateway()
            with patch.object(SpendLedger, "finish", side_effect=sqlite3.OperationalError("locked")):
                with self.assertRaises(sqlite3.OperationalError):
                    self.invoke(gateway)
            self.assertTrue(self.invoke(gateway).metadata["cache_hit"])
        self.assertEqual(len(self.calls), 1)

    def test_unbounded_settings_and_unknown_model_rejected(self):
        for modification in ({"model": "unpriced"}, {"max_completion_tokens": None}, {"tools": []}, {"temperature": 0}, {"service_tier": "priority"}, {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}):
            with self.assertRaises(ProviderError):
                self.invoke(self.gateway(), dict(REQUEST, **modification))
        self.assertEqual(self.calls, [])

    def test_unknown_usage_retains_reserved_amount(self):
        response = {"model": MODEL, "choices": []}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            result = self.invoke(self.gateway(transport=lambda *args: (response, None)))
        self.assertIsNone(result.metadata["cost_usd"])
        self.assertIsNone(result.metadata["usage"])

    def test_usage_bound_violation_locks_project(self):
        response = copy.deepcopy(RESPONSE)
        response["usage"]["completion_tokens"] = 101
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            gateway = self.gateway(transport=lambda *args: (response, None))
            with self.assertRaises(BudgetError):
                self.invoke(gateway)
            with self.assertRaises(BudgetError):
                self.invoke(gateway, dict(REQUEST, messages=[{"role": "user", "content": "Different"}]))
        self.assertFalse((self.root / "cache").exists())

    def test_provider_cannot_echo_credential_into_cache(self):
        def echo(endpoint, request, key):
            return {"model": MODEL, "content": key}, None
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            with self.assertRaises(ProviderError):
                self.invoke(self.gateway(transport=echo))
        self.assertFalse((self.root / "cache").exists())

    def test_changed_context_settings_models_miss_and_embeddings_bound(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
            self.invoke(self.gateway())
        gateway = self.gateway(offline=True)
        for modification in ({"model": "gpt-5-mini-2025-08-07"}, {"max_completion_tokens": 99}, {"messages": [{"role": "user", "content": "Other"}]}):
            with self.assertRaises(OfflineCacheMiss):
                self.invoke(gateway, dict(REQUEST, **modification))
        with self.assertRaises(OfflineCacheMiss):
            gateway.invoke(REQUEST, run_id="r", stage="s", config_hash="changed")
        with self.assertRaises(ProviderError):
            self.invoke(gateway, {"model": "text-embedding-3-small", "input": "a" * 8193}, endpoint="embeddings")

    def test_any_documented_reasoning_effort_is_accepted_and_others_never_reserve(self):
        gateway = self.gateway(offline=True)
        for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            with self.assertRaises(OfflineCacheMiss):
                self.invoke(gateway, dict(REQUEST, reasoning_effort=effort))
        with patch.object(SpendLedger, "reserve", side_effect=AssertionError("reserved")):
            for effort in ("extreme", "", None):
                with self.assertRaisesRegex(ProviderError, "reasoning effort"):
                    self.invoke(self.gateway(), dict(REQUEST, reasoning_effort=effort))

    def test_policy_cannot_increase_human_cap(self):
        config = json.loads(Path("config/models.json").read_text())
        config["budget"]["project_cap_usd"] = "100"
        path = self.root / "models.json"
        path.write_text(json.dumps(config))
        with self.assertRaises(BudgetError):
            OpenAIGateway(self.root / "cache", self.root / "ledger", path)

    def test_gpt_6_luna_configuration_keeps_the_budget_and_extends_the_ledger(self):
        old, new = (OpenAIGateway(self.root / "cache", self.root / "ledger.sqlite", f"config/{name}.json")
                    for name in ("models", "models-gpt-6-luna"))
        old.ledger()
        new.ledger()
        for key in ("budget", "limits"):
            self.assertEqual(new.config[key], old.config[key])
        self.assertEqual(set(new.config["models"]), {"gpt-6-luna", "text-embedding-3-small"})

    def test_malformed_budget_and_price_fail_before_transport(self):
        original = json.loads(Path("config/models.json").read_text())
        path = self.root / "models.json"
        for name, value in (("project_cap_usd", "-1"), ("project_cap_usd", "NaN"), ("human_cap_eur", "Infinity"), ("eur_per_usd_reserve", "0"), ("human_cap_eur", "6")):
            config = copy.deepcopy(original)
            config["budget"][name] = value
            path.write_text(json.dumps(config))
            with self.assertRaises(BudgetError):
                OpenAIGateway(self.root / "cache", self.root / "ledger", path)
        for value in ("-1", "0", "NaN", "not-a-rate"):
            config = copy.deepcopy(original)
            config["models"][MODEL]["input_usd_per_million"] = value
            path.write_text(json.dumps(config))
            with self.assertRaises(ProviderError):
                OpenAIGateway(self.root / "cache", self.root / "ledger", path)

    def test_transport_has_fixed_host_no_redirect_or_proxy(self):
        class FixtureResponse:
            headers = {"x-request-id": "fixture"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, count):
                return json.dumps(RESPONSE).encode()

        class FixtureOpener:
            def open(inner_self, request, timeout):
                self.assertEqual(request.full_url, "https://api.openai.com/v1/chat/completions")
                self.assertEqual(timeout, 90)
                return FixtureResponse()

        with patch("hackapizza.llm.urllib.request.build_opener", return_value=FixtureOpener()) as builder:
            result, request_id = self.gateway()._send("chat/completions", REQUEST, "unit-test-placeholder")
            self.assertEqual(result["model"], MODEL)
            self.assertEqual(request_id, "fixture")
            handlers = builder.call_args.args
            self.assertEqual(handlers[0].proxies, {})
            self.assertIsNone(handlers[1].redirect_request(None, None, 302, None, None, "https://other.invalid"))

    def test_constructor_paths_and_alternate_configs_do_not_reset_spend(self):
        original = Path.cwd()
        config = json.loads((original / "config/models.json").read_text())
        first = self.root / "first"
        second = self.root / "second"
        first.mkdir()
        second.mkdir()
        (first / "custom-models.json").write_text(json.dumps(config))
        (second / "other-models.json").write_text(json.dumps(config))
        try:
            os.chdir(first)
            gateway = OpenAIGateway("responses", "account/spend.sqlite", "custom-models.json", offline=False, transport=lambda *args: self.fail("exhausted ledger must prevent transport"))
            policy = {"budget": gateway.config["budget"], "prices": gateway.config["models"], "project_cap_usd": gateway.config["budget"]["project_cap_usd"]}
            ledger = SpendLedger(gateway.ledger_path, policy)
            ledger.reserve("existing-exposure", gateway.config["budget"]["project_cap_usd"], "r", "s", "c")
            os.chdir(second)
            with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder"}, clear=True):
                with self.assertRaises(BudgetError):
                    self.invoke(gateway)
                alternate = OpenAIGateway("different-cache", gateway.ledger_path, "other-models.json", offline=False, transport=lambda *args: self.fail("alternate cache/config must not reset ledger"))
                with self.assertRaises(BudgetError):
                    self.invoke(alternate)
            self.assertEqual(gateway.ledger_path, first / "account/spend.sqlite")
            self.assertEqual(gateway.model_config_path, first / "custom-models.json")
            self.assertEqual(gateway.cache.directory, first / "responses")
            self.assertEqual(ledger.summary()["accounted_usd"], config["budget"]["project_cap_usd"].rstrip("0").rstrip("."))
            self.assertFalse((second / "account").exists())
        finally:
            os.chdir(original)
