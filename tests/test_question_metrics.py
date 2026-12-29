"""Synthetic measured request attribution; no credentials, network or benchmark labels."""
import copy
import csv
import json
from unittest.mock import patch

import pytest

from hackapizza.budget import SpendLedger
from hackapizza.cache import digest
from hackapizza.eval.replay import question_metrics_csv_rows, verify_question_metrics, replay
from test_experiments import ExperimentTests, reporter, runner
from test_replay import bundle, fixture, reseal_for_semantic_test  # noqa: F401


@pytest.fixture
def measured():
    case = ExperimentTests("runTest")
    case.setUp()
    try:
        case.package["configurations"].append({"name": "hybrid", "variant": "hybrid"})
        ledger = SpendLedger(case.root / ".cache/hackapizza/spend.sqlite", {"project_cap_usd": "5"})
        shared = ledger.reserve("shared", ".02", "prep", "extract", "prep-config")
        ledger.finish(shared, status="unknown_exposure")
        origin = ledger.reserve("origin", ".01", "first", "query_plan", "request-config")
        ledger.finish(origin, actual=".001", metadata={"requested_model": "fixture-model", "observed_model": "fixture-model",
            "endpoint": "chat/completions", "latency_seconds": 2.5, "request_schema_sha256": "fixture-schema",
            "usage": {"input_tokens": 20, "cached_input_tokens": 10, "output_tokens": 5, "reasoning_tokens": None}})
        unknown = ledger.reserve("unknown", ".005", "first", "query_plan", "unknown-config")
        ledger.finish(unknown, status="unknown_usage")
        unlinked = ledger.reserve("unlinked", ".03", "first", "query_plan", "unknown-config")
        ledger.finish(unlinked, status="unknown_exposure")
        records = runner.ledger_snapshot()
        case.write(".cache/experiments/request-attribution.json", json.dumps({shared: "shared_assets"}))
        for name, own, hits in (("vector", [origin, unknown, unlinked], False), ("hybrid", [], True)):
            calls = [{"reservation_id": origin, "cache_hit": hits}, {"reservation_id": origin, "cache_hit": True}]
            second = [{"reservation_id": unknown, "cache_hit": hits}]
            evidence = {"records": [
                {"row_id": 1, "question_hash": digest("Question one"), "status": "complete", "calls": calls, "answer_wall_seconds": .2 if hits else 2.8},
                {"row_id": 2, "question_hash": digest("Question two"), "status": "unsupported", "calls": second, "answer_wall_seconds": .1}]}
            case.write(f".cache/experiments/{name}/evidence.json", json.dumps(evidence))
            case.write(f".cache/experiments/{name}/measurement.json", json.dumps({
                "request_records": [r for r in records if r["id"] in own], "recorded_calls": calls + second}))
        frozen = {"entries": [{"configuration": c, "manifest": {"question_mask": {"1": "public", "2": "private"}}}
                              for c in case.package["configurations"]]}
        cost = reporter.cost_report(case.package, json.loads((case.root / "pipeline.json").read_text()))
        metrics = reporter.question_metrics_report(case.package, cost, frozen)
        yield case, cost, metrics, origin, unknown, unlinked
    finally:
        case.tearDown()


def verify(metrics, cost):
    verify_question_metrics(metrics, cost, question_hashes={1: digest("Question one"), 2: digest("Question two")},
                            mask={"1": "public", "2": "private"}, configuration_names={"vector", "hybrid"})


def test_shared_cache_origins_are_deduplicated_with_distinct_incremental_spend(measured):
    _, cost, metrics, origin, _, _ = measured
    verify(metrics, cost)
    cold, _, warm, _ = metrics["rows"]
    assert cold["origin_request_ids"] == warm["origin_request_ids"] == [origin]
    assert cold["origin_micro_usd"] == warm["origin_micro_usd"] == 1000
    assert cold["incremental_micro_usd"] == 1000 and warm["incremental_micro_usd"] == 0
    assert cold["input_tokens"] == warm["input_tokens"] == 20
    assert cold["cached_input_tokens"] == 10 and cold["output_tokens"] == 5
    assert cold["reasoning_tokens"] is None
    assert cold["cold_provider_latency_seconds"] == warm["cold_provider_latency_seconds"] == 2.5
    assert cold["answer_wall_seconds"] == 2.8 and warm["answer_wall_seconds"] == .2
    assert cold["local_cache_hits"] == 1 and warm["local_cache_hits"] == 2
    assert cold["request_identities"][0]["requested_model"] == "fixture-model"
    assert cold["request_identities"][0]["request_schema_sha256"] == "fixture-schema"
    assert cold["amortized_preparation_cost_usd"] == "0.01"
    assert cost["accounted_micro_usd"] == 56000  # shared 20k + origin 1k + unknown 5k + unlinked 30k
    assert metrics["configurations"][0]["mean_standalone_cost_usd"] == "0.028"
    assert metrics["configurations"][1]["mean_standalone_cost_usd"] == "0.013"


def test_unknown_usage_is_null_and_failed_unlinked_exposure_retained(measured):
    _, cost, metrics, _, unknown, unlinked = measured
    row = metrics["rows"][1]
    assert row["origin_request_ids"] == [unknown] and row["origin_micro_usd"] == 5000
    assert all(row[field] is None for field in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens"))
    assert row["cold_provider_latency_seconds"] is None
    assert row["request_identities"][0]["requested_model"] is None
    assert row["request_identities"][0]["request_schema_sha256"] is None
    assert metrics["unattributed_failed_request_ids"] == [unlinked]
    assert metrics["unattributed_micro_usd"] == 30000
    assert metrics["configurations"][0]["unattributed_incremental_micro_usd"] == 30000
    assert metrics["configurations"][0]["mean_cold_provider_latency_seconds"] is None
    assert question_metrics_csv_rows([row])[0]["output_tokens"] == "null"
    verify(metrics, cost)


@pytest.mark.parametrize("field,value", [
    ("input_tokens", 99), ("origin_micro_usd", 0), ("cold_provider_latency_seconds", .2),
    ("split", "private"), ("question_hash", "fake"), ("amortized_preparation_cost_usd", "0"),
    ("incremental_request_ids", []), ("request_identities", [])])
def test_question_arithmetic_identity_and_metadata_corruption_rejected(measured, field, value):
    _, cost, metrics, *_ = measured
    bad = copy.deepcopy(metrics)
    bad["rows"][0][field] = value
    with pytest.raises(ValueError):
        verify(bad, cost)


def test_coverage_and_unattributed_failure_corruption_rejected(measured):
    _, cost, metrics, *_ = measured
    for field, value in (("rows", metrics["rows"][:-1]), ("preparation_request_ids", []),
                         ("unattributed_failed_request_ids", []), ("configurations", [])):
        bad = copy.deepcopy(metrics)
        bad[field] = value
        with pytest.raises(ValueError):
            verify(bad, cost)


def test_completed_bundle_requires_question_json_csv_and_verifies_without_labels(fixture):  # noqa: F811
    package_path = bundle(fixture)
    output = fixture.root / "artifacts"
    assert {"question-metrics.json", "question-metrics.csv"} <= set(json.loads((output / "bundle.json").read_text())["files"])
    fixture.root.joinpath("labels.csv").unlink()
    with patch("hackapizza.llm.OpenAIGateway.invoke", side_effect=AssertionError("network forbidden")):
        result = replay(package_path, root=fixture.root)
    assert len(result["question_metrics"]) == 4 and result["labels_read"] is False
    metrics = json.loads((output / "question-metrics.json").read_text())
    metrics["rows"][0]["input_tokens"] = 1
    fixture.write("artifacts/question-metrics.json", json.dumps(metrics))
    reseal_for_semantic_test(fixture)
    with pytest.raises(ValueError, match="Question metrics arithmetic"):
        replay(package_path, root=fixture.root)


def test_csv_metrics_corruption_rejected_even_after_rehash(fixture):  # noqa: F811
    package_path = bundle(fixture)
    file = fixture.root / "artifacts/question-metrics.csv"
    with file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["answer_wall_seconds"] = "99"
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reseal_for_semantic_test(fixture)
    with pytest.raises(ValueError, match="CSV question"):
        replay(package_path, root=fixture.root)
