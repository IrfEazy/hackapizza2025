"""Synthetic end-to-end protocol and corruption regressions; no benchmark labels."""
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import sqlite3
from unittest.mock import patch

import pytest

from hackapizza.cli import main as cli
from hackapizza.eval.replay import replay, verify_cost, verify_score
from hackapizza.ingest.sources import sha256
import test_experiments as experiments
from test_experiments import runner, reporter


@pytest.fixture
def fixture():
    case = experiments.ExperimentTests("runTest")
    case.setUp()
    try:
        yield case
    finally:
        case.tearDown()


def dummy_answer(*args, **kwargs):
    return {"ids": [1], "status": "complete", "evidence": [], "calls": []}


def generate(case, selected={1}):
    configuration = case.package["configurations"][1]
    with patch.object(runner, "prepare_assets", return_value=(None, {"dish": 1}, None, None)), \
            patch.object(runner, "answer_question", side_effect=dummy_answer):
        return runner.generate(case.package, configuration, selected=selected)


def bundle(case):
    case.package["configurations"] = [{"name": name, "variant": name} for name in
            ("original", "vector", "hybrid", "structured", "structured_fallback")]
    case.sync_policy()
    case.write("labels.csv", "row_id,result,Usage\n1,1,Public\n2,1,Private\n")
    package_path = case.write("package.json", json.dumps(case.package))
    with patch.object(runner, "prepare_assets", return_value=(None, {"dish": 1}, None, None)), \
            patch.object(runner, "answer_question", side_effect=dummy_answer):
        for command in ("public", "freeze", "private_predictions", "private"):
            runner.main([command, "--package", str(package_path)])
    reporter.main(["--package", str(package_path)])
    case.write("artifacts/vector/public-reviewed-errors.json", json.dumps({"review_status": "synthetic source review", "examples": []}))
    reporter.main(["--package", str(package_path), "--seal"])
    return package_path


def reseal_for_semantic_test(case):
    """Simulate internally rehashed artifacts: a seal does not confer authenticity."""
    output = case.root / "artifacts"
    seal = json.loads((output / "bundle.json").read_text())
    seal["files"] = {name: sha256(output / name) for name in seal["files"]}
    case.write("artifacts/bundle.json", json.dumps(seal))


@pytest.mark.parametrize("changed", ["extraction.json", "store.sqlite", "index.json", "ingested.json", "uv.lock",
                                      "config/repair-policy.json"])
def test_stale_checkpoint_rejected_before_preparation_and_rescoring(fixture, changed):
    predictions = generate(fixture)
    original = (fixture.root / changed).read_text()
    fixture.write(changed, original + " \n")
    with patch.object(runner, "prepare_assets", side_effect=AssertionError("Stale reuse reached preparation")):
        with pytest.raises(ValueError, match="Stale"):
            runner.generate(fixture.package, fixture.package["configurations"][1], selected={1})
    with patch.object(runner, "evaluate", side_effect=AssertionError("Stale predictions scored")):
        with pytest.raises(ValueError, match="Stale"):
            runner.score(fixture.package, fixture.package["configurations"][1], predictions, "public")


@pytest.mark.parametrize("selected", ["config/repair-policy.json", "policies/selected.json", "external"])
def test_policy_bytes_bind_runtime_checkpoint_freeze_and_native_replay(fixture, selected, tmp_path):
    selected = str(tmp_path / "external.json") if selected == "external" else selected
    policy = fixture.write(selected, (fixture.root / "config/repair-policy.json").read_text())
    pipeline = json.loads((fixture.root / "pipeline.json").read_text())
    pipeline["repair_policy"] = selected
    fixture.write("pipeline.json", json.dumps(pipeline))
    fixture.package["configurations"] = [{"name": name, "variant": name} for name in
            ("original", "vector", "hybrid", "structured", "structured_fallback")]
    fixture.sync_policy()
    fixture.write("labels.csv", "row_id,result,Usage\n1,1,Public\n2,1,Private\n")
    package_path = fixture.write("package.json", json.dumps(fixture.package))
    seen = []
    def answer(*args, **kwargs):
        seen.append(kwargs["config"]["repair_policy"])
        return dummy_answer()
    with patch.object(runner, "prepare_assets", return_value=(None, {"dish": 1}, None, None)), \
            patch.object(runner, "answer_question", side_effect=answer):
        runner.main(["public", "--package", str(package_path)])
    assert seen and set(seen) == {str(policy)}
    original = policy.read_bytes()
    policy.write_bytes(original + b"\n")  # Same parsed JSON; distinct consumed bytes.
    vector = fixture.package["configurations"][1]
    prediction = fixture.root / ".cache/experiments/vector/predictions.csv"
    with patch.object(runner, "prepare_assets", side_effect=AssertionError("Stale policy dispatched")), \
            patch.object(runner, "evaluate", side_effect=AssertionError("Stale policy read labels")), \
            patch.object(runner, "freeze", side_effect=AssertionError("Stale policy frozen")):
        with pytest.raises(ValueError, match="Stale"):
            runner.generate(fixture.package, vector, selected={1})
        with pytest.raises(ValueError, match="Stale"):
            runner.score(fixture.package, vector, prediction, "public")
        with pytest.raises(ValueError, match="Execution inputs changed"):
            runner.freeze_package(fixture.package)
    policy.write_bytes(original)
    runner.main(["freeze", "--package", str(package_path)])
    policy.write_bytes(original + b"\n")
    with patch.object(runner, "generate", side_effect=AssertionError("Stale frozen policy dispatched")), \
            patch.object(runner, "score", side_effect=AssertionError("Stale frozen policy scored")):
        for command in ("private_predictions", "private"):
            with pytest.raises(ValueError, match="Frozen input/configuration has changed"):
                runner.main([command, "--package", str(package_path)])
    policy.write_bytes(original)
    with patch.object(runner, "prepare_assets", return_value=(None, {"dish": 1}, None, None)), \
            patch.object(runner, "answer_question", side_effect=dummy_answer):
        runner.main(["private_predictions", "--package", str(package_path)])
        runner.main(["private", "--package", str(package_path)])
    reporter.main(["--package", str(package_path)])
    reporter.main(["--package", str(package_path), "--seal"])
    replay(package_path, root=fixture.root)
    policy.write_bytes(original + b"\n")
    (fixture.root / "labels.csv").unlink()
    with patch("urllib.request.urlopen", side_effect=AssertionError("Network used")):
        with pytest.raises(ValueError, match="Frozen code/configuration file changed"):
            replay(package_path, root=fixture.root)


def test_configuration_inventory_addition_invalidates_checkpoint(fixture):
    generate(fixture)
    fixture.write("config/another-policy.json", "{}")
    with patch.object(runner, "prepare_assets", side_effect=AssertionError("New policy dispatched")):
        with pytest.raises(ValueError, match="Stale"):
            generate(fixture)


@pytest.mark.parametrize("change", ["missing_identity", "question", "duplicate"])
def test_checkpoint_identity_never_upgraded(fixture, change):
    generate(fixture)
    target = fixture.root / ".cache/experiments/vector/evidence.json"
    checkpoint = json.loads(target.read_text())
    if change == "missing_identity":
        del checkpoint["identity"]
    elif change == "question":
        checkpoint["records"][0]["question_hash"] = "wrong"
    else:
        checkpoint["records"].append(checkpoint["records"][0])
    target.write_text(json.dumps(checkpoint))
    with patch.object(runner, "prepare_assets", side_effect=AssertionError("Invalid checkpoint reused")):
        with pytest.raises(ValueError):
            runner.generate(fixture.package, fixture.package["configurations"][1], selected={1})


def test_reordered_short_or_unreviewed_questions_fail_before_dispatch(fixture):
    fixture.write("questions.csv", "domanda\nQuestion two\nQuestion one\n")
    with pytest.raises(ValueError, match="Canonical"):
        runner.questions(fixture.package)
    fixture.write("questions.csv", "domanda\nQuestion one\n")
    with pytest.raises(ValueError, match="Canonical"):
        runner.questions(fixture.package)
    fixture.write("questions.csv", "domanda\nQuestion one\nQuestion two\n")
    fixture.write("taxonomy.csv", "row_id,prompt_sha256\n1,wrong\n2,wrong\n")
    fixture.package["question_policy"]["taxonomy_sha256"] = sha256(fixture.root / "taxonomy.csv")
    with pytest.raises(ValueError, match="prompt hash"):
        runner.questions(fixture.package)


def test_mini_and_model_override_rejected_before_any_dispatch(fixture):
    mini = {"name": "mini", "variant": "structured", "answer_config": {"chat_model": "stronger"}}
    fixture.package["configurations"].append(mini)
    with patch.object(runner, "prepare_assets", side_effect=AssertionError("Mini dispatched")):
        with pytest.raises(ValueError, match="disabled"):
            runner.generate(fixture.package, mini, selected={1}, online=True)
        fixture.sync_policy()
        with pytest.raises(ValueError, match="disabled"):
            runner.generate(fixture.package, mini, selected={1}, online=True)


def test_binding_is_immutable_even_after_private_complete(fixture):
    package_path = bundle(fixture)
    seal = fixture.root / "artifacts/predictions-frozen.json"
    previous = seal.read_bytes()
    with patch.object(runner, "generate", side_effect=AssertionError("Sealed prediction regenerated")):
        assert runner.main(["private_predictions", "--package", str(package_path)]) == 0
        fixture.write(".cache/experiments/vector/predictions.csv", "row_id,result\n1,\n2,\n")
        with pytest.raises(ValueError, match="binding changed"):
            runner.main(["private_predictions", "--package", str(package_path)])
    assert seal.read_bytes() == previous
    with pytest.raises(ValueError, match="generation is closed"):
        generate(fixture)


@pytest.mark.parametrize("state", ["private_started", "complete", "failed"])
def test_any_holdout_state_blocks_new_generation_without_binding(fixture, state):
    from hackapizza.eval.scorer import freeze
    freeze({"synthetic": True}, fixture.root / fixture.package["registry"])
    with sqlite3.connect(fixture.root / fixture.package["registry"]) as db:
        db.execute("UPDATE runs SET state=?", (state,))
    with patch.object(runner, "prepare_assets", side_effect=AssertionError("Holdout generation reached")):
        with pytest.raises(ValueError, match="generation is closed"):
            generate(fixture)


def test_clean_clone_native_artifact_replay_without_labels_cache_credentials(fixture, capsys):
    package_path = bundle(fixture)
    assert replay(package_path, root=fixture.root, require_predictions=True)["local_predictions_checked"]
    shutil.rmtree(fixture.root / ".cache")
    shutil.rmtree(fixture.root / ".local")
    (fixture.root / "labels.csv").unlink()
    original_cwd = Path.cwd()
    environment_get = os.environ.get
    def checked_environment(name, *args):
        if name == "OPENAI_API_KEY":
            raise AssertionError("Credentials read")
        return environment_get(name, *args)
    try:
        os.chdir(fixture.root)
        with patch("urllib.request.urlopen", side_effect=AssertionError("Network used")), \
                patch("hackapizza.llm.os.environ.get", side_effect=checked_environment):
            assert cli(["eval", "--artifact-replay", "artifacts", "--package", str(package_path)]) == 0
    finally:
        os.chdir(original_cwd)
    result = json.loads(capsys.readouterr().out)
    assert len(result["verified"]) == 10
    assert result["provider_calls"] == 0 and result["labels_read"] is False
    assert result["local_predictions_checked"] is False


@pytest.mark.parametrize("field", ["intersection_count", "union_count", "question_count", "by_type", "duplicate"])
def test_exact_score_corruption_is_rejected(fixture, field):
    package_path = bundle(fixture)
    artifact = json.loads((fixture.root / "artifacts/vector/public.json").read_text())
    statistics = json.loads((fixture.root / "artifacts/vector/public.replay.json").read_text())
    if field in {"intersection_count", "union_count"}:
        artifact["rows"][0][field] = 99
    elif field == "question_count":
        artifact[field] = 99
    elif field == "by_type":
        artifact[field] = {}
    else:
        artifact["rows"].append(artifact["rows"][0])
    with pytest.raises(ValueError):
        verify_score(artifact, statistics)
    assert replay(package_path, root=fixture.root)["provider_calls"] == 0


def test_completed_bundle_checks_cost_hash_and_summary(fixture):
    package_path = bundle(fixture)
    original = (fixture.root / "artifacts/cost-latency.json").read_text()
    fixture.write("artifacts/cost-latency.json", original + "\n")
    with pytest.raises(ValueError, match="bundle changed"):
        replay(package_path, root=fixture.root)
    reseal_for_semantic_test(fixture)
    cost = json.loads(original)
    cost["accounted_micro_usd"] = 1
    fixture.write("artifacts/cost-latency.json", json.dumps(cost))
    reseal_for_semantic_test(fixture)
    with pytest.raises(ValueError, match="cost total"):
        replay(package_path, root=fixture.root)


def test_failed_shared_preparation_classification_and_standalone(fixture):
    from hackapizza.budget import SpendLedger
    ledger = SpendLedger(fixture.root / ".cache/hackapizza/spend.sqlite", {"project_cap_usd": "5"})
    def failed_preparation(*args, **kwargs):
        attempt = ledger.reserve("shared-failure", ".02", "extract", "extract", "config")
        ledger.finish(attempt, status="unknown_exposure")
        raise ValueError("synthetic extraction failure")
    with patch.object(runner, "prepare_assets", side_effect=failed_preparation):
        with pytest.raises(ValueError, match="synthetic extraction"):
            runner.generate(fixture.package, fixture.package["configurations"][1], selected={1})
    cost = reporter.cost_report(fixture.package, json.loads((fixture.root / "pipeline.json").read_text()))
    assert cost["accounted_micro_usd"] == cost["shared_asset_micro_usd"] == 20000
    assert cost["requests"][0]["purpose"] == "shared_assets"
    assert cost["configurations"][0]["incremental_request_micro_usd"] == 0
    assert cost["configurations"][0]["standalone_accounted_micro_usd"] == 20000
    corrupted = copy.deepcopy(cost)
    corrupted["requests"].append(corrupted["requests"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        verify_cost(corrupted, {"vector"})
    corrupted = copy.deepcopy(cost)
    corrupted["requests"][0]["charged"] = 0
    with pytest.raises(ValueError, match="reservation"):
        verify_cost(corrupted, {"vector"})


def test_replay_rejects_semantic_mask_configuration_category_and_csv_corruption(fixture):
    package_path = bundle(fixture)
    score_path = fixture.root / "artifacts/vector/public.json"
    stats_path = score_path.with_name("public.replay.json")
    original_score, original_stats = score_path.read_text(), stats_path.read_text()
    for change in ("split", "configuration_id", "question_types"):
        artifact = json.loads(original_score)
        if change == "question_types":
            artifact["rows"][0]["question_types"] = ["invented"]
            artifact["by_type"] = {"invented": {"rows": 1, "mean_jaccard": 1.0}}
        else:
            artifact[change] = "wrong"
        score_path.write_text(json.dumps(artifact))
        stats = json.loads(original_stats)
        stats["score_artifact_sha256"] = sha256(score_path)
        stats_path.write_text(json.dumps(stats))
        reseal_for_semantic_test(fixture)
        with pytest.raises(ValueError):
            replay(package_path, root=fixture.root)
    score_path.write_text(original_score)
    stats_path.write_text(original_stats)
    csv_path = score_path.with_suffix(".csv")
    csv_path.write_text(csv_path.read_text().replace("1.0,1,1,1,1", "1.0,1,1,99,99"))
    reseal_for_semantic_test(fixture)
    with pytest.raises(ValueError, match="CSV exact"):
        replay(package_path, root=fixture.root)


def test_cache_origins_and_pilot_are_distinct_in_standalone_cost(fixture):
    from hackapizza.budget import SpendLedger
    ledger = SpendLedger(fixture.root / ".cache/hackapizza/spend.sqlite", {"project_cap_usd": "5"})
    pilot = ledger.reserve("pilot", ".01", "pilot", "extract", "config")
    ledger.finish(pilot, actual=".001")
    failed = ledger.reserve("shared-failure", ".02", "extract", "extract", "config")
    ledger.finish(failed, status="unknown_exposure")
    answer = ledger.reserve("query", ".005", "query", "query_plan", "config")
    ledger.finish(answer, actual=".0002")
    records = runner.ledger_snapshot()
    fixture.write(".cache/experiments/request-attribution.json", json.dumps({pilot: "pilot", failed: "shared_assets"}))
    fixture.write("extraction.json", json.dumps({"calls": [{"reservation_id": pilot, "cache_hit": True}]}))
    fixture.write(".cache/experiments/vector/measurement.json", json.dumps({
        "request_records": [r for r in records if r["id"] == answer],
        "recorded_calls": [{"reservation_id": answer, "cache_hit": False}]}))
    fixture.package["configurations"].append({"name": "hybrid", "variant": "hybrid"})
    fixture.write(".cache/experiments/hybrid/measurement.json", json.dumps({
        "request_records": [], "recorded_calls": [{"reservation_id": answer, "cache_hit": True}]}))
    cost = reporter.cost_report(fixture.package, json.loads((fixture.root / "pipeline.json").read_text()))
    assert cost["accounted_micro_usd"] == 21200
    assert cost["shared_asset_micro_usd"] == 20000
    assert [c["incremental_request_micro_usd"] for c in cost["configurations"]] == [200, 0]
    assert [c["standalone_accounted_micro_usd"] for c in cost["configurations"]] == [21200, 21200]
    assert [c["shared_asset_cost_allocation_usd"] for c in cost["configurations"]] == ["0.01", "0.01"]


def test_quality_arithmetic_uses_counts_without_gold(fixture):
    from hackapizza.eval.replay import verify_quality
    gold = {"seed": 7, "protocol": "synthetic source-only sample", "samples": [
        {"source": "menu.pdf", "dish_id": 1, "ingredients": ["A"], "techniques": ["T"],
         "restaurant": "R", "planet": "P", "chef": "C", "licences": {}}]}
    extraction = {"menus": [{"source": "menu.pdf", "value": {"restaurant": "R", "planet": "P", "chef": "C",
        "dishes": [{"dish_id": 1, "ingredients": [{"name": "A"}], "techniques": []}]}}]}
    quality = reporter.extraction_quality(gold, extraction)
    verify_quality(quality, {"sample_dishes": 1, "sample_menus": 1, "seed": 7})
    for kind in ("metric", "sample", "missing"):
        bad = copy.deepcopy(quality)
        if kind == "metric":
            bad["metrics"]["technique_relation"]["recall"] = 1.0
        elif kind == "sample":
            bad["sample_dishes"] = 9
        else:
            bad["missing_dish_ids"] = [1]
        with pytest.raises(ValueError):
            verify_quality(bad, {"sample_dishes": 1, "sample_menus": 1, "seed": 7})


def test_source_inventory_change_rejected_before_preparation(fixture):
    fixture.write("data/Menu/new.pdf", "synthetic new source")
    with patch.object(runner, "prepare_assets", side_effect=AssertionError("Changed inventory reached preparation")):
        with pytest.raises(ValueError, match="Source inventory"):
            generate(fixture)


def test_seal_preserves_manual_annotations_and_refuses_later_changes(fixture):
    package_path = bundle(fixture)
    # A final seal is write-once, so a new annotation cannot silently be included.
    sealed = (fixture.root / "artifacts/bundle.json").read_bytes()
    assert "vector/public-reviewed-errors.json" in json.loads(sealed)["files"]
    assert json.loads((fixture.root / "artifacts/vector/public-reviewed-errors.json").read_text())["review_status"] == "synthetic source review"
    score = fixture.root / "artifacts/vector/public.json"
    score.write_text(score.read_text() + "\n")
    with pytest.raises(ValueError, match="bundle changed"):
        reporter.main(["--package", str(package_path), "--seal"])
    assert (fixture.root / "artifacts/bundle.json").read_bytes() == sealed


def prior_round(case):
    """Run a complete earlier Public round, then change the package so the next round differs."""
    case.package["configurations"] = [{"name": name, "variant": name} for name in
            ("original", "vector", "hybrid", "structured", "structured_fallback")]
    case.sync_policy()
    case.write("labels.csv", "row_id,result,Usage\n1,1,Public\n2,1,Private\n")
    package_path = case.write("package.json", json.dumps(case.package))
    with patch.object(runner, "prepare_assets", return_value=(None, {"dish": 1}, None, None)), \
            patch.object(runner, "answer_question", side_effect=dummy_answer):
        runner.main(["public", "--package", str(package_path)])
    case.package["round_note"] = "second Public round"
    shutil.rmtree(case.root / ".cache")  # fresh checkpoint directory for changed inputs


def test_history_listed_in_summaries_and_replays_without_labels(fixture):
    prior_round(fixture)
    package_path = bundle(fixture)
    history = fixture.root / "artifacts/history/public-round-1"
    assert (history / "vector/public.json").is_file() and (history / "original/public.json").is_file()
    summary = json.loads((fixture.root / "artifacts/summary.json").read_text())
    rounds = summary["development_rounds"]
    assert [(r["round"], r["current"]) for r in rounds] == [(1, False)] * 5 + [(2, True)] * 5
    assert all(len(r["package_hash"]) == 64 and len(r["configuration_id"]) == 64 for r in rounds)
    assert len({r["package_hash"] for r in rounds if r["round"] == 1}) == 1
    assert {r["package_hash"] for r in rounds if r["round"] == 1} != {r["package_hash"] for r in rounds if r["round"] == 2}
    with (fixture.root / "artifacts/summary.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 15 and sum(row["current"] == "True" for row in table) == 10
    assert {row["round"] for row in table if row["current"] == "False"} == {"1"}
    markdown = (fixture.root / "artifacts/summary.md").read_text()
    assert "Public development rounds" in markdown and "2 (current)" in markdown
    # Freeze considered the current round only.
    frozen = json.loads((fixture.root / "artifacts/frozen.json").read_text())
    assert set(frozen["public_scores"]) == {"original", "vector", "hybrid", "structured", "structured_fallback"}
    (fixture.root / "labels.csv").unlink()
    assert replay(package_path, root=fixture.root)["labels_read"] is False


@pytest.mark.parametrize("damage", ["score", "statistics", "csv", "summary", "orphan_row"])
def test_history_corruption_rejected_even_after_reseal(fixture, damage):
    prior_round(fixture)
    package_path = bundle(fixture)
    history = fixture.root / "artifacts/history/public-round-1/hybrid"
    if damage == "score":
        artifact = json.loads((history / "public.json").read_text())
        artifact["zero_score_count"] = 7
        (history / "public.json").write_text(json.dumps(artifact))
    elif damage == "statistics":
        statistics = json.loads((history / "public.replay.json").read_text())
        statistics["counts"][0]["union"] = 9
        (history / "public.replay.json").write_text(json.dumps(statistics))
    elif damage == "csv":
        (history / "public.csv").write_text((history / "public.csv").read_text().replace("hybrid", "x", 1) + "9,9\n")
    elif damage == "summary":
        summary = json.loads((fixture.root / "artifacts/summary.json").read_text())
        summary["development_rounds"][0]["mean_jaccard"] = 0.5
        (fixture.root / "artifacts/summary.json").write_text(json.dumps(summary))
    else:
        table = (fixture.root / "artifacts/summary.csv").read_text().splitlines()
        (fixture.root / "artifacts/summary.csv").write_text("\n".join(table[:-1]) + "\n")
    reseal_for_semantic_test(fixture)
    with pytest.raises(ValueError):
        replay(package_path, root=fixture.root)


def test_removed_history_is_detected_after_reseal(fixture):
    prior_round(fixture)
    package_path = bundle(fixture)
    assert replay(package_path, root=fixture.root)["provider_calls"] == 0
    shutil.rmtree(fixture.root / "artifacts/history")
    seal = json.loads((fixture.root / "artifacts/bundle.json").read_text())
    seal["files"] = {name: digest for name, digest in seal["files"].items() if not name.startswith("history/")}
    fixture.write("artifacts/bundle.json", json.dumps(seal))
    # Removing history leaves the summary listing it, which replay refuses to accept silently.
    with pytest.raises(ValueError, match="Development rounds|CSV summary"):
        replay(package_path, root=fixture.root)


@pytest.mark.parametrize("damage", ["missing_sidecar", "stale_sidecar"])
def test_half_written_pair_is_archived_as_incomplete_and_never_breaks_replay(fixture, damage):
    prior_round(fixture)
    sidecar = fixture.root / "artifacts/hybrid/public.replay.json"
    if damage == "missing_sidecar":
        sidecar.unlink()
    else:
        statistics = json.loads(sidecar.read_text())
        statistics["score_artifact_sha256"] = "0" * 64
        sidecar.write_text(json.dumps(statistics))
    package_path = bundle(fixture)
    history = fixture.root / "artifacts/history/public-round-1"
    manifest = json.loads((history / "round.json").read_text())
    assert manifest["incomplete"] == ["hybrid"] and "hybrid" in manifest["configurations"]
    assert (history / "hybrid/public.json").is_file()
    summary = json.loads((fixture.root / "artifacts/summary.json").read_text())
    assert summary["incomplete_history"] == ["public-round-1/hybrid"]
    # Never listed as a result of any round, so it cannot be a selection input.
    assert [r["configuration"] for r in summary["development_rounds"] if r["round"] == 1] == [
        "original", "vector", "structured", "structured_fallback"]
    assert "public-round-1/hybrid" in (fixture.root / "artifacts/summary.md").read_text()
    (fixture.root / "labels.csv").unlink()
    result = replay(package_path, root=fixture.root)
    assert result["incomplete_history"] == ["public-round-1/hybrid"]


def test_incomplete_flag_must_be_truthful(fixture):
    prior_round(fixture)
    package_path = bundle(fixture)
    history = fixture.root / "artifacts/history/public-round-1"
    # A complete pair cannot be waved through by flagging it.
    manifest = json.loads((history / "round.json").read_text())
    manifest["incomplete"] = ["vector"]
    (history / "round.json").write_text(json.dumps(manifest))
    reseal_for_semantic_test(fixture)
    with pytest.raises(ValueError, match="flag disagrees"):
        replay(package_path, root=fixture.root)
    # Nor can a broken pair hide without a flag.
    manifest["incomplete"] = []
    (history / "round.json").write_text(json.dumps(manifest))
    (history / "vector/public.replay.json").unlink()
    seal = json.loads((fixture.root / "artifacts/bundle.json").read_text())
    del seal["files"]["history/public-round-1/vector/public.replay.json"]
    fixture.write("artifacts/bundle.json", json.dumps(seal))
    reseal_for_semantic_test(fixture)
    with pytest.raises(ValueError, match="not flagged"):
        replay(package_path, root=fixture.root)


def test_summary_csv_without_current_column_is_a_value_error(fixture):
    prior_round(fixture)
    package_path = bundle(fixture)
    with (fixture.root / "artifacts/summary.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    fields = [name for name in table[0] if name != "current"]
    with (fixture.root / "artifacts/summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table)
    reseal_for_semantic_test(fixture)
    with pytest.raises(ValueError, match="CSV summary"):
        replay(package_path, root=fixture.root)


def test_seal_ignores_leftover_partial_archive_directory(fixture):
    prior_round(fixture)
    leftover = fixture.root / "artifacts/history/.public-round-2.partial"
    (leftover / "vector").mkdir(parents=True)
    (leftover / "vector/public.json").write_text("{}")
    (fixture.root / "artifacts/vector").mkdir(parents=True, exist_ok=True)
    package_path = bundle(fixture)
    seal = json.loads((fixture.root / "artifacts/bundle.json").read_text())
    assert not [name for name in seal["files"] if ".partial" in name]
    assert replay(package_path, root=fixture.root)["provider_calls"] == 0
