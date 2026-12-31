"""Synthetic measurement/replay tests; fake transport only, no real paid calls."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from hackapizza.cache import OfflineCacheMiss, digest
from hackapizza.budget import BudgetError
from hackapizza.llm import OpenAIGateway
from hackapizza.ingest.sources import sha256

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


runner = module("run_experiments")
replayer = module("replay")
reporter = module("report_results")


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.patchers = [patch.object(mod, "ROOT", self.root) for mod in (runner, replayer, reporter)]
        for patcher in self.patchers:
            patcher.start()
        self.package = {"questions": "questions.csv", "ground_truth": "labels.csv", "pipeline_config": "pipeline.json",
                        "local_dir": ".cache/experiments", "artifact_dir": "artifacts", "registry": ".local/registry.sqlite",
                        "configurations": [{"name": "original", "variant": "original"},
                                           {"name": "vector", "variant": "vector"}]}
        self.write("questions.csv", "domanda\nQuestion one\nQuestion two\n")
        # Invalid Private answer would fail if parsed; ID/Usage reads are safe.
        self.write("labels.csv", "row_id,result,Usage\n1,1,Public\n2,DO_NOT_PARSE_PRIVATE,Private\n")
        self.write("pipeline.json", json.dumps({"chat_model": "gpt-5-nano-2025-08-07", "mapping": "mapping.json",
                                                 "models_config": "models.json"}))
        self.write("mapping.json", '{"dish": 1}')
        self.package["source_policy"] = {"directory": "data", "suffixes": [".pdf", ".html", ".docx"]}
        self.package["taxonomy"] = "taxonomy.csv"
        self.package["original_submission"] = "submission.csv"
        self.package["original_sha256"] = sha256(self.write("submission.csv", "row_id,result\n1,1\n2,1\n"))
        self.package["manual_gold"] = "missing-gold.json"
        self.write("taxonomy.csv", "row_id,prompt_sha256,ingredient\n" + "".join(
            f"{n},{hashlib.sha256(text.encode()).hexdigest()},1\n" for n, text in enumerate(("Question one", "Question two"), 1)))
        self.package["question_policy"] = {"expected_row_ids": [1, 2],
            "ordered_questions_sha256": digest([{"row_id": n, "question": text} for n, text in enumerate(("Question one", "Question two"), 1)]),
            "taxonomy_sha256": sha256(self.root / "taxonomy.csv")}
        self.sync_policy()
        pipeline = json.loads((self.root / "pipeline.json").read_text())
        pipeline.update({"ingested": "ingested.json", "extraction": "extraction.json", "store": "store.sqlite", "index": "index.json"})
        self.write("pipeline.json", json.dumps(pipeline))
        self.write("models.json", (ROOT / "config/models.json").read_text())
        self.write("config/repair-policy.json", (ROOT / "config/repair-policy.json").read_text())
        self.write("pyproject.toml", "synthetic")
        self.write("uv.lock", "synthetic")
        self.write("data/Misc/Distanze.csv", "synthetic")
        source = self.write("data/Menu/menu.pdf", "synthetic source")
        self.write("ingested.json", json.dumps({"documents": [{"source": "Menu/menu.pdf", "source_sha256": sha256(source)}]}))
        for name in ("extraction.json", "store.sqlite", "index.json"):
            self.write(name, "{}")

    def sync_policy(self):
        self.package["configuration_policy"] = {"permitted_configurations": json.loads(json.dumps(self.package["configurations"]))}

    def tearDown(self):
        for patcher in reversed(self.patchers):
            patcher.stop()
        self.temp.cleanup()

    def write(self, name, text):
        value = self.root / name
        value.parent.mkdir(parents=True, exist_ok=True)
        value.write_text(text)
        return value

    def gateway(self, offline, transport):
        config = self.write("models.json", (ROOT / "config/models.json").read_text())
        return OpenAIGateway(self.root / "cache", self.root / "ledger.sqlite", config,
                             offline=offline, transport=transport)

    def test_real_cache_round_trip_runner_avoids_key_and_transport_offline(self):
        dispatch = []
        def transport(endpoint, request, key):
            dispatch.append(endpoint)
            response = {"model": request["model"], "usage": {"prompt_tokens": 2, "completion_tokens": 0}}
            if endpoint == "embeddings":
                response["data"] = [{"index": 0, "embedding": [1, 0]}]
            else:
                response["choices"] = [{"message": {"content": json.dumps({"answers": [{"name": "dish",
                                        "source": "menu.pdf", "quote": "dish has X"}]})}}]
            return response, "synthetic-request"
        index = {"vectors": [[1, 0]], "chunks": [{"source": "menu.pdf", "source_sha256": "a" * 64,
                                                     "page": 1, "text": "dish has X"}]}
        online = self.gateway(False, transport)
        configuration = self.package["configurations"][1]
        with patch.dict("os.environ", {"OPENAI_API_KEY": "synthetic-test-value"}), \
                patch.object(runner, "prepare_assets", return_value=(online, {"dish": 1}, None, index)):
            first = runner.generate(self.package, configuration, selected={1}, online=True)
        expected = first.read_bytes()
        self.assertEqual(dispatch, ["embeddings", "chat/completions"])
        # A separate prediction directory forces regeneration through actual disk cache.
        second_package = {**self.package, "local_dir": ".cache/replay"}
        offline = self.gateway(True, lambda *a: self.fail("Offline transport reached"))
        with patch("hackapizza.llm.os.environ.get", side_effect=AssertionError("Offline credential read")), \
                patch.object(runner, "prepare_assets", return_value=(offline, {"dish": 1}, None, index)):
            second = runner.generate(second_package, configuration, selected={1})
        self.assertEqual(second.read_bytes(), expected)
        self.assertEqual(len(dispatch), 2)
        with second.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[1]["result"], "[]")
        calls = json.loads(second.with_name("measurement.json").read_text())["recorded_calls"]
        self.assertTrue(all(call["cache_hit"] and call["incremental_cost_usd"] == "0" for call in calls))

    def test_offline_miss_fails_before_credentials_and_is_logged(self):
        gateway = self.gateway(True, lambda *a: self.fail("Transport reached"))
        index = {"vectors": [[1, 0]], "chunks": [{"source": "menu.pdf", "text": "dish"}]}
        with patch("hackapizza.llm.os.environ.get", side_effect=AssertionError("Credential read")), \
                patch.object(runner, "prepare_assets", return_value=(gateway, {"dish": 1}, None, index)):
            with self.assertRaises(OfflineCacheMiss):
                runner.generate(self.package, self.package["configurations"][1], selected={1})
        log = (self.root / ".cache/experiments/attempts.jsonl").read_text()
        self.assertIn('"status": "failed"', log)
        self.assertIn("OfflineCacheMiss", log)

    def test_precondition_failures_are_sanitized_and_accounted(self):
        for action in ("generate", "score"):
            for failure in ("original", "source", "configuration"):
                with self.subTest(action=action, failure=failure):
                    original = self.root / "submission.csv"
                    source = self.root / "data/Menu/menu.pdf"
                    saved_original, saved_source = original.read_bytes(), source.read_bytes()
                    configuration = self.package["configurations"][0 if failure != "source" else 1]
                    if failure == "original":
                        original.write_text("changed")
                    elif failure == "source":
                        source.write_text("changed")
                    else:
                        configuration = {"name": "raw-question-secret", "variant": "unregistered"}
                    try:
                        with self.assertRaises(ValueError):
                            if action == "generate":
                                runner.generate(self.package, configuration, selected={1})
                            else:
                                runner.score(self.package, configuration, original, "public")
                    finally:
                        original.write_bytes(saved_original)
                        source.write_bytes(saved_source)
                    directory = self.package["local_dir" if action == "generate" else "artifact_dir"]
                    events = [json.loads(line) for line in (self.root / directory / "attempts.jsonl").read_text().splitlines()]
                    event = events[-1]
                    self.assertEqual(event["status"], "failed")
                    self.assertEqual(event["incremental_accounting"]["requests"], 0)
                    self.assertNotIn("raw-question-secret", json.dumps(events))
                    self.assertEqual(events[-2]["status"], "started")

    def prepare_public_artifacts(self, package):
        """Generate real scorer proof files using only this temporary corpus."""
        for configuration in package["configurations"]:
            config = {"name": configuration["name"], "protocol": "public-development-v1",
                      "configuration": configuration, "package_hash": digest(package)}
            if configuration["variant"] != "original":
                config["execution_fingerprint"] = runner.fingerprint(package, configuration, {1: "public", 2: "private"})
            output = self.root / "artifacts" / configuration["name"] / "public.json"
            result = runner.evaluate(self.root / "submission.csv", self.root / "labels.csv", "public", config,
                                     output, self.root / package["registry"], allowed={1}, expected_row_ids={1, 2})
            runner.write_json(output.with_name("public.replay.json"), {
                "score_artifact_sha256": sha256(output), "prediction_sha256": result["prediction_sha256"],
                "counts": [{"row_id": row["row_id"], "intersection": row["intersection_count"],
                            "union": row["union_count"]} for row in result["rows"]]})

    def prepare_private_batch(self):
        self.write("labels.csv", "row_id,result,Usage\n1,1,Public\n2,1,Private\n")
        self.prepare_public_artifacts(self.package)
        _, provenance = runner.verified_public_corpus(self.package, {1: "public", 2: "private"})
        entries, bindings = [], []
        for configuration in self.package["configurations"]:
            manifest = runner.fingerprint(self.package, configuration, {1: "public", 2: "private"})
            runner.freeze(manifest, self.root / self.package["registry"])
            entries.append({"configuration": configuration, "manifest": manifest, "manifest_sha256": digest(manifest)})
            submission = (self.root / "submission.csv" if configuration["variant"] == "original"
                          else self.write(f".cache/experiments/{configuration['name']}/predictions.csv", "row_id,result\n1,1\n2,1\n"))
            bindings.append({"name": configuration["name"], "manifest_sha256": digest(manifest),
                             "prediction_sha256": sha256(submission)})
        runner.write_json(self.root / "artifacts/frozen.json", {
            "package_hash": digest(self.package), "entries": entries, "corpus_provenance": provenance})
        runner.write_json(self.root / "artifacts/predictions-frozen.json", {
            "entries": bindings, "corpus_provenance": provenance})
        return entries, bindings

    def test_interrupted_private_batch_replays_completed_and_scores_only_untouched(self):
        from argparse import Namespace
        entries, _ = self.prepare_private_batch()
        runner.score(self.package, entries[0]["configuration"], self.root / "submission.csv", "private", entries[0]["manifest"])
        preserved = {file: file.read_bytes() for file in (self.root / "artifacts/original").iterdir()}
        args = Namespace(command="private", online=False, configuration=None)
        actual_score = runner.score
        with patch.object(runner, "questions", side_effect=AssertionError("Replay read GT")), \
                patch.object(runner, "generate", side_effect=AssertionError("Regeneration")), \
                patch.object(runner, "score", wraps=actual_score) as scorer:
            runner.run_command(self.package, args)
        self.assertEqual([call.args[1]["name"] for call in scorer.call_args_list], ["vector"])
        self.assertEqual({file: file.read_bytes() for file in preserved}, preserved)
        (self.root / "labels.csv").unlink()
        with patch.object(runner, "score", side_effect=AssertionError("Completed score called")), \
                patch.object(runner, "questions", side_effect=AssertionError("GT read")), \
                patch.object(runner, "read_submission", side_effect=AssertionError("Prediction parsed")), \
                patch.object(runner, "split_manifest", side_effect=AssertionError("Completed GT manifest read")):
            runner.run_command(self.package, args)

    def test_pending_private_claims_require_identical_labels_and_frozen_mask(self):
        from argparse import Namespace
        entries, _ = self.prepare_private_batch()
        runner.score(self.package, entries[0]["configuration"], self.root / "submission.csv", "private", entries[0]["manifest"])
        pending_id = runner.config_hash(entries[1]["manifest"])
        labels = self.root / "labels.csv"
        mutations = (
            ("row_id,result,Usage\n1,1,Public\n2,,Private\n", "label corpus"),
            ("row_id,result,Usage\n1,1,Private\n2,1,Public\n", "split manifest"),
            ("row_id,result,Usage\n1,1,Public\n2,1,Private\n\n", "label corpus"),
        )
        for contents, error in mutations:
            with self.subTest(error=error, contents=contents):
                labels.write_text(contents)
                with patch.object(runner, "score", side_effect=AssertionError("Pending scorer reached")):
                    with self.assertRaisesRegex(ValueError, error):
                        runner.run_command(self.package, Namespace(command="private", online=False))
                with sqlite3.connect(self.root / self.package["registry"]) as connection:
                    self.assertEqual(connection.execute(
                        "SELECT state,prediction_hash,gt_hash FROM runs WHERE id=?", (pending_id,)).fetchone(),
                        ("frozen", None, None))
                self.assertFalse((self.root / "artifacts/vector/private.json").exists())

    def test_first_private_batch_checks_runtime_mask_before_claims(self):
        from argparse import Namespace
        entries, _ = self.prepare_private_batch()
        self.write("labels.csv", "row_id,result,Usage\n1,1,Private\n2,1,Public\n")
        with patch.object(runner, "score", side_effect=AssertionError("Scorer reached")):
            with self.assertRaisesRegex(ValueError, "split manifest"):
                runner.run_command(self.package, Namespace(command="private", online=False))
        with sqlite3.connect(self.root / self.package["registry"]) as connection:
            self.assertEqual(connection.execute("SELECT DISTINCT state FROM runs").fetchall(), [("frozen",)])
        self.assertEqual(len(entries), 2)

    def prepare_five_public(self):
        self.package["configurations"] = [{"name": name, "variant": name} for name in
            ("original", "vector", "hybrid", "structured", "structured_fallback")]
        self.sync_policy()
        self.write("labels.csv", "row_id,result,Usage\n1,1,Public\n2,1,Private\n")
        self.prepare_public_artifacts(self.package)

    def seal_five_predictions(self):
        from argparse import Namespace
        def generate(package, configuration, **kwargs):
            if configuration["variant"] == "original":
                return self.root / "submission.csv"
            return self.write(f".cache/experiments/{configuration['name']}/predictions.csv", "row_id,result\n1,1\n2,1\n")
        with patch.object(runner, "generate", side_effect=generate), \
                patch.object(runner, "score", side_effect=AssertionError("Scoring during prediction preparation")):
            runner.run_command(self.package, Namespace(command="private_predictions", online=False))

    def assert_all_five_unconsumed(self):
        with sqlite3.connect(self.root / self.package["registry"]) as connection:
            self.assertEqual(connection.execute(
                "SELECT state,prediction_hash,gt_hash,artifact,artifact_hash FROM runs").fetchall(),
                [("frozen", None, None, None, None)] * 5)
        self.assertFalse(list((self.root / "artifacts").glob("*/private.*")))

    def test_first_private_changed_corpus_leaves_all_five_unconsumed(self):
        from argparse import Namespace
        self.prepare_five_public()
        public_hash = sha256(self.root / "labels.csv")
        # A mutation even BEFORE freeze must not bless a new corpus identity.
        self.write("labels.csv", "row_id,result,Usage\n1,1,Public\n2,,Private\n")
        frozen = runner.read_json(runner.freeze_package(self.package))
        self.assertEqual(frozen["corpus_provenance"]["ground_truth_sha256"], public_hash)
        self.seal_five_predictions()
        sealed = runner.read_json(self.root / "artifacts/predictions-frozen.json")
        self.assertEqual(sealed["corpus_provenance"], frozen["corpus_provenance"])
        with patch.object(runner, "score", side_effect=AssertionError("Private scorer reached")):
            with self.assertRaisesRegex(ValueError, "label corpus"):
                runner.run_command(self.package, Namespace(command="private", online=False))
        self.assert_all_five_unconsumed()

    def test_freeze_rejects_missing_corrupt_and_mixed_public_provenance(self):
        self.prepare_five_public()
        output = self.root / "artifacts/vector/public.json"
        original = output.read_bytes()
        replay = output.with_name("public.replay.json")
        original_replay = replay.read_bytes()
        for mutation in ("missing_hash", "bad_hash", "mixed", "source", "note", "config", "split", "statistics"):
            with self.subTest(mutation=mutation):
                artifact = json.loads(original)
                if mutation == "missing_hash":
                    del artifact["ground_truth_sha256"]
                elif mutation in {"bad_hash", "mixed"}:
                    artifact["ground_truth_sha256"] = "bad" if mutation == "bad_hash" else "a" * 64
                elif mutation in {"source", "note"}:
                    artifact["ground_truth_source" if mutation == "source" else "provenance_note"] = "changed"
                elif mutation == "config":
                    artifact["configuration_id"] = "a" * 64
                elif mutation == "split":
                    artifact["split"] = "private"
                output.write_text(json.dumps(artifact))
                statistics = json.loads(original_replay)
                statistics["score_artifact_sha256"] = sha256(output)
                if mutation == "statistics":
                    statistics["counts"][0]["union"] = 2
                replay.write_text(json.dumps(statistics))
                with self.assertRaises(ValueError):
                    runner.freeze_package(self.package)
                self.assertFalse((self.root / self.package["registry"]).exists())
                self.assertFalse((self.root / "artifacts/frozen.json").exists())
                output.write_bytes(original)
                replay.write_bytes(original_replay)
        for suffix in (".json", ".replay.json", ".csv", ".md"):
            proof = output.with_suffix(suffix)
            saved = proof.read_bytes()
            proof.unlink()
            with self.subTest(missing=suffix), self.assertRaises((ValueError, FileNotFoundError)):
                runner.freeze_package(self.package)
            proof.write_bytes(saved)

    def test_pending_batch_rejects_missing_changed_public_and_legacy_seals(self):
        from argparse import Namespace
        self.prepare_five_public()
        runner.freeze_package(self.package)
        self.seal_five_predictions()
        for filename in ("vector/public.json", "vector/public.replay.json", "vector/public.csv", "vector/public.md"):
            proof = self.root / "artifacts" / filename
            saved = proof.read_bytes()
            for corrupt in (False, True):
                if corrupt:
                    proof.write_text("corrupt")
                else:
                    proof.unlink()
                with self.subTest(proof=filename, corrupt=corrupt), \
                        patch.object(runner, "score", side_effect=AssertionError("Private scorer reached")), \
                        self.assertRaises((ValueError, FileNotFoundError)):
                    runner.run_command(self.package, Namespace(command="private", online=False))
                self.assert_all_five_unconsumed()
                proof.write_bytes(saved)
        for filename in ("frozen.json", "predictions-frozen.json"):
            file = self.root / "artifacts" / filename
            saved = file.read_bytes()
            legacy = json.loads(saved)
            del legacy["corpus_provenance"]
            file.write_text(json.dumps(legacy))
            with self.subTest(legacy=filename), self.assertRaisesRegex(ValueError, "provenance"):
                runner.run_command(self.package, Namespace(command="private", online=False))
            self.assert_all_five_unconsumed()
            file.write_bytes(saved)

    def test_private_scores_exact_snapshot_when_runtime_labels_are_replaced(self):
        from argparse import Namespace
        self.prepare_five_public()
        expected_hash = sha256(self.root / "labels.csv")
        runner.freeze_package(self.package)
        self.seal_five_predictions()
        actual_evaluate = runner.evaluate
        calls = []
        def replace_then_score(*args, **kwargs):
            calls.append(args[3]["name"])
            self.write("replacement.csv", "row_id,result,Usage\n1,1,Public\n2,,Private\n").replace(self.root / "labels.csv")
            return actual_evaluate(*args, **kwargs)
        with patch.object(runner, "evaluate", side_effect=replace_then_score):
            runner.run_command(self.package, Namespace(command="private", online=False))
        self.assertEqual(calls, [c["name"] for c in self.package["configurations"]])
        for configuration in self.package["configurations"]:
            artifact = runner.read_json(self.root / "artifacts" / configuration["name"] / "private.json")
            self.assertEqual(artifact["ground_truth_sha256"], expected_hash)
            self.assertEqual(artifact["mean_jaccard"], 1.0)
        (self.root / "labels.csv").unlink()
        with patch.object(runner, "split_manifest", side_effect=AssertionError("GT reopened")), \
                patch.object(runner, "score", side_effect=AssertionError("Completed scorer called")), \
                patch.object(runner, "verified_private_corpus", side_effect=AssertionError("Corpus reopened")):
            runner.run_command(self.package, Namespace(command="private", online=False))

    def test_private_consumed_and_corrupt_artifacts_fail_before_other_scoring(self):
        from argparse import Namespace
        entries, bindings = self.prepare_private_batch()
        identity = runner.config_hash(entries[0]["manifest"])
        for state in ("private_started", "failed", "ambiguous"):
            with sqlite3.connect(self.root / self.package["registry"]) as connection:
                connection.execute("UPDATE runs SET state=? WHERE id=?", (state, identity))
            with patch.object(runner, "score", side_effect=AssertionError("Remaining label access")):
                with self.assertRaisesRegex(ValueError, "consumed"):
                    runner.run_command(self.package, Namespace(command="private", online=False))
        with sqlite3.connect(self.root / self.package["registry"]) as connection:
            connection.execute("UPDATE runs SET state='frozen' WHERE id=?", (identity,))
        runner.score(self.package, entries[0]["configuration"], self.root / "submission.csv", "private", entries[0]["manifest"])
        for name in ("private.json", "private.replay.json", "private.csv", "private.md"):
            file = self.root / "artifacts/original" / name
            original = file.read_bytes()
            for corrupt in (False, True):
                if corrupt:
                    file.write_text("corrupt")
                else:
                    file.unlink()
                with self.assertRaises((ValueError, FileNotFoundError)):
                    runner.completed_private(self.package, entries[0], bindings[0])
                file.write_bytes(original)

    def test_resume_full_batch_barrier_precedes_any_score(self):
        from argparse import Namespace
        entries, _ = self.prepare_private_batch()
        runner.score(self.package, entries[0]["configuration"], self.root / "submission.csv", "private", entries[0]["manifest"])
        self.write(".cache/experiments/vector/predictions.csv", "tampered")
        with patch.object(runner, "score", side_effect=AssertionError("Label access before full barrier")):
            with self.assertRaisesRegex(ValueError, "binding changed"):
                runner.run_command(self.package, Namespace(command="private", online=False))

    def test_stale_checkpoint_failure_has_terminal_outer_attempt(self):
        configuration = self.package["configurations"][1]
        self.write(".cache/experiments/vector/evidence.json", '{"identity": "stale"}')
        with self.assertRaisesRegex(ValueError, "Stale prediction"):
            runner.generate(self.package, configuration, selected={1})
        events = [json.loads(line) for line in (self.root / ".cache/experiments/attempts.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["status"], "failed")
        self.assertEqual(events[-1]["incremental_accounting"]["charged_usd"], 0)

    def test_crash_during_validation_keeps_attempt_started(self):
        with patch.object(runner, "validate_configurations", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                runner.generate(self.package, self.package["configurations"][0], selected={1})
        events = [json.loads(line) for line in (self.root / ".cache/experiments/attempts.jsonl").read_text().splitlines()]
        self.assertEqual([event["status"] for event in events], ["started"])

    def test_split_manifest_never_parses_private_answers(self):
        qs, mask = runner.questions(self.package)
        self.assertEqual(qs[2], "Question two")
        self.assertEqual(mask, {1: "public", 2: "private"})

    def test_replay_integer_sufficient_statistics_and_tamper(self):
        artifact = {"rows": [{"row_id": 1, "jaccard": 1 / 3, "predicted_count": 2,
                              "expected_count": 2, "intersection_count": 1, "union_count": 3, "question_types": ["join"]},
                             {"row_id": 2, "jaccard": 1, "predicted_count": 0,
                              "expected_count": 0, "intersection_count": 0, "union_count": 0, "question_types": []}],
                    "mean_jaccard": (1 / 3 + 1) / 2, "zero_score_count": 0, "question_count": 2,
                    "by_type": {"join": {"rows": 1, "mean_jaccard": 1 / 3}}}
        counts = {"counts": [{"row_id": 1, "intersection": 1, "union": 3},
                             {"row_id": 2, "intersection": 0, "union": 0}]}
        self.assertEqual(replayer.verify_score(artifact, counts), artifact["mean_jaccard"])
        counts["counts"][0]["union"] = 4
        with self.assertRaisesRegex(ValueError, "arithmetic"):
            replayer.verify_score(artifact, counts)

    def test_missing_dishes_remain_in_quality_denominator_headers_once(self):
        gold = {"seed": 1, "protocol": "synthetic", "samples": [
            {"source": "menu.pdf", "dish_id": i, "restaurant": "R", "planet": "P", "chef": "C",
             "ingredients": ["I"], "techniques": ["T"], "licences": {"Psionica": "III"}} for i in (1, 2, 3)]}
        extraction = {"menus": [{"source": "Menu/menu.pdf", "value": {"restaurant": "R", "planet": "P", "chef": "C",
                            "licences": [{"name": "Psionica", "grade": 3}],
                            "dishes": [{"dish_id": 1, "ingredients": [{"name": "I"}, {"name": "invented"}],
                                        "techniques": [{"name": "T"}]}]}}]}
        result = reporter.extraction_quality(gold, extraction)
        self.assertEqual(result["sample_dishes"], 3)
        self.assertEqual(result["missing_dish_ids"], [2, 3])
        self.assertEqual(result["metrics"]["ingredient_relation"]["false_negative"], 2)
        self.assertEqual(result["metrics"]["ingredient_relation"]["precision"], .5)
        self.assertEqual(result["metrics"]["chef"]["true_positive"], 1)
        self.assertEqual(result["metrics"]["chef_licence_relation"]["recall"], 1)

    def test_accounting_retains_failed_full_exposure(self):
        result = runner.request_summary([{"stage": "extract", "status": "unknown_exposure", "charged": 2000,
                                          "reserved": 2000}, {"stage": "query_plan", "status": "complete",
                                                               "charged": 1000, "reserved": 5000}])
        self.assertEqual(result["charged_usd"], .003)
        self.assertEqual(result["reserved_usd"], .007)
        self.assertEqual(result["unknown_exposure_requests"], 1)

    def test_freeze_all_five_before_private_generation_and_guard_source_change(self):
        package = {**self.package, "taxonomy": "taxonomy.csv", "selection": {},
                   "configurations": [{"name": name, "variant": name} for name in
                                      ("original", "vector", "hybrid", "structured", "structured_fallback")]}
        pipeline = {"mapping": "mapping.json", "models_config": "models.json", "ingested": "ingested.json",
                    "extraction": "extraction.json", "store": "store.sqlite", "index": "index.json"}
        self.write("pipeline.json", json.dumps(pipeline))
        self.write("models.json", (ROOT / "config/models.json").read_text())
        self.write("pyproject.toml", "synthetic")
        self.write("uv.lock", "synthetic")
        package["configuration_policy"] = {"permitted_configurations": package["configurations"]}
        self.write("data/Misc/Distanze.csv", "synthetic")
        source = self.write("data/Menu/menu.pdf", "synthetic source")
        self.write("ingested.json", json.dumps({"documents": [{"source": "Menu/menu.pdf", "source_sha256": sha256(source)}]}))
        for name in ("extraction.json", "store.sqlite", "index.json"):
            self.write(name, "{}")
        self.prepare_public_artifacts(package)
        with patch.object(runner, "generate", side_effect=AssertionError("Private prediction before freeze")):
            frozen = runner.freeze_package(package)
        recorded = json.loads(frozen.read_text())
        self.assertEqual(len(recorded["entries"]), 5)
        self.assertEqual(recorded["selected_winner"], "structured")
        with sqlite3.connect(self.root / ".local/registry.sqlite") as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM runs WHERE state='frozen'").fetchone()[0], 5)
        self.write("package.json", json.dumps(package))
        source.write_text("changed source")
        with patch.object(runner, "evaluate", side_effect=AssertionError("Private labels accessed")):
            with self.assertRaisesRegex(ValueError, "Source bytes"):
                runner.main(["private", "--package", str(self.root / "package.json")])

    def history(self, number=1):
        return self.root / "artifacts/history" / f"public-round-{number}"

    def test_public_round_is_archived_before_overwrite_with_incrementing_numbers(self):
        self.prepare_five_public()
        runner.write_json(self.root / "artifacts/summary.json", {"results": [], "marker": "round-one"})
        first = runner.archive_public(self.package)
        self.assertEqual(first, self.history(1))
        for name in ("original", "vector", "hybrid", "structured", "structured_fallback"):
            for suffix in (".json", ".replay.json", ".csv", ".md"):
                self.assertTrue((self.history(1) / name / f"public{suffix}").is_file())
        self.assertIn("round-one", (self.history(1) / "summary.json").read_text())
        # Superseded variants are moved; the immutable baseline stays current.
        self.assertFalse((self.root / "artifacts/vector/public.json").exists())
        self.assertTrue((self.root / "artifacts/original/public.json").exists())
        self.assertEqual(json.loads((self.history(1) / "round.json").read_text())["round"], 1)
        # A changed package yields different proof files, hence the next round, including the baseline.
        self.package["round_note"] = "second"
        self.prepare_public_artifacts(self.package)
        self.assertEqual(runner.archive_public(self.package), self.history(2))
        self.assertIn("original", json.loads((self.history(2) / "round.json").read_text())["configurations"])
        self.assertEqual(sorted(entry.name for entry in (self.root / "artifacts/history").iterdir()),
                         ["public-round-1", "public-round-2"])

    def test_unchanged_artifacts_are_not_archived_twice(self):
        self.prepare_five_public()
        self.assertEqual(runner.archive_public(self.package), self.history(1))
        self.prepare_public_artifacts(self.package)  # identical regeneration
        self.assertIsNone(runner.archive_public(self.package))
        self.assertFalse(self.history(2).exists())
        # Crash recovery: a copy already preserved is not duplicated, and variants are cleared for the new run.
        self.assertFalse((self.root / "artifacts/vector/public.json").exists())
        self.assertTrue((self.root / "artifacts/original/public.json").exists())
        self.assertFalse(list((self.root / "artifacts/history").glob(".*")))

    def test_nothing_to_archive_creates_no_round(self):
        self.assertIsNone(runner.archive_public(self.package))
        self.assertFalse((self.root / "artifacts/history").exists())

    def test_single_configuration_run_archives_only_that_configuration(self):
        self.prepare_five_public()
        runner.archive_public(self.package, "vector")
        self.assertEqual(sorted(entry.name for entry in self.history(1).iterdir() if entry.is_dir()), ["vector"])
        self.assertTrue((self.root / "artifacts/hybrid/public.json").exists())

    def test_public_command_archives_each_configuration_after_generation_before_its_score(self):
        from argparse import Namespace
        self.prepare_five_public()
        events = []
        def generate(package, configuration, **kwargs):
            # Generation has not archived (or removed) anything of its own configuration yet.
            events.append(("generate", configuration["name"],
                           (self.root / "artifacts" / configuration["name"] / "public.json").is_file()))
            return self.write(f".cache/experiments/{configuration['name']}/predictions.csv", "row_id,result\n1,1\n2,1\n")
        def score(package, configuration, *args, **kwargs):
            events.append(("score", configuration["name"], (self.history(1) / configuration["name"] / "public.json").is_file()))
        with patch.object(runner, "generate", side_effect=generate), patch.object(runner, "score", side_effect=score):
            runner.run_command(self.package, Namespace(command="public", online=False, configuration=None))
        self.assertEqual([event for event in events if event[0] == "generate" and not event[2]], [])
        self.assertEqual([event for event in events if event[0] == "score" and not event[2]], [])
        self.assertEqual(len([event for event in events if event[0] == "score"]), 5)
        self.assertEqual(sorted(entry.name for entry in (self.root / "artifacts/history").iterdir()), ["public-round-1"])
        self.write("artifacts/frozen.json", "{}")
        with patch.object(runner, "generate", side_effect=AssertionError("generation")):
            with self.assertRaisesRegex(ValueError, "closed"):
                runner.run_command(self.package, Namespace(command="public", online=False, configuration=None))
        self.assertFalse(self.history(2).exists())

    def test_failed_generation_keeps_unprocessed_configurations_current_and_round_numbering(self):
        from argparse import Namespace
        self.prepare_five_public()
        def generate(package, configuration, **kwargs):
            if configuration["name"] == "hybrid":
                raise BudgetError("synthetic offline cache miss")
            return self.write(f".cache/experiments/{configuration['name']}/predictions.csv", "row_id,result\n1,1\n2,1\n")
        with patch.object(runner, "generate", side_effect=generate), patch.object(runner, "score"):
            with self.assertRaises(BudgetError):
                runner.run_command(self.package, Namespace(command="public", online=False, configuration=None))
        # original and vector were archived into one round; the failing and later configurations stay current.
        self.assertEqual(sorted(entry.name for entry in self.history(1).iterdir() if entry.is_dir()), ["original", "vector"])
        for name in ("hybrid", "structured", "structured_fallback"):
            self.assertTrue((self.root / "artifacts" / name / "public.json").is_file())
        self.assertFalse(self.history(2).exists())

    def test_half_written_score_pair_is_archived_flagged_incomplete(self):
        self.prepare_five_public()
        (self.root / "artifacts/vector/public.replay.json").unlink()
        stale = self.root / "artifacts/hybrid/public.replay.json"
        statistics = json.loads(stale.read_text())
        statistics["score_artifact_sha256"] = "f" * 64
        stale.write_text(json.dumps(statistics))
        runner.archive_public(self.package)
        manifest = json.loads((self.history(1) / "round.json").read_text())
        self.assertEqual(sorted(manifest["incomplete"]), ["hybrid", "vector"])
        self.assertTrue((self.history(1) / "vector/public.json").is_file())
        self.assertTrue((self.history(1) / "structured/public.replay.json").is_file())

    def test_public_errors_difference_alone_does_not_rearchive(self):
        self.prepare_five_public()
        self.assertEqual(runner.archive_public(self.package), self.history(1))
        self.prepare_public_artifacts(self.package)
        self.write("artifacts/vector/public-errors.json", "{\"changed\": true}")
        self.write("artifacts/hybrid/public-errors.json", "{}")
        self.assertIsNone(runner.archive_public(self.package))
        self.assertFalse(self.history(2).exists())

    def test_history_is_a_reserved_configuration_name(self):
        self.package["configurations"].append({"name": "history", "variant": "vector"})
        path = self.write("reserved.json", json.dumps(self.package))
        with self.assertRaisesRegex(ValueError, "reserved"):
            runner.load_package(path)

    def test_public_score_is_published_atomically_with_sidecar_last(self):
        self.prepare_five_public()
        configuration = self.package["configurations"][0]
        directory = self.root / "artifacts/original"
        before = {name: (directory / name).read_bytes() for name in ("public.json", "public.replay.json")}
        with patch.object(runner, "evaluate", side_effect=RuntimeError("synthetic interruption")):
            with self.assertRaises(RuntimeError):
                runner.score(self.package, configuration, self.root / "submission.csv", "public")
        self.assertEqual({name: (directory / name).read_bytes() for name in before}, before)
        self.assertFalse(list(directory.glob(".*")))
        runner.score(self.package, configuration, self.root / "submission.csv", "public")
        sidecar = json.loads((directory / "public.replay.json").read_text())
        self.assertEqual(sidecar["score_artifact_sha256"], sha256(directory / "public.json"))
        self.assertFalse(list(directory.glob(".*")))

    def test_freeze_ignores_history_and_needs_current_round_artifacts(self):
        self.prepare_five_public()
        runner.archive_public(self.package)
        # Superseded variants are history only; the current round is incomplete.
        with self.assertRaises((ValueError, FileNotFoundError)):
            runner.freeze_package(self.package)
        self.assertFalse((self.root / "artifacts/frozen.json").exists())
        # Even a (tampered) superior historical score cannot influence the winner.
        tampered = self.history(1) / "vector/public.json"
        artifact = json.loads(tampered.read_text())
        artifact["mean_jaccard"] = 5.0
        tampered.write_text(json.dumps(artifact))
        self.prepare_public_artifacts(self.package)
        recorded = json.loads(runner.freeze_package(self.package).read_text())
        self.assertEqual(recorded["selected_winner"], "structured")
        self.assertEqual(max(recorded["public_scores"].values()), 1.0)
        self.assertNotIn("history", json.dumps(recorded["corpus_provenance"]))

    def test_pilot_exact_reserve_rejects_before_credential_or_transport(self):
        gateway = self.gateway(False, lambda *args: self.fail("Transport reached"))
        guarded = runner.PilotGateway(gateway, {"allowance_usd": "0.10",
                                                "stage_allowances_usd": {"query_plan": "0.0000001"}})
        request = {"model": "gpt-5-nano-2025-08-07", "messages": [{"role": "user", "content": "synthetic"}],
                   "max_completion_tokens": 4000, "reasoning_effort": "minimal"}
        with patch("hackapizza.llm.os.environ.get", side_effect=AssertionError("Credential read")):
            with self.assertRaisesRegex(BudgetError, "pilot/global"):
                guarded.invoke(request, run_id="test", stage="query_plan", config_hash="test")
        self.assertEqual(guarded.requests[0]["status"], "allowance_rejected_before_dispatch")
        self.assertGreater(float(guarded.requests[0]["reserve_upper_bound_usd"]), 0)

    def test_pilot_is_one_menu_one_public_query_without_production_preparation(self):
        self.package["configurations"].append({"name": "structured", "variant": "structured"})
        self.sync_policy()
        self.package["pilot"] = {"local_dir": ".cache/pilot", "configuration": "structured", "allowance_usd": "0.10",
                                   "stage_allowances_usd": {"extract": "0.06", "query_plan": "0.03"}}
        self.write("pipeline.json", json.dumps({"ingested": "ingested.json", "mapping": "mapping.json",
                         "models_config": "models.json", "chat_model": "gpt-5-nano-2025-08-07"}))
        self.write("ingested.json", json.dumps({"documents": [
            {"source": "Menu/a.pdf", "source_sha256": "a" * 64, "pages": [{"page": 1, "text": "R P C dish ingredient"}]},
            {"source": "Menu/z.pdf", "source_sha256": "b" * 64, "pages": [{"page": 1, "text": "other menu"}]}]}))
        self.write("data/Misc/Distanze.csv", ",P\nP,0\n")
        sent = []
        def transport(endpoint, request, key):
            sent.append(request)
            extracting = request["messages"][0]["content"].startswith("Extract")
            payload = {"restaurant": "R", "planet": "P", "chef": "C", "metadata_quote": "unsupported header",
                       "dishes": [{"name": "dish", "quote": "dish ingredient", "ingredients": [{"name": "ingredient", "quote": "ingredient"}, {"name": "bad", "quote": None}]}]}
            if not extracting:
                payload = {"supported": False, "reason": "synthetic incomplete corpus", "root": None}
            return {"model": request["model"], "usage": {"prompt_tokens": 2, "completion_tokens": 0},
                    "choices": [{"message": {"content": json.dumps(payload)}}]}, "synthetic-request"
        gateway = self.gateway(False, transport)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "synthetic-test-value"}), \
                patch.object(runner, "gateway_from", return_value=gateway), \
                patch.object(runner, "prepare_assets", side_effect=AssertionError("Full corpus preparation reached")):
            runner.pilot(self.package, online=True)
        artifact = json.loads((self.root / "artifacts/pilot.json").read_text())
        self.assertEqual((artifact["menu_count"], artifact["question_count"]), (1, 1))
        self.assertIsNone(artifact["score"])
        self.assertEqual(artifact["status"], "complete")
        extraction = json.loads((self.root / ".cache/pilot/extraction.json").read_text())
        self.assertTrue(extraction["failures"])
        self.assertIsNone(extraction["menus"][0]["value"]["restaurant"])
        self.assertEqual(len(extraction["menus"][0]["value"]["dishes"][0]["ingredients"]), 1)
        self.assertEqual(len(sent), 2)
        self.assertTrue(all("other menu" not in json.dumps(request) for request in sent))
        self.assertFalse((self.root / ".cache/pilot/index.json").exists())
        unusable = {"failures": [], "menus": [{"value": {"dishes": [
                    {"dish_id": 1, "ingredients": [], "techniques": []}]}}]}
        with patch.object(runner, "extract_corpus", return_value=unusable), \
                patch.object(runner, "gateway_from", return_value=gateway):
            with self.assertRaisesRegex(ValueError, "Pilot extraction failed"):
                runner.pilot(self.package)
        failed = json.loads((self.root / "artifacts/pilot.json").read_text())
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["incremental_accounting"]["requests"], 0)

    def test_extraction_identity_is_independent_of_planner_version_and_shared(self):
        from hackapizza.qa import pipeline as qa_pipeline
        self.package["pilot"] = {"local_dir": ".cache/pilot", "configuration": "vector", "allowance_usd": "0.10",
                                   "stage_allowances_usd": {"extract": "0.06", "query_plan": "0.03"}}
        self.write("ingested.json", json.dumps({"documents": [
            {"source": "Menu/a.pdf", "source_sha256": "a" * 64, "pages": [{"page": 1, "text": "R P C dish ingredient"}]}]}))
        self.write("data/Misc/Distanze.csv", ",P\nP,0\n")
        self.write("config/dish-aliases.json", "{}")

        def preflight_requests():
            with patch.object(runner, "gateway_from", return_value=self.gateway(False, lambda *a: self.fail("Transport reached"))), \
                    patch.object(runner, "make_chunks", return_value=[]):
                report = runner.preflight(self.package)
            return [(r["stage"], r["request_sha256"], r["config_hash"], r["verified_cache_hit"]) for r in report["requests"]
                    if r["stage"] == "extract"]

        before = preflight_requests()
        self.assertTrue(before)
        with patch.object(qa_pipeline, "PLAN_VERSION", "other-planner-version"):
            self.assertEqual(preflight_requests(), before)

        # Preflight, pilot and production preparation pass the identical extraction identity.
        seen = []
        def record(manifest, mapping, gateway, out, *, config=None, **kwargs):
            seen.append(config["pipeline_version"])
            raise RuntimeError("stop")
        with patch.object(qa_pipeline, "PLAN_VERSION", "other-planner-version"), \
                patch.object(runner, "gateway_from", return_value=self.gateway(False, lambda *a: self.fail("Transport reached"))), \
                patch.object(runner, "extract_corpus", side_effect=record), \
                patch.object(qa_pipeline, "extract_corpus", side_effect=record), \
                patch.object(qa_pipeline, "project_path", side_effect=lambda value: self.root / value), \
                patch.object(qa_pipeline, "gateway_from", return_value=self.gateway(False, lambda *a: self.fail("Transport reached"))):
            for call in (lambda: runner.preflight(self.package), lambda: runner.pilot(self.package),
                         lambda: qa_pipeline.prepare_assets(
                             {"mapping": "mapping.json", "ingested": "ingested.json",
                              "extraction": "absent-extraction.json", "models_config": "models.json"})):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    call()
        self.assertEqual(seen, [qa_pipeline.EXTRACTION_PIPELINE_VERSION] * 3)
        self.assertNotEqual(qa_pipeline.EXTRACTION_PIPELINE_VERSION, qa_pipeline.PLAN_VERSION)


    def ablation_package(self):
        names = ("original", "vector", "hybrid", "structured", "structured_fallback")
        self.package["configurations"] = [{"name": n, "variant": n} for n in names] + [dict(runner.ABLATION)]
        self.sync_policy()
        return self.package

    def test_structured_mini_is_the_only_accepted_model_override(self):
        package = self.ablation_package()
        runner.validate_configurations(package)
        mini = package["configurations"][-1]
        for changed in ({**mini, "variant": "structured_fallback"}, {**mini, "name": "other_mini"},
                        {**mini, "planner_model": "default_chat_model"}, {**mini, "answer_config": {"chat_model": "x"}},
                        {"name": "structured", "variant": "structured", "planner_model": "ablation_chat_model"}):
            package["configurations"][-1] = changed
            self.sync_policy()
            with self.assertRaisesRegex(ValueError, "disabled"):
                runner.validate_configurations(package)
        package["configurations"][-1] = dict(mini)
        self.sync_policy()
        models = json.loads((self.root / "models.json").read_text())
        models["ablation_chat_model"] = models["default_chat_model"]
        self.write("models.json", json.dumps(models))
        with self.assertRaisesRegex(ValueError, "distinct priced"):
            runner.validate_configurations(package)

    def test_planner_model_routes_only_for_structured_mini(self):
        package = self.ablation_package()
        pipeline = json.loads((self.root / "pipeline.json").read_text())
        models = json.loads((self.root / "models.json").read_text())
        seen = {}
        def answer(question, **kwargs):
            seen[kwargs["config"].get("chat_model")] = seen.get(kwargs["config"].get("chat_model"), 0) + 1
            return {"ids": [1], "status": "complete", "evidence": [], "calls": []}
        for configuration in package["configurations"][1:]:
            with patch.object(runner, "prepare_assets", return_value=(None, {"dish": 1}, None, None)), \
                    patch.object(runner, "answer_question", side_effect=answer):
                runner.generate(package, configuration, selected={1})
        self.assertEqual(seen, {pipeline["chat_model"]: 4, models["ablation_chat_model"]: 1})
        self.assertEqual(runner.answer_config(pipeline, package["configurations"][3]).get("chat_model"), pipeline["chat_model"])
        self.assertEqual(runner.answer_config(pipeline, package["configurations"][-1])["chat_model"],
                         "gpt-5-mini-2025-08-07")
        # The execution fingerprint binds the routing so a changed model cannot reuse a checkpoint.
        mask = {1: "public", 2: "private"}
        self.assertNotEqual(runner.fingerprint(package, package["configurations"][3], mask)["configuration"],
                            runner.fingerprint(package, package["configurations"][-1], mask)["configuration"])

    def test_mini_reserve_is_priced_by_the_shared_gateway(self):
        gateway = self.gateway(True, lambda *a: self.fail("Transport reached"))
        models = json.loads((self.root / "models.json").read_text())
        def reserve(model):
            request = {"model": model, "messages": [{"role": "user", "content": "x" * 400}],
                       "max_completion_tokens": 4000, "reasoning_effort": "minimal",
                       "response_format": {"type": "json_object"}}
            return gateway._bounds("chat/completions", request)[3]
        self.assertGreater(reserve(models["ablation_chat_model"]), reserve(models["default_chat_model"]) * 4)

    def test_structured_mini_is_frozen_and_never_replaces_the_cheap_winner(self):
        package = self.ablation_package()
        package["selection"] = {}
        scores = {"original": 0.1, "vector": 0.2, "hybrid": 0.3, "structured": 0.4,
                  "structured_fallback": 0.4, "structured_mini": 0.99}
        with patch.object(runner, "verified_public_corpus", return_value=(scores, {"synthetic": True})), \
                patch.object(runner, "generate", side_effect=AssertionError("Private prediction before freeze")):
            frozen = json.loads(runner.freeze_package(package).read_text())
        self.assertEqual(frozen["selected_winner"], "structured")
        self.assertEqual([e["configuration"]["name"] for e in frozen["entries"]][-1], "structured_mini")
        self.assertEqual(len(frozen["entries"]), 6)
        with sqlite3.connect(self.root / ".local/registry.sqlite") as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM runs WHERE state='frozen'").fetchone()[0], 6)


if __name__ == "__main__":
    unittest.main()
