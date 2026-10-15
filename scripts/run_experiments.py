"""Public measurement, complete preregistration, and one-shot local holdout.

All source-derived predictions/evidence stay in ignored storage. Online execution
is explicit; production preparation owns the single project spend ledger.
"""
import argparse
import csv
import hashlib
import io
from dataclasses import dataclass
from functools import wraps
from contextvars import ContextVar
import os
import tempfile
from decimal import Decimal
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time

from hackapizza.cache import digest
from hackapizza.budget import BudgetError
from hackapizza.entities import load_mapping
from hackapizza.eval.scorer import GT_URL, PROVENANCE, config_hash, evaluate, freeze, log_attempt, split_manifest, read_submission
from hackapizza.eval.history import HISTORY_DIR, archive_public_round, current_round_number
from hackapizza.eval.replay import execution_file_key, execution_files, verify_score
from hackapizza.ingest.sources import sha256
from hackapizza.ingest.sources import load_distances
from hackapizza.extract.pipeline import extract_corpus
from hackapizza.qa.pipeline import EXTRACTION_PIPELINE_VERSION, answer_question, gateway_from, prepare_assets
from hackapizza.qa.retrieval import EMBEDDING_VERSION, build_index, embed, make_chunks
from hackapizza.qa.repair import repair_policy_path
from hackapizza.store.sqlite import build_store, connect_readonly

ROOT = Path(__file__).resolve().parents[1]


def path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def read_json(value):
    return json.loads(path(value).read_text(encoding="utf-8"))


def write_json(value, payload):
    value = path(value)
    value.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=value.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, value)


def write_once(value, payload):
    """Publish a fully written seal atomically, without replacing an existing one."""
    value = path(value)
    value.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=value.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, value)
    finally:
        temporary.unlink()


# The single approved model-size ablation: shared extraction/embeddings, planner and repair on the
# ablation chat model named in config/models.json. Nothing else may override a model.
ABLATION = {"name": "structured_mini", "variant": "structured", "planner_model": "ablation_chat_model"}


def validate_configurations(package):
    pipeline = read_json(package["pipeline_config"])
    models = read_json(pipeline["models_config"])
    if pipeline.get("chat_model", models["default_chat_model"]) != models["default_chat_model"]:
        raise ValueError("Optional stronger planner is disabled before dispatch")
    configurations = package["configurations"]
    if configurations != package["configuration_policy"]["permitted_configurations"]:
        raise ValueError("Unregistered configuration; optional stronger planner is disabled")
    for configuration in configurations:
        if configuration == ABLATION:
            if models.get(ABLATION["planner_model"]) not in models["models"] or \
                    models[ABLATION["planner_model"]] == models["default_chat_model"]:
                raise ValueError("Ablation chat model must be a distinct priced model in config/models.json")
        elif (configuration != {"name": configuration["variant"], "variant": configuration["variant"]}
                or configuration["variant"] not in {"original", "vector", "hybrid", "structured", "structured_fallback"}):
            raise ValueError("Optional stronger planner and answer overrides are disabled before dispatch")


def answer_config(pipeline, configuration):
    """Per-configuration answer settings; only the registered ablation changes the planner/repair model."""
    config = {**pipeline, **configuration.get("answer_config", {}),
              "repair_policy": str(repair_policy_path(pipeline, root=ROOT))}
    if "planner_model" in configuration:
        config["chat_model"] = read_json(pipeline["models_config"])[configuration["planner_model"]]
    return config


def holdout_started(package):
    registry = path(package["registry"])
    if not registry.exists():
        return False
    with sqlite3.connect(f"file:{registry}?mode=ro", uri=True) as connection:
        return connection.execute("SELECT 1 FROM runs WHERE state != 'frozen' LIMIT 1").fetchone() is not None


def assert_generation_open(package):
    if holdout_started(package) or (path(package["artifact_dir"]) / "predictions-frozen.json").exists():
        raise ValueError("Predictions are sealed or Private has started; generation is closed")


def load_package(value):
    package = read_json(value)
    names = [item["name"] for item in package["configurations"]]
    if len(names) != len(set(names)) or any(not name.replace("_", "").isalnum() for name in names):
        raise ValueError("Configuration names must be unique simple identifiers")
    if HISTORY_DIR in names:
        raise ValueError(f"Configuration name {HISTORY_DIR!r} is reserved for archived Public rounds")
    if package["configurations"][0].get("variant") != "original":
        raise ValueError("Original baseline must be first")
    validate_configurations(package)
    return package


def questions(package):
    with path(package["questions"]).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {int(row.get("row_id", n)): row.get("domanda") or row.get("question")
              for n, row in enumerate(rows, 1)}
    if len(result) != len(rows) or any(not value for value in result.values()):
        raise ValueError("Question IDs/text missing or duplicated")
    policy = package["question_policy"]
    ordered = [{"row_id": row, "question": text} for row, text in result.items()]
    if list(result) != policy["expected_row_ids"] or digest(ordered) != policy["ordered_questions_sha256"]:
        raise ValueError("Canonical question ordering/content differs")
    taxonomy_path = path(package["taxonomy"])
    if sha256(taxonomy_path) != policy["taxonomy_sha256"]:
        raise ValueError("Reviewed taxonomy changed")
    with taxonomy_path.open(encoding="utf-8", newline="") as stream:
        taxonomy = list(csv.DictReader(stream))
    if [int(row["row_id"]) for row in taxonomy] != list(result):
        raise ValueError("Taxonomy question coverage/order differs")
    if any(row["prompt_sha256"] != hashlib.sha256(result[int(row["row_id"])].encode()).hexdigest() for row in taxonomy):
        raise ValueError("Taxonomy prompt hash differs from canonical question")
    mask = split_manifest(path(package["ground_truth"]))  # reads ID/Usage only
    if set(result) != set(mask):
        raise ValueError("Questions and split IDs differ")
    return result, mask


def ledger_snapshot():
    ledger = ROOT / ".cache/hackapizza/spend.sqlite"
    if not ledger.exists():
        return []
    with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute("SELECT * FROM requests ORDER BY rowid")]


def record_attribution(package, before, purpose):
    destination = path(package["local_dir"]) / "request-attribution.json"
    recorded = read_json(destination) if destination.exists() else {}
    for record in ledger_snapshot():
        if record["id"] not in before:
            recorded.setdefault(record["id"], purpose)
    write_json(destination, recorded)


def request_summary(records):
    """Include unknown exposure and failed requests; no source/provider payload."""
    stages = {}
    for record in records:
        stage = stages.setdefault(record["stage"], {"requests": 0, "charged_usd": 0,
                                                   "reserved_usd": 0, "statuses": {}})
        stage["requests"] += 1
        stage["charged_usd"] += record["charged"] / 1_000_000
        stage["reserved_usd"] += record["reserved"] / 1_000_000
        status = record["status"]
        stage["statuses"][status] = stage["statuses"].get(status, 0) + 1
    return {"requests": len(records), "charged_usd": sum(r["charged"] for r in records) / 1_000_000,
            "reserved_usd": sum(r["reserved"] for r in records) / 1_000_000, "by_stage": stages,
            "unknown_exposure_requests": sum(r["status"] != "complete" for r in records)}


def write_predictions(destination, values):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row_id", "result"])
        for row, ids in sorted(values.items()):
            writer.writerow([row, str(sorted(ids))])


class PilotGateway:
    """Per-stage/global exact request reserve gate, in addition to project cap."""
    def __init__(self, gateway, policy):
        self.gateway, self.config = gateway, gateway.config
        self.allowance = Decimal(policy["allowance_usd"])
        self.stage_allowances = {stage: Decimal(value) for stage, value in policy["stage_allowances_usd"].items()}
        if not self.allowance.is_finite() or not 0 < self.allowance <= Decimal(self.config["budget"]["project_cap_usd"]):
            raise BudgetError("Invalid pilot allowance")
        if any(not value.is_finite() or value <= 0 for value in self.stage_allowances.values()):
            raise BudgetError("Invalid pilot stage allowance")
        self.exposure, self.by_stage, self.requests = Decimal(0), {}, []

    def invoke(self, request, *, run_id, stage, config_hash, endpoint="chat/completions"):
        _, input_bound, output_bound, reserve = self.gateway._bounds(endpoint, request)
        event = {"stage": stage, "endpoint": endpoint, "model": request["model"],
                 "request_sha256": digest(request), "input_upper_bound_tokens": input_bound,
                 "output_upper_bound_tokens": output_bound, "reserve_upper_bound_usd": str(reserve)}
        self.requests.append(event)
        cache_key = self.gateway.cache.key(endpoint, request,
                        {"config_hash": config_hash, "model_config": digest(self.config)})
        cached = self.gateway.cache.get(cache_key) is not None
        charge_bound = Decimal(0) if cached else reserve
        if (stage not in self.stage_allowances or self.exposure + charge_bound > self.allowance or
                self.by_stage.get(stage, Decimal(0)) + charge_bound > self.stage_allowances[stage]):
            event["status"] = "allowance_rejected_before_dispatch"
            raise BudgetError("Exact request reserve exceeds pilot/global stage allowance")
        # Retain full conservative exposure even if invocation subsequently fails.
        self.exposure += charge_bound
        self.by_stage[stage] = self.by_stage.get(stage, Decimal(0)) + charge_bound
        try:
            result = self.gateway.invoke(request, run_id=run_id, stage=stage,
                                         config_hash=config_hash, endpoint=endpoint)
            event.update({"status": "complete", "metadata": result.metadata})
            return result
        except Exception as error:
            event.update({"status": "failed", "error_type": type(error).__name__})
            raise


class PreflightOnly(RuntimeError):
    pass


class PreflightGateway:
    """Capture finalized production asset requests without key/network/usage."""
    def __init__(self, gateway):
        self.gateway, self.config, self.requests = gateway, gateway.config, []

    def invoke(self, request, *, run_id, stage, config_hash, endpoint="chat/completions"):
        _, input_bound, output_bound, reserve = self.gateway._bounds(endpoint, request)
        key = self.gateway.cache.key(endpoint, request,
                    {"config_hash": config_hash, "model_config": digest(self.config)})
        self.requests.append({"stage": stage, "endpoint": endpoint, "model": request["model"],
                              "request_sha256": digest(request), "config_hash": config_hash,
                              "input_upper_bound_tokens": input_bound, "output_upper_bound_tokens": output_bound,
                              "reserve_upper_bound_usd": str(reserve),
                              "verified_cache_hit": self.gateway.cache.get(key) is not None})
        raise PreflightOnly("Measurement only; no credential, transport or reservation")


def preflight(package):
    validate_configurations(package)
    assert_generation_open(package)
    pipeline = read_json(package["pipeline_config"])
    gateway = PreflightGateway(gateway_from(pipeline, online=False))
    manifest = read_json(pipeline["ingested"])
    mapping = load_mapping(path(pipeline["mapping"]))
    ignored = path(package["pilot"]["local_dir"]) / "preflight-extraction.json"
    # The real extraction function constructs each exact request and catches the
    # intentional PreflightOnly marker; the incomplete object stays isolated.
    extraction = extract_corpus(manifest, mapping, gateway, ignored,
                   config={"chat_model": pipeline.get("chat_model", gateway.config["default_chat_model"]),
                           "pipeline_version": EXTRACTION_PIPELINE_VERSION})
    chunks = make_chunks(manifest)
    for start in range(0, len(chunks), 32):
        try:
            embed(gateway, [chunk["text"] for chunk in chunks[start:start + 32]],
                  config={"embedding_version": EMBEDDING_VERSION, "dimensions": 512})
        except PreflightOnly:
            pass
    stages = {}
    for request in gateway.requests:
        stage = stages.setdefault(request["stage"], {"requests": 0, "reserved_upper_bound_usd": "0",
                                                     "uncached_reserve_upper_bound_usd": "0"})
        stage["requests"] += 1
        stage["reserved_upper_bound_usd"] = str(Decimal(stage["reserved_upper_bound_usd"]) + Decimal(request["reserve_upper_bound_usd"]))
        if not request["verified_cache_hit"]:
            stage["uncached_reserve_upper_bound_usd"] = str(Decimal(stage["uncached_reserve_upper_bound_usd"]) + Decimal(request["reserve_upper_bound_usd"]))
    report = {"format_version": 1, "requests": gateway.requests, "stages": stages,
              "request_validation_failures": [f for f in extraction["failures"] if f["error_type"] != "PreflightOnly"],
              "provider_calls": 0, "observed_usage": None, "incremental_cost_usd": 0,
              "query_cost": None, "query_cost_note": "Exact planner catalogue/retrieval contexts unavailable before full shared assets; no invented token estimate",
              "bound_note": "Conservative UTF-8 byte/token reserve from finalized requests; not expected/billed usage"}
    write_json(path(package["artifact_dir"]) / "preflight.json", report)
    return report


def pilot(package, online=False, configuration_name=None):
    """One source menu and one Public query; never scores incomplete corpus."""
    validate_configurations(package)
    assert_generation_open(package)
    pipeline = read_json(package["pipeline_config"])
    policy = package["pilot"]
    out = path(policy["local_dir"])
    out.mkdir(parents=True, exist_ok=True)
    qs, mask = questions(package)
    row_id = min(row for row, split in mask.items() if split == "public")
    ingested = read_json(pipeline["ingested"])
    menu = min((document for document in ingested["documents"] if document["source"].startswith("Menu/")),
               key=lambda document: document["source"])
    manifest = {**ingested, "documents": [menu], "failures": [], "pilot_only": True}
    configuration_name = configuration_name or policy["configuration"]
    configuration = next((c for c in package["configurations"] if c["name"] == configuration_name), None)
    if configuration is None or configuration["variant"] == "original":
        raise ValueError("Pilot requires one registered pipeline configuration")
    gateway = PilotGateway(gateway_from(pipeline, online), policy)
    mapping = load_mapping(path(pipeline["mapping"]))
    before = {r["id"] for r in ledger_snapshot()}
    started = time.perf_counter()
    status = "started"
    log = out / "attempts.jsonl"
    log_attempt(log, {"action": "bounded_pilot", "configuration": configuration,
                      "row_id": row_id, "source_sha256": menu["source_sha256"], "status": status,
                      "allowance_usd": policy["allowance_usd"], "online": online})
    connection = None
    try:
        # Identical extraction request config enables full-corpus document cache reuse.
        extraction = extract_corpus(manifest, mapping, gateway, out / "extraction.json",
                         config={"chat_model": pipeline.get("chat_model", gateway.config["default_chat_model"]),
                                 "pipeline_version": EXTRACTION_PIPELINE_VERSION})
        if len(extraction["menus"]) != 1 or not any(
                dish.get("dish_id") is not None and (dish["ingredients"] or dish["techniques"])
                for dish in extraction["menus"][0]["value"]["dishes"]):
            raise ValueError("Pilot extraction failed; inspect recorded source/provider failures")
        build_store(extraction, load_distances(ROOT / "data/Misc/Distanze.csv"), out / "store.sqlite")
        connection = connect_readonly(out / "store.sqlite")
        index = build_index(manifest, gateway, out / "index.json") if configuration["variant"] != "structured" else None
        answer = answer_question(qs[row_id], variant=configuration["variant"], gateway=gateway, mapping=mapping,
                                 connection=connection, index=index,
                                 config=answer_config(pipeline, configuration))
        write_json(out / "answer.json", {"row_id": row_id, "question_sha256": digest(qs[row_id]), **answer})
        status = "complete"
    except Exception as error:
        status = "failed"
        log_attempt(log, {"action": "bounded_pilot", "status": status, "error_type": type(error).__name__})
        raise
    finally:
        if connection is not None:
            connection.close()
        record_attribution(package, before, "pilot")
        requests = [r for r in ledger_snapshot() if r["id"] not in before]
        measurement = {"format_version": 1, "status": status, "configuration": configuration,
                       "menu_count": 1, "question_count": 1, "row_id": row_id,
                       "source_sha256": menu["source_sha256"], "question_sha256": digest(qs[row_id]),
                       "policy": policy, "request_preflights": gateway.requests,
                       "conservative_request_exposure_usd": str(gateway.exposure),
                       "incremental_accounting": request_summary(requests),
                       "wall_seconds": time.perf_counter() - started,
                       "score": None, "note": "One-menu smoke/usage pilot; incomplete corpus; no benchmark score"}
        write_json(out / "measurement.json", measurement)
        write_json(path(package["artifact_dir"]) / "pilot.json", measurement)
        log_attempt(log, {"action": "bounded_pilot", "status": status, "provider_requests": len(requests)})


ATTEMPT_PHASE = ContextVar("experiment_attempt_phase", default="validation")


def attempt_lifecycle(action, directory):
    """Cover preconditions; abrupt interruption deliberately leaves started."""
    def decorate(function):
        @wraps(function)
        def invoke(package, configuration, *args, **kwargs):
            log = path(package[directory]) / "attempts.jsonl"
            event = {"action": action, "configuration_sha256": digest(configuration)}
            log_attempt(log, {**event, "phase": "validation", "status": "started"})
            before = {row["id"] for row in ledger_snapshot()}
            token = ATTEMPT_PHASE.set("validation")
            try:
                result = function(package, configuration, *args, **kwargs)
            except Exception as error:
                requests = [row for row in ledger_snapshot() if row["id"] not in before]
                log_attempt(log, {**event, "phase": ATTEMPT_PHASE.get(), "status": "failed",
                                  "error_type": type(error).__name__, "incremental_accounting": request_summary(requests)})
                raise
            finally:
                ATTEMPT_PHASE.reset(token)
            requests = [row for row in ledger_snapshot() if row["id"] not in before]
            log_attempt(log, {**event, "status": "complete",
                              "incremental_accounting": request_summary(requests)})
            return result
        return invoke
    return decorate


@attempt_lifecycle("generate", "local_dir")
def generate(package, configuration, *, selected, online=False):
    """Checkpoint each row. Provider failures abort visibly, never become answers."""
    validate_configurations(package)
    if configuration not in package["configurations"]:
        raise ValueError("Unregistered configuration")
    assert_generation_open(package)
    qs, mask = questions(package)
    if not set(selected) <= set(qs):
        raise ValueError("Unknown selected question")
    local = path(package["local_dir"]) / configuration["name"]
    out = local / "predictions.csv"
    if configuration["variant"] == "original":
        original = path(package["original_submission"])
        if sha256(original) != package["original_sha256"]:
            raise ValueError("Immutable original submission changed")
        return original
    pipeline = read_json(package["pipeline_config"])
    source_inventory(package, pipeline)
    before = {row["id"] for row in ledger_snapshot()}
    started = time.perf_counter()
    log = path(package["local_dir"]) / "attempts.jsonl"
    log_attempt(log, {"action": "generate", "configuration": configuration, "status": "started",
                      "selected_row_ids": sorted(selected), "online": online})
    local.mkdir(parents=True, exist_ok=True)
    records_path = local / "evidence.json"
    checkpoint = read_json(records_path) if records_path.exists() else None
    if checkpoint is not None:
        bound = fingerprint(package, configuration, mask)
        if (checkpoint.get("identity") != digest(bound) or checkpoint.get("execution_fingerprint") != bound
                or checkpoint.get("configuration") != configuration):
            raise ValueError("Stale prediction checkpoint; select a fresh local directory")
    records = {r["row_id"]: r for r in checkpoint["records"]} if checkpoint else {}
    if checkpoint and (len(records) != len(checkpoint["records"]) or any(
            row not in qs or record.get("question_hash") != digest(qs[row]) for row, record in records.items())):
        raise ValueError("Checkpoint question identity differs")
    connection = None
    active_row = None
    preparation_before = {r["id"] for r in ledger_snapshot()}
    preparation_finished = False
    try:
        ATTEMPT_PHASE.set("generation")
        gateway, mapping, connection, index = prepare_assets(pipeline, online=online)
        preparation_finished = True
        record_attribution(package, preparation_before, "shared_assets")
        bound = fingerprint(package, configuration, mask)
        identity = digest(bound)
        if checkpoint is not None and checkpoint["identity"] != identity:
            raise ValueError("Assets changed during preparation")
        write_json(records_path, {"identity": identity, "execution_fingerprint": bound,
                                  "configuration": configuration, "records": list(records.values())})
        config_for_answers = answer_config(pipeline, configuration)
        for row in sorted(selected):
            if row in records:
                continue
            active_row = row
            log_attempt(log, {"action": "answer", "configuration": configuration, "row_id": row,
                              "question_hash": digest(qs[row]), "status": "started"})
            row_started = time.perf_counter()
            answer = answer_question(qs[row], variant=configuration["variant"], gateway=gateway,
                                     mapping=mapping, connection=connection, index=index, config=config_for_answers)
            ids = answer["ids"]
            if any(type(i) is not int for i in ids) or not set(ids) <= set(mapping.values()):
                raise ValueError("Unknown or malformed prediction IDs")
            records[row] = {"row_id": row, "question_hash": digest(qs[row]), **answer,
                            "answer_wall_seconds": time.perf_counter() - row_started}
            write_json(records_path, {"identity": identity, "execution_fingerprint": bound, "configuration": configuration,
                                      "records": list(records.values())})
            write_predictions(out, {i: records.get(i, {}).get("ids", []) for i in qs})
            log_attempt(log, {"action": "answer", "configuration": configuration, "row_id": row,
                              "status": "complete", "answer_status": answer.get("status", "complete"),
                              "prediction_count": len(ids)})
            active_row = None
        write_predictions(out, {i: records.get(i, {}).get("ids", []) for i in qs})
        status = "complete"
        return out
    except Exception as error:
        status = "failed"
        log_attempt(log, {"action": "generate", "configuration": configuration, "status": status,
                          "error_type": type(error).__name__, "completed_rows": sorted(records),
                          "failed_row_id": active_row})
        raise
    finally:
        if connection is not None:
            connection.close()
        if not preparation_finished:
            record_attribution(package, preparation_before, "shared_assets")
        new_requests = [r for r in ledger_snapshot() if r["id"] not in before]
        measurement_path = local / "measurement.json"
        prior = read_json(measurement_path) if measurement_path.exists() else {}
        cumulative = {r["id"]: r for r in prior.get("request_records", [])}
        cumulative.update({r["id"]: r for r in new_requests})
        invocations = prior.get("invocations", []) + [{"online": online, "status": status,
                       "wall_seconds": time.perf_counter() - started, "new_provider_requests": len(new_requests)}]
        write_json(measurement_path, {"configuration": configuration, "status": status,
                   "answer_wall_seconds": sum(r.get("answer_wall_seconds", 0) for r in records.values()),
                   "invocations": invocations, "provider_requests": request_summary(list(cumulative.values())),
                   "request_records": list(cumulative.values()),
                   "completed_rows": sorted(records), "recorded_calls": [call for r in records.values()
                                                                            for call in r.get("calls", [])]})
        log_attempt(log, {"action": "generate", "configuration": configuration, "status": status,
                          "new_provider_requests": len(new_requests)})


@attempt_lifecycle("score", "artifact_dir")
def score(package, configuration, submission, split, frozen=None, *, ground_truth=None):
    validate_configurations(package)
    if configuration not in package["configurations"]:
        raise ValueError("Unregistered configuration")
    if configuration["variant"] == "original" and sha256(submission) != package["original_sha256"]:
        raise ValueError("Immutable original submission changed")
    source_inventory(package, read_json(package["pipeline_config"]))
    allowed = set(load_mapping(path(read_json(package["pipeline_config"])["mapping"])).values())
    if frozen is None and ((path(package["artifact_dir"]) / "frozen.json").exists() or holdout_started(package)):
        raise ValueError("Public scoring is closed after freeze")
    config = frozen or {"name": configuration["name"], "protocol": "public-development-v1",
                        "configuration": configuration, "package_hash": digest(package)}
    if frozen is None and configuration["variant"] != "original":
        checkpoint = read_json(path(package["local_dir"]) / configuration["name"] / "evidence.json")
        bound = fingerprint(package, configuration, questions(package)[1])
        if checkpoint.get("identity") != digest(bound) or checkpoint.get("execution_fingerprint") != bound:
            raise ValueError("Stale checkpoint cannot be scored under new execution inputs")
        records = {row["row_id"]: row for row in checkpoint["records"]}
        qs, mask = questions(package)
        if len(records) != len(checkpoint["records"]) or any(
                row not in qs or record.get("question_hash") != digest(qs[row]) for row, record in records.items()):
            raise ValueError("Checkpoint question identity differs")
        if not {row for row in qs if mask[row] == split} <= set(records):
            raise ValueError("Incomplete checkpoint split")
        predictions = read_submission(submission, allowed)
        if predictions != {row: set(records.get(row, {}).get("ids", [])) for row in qs}:
            raise ValueError("Predictions differ from bound checkpoint")
        config["execution_fingerprint"] = checkpoint["execution_fingerprint"]
    out = path(package["artifact_dir"]) / configuration["name"] / f"{split}.json"
    if split == "private" and ground_truth is None:
        batch = read_json(path(package["artifact_dir"]) / "frozen.json")
        mask = {int(row): usage for row, usage in frozen["question_mask"].items()}
        ground_truth = verified_private_corpus(package, batch, mask)
    ATTEMPT_PHASE.set("evaluation")
    final = out
    scratch = None
    if split == "public":  # Private paths are recorded in the registry and stay direct.
        # Score into a scratch directory and publish with renames, the statistics sidecar last,
        # so an interruption leaves at worst a score without a sidecar (detectable), never a mismatched pair.
        final.parent.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix=".public-", suffix=".partial", dir=final.parent))
        out = scratch / final.name
    try:
        result = evaluate(submission, ground_truth if ground_truth is not None else path(package["ground_truth"]), split, config, out,
                          path(package["registry"]), taxonomy=path(package["taxonomy"]), allowed=allowed,
                          expected_row_ids=set(package["question_policy"]["expected_row_ids"]) if frozen else set(questions(package)[0]),
                          attempt_log=path(package["artifact_dir"]) / "attempts.jsonl")
        if scratch is not None:
            final.with_name(f"{split}.replay.json").unlink(missing_ok=True)  # a stale sidecar must not vouch for new bytes
            for suffix in (".csv", ".md", ".json"):
                os.replace(out.with_suffix(suffix), final.with_suffix(suffix))
            out = final
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    # Sufficient statistics reproduce completed scores without storing expected IDs.
    counts = []
    for row in result["rows"]:
        intersection = row["intersection_count"]
        union = row["union_count"]
        counts.append({"row_id": row["row_id"], "intersection": intersection, "union": union})
    write_json(out.with_name(f"{split}.replay.json"), {"score_artifact_sha256": sha256(out),
               "prediction_sha256": sha256(submission), "counts": counts})
    return result


def source_inventory(package, pipeline):
    manifest = read_json(pipeline["ingested"])
    sources = {}
    source_policy = package["source_policy"]
    source_root = path(source_policy["directory"])
    inventory = {file.relative_to(source_root).as_posix() for file in source_root.rglob("*")
                 if file.is_file() and file.suffix.lower() in source_policy["suffixes"]}
    documents = manifest["documents"] + manifest.get("failures", [])
    if len(documents) != len({d["source"] for d in documents}) or inventory != {d["source"] for d in documents}:
        raise ValueError("Source inventory differs from ingested manifest")
    for document in documents:
        actual = sha256(source_root / document["source"])
        if actual != document["source_sha256"]:
            raise ValueError("Source bytes differ from ingested manifest")
        sources[document["source"]] = actual
    return sources


def fingerprint(package, configuration, mask):
    pipeline = read_json(package["pipeline_config"])
    files = {execution_file_key(file, ROOT): sha256(file)
             for file in sorted(execution_files(ROOT, package, pipeline))}
    assets = {name: sha256(path(pipeline[name])) for name in ("ingested", "extraction", "store", "index")}
    sources = source_inventory(package, pipeline)
    return {"format_version": 1, "name": configuration["name"], "configuration": configuration,
            "pipeline": pipeline, "package_hash": digest(package), "files": files, "assets": assets,
            "sources": sources,
            "question_mask": {str(row): split for row, split in mask.items()},
            "models": read_json(pipeline["models_config"]), "retry_limit": 0,
            "scorer": "mean set Jaccard; both empty=1; complete split; unknown IDs rejected",
            "cache_policy": "offline miss fails before key/network; verified content hashes"}


def verified_public_corpus(package, mask):
    """Derive corpus identity only from complete, verified Public proof assets."""
    public_scores = {}
    corpus = None
    proofs = {}
    for configuration in package["configurations"]:
        public_path = path(package["artifact_dir"]) / configuration["name"] / "public.json"
        if not public_path.exists():
            raise ValueError("Every configuration needs a complete Public evaluation before freeze")
        public_artifact = read_json(public_path)
        expected_config = {"name": configuration["name"], "protocol": "public-development-v1",
                           "configuration": configuration, "package_hash": digest(package)}
        if configuration["variant"] != "original":
            expected_config["execution_fingerprint"] = fingerprint(package, configuration, mask)
            if public_artifact.get("configuration", {}).get("execution_fingerprint") != expected_config["execution_fingerprint"]:
                raise ValueError("Execution inputs changed after Public evaluation; rescore under current settings before freeze")
        if (public_artifact.get("configuration") != expected_config
                or public_artifact.get("configuration_id") != config_hash(expected_config)
                or public_artifact.get("split") != "public"):
            raise ValueError("Public configuration differs from proposed freeze")
        identity = public_artifact.get("ground_truth_sha256")
        if (not isinstance(identity, str) or len(identity) != 64
                or any(char not in "0123456789abcdef" for char in identity)
                or public_artifact.get("ground_truth_source") != GT_URL
                or public_artifact.get("provenance_note") != PROVENANCE):
            raise ValueError("Missing or invalid Public corpus provenance")
        if corpus is not None and identity != corpus:
            raise ValueError("Public evaluations disagree on label corpus")
        corpus = identity
        if {row["row_id"] for row in public_artifact["rows"]} != {row for row, split in mask.items() if split == "public"}:
            raise ValueError("Complete Public row coverage required before freeze")
        statistics = read_json(public_path.with_name("public.replay.json"))
        if statistics["score_artifact_sha256"] != sha256(public_path) or statistics["prediction_sha256"] != public_artifact["prediction_sha256"]:
            raise ValueError("Public score/statistics binding differs")
        public_scores[configuration["name"]] = verify_score(public_artifact, statistics,
                  expected_ids={row for row, split in mask.items() if split == "public"})
        with public_path.with_suffix(".csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if rows != [{key: ";".join(value) if key == "question_types" else str(value)
                     for key, value in row.items()} for row in public_artifact["rows"]]:
            raise ValueError("Public CSV differs")
        expected_report = (
            f"# Evaluation: {configuration['name']}\n\nSplit: public; questions: {len(rows)}; "
            f"mean Jaccard: {public_artifact['mean_jaccard']:.6f}.\n\n{PROVENANCE}.\n"
            f"\nConfiguration: `{config_hash(expected_config)}`. Historical API cost and latency are unknown unless recorded.\n")
        if public_path.with_suffix(".md").read_text(encoding="utf-8") != expected_report:
            raise ValueError("Public report differs")
        proofs[configuration["name"]] = {suffix: sha256(public_path.with_suffix(suffix))
                                          for suffix in (".json", ".replay.json", ".csv", ".md")}
    return public_scores, {"ground_truth_sha256": corpus, "ground_truth_source": GT_URL,
                           "provenance_note": PROVENANCE, "public_artifacts": proofs}


@dataclass(frozen=True)
class CorpusSnapshot:
    """Read-only Path.open interface over the exact bytes checked before claims.

    The scorer opens its input separately for the mask, hash and labels. Giving
    each read a fresh stream over these bytes prevents runtime-file replacement
    from changing the corpus between checks or between configurations.
    """

    content: bytes

    def open(self, mode="r", *, encoding=None, newline=None):
        if mode == "rb":
            return io.BytesIO(self.content)
        if mode != "r":
            raise ValueError("Corpus snapshot is read-only")
        return io.TextIOWrapper(io.BytesIO(self.content), encoding=encoding or "utf-8", newline=newline)


def verified_private_corpus(package, frozen, mask):
    provenance = frozen.get("corpus_provenance")
    if not provenance:
        raise ValueError("Frozen batch lacks Public corpus provenance")
    _, verified = verified_public_corpus(package, mask)
    if provenance != verified:
        raise ValueError("Frozen Public corpus provenance differs")
    snapshot = CorpusSnapshot(path(package["ground_truth"]).read_bytes())
    if split_manifest(snapshot) != mask:
        raise ValueError("Runtime split manifest differs from frozen Private batch")
    if sha256(snapshot) != provenance["ground_truth_sha256"]:
        raise ValueError("Runtime label corpus differs from frozen Public evaluations")
    return snapshot


def freeze_package(package, online=False):
    destination = path(package["artifact_dir"]) / "frozen.json"
    if destination.exists():
        raise ValueError("Package already frozen; do not overwrite preregistration")
    validate_configurations(package)
    assert_generation_open(package)
    _, mask = questions(package)
    entries = []
    public_scores, provenance = verified_public_corpus(package, mask)
    preference = {"structured": 0, "structured_fallback": 1, "hybrid": 2, "vector": 3}
    cheap = [c for c in package["configurations"] if c["name"] in preference]
    if {c["name"] for c in cheap} != set(preference):
        raise ValueError("All four requested cheap variants must be frozen")
    winner = min(cheap, key=lambda c: (-public_scores[c["name"]], preference[c["name"]]))["name"]
    # Freeze execution settings BEFORE any Private predictions or answer access.
    for configuration in package["configurations"]:
        manifest = fingerprint(package, configuration, mask)
        entries.append({"configuration": configuration, "manifest": manifest,
                        "manifest_sha256": digest(manifest)})
    for entry in entries:
        freeze(entry["manifest"], path(package["registry"]))
    write_once(destination, {"format_version": 1, "package_hash": digest(package), "selected_winner": winner,
                            "public_scores": public_scores, "corpus_provenance": provenance,
                            "frozen_at": datetime.now(timezone.utc).isoformat(), "entries": entries})
    return destination


def completed_private(package, entry, binding):
    """Read-only recovery; consumed claims are never eligible for rescoring."""
    manifest = entry["manifest"]
    identity = config_hash(manifest)
    with sqlite3.connect(f"file:{path(package['registry'])}?mode=ro", uri=True) as connection:
        record = connection.execute(
            "SELECT config,state,prediction_hash,gt_hash,artifact,artifact_hash FROM runs WHERE id=?",
            (identity,)).fetchone()
    if not record or json.loads(record[0]) != manifest:
        raise ValueError("Private registry configuration differs")
    output = path(package["artifact_dir"]) / entry["configuration"]["name"] / "private.json"
    if record[1] == "frozen":
        if any(value is not None for value in record[2:]) or any(
                output.with_suffix(suffix).exists() for suffix in (".json", ".csv", ".md", ".replay.json")):
            raise ValueError("Ambiguous frozen Private claim")
        return False
    if record[1] != "complete":
        raise ValueError("Private claim consumed; incomplete evaluation cannot be retried")
    if (not record[4] or Path(record[4]).resolve() != output.resolve()
            or sha256(output) != record[5] or record[2] != binding["prediction_sha256"]):
        raise ValueError("Completed Private artifact binding differs")
    artifact = read_json(output)
    statistics = read_json(output.with_name("private.replay.json"))
    if (artifact["configuration"] != manifest or artifact["configuration_id"] != identity
            or artifact["split"] != "private" or artifact["prediction_sha256"] != record[2]
            or artifact["ground_truth_sha256"] != record[3]
            or statistics["score_artifact_sha256"] != record[5]
            or statistics["prediction_sha256"] != record[2]):
        raise ValueError("Completed Private score identity differs")
    verify_score(artifact, statistics, expected_ids={int(row) for row, split in manifest["question_mask"].items()
                                                   if split == "private"})
    with output.with_suffix(".csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if rows != [{key: ";".join(value) if key == "question_types" else str(value)
                 for key, value in row.items()} for row in artifact["rows"]]:
        raise ValueError("Completed Private CSV differs")
    expected_report = (
        f"# Evaluation: {manifest.get('name', identity)}\n\nSplit: private; questions: {len(artifact['rows'])}; "
        f"mean Jaccard: {artifact['mean_jaccard']:.6f}.\n\n{PROVENANCE}.\n"
        f"\nConfiguration: `{identity}`. Historical API cost and latency are unknown unless recorded.\n")
    if output.with_suffix(".md").read_text(encoding="utf-8") != expected_report:
        raise ValueError("Completed Private report differs")
    return True


def archive_public(package, configuration_name=None, *, round_number=None):
    """Preserve prior Public artifacts before a new run overwrites them.

    History is evidence only: freeze, winner selection and Private read the
    per-configuration artifacts of the current round and never this archive.
    ``round_number`` keeps the configurations of one run in the same round when
    they are archived one at a time, each just before its own score() writes.
    """
    assert_generation_open(package)
    selected = [c for c in package["configurations"] if configuration_name in (None, c["name"])]
    return archive_public_round(path(package["artifact_dir"]), [c["name"] for c in selected],
                                keep_in_place=tuple(c["name"] for c in selected if c["variant"] == "original"),
                                round_number=round_number)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "pilot", "public", "freeze", "private_predictions", "private"])
    parser.add_argument("--package", default="config/runs/package.json", type=Path)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--configuration", help="One configuration for pilot/Public; all by default")
    args = parser.parse_args(argv)
    package = load_package(args.package)
    import fcntl
    lock = ROOT / ".cache/hackapizza/experiment.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        return run_command(package, args)


def run_command(package, args):
    if (path(package["artifact_dir"]) / "bundle.json").exists() and args.command != "private_predictions":
        raise ValueError("Completed result bundle is immutable; use artifact replay")
    if args.command == "preflight":
        if args.online:
            raise ValueError("Preflight is always offline")
        preflight(package)
        return 0
    if args.command == "pilot":
        pilot(package, args.online, args.configuration)
        return 0
    if args.command == "private":
        frozen = read_json(path(package["artifact_dir"]) / "frozen.json")
        mask = {int(row): split for row, split in frozen["entries"][0]["manifest"]["question_mask"].items()}
        qs = dict.fromkeys(package["question_policy"]["expected_row_ids"])
        if set(mask) != set(qs) or set(mask.values()) != {"public", "private"}:
            raise ValueError("Frozen split mask differs")
    else:
        qs, mask = questions(package)
    if args.command == "public":
        if path(package["artifact_dir"]).joinpath("frozen.json").exists():
            raise ValueError("Public tuning is closed after package freeze")
        selected = {row for row in qs if mask[row] == "public"}
        assert_generation_open(package)
        run_round = current_round_number(path(package["artifact_dir"]))
        for configuration in package["configurations"]:
            if args.configuration and configuration["name"] != args.configuration:
                continue
            submission = generate(package, configuration, selected=selected, online=args.online)
            if args.command == "public":
                # Archive only now: a failed generation leaves this configuration's prior artifacts in place.
                archive_public(package, configuration["name"], round_number=run_round)
                score(package, configuration, submission, "public")
                if configuration["variant"] != "original":
                    snapshot = submission.with_name("public-predictions.csv")
                    snapshot.write_bytes(submission.read_bytes())
    elif args.command == "freeze":
        freeze_package(package, online=args.online)
    else:
        if args.command == "private" and args.online:
            raise ValueError("Private scoring must be offline")
        frozen = read_json(path(package["artifact_dir"]) / "frozen.json")
        if frozen["package_hash"] != digest(package) or len(frozen["entries"]) != len(package["configurations"]):
            raise ValueError("Complete package must be frozen before any Private scoring")
        if [entry["configuration"] for entry in frozen["entries"]] != package["configurations"]:
            raise ValueError("Frozen configuration batch differs")
        for entry in frozen["entries"]:
            configuration = entry["configuration"]
            if entry["manifest"] != fingerprint(package, configuration, mask) or digest(entry["manifest"]) != entry["manifest_sha256"]:
                raise ValueError("Frozen input/configuration has changed")
        binding_path = path(package["artifact_dir"]) / "predictions-frozen.json"
        if args.command == "private_predictions" and not binding_path.exists():
            assert_generation_open(package)
            _, provenance = verified_public_corpus(package, mask)
            if frozen.get("corpus_provenance") != provenance:
                raise ValueError("Frozen batch lacks verified Public corpus provenance")
            bindings = []
            for entry in frozen["entries"]:
                submission = generate(package, entry["configuration"], selected=set(qs), online=args.online)
                bindings.append({"name": entry["configuration"]["name"],
                                 "manifest_sha256": entry["manifest_sha256"],
                                 "prediction_sha256": sha256(submission)})
            write_once(binding_path, {"entries": bindings, "corpus_provenance": provenance})
            return 0
        prediction_batch = read_json(binding_path)
        bindings = prediction_batch["entries"]
        if prediction_batch.get("corpus_provenance") != frozen.get("corpus_provenance"):
            raise ValueError("Prediction batch differs from frozen Public corpus provenance")
        if len(bindings) != len(frozen["entries"]):
            raise ValueError("All predictions must be bound before Private scoring")
        for entry, binding in zip(frozen["entries"], bindings):
            configuration = entry["configuration"]
            submission = (path(package["original_submission"]) if configuration["variant"] == "original"
                          else path(package["local_dir"]) / configuration["name"] / "predictions.csv")
            if binding != {"name": configuration["name"], "manifest_sha256": entry["manifest_sha256"],
                           "prediction_sha256": sha256(submission)}:
                raise ValueError("Frozen prediction binding changed")
        if args.command == "private_predictions":
            if (not frozen.get("corpus_provenance")
                    or prediction_batch.get("corpus_provenance") != frozen["corpus_provenance"]):
                raise ValueError("Prediction batch lacks frozen Public corpus provenance")
            return 0  # Existing seal verified above; never replace it.
        # Inspect all consumed claims before any remaining label access.
        completed = {entry["configuration"]["name"]: completed_private(package, entry, binding)
                     for entry, binding in zip(frozen["entries"], bindings)}
        completed_hashes = {
            read_json(path(package["artifact_dir"]) / entry["configuration"]["name"] / "private.json")[
                "ground_truth_sha256"]
            for entry in frozen["entries"] if completed[entry["configuration"]["name"]]}
        provenance = frozen.get("corpus_provenance")
        if len(completed_hashes) > 1 or (completed_hashes and provenance
                and completed_hashes != {provenance["ground_truth_sha256"]}):
            raise ValueError("Completed Private evaluations differ from frozen label corpus")
        if not all(completed.values()):
            if (not frozen.get("corpus_provenance")
                    or prediction_batch.get("corpus_provenance") != frozen["corpus_provenance"]):
                raise ValueError("Prediction batch lacks frozen Public corpus provenance")
            ground_truth = verified_private_corpus(package, frozen, mask)
            label_hash = sha256(ground_truth)
            if completed_hashes and completed_hashes != {label_hash}:
                raise ValueError("Runtime label corpus differs from completed Private evaluations")
        for entry in frozen["entries"]:
            configuration = entry["configuration"]
            submission = (path(package["original_submission"]) if configuration["variant"] == "original"
                          else path(package["local_dir"]) / configuration["name"] / "predictions.csv")
            if not completed[configuration["name"]]:
                score(package, configuration, submission, "private", entry["manifest"], ground_truth=ground_truth)
    return 0


if __name__ == "__main__":
    sys.exit(main())
