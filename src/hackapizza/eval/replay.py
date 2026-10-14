"""Offline integrity checking of completed artifacts, not independent label scoring.

The seal is an integrity commitment, not a signature or proof of authenticity.
Ignored assets are identified by their recorded hashes; this mode does not claim
to recompute absent cache payloads or independently verify external labels.
"""
import csv
from decimal import Decimal, ROUND_CEILING
import hashlib
import json
import math
from pathlib import Path
import time

from hackapizza.cache import digest
from hackapizza.eval.history import current_round_number, development_rounds, incomplete_history, verify_history
from hackapizza.eval.scorer import config_hash, read_submission
from hackapizza.entities import load_mapping
from hackapizza.ingest.sources import sha256
from hackapizza.qa.repair import repair_policy_path


def execution_files(root, package, pipeline):
    """Inventory code and configuration bytes, including the policy actually read."""
    root = Path(root)
    def local(value):
        value = Path(value)
        return value if value.is_absolute() else root / value
    return (set(root.glob("src/**/*.py")) | set(root.glob("scripts/*.py"))
            | {file for file in (root / "config").rglob("*") if file.is_file()}
            | {root / "pyproject.toml", root / "uv.lock", local(package["pipeline_config"]),
               local(pipeline["models_config"]), local(pipeline["mapping"]), local(package["taxonomy"]),
               local(package["questions"]), root / "data/Misc/Distanze.csv",
               repair_policy_path(pipeline, root=root)})


def execution_file_key(file, root):
    return str(file.relative_to(root)) if file.is_relative_to(root) else str(file)


def integer(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected nonnegative integer count")
    return value


def unique(rows, key):
    values = [row[key] for row in rows]
    if len(set(values)) != len(values):
        raise ValueError("Duplicate artifact IDs")
    return dict(zip(values, rows))


def verify_score(artifact, statistics, *, expected_ids=None, taxonomy=None):
    rows = unique(artifact["rows"], "row_id")
    counts = unique(statistics["counts"], "row_id")
    if not rows or set(rows) != set(counts) or (expected_ids is not None and set(rows) != set(expected_ids)):
        raise ValueError("Replay row coverage differs")
    if integer(artifact["question_count"]) != len(rows):
        raise ValueError("Question count differs")
    scores, categories = [], {}
    for row_id, row in rows.items():
        integer(row_id)
        count = counts[row_id]
        intersection, union = integer(count["intersection"]), integer(count["union"])
        predicted, expected = integer(row["predicted_count"]), integer(row["expected_count"])
        if (integer(row["intersection_count"]) != intersection or integer(row["union_count"]) != union
                or intersection > min(predicted, expected) or union < max(predicted, expected)
                or intersection + union != predicted + expected):
            raise ValueError("Replay exact count arithmetic differs")
        score = intersection / union if union else 1.0
        if score != row["jaccard"]:
            raise ValueError("Replay per-row score differs")
        types = row["question_types"]
        if len(types) != len(set(types)) or any(not isinstance(t, str) or not t for t in types):
            raise ValueError("Invalid category coverage")
        if taxonomy is not None and types != taxonomy[row_id]:
            raise ValueError("Reviewed taxonomy coverage differs")
        for typ in types:
            categories.setdefault(typ, []).append(score)
        scores.append(score)
    mean = sum(scores) / len(scores)
    if mean != artifact["mean_jaccard"] or sum(s == 0 for s in scores) != integer(artifact["zero_score_count"]):
        raise ValueError("Replay aggregate score differs")
    expected_categories = {key: {"rows": len(values), "mean_jaccard": sum(values) / len(values)}
                           for key, values in categories.items()}
    if artifact["by_type"] != expected_categories:
        raise ValueError("Replay category score differs")
    for value in artifact["by_type"].values():
        integer(value["rows"])
    return mean


def usd(micro):
    return str(Decimal(micro) / 1_000_000)


def verify_cost(cost, configuration_names):
    requests = unique(cost["requests"], "id")
    if len({r["cache_key"] for r in requests.values()}) != len(requests):
        raise ValueError("Duplicate charged request cache identity")
    for record in requests.values():
        for key in ("id", "cache_key", "run_id", "stage", "config_hash"):
            if not isinstance(record[key], str) or not record[key]:
                raise ValueError("Invalid cost request identity")
        latency = record.get("metadata", {}).get("latency_seconds")
        if latency is not None and (type(latency) not in {int, float} or not math.isfinite(latency) or latency < 0):
            raise ValueError("Invalid provider latency")
        reserved, charged = integer(record["reserved"]), integer(record["charged"])
        if not reserved or not record["id"]:
            raise ValueError("Invalid reservation")
        status = record["status"]
        if status not in {"complete", "pending", "unknown_usage", "unknown_exposure", "bound_violation"}:
            raise ValueError("Unknown settlement status")
        if ((status == "complete" and charged > reserved)
                or (status in {"pending", "unknown_usage", "unknown_exposure"} and charged != reserved)
                or (status == "bound_violation" and charged < reserved)):
            raise ValueError("Settlement differs from conservative reservation")
        metadata_cost = record.get("metadata", {}).get("cost_usd")
        if metadata_cost is not None:
            amount = Decimal(str(metadata_cost))
            if not amount.is_finite() or amount < 0 or int((amount * 1_000_000).to_integral_value(rounding=ROUND_CEILING)) != charged:
                raise ValueError("Provider settlement metadata differs from integer ledger")
        if record["purpose"] not in {"pilot", "shared_assets", "answer", "unattributed"}:
            raise ValueError("Unknown cost purpose")
    total = sum(r["charged"] for r in requests.values())
    shared_ids = {key for key, r in requests.items() if r["purpose"] == "shared_assets"}
    shared = sum(requests[key]["charged"] for key in shared_ids)
    if cost["currency"] != "USD" or integer(cost["accounted_micro_usd"]) != total or cost["accounted_usd"] != usd(total):
        raise ValueError("Project cost total differs")
    if integer(cost["shared_asset_micro_usd"]) != shared or cost["shared_asset_cost_usd"] != usd(shared):
        raise ValueError("Shared cost differs")
    stages = {}
    for record in requests.values():
        stage = stages.setdefault(record["stage"], {"requests": 0, "charged_micro_usd": 0, "reserved_micro_usd": 0, "statuses": {}})
        stage["requests"] += 1
        stage["charged_micro_usd"] += record["charged"]
        stage["reserved_micro_usd"] += record["reserved"]
        stage["statuses"][record["status"]] = stage["statuses"].get(record["status"], 0) + 1
    if set(cost["stages"]) != set(stages):
        raise ValueError("Stage cost coverage differs")
    for key, expected in stages.items():
        for field in ("requests", "charged_micro_usd", "reserved_micro_usd"):
            integer(cost["stages"][key][field])
        for value in cost["stages"][key]["statuses"].values():
            integer(value)
        latencies = [r["metadata"]["latency_seconds"] for r in requests.values()
                     if r["stage"] == key and r.get("metadata", {}).get("latency_seconds") is not None]
        if cost["stages"][key]["provider_latencies_seconds"] != latencies:
            raise ValueError("Provider latency attribution differs")
        if any(cost["stages"][key].get(k) != v for k, v in expected.items()):
            raise ValueError("Stage cost arithmetic differs")
    asset_origins = cost["asset_origin_request_ids"]
    if len(set(asset_origins)) != len(asset_origins) or not set(asset_origins) <= set(requests):
        raise ValueError("Asset cost origins differ")
    if any(requests[key]["purpose"] not in {"pilot", "shared_assets"} for key in asset_origins):
        raise ValueError("Asset cost origin purpose differs")
    configurations = unique(cost["configurations"], "name")
    if set(configurations) != set(configuration_names):
        raise ValueError("Configuration cost coverage differs")
    claimed = set()
    for name, row in configurations.items():
        own_ids, origin_ids = row["incremental_request_ids"], row["answer_origin_request_ids"]
        if len(set(own_ids)) != len(own_ids) or len(set(origin_ids)) != len(origin_ids):
            raise ValueError("Duplicate configuration cost attribution")
        if not set(own_ids + origin_ids) <= set(requests) or claimed & set(own_ids):
            raise ValueError("Cost request attribution differs")
        if any(requests[key]["purpose"] != "answer" for key in own_ids) or any(requests[key]["purpose"] not in {"answer", "pilot"} for key in origin_ids):
            raise ValueError("Answer costs contain shared/pilot reservations")
        claimed.update(own_ids)
        incremental = sum(requests[key]["charged"] for key in own_ids)
        standalone_ids = shared_ids | set(asset_origins) | set(origin_ids) | set(own_ids)
        standalone = sum(requests[key]["charged"] for key in standalone_ids)
        if (integer(row["incremental_request_micro_usd"]) != incremental or row["incremental_request_cost_usd"] != usd(incremental)
                or integer(row["standalone_accounted_micro_usd"]) != standalone or row["standalone_accounted_cost_usd"] != usd(standalone)
                or row["shared_asset_cost_allocation_usd"] != str(Decimal(shared) / 1_000_000 / max(len(configurations), 1))):
            raise ValueError("Configuration cost arithmetic differs")
    if claimed != {key for key, record in requests.items() if record["purpose"] == "answer"}:
        raise ValueError("Unassigned answer cost")
    return total


TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")


def measured_seconds(value):
    if value is not None and (type(value) not in {int, float} or not math.isfinite(value) or value < 0):
        raise ValueError("Invalid measured latency")
    return value


def question_metric_row(record, configuration, requests, preparation_ids, answered_count):
    """Recompute one sanitized record from distinct canonical ledger origins."""
    calls = record["calls"]
    own = set(configuration["incremental_request_ids"])
    origins = {call["reservation_id"] for call in calls}
    if not origins <= set(requests) or not origins <= set(configuration["answer_origin_request_ids"]):
        raise ValueError("Question request origin attribution differs")
    if any(requests[key]["purpose"] not in {"answer", "pilot"} for key in origins):
        raise ValueError("Question call includes preparation request")
    for call in calls:
        if set(call) != {"reservation_id", "cache_hit"} or type(call["cache_hit"]) is not bool:
            raise ValueError("Invalid sanitized question call")
        if not call["cache_hit"] and call["reservation_id"] not in own:
            raise ValueError("Question dispatch absent from configuration spend")
    incremental_ids = {c["reservation_id"] for c in calls if not c["cache_hit"]}
    canonical = [requests[key] for key in sorted(origins)]
    usage = {}
    for field in TOKEN_FIELDS:
        values = [(r.get("metadata", {}).get("usage") or {}).get(field) for r in canonical]
        for value in values:
            if value is not None:
                integer(value)
        # No calls means known zero tokens; missing provider usage means unknown.
        usage[field] = None if any(v is None for v in values) else sum(values)
    latency = [measured_seconds(r.get("metadata", {}).get("latency_seconds")) for r in canonical]
    origin_cost = sum(r["charged"] for r in canonical)
    incremental = sum(requests[key]["charged"] for key in incremental_ids)
    prep = sum(requests[key]["charged"] for key in preparation_ids)
    allocated = Decimal(prep) / 1_000_000 / answered_count
    for request in canonical:
        measured = request.get("metadata", {}).get("usage") or {}
        for field in TOKEN_FIELDS:
            if measured.get(field) is not None:
                integer(measured[field])
        if (measured.get("reasoning_tokens") is not None and measured.get("output_tokens") is not None
                and measured["reasoning_tokens"] > measured["output_tokens"]):
            raise ValueError("Reasoning token usage exceeds output")
    identities = [{"request_id": r["id"], "requested_model": r.get("metadata", {}).get("requested_model"),
                   "observed_model": r.get("metadata", {}).get("observed_model"),
                   "endpoint": r.get("metadata", {}).get("endpoint"), "config_hash": r["config_hash"],
                   "request_schema_sha256": r.get("metadata", {}).get("request_schema_sha256")} for r in canonical]
    return {"configuration": configuration["name"], "row_id": record["row_id"], "split": record["split"],
            "question_hash": record["question_hash"], "answer_status": record["answer_status"], "calls": calls,
            "origin_request_ids": sorted(origins), "incremental_request_ids": sorted(incremental_ids),
            "request_identities": identities, **usage,
            "origin_micro_usd": origin_cost, "origin_cost_usd": usd(origin_cost),
            "incremental_micro_usd": incremental, "incremental_cost_usd": usd(incremental),
            "amortized_preparation_cost_usd": str(allocated),
            "standalone_cost_usd": str(Decimal(origin_cost) / 1_000_000 + allocated),
            "local_cache_hits": sum(c["cache_hit"] for c in calls),
            "cold_provider_latency_seconds": None if any(v is None for v in latency) else sum(latency),
            "answer_wall_seconds": measured_seconds(record["answer_wall_seconds"])}


def question_metric_summary(rows, cost):
    configurations = []
    for configuration in cost["configurations"]:
        selected = [r for r in rows if r["configuration"] == configuration["name"]]
        count = len(selected)
        def mean(field):
            values = [r[field] for r in selected]
            return sum(values) / count if count and all(v is not None for v in values) else None
        configurations.append({"name": configuration["name"], "answered_questions": count,
            "mean_origin_cost_usd": str(sum(Decimal(r["origin_cost_usd"]) for r in selected) / count) if count else None,
            "mean_standalone_cost_usd": str(Decimal(configuration["standalone_accounted_cost_usd"]) / count) if count else None,
            "mean_incremental_spend_usd": str(Decimal(configuration["incremental_request_cost_usd"]) / count) if count else None,
            "mean_cold_provider_latency_seconds": mean("cold_provider_latency_seconds"),
            "mean_answer_wall_seconds": mean("answer_wall_seconds"),
            "row_incremental_micro_usd": sum(r["incremental_micro_usd"] for r in selected),
            "unattributed_incremental_micro_usd": configuration["incremental_request_micro_usd"] - sum(r["incremental_micro_usd"] for r in selected)})
    return configurations


def verify_question_metrics(metrics, cost, *, question_hashes, mask, configuration_names):
    requests = unique(cost["requests"], "id")
    configurations = unique(cost["configurations"], "name")
    if metrics["format_version"] != 1 or metrics["currency"] != "USD":
        raise ValueError("Unknown question metrics format")
    rows = metrics["rows"]
    identities = [(r["configuration"], r["row_id"]) for r in rows]
    expected = {(name, row_id) for name in configuration_names for row_id in question_hashes}
    if len(set(identities)) != len(identities) or set(identities) != expected:
        raise ValueError("Question metrics coverage differs")
    prep = {r["id"] for r in requests.values() if r["purpose"] == "shared_assets"} | set(cost["asset_origin_request_ids"])
    if metrics["preparation_request_ids"] != sorted(prep):
        raise ValueError("Question preparation attribution differs")
    attributed = set()
    dispatched = set()
    for row in rows:
        row_id = integer(row["row_id"])
        if row["question_hash"] != question_hashes[row_id] or row["split"] != mask[str(row_id)]:
            raise ValueError("Question metrics identity or split differs")
        configuration = configurations[row["configuration"]]
        count = sum(r["configuration"] == row["configuration"] for r in rows)
        expected_row = question_metric_row(row, configuration, requests, prep, count)
        if row != expected_row:
            raise ValueError("Question metrics arithmetic or metadata differs")
        own = set(row["incremental_request_ids"])
        if dispatched & own:
            raise ValueError("Request dispatched in multiple questions")
        dispatched.update(own)
        attributed.update(row["origin_request_ids"])
    remaining = sorted(set(requests) - prep - attributed)
    failed = sorted(key for key in remaining if requests[key]["status"] != "complete")
    if (metrics["unattributed_request_ids"] != remaining or metrics["unattributed_failed_request_ids"] != failed
            or metrics["unattributed_micro_usd"] != sum(requests[k]["charged"] for k in remaining)
            or metrics["configurations"] != question_metric_summary(rows, cost)):
        raise ValueError("Question summary or unattributed exposure differs")


def question_metrics_csv_rows(rows):
    """Stable CSV encoding retains null and structured identities without payloads."""
    return [{k: json.dumps(v, sort_keys=True, separators=(",", ":")) if isinstance(v, (list, dict))
             else "null" if v is None else str(v) for k, v in row.items()} for row in rows]


def verify_quality(quality, policy=None):
    dishes, menus = integer(quality["sample_dishes"]), integer(quality["sample_menus"])
    if not 0 < menus <= dishes:
        raise ValueError("Invalid extraction sample coverage")
    if policy and any(quality.get(key) != expected for key, expected in policy.items()):
        raise ValueError("Extraction review protocol differs")
    names = {"dish_presence", "ingredient_relation", "technique_relation", "restaurant", "planet", "chef", "chef_licence_relation"}
    if set(quality["metrics"]) != names:
        raise ValueError("Extraction metric coverage differs")
    for name, metric in quality["metrics"].items():
        tp, fp, fn = (integer(metric[key]) for key in ("true_positive", "false_positive", "false_negative"))
        precision, recall = tp / (tp + fp) if tp + fp else None, tp / (tp + fn) if tp + fn else None
        if metric["precision"] != precision or metric["recall"] != recall:
            raise ValueError("Extraction precision/recall arithmetic differs")
        if name == "dish_presence" and (tp + fn != dishes or fp != 0):
            raise ValueError("Extraction dish coverage differs")
        if name in {"restaurant", "planet", "chef"} and (tp + fn > menus or tp + fp > menus):
            raise ValueError("Extraction header count exceeds sampled menus")
    missing = quality["missing_dish_ids"]
    if len(set(missing)) != len(missing) or any(type(row) is not int or row < 0 for row in missing):
        raise ValueError("Invalid missing dish IDs")
    if len(missing) != quality["metrics"]["dish_presence"]["false_negative"]:
        raise ValueError("Missing dish count differs")


def required_files(frozen):
    files = {"frozen.json", "predictions-frozen.json", "summary.json", "summary.csv", "summary.md", "cost-latency.json", "question-metrics.json", "question-metrics.csv"}
    for entry in frozen["entries"]:
        for split in ("public", "private"):
            for suffix in ("json", "replay.json", "csv", "md"):
                files.add(f"{entry['configuration']['name']}/{split}.{suffix}")
    return files


def replay(package_path, *, root=None, require_predictions=False, artifact_dir=None, verify_seal=True):
    started = time.perf_counter()
    root = Path(root) if root else Path.cwd()
    def local(value):
        value = Path(value)
        return value if value.is_absolute() else root / value
    def read(value):
        return json.loads(Path(value).read_text())
    package = read(local(package_path))
    output = local(artifact_dir or package["artifact_dir"])
    frozen = read(output / "frozen.json")
    bindings = unique(read(output / "predictions-frozen.json")["entries"], "name")
    configurations = unique(package["configurations"], "name")
    entries = {e["configuration"]["name"]: e for e in frozen["entries"]}
    if (len(entries) != len(frozen["entries"]) or set(entries) != set(configurations) or set(bindings) != set(entries)
            or frozen["package_hash"] != digest(package)):
        raise ValueError("Replay frozen package differs")
    required = required_files(frozen)
    if package.get("extraction_review_policy"):
        required.add("extraction-quality.json")
    if verify_seal:
        seal = read(output / "bundle.json")
        if seal["package_hash"] != digest(package) or not required <= set(seal["files"]):
            raise ValueError("Incomplete result bundle seal")
        for name, expected in seal["files"].items():
            candidate = (output / name).resolve()
            if not candidate.is_relative_to(output.resolve()) or name == "bundle.json" or sha256(candidate) != expected:
                raise ValueError("Completed result bundle changed")
    policy = package["question_policy"]
    with local(package["questions"]).open(encoding="utf-8", newline="") as stream:
        questions = [{"row_id": int(r.get("row_id", n)), "question": r.get("domanda") or r.get("question")}
                     for n, r in enumerate(csv.DictReader(stream), 1)]
    if [r["row_id"] for r in questions] != policy["expected_row_ids"] or digest(questions) != policy["ordered_questions_sha256"]:
        raise ValueError("Canonical question identity differs")
    taxonomy_path = local(package["taxonomy"])
    if sha256(taxonomy_path) != policy["taxonomy_sha256"]:
        raise ValueError("Reviewed taxonomy changed")
    with taxonomy_path.open(encoding="utf-8", newline="") as stream:
        taxonomy_rows = list(csv.DictReader(stream))
    if [int(r["row_id"]) for r in taxonomy_rows] != policy["expected_row_ids"]:
        raise ValueError("Taxonomy question coverage differs")
    taxonomy = {}
    for question, row in zip(questions, taxonomy_rows):
        if row["prompt_sha256"] != hashlib.sha256(question["question"].encode()).hexdigest():
            raise ValueError("Taxonomy prompt identity differs")
        taxonomy[question["row_id"]] = [k for k, v in row.items() if v == "1" and k not in {"row_id", "prompt_sha256", "note"}]
    verified, summaries = [], []
    common_mask = None
    label_identity = None
    for name, entry in entries.items():
        manifest, configuration, binding = entry["manifest"], entry["configuration"], bindings[name]
        if (configuration != configurations[name] or manifest["configuration"] != configuration
                or manifest["package_hash"] != digest(package) or digest(manifest) != entry["manifest_sha256"]
                or binding["manifest_sha256"] != digest(manifest)):
            raise ValueError("Replay manifest/configuration differs")
        mask = manifest["question_mask"]
        if set(mask) != {str(i) for i in policy["expected_row_ids"]} or set(mask.values()) != {"public", "private"}:
            raise ValueError("Frozen split mask differs")
        if common_mask is not None and mask != common_mask:
            raise ValueError("Configurations disagree on split mask")
        common_mask = mask
        pipeline = read(local(package["pipeline_config"]))
        expected_files = execution_files(root, package, pipeline)
        if (set(manifest["files"]) != {execution_file_key(file, root) for file in expected_files}
                or manifest["pipeline"] != pipeline or manifest["models"] != read(local(pipeline["models_config"]))
                or set(manifest["assets"]) != {"ingested", "extraction", "store", "index"}):
            raise ValueError("Frozen execution identity coverage differs")
        for file, expected in manifest["files"].items():
            if sha256(local(file)) != expected:
                raise ValueError("Frozen code/configuration file changed")
        source_policy = package["source_policy"]
        source_root = local(source_policy["directory"])
        inventory = {file.relative_to(source_root).as_posix() for file in source_root.rglob("*")
                     if file.is_file() and file.suffix.lower() in source_policy["suffixes"]}
        if inventory != set(manifest["sources"]):
            raise ValueError("Frozen source inventory changed")
        for file, expected in manifest["sources"].items():
            if sha256(source_root / file) != expected:
                raise ValueError("Frozen source changed")
        submission = (local(package["original_submission"]) if configuration["variant"] == "original"
                      else local(package["local_dir"]) / name / "predictions.csv")
        if require_predictions and sha256(submission) != binding["prediction_sha256"]:
            raise ValueError("Replay prediction hash differs")
        for split in ("public", "private"):
            score_path = output / name / f"{split}.json"
            artifact, statistics = read(score_path), read(score_path.with_name(f"{split}.replay.json"))
            expected_config = manifest if split == "private" else {
                "name": name, "protocol": "public-development-v1", "configuration": configuration, "package_hash": digest(package)}
            if split == "public" and configuration["variant"] != "original":
                expected_config["execution_fingerprint"] = manifest
            if (artifact["configuration"] != expected_config or artifact["configuration_id"] != config_hash(expected_config)
                    or artifact["split"] != split or sha256(score_path) != statistics["score_artifact_sha256"]
                    or artifact["prediction_sha256"] != statistics["prediction_sha256"]):
                raise ValueError("Replay score identity differs")
            if split == "private" and artifact["prediction_sha256"] != binding["prediction_sha256"]:
                raise ValueError("Replay Private predictions differ")
            if label_identity is not None and artifact["ground_truth_sha256"] != label_identity:
                raise ValueError("Score artifacts disagree on external label identity")
            label_identity = artifact["ground_truth_sha256"]
            expected_ids = {int(i) for i, value in mask.items() if value == split}
            mean = verify_score(artifact, statistics, expected_ids=expected_ids, taxonomy=taxonomy)
            with score_path.with_suffix(".csv").open(newline="") as stream:
                csv_rows = list(csv.DictReader(stream))
            expected_csv = [{key: ";".join(value) if key == "question_types" else str(value)
                             for key, value in row.items()} for row in artifact["rows"]]
            if csv_rows != expected_csv:
                raise ValueError("CSV exact score statistics differ")
            if require_predictions:
                csv_path = submission if split == "private" or configuration["variant"] == "original" else submission.with_name("public-predictions.csv")
                if sha256(csv_path) != artifact["prediction_sha256"]:
                    raise ValueError("Replay prediction snapshot differs")
                predictions = read_submission(csv_path, set(load_mapping(local(manifest["pipeline"]["mapping"])).values()))
                if set(predictions) != set(policy["expected_row_ids"]) or any(len(predictions[r["row_id"]]) != r["predicted_count"] for r in artifact["rows"]):
                    raise ValueError("Replay prediction counts differ")
            verified.append({"name": name, "split": split, "mean_jaccard": mean})
            summaries.append({"configuration": name, "split": split, "mean_jaccard": mean,
                              "questions": artifact["question_count"], "zero_score_count": artifact["zero_score_count"],
                              "artifact_sha256": sha256(score_path)})
    summary = read(output / "summary.json")
    if summary["results"] != summaries:
        raise ValueError("Summary disagrees with score artifacts")
    # Archived Public rounds are evidence only: verified without labels, never used below.
    public_ids = {int(i) for i, value in common_mask.items() if value == "public"}
    flagged = []
    verify_history(output, public_ids, verify_score, config_hash, label_identity, incomplete=flagged)
    rounds = development_rounds(output, list(entries))
    if summary.get("development_rounds") != rounds or summary.get("incomplete_history", []) != incomplete_history(output):
        raise ValueError("Development rounds disagree with preserved Public artifacts")
    with (output / "summary.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    base = ("configuration", "split", "mean_jaccard", "questions", "zero_score_count", "artifact_sha256")
    archived = ("round", "configuration", "mean_jaccard", "questions", "zero_score_count",
                "package_hash", "configuration_id", "artifact_sha256")
    if any(row.get("current") not in {"True", "False"} for row in table):
        raise ValueError("CSV summary disagrees with scores")
    current = [row for row in table if row["current"] == "True"]
    try:
        csv_matches = ([{k: row[k] for k in base} for row in current] == [{k: str(v) for k, v in row.items()} for row in summaries]
                       and all(row["round"] == str(current_round_number(output)) for row in current)
                       and [{k: row[k] for k in archived} for row in table if row["current"] == "False"]
                       == [{k: str(r[k]) for k in archived} for r in rounds if not r["current"]])
    except KeyError as error:
        raise ValueError(f"CSV summary lacks column {error}") from None
    if not csv_matches:
        raise ValueError("CSV summary disagrees with scores")
    expected_public = {r["name"]: r["mean_jaccard"] for r in verified if r["split"] == "public"}
    preference = {"structured": 0, "structured_fallback": 1, "hybrid": 2, "vector": 3}
    if not set(preference) <= set(entries):
        raise ValueError("Mandatory comparisons missing")
    winner = min(preference, key=lambda name: (-expected_public[name], preference[name]))
    if frozen["public_scores"] != expected_public or frozen["selected_winner"] != winner:
        raise ValueError("Frozen Public results differ")
    quality_path = output / "extraction-quality.json"
    if package.get("extraction_review_policy") or quality_path.exists():
        quality = read(quality_path)
        verify_quality(quality, package.get("extraction_review_policy"))
        if any(quality["extraction_sha256"] != entry["manifest"]["assets"]["extraction"] for entry in entries.values()):
            raise ValueError("Quality report belongs to different extraction assets")
    cost = read(output / "cost-latency.json")
    verify_cost(cost, {name for name, c in configurations.items() if c["variant"] != "original"})
    metrics = read(output / "question-metrics.json")
    verify_question_metrics(metrics, cost, question_hashes={q["row_id"]: digest(q["question"]) for q in questions},
                            mask=common_mask, configuration_names=set(configurations) - {n for n, c in configurations.items() if c["variant"] == "original"})
    with (output / "question-metrics.csv").open(newline="") as stream:
        if list(csv.DictReader(stream)) != question_metrics_csv_rows(metrics["rows"]):
            raise ValueError("CSV question metrics differ")
    return {"question_metrics": metrics["configurations"], "verified": verified, "provider_calls": 0, "incremental_cost_usd": 0, "labels_read": False,
            "incomplete_history": flagged, "mode": "completed artifact integrity replay", "local_predictions_checked": require_predictions,
            "disk_replay_wall_seconds": time.perf_counter() - started,
            "limitation": "Integer statistics checked; no independent label rescore, signature, or absent cache verification"}
