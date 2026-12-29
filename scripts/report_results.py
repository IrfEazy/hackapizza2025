"""Generate result, cost, extraction quality, and Public error summaries."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3
import sys

from hackapizza.eval.replay import (replay, required_files, usd, verify_cost, question_metric_row,
    question_metric_summary, question_metrics_csv_rows, verify_question_metrics)
from hackapizza.cache import digest
from hackapizza.eval.history import current_round_number, development_rounds, incomplete_history, rounds_markdown
from hackapizza.entities import normalize_name
from hackapizza.ingest.sources import sha256

ROOT = Path(__file__).resolve().parents[1]


def path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def read(value):
    return json.loads(path(value).read_text())


def write(value, payload):
    value = path(value)
    value.parent.mkdir(parents=True, exist_ok=True)
    value.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def count_sets(expected, actual):
    expected, actual = set(expected), set(actual)
    return {"true_positive": len(expected & actual), "false_positive": len(actual - expected),
            "false_negative": len(expected - actual)}


def metric(counts):
    tp, fp, fn = (counts[key] for key in ("true_positive", "false_positive", "false_negative"))
    return {**counts, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def licence_grade(value):
    if isinstance(value, int) or str(value).isdigit():
        return int(value)
    numerals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    value = str(value).upper()
    if not value or any(c not in numerals for c in value):
        return value
    return sum(-numerals[c] if i + 1 < len(value) and numerals[c] < numerals[value[i + 1]] else numerals[c]
               for i, c in enumerate(value))


def extraction_quality(gold, extraction):
    totals = {name: Counter() for name in ("dish_presence", "ingredient_relation", "technique_relation",
                                          "restaurant", "planet", "chef", "chef_licence_relation")}
    observed_headers = set()
    missing_dishes = []
    for sample in gold["samples"]:
        menu = next((m["value"] for m in extraction["menus"]
                     if Path(m["source"]).name == sample["source"]), {})
        dish = next((d for d in menu.get("dishes", []) if d.get("dish_id") == sample["dish_id"]), {})
        totals["dish_presence"].update(count_sets({sample["dish_id"]}, {sample["dish_id"]} if dish else set()))
        if not dish:
            missing_dishes.append(sample["dish_id"])
        for field in ("ingredients", "techniques"):
            actual = {normalize_name(i["name"]) for i in dish.get(field, [])}
            expected = {normalize_name(i) for i in sample[field]}
            totals["ingredient_relation" if field == "ingredients" else "technique_relation"].update(count_sets(expected, actual))
        if sample["source"] in observed_headers:
            continue
        observed_headers.add(sample["source"])
        for field in ("restaurant", "planet", "chef"):
            expected = {normalize_name(sample[field])} if sample.get(field) else set()
            actual = {normalize_name(menu[field])} if menu.get(field) else set()
            totals[field].update(count_sets(expected, actual))
        expected = {(normalize_name(name), licence_grade(grade)) for name, grade in sample.get("licences", {}).items()}
        actual = {(normalize_name(i["name"]), i["grade"]) for i in menu.get("licences", [])}
        totals["chef_licence_relation"].update(count_sets(expected, actual))
    return {"sample_dishes": len(gold["samples"]), "sample_menus": len(observed_headers),
            "missing_dish_ids": missing_dishes, "metrics": {k: metric(v) for k, v in totals.items()},
            "seed": gold["seed"], "protocol": gold["protocol"],
            "limitations": ["Three menus, nine first-listed dishes; list-format sample only",
                            "One source annotator; independent review/adjudication status must be recorded",
                            "No coverage claim for prose-only menus, quantities, dietary icons or legal rules",
                            "Name comparison uses repository punctuation/case normalization; no semantic matching"]}


def public_errors(artifact, evidence):
    records = {r["row_id"]: r for r in evidence.get("records", [])}
    categories = Counter()
    examples = []
    for row in artifact["rows"]:
        if row["jaccard"] == 1:
            continue
        record = records.get(row["row_id"], {})
        if record.get("status") in {"unsupported", "invalid_plan", "partial"}:
            category = record["status"]
        elif not row["predicted_count"]:
            category = "empty_prediction_with_reference_matches"
        elif row["jaccard"] == 0:
            category = "disjoint_nonempty_prediction"
        else:
            category = "partial_set_overlap"
        categories[category] += 1
        examples.append({"row_id": row["row_id"], "jaccard": row["jaccard"], "category": category,
                "question_types": row["question_types"], "question_sha256": record.get("question_hash"),
                "source_references": [{key: item[key] for key in ("source", "source_sha256", "page") if key in item}
                                      for item in record.get("evidence", [])[:3]],
                "annotation": ("Recorded source references require manual review of completeness and constraint correctness"
                               if record.get("evidence") else "No preserved answer evidence for this row; source review required"),
                "root_cause": "uncertain; retrieval, extraction, rule coverage and planning remain possible"})
    examples = sorted(examples, key=lambda item: (not bool(item["source_references"]), item["jaccard"], item["row_id"]))[:5]
    return {"split": "public", "error_rows": sum(categories.values()), "categories": dict(categories),
            "examples": examples, "example_review": "automatic triage; source annotations pending manual review"}


def cost_report(package, pipeline):
    """Integer ledger accounting includes every failed or unresolved reservation."""
    ledger = ROOT / ".cache/hackapizza/spend.sqlite"
    requests = []
    if ledger.exists():
        with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as connection:
            connection.row_factory = sqlite3.Row
            requests = [dict(r) for r in connection.execute("SELECT * FROM requests ORDER BY rowid")]
    attribution_path = path(package["local_dir"]) / "request-attribution.json"
    attribution = read(attribution_path) if attribution_path.exists() else {}
    measurements = {}
    for configuration in package["configurations"]:
        if configuration["variant"] == "original":
            continue
        value = path(package["local_dir"]) / configuration["name"] / "measurement.json"
        measurements[configuration["name"]] = read(value) if value.exists() else {}
    asset_origins = set()
    for asset in ("extraction", "index"):
        if path(pipeline[asset]).exists():
            asset_origins.update(c["reservation_id"] for c in read(pipeline[asset]).get("calls", []) if c.get("reservation_id"))
    own = {name: {r["id"] for r in m.get("request_records", [])} for name, m in measurements.items()}
    stages, sanitized = {}, []
    for record in requests:
        purpose = attribution.get(record["id"])
        if purpose is None:
            if record["id"] in asset_origins:
                purpose = "shared_assets"
            elif any(record["id"] in ids for ids in own.values()):
                purpose = "answer"
            else:
                purpose = "unattributed"
        metadata = json.loads(record["metadata"] or "{}")
        stage = stages.setdefault(record["stage"], {"requests": 0, "charged_micro_usd": 0,
                          "reserved_micro_usd": 0, "statuses": {}, "provider_latencies_seconds": []})
        stage["requests"] += 1
        stage["charged_micro_usd"] += record["charged"]
        stage["reserved_micro_usd"] += record["reserved"]
        stage["statuses"][record["status"]] = stage["statuses"].get(record["status"], 0) + 1
        if metadata.get("latency_seconds") is not None:
            stage["provider_latencies_seconds"].append(metadata["latency_seconds"])
        sanitized.append({k: record[k] for k in ("id", "cache_key", "run_id", "stage", "config_hash", "reserved", "charged", "status")}
                         | {"metadata": metadata, "purpose": purpose})
    by_id = {r["id"]: r for r in sanitized}
    shared_ids = {r["id"] for r in sanitized if r["purpose"] == "shared_assets"}
    if not asset_origins <= set(by_id):
        raise ValueError("Cached asset originating cost is absent from canonical ledger")
    shared = sum(by_id[key]["charged"] for key in shared_ids)
    configurations = []
    for name, measurement in measurements.items():
        own_ids = sorted(key for key in own[name] if by_id[key]["purpose"] == "answer")
        calls = measurement.get("recorded_calls", [])
        origin_ids = sorted({c["reservation_id"] for c in calls if c.get("reservation_id")})
        if not set(origin_ids) <= set(by_id):
            raise ValueError("Cached answer originating cost is absent from canonical ledger")
        incremental = sum(by_id[key]["charged"] for key in own_ids)
        standalone = sum(by_id[key]["charged"] for key in shared_ids | asset_origins | set(origin_ids) | set(own_ids))
        from decimal import Decimal
        configurations.append({"name": name, "incremental_request_ids": own_ids, "answer_origin_request_ids": origin_ids,
                    "incremental_request_micro_usd": incremental, "incremental_request_cost_usd": usd(incremental),
                    "standalone_accounted_micro_usd": standalone, "standalone_accounted_cost_usd": usd(standalone),
                    "shared_asset_cost_allocation_usd": str(Decimal(shared) / 1_000_000 / max(len(measurements), 1)),
                    "answer_wall_seconds": measurement.get("answer_wall_seconds", 0),
                    "local_cache_hits": sum(bool(c.get("cache_hit")) for c in calls)})
    total = sum(r["charged"] for r in sanitized)
    report = {"currency": "USD", "accounted_micro_usd": total, "accounted_usd": usd(total),
            "accounting_note": "Known settlement plus full reservation for pending/unknown usage; not an invoice",
            "shared_asset_micro_usd": shared, "shared_asset_cost_usd": usd(shared),
            "asset_origin_request_ids": sorted(asset_origins),
            "standalone_definition": "Full applicable shared preparation including failures plus unique original costs of reused asset/answer calls and own attempts; not additive across configurations or a fresh-call quote",
            "shared_cost_allocation": "Equal share of production preparation attempts; pilot origins counted in standalone applicability only",
            "stages": stages, "requests": sanitized, "configurations": configurations,
            "disk_replay": "Separate measured warm disk timing, zero provider calls; provider latencies are recorded original request measurements"}
    verify_cost(report, set(measurements))
    return report


def question_metrics_report(package, cost, frozen):
    """Export only question identities and measured calls, never prompts or labels."""
    configurations = {c["name"]: c for c in cost["configurations"]}
    requests = {r["id"]: r for r in cost["requests"]}
    prep = {r["id"] for r in cost["requests"] if r["purpose"] == "shared_assets"} | set(cost["asset_origin_request_ids"])
    with path(package["questions"]).open(encoding="utf-8", newline="") as stream:
        hashes = {int(r.get("row_id", n)): digest(r.get("domanda") or r.get("question"))
                  for n, r in enumerate(csv.DictReader(stream), 1)}
    entries = {e["configuration"]["name"]: e for e in frozen["entries"]}
    rows = []
    for name, configuration in configurations.items():
        evidence_path = path(package["local_dir"]) / name / "evidence.json"
        evidence = read(evidence_path)
        records = evidence["records"]
        mask = entries[name]["manifest"]["question_mask"]
        for record in sorted(records, key=lambda r: r["row_id"]):
            sanitized = {"row_id": record["row_id"], "question_hash": record["question_hash"],
                "split": mask[str(record["row_id"])], "answer_status": record.get("status"),
                "answer_wall_seconds": record.get("answer_wall_seconds"),
                "calls": [{"reservation_id": c["reservation_id"], "cache_hit": c["cache_hit"]}
                          for c in record.get("calls", [])]}
            rows.append(question_metric_row(sanitized, configuration, requests, prep, len(records)))
    attributed = {key for r in rows for key in r["origin_request_ids"]}
    remaining = sorted(set(requests) - prep - attributed)
    report = {"format_version": 1, "currency": "USD", "rows": rows,
        "preparation_request_ids": sorted(prep),
        "unattributed_request_ids": remaining,
        "unattributed_failed_request_ids": [key for key in remaining if requests[key]["status"] != "complete"],
        "unattributed_micro_usd": sum(requests[key]["charged"] for key in remaining),
        "configurations": question_metric_summary(rows, cost),
        "definitions": {
            "tokens": "Distinct original ledger requests within each question; missing usage is null, input excludes cached input, reasoning is a subset of output",
            "cold_provider_latency_seconds": "Sum of distinct original provider request durations; null if any duration is unavailable; excludes local execution and shared preparation",
            "answer_wall_seconds": "Recorded local answer wall duration, possibly cache warm; never replaced with cold provider duration",
            "amortized_preparation_cost_usd": "All shared production attempts plus distinct applicable asset origins, divided equally across answered rows of this configuration; overlaps between configurations",
            "mean_standalone_cost_usd": "Full applicable preparation, distinct answer origins and own attempts including unattributed failed attempts divided by answered count; not additive across configurations",
            "mean_incremental_spend_usd": "Actual newly dispatched configuration answer charges including unlinked attempts divided by answered count; preparation counted once in project cost ledger",
            "request_schema_sha256": "Exact schema digest only if preserved in original request metadata; null means unavailable, config_hash records execution identity",
            "unknown_exposure": "All ledger reservations remain in cost-latency.json, including requests without a recoverable question attribution"}}
    mask = next(iter(entries.values()))["manifest"]["question_mask"]
    verify_question_metrics(report, cost, question_hashes=hashes, mask=mask, configuration_names=set(configurations))
    return report


def seal_bundle(package, package_path):
    """Finalize after all scores and reports exist; never silently reseal changes."""
    output = path(package["artifact_dir"])
    if (output / "bundle.json").exists():
        return replay(package_path, root=ROOT)
    result = replay(package_path, root=ROOT, verify_seal=False)
    files = required_files(read(output / "frozen.json"))
    files.update(str(file.relative_to(output)) for file in output.rglob("*")
                 if file.is_file() and file.suffix in {".json", ".csv", ".md"} and file.name != "bundle.json"
                 and not any(part.endswith(".partial") for part in file.relative_to(output).parts))
    import os
    import tempfile
    payload = {"format_version": 1, "package_hash": digest(package),
               "files": {name: sha256(output / name) for name in sorted(files)},
               "claim": "Content integrity commitment, not external authenticity or independent label scoring"}
    with tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, output / "bundle.json")
    finally:
        temporary.unlink()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="config/runs/package.json")
    parser.add_argument("--seal", action="store_true", help="Seal existing complete reports after review; does not regenerate them")
    args = parser.parse_args(argv)
    package = read(args.package)
    output = path(package["artifact_dir"])
    if (output / "bundle.json").exists():
        replay(args.package, root=ROOT)
        return 0
    if args.seal:
        seal_bundle(package, args.package)
        return 0
    results, identities = [], {}
    for configuration in package["configurations"]:
        for split in ("public", "private"):
            score_path = output / configuration["name"] / f"{split}.json"
            if not score_path.exists():
                continue
            artifact = read(score_path)
            results.append({"configuration": configuration["name"], "split": split,
                            "mean_jaccard": artifact["mean_jaccard"], "questions": artifact["question_count"],
                            "zero_score_count": artifact["zero_score_count"], "artifact_sha256": sha256(score_path)})
            identities[configuration["name"], split] = {
                "package_hash": (artifact.get("configuration") or {}).get("package_hash"),
                "configuration_id": artifact.get("configuration_id")}
            if split == "public":
                evidence_path = path(package["local_dir"]) / configuration["name"] / "evidence.json"
                evidence = read(evidence_path) if evidence_path.exists() else {}
                write(output / configuration["name"] / "public-errors.json", public_errors(artifact, evidence))
    names = [configuration["name"] for configuration in package["configurations"]]
    rounds = development_rounds(output, names)
    write(output / "summary.json", {"results": results, "development_rounds": rounds,
          "incomplete_history": incomplete_history(output),
          "label_provenance": "External corramr labels, unverified; local evaluation"})
    output.mkdir(parents=True, exist_ok=True)
    # Current results first, then archived Public rounds; replay filters on `current`.
    number = current_round_number(output)
    table = [{**result, "round": number, "current": True, **identities[result["configuration"], result["split"]]}
             for result in results]
    table += [row for row in rounds if not row["current"]]
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["configuration", "split", "mean_jaccard", "questions", "zero_score_count",
                                                    "artifact_sha256", "round", "current", "package_hash", "configuration_id"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{"split": "public", **row} for row in table])
    markdown = "| Configuration | Split | Mean Jaccard | Questions | Zero scores |\n| --- | --- | ---: | ---: | ---: |\n"
    markdown += "".join(f"| {r['configuration']} | {r['split']} | {r['mean_jaccard']:.6f} | {r['questions']} | {r['zero_score_count']} |\n" for r in results)
    (output / "summary.md").write_text("External corramr labels, unverified; local evaluation.\n\n" + markdown + rounds_markdown(rounds, incomplete_history(output)))
    pipeline = read(package["pipeline_config"])
    cost = cost_report(package, pipeline)
    write(output / "cost-latency.json", cost)
    if (output / "frozen.json").exists():
        metrics = question_metrics_report(package, cost, read(output / "frozen.json"))
        write(output / "question-metrics.json", metrics)
        with (output / "question-metrics.csv").open("w", newline="") as stream:
            rows = question_metrics_csv_rows(metrics["rows"])
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
    if path(pipeline["extraction"]).exists() and path(package["manual_gold"]).exists():
        quality = extraction_quality(read(package["manual_gold"]), read(pipeline["extraction"]))
        quality.update({"gold_sha256": sha256(path(package["manual_gold"])),
                        "extraction_sha256": sha256(path(pipeline["extraction"]))})
        write(output / "extraction-quality.json", quality)
    return 0


if __name__ == "__main__":
    sys.exit(main())
