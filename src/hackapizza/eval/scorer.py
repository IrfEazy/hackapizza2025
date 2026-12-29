"""Strict set scorer and immutable held-out registry; labels never enter QA."""

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from hackapizza.ingest.sources import sha256

GT_URL = "https://raw.githubusercontent.com/corramr/hackapizza/main/solution/ground_truth_mapped.csv"
PROVENANCE = "External corramr/hackapizza labels; provenance and licence unverified; local development only"


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def parse_ids(value: str, allowed: set[int]) -> set[int]:
    # Competition submissions use comma-delimited IDs, optionally bracketed.
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1].strip()
    if not value:
        return set()
    parts = [p.strip() for p in value.split(",")]
    if any(not p.isascii() or not p.isdigit() for p in parts):
        raise ValueError("Answer must contain comma-delimited nonnegative integer IDs")
    result = {int(p) for p in parts}
    if not result <= allowed:
        raise ValueError("Unknown dish ID")
    return result


def read_submission(path: Path, allowed: set[int]) -> dict[int, set[int]]:
    result = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["row_id", "result"]:
            raise ValueError("Submission schema must be row_id,result")
        for row in reader:
            row_id = int(row["row_id"])
            if row_id < 1 or row_id in result or None in row:
                raise ValueError("Duplicate or invalid submission row")
            result[row_id] = parse_ids(row["result"], allowed)
    return result


def split_manifest(path: Path) -> dict[int, str]:
    result = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["row_id", "result", "Usage"]:
            raise ValueError("Ground-truth schema must be row_id,result,Usage")
        for row in reader:
            row_id, usage = int(row["row_id"]), row["Usage"]
            if row_id < 1 or row_id in result or usage not in {"Public", "Private"} or None in row:
                raise ValueError("Invalid split manifest")
            result[row_id] = usage.lower()
    return result


def read_labels(path: Path, split: str, allowed: set[int]) -> dict[int, set[int]]:
    result = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            # Never access result on non-requested rows. Raw file is local-only.
            if row["Usage"].lower() == split:
                result[int(row["row_id"])] = parse_ids(row["result"], allowed)
    return result


def jaccard(predicted: set[int], expected: set[int]) -> float:
    union = predicted | expected
    return len(predicted & expected) / len(union) if union else 1.0


def open_registry(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, config TEXT NOT NULL, "
                "state TEXT NOT NULL, prediction_hash TEXT, gt_hash TEXT, artifact TEXT)")
    if "artifact_hash" not in {row[1] for row in con.execute("PRAGMA table_info(runs)")}:
        con.execute("ALTER TABLE runs ADD COLUMN artifact_hash TEXT")
    con.commit()
    return con


def freeze(config: dict, registry: Path) -> str:
    identity = config_hash(config)
    with open_registry(registry) as con:
        con.execute("BEGIN IMMEDIATE")
        exists = con.execute("SELECT 1 FROM runs WHERE id=?", (identity,)).fetchone()
        private = con.execute("SELECT 1 FROM runs WHERE state IN ('private_started','complete','failed') LIMIT 1").fetchone()
        if private and not exists:
            raise ValueError("Cannot add configurations after Private evaluation has started")
        con.execute("INSERT OR IGNORE INTO runs (id,config,state) VALUES (?,?,?)",
                    (identity, json.dumps(config, sort_keys=True), "frozen"))
    return identity


def log_attempt(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"time": datetime.now(timezone.utc).isoformat(), **entry}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


def evaluate(submission: Path, gt: Path, split: str, config: dict, out: Path,
             registry: Path, taxonomy: Path | None = None, allowed: set[int] | None = None,
             replay: bool = False, attempt_log: Path | None = None,
             expected_row_ids: set[int] | None = None) -> dict:
    identity = config_hash(config)
    log = attempt_log or out.parent / "attempts.jsonl"
    event = {"configuration_id": identity, "configuration": config, "split": split,
             "action": "replay" if replay else "evaluate"}
    log_attempt(log, {**event, "status": "started"})
    private_started = False
    try:
        if split not in {"public", "private"}:
            raise ValueError("Unknown split")
        if allowed is None:
            raise ValueError("Explicit known dish-ID universe required")
        predictions = read_submission(submission, allowed)
        mask = split_manifest(gt)
        if expected_row_ids is not None and set(mask) != expected_row_ids:
            raise ValueError("Ground-truth rows do not match the known question manifest")
        if set(predictions) != set(mask):
            raise ValueError("Prediction row coverage must exactly match the split manifest")
        selected = {row for row, usage in mask.items() if usage == split}
        if not selected:
            raise ValueError("Requested split is empty")
        pred_hash, gt_hash = sha256(submission), sha256(gt)
        if split == "private":
            with open_registry(registry) as con:
                con.execute("BEGIN IMMEDIATE")
                record = con.execute("SELECT state,prediction_hash,gt_hash,artifact,artifact_hash FROM runs WHERE id=?",
                                     (identity,)).fetchone()
                if replay:
                    if not record or record[:3] != ("complete", pred_hash, gt_hash):
                        raise ValueError("Replay requires an identical completed Private evaluation")
                    if sha256(Path(record[3])) != record[4]:
                        raise ValueError("Cached evaluation artifact has changed")
                    artifact = json.loads(Path(record[3]).read_text())
                    if artifact["configuration_id"] != identity or artifact["prediction_sha256"] != pred_hash:
                        raise ValueError("Cached evaluation artifact mismatch")
                    log_attempt(log, {**event, "status": "replayed"})
                    return artifact
                if not record or record[0] != "frozen":
                    raise ValueError("Private evaluation requires a frozen, unused configuration")
                con.execute("UPDATE runs SET state='private_started',prediction_hash=?,gt_hash=? WHERE id=?",
                            (pred_hash, gt_hash, identity))
            private_started = True
        elif replay:
            raise ValueError("Public replay is ordinary deterministic rescoring; omit --replay")
        labels = read_labels(gt, split, allowed)
        category = {}
        if taxonomy:
            with taxonomy.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    category[int(row["row_id"])] = [key for key, value in row.items() if value == "1"
                                                    and key not in {"row_id", "prompt_sha256", "note"}]
            if not set(mask) <= set(category):
                raise ValueError("Taxonomy does not cover all questions")
        rows = [{"row_id": row, "jaccard": jaccard(predictions[row], labels[row]),
                 "predicted_count": len(predictions[row]), "expected_count": len(labels[row]),
                 "intersection_count": len(predictions[row] & labels[row]),
                 "union_count": len(predictions[row] | labels[row]),
                 "question_types": category.get(row, [])} for row in sorted(selected)]
        by_type = {}
        for typ in sorted({typ for row in rows for typ in row["question_types"]}):
            scores = [row["jaccard"] for row in rows if typ in row["question_types"]]
            by_type[typ] = {"rows": len(scores), "mean_jaccard": sum(scores) / len(scores)}
        artifact = {"format_version": 1, "configuration_id": identity, "configuration": config,
                    "split": split, "rows": rows, "question_count": len(rows),
                    "mean_jaccard": sum(row["jaccard"] for row in rows) / len(rows),
                    "zero_score_count": sum(row["jaccard"] == 0 for row in rows), "by_type": by_type,
                    "prediction_sha256": pred_hash, "ground_truth_sha256": gt_hash,
                    "ground_truth_source": GT_URL, "provenance_note": PROVENANCE,
                    "empty_set_convention": "both empty=1; one empty=0; duplicate IDs collapsed",
                    "cost_and_latency": config.get("cost_and_latency", {"historical_cost_usd": None,
                                                                         "historical_latency_seconds": None})}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with out.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["row_id", "jaccard", "predicted_count", "expected_count",
                             "intersection_count", "union_count", "question_types"])
            for row in rows:
                writer.writerow([row["row_id"], row["jaccard"], row["predicted_count"],
                                 row["expected_count"], row["intersection_count"], row["union_count"],
                                 ";".join(row["question_types"])])
        out.with_suffix(".md").write_text(
            f"# Evaluation: {config.get('name', identity)}\n\nSplit: {split}; questions: {len(rows)}; "
            f"mean Jaccard: {artifact['mean_jaccard']:.6f}.\n\n{PROVENANCE}.\n"
            f"\nConfiguration: `{identity}`. Historical API cost and latency are unknown unless recorded.\n",
            encoding="utf-8")
        if private_started:
            with open_registry(registry) as con:
                con.execute("UPDATE runs SET state='complete',artifact=?,artifact_hash=? WHERE id=?",
                            (str(out.resolve()), sha256(out), identity))
        log_attempt(log, {**event, "status": "complete", "artifact": str(out),
                          "prediction_sha256": pred_hash, "mean_jaccard": artifact["mean_jaccard"]})
        return artifact
    except Exception as error:
        if private_started:
            with open_registry(registry) as con:
                con.execute("UPDATE runs SET state='failed' WHERE id=?", (identity,))
        log_attempt(log, {**event, "status": "failed", "error_type": type(error).__name__})
        raise
