"""CLI defaults to local/offline work; paid calls require explicit downstream opt-in."""

import argparse
import json
from pathlib import Path
import urllib.request

from hackapizza.budget import BudgetError
from hackapizza.entities import load_mapping
from hackapizza.eval.scorer import GT_URL, evaluate, freeze, split_manifest
from hackapizza.ingest.sources import run_ingest
from hackapizza.ingest.sources import sha256
from hackapizza.llm import ProviderError


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="hackapizza")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Parse local PDF/HTML/DOCX sources")
    ingest.add_argument("--data", type=Path, default=Path("data"))
    ingest.add_argument("--out", type=Path, default=Path(".local/ingested.json"))
    fetch = sub.add_parser("fetch-gt", help="Download attributed external labels into ignored local storage")
    fetch.add_argument("--out", type=Path, default=Path(".local/ground_truth_mapped.csv"))
    fetch.add_argument("--mapping", type=Path, default=Path("data/Misc/dish_mapping.json"))
    freezing = sub.add_parser("freeze", help="Preregister an immutable configuration before Private")
    freezing.add_argument("--config", type=Path, required=True)
    freezing.add_argument("--registry", type=Path, default=Path(".local/evaluation.sqlite"))
    scoring = sub.add_parser("eval", help="Strict local Jaccard scorer; Private requires prior freeze")
    scoring.add_argument("--submission", type=Path, default=Path("submission.csv"))
    scoring.add_argument("--gt", type=Path)
    scoring.add_argument("--split", choices=["public", "private"])
    scoring.add_argument("--config", type=Path)
    scoring.add_argument("--out", type=Path)
    scoring.add_argument("--artifact-replay", type=Path, help="Verify sealed result artifact directory without labels, cache, key or network")
    scoring.add_argument("--package", type=Path, default=Path("config/runs/package.json"))
    scoring.add_argument("--require-predictions", action="store_true")
    scoring.add_argument("--mapping", type=Path, default=Path("data/Misc/dish_mapping.json"))
    scoring.add_argument("--taxonomy", type=Path, default=Path("artifacts/audit/question-labels.csv"))
    scoring.add_argument("--registry", type=Path, default=Path(".local/evaluation.sqlite"))
    scoring.add_argument("--replay", action="store_true")
    for command in ("extract", "answer"):
        child = sub.add_parser(command, help="Cached structured extraction" if command == "extract" else "Answer questions")
        child.add_argument("--config", type=Path, required=True)
        child.add_argument("--out", type=Path, required=True)
        child.add_argument("--online", action="store_true", help="Explicitly permit budget-guarded paid calls")
        if command == "extract":
            child.add_argument("--ingested", type=Path, default=Path(".local/ingested.json"))
        else:
            child.add_argument("--questions", type=Path, default=Path("data/domande.csv"))
            child.add_argument("--variant", choices=["vector", "hybrid", "structured", "structured_fallback"],
                               default="structured")
            child.add_argument("--accept-failed", action="append", default=[], metavar="SOURCE",
                               help="Answer although this document failed extraction (repeatable)")
    retry = sub.add_parser("retry", help="Authorize one new paid attempt for an unresolved request")
    retry.add_argument("request_id")
    args = parser.parse_args(argv)
    try:
        if args.command == "ingest":
            manifest = run_ingest(args.data, args.out)
            print(json.dumps({"documents": len(manifest["documents"]), "failures": len(manifest["failures"])}))
        elif args.command == "fetch-gt":
            # Guard against accidentally vendoring external labels through this helper.
            import subprocess
            check = subprocess.run(["git", "check-ignore", "--quiet", str(args.out)], check=False)
            if check.returncode:
                raise ValueError("Ground-truth download destination must be git-ignored")
            if args.out.exists():
                raise ValueError("Refusing to replace existing ground truth")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(GT_URL, timeout=30) as response:
                content = response.read(2_000_001)
            if len(content) > 2_000_000:
                raise ValueError("Ground-truth file exceeds expected bound")
            args.out.write_bytes(content)
            mask = split_manifest(args.out)
            mapping_url = "https://raw.githubusercontent.com/corramr/hackapizza/main/data/Misc/dish_mapping.json"
            with urllib.request.urlopen(mapping_url, timeout=30) as response:
                mapping_content = response.read(2_000_001)
            if len(mapping_content) > 2_000_000:
                raise ValueError("External mapping exceeds expected bound")
            external_path = args.out.parent / "external-dish-mapping.json"
            external_path.write_bytes(mapping_content)
            if load_mapping(args.mapping) != load_mapping(external_path):
                raise ValueError("External/local dish ID mappings disagree after reviewed normalization")
            provenance = {"ground_truth_url": GT_URL, "ground_truth_sha256": sha256(args.out),
                          "external_mapping_url": mapping_url, "external_mapping_sha256": sha256(external_path),
                          "local_mapping_sha256": sha256(args.mapping), "normalized_mapping_equal": True,
                          "normalization": "Unicode NFC, whitespace/case, U+2019 to ASCII apostrophe (ID 93)",
                          "limitation": "No verified answer provenance or redistribution licence"}
            args.out.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
            print(json.dumps({"rows": len(mask), "public": sum(v == "public" for v in mask.values()),
                              "private": sum(v == "private" for v in mask.values()), "source": GT_URL}))
        elif args.command == "freeze":
            print(freeze(json.loads(args.config.read_text()), args.registry))
        elif args.command == "eval":
            if args.artifact_replay:
                from hackapizza.eval.replay import replay
                print(json.dumps(replay(args.package, artifact_dir=args.artifact_replay,
                                        require_predictions=args.require_predictions), indent=2))
                return 0
            if not all((args.gt, args.split, args.config, args.out)):
                raise ValueError("Scoring requires --gt, --split, --config and --out; artifact replay requires --artifact-replay")
            artifact = evaluate(args.submission, args.gt, args.split, json.loads(args.config.read_text()),
                                args.out, args.registry, args.taxonomy,
                                set(load_mapping(args.mapping).values()), args.replay,
                                expected_row_ids=set(range(1, 101)))
            print(json.dumps({"configuration_id": artifact["configuration_id"], "split": args.split,
                              "mean_jaccard": artifact["mean_jaccard"], "questions": artifact["question_count"]}))
        elif args.command == "retry":
            from hackapizza.qa.pipeline import gateway_from
            gateway = gateway_from({})
            if not gateway.ledger_path.exists():
                raise ValueError("No spend ledger; nothing to retry")
            gateway.ledger().retry(args.request_id)
            print(json.dumps({"retired": args.request_id}))
        else:
            try:
                from hackapizza.qa.pipeline import run_answer, run_extract
            except ImportError as error:
                raise ValueError("QA implementation is not installed yet; see docs/progress.md") from error
            result = (run_extract if args.command == "extract" else run_answer)(args)
            if args.command == "extract":
                print(json.dumps(result, ensure_ascii=False))
                return 1 if result["failed_documents"] else 0
    except (ValueError, OSError, KeyError, BudgetError, ProviderError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")
    return 0
