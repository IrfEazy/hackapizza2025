"""Build the source-quoted ontology of the reference documents: one reading and one coverage pass each,
then a targeted reading of passages that name a recorded concept and that no record cites.

Offline by default (cache replay only). Requires the ingested sources named by the run configuration.
--mapping is a reviewed JSON object {kind: {variant name: canonical name}}.
"""
import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from hackapizza.budget import BudgetError
from hackapizza.cache import CacheError
from hackapizza.llm import ProviderError
from hackapizza.ontology import extract, load_mapping, unused_mapping, usage_summary
from hackapizza.qa.pipeline import gateway_from, project_path

COUNTED = ("concepts", "grades", "memberships", "requirements", "defaults", "equivalences",
           "property_values", "limits", "exhaustive", "candidates", "conflicts", "unresolved")


def load_documents(config, names):
    manifest = json.loads(project_path(config.get("ingested", ".cache/hackapizza/ingested.json"))
                          .read_text(encoding="utf-8"))
    documents = {doc["source"]: doc for doc in manifest["documents"]}
    unknown = [name for name in names if name not in documents]
    if unknown:
        raise ValueError(f"Not ingested: {', '.join(unknown)}")
    return [(name, documents[name]["source_sha256"], "\n".join(p["text"] for p in documents[name]["pages"]))
            for name in names]


def main(argv=None, *, gateways=gateway_from):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", required=True, help="Ingested source names, in reading order")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--online", action="store_true", help="Explicitly permit budget-guarded paid calls")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        mapping = json.loads(args.mapping.read_text(encoding="utf-8")) if args.mapping else None
        load_mapping(mapping)  # fail before any paid call
        ontology, metadata = extract(load_documents(config, args.sources), gateways(config, args.online),
                                     config=config, mapping=mapping)
    except ValidationError:  # its message would echo the reply
        parser.exit(1, "ValidationError: reply or record does not match the schema\n")
    except (ValueError, OSError, KeyError, BudgetError, CacheError, ProviderError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")
    data = ontology.model_dump(mode="json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**{name: len(data[name]) for name in COUNTED}, "coverage": data["coverage"],
                      "limits_for_all_substances": sum(
                          limit["scope"]["applies_to"] == "all_substances" for limit in data["limits"]),
                      "unused_mapping": unused_mapping(ontology, mapping), **usage_summary(metadata)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
