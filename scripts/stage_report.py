"""Score an extraction (the JSON written by `hackapizza extract`) against hand-checked gold facts.

Gold JSON format:
{"dishes": [{"dish_id": 1, "source": "Menu/x.pdf",
             "ingredients": [{"name": "...", "quote": "..."}],
             "techniques":  [{"name": "...", "quote": "..."}]}],
 "menus":  [{"source": "Menu/x.pdf",
             "licences": [{"name": "...", "grade": 1, "quote": "..."}]}]}

Every quote must occur in the ingested text of its source. Only the gold dishes and menus are scored,
dishes matched by dish_id and menus by source. Names are compared normalised; a licence also needs the
same grade; licence names must be the long names used by the extraction. Text comparison ignores case and whitespace, including line wraps.
"""
import argparse
import json
from pathlib import Path

from hackapizza.entities import normalize_name

FIELDS = ("ingredients", "techniques", "licences")


def check_quotes(gold, manifest):
    texts = {doc["source"]: normalize_name("\n".join(page["text"] for page in doc["pages"]))
             for doc in manifest["documents"]}
    bad = []
    for entry in [*gold["dishes"], *gold["menus"]]:
        for field in FIELDS:
            for fact in entry.get(field, []):
                quote = normalize_name(fact["quote"])
                if not quote or quote not in texts.get(entry["source"], ""):
                    bad.append(f"{entry['source']}: {field} {fact['name']!r}: {fact['quote']!r}")
    if bad:
        raise ValueError("Gold quotes not found in the ingested source text:\n" + "\n".join(bad))


def facts(entry, field):
    return {(normalize_name(fact["name"]), fact["grade"]) if field == "licences" else normalize_name(fact["name"])
            for fact in entry.get(field, [])}


def score(gold, extraction):
    menus = {record["source"]: record["value"] for record in extraction["menus"]}
    dishes = {dish["dish_id"]: dish for menu in menus.values() for dish in menu["dishes"]}
    counts = {field: {"tp": 0, "fp": 0, "fn": 0} for field in FIELDS}
    details, missing = [], []

    def compare(label, expected, found, field):
        wanted, got = facts(expected, field), facts(found, field)
        counts[field]["tp"] += len(wanted & got)
        counts[field]["fp"] += len(got - wanted)
        counts[field]["fn"] += len(wanted - got)
        if wanted != got:
            details.append({"item": label, "field": field, "false_positives": sorted(got - wanted),
                            "false_negatives": sorted(wanted - got)})

    for dish in gold["dishes"]:
        label = f"dish {dish['dish_id']} ({dish['source']})"
        if dish["dish_id"] not in dishes:
            missing.append(label)
        for field in ("ingredients", "techniques"):
            compare(label, dish, dishes.get(dish["dish_id"], {}), field)
    for menu in gold["menus"]:
        if menu["source"] not in menus:
            missing.append(menu["source"])
        compare(menu["source"], menu, menus.get(menu["source"], {}), "licences")
    for values in counts.values():
        predicted, expected = values["tp"] + values["fp"], values["tp"] + values["fn"]
        values["precision"] = values["tp"] / predicted if predicted else None
        values["recall"] = values["tp"] / expected if expected else None
    return counts, details, missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--ingested", type=Path, default=Path(".cache/hackapizza/ingested.json"))
    parser.add_argument("--details", action="store_true", help="List the differing names per dish and menu")
    args = parser.parse_args(argv)
    try:
        gold, extraction, manifest = (json.loads(path.read_text(encoding="utf-8"))
                                      for path in (args.gold, args.extraction, args.ingested))
        if len({dish["dish_id"] for dish in gold["dishes"]}) != len(gold["dishes"]) or \
                len({menu["source"] for menu in gold["menus"]}) != len(gold["menus"]):
            raise ValueError("Duplicate gold dish_id or menu source")
        check_quotes(gold, manifest)
        counts, details, missing = score(gold, extraction)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")
    print(f"Scored {len(gold['dishes'])} gold dishes and {len(gold['menus'])} gold menus; "
          f"{len(missing)} missing from the extraction")
    print(f"{'field':<12}{'tp':>6}{'fp':>6}{'fn':>6}{'precision':>11}{'recall':>8}")

    def ratio(value):
        return "n/a" if value is None else f"{value:.3f}"

    for field, values in counts.items():
        print(f"{field:<12}{values['tp']:>6}{values['fp']:>6}{values['fn']:>6}"
              f"{ratio(values['precision']):>11}{ratio(values['recall']):>8}")
    if args.details:
        for name in missing:
            print(f"missing: {name}")
        for item in details:
            print(json.dumps(item, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
