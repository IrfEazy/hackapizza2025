"""Synthetic gold and extraction only."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("stage_report", Path(__file__).resolve().parents[1] / "scripts/stage_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def fact(name, quote="uses alfa", **extra):
    return {"name": name, "quote": quote, **extra}


GOLD = {"dishes": [{"dish_id": 1, "source": "Menu/a.pdf", "ingredients": [fact("Alfa"), fact("Beta")],
                    "techniques": [fact("Taglio")]},
                   {"dish_id": 2, "source": "Menu/a.pdf", "ingredients": [fact("Gamma")], "techniques": []}],
        "menus": [{"source": "Menu/a.pdf", "licences": [fact("P", grade=2), fact("T", grade=1)]}]}
EXTRACTION = {"menus": [{"source": "Menu/a.pdf", "value": {
    "licences": [{"name": "p", "grade": 2}, {"name": "T", "grade": 3}],
    "dishes": [{"dish_id": 1, "ingredients": [{"name": " alfa "}, {"name": "Delta"}], "techniques": []},
               {"dish_id": 9, "ingredients": [{"name": "Ignored"}], "techniques": []}]}}]}


def test_arithmetic_and_missing_dish():
    counts, details, missing = report.score(GOLD, EXTRACTION)
    assert counts["ingredients"] == {"tp": 1, "fp": 1, "fn": 2, "precision": 0.5, "recall": 1 / 3}
    assert counts["techniques"] == {"tp": 0, "fp": 0, "fn": 1, "precision": None, "recall": 0.0}
    assert counts["licences"] == {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5}
    assert missing == ["dish 2 (Menu/a.pdf)"] and details[0]["false_positives"] == ["delta"]


def test_quote_check_and_details(tmp_path, capsys):
    paths = {}
    for name, value in (("gold", GOLD), ("extraction", EXTRACTION),
                        ("ingested", {"documents": [{"source": "Menu/a.pdf", "pages": [{"text": "It uses\nalfa."}]}]})):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(value))
    argv = [part for name, path in paths.items() for part in (f"--{name}", str(path))]
    assert report.main([*argv, "--details"]) == 0
    assert "delta" in capsys.readouterr().out
    bad = json.loads(json.dumps(GOLD))
    bad["dishes"][0]["ingredients"][0]["quote"] = "invented words"
    paths["gold"].write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        report.main(argv)
    assert "invented words" in capsys.readouterr().err
    bad["dishes"][0]["ingredients"][0]["quote"] = " "
    paths["gold"].write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        report.main(argv)
