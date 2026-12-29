"""Offline notebook structure, synthetic detection tests, and real tree scan.

Never import or execute notebooks, provider SDKs, pickles or binary indexes.
"""

import argparse
import ast
import json
import subprocess
import sys

from scan_secrets import ROOT, ScannerVersionError, scanner

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10; pinned in the dev dependency group.
    import tomli as tomllib

NOTEBOOKS = ("hackapizza2025.ipynb", "RAG.ipynb", "RAG_RRFRAG.ipynb",
             "agentic.ipynb", "trial.ipynb")
ENV_NAMES = {"IBM_CLOUD_API_KEY", "IBM_WATSONX_PROJECT_ID", "OPENAI_API_KEY",
             "HF_TOKEN", "GOOGLE_API_KEY", "LLAMA_CLOUD_API_KEY"}


def required_env(node):
    return (isinstance(node, ast.Subscript)
            and ast.unparse(node.value) == "os.environ"
            and isinstance(node.slice, ast.Constant)
            and node.slice.value in ENV_NAMES)


def check_notebooks():
    seen = set()
    cells = retained = 0
    for name in NOTEBOOKS:
        book = json.loads((ROOT / "notebooks/hackathon" / name).read_text())
        assert book["nbformat"] == 4 and isinstance(book["cells"], list)
        notebook_env = set()
        for cell in book["cells"]:
            cells += 1
            retained += bool(cell.get("outputs"))
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            try:
                tree = ast.parse(source)
            except SyntaxError:
                # Existing install-only IPython cell; never execute it.
                assert all(not line.strip() or line.lstrip().startswith(("%pip ", "!pip ", "#"))
                           for line in source.splitlines())
                continue
            for node in ast.walk(tree):
                if required_env(node):
                    notebook_env.add(node.slice.value)
                if isinstance(node, ast.keyword) and node.arg in ("api_key", "apikey", "project_id"):
                    value = node.value
                    assert required_env(value) or isinstance(value, (ast.Subscript, ast.Attribute, ast.Name))
                    if node.arg == "project_id":
                        assert required_env(value) and value.slice.value == "IBM_WATSONX_PROJECT_ID"
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Subscript) and ast.unparse(target.value) == "os.environ":
                            assert required_env(target) and required_env(node.value)
                            assert target.slice.value == node.value.slice.value
                        if isinstance(target, ast.Name) and target.id == "access_token":
                            assert required_env(node.value) and node.value.slice.value == "HF_TOKEN"
                if isinstance(node, ast.Call) and ast.unparse(node.func) in ("os.getenv", "os.environ.get"):
                    assert not node.args or not isinstance(node.args[0], ast.Constant) or node.args[0].value not in ENV_NAMES
        assert {"IBM_CLOUD_API_KEY", "IBM_WATSONX_PROJECT_ID"} <= notebook_env
        seen.update(notebook_env)
    assert ENV_NAMES == seen
    print(json.dumps({"notebooks_parsed": len(NOTEBOOKS), "cells": cells,
                      "retained_output_cells": retained, "required_env_names": sorted(seen)}))


def check_config():
    # Parse the complete TOML document before validating semantics. Text matching
    # misses equivalent inline, dotted and escaped-key representations.
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            assert key not in result
            result[key] = value
        return result

    policy = json.loads((ROOT / "config/security-policy.json").read_text(),
                        object_pairs_hook=unique_object)
    assert set(policy) == {"schema_version", "generic_key_allowlists", "custom_rules"}
    assert type(policy["schema_version"]) is int and policy["schema_version"] == 1
    approved = policy["generic_key_allowlists"]
    assert isinstance(approved, list) and approved
    approved_paths = set()
    for entry in approved:
        assert isinstance(entry, dict) and set(entry) == {"paths", "regexes"}
        for values in entry.values():
            assert isinstance(values, list) and values
            assert all(isinstance(value, str) and value for value in values)
            assert len(values) == len(set(values))
        assert len(entry["regexes"]) == 1
        assert not approved_paths.intersection(entry["paths"])
        approved_paths.update(entry["paths"])

    custom = policy["custom_rules"]
    assert isinstance(custom, list) and custom
    identifiers = {"generic-api-key"}
    for rule in custom:
        assert isinstance(rule, dict)
        assert set(rule) == {"id", "description", "regex", "secretGroup", "keywords"}
        assert all(isinstance(rule[key], str) and rule[key]
                   for key in ("id", "description", "regex"))
        assert rule["id"] not in identifiers
        identifiers.add(rule["id"])
        assert type(rule["secretGroup"]) is int and rule["secretGroup"] > 0
        assert isinstance(rule["keywords"], list) and rule["keywords"]
        assert all(isinstance(word, str) and word for word in rule["keywords"])
        assert len(rule["keywords"]) == len(set(rule["keywords"]))

    try:
        config = tomllib.loads((ROOT / ".gitleaks.toml").read_text())
    except tomllib.TOMLDecodeError:
        raise AssertionError("Invalid scanner configuration") from None
    assert set(config) == {"title", "extend", "rules"}
    assert isinstance(config["title"], str) and config["title"]
    assert isinstance(config["extend"], dict) and set(config["extend"]) == {"useDefault"}
    assert config["extend"]["useDefault"] is True
    rules = config["rules"]
    assert isinstance(rules, list) and len(rules) == 1 + len(custom)
    generic = rules[0]
    assert isinstance(generic, dict) and set(generic) == {"id", "allowlists"}
    assert generic["id"] == "generic-api-key"
    assert isinstance(generic["allowlists"], list)
    # Exact decoded definitions also reject all additional nested custom-rule
    # properties, including allowlists. JSON equality preserves scalar types.
    assert json.dumps(rules[1:], sort_keys=True) == json.dumps(custom, sort_keys=True)
    actual = []
    for block in generic["allowlists"]:
        assert isinstance(block, dict)
        assert set(block) == {"description", "condition", "regexTarget", "paths", "regexes"}
        assert isinstance(block["description"], str) and block["description"]
        assert block["condition"] == "AND" and block["regexTarget"] == "match"
        actual.append({"paths": block["paths"], "regexes": block["regexes"]})
    assert actual == approved
    examples = (ROOT / ".env.example").read_text().splitlines()
    assert {line.split("=", 1)[0] for line in examples if line and not line.startswith("#")} == ENV_NAMES
    assert all(line.endswith("=") for line in examples if line and not line.startswith("#"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    try:
        scanner()  # Fail once here rather than in every scanning test.
        check_notebooks()
        check_config()
        tests = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover",
                                "-s", "tests/security"], cwd=ROOT)
        if tests.returncode:
            return tests.returncode
        command = [sys.executable, "-B", str(ROOT / "scripts/scan_secrets.py")]
        tree = subprocess.run(command, cwd=ROOT).returncode
        if tree:
            return tree
        return subprocess.run(command + ["--staged"], cwd=ROOT).returncode if args.staged else 0
    except ScannerVersionError as error:
        print(error, file=sys.stderr)
        return 2
    except Exception:
        print("Security structural check failed; raw diagnostics suppressed", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
