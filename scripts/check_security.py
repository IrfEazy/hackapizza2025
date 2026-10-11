"""Offline notebook structure, synthetic detection tests, and real tree scan.

Never import or execute notebooks, provider SDKs, pickles or binary indexes.
"""

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

from scan_secrets import ROOT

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
        book = json.loads((ROOT / name).read_text())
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
    # Gitleaks itself parses TOML in the actual scan below. These independent
    # policy checks work on the repository's Python 3.10 without dependencies.
    config = (ROOT / ".gitleaks.toml").read_text()
    tables = re.findall(r"^\s*(\[.*\])\s*$", config, re.MULTILINE)
    assert tables == ["[extend]", "[[rules]]", "[[rules]]"]
    extension = config.split("[extend]", 1)[1].split("[[rules]]", 1)[0].strip()
    assert extension == "useDefault = true"
    assert not re.search(r"allowlist|disabledRules|stopwords|regexTarget", config, re.IGNORECASE)
    examples = (ROOT / ".env.example").read_text().splitlines()
    assert {line.split("=", 1)[0] for line in examples if line and not line.startswith("#")} == ENV_NAMES
    assert all(line.endswith("=") for line in examples if line and not line.startswith("#"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    try:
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
    except Exception:
        print("Security structural check failed; raw diagnostics suppressed", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
