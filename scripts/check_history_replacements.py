"""Validate a manually filled PRIVATE git-filter-repo replacement file.

This does not read Git history, rewrite files or print replacement values.
"""

from pathlib import Path
import stat
import sys


def validate(path):
    path = Path(path).resolve()
    root = Path(__file__).resolve().parents[1]
    if path == root or root in path.parents:
        raise ValueError("Replacement file must be outside the work tree")
    if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise ValueError("Replacement file must have owner-only permissions")
    lines = path.read_text().splitlines()
    rules = [line for line in lines if line and not line.startswith("#")]
    if not rules:
        raise ValueError("Replacement file has no rules")
    for line in rules:
        if any(marker in line for marker in ("<", ">", "PASTE_", "PLACEHOLDER")):
            # Permit filter-repo's delimiter, but never unfilled angle brackets.
            if any(marker in line.replace("==>", "") for marker in ("<", ">", "PASTE_", "PLACEHOLDER")):
                raise ValueError("Unfilled replacement placeholders")
        if not line.startswith("literal:") or line.count("==>") != 1:
            raise ValueError("Only explicit literal replacement rules are accepted")
        old, new = line[len("literal:"):].split("==>")
        if not old or not new.startswith("REMOVED_") or len(new) <= len("REMOVED_"):
            raise ValueError("Each literal needs a value and a nonsecret REMOVED_ marker")
    print("Private replacement file structure validated; values suppressed")


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise ValueError("Expected one private replacement-file path")
        validate(sys.argv[1])
    except Exception:
        print("Replacement validation failed; check path, permissions and placeholders", file=sys.stderr)
        sys.exit(2)
