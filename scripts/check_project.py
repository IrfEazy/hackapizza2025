"""Offline package checks. Security scans run separately with pinned Gitleaks."""
import subprocess
import sys

for command in ([sys.executable, "-B", "-m", "pytest", "-q", "--ignore=tests/security", "-p", "no:cacheprovider"],
                [sys.executable, "-B", "scripts/audit.py", "--check"],
                [sys.executable, "-B", "-m", "ruff", "check", "--no-cache", "src", "tests", "scripts"]):
    result = subprocess.run(command)
    if result.returncode:
        raise SystemExit(result.returncode)
