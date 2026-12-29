"""Scan current files or the full staged snapshot, never Git history.

Only rule IDs, line numbers and counts leave this process. Raw scanner output
is captured and discarded even when the scanner fails.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "8.24.2"
# A complete approved hash on its own line, as written in evidence JSON.
EVIDENCE_LINE = re.compile(
    rb'[ \t]*"(?:cache_key|Datapizza\.pdf|scan_secrets\.py)"[ \t]*:[ \t]*"[0-9a-f]{64}",?\r?\n?')


class ScannerVersionError(RuntimeError):
    """Safe to print: built only from constants and a validated version number."""


def scanner():
    executable = shutil.which("gitleaks")
    if not executable:
        raise ScannerVersionError(
            f"Gitleaks {VERSION} is required but missing; see docs/security.md")
    result = subprocess.run([executable, "version"], capture_output=True, timeout=30)
    found = result.stdout.decode(errors="replace").strip()
    if result.returncode or found != VERSION:
        # Never echo tool output unless it is a bare version number.
        if result.returncode or not re.fullmatch(r"v?[0-9]{1,4}(\.[0-9]{1,4}){2}", found):
            found = "an unrecognized version"
        raise ScannerVersionError(
            f"Gitleaks {VERSION} is required but found {found}; see docs/security.md")
    return executable


def drop_chunk_cuts(target, findings):
    """Drop evidence findings whose full source line is an approved hash.

    Gitleaks reads large files in chunks and can cut a hash in two; the file
    itself, not the reported match, proves that the value is complete.
    """
    root = Path(target)
    wanted = {}
    for f in findings:
        path = Path(f["File"])
        parts = path.relative_to(root).parts
        if (f["RuleID"] == "generic-api-key" and len(parts) == 5
                and parts[:3] == (".cache", "hackapizza", "experiments")
                and parts[4] == "evidence.json"
                and not any(root.joinpath(*parts[:i]).is_symlink() for i in range(1, 6))):
            wanted.setdefault(f["File"], set()).add(f["StartLine"])
    complete = set()
    for name, lines in wanted.items():
        last = max(lines)
        with open(name, "rb") as source:
            for number, line in enumerate(source, 1):
                if number in lines and EVIDENCE_LINE.fullmatch(line):
                    complete.add((name, number))
                if number >= last:
                    break
    return [f for f in findings if f["RuleID"] != "generic-api-key"
            or (f["File"], f["StartLine"]) not in complete]


def scan(target, config=ROOT / ".gitleaks.toml", include_file=False):
    executable = scanner()
    # No fingerprint ignore file or inline bypass comments. Scanner reports are
    # fully redacted before being written, and never printed in raw form.
    with tempfile.TemporaryDirectory(prefix="secret-scan-") as scratch:
        report = Path(scratch) / "redacted.json"
        env = {k: v for k, v in os.environ.items() if not k.startswith("GITLEAKS_")}
        result = subprocess.run([
            executable, "dir", str(target), "--config", str(config),
            "--redact=100", "--no-banner", "--no-color", "--log-level", "error",
            "--ignore-gitleaks-allow", "--gitleaks-ignore-path", scratch,
            "--max-decode-depth", "3", "--report-format", "json",
            "--report-path", str(report),
        ], capture_output=True, env=env, timeout=240)
        if result.stderr or result.stdout or not report.is_file():
            raise RuntimeError("Scanner did not produce a report")
        findings = json.loads(report.read_text())
        if not isinstance(findings, list) or result.returncode not in (0, 1):
            raise RuntimeError("Scanner failed; diagnostics suppressed")
        if bool(findings) != (result.returncode == 1):
            raise RuntimeError("Scanner result/report mismatch")
        # File names are only for tests; command-line output never prints findings.
        return [{"rule": f["RuleID"], "line": f["StartLine"],
                 **({"file": f["File"]} if include_file else {})}
                for f in drop_chunk_cuts(target, findings)]


def check_file_types(target):
    # Gitleaks skips .git internally; other local/ignored files are included.
    # Refuse links rather than silently omit an unscanned candidate.
    def walk_error(error):
        raise RuntimeError("Cannot inspect candidate directory; scan incomplete")
    for folder, dirs, files in os.walk(target, followlinks=False, onerror=walk_error):
        dirs[:] = [name for name in dirs if name != ".git"]
        for name in dirs + files:
            path = Path(folder) / name
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise RuntimeError("Unsupported candidate file type; scan incomplete")
            if path.is_file():
                # Verify readability without reading/deserializing the contents.
                with path.open("rb"):
                    pass


def scan_staged():
    with tempfile.TemporaryDirectory(prefix="secret-index-") as scratch:
        # Read exact index objects: checkout-index applies smudge filters and
        # could hide staged secrets. Never materialize links or conflict stages.
        entries = subprocess.run(["git", "ls-files", "--stage", "-z"], cwd=ROOT,
                                 capture_output=True, check=True, timeout=30).stdout
        if entries and not entries.endswith(b"\0"):
            raise RuntimeError("Malformed staged listing; scan incomplete")
        seen = set()
        for entry in entries.split(b"\0"):
            if not entry:
                continue
            metadata, raw_path = entry.split(b"\t", 1)
            mode, oid, stage = metadata.split(b" ")
            if mode not in (b"100644", b"100755") or stage != b"0":
                raise RuntimeError("Unsupported staged entry; scan incomplete")
            if not re.fullmatch(rb"(?:[0-9a-f]{40}|[0-9a-f]{64})", oid):
                raise RuntimeError("Malformed staged object; scan incomplete")
            # Reject portable path hazards before creating anything. The private
            # root contains only directories and regular files created here.
            name = os.fsdecode(raw_path)
            parts = name.split("/")
            if (any(part in ("", ".", "..") or part.casefold() == ".git" for part in parts)
                    or "\\" in name or ":" in name or name in seen):
                raise RuntimeError("Unsafe staged path; scan incomplete")
            seen.add(name)
            target = Path(scratch).joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            blob = subprocess.run(["git", "--no-replace-objects", "cat-file", "blob",
                                   oid.decode("ascii")], cwd=ROOT,
                                  capture_output=True, check=True, timeout=30).stdout
            with target.open("xb") as output:
                output.write(blob)
        check_file_types(scratch)
        return scan(scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    try:
        if args.staged:
            findings = scan_staged()
        else:
            check_file_types(ROOT)
            findings = scan(ROOT)
        print(json.dumps({"mode": "staged" if args.staged else "directory",
                          "finding_count": len(findings), "findings": findings}))
        return int(bool(findings))
    except Exception:
        # Exception text can contain provider data, file contents or tool output.
        print("Secret scan failed; raw diagnostics suppressed", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
