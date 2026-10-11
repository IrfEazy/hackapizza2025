"""Only generated synthetic credentials; never repository/history secrets."""

import json
from pathlib import Path
import random
import string
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from scan_secrets import scan, scanner, scan_staged, check_file_types


class DetectionTests(unittest.TestCase):
    def test_synthetic_provider_and_project_literals(self):
        rng = random.Random(4921)
        def value(length):
            return "".join(rng.choices(string.ascii_letters + string.digits, k=length))
        synthetic = {
            "openai": "sk-" + value(20) + "T3BlbkFJ" + value(20),
            "huggingface": "hf_" + "".join(rng.choices(string.ascii_letters, k=34)),
            "google": "AIza" + value(35),
        }
        expressions = '\n'.join(f'{name}_api_key = "{text}"' for name, text in synthetic.items())
        expressions += '\napi_key = "' + value(44) + '"'
        expressions += '\nproject_id = "' + "12345678-90ab-4cde-8fab-123456789abc" + '"'
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch)
            (target / "synthetic.py").write_text(expressions)
            rules = {finding["rule"] for finding in scan(target)}
            self.assertTrue({"openai-api-key", "huggingface-access-token", "gcp-api-key",
                             "ibm-api-key-literal", "watsonx-project-literal"} <= rules)
            (target / "synthetic.py").unlink()
            (target / "synthetic.ipynb").write_text(json.dumps({"source": expressions.splitlines(True)}))
            rules = {finding["rule"] for finding in scan(target)}
            self.assertTrue({"ibm-api-key-literal", "watsonx-project-literal"} <= rules)

    def test_missing_scanner_fails_closed(self):
        with patch("scan_secrets.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                scanner()

    def test_scanner_runtime_failure_fails_closed(self):
        with patch("scan_secrets.scanner", return_value="/no/such/scanner"):
            with tempfile.TemporaryDirectory() as scratch:
                with self.assertRaises(OSError):
                    scan(scratch)

    def test_links_are_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as scratch:
            (Path(scratch) / "link").symlink_to("/no/such/file")
            with self.assertRaises(RuntimeError):
                check_file_types(scratch)

    def test_staged_exact_blob_survives_smudge_filter(self):
        # All Git mutations are confined to a disposable synthetic repository.
        # Never read or stage the project's original index.
        rng = random.Random(411)
        synthetic = "sk-" + "".join(rng.choices(string.ascii_letters + string.digits, k=20))
        synthetic += "T3BlbkFJ" + "".join(rng.choices(string.ascii_letters + string.digits, k=20))
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            def git(*args):
                return subprocess.run(["git", *args], cwd=root, capture_output=True,
                                      check=True, timeout=30)
            git("init", "--quiet")
            git("config", "filter.conceal.smudge", "printf sanitized")
            git("config", "filter.conceal.clean", "cat")
            (root / ".gitattributes").write_text("synthetic.py filter=conceal\n")
            source = root / "synthetic.py"
            source.write_text('openai_api_key = "' + synthetic + '"')
            git("add", "--", ".gitattributes", "synthetic.py")
            # Demonstrate the vulnerable materialization conceals the fake key.
            source.write_text("working tree differs from staged content")
            git("checkout-index", "--force", "--", "synthetic.py")
            self.assertEqual(source.read_text(), "sanitized")
            self.assertEqual(scan(root), [])
            with patch("scan_secrets.ROOT", root):
                self.assertIn("openai-api-key", {f["rule"] for f in scan_staged()})

    def test_unsafe_staged_entries_fail_before_blob_read(self):
        from subprocess import CompletedProcess
        oid = b"1" * 40
        entries = [
            b"120000 " + oid + b" 0\tlink",
            b"160000 " + oid + b" 0\tmodule",
            b"100644 " + oid + b" 1\tconflict",
        ]
        for path in (b"../escape", b"/absolute", b"a/../../escape", b"a//b",
                     b"./file", b".git/config", b"a/.GIT/config", b"a\\b", b"C:/file"):
            entries.append(b"100644 " + oid + b" 0\t" + path)
        for entry in entries:
            with self.subTest(entry=entry), patch("scan_secrets.subprocess.run") as run:
                run.return_value = CompletedProcess([], 0, entry + b"\0", b"")
                with self.assertRaises(RuntimeError):
                    scan_staged()
                self.assertEqual(run.call_count, 1)

    def test_staged_blob_read_failure_fails_closed(self):
        from subprocess import CompletedProcess, CalledProcessError
        listing = b"100644 " + b"1" * 40 + b" 0\tsynthetic.py\0"
        with patch("scan_secrets.subprocess.run", side_effect=[
                CompletedProcess([], 0, listing, b""), CalledProcessError(1, ["git"]) ]):
            with self.assertRaises(CalledProcessError):
                scan_staged()


if __name__ == "__main__":
    unittest.main()
