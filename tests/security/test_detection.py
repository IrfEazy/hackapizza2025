"""Only generated synthetic credentials; never repository/history secrets."""

import hashlib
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
from check_security import check_config


class DetectionTests(unittest.TestCase):
    def generated_paths(self):
        identifier = hashlib.sha256(b"synthetic cache identifier").hexdigest()
        return (
            f".cache/hackapizza/llm/{identifier}.json",
            ".cache/hackapizza/pilot/measurement.json",
            ".cache/hackapizza/pilot/extraction.json",
            "artifacts/experiments/pilot.json",
            "artifacts/experiments/pilot-initial-failure.json",
            "artifacts/experiments/cost-latency.json",
        )

    def scan_fixture(self, name, document):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(document, separators=(",", ":")))
            return scan(scratch)

    def test_only_known_generated_sha256_fields_are_allowed(self):
        identifier = hashlib.sha256(b"synthetic response content").hexdigest()
        for name in self.generated_paths():
            document = {"metadata": {"cache_key": identifier}}
            if "/llm/" in name:
                document["key"] = identifier
            with self.subTest(path=name):
                self.assertEqual(self.scan_fixture(name, document), [])

    def test_credentials_beside_generated_hashes_are_detected(self):
        identifier = hashlib.sha256(b"synthetic credential fixture").hexdigest()
        for name in self.generated_paths():
            for field in ("api_key", "apikey", "secret", "OPENAI_API_KEY"):
                # Keep both on the same line: a line-target allowlist would hide
                # this credential merely because the checksum is also present.
                document = {"metadata": {"cache_key": identifier}, field: identifier}
                with self.subTest(path=name, field=field):
                    self.assertIn("generic-api-key", {f["rule"] for f in self.scan_fixture(name, document)})

    def test_hash_shaped_keys_in_other_contexts_are_detected(self):
        identifier = hashlib.sha256(b"synthetic outside context").hexdigest()
        cases = [
            ("ordinary.json", {"key": identifier}),
            ("ordinary.json", {"cache_key": identifier}),
            (".cache/hackapizza/other.json", {"cache_key": identifier}),
            (".cache/hackapizza/llm/not-a-hash.json", {"key": identifier}),
            (".cache/hackapizza/pilot/other.json", {"cache_key": identifier}),
            ("artifacts/experiments/other.json", {"cache_key": identifier}),
            ("artifacts/experiments/pilot.json.backup", {"cache_key": identifier}),
            ("artifacts/experiments/pilot.json", {"key": identifier}),
            ("artifacts/experiments/pilot-initial-failure.json", {"key": identifier}),
            ("artifacts/experiments/cost-latency.json", {"key": identifier}),
            ("artifacts/experiments/cost-latency.json.backup", {"cache_key": identifier}),
            ("q" * 64 + ".json", {"cache_key": identifier, "api_key": identifier}),
        ]
        for name, document in cases:
            with self.subTest(path=name, fields=list(document)):
                self.assertIn("generic-api-key", {f["rule"] for f in self.scan_fixture(name, document)})

    def test_generated_field_allowlist_is_exact(self):
        identifier = hashlib.sha256(b"synthetic exact context").hexdigest()
        name = self.generated_paths()[0]
        cases = [
            {"cache_key": identifier[:-1]},
            {"cache_key": identifier + "a"},
            {"cache_key": identifier.upper()},
            {"secret_cache_key": identifier},
            {"cache_key_suffix": identifier},
        ]
        for document in cases:
            with self.subTest(fields=list(document), length=len(next(iter(document.values())))):
                self.assertIn("generic-api-key", {f["rule"] for f in self.scan_fixture(name, document)})

    def test_provider_rules_still_detect_generated_paths_and_fields(self):
        rng = random.Random(4921)
        def value(length):
            return "".join(rng.choices(string.ascii_letters + string.digits, k=length))
        credentials = {
            "openai-api-key": "sk-" + value(20) + "T3BlbkFJ" + value(20),
            "huggingface-access-token": "hf_" + "".join(rng.choices(string.ascii_letters, k=34)),
            "gcp-api-key": "AIza" + value(35),
        }
        for name in self.generated_paths():
            # Even the permitted metadata field cannot hide a provider token.
            document = {"metadata": [{"cache_key": text} for text in credentials.values()],
                        "apikey": value(44),
                        "project_id": "-".join(("12345678", "90ab", "4cde", "8fab", "123456789abc"))}
            with self.subTest(path=name):
                rules = {f["rule"] for f in self.scan_fixture(name, document)}
                self.assertTrue(set(credentials) | {"ibm-api-key-literal", "watsonx-project-literal"} <= rules)

    def test_staged_generated_hash_context_preserves_credential_detection(self):
        identifier = hashlib.sha256(b"synthetic staged cache").hexdigest()
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            def git(*args):
                return subprocess.run(["git", *args], cwd=root, capture_output=True,
                                      check=True, timeout=30)
            git("init", "--quiet")
            path = root / self.generated_paths()[0]
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"key": identifier, "metadata": {"cache_key": identifier}}))
            git("add", "--", str(path.relative_to(root)))
            with patch("scan_secrets.ROOT", root):
                self.assertEqual(scan_staged(), [])
            path.write_text(json.dumps({"key": identifier, "api_key": identifier}))
            git("add", "--", str(path.relative_to(root)))
            path.write_text("sanitized working copy")
            with patch("scan_secrets.ROOT", root):
                self.assertIn("generic-api-key", {f["rule"] for f in scan_staged()})

    def test_config_guard_rejects_broader_exceptions(self):
        root = Path(__file__).resolve().parents[2]
        config = (root / ".gitleaks.toml").read_text()
        mutations = (
            config.replace('condition = "AND"', 'condition = "OR"', 1),
            config.replace('regexTarget = "match"', 'regexTarget = "line"', 1),
            config.replace('regexTarget = "match"', 'regexTarget = "secret"', 1),
            config.replace('[0-9a-f]{64}\\.json$', '.*', 1),
            config.replace('id = "generic-api-key"', 'id = "generic-api-key"\nregex = ".*"', 1),
            config + '\n[allowlist]\npaths = ["artifacts"]\n',
            config.replace('useDefault = true', 'useDefault = false', 1),
            config.replace(r'(?:^|/)\.cache/hackapizza/llm/[0-9a-f]{64}\.json$',
                           r'(?:^|/)[^/]{64}\.json$', 1),
            config.replace(r'(?:^|/)artifacts/experiments/pilot\.json$',
                           r'(?:^|/)unapproved\.json$', 1),
            config.replace('^cache_key"', '^(?:key|cache_key)"', 1),
            config.replace('paths = [', "paths = [\n    '''(?:^|/)unapproved\\.json$''',", 1),
            config.replace('[0-9a-f]{64}', '[0-9a-f]{63,65}'),
            config.replace('[0-9a-f]{64}', '[0-9A-Fa-f]{64}'),
            config.replace('regexes = [', 'extra = true\nregexes = [', 1),
        )
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch)
            (target / ".env.example").write_text((root / ".env.example").read_text())
            (target / "config").mkdir()
            (target / "config/security-policy.json").write_text(
                (root / "config/security-policy.json").read_text())
            with patch("check_security.ROOT", target):
                (target / ".gitleaks.toml").write_text(config)
                check_config()
            for index, mutation in enumerate(mutations):
                with self.subTest(mutation=index), patch("check_security.ROOT", target):
                    (target / ".gitleaks.toml").write_text(mutation)
                    with self.assertRaises(AssertionError):
                        check_config()

    def test_config_guard_rejects_duplicate_paths_and_malformed_policy(self):
        root = Path(__file__).resolve().parents[2]
        policy_text = (root / "config/security-policy.json").read_text()
        policy = json.loads(policy_text)
        duplicate = json.loads(policy_text)
        duplicate["generic_key_allowlists"][0]["paths"] *= 2
        cross_pair = json.loads(policy_text)
        cross_pair["generic_key_allowlists"][1]["paths"].append(
            cross_pair["generic_key_allowlists"][0]["paths"][0])
        mutations = [
            policy_text.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'),
            json.dumps({**policy, "schema_version": True}),
            json.dumps({**policy, "unexpected": []}),
            json.dumps(duplicate), json.dumps(cross_pair),
            json.dumps({**policy, "generic_key_allowlists": []}),
        ]
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch)
            (target / "config").mkdir()
            (target / ".gitleaks.toml").write_text((root / ".gitleaks.toml").read_text())
            (target / ".env.example").write_text((root / ".env.example").read_text())
            for index, mutation in enumerate(mutations):
                with self.subTest(mutation=index), patch("check_security.ROOT", target):
                    (target / "config/security-policy.json").write_text(mutation)
                    with self.assertRaises(AssertionError):
                        check_config()

    def test_unapproved_bounded_filename_exception_is_rejected(self):
        root = Path(__file__).resolve().parents[2]
        config = (root / ".gitleaks.toml").read_text()
        identifier = hashlib.sha256(b"synthetic wildcard regression").hexdigest()
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch)
            candidate = target / "candidate"
            candidate.mkdir()
            (candidate / ("q" * 64 + ".json")).write_text(json.dumps({"cache_key": identifier}))
            self.assertIn("generic-api-key", {f["rule"] for f in scan(candidate)})
            (target / "config").mkdir()
            (target / "config/security-policy.json").write_text(
                (root / "config/security-policy.json").read_text())
            (target / ".env.example").write_text((root / ".env.example").read_text())
            mutant = target / ".gitleaks.toml"
            mutant.write_text(config.replace(
                r'(?:^|/)\.cache/hackapizza/llm/[0-9a-f]{64}\.json$',
                r'(?:^|/)[^/]{64}\.json$', 1))
            # Demonstrate native suppression, then prove the guard rejects it.
            self.assertEqual(scan(candidate, config=mutant), [])
            with patch("check_security.ROOT", target), self.assertRaises(AssertionError):
                check_config()


    def test_semantic_guard_rejects_undeclared_toml_structures(self):
        root = Path(__file__).resolve().parents[2]
        config = (root / ".gitleaks.toml").read_text()
        forbidden = [
            'allowlist = { paths = [".*"] }\n' + config,
            'allowlist.paths = [".*"]\n' + config,
            r'"\u0061llowlist" = { paths = [".*"] }' + '\n' + config,
            'allowlists = [{ paths = [".*"] }]\n' + config,
            'unknown = true\n' + config,
            config.replace('useDefault = true', 'useDefault = true\nunknown = true'),
            config.replace('useDefault = true', 'useDefault = 1'),
            config.replace('id = "generic-api-key"',
                           'id = "generic-api-key"\nallowlist = { paths = [".*"] }'),
            config.replace('id = "generic-api-key"',
                           'id = "generic-api-key"\nunknown = true'),
            config + '\nallowlist = { paths = [".*"] }\n',
            config + '\nallowlist.paths = [".*"]\n',
            config + '\n' + r'"\u0061llowlist" = { paths = [".*"] }' + '\n',
            config + '\n[[rules.allowlists]]\npaths = [".*"]\n',
            config + '\nunknown = true\n',
            config.replace('secretGroup = 1', 'secretGroup = true'),
            config.replace('id = "ibm-api-key-literal"', 'id = "generic-api-key"'),
            config.replace('title = ', 'title = "duplicate"\ntitle = ', 1),
            config.replace('paths = [', 'paths = [ ,', 1),
        ]
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch)
            (target / "config").mkdir()
            (target / "config/security-policy.json").write_text(
                (root / "config/security-policy.json").read_text())
            (target / ".env.example").write_text((root / ".env.example").read_text())
            # Equivalent valid TOML encodings must retain the same semantics.
            reformatted = config.replace('[extend]\nuseDefault = true',
                                         'extend = { useDefault = true }')
            reformatted = reformatted.replace('id = ', r'"\u0069d" = ')
            (target / ".gitleaks.toml").write_text(reformatted)
            with patch("check_security.ROOT", target):
                check_config()
            for index, mutation in enumerate(forbidden):
                with self.subTest(mutation=index), patch("check_security.ROOT", target):
                    (target / ".gitleaks.toml").write_text(mutation)
                    with self.assertRaises(AssertionError):
                        check_config()

    def test_native_global_allowlist_suppression_is_rejected(self):
        root = Path(__file__).resolve().parents[2]
        config = (root / ".gitleaks.toml").read_text()
        identifier = hashlib.sha256(b"synthetic global allowlist regression").hexdigest()
        prefixes = [
            'allowlist = { paths = [".*"] }\n',
            'allowlist.paths = [".*"]\n',
            r'"\u0061llowlist" = { paths = [".*"] }' + '\n',
        ]
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch)
            candidate = target / "candidate"
            candidate.mkdir()
            (candidate / "ordinary.json").write_text(json.dumps({"api_key": identifier}))
            self.assertIn("generic-api-key", {f["rule"] for f in scan(candidate)})
            (target / "config").mkdir()
            (target / "config/security-policy.json").write_text(
                (root / "config/security-policy.json").read_text())
            (target / ".env.example").write_text((root / ".env.example").read_text())
            mutant = target / ".gitleaks.toml"
            for index, prefix in enumerate(prefixes):
                with self.subTest(mutation=index):
                    mutant.write_text(prefix + config)
                    self.assertEqual(scan(candidate, config=mutant), [])
                    with patch("check_security.ROOT", target), self.assertRaises(AssertionError):
                        check_config()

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
