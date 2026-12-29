"""Only generated synthetic credentials; never repository/history secrets."""

import hashlib
import io
import json
import os
from pathlib import Path
import random
import string
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from scan_secrets import scan, scanner, scan_staged, check_file_types
import check_security
from check_security import check_config


class DetectionTests(unittest.TestCase):
    def cache_identifier_paths(self):
        identifier = hashlib.sha256(b"synthetic cache identifier").hexdigest()
        return (
            f".cache/hackapizza/llm/{identifier}.json",
            ".cache/hackapizza/pilot/measurement.json",
            ".cache/hackapizza/pilot/extraction.json",
            "artifacts/experiments/pilot.json",
            "artifacts/experiments/pilot-initial-failure.json",
            "artifacts/experiments/cost-latency.json",
        )

    def cache_key_only_experiment_paths(self):
        return (
            ".cache/hackapizza/experiments/hybrid/measurement.json",
            ".cache/hackapizza/extraction.json",
            ".cache/hackapizza/retrieval.json",
            ".cache/hackapizza/pilot/answer.json",
            "artifacts/experiments/pilot-v3-failure.json",
        )

    def source_inventory_paths(self):
        return (
            ".cache/hackapizza/experiments/vector/evidence.json",
            "artifacts/experiments/attempts.jsonl",
            "artifacts/experiments/vector/public.json",
            "artifacts/experiments/vector/public.replay.json",
            "artifacts/experiments/history/public-round-2/hybrid/public.json",
            "artifacts/experiments/history/public-round-2/attempts.jsonl",
        )

    def frozen_paths(self):
        return ("artifacts/experiments/frozen.json",)

    def generated_paths(self):
        return (self.cache_identifier_paths() + self.cache_key_only_experiment_paths()
                + self.source_inventory_paths())

    def scan_fixture(self, name, document):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(document, separators=(",", ":")))
            return scan(scratch)

    def scan_cases(self, names, documents):
        """Scan every path once, one compact JSON document per line.

        Returns ``{(path, line): rules}`` for the findings, so a missing or
        spurious detection is attributed to its exact path and document.
        """
        with tempfile.TemporaryDirectory() as scratch:
            for name in names:
                path = Path(scratch) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("\n".join(json.dumps(d, separators=(",", ":")) for d in documents))
            found = {}
            for finding in scan(scratch, include_file=True):
                key = (os.path.relpath(finding["file"], scratch), finding["line"])
                found.setdefault(key, set()).add(finding["rule"])
            return found

    def assert_detected(self, names, documents):
        found = self.scan_cases(names, documents)
        for name in names:
            for line, document in enumerate(documents, 1):
                with self.subTest(path=name, fields=list(document)):
                    self.assertIn("generic-api-key", found.get((name, line), set()))

    def assert_allowed(self, names, documents):
        found = self.scan_cases(names, documents)
        for name in names:
            for line, document in enumerate(documents, 1):
                with self.subTest(path=name, fields=list(document)):
                    self.assertEqual(found.get((name, line), set()), set())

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
        name = self.cache_identifier_paths()[0]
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

    def test_experiment_artifact_hashes_are_allowed_only_in_listed_paths(self):
        identifier = hashlib.sha256(b"synthetic experiment artifact").hexdigest()
        inventory = {"Menu/Datapizza.pdf": identifier, "scripts/scan_secrets.py": identifier}
        cache_key = {"cache_key": identifier}
        self.assert_allowed(self.cache_key_only_experiment_paths()
                            + self.source_inventory_paths(), [cache_key])
        self.assert_allowed(self.source_inventory_paths(), [inventory])
        # File-name keys are limited to the Public evidence files that carry them.
        self.assert_detected(self.cache_identifier_paths()
                             + self.cache_key_only_experiment_paths(), [inventory])
        unlisted = (
            "artifacts/experiments/summary.json",
            "artifacts/experiments/vector/summary.json",
            "artifacts/experiments/vector/public.csv",
            "artifacts/experiments/vector/public.json.bak",
            "artifacts/experiments/history/public-round-2/hybrid/public.csv",
            "artifacts/experiments/history/public-round-2/hybrid/public.json.bak",
            ".cache/hackapizza/experiments/vector/predictions.json",
            ".cache/hackapizza/experiments/measurement.json",
            ".cache/hackapizza/pilot/other.json",
            "scripts/other.json",
        )
        self.assert_detected(unlisted, [inventory, cache_key])

    def test_similar_and_nested_unlisted_directories_are_detected(self):
        identifier = hashlib.sha256(b"synthetic similar directory").hexdigest()
        documents = ({"cache_key": identifier},
                     {"Datapizza.pdf": identifier, "scan_secrets.py": identifier})
        unlisted = (
            "artifacts/experiment/attempts.jsonl",
            "artifacts/experiments/attempts.jsonl/other.json",
            "artifacts/experiments/nested/vector/public.json",
            "artifacts/experiments/vector/public.json/other.json",
            "artifacts/experiments/vector/xpublic.json",
            "artifacts/experiments/vector/public.replay.json.bak",
            "artifacts/experiments/frozen.json.bak",
            "artifacts/experiments/nested/frozen.json",
            "artifacts/experiments/histories/public-round-2/public.json",
            "artifacts/experiments/history/public-round-2/public.jsonx",
            "artifacts/experiments/history/public-round-2/public.json.bak",
            "artifacts/experiments/history/public-round-2/public.txt",
            ".cache/hackapizza/experiments/vector/nested/evidence.json",
            ".cache/hackapizza/experiments/vector/evidence.json.bak",
            ".cache/hackapizza/experiment/vector/evidence.json",
            ".cache/hackapizza/experiments/vector/measurement.json.bak",
            ".cache/hackapizza/other/extraction.json",
            ".cache/hackapizza/llm/nested/" + "a" * 64 + ".json",
            "attempts.jsonl.json",
        )
        self.assert_detected(unlisted, documents)

    def test_extension_suffixed_credential_names_are_detected_in_every_allowed_path(self):
        identifier = hashlib.sha256(b"synthetic suffixed credential").hexdigest()
        fields = ("api_key.json", "secret.txt", "OPENAI_API_KEY.md", "password.toml",
                  "token.lock", "api_key.py", "secret.pdf", "access_token.csv",
                  "scan_secrets.pyc", "scan_secrets.py.bak", "my_scan_secrets.py",
                  "Datapizza.pdf.bak", "datapizza.pdf")
        self.assert_detected(self.generated_paths() + self.frozen_paths(),
                             [{field: identifier} for field in fields])

    def test_frozen_record_allows_only_source_inventory_names(self):
        identifier = hashlib.sha256(b"synthetic frozen record").hexdigest()
        self.assert_allowed(self.frozen_paths(), [{"Menu/Datapizza.pdf": identifier,
                                                   "scripts/scan_secrets.py": identifier}])
        self.assert_detected(self.frozen_paths(), [
            {"cache_key": identifier}, {"api_key": identifier}, {"secret": identifier},
            {"Datapizza.pdf": identifier[:-1]}, {"scan_secrets.py": identifier + "a"},
            {"scan_secrets.py": identifier.upper()}])

    def test_chunk_cut_hash_needs_the_complete_approved_line(self):
        identifier = hashlib.sha256(b"synthetic chunk boundary").hexdigest()
        evidence = ".cache/hackapizza/experiments/vector/evidence.json"

        def scan_cut(name=evidence, field="cache_key", value=identifier, before="", after='"'):
            # No blank lines: Gitleaks 8.24.2 cuts its first chunk at byte 125000
            # (100 kB plus 25 kB look-ahead), here 55 characters into the value.
            head = f'{before}    "{field}": "'
            filler = '    "pad": "' + "." * 80 + '",\n'
            size = 125000 - len(head) - 55
            count = size // len(filler) - 1
            pad = '"' + "." * (size - count * len(filler) - 4) + '",\n'
            text = filler * count + pad + head + value + after
            self.assertEqual(text.index(value), 125000 - 55)
            with tempfile.TemporaryDirectory() as scratch:
                path = Path(scratch) / name
                path.parent.mkdir(parents=True)
                path.write_text(text)
                return [finding["rule"] for finding in scan(scratch)]

        for field in ("cache_key", "Datapizza.pdf", "scan_secrets.py"):
            for after in ('"', '",\n    "pad": "."\n'):
                with self.subTest(field=field, after=after):
                    self.assertEqual(scan_cut(field=field, after=after), [])
        # Without the line check the same cut is a finding.
        with patch("scan_secrets.drop_chunk_cuts", lambda target, findings: findings):
            self.assertEqual(scan_cut(), ["generic-api-key"])
        cases = {
            "63 characters": {"value": identifier[:63]},
            "65 characters": {"value": identifier + "a"},
            "non-hex": {"value": identifier[:60] + "zzzz"},
            "uppercase": {"value": identifier[:55] + "ABCDEF012"},
            "unterminated": {"after": ""},
            "disallowed field": {"field": "api_key"},
            "text before": {"before": '"a": 1, '},
            "text after": {"after": '", "a": 1'},
            "frozen": {"name": "artifacts/experiments/frozen.json", "field": "scan_secrets.py"},
            "public": {"name": "artifacts/experiments/vector/public.json"},
            "nested": {"name": ".cache/hackapizza/experiments/vector/x/evidence.json"},
            "similar name": {"name": evidence + ".bak"},
            "prefixed path": {"name": "copy/" + evidence},
            "other directory": {"name": ".cache/hackapizza/other/vector/evidence.json"},
            "below evidence": {"name": evidence + "/x.json"},
        }
        for label, case in cases.items():
            with self.subTest(label):
                self.assertEqual(scan_cut(**case), ["generic-api-key"])
        secret = hashlib.sha256(b"synthetic adjacent secret").hexdigest()
        adjacent = f'    "api_key": "{secret}"'
        for case in ({"before": adjacent + ",\n"}, {"after": '",\n' + adjacent}):
            with self.subTest(adjacent=list(case)):
                self.assertEqual(scan_cut(**case), ["generic-api-key"])

    def test_experiment_artifact_allowlist_requires_hash_and_known_field(self):
        identifier = hashlib.sha256(b"synthetic experiment context").hexdigest()
        rng = random.Random(7310)
        realistic = "".join(rng.choices(string.ascii_letters + string.digits, k=40))
        cases = [{field: realistic}
                 for field in ("cache_key", "Menu/Datapizza.pdf", "scripts/scan_secrets.py")]
        cases += [{"api_key": identifier}, {"secret_token": identifier},
                  {"scan_secrets.bak": identifier}, {"scan_secrets": identifier},
                  {"cache_key": identifier[:-1]}, {"cache_key": identifier + "0"},
                  {"cache_key": identifier.upper()}, {"scan_secrets.py": identifier[:-1]},
                  {"scan_secrets.py": identifier + "a"}, {"Datapizza.pdf": identifier.upper()},
                  {"Datapizza.pdf": identifier[:-1]}, {"Datapizza.pdf": identifier + "0"}]
        self.assert_detected(self.cache_key_only_experiment_paths()
                             + self.source_inventory_paths(), cases)

    def test_provider_rules_still_detect_generated_paths_and_fields(self):
        rng = random.Random(4921)
        def value(length):
            return "".join(rng.choices(string.ascii_letters + string.digits, k=length))
        credentials = {
            "openai-api-key": "sk-" + value(20) + "T3BlbkFJ" + value(20),
            "huggingface-access-token": "hf_" + "".join(rng.choices(string.ascii_letters, k=34)),
            "gcp-api-key": "AIza" + value(35),
            "openai-key-literal": "sk-svcacct-" + value(60),
            "huggingface-token-literal": "hf_" + value(34),
        }
        for name in self.generated_paths() + self.frozen_paths():
            # Even the permitted metadata field cannot hide a provider token.
            document = {"metadata": [{field: text} for text in credentials.values()
                                     for field in ("cache_key", "scan_secrets.py")],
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
            path = root / self.cache_identifier_paths()[0]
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

    def widened_config_mutations(self, config):
        def replaced(old, new, count=1):
            self.assertIn(old, config)
            return config.replace(old, new, count)

        names = r"Datapizza\.pdf|scan_secrets\.py"
        allowlist = ("\n[[rules.allowlists]]\ndescription = \"extra\"\n"
                     "condition = \"AND\"\nregexTarget = \"match\"\n"
                     "paths = [\n    '''(?:^|/)artifacts/experiments/extra\\.json$''',\n]\n"
                     "regexes = [\n    '''^cache_key\"[ \\t]*:[ \\t]*\"[0-9a-f]{64}\"$''',\n]\n")
        custom = config.index("[[rules]]\nid = \"watsonx")
        return (
            # Widened match scope: key-name branch.
            replaced(names, r"[\w. \t-]+\.(?:py|pdf|docx|html|csv|json|toml|lock|md|txt)"),
            replaced(names, r".+\.(?:py|pdf)"),
            replaced(names, names + r"|secret\.txt"),
            replaced(names, r"Datapizza\.pdf|scan_secrets\.py|[\w.-]+\.json"),
            replaced(names, r"Datapizza.pdf|scan_secrets.py"),
            replaced(names, r"(?:Datapizza|scan_secrets)\.(?:pdf|py)x?"),
            replaced("^(?:cache_key|" + names, "(?:cache_key|" + names),
            replaced("{64}\"$''',\n]\n\n[[rules]]\nid = \"watsonx",
                     "{64}\"''',\n]\n\n[[rules]]\nid = \"watsonx"),
            replaced(r'"[ \t]*:[ \t]*"[0-9a-f]{64}"$', r'"\s*:\s*"[0-9a-f]{64}"$', 2),
            replaced(r'^cache_key"[ \t]*:', r'^cache_key"?[ \t]*:', 2),
            # Widened path scope.
            replaced(r"experiments/[^/]+/evidence\.json$", r"experiments/.+/evidence\.json$"),
            replaced(r"experiments/[^/]+/evidence\.json$", r"experiments/[^/]+/[^/]+\.json$"),
            replaced(r"(?:^|/)\.cache/hackapizza/experiments/[^/]+/evidence",
                     r"\.cache/hackapizza/experiments/[^/]+/evidence"),
            replaced(r"experiments/attempts\.jsonl$", r"experiments/attempts\.jsonl?$"),
            replaced(r"experiments/attempts\.jsonl$", r"experiments/[^/]*attempts\.jsonl$"),
            replaced(r"experiments/[A-Za-z0-9_-]+/public(?:\.replay)?\.json$",
                     r"experiments/[A-Za-z0-9_-]+/public.*$"),
            replaced(r"experiments/[A-Za-z0-9_-]+/public(?:\.replay)?\.json$",
                     r"experiments/.+/public(?:\.replay)?\.json$"),
            replaced(r"history/(?:[^/]+/)*[^/]+\.jsonl?$", r"history/(?:[^/]+/)*[^/]+$"),
            replaced(r"pilot-v[0-9]+-failure", r"pilot-.*-failure"),
            # Key-name files must not move to the cache_key-only block, or the reverse.
            replaced(r"experiments/[^/]+/evidence\.json$", r"experiments/[^/]+/measurement\.json$"),
            replaced(r"(?:^|/)\.cache/hackapizza/(?:extraction|retrieval)\.json$",
                     r"(?:^|/)\.cache/hackapizza/(?:extraction|retrieval)\.jsonl?$"),
            # Extra allowlist blocks, on the generic rule or elsewhere.
            config[:custom] + allowlist.lstrip("\n") + "\n" + config[custom:],
            config + allowlist,
            config + "\n[[allowlists]]\npaths = ['''artifacts/''']\n",
            replaced("condition = \"AND\"\nregexTarget", "targetRules = [\"generic-api-key\"]\n"
                     "condition = \"AND\"\nregexTarget"),
            replaced("regexTarget = \"match\"\npaths = [", "regexTarget = \"match\"\n"
                     "stopwords = [\"cache\"]\npaths = ["),
        )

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
            config.replace(r'(?:^|/)artifacts/experiments/history/(?:[^/]+/)*[^/]+\.jsonl?$',
                           r'(?:^|/)artifacts/.*$', 1),
        ) + self.widened_config_mutations(config)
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
        key_branch_move = json.loads(policy_text)
        key_branch_move["generic_key_allowlists"][2]["paths"].append(
            key_branch_move["generic_key_allowlists"][3]["paths"][0])
        extra_block = json.loads(policy_text)
        extra_block["generic_key_allowlists"].append(
            {"paths": ["(?:^|/)extra\\.json$"], "regexes": ["^cache_key\"$"]})
        mutations = [
            policy_text.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'),
            json.dumps({**policy, "schema_version": True}),
            json.dumps({**policy, "unexpected": []}),
            json.dumps(duplicate), json.dumps(cross_pair),
            json.dumps(key_branch_move), json.dumps(extra_block),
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
            "openai_current": "sk-proj-" + value(60) + "-_" + value(94),
            "huggingface_current": "hf_" + "".join(rng.choices(string.ascii_letters, k=34)),
        }
        expressions = '\n'.join(f'{name}_api_key = "{text}"' for name, text in synthetic.items())
        expressions += '\napi_key = "' + value(44) + '"'
        expressions += '\nproject_id = "' + "12345678-90ab-4cde-8fab-123456789abc" + '"'
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch)
            (target / "synthetic.py").write_text(expressions)
            rules = {finding["rule"] for finding in scan(target)}
            self.assertTrue({"openai-api-key", "huggingface-access-token", "gcp-api-key",
                             "openai-key-literal", "huggingface-token-literal",
                             "ibm-api-key-literal", "watsonx-project-literal"} <= rules)
            (target / "synthetic.py").unlink()
            (target / "synthetic.ipynb").write_text(json.dumps({"source": expressions.splitlines(True)}))
            rules = {finding["rule"] for finding in scan(target)}
            self.assertTrue({"openai-key-literal", "huggingface-token-literal",
                             "ibm-api-key-literal", "watsonx-project-literal"} <= rules)

    def scan_texts(self, texts):
        """Scan each named file once; return ``{name: rules}`` for its findings."""
        with tempfile.TemporaryDirectory() as scratch:
            for name, text in texts.items():
                (Path(scratch) / name).write_text(text)
            found = {}
            for finding in scan(scratch, include_file=True):
                found.setdefault(os.path.relpath(finding["file"], scratch), set()).add(finding["rule"])
            return found

    def test_current_openai_and_huggingface_formats_are_detected(self):
        rng = random.Random(7311)
        def value(length, alphabet=string.ascii_letters + string.digits):
            return "".join(rng.choices(alphabet, k=length))
        tokens = (
            ("openai-project", "openai-key-literal", "sk-proj-" + value(60) + "-" + value(47) + "_" + value(47)),
            ("openai-service-account", "openai-key-literal", "sk-svcacct-" + value(60) + "_" + value(60)),
            ("openai-legacy", "openai-key-literal", "sk-" + value(48)),
            ("huggingface-letters", "huggingface-token-literal", "hf_" + value(34, string.ascii_letters)),
            ("huggingface-alphanumeric", "huggingface-token-literal", "hf_" + value(34)),
        )
        self.assertEqual(len(tokens[0][2]), 164)
        texts = {}
        for name, _, token in tokens:
            line = f'client = build_client(api_key="{token}")\n'
            texts[f"{name}.py"] = line
            # json.dumps escapes the quotes, as in a notebook source line.
            texts[f"{name}.ipynb"] = json.dumps({"cell_type": "code", "metadata": {}, "outputs": [],
                                                 "source": [line]}) + "\n"
            # A JSON-escaped newline or tab (backslash-n, backslash-t) directly before the token.
            texts[f"{name}-newline.json"] = json.dumps("note:\n" + token) + "\n"
            texts[f"{name}-tab.json"] = json.dumps("note:\t" + token) + "\n"
        found = self.scan_texts(texts)
        for name, rule, _ in tokens:
            for suffix in (".py", ".ipynb", "-newline.json", "-tab.json"):
                with self.subTest(path=name + suffix, rule=rule):
                    self.assertIn(rule, found.get(name + suffix, set()))

    def test_current_format_prose_and_short_values_are_not_reported(self):
        rng = random.Random(7312)
        def value(length):
            return "".join(rng.choices(string.ascii_letters + string.digits, k=length))
        negative = (
            "from sklearn.base import clone  # sk-learn\n"
            "from huggingface_hub import hf_hub_download\n"
            'short_openai = "sk-' + value(39) + '"\n'
            'short_hf = "hf_' + value(29) + '"\n'
            'key = os.environ["OPENAI_API_KEY"]\n'
            'token = os.environ["HF_TOKEN"]\n'
        )
        texts = {"negative.py": negative,
                 "negative.ipynb": json.dumps({"cell_type": "code", "metadata": {}, "outputs": [],
                                               "source": negative.splitlines(True)}) + "\n"}
        found = self.scan_texts(texts)
        for name in texts:
            with self.subTest(path=name):
                self.assertFalse(found.get(name, set()) & {"openai-key-literal", "huggingface-token-literal"})

    def test_missing_scanner_fails_closed(self):
        with patch("scan_secrets.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                scanner()

    def check_security_stderr(self):
        stderr = io.StringIO()
        with patch("sys.argv", ["check_security.py"]), redirect_stderr(stderr):
            self.assertNotEqual(check_security.main(), 0)
        return stderr.getvalue()

    def test_check_reports_missing_scanner_before_tests(self):
        with patch("scan_secrets.shutil.which", return_value=None), \
                patch("scan_secrets.subprocess.run") as run:
            message = self.check_security_stderr()
        run.assert_not_called()
        self.assertEqual(message, "Gitleaks 8.24.2 is required but missing; see docs/security.md\n")

    def test_check_reports_other_scanner_version_before_tests(self):
        cases = ((0, b"8.30.1\n", "8.30.1"),
                 (0, b"synthetic raw output", "an unrecognized version"),
                 (1, b"8.24.2\n", "an unrecognized version"))
        for code, output, shown in cases:
            with self.subTest(shown=shown, code=code), \
                    patch("scan_secrets.shutil.which", return_value="/synthetic/gitleaks"), \
                    patch("scan_secrets.subprocess.run", return_value=subprocess.CompletedProcess(
                        [], code, output, b"synthetic diagnostics")) as run:
                message = self.check_security_stderr()
                self.assertEqual(run.call_count, 1)
                self.assertEqual(message, f"Gitleaks 8.24.2 is required but found {shown}; "
                                          "see docs/security.md\n")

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
