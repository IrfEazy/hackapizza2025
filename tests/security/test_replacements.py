import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from check_history_replacements import validate


class ReplacementTests(unittest.TestCase):
    def test_template_refuses_execution(self):
        template = Path(__file__).resolve().parents[2] / "docs/security-replacements.template.txt"
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "private.txt"
            path.write_text(template.read_text())
            path.chmod(0o600)
            with self.assertRaises(ValueError):
                validate(path)

    def test_synthetic_private_literal_is_accepted_without_echo(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "private.txt"
            path.write_text("literal:SYNTHETIC_ONLY_NOT_A_CREDENTIAL==>REMOVED_SYNTHETIC\n")
            path.chmod(0o600)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                validate(path)
            self.assertNotIn("SYNTHETIC_ONLY", output.getvalue())

    def test_public_permissions_are_rejected(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "private.txt"
            path.write_text("literal:SYNTHETIC==>REMOVED_SYNTHETIC\n")
            path.chmod(0o644)
            with self.assertRaises(ValueError):
                validate(path)
