import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from hackapizza.budget import BudgetError
from hackapizza.cli import main
from hackapizza.qa import pipeline


class RetryCommandTests(unittest.TestCase):
    def test_retry_uses_project_ledger_without_key_or_network(self):
        with tempfile.TemporaryDirectory() as folder:
            real = pipeline.project_path
            ledger = Path(folder) / "spend.sqlite"
            seen = []

            def project_path(value):
                seen.append(value)
                return ledger if value.endswith("spend.sqlite") else real(value)

            def run(request_id):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
                    try:
                        return main(["retry", request_id]), ""
                    except SystemExit as stopped:
                        return stopped.code, errors.getvalue()

            with patch.object(pipeline, "project_path", project_path), patch.dict("os.environ", {}, clear=True), \
                    patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("network")):
                code, message = run("missing")
                self.assertEqual(code, 1)
                self.assertIn("No spend ledger", message)
                self.assertFalse(ledger.exists())
                book = pipeline.gateway_from({}).ledger()
                request_id = book.reserve("key", "0.01", "r", "s", "c")
                self.assertEqual(run(request_id), (0, ""))
                code, message = run(request_id)
                self.assertEqual(code, 1)
                self.assertIn(BudgetError.__name__, message)
                book.reserve("key", "0.01", "r", "s", "c")
            self.assertIn(".cache/hackapizza/spend.sqlite", seen)
