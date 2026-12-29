import concurrent.futures
import os
import tempfile
import unittest
from pathlib import Path

from hackapizza.budget import BudgetError, SpendLedger, micro_usd


class BudgetTests(unittest.TestCase):
    def test_concurrent_reservation_and_pending_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.sqlite"
            SpendLedger(path, {"project_cap_usd": "0.03"})

            def reserve(index):
                try:
                    return SpendLedger(path, {"project_cap_usd": "0.03"}).reserve(str(index), "0.02", "run", "stage", "config")
                except BudgetError:
                    return None

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(reserve, range(8)))
            self.assertEqual(sum(item is not None for item in results), 1)
            ledger = SpendLedger(path, {"project_cap_usd": "0.03"})
            self.assertEqual(ledger.summary()["accounted_usd"], "0.02")
            request_id = next(item for item in results if item)
            ledger.finish(request_id, actual="0.001")
            ledger.reserve("later", "0.02", "run", "stage", "config")
            self.assertEqual(ledger.summary()["accounted_usd"], "0.021")
            with self.assertRaises(BudgetError):
                SpendLedger(path, {"project_cap_usd": "5"})

    def test_duplicate_uncertain_and_bound_violation(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = SpendLedger(Path(folder) / "ledger", {"project_cap_usd": "1"})
            request_id = ledger.reserve("same", "0.01", "r", "s", "c")
            with self.assertRaises(BudgetError):
                ledger.reserve("same", "0.01", "r", "s", "c")
            ledger.finish(request_id, status="unknown_exposure")
            self.assertEqual(ledger.summary()["accounted_usd"], "0.01")
            request_id = ledger.reserve("different", "0.01", "r", "s", "c")
            with self.assertRaises(BudgetError):
                ledger.finish(request_id, actual="0.011")
            with self.assertRaises(BudgetError):
                ledger.reserve("third", "0.01", "r", "s", "c")
            self.assertEqual(micro_usd("0.0000001"), 1)

    def test_relative_ledger_retains_exposure_after_directory_change(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first"
            second = Path(folder) / "second"
            first.mkdir()
            second.mkdir()
            try:
                os.chdir(first)
                ledger = SpendLedger("spend.sqlite", {"project_cap_usd": "1"})
                ledger.reserve("first-request", "0.6", "r", "s", "c")
                os.chdir(second)
                with self.assertRaises(BudgetError):
                    ledger.reserve("second-request", "0.6", "r", "s", "c")
                self.assertEqual(ledger.summary()["accounted_usd"], "0.6")
                self.assertEqual(ledger.path, first / "spend.sqlite")
                self.assertFalse((second / "spend.sqlite").exists())
            finally:
                os.chdir(original)
