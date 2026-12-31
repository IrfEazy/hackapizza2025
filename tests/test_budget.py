import concurrent.futures
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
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

    def test_retry_frees_key_once_and_keeps_charge(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger"
            ledger = SpendLedger(path, {"project_cap_usd": "0.03"})
            first = ledger.reserve("a" * 64, "0.01", "r", "s", "c")
            ledger.retry(first)  # pending
            second = ledger.reserve("a" * 64, "0.01", "r", "s", "c")
            ledger.finish(second, status="unknown_exposure")
            with self.assertRaisesRegex(BudgetError, f"hackapizza retry {second}"):
                ledger.reserve("a" * 64, "0.01", "r", "s", "c")
            ledger.retry(second)
            third = ledger.reserve("a" * 64, "0.01", "r", "s", "c")  # exactly at the ceiling
            self.assertEqual(ledger.summary()["accounted_usd"], "0.03")
            ledger.retry(third)
            with self.assertRaisesRegex(BudgetError, "ceiling"):
                ledger.reserve("a" * 64, "0.000001", "r", "s", "c")
            with closing(sqlite3.connect(path)) as db:
                rows = db.execute("SELECT cache_key,reserved,charged,status,metadata FROM requests ORDER BY rowid").fetchall()
            self.assertEqual([row[1:4] for row in rows], [(10000, 10000, status) for status in ("pending", "unknown_exposure", "pending")])
            self.assertEqual(len({row[0] for row in rows}), 3)
            for row in rows:
                self.assertRegex(row[0], "^[0-9a-f]{64}$")
                self.assertNotEqual(row[0], "a" * 64)
                self.assertEqual(row[4], '{"retired": true}')

    def test_retry_refusals_change_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger"
            ledger = SpendLedger(path, {"project_cap_usd": "1"})
            ids = {name: ledger.reserve(name, "0.01", "r", "s", "c") for name in ("complete", "unknown_usage", "retired", "bound_violation")}
            ledger.finish(ids["complete"], actual="0.001")
            ledger.finish(ids["unknown_usage"], status="unknown_usage")
            ledger.retry(ids["retired"])
            ledger.finish(ids["bound_violation"], status="bound_violation")

            def rows():
                with closing(sqlite3.connect(path)) as db:
                    return db.execute("SELECT * FROM requests ORDER BY rowid").fetchall()

            before = rows()
            for request_id in [*ids.values(), "missing"]:
                with self.assertRaises(BudgetError):
                    ledger.retry(request_id)
            self.assertEqual(rows(), before)

    def test_policy_only_gains_new_models(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger"
            old, new = {"price": "1"}, {"price": "2"}

            def policy(prices, cap="1", **extra):
                return {"project_cap_usd": cap, "prices": prices, **extra}

            def stored():
                with closing(sqlite3.connect(path)) as db:
                    return json.loads(db.execute("SELECT value FROM policy").fetchone()[0])

            SpendLedger(path, policy({"old": old})).reserve("kept", "0.01", "r", "s", "c")
            SpendLedger(path, policy({"new": new}))
            SpendLedger(path, policy({"old": old}))
            self.assertEqual(stored(), policy({"old": old, "new": new}))
            for changed in (policy({"old": new, "third": new}), policy({"old": {**old, "extra": 1}}),
                            policy({"old": old, "third": new}, cap="2"), policy({"third": new}, budget="x"),
                            {"project_cap_usd": "1"}):
                with self.assertRaises(BudgetError):
                    SpendLedger(path, changed)
            self.assertEqual(stored(), policy({"old": old, "new": new}))
            self.assertEqual(SpendLedger(path, policy({"old": old})).summary()["statuses"], {"pending": 1})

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
