"""Durable, conservative project-wide cost reservations in integer micro-USD."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

from hackapizza.cache import digest


UNRESOLVED = ("pending", "unknown_exposure")


class BudgetError(RuntimeError):
    pass


def _dump(policy):
    return json.dumps(policy, sort_keys=True, separators=(",", ":"))


def micro_usd(amount):
    value = Decimal(str(amount))
    if not value.is_finite() or value < 0:
        raise BudgetError("Invalid monetary amount")
    return int((value * 1_000_000).to_integral_value(rounding=ROUND_CEILING))


class SpendLedger:
    def __init__(self, path, policy):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cap = micro_usd(policy["project_cap_usd"])
        if self.cap <= 0:
            raise BudgetError("Project ceiling must be positive")
        self.policy = _dump(policy)
        with self._connection() as db:
            db.execute("CREATE TABLE IF NOT EXISTS policy (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, cache_key TEXT UNIQUE NOT NULL, run_id TEXT NOT NULL, stage TEXT NOT NULL, config_hash TEXT NOT NULL, reserved INTEGER NOT NULL CHECK(reserved>=0), charged INTEGER NOT NULL CHECK(charged>=0), status TEXT NOT NULL, metadata TEXT)")
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO policy VALUES (1, ?)", (self.policy,))
            text = db.execute("SELECT value FROM policy WHERE id=1").fetchone()[0]
            if text != self.policy:
                # Only new models may be added: everything already stored must be unchanged.
                stored, new = json.loads(text), json.loads(self.policy)
                known, prices = stored.get("prices"), new.get("prices")
                if known is None or prices is None or _dump({**stored, "prices": {**prices, **known}}) != _dump({**new, "prices": {**known, **prices}}):
                    raise BudgetError("Project ledger policy changed; refusing to reset accounting")
                db.execute("UPDATE policy SET value=? WHERE id=1", (_dump({**stored, "prices": {**prices, **known}}),))

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA busy_timeout=30000")
        try:
            with db:
                yield db
        finally:
            db.close()

    def reserve(self, cache_key, amount, run_id, stage, config_hash):
        reserve = micro_usd(amount)
        if reserve <= 0 or not all(isinstance(value, str) and value for value in (cache_key, run_id, stage, config_hash)):
            raise BudgetError("Invalid reservation")
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id,status FROM requests WHERE cache_key=?", (cache_key,)).fetchone()
            if row:
                hint = f"; if its process has ended, authorize one new attempt with: hackapizza retry {row[0]}" if row[1] in UNRESOLVED else ""
                raise BudgetError(f"Request {row[0]} already dispatched ({row[1]}); use its verified cache{hint}")
            if db.execute("SELECT COALESCE(SUM(charged),0) FROM requests").fetchone()[0] + reserve > self.cap:
                raise BudgetError("Project spend ceiling reached")
            if db.execute("SELECT 1 FROM requests WHERE status='bound_violation'").fetchone():
                raise BudgetError("Usage exceeded reservation; project dispatch locked")
            request_id = uuid.uuid4().hex
            db.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,'pending',NULL)", (request_id, cache_key, run_id, stage, config_hash, reserve, reserve))
        return request_id

    def finish(self, request_id, actual=None, metadata=None, status="complete"):
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT reserved,status FROM requests WHERE id=?", (request_id,)).fetchone()
            if row is None or row[1] != "pending":
                raise BudgetError("Reservation is missing or already settled")
            charge = row[0] if actual is None else micro_usd(actual)
            if charge > row[0]:
                db.execute("UPDATE requests SET charged=?, status='bound_violation' WHERE id=?", (charge, request_id))
            else:
                db.execute("UPDATE requests SET charged=?, status=?, metadata=? WHERE id=?", (charge, status, json.dumps(metadata or {}, sort_keys=True), request_id))
        if charge > row[0]:
            raise BudgetError("Usage exceeded conservative reservation; project dispatch locked")

    def retry(self, request_id):
        """Free the cache key of an unresolved request; its charge stays accounted."""
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT cache_key,status,metadata FROM requests WHERE id=?", (request_id,)).fetchone()
            if row is None or row[1] not in UNRESOLVED or json.loads(row[2] or "{}").get("retired"):
                raise BudgetError("Only an existing, not yet retired, pending or unknown_exposure request can be retried")
            db.execute("UPDATE requests SET cache_key=?, metadata=? WHERE id=?", (digest([row[0], request_id]), json.dumps({"retired": True}), request_id))

    def summary(self):
        with self._connection() as db:
            rows = db.execute("SELECT status, COUNT(*), COALESCE(SUM(charged),0) FROM requests GROUP BY status").fetchall()
        return {"currency": "USD", "ceiling_usd": str(Decimal(self.cap) / 1_000_000), "accounted_usd": str(Decimal(sum(row[2] for row in rows)) / 1_000_000), "statuses": {row[0]: row[1] for row in rows}}
