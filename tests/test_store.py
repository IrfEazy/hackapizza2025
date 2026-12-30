import tempfile
import unittest
from pathlib import Path
import sqlite3
from hackapizza.store.sqlite import build_store, connect_readonly, inventory


def dataset():
    return {"canonical_dishes": {"Dish": 1, "Unknown": 2}, "distance_source": {"source": "matrix.csv", "source_sha256": "matrix-hash"}, "menus": [{"source": "synthetic", "source_sha256": "abc", "value": {"restaurant": "R", "planet": "Asgard", "chef": "C", "metadata_quote": "R on Asgard", "licences_complete": True, "licences": [{"name": "Q", "grade": 3, "quote": "Q 3"}], "dishes": [{"dish_id": 1, "name": "Dish", "quote": "Dish with A and T", "ingredients_complete": True, "techniques_complete": True, "ingredients": [{"name": "A", "quantity": 2, "unit": "g", "quote": "A 2g"}], "techniques": [{"name": "T", "count": 2, "quote": "T twice"}], "dietary_labels": []}, {"dish_id": 2, "name": "Unknown", "quote": "Unknown", "ingredients_complete": False, "techniques_complete": False, "ingredients": [], "techniques": [], "dietary_labels": []}]}}], "rules": [{"source": "manual", "source_sha256": "def", "value": {"regulated_substances": [{"name": "A", "subject_match": "exact", "category": "c", "coefficient": "K", "value": 1, "quote": "K: 1"}], "quantity_rules": [{"coefficient": "K", "comparator": "above", "lower": 0.5, "upper": None, "limit_percent": 3, "basis": "massa", "quote": "K above 0.5: 3%"}], "reviewed_quantities": [{"dish_id": 1, "name": "A", "percent": 2, "basis": None, "quote": "A (2%)"}], "coverage": [{"kind": "ingredient_limit", "subject": "A", "quote": "All limits for A"}, {"kind": "licence_requirement", "subject": "T", "quote": "All requirements for T"}], "rules": [{"kind": "family", "subject": "T", "value": "taglio", "grade": None, "amount": None, "unit": None, "quote": "T is taglio"}, {"kind": "licence_requirement", "subject": "T", "value": "Q", "grade": 2, "amount": None, "unit": None, "quote": "T needs Q 2"}, {"kind": "ingredient_limit", "subject": "A", "value": "dish", "grade": None, "amount": 3, "unit": "g", "quote": "A max 3g"}]}}]}


class StoreTests(unittest.TestCase):
    def test_readonly_and_duplicate_dish_ids_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "store.sqlite"
            build_store(dataset(), {("Asgard", "Asgard"): 0}, path)
            connection = connect_readonly(path)
            self.assertEqual(connection.execute("SELECT count(*) FROM dishes").fetchone()[0], 2)
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("DELETE FROM dishes")
            connection.close()
            with self.assertRaises(ValueError):
                build_store(dataset(), {}, path)

    def test_versioned_extraction_requires_current_derived_validation(self):
        data = dataset()
        data["format_version"] = 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "store.sqlite"
            with self.assertRaisesRegex(ValueError, "Stale extraction validation"):
                build_store(data, {}, path)
            self.assertFalse(path.exists())

    def test_unknown_metadata_keeps_dishes_without_placeholder_catalogue(self):
        data = dataset()
        menu = data["menus"][0]["value"]
        menu.update(restaurant=None, planet=None, chef=None, metadata_quote=None, licences=[], licences_complete=False)
        data["failures"] = [{"error_type": "RejectedFact", "location": ["metadata_quote"], "reason": "unsupported_metadata"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "store.sqlite"
            build_store(data, {}, path)
            with connect_readonly(path) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM dishes").fetchone()[0], 2)
                self.assertIsNone(db.execute("SELECT name FROM restaurants").fetchone()[0])
                self.assertEqual(inventory(db)["restaurants"], [])
                self.assertIn("RejectedFact", db.execute("SELECT value FROM metadata WHERE key='extraction_failures'").fetchone()[0])

    def test_legacy_extraction_can_supply_canonical_mapping_explicitly(self):
        data = dataset()
        del data["canonical_dishes"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "store.sqlite"
            build_store(data, {}, path, mapping={"Dish": 1, "Unknown": 2, "Missing": 3})
            with connect_readonly(path) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM canonical_dishes").fetchone()[0], 3)
                self.assertEqual(db.execute("SELECT value FROM metadata WHERE key='universe_complete'").fetchone()[0], "1")
