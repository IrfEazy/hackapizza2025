"""Normalized SQLite facts and exact-source evidence, rebuilt from JSON."""
import json
import sqlite3
from pathlib import Path
from hackapizza.entities import normalize_name
from hackapizza.cache import digest
from hackapizza.extract.schema import VALIDATION_VERSION

STORE_VERSION = "section-facts-v4"

SCHEMA = """
CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE canonical_dishes(id INTEGER PRIMARY KEY,name TEXT);
CREATE TABLE coverage(kind TEXT,subject TEXT,source TEXT,source_sha256 TEXT,quote TEXT);
CREATE TABLE source_locations(source TEXT,source_sha256 TEXT,quote TEXT,locations TEXT);
CREATE TABLE distance_evidence(origin TEXT,destination TEXT,source TEXT,source_sha256 TEXT,quote TEXT,locations TEXT);
CREATE TABLE restaurants(id INTEGER PRIMARY KEY,name TEXT,planet TEXT,chef TEXT,licences_complete INTEGER,source TEXT,source_sha256 TEXT,quote TEXT);
CREATE TABLE dishes(id INTEGER PRIMARY KEY,name TEXT,restaurant_id INTEGER,ingredients_complete INTEGER,techniques_complete INTEGER,quote TEXT);
CREATE TABLE ingredients(dish_id INTEGER,name TEXT,quantity REAL,unit TEXT,quote TEXT,UNIQUE(dish_id,name));
CREATE TABLE techniques(dish_id INTEGER,name TEXT,count INTEGER,quote TEXT,UNIQUE(dish_id,name));
CREATE TABLE licences(restaurant_id INTEGER,name TEXT,grade INTEGER,quote TEXT);
CREATE TABLE dietary(dish_id INTEGER,name TEXT);
CREATE TABLE rules(kind TEXT,subject TEXT,value TEXT,grade INTEGER,amount REAL,unit TEXT,source TEXT,source_sha256 TEXT,quote TEXT);
CREATE TABLE distances(origin TEXT,destination TEXT,distance INTEGER,PRIMARY KEY(origin,destination));
CREATE TABLE fact_spans(dish_id INTEGER,kind TEXT,name TEXT,source TEXT,source_sha256 TEXT,page INTEGER,span_start INTEGER,span_end INTEGER,text TEXT,proposed INTEGER);
CREATE TABLE vocabulary(kind TEXT,name TEXT,origins TEXT,PRIMARY KEY(kind,name));
"""


def build_store(extraction: dict, distances: dict, out: Path, *, mapping: dict | None = None) -> Path:
    if "format_version" in extraction and extraction.get("validation_version") != VALIDATION_VERSION:
        raise ValueError("Stale extraction validation; replay the raw cache to a fresh checkpoint")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise ValueError("Refusing to replace existing store; select a fresh path")
    connection = sqlite3.connect(out)
    try:
        connection.executescript(SCHEMA)
        canonical = mapping if mapping is not None else extraction.get("canonical_dishes")
        connection.execute("INSERT INTO metadata VALUES (?,?)", ("store_version", STORE_VERSION))
        connection.execute("INSERT INTO metadata VALUES (?,?)", ("universe_complete", "1" if canonical is not None else "0"))
        connection.execute("INSERT INTO metadata VALUES (?,?)", ("extraction_failures", json.dumps(extraction.get("failures", []))))
        if canonical is None:
            canonical = {dish["name"]: dish["dish_id"] for record in extraction["menus"] for dish in record["value"]["dishes"] if dish.get("dish_id") is not None}
        connection.executemany("INSERT INTO canonical_dishes VALUES (?,?)", [(dish_id, normalize_name(name)) for name, dish_id in canonical.items()])
        for record in [*extraction["menus"], *extraction["rules"]]:
            for quote, locations in record.get("evidence_locations", {}).items():
                connection.execute("INSERT INTO source_locations VALUES (?,?,?,?)", (record["source"], record["source_sha256"], quote, json.dumps(locations)))
        connection.execute("INSERT INTO metadata VALUES (?,?)", ("extraction_config", json.dumps(extraction.get("config", {}), sort_keys=True)))
        connection.execute("INSERT INTO metadata VALUES (?,?)", ("extraction_hash", digest(extraction)))
        connection.execute("INSERT INTO metadata VALUES (?,?)", ("distances_hash", digest(sorted((a, b, n) for (a, b), n in distances.items()))))
        for rid, record in enumerate(extraction["menus"]):
            menu = record["value"]
            connection.execute("INSERT INTO restaurants VALUES (?,?,?,?,?,?,?,?)", (rid, normalize_name(menu["restaurant"]) if menu["restaurant"] else None, normalize_name(menu["planet"]) if menu["planet"] else None, normalize_name(menu["chef"]) if menu["chef"] else None, menu["licences_complete"], record["source"], record["source_sha256"], menu["metadata_quote"]))
            for licence in menu["licences"]:
                connection.execute("INSERT INTO licences VALUES (?,?,?,?)", (rid, normalize_name(licence["name"]), licence["grade"], licence["quote"]))
            for dish in menu["dishes"]:
                dish_id = dish.get("dish_id")
                if dish_id is None:
                    continue
                if dish_id not in canonical.values():
                    raise ValueError("Extracted dish is outside canonical universe")
                connection.execute("INSERT INTO dishes VALUES (?,?,?,?,?,?)", (dish_id, normalize_name(dish["name"]), rid, dish["ingredients_complete"], dish["techniques_complete"], dish["quote"]))
                for fact in dish["ingredients"]:
                    values = (dish_id, normalize_name(fact["name"]), fact["quantity"], normalize_name(fact["unit"]) if fact["unit"] else None, fact["quote"])
                    existing = connection.execute("SELECT * FROM ingredients WHERE dish_id=? AND name=?", values[:2]).fetchone()
                    if existing != values:
                        connection.execute("INSERT INTO ingredients VALUES (?,?,?,?,?)", values)
                for fact in dish["techniques"]:
                    values = (dish_id, normalize_name(fact["name"]), fact["count"], fact["quote"])
                    existing = connection.execute("SELECT * FROM techniques WHERE dish_id=? AND name=?", values[:2]).fetchone()
                    if existing != values:
                        connection.execute("INSERT INTO techniques VALUES (?,?,?,?)", values)
                # Section-anchored facts carry every source span of their term.
                for kind, facts in (("ingredient", dish["ingredients"]), ("technique", dish["techniques"])):
                    for fact in facts:
                        for location in fact.get("evidence", []):
                            start, end = location.get("span") or location["document_span"]
                            connection.execute("INSERT INTO fact_spans VALUES (?,?,?,?,?,?,?,?,?,?)", (
                                dish_id, kind, normalize_name(fact["name"]), record["source"], record["source_sha256"],
                                location.get("page"), start, end, location.get("text", fact["quote"]),
                                int(bool(fact.get("proposed")))))
                for label in dish["dietary_labels"]:
                    connection.execute("INSERT INTO dietary VALUES (?,?)", (dish_id, normalize_name(label)))
        vocabulary = extraction.get("vocabulary", {}).get("terms", [])
        connection.executemany("INSERT OR IGNORE INTO vocabulary VALUES (?,?,?)", [
            (term["kind"], normalize_name(term["name"]), json.dumps(term.get("origins", []))) for term in vocabulary])
        for record in extraction["rules"]:
            for coverage in record["value"].get("coverage", []):
                connection.execute("INSERT INTO coverage VALUES (?,?,?,?,?)", (coverage["kind"], normalize_name(coverage["subject"]), record["source"], record["source_sha256"], coverage["quote"]))
            for rule in record["value"]["rules"]:
                connection.execute("INSERT INTO rules VALUES (?,?,?,?,?,?,?,?,?)", (rule["kind"], normalize_name(rule["subject"]), normalize_name(rule["value"]), rule["grade"], rule["amount"], normalize_name(rule["unit"]) if rule["unit"] else None, record["source"], record["source_sha256"], rule["quote"]))
        connection.executemany("INSERT INTO distances VALUES (?,?,?)", [(normalize_name(a), normalize_name(b), value) for (a, b), value in distances.items()])
        distance_source = extraction.get("distance_source", {})
        axes = list(dict.fromkeys(a for a, _ in distances))
        for (origin, destination), value in distances.items():
            location = {"origin": origin, "destination": destination, "value": value}
            if destination in axes:
                location.update({"row": axes.index(origin) + 2, "column": axes.index(destination) + 2})
            connection.execute("INSERT INTO distance_evidence VALUES (?,?,?,?,?,?)", (normalize_name(origin), normalize_name(destination), distance_source.get("source"), distance_source.get("source_sha256"), str(value), json.dumps([location])))
        connection.commit()
    except Exception:
        connection.close()
        out.unlink(missing_ok=True)
        raise
    connection.close()
    return out


def connect_readonly(path: Path):
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    return connection


def inventory(connection) -> dict:
    return {"ingredients": [r[0] for r in connection.execute("SELECT DISTINCT name FROM ingredients ORDER BY name")], "techniques": [r[0] for r in connection.execute("SELECT DISTINCT name FROM techniques ORDER BY name")], "restaurants": [r[0] for r in connection.execute("SELECT name FROM restaurants WHERE name IS NOT NULL ORDER BY name")], "planets": [r[0] for r in connection.execute("SELECT DISTINCT origin FROM distances ORDER BY origin")], "licences": [r[0] for r in connection.execute("SELECT DISTINCT name FROM licences ORDER BY name")], "rules": [dict(r) for r in connection.execute("SELECT kind,subject,value,grade,amount,unit FROM rules ORDER BY kind,subject,value")]}
