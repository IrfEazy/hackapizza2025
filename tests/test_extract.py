import unittest
import json
import tempfile
from pathlib import Path
from pydantic import Field, ValidationError
from hackapizza.cache import digest
from hackapizza.extract.pipeline import PROMPT_VERSION, chat_json, extract_corpus
from hackapizza.extract.schema import Menu, Rules, StrictModel, strict_json_schema, validate_evidence, salvage_menu, VALIDATION_VERSION
from hackapizza.llm import LLMResult, OpenAIGateway


MENU_FIXTURE = {"restaurant": "R", "planet": None, "chef": None, "metadata_quote": "R",
                "licences": [], "licences_complete": False, "dishes": [{
                    "name": "D", "quote": "D", "ingredients": [{"name": "A", "quantity": None,
                    "unit": None, "quote": "A"}], "techniques": [{"name": "T", "count": 1,
                    "quote": "T"}], "ingredients_complete": False, "techniques_complete": False,
                    "dietary_labels": []}]}
# Corpus fixtures: a one-word technique needs the manual, and a name seen once
# must be a list line, so the source lists "A" alone and names a two-word technique.
SECTION_TEXT = "R\nD\nA\nT U"
SECTION_FIXTURE = json.loads(json.dumps(MENU_FIXTURE))
SECTION_FIXTURE["dishes"][0]["techniques"][0].update(name="T U", quote="T U")


class FixtureGateway:
    config = {"default_chat_model": "fixture", "models": {"fixture": {"reasoning_effort": "minimal"}}}

    def __init__(self, value):
        self.value, self.requests = value, []

    def invoke(self, request, **kwargs):
        self.requests.append((request, kwargs))
        return LLMResult({"choices": [{"message": {"content": json.dumps(self.value)}}]},
                         {"cost_usd": "0.002154", "cache_hit": True, "incremental_cost_usd": "0"})


class ExtractionTests(unittest.TestCase):
    def test_native_schemas_require_all_fields_without_changing_local_defaults(self):
        def check(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    self.assertEqual(node["required"], list(node["properties"]))
                    self.assertIs(node["additionalProperties"], False)
                self.assertNotIn("default", node)
                self.assertNotIn("title", node)
                for value in node.values():
                    check(value)
            elif isinstance(node, list):
                for value in node:
                    check(value)

        for model in (Menu, Rules):
            before = model.model_json_schema()
            schema = strict_json_schema(model)
            check(schema)
            self.assertEqual(model.model_json_schema(), before)
        schema = strict_json_schema(Menu)
        self.assertEqual(schema["$defs"]["Technique"]["properties"]["count"]["minimum"], 1)
        self.assertEqual(schema["$defs"]["Ingredient"]["properties"]["quote"]["minLength"], 1)
        self.assertEqual(schema["$defs"]["Ingredient"]["properties"]["name"]["minLength"], 1)
        self.assertEqual(schema["$defs"]["Licence"]["properties"]["grade"]["minimum"], 0)
        quantity = schema["$defs"]["Ingredient"]["properties"]["quantity"]["anyOf"]
        self.assertIn({"type": "null"}, quantity)
        self.assertIn({"type": "number", "minimum": 0}, quantity)
        for field in ("planet", "chef"):
            self.assertIn({"type": "null"}, schema["properties"][field]["anyOf"])
        self.assertIn({"type": "null"}, schema["$defs"]["Ingredient"]["properties"]["unit"]["anyOf"])
        rules_schema = strict_json_schema(Rules)
        for field in ("grade", "amount", "unit"):
            self.assertIn({"type": "null"}, rules_schema["$defs"]["Rule"]["properties"][field]["anyOf"])
        self.assertNotIn({"type": "null"}, schema["$defs"]["Ingredient"]["properties"]["quote"].get("anyOf", []))
        self.assertEqual(schema["properties"]["dishes"]["items"], {"$ref": "#/$defs/Dish"})
        self.assertFalse(Menu(restaurant="R", metadata_quote="R").licences_complete)

    def test_native_schema_keeps_recursive_refs_and_property_names(self):
        class Node(StrictModel):
            title: str = "node"
            default: int = 1
            children: list["Node"] = Field(default_factory=list)

        schema = strict_json_schema(Node)
        node = schema["$defs"]["Node"]
        self.assertEqual(schema["$ref"], "#/$defs/Node")
        self.assertEqual(node["required"], ["title", "default", "children"])
        self.assertEqual(node["properties"]["children"]["items"], {"$ref": "#/$defs/Node"})
        self.assertNotIn("default", node["properties"]["default"])
        self.assertIs(node["additionalProperties"], False)

    def test_chat_json_schema_is_opt_in_and_keys_its_hash(self):
        gateway = FixtureGateway(MENU_FIXTURE)
        config = {"chat_model": "fixture", "run_id": "test"}
        chat_json(gateway, "system", "source", config=config, stage="query_plan")
        chat_json(gateway, "system", "source", config=config, stage="extract", schema=Menu)
        ordinary, structured = gateway.requests
        self.assertEqual(ordinary[0]["response_format"], {"type": "json_object"})
        self.assertEqual(ordinary[1]["config_hash"], digest(config))
        form = structured[0]["response_format"]
        self.assertEqual(form["type"], "json_schema")
        self.assertEqual(form["json_schema"]["name"], "hackapizza_menu")
        self.assertIs(form["json_schema"]["strict"], True)
        self.assertEqual(structured[1]["config_hash"], digest({**config, "schema_hash": digest(form["json_schema"]["schema"])}))
        self.assertNotIn("schema_hash", config)
        self.assertNotIn("temperature", structured[0])

    def test_recorded_null_quotes_and_zero_counts_are_rejected_and_sanitized(self):
        malformed = json.loads(json.dumps(SECTION_FIXTURE))
        dish = malformed["dishes"][0]
        dish["ingredients"][0]["quote"] = None
        dish["techniques"][0].update(quote=None, count=0)
        dish["ingredients"][0]["private fixture field"] = "private fixture value"
        with self.assertRaises(ValidationError):
            Menu.model_validate(malformed)
        gateway = FixtureGateway(malformed)
        manifest = {"documents": [{"source": "Menu/fixture.pdf", "source_sha256": "hash",
                                  "pages": [{"page": 1, "text": SECTION_TEXT}]}]}
        with tempfile.TemporaryDirectory() as directory:
            result = extract_corpus(manifest, {"d": 1}, gateway, Path(directory) / "extract.json")
        self.assertEqual(len(gateway.requests), 1)
        retained = result["menus"][0]["value"]["dishes"][0]
        # Malformed records are rejected per fact; the source section alone
        # still supports the names, with exact source evidence.
        self.assertEqual([(f["name"], f["quote"]) for f in retained["ingredients"]], [("A", "A")])
        self.assertEqual([(f["name"], f["count"]) for f in retained["techniques"]], [("T U", 1)])
        self.assertFalse(retained["ingredients_complete"])
        self.assertEqual(result["calls"][0]["cost_usd"], "0.002154")
        errors = [{"location": item["location"], "type": item["reason"]} for item in result["failures"]]
        self.assertIn({"location": ["dishes", 0, "ingredients", 0, "quote"], "type": "string_type"}, errors)
        self.assertIn({"location": ["dishes", 0, "techniques", 0, "quote"], "type": "string_type"}, errors)
        self.assertIn({"location": ["dishes", 0, "techniques", 0, "count"], "type": "greater_than_equal"}, errors)
        self.assertIn({"location": ["dishes", 0, "ingredients", 0, "<field>"], "type": "extra_forbidden"}, errors)
        self.assertNotIn("private fixture", json.dumps(result))
        self.assertEqual(result["failures"][0]["config_hash"], gateway.requests[0][1]["config_hash"])

    def test_valid_native_menu_replays_verified_disk_cache_offline(self):
        manifest = {"documents": [{"source": "Menu/fixture.pdf", "source_sha256": "hash",
                                  "pages": [{"page": 2, "text": SECTION_TEXT}]}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def no_transport(*args):
                self.fail("Offline extraction must not dispatch")
            gateway = OpenAIGateway(root / "cache", root / "ledger.sqlite", offline=True, transport=no_transport)
            capture = FixtureGateway(SECTION_FIXTURE)
            capture.config = gateway.config
            first = extract_corpus(manifest, {"d": 1}, capture, root / "first.json")
            request, kwargs = capture.requests[0]
            key = gateway.cache.key("chat/completions", request,
                                    {"config_hash": kwargs["config_hash"], "model_config": digest(gateway.config)})
            gateway.cache.put(key, {"response": {"choices": [{"message": {"content": json.dumps(SECTION_FIXTURE)}}]},
                                    "metadata": first["calls"][0]})
            cache_path = root / "cache" / (key + ".json")
            before = cache_path.read_bytes()
            replay = extract_corpus(manifest, {"d": 1}, gateway, root / "replay.json")
            self.assertEqual(cache_path.read_bytes(), before)
            self.assertFalse((root / "ledger.sqlite").exists())
        self.assertEqual(replay["failures"], [])
        self.assertEqual(replay["menus"], first["menus"])
        self.assertEqual(replay["menus"][0]["value"]["dishes"][0]["dish_id"], 1)
        self.assertEqual(replay["menus"][0]["evidence_locations"]["A"], [{"page": 2, "span": [4, 5]}])
        self.assertEqual(replay["calls"][0]["incremental_cost_usd"], "0")
        self.assertEqual(replay["config"]["prompt_version"], PROMPT_VERSION)
        self.assertEqual(replay["config"]["schema_hashes"]["Menu"], digest(request["response_format"]["json_schema"]["schema"]))

    def test_provider_quotes_never_become_evidence(self):
        invented = json.loads(json.dumps(SECTION_FIXTURE))
        invented["dishes"][0]["ingredients"][0]["quote"] = "fabricated A"
        invented["dishes"][0]["ingredients"].append({"name": "B", "quantity": None, "unit": None, "quote": "B"})
        gateway = FixtureGateway(invented)
        manifest = {"documents": [{"source": "Menu/fixture.pdf", "source_sha256": "hash",
                                  "pages": [{"page": 1, "text": SECTION_TEXT}]}]}
        with tempfile.TemporaryDirectory() as directory:
            result = extract_corpus(manifest, {"d": 1}, gateway, Path(directory) / "extract.json")
        retained = result["menus"][0]["value"]["dishes"][0]
        # A is in the dish section, so it is kept with the source span, never the invented quote.
        self.assertEqual([(f["name"], f["quote"]) for f in retained["ingredients"]], [("A", "A")])
        self.assertEqual(retained["ingredients"][0]["evidence"], [{"page": 1, "span": [4, 5], "text": "A"}])
        self.assertEqual(len(retained["techniques"]), 1)
        self.assertNotIn("fabricated", json.dumps(result["menus"]))
        self.assertEqual(result["rejection_counts"],
                         {"facts": {"term_not_in_vocabulary": 1}, "records": {}, "mentions": {}})
        self.assertEqual(result["failures"][0]["error_type"], "RejectedFact")
        self.assertEqual(len(result["calls"]), 1)

    def test_salvage_checks_ownership_identity_and_optional_values(self):
        raw = {"restaurant": "invented", "metadata_quote": "fabricated header", "chef": "C",
               "licences": [{"name": "Q", "grade": 3, "quote": "Q 3"}], "licences_complete": True,
               "dishes": [
                   {"name": "D", "quote": "D", "ingredients_complete": True, "ingredients": [
                       {"name": "A", "quote": "A", "quantity": 99, "unit": "g"},
                       {"name": "B", "quote": "B"}], "techniques_complete": True,
                    "techniques": [{"name": "T", "quote": "T", "count": 2}]},
                   {"name": "E", "quote": "invented E", "ingredients": [{"name": "B", "quote": "B"}]}]}
        source = "R C Q 3\nD\nIngredienti: A. Tecniche: T.\nE\nIngredienti: B."
        menu, rejected = salvage_menu(raw, source, {"d": 1, "e": 2})
        self.assertIsNone(menu.restaurant)
        self.assertIsNone(menu.chef)
        self.assertEqual(menu.licences, [])
        self.assertEqual(len(menu.dishes), 1)
        dish = menu.dishes[0]
        self.assertEqual([fact.name for fact in dish.ingredients], ["A"])
        self.assertIsNone(dish.ingredients[0].quantity)
        self.assertIsNone(dish.ingredients[0].unit)
        self.assertEqual(dish.techniques, [])
        self.assertFalse(dish.ingredients_complete)
        self.assertFalse(dish.techniques_complete)
        self.assertNotIn("fabricated", json.dumps(rejected))
        self.assertTrue(any(r["reason"] == "unsupported_dish_relationship" for r in rejected))

    def test_review_relationship_regressions_fail_closed(self):
        cases = [
            ("R Chef C. Guest X holds Q 3.\nD\nIngredienti: A.",
             {"metadata_quote": "R Chef C. Guest X holds Q 3.", "restaurant": "R", "chef": "C",
              "licences": [{"name": "Q", "grade": 3, "quote": "Chef C. Guest X holds Q 3."}],
              "dishes": [{"name": "D", "quote": "D"}]}, "licence"),
            ("R\nD\nIngredienti: A e B 3g.",
             {"restaurant": "R", "metadata_quote": "R", "dishes": [{"name": "D", "quote": "D",
              "ingredients_complete": True, "ingredients": [{"name": "A", "quote": "A e B 3g", "quantity": 3, "unit": "g"}]}]}, "quantity"),
            ("R\nD\nIngredienti: B. Il piatto E contiene A.\nE\nIngredienti: A.",
             {"restaurant": "R", "metadata_quote": "R", "dishes": [{"name": "D", "quote": "D",
              "ingredients_complete": True, "ingredients": [{"name": "A", "quote": "A"}]}]}, "ingredient"),
            ("R\nD\nIngredienti: basilico.\nE\nIngredienti: A.",
             {"restaurant": "R", "metadata_quote": "R", "dishes": [{"name": "D", "quote": "D",
              "ingredients_complete": True, "ingredients": [{"name": "A", "quote": "A"}]}]}, "ingredient"),
            ("R\nD\nIngredienti: SALE.\nE\nIngredienti: sale.",
             {"restaurant": "R", "metadata_quote": "R", "dishes": [{"name": "D", "quote": "D",
              "ingredients_complete": True, "ingredients": [{"name": "sale", "quote": "sale"}]}]}, "ingredient"),
            ("R\nD\nIngredienti: senza A. banana.",
             {"restaurant": "R", "metadata_quote": "R", "dishes": [{"name": "D", "quote": "D",
              "ingredients_complete": True, "ingredients": [{"name": "A", "quote": "A"}]}]}, "ingredient"),
            ("R\nD\nTecniche: T e doppia U.",
             {"restaurant": "R", "metadata_quote": "R", "dishes": [{"name": "D", "quote": "D",
              "techniques_complete": True, "techniques": [{"name": "T", "quote": "T e doppia U", "count": 2}]}]}, "technique")]
        for source, raw, kind in cases:
            with self.subTest(kind=kind, source=source):
                menu, rejected = salvage_menu(raw, source, {"d": 1} if kind in {"quantity", "technique", "licence"} else {"d": 1, "e": 2})
                self.assertTrue(rejected)
                if kind == "licence":
                    self.assertEqual(menu.licences, [])
                elif kind == "quantity":
                    self.assertEqual(menu.dishes[0].ingredients[0].name, "A")
                    self.assertIsNone(menu.dishes[0].ingredients[0].quantity)
                    self.assertIsNone(menu.dishes[0].ingredients[0].unit)
                    self.assertFalse(menu.dishes[0].ingredients_complete)
                else:
                    field = "ingredients" if kind == "ingredient" else "techniques"
                    self.assertEqual(getattr(menu.dishes[0], field), [])
                    self.assertFalse(getattr(menu.dishes[0], field + "_complete"))

    def test_negated_dietary_label_is_not_positive_evidence(self):
        raw = {"restaurant": "R", "metadata_quote": "R", "dishes": [
               {"name": "D", "quote": "D non vegano", "dietary_labels": ["vegano"]}]}
        menu, rejected = salvage_menu(raw, "R\nD\nD non vegano.", {"d": 1})
        self.assertEqual(menu.dishes[0].dietary_labels, [])
        self.assertEqual(rejected[0]["reason"], "unsupported_dietary_label")

    def test_punctuated_omitted_sibling_terminates_owned_evidence(self):
        raw = {"restaurant": "R", "metadata_quote": "R", "dishes": [
            {"name": "D", "quote": "D", "ingredients_complete": True,
             "ingredients": [{"name": "A", "quote": "A"}]}]}
        for heading in ("E:", "E.", "**E:**", "• E", "E —"):
            with self.subTest(heading=heading):
                source = f"R\nD\nIngredienti: B.\n{heading}\nDescrizione.\nIngredienti: A."
                menu, rejected = salvage_menu(raw, source, {"d": 1, "e": 2})
                self.assertEqual(menu.dishes[0].ingredients, [])
                self.assertFalse(menu.dishes[0].ingredients_complete)
                self.assertTrue(any(r["reason"] == "unsupported_dish_relationship" for r in rejected))
        raw["dishes"][0]["name"] = "E"
        raw["dishes"][0]["quote"] = "E"
        menu, rejected = salvage_menu(raw, "R\nD\nIngredienti: B.\nE:\nIngredienti: A.", {"d": 1, "e": 2})
        self.assertEqual(rejected, [])
        self.assertEqual(menu.dishes[0].ingredients[0].name, "A")
        self.assertFalse(menu.dishes[0].ingredients_complete)

    def test_header_roles_reject_guest_chef_and_person_planet(self):
        header = "Ristorante R. Chef C. Ospite X holds Q 3. Tutte le licenze: Q."
        raw = {"restaurant": "R", "metadata_quote": header, "chef": "X", "planet": "X",
               "licences": [{"name": "Q", "grade": 3, "quote": "X holds Q 3"}],
               "licences_complete": True, "dishes": [{"name": "D", "quote": "D"}]}
        menu, rejected = salvage_menu(raw, header + "\nD\nIngredienti: A.", {"d": 1})
        self.assertIsNone(menu.chef)
        self.assertIsNone(menu.planet)
        self.assertEqual(menu.licences, [])
        self.assertFalse(menu.licences_complete)
        self.assertIn({"location": ["chef"], "reason": "unsupported_metadata"}, rejected)
        self.assertIn({"location": ["planet"], "reason": "unsupported_metadata"}, rejected)
        for header, chef in (("Ristorante R. Chef C viene dal pianeta P.", None),
                             ("Ristorante R. Ospite X sul pianeta P. Chef C.", "C")):
            with self.subTest(header=header):
                menu, _ = salvage_menu({**raw, "metadata_quote": header, "chef": "C", "planet": "P"},
                                      header + "\nD", {"d": 1})
                self.assertEqual(menu.chef, chef)
                self.assertIsNone(menu.planet)

    def test_direct_menu_role_and_restaurant_planet_bindings_survive(self):
        for header in ("Ristorante R. Chef: C. Pianeta: P.",
                       "Ristorante R sul pianeta P. Chef C.",
                       "R. Chef C. Pianeta P.",
                       "R. R Chef C. R sul pianeta P."):
            with self.subTest(header=header):
                raw = {"restaurant": "R", "metadata_quote": header, "chef": "C", "planet": "P",
                       "dishes": [{"name": "D", "quote": "D"}]}
                menu, rejected = salvage_menu(raw, header + "\nD", {"d": 1})
                self.assertEqual(rejected, [])
                self.assertEqual(menu.chef, "C")
                self.assertEqual(menu.planet, "P")

    def test_metadata_role_suffixes_fail_closed_for_full_and_selected_quotes(self):
        for role in ("Chef X", "R Chef X"):
            for suffix in (", ospite", " (ospite)", ",\nospite", " (guest)",
                           ", invitato", " di passaggio", ", ruolo da definire"):
                header = f"R. Chef C. {role}{suffix}. X holds Q 3."
                for quote in (header, role):
                    with self.subTest(role=role, suffix=suffix, quote=quote):
                        raw = {"restaurant": "R", "chef": "X", "metadata_quote": quote,
                               "licences": [{"name": "Q", "grade": 3, "quote": "X holds Q 3"}],
                               "licences_complete": True, "dishes": [{"name": "D", "quote": "D"}]}
                        menu, rejected = salvage_menu(raw, header + "\nD", {"d": 1})
                        self.assertIsNone(menu.chef)
                        self.assertEqual(menu.licences, [])
                        self.assertFalse(menu.licences_complete)
                        self.assertIn({"location": ["chef"], "reason": "unsupported_metadata"}, rejected)
                        self.assertIn({"location": ["licences", 0],
                                       "reason": "unsupported_holder_or_grade"}, rejected)
        for role in ("Pianeta P", "R sul pianeta P", "Ristorante R sul pianeta P"):
            for suffix in (", origine dell’ospite", " (origine ospite)", ",\norigine ospite",
                           ", provenienza del visitatore", ", da confermare"):
                header = f"R. Chef C. {role}{suffix}."
                for quote in (header, role):
                    with self.subTest(role=role, suffix=suffix, quote=quote):
                        raw = {"restaurant": "R", "planet": "P", "metadata_quote": quote,
                               "dishes": [{"name": "D", "quote": "D"}]}
                        menu, rejected = salvage_menu(raw, header + "\nD", {"d": 1})
                        self.assertIsNone(menu.planet)
                        self.assertIn({"location": ["planet"], "reason": "unsupported_metadata"}, rejected)

    def test_restaurant_title_cannot_hide_unexplained_role_suffix(self):
        for header in ("R Chef X, ospite.", "Ristorante R, ospite.",
                       "Ristorante R sul pianeta P, origine dell’ospite."):
            with self.subTest(header=header):
                raw = {"restaurant": "R", "chef": "X", "planet": "P", "metadata_quote": header,
                       "dishes": [{"name": "D", "quote": "D"}]}
                menu, _ = salvage_menu(raw, header + "\nD", {"d": 1})
                self.assertIsNone(menu.restaurant)
                self.assertIsNone(menu.chef)
                self.assertIsNone(menu.planet)

    def test_selected_metadata_quote_cannot_remove_source_role_context(self):
        for prefix in ("Ospite ", "Ospite\n", "Non è vero che ", "Se "):
            with self.subTest(prefix=prefix):
                header = f"R. Chef C. {prefix}Chef X holds Q 3."
                raw = {"restaurant": "R", "metadata_quote": "Chef X", "chef": "X",
                       "licences": [{"name": "Q", "grade": 3, "quote": "X holds Q 3"}],
                       "licences_complete": True, "dishes": [{"name": "D", "quote": "D"}]}
                menu, _ = salvage_menu(raw, header + "\nD\nIngredienti: A.", {"d": 1})
                self.assertIsNone(menu.chef)
                self.assertEqual(menu.licences, [])
                self.assertFalse(menu.licences_complete)
        for separator in (" ", "\n"):
            with self.subTest(separator=separator):
                raw = {"restaurant": "P", "planet": "P", "metadata_quote": "Pianeta P",
                       "dishes": [{"name": "D", "quote": "D"}]}
                menu, _ = salvage_menu(raw, f"R. Chef C. Origine ospite:{separator}Pianeta P.\nD", {"d": 1})
                self.assertIsNone(menu.restaurant)
                self.assertIsNone(menu.planet)

    def test_repeated_metadata_quote_with_conflicting_role_context_is_unknown(self):
        raw = {"restaurant": "R", "metadata_quote": "Chef X", "chef": "X",
               "dishes": [{"name": "D", "quote": "D"}]}
        menu, _ = salvage_menu(raw, "R. Chef X. Ospite Chef X.\nD", {"d": 1})
        self.assertIsNone(menu.chef)

    def test_licence_quote_cannot_remove_negative_or_hypothetical_source_context(self):
        for clause in ("Non è vero che C possiede Q 3", "Non è vero che\nC possiede Q 3",
                       "Se C possiede Q 3", "C possiede Q 3 solo per ipotesi",
                       "It is not true that C possiede Q 3"):
            with self.subTest(clause=clause):
                raw = {"restaurant": "R", "chef": "C", "metadata_quote": "R. Chef C.",
                       "licences": [{"name": "Q", "grade": 3, "quote": "C possiede Q 3"}],
                       "dishes": [{"name": "D", "quote": "D"}]}
                menu, rejected = salvage_menu(raw, f"R. Chef C. {clause}.\nD", {"d": 1})
                self.assertEqual(menu.chef, "C")
                self.assertEqual(menu.licences, [])
                self.assertIn({"location": ["licences", 0], "reason": "unsupported_holder_or_grade"}, rejected)
        menu, rejected = salvage_menu(raw, "R. Chef C. C possiede Q 3.\nD", {"d": 1})
        self.assertEqual(rejected, [])
        self.assertEqual(menu.licences[0].grade, 3)

    def test_provider_list_flags_never_prove_exhaustive_source_coverage(self):
        for length in (0, 1, 2):
            with self.subTest(length=length):
                raw = {"restaurant": "R", "metadata_quote": "R", "dishes": [
                    {"name": "D", "quote": "D", "ingredients_complete": True, "techniques_complete": True,
                     "ingredients": [{"name": name, "quote": name} for name in ("A", "B")[:length]],
                     "techniques": [{"name": name, "quote": name} for name in ("T", "U")[:length]]}]}
                menu, rejected = salvage_menu(raw, "R\nD\nIngredienti: A, B. Tecniche: T, U.", {"d": 1})
                self.assertEqual(rejected, [])
                self.assertEqual(len(menu.dishes[0].ingredients), length)
                self.assertEqual(len(menu.dishes[0].techniques), length)
                self.assertFalse(menu.dishes[0].ingredients_complete)
                self.assertFalse(menu.dishes[0].techniques_complete)

    def test_exhaustive_licence_heading_does_not_prove_returned_list_coverage(self):
        header = "R. Chef C. Tutte le licenze di C: Q 3, Z 2. C holds Q 3. C holds Z 2."
        for length in (0, 1, 2):
            with self.subTest(length=length):
                raw = {"restaurant": "R", "chef": "C", "metadata_quote": "R. Chef C.",
                       "licences_complete": True,
                       "licences": [{"name": name, "grade": grade, "quote": f"C holds {name} {grade}"}
                                    for name, grade in [("Q", 3), ("Z", 2)][:length]],
                       "dishes": [{"name": "D", "quote": "D"}]}
                menu, rejected = salvage_menu(raw, header + "\nD", {"d": 1})
                self.assertEqual(rejected, [])
                self.assertEqual(len(menu.licences), length)
                self.assertFalse(menu.licences_complete)

    def test_duplicate_canonical_dish_fragments_cannot_claim_complete_lists(self):
        first = {"name": "D", "quote": "D", "ingredients_complete": True, "techniques_complete": True,
                 "ingredients": [{"name": "A", "quote": "A"}], "techniques": [{"name": "T", "quote": "T"}]}
        second = {"name": "d", "quote": "D", "ingredients_complete": True, "techniques_complete": True,
                  "ingredients": [{"name": "B", "quote": "B"}], "techniques": [{"name": "U", "quote": "U"}]}
        for dishes in ([first, second], [second, first]):
            with self.subTest(first=dishes[0]["name"]):
                menu, rejected = salvage_menu({"restaurant": "R", "metadata_quote": "R", "dishes": dishes},
                    "R\nD\nIngredienti: A, B. Tecniche: T, U.", {"d": 1})
                self.assertEqual(len(menu.dishes), 1)
                self.assertEqual(len(menu.dishes[0].ingredients), 1)
                self.assertFalse(menu.dishes[0].ingredients_complete)
                self.assertFalse(menu.dishes[0].techniques_complete)
                self.assertTrue(any(r["reason"] == "duplicate_dish_identity" for r in rejected))

    def test_repeated_quote_locations_include_owning_dish(self):
        source = "R\nE\nIngredienti: A.\nD\nIngredienti: A."
        raw = {"restaurant": "R", "metadata_quote": "R", "dishes": [
            {"name": "D", "quote": "D", "ingredients": [{"name": "A", "quote": "A"}]}]}
        manifest = {"documents": [{"source": "Menu/fixture.pdf", "source_sha256": "hash",
                                  "pages": [{"page": 1, "text": source}]}]}
        with tempfile.TemporaryDirectory() as directory:
            result = extract_corpus(manifest, {"d": 1, "e": 2}, FixtureGateway(raw), Path(directory) / "extract.json")
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["menus"][0]["value"]["dishes"][0]["ingredients"][0]["name"], "A")
        self.assertEqual(result["menus"][0]["evidence_locations"]["A"], [
            {"page": 1, "span": [source.index("A"), source.index("A") + 1]},
            {"page": 1, "span": [source.rindex("A"), source.rindex("A") + 1]}])

    def test_owned_cross_page_quote_survives_same_page_sibling_occurrence(self):
        pages = [{"page": 1, "text": "R\nE\nIngredienti: A\nB.\nD\nIngredienti: A"},
                 {"page": 2, "text": "B."}]
        source = "\n".join(page["text"] for page in pages)
        quote = "A\nB"
        raw = {"restaurant": "R", "metadata_quote": "R", "dishes": [
            {"name": "D", "quote": "D", "ingredients": [{"name": "A B", "quote": quote}]}]}
        manifest = {"documents": [{"source": "Menu/fixture.pdf", "source_sha256": "hash", "pages": pages}]}
        with tempfile.TemporaryDirectory() as directory:
            result = extract_corpus(manifest, {"d": 1, "e": 2}, FixtureGateway(raw), Path(directory) / "extract.json")
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["menus"][0]["evidence_locations"][quote], [
            {"page": 1, "span": [source.index(quote), source.index(quote) + len(quote)]},
            {"document_span": [source.rindex(quote), source.rindex(quote) + len(quote)]}])

    def test_positive_direct_numeric_and_holder_relationships(self):
        raw = {"metadata_quote": "R. Chef C. C holds Q 3", "restaurant": "R", "chef": "C",
               "licences": [{"name": "Q", "grade": 3, "quote": "C holds Q 3"}],
               "dishes": [{"name": "D", "quote": "D", "ingredients_complete": True,
               "ingredients": [{"name": "A", "quote": "A 3g", "quantity": 3, "unit": "g"}],
               "techniques": [{"name": "T", "quote": "doppia T", "count": 2}]}]}
        menu, rejected = salvage_menu(raw, "R. Chef C. C holds Q 3\nD\nIngredienti: A 3g. Tecniche: doppia T.", {"d": 1})
        self.assertEqual(rejected, [])
        self.assertEqual(menu.licences[0].grade, 3)
        self.assertEqual(menu.dishes[0].ingredients[0].quantity, 3)
        self.assertEqual(menu.dishes[0].techniques[0].count, 2)

    def test_extra_fields_reject_record_structure_and_descendants(self):
        raw = json.loads(json.dumps(MENU_FIXTURE))
        raw["private field"] = "private value"
        menu, rejected = salvage_menu(raw, "R D A T", {"d": 1})
        self.assertEqual(menu.dishes, [])
        self.assertEqual(rejected, [{"location": ["<field>"], "reason": "extra_forbidden"}])
        del raw["private field"]
        raw["dishes"][0]["private field"] = "private value"
        menu, rejected = salvage_menu(raw, "R D A T", {"d": 1})
        self.assertEqual(menu.dishes, [])
        self.assertEqual(rejected, [{"location": ["dishes", 0, "<field>"], "reason": "extra_forbidden"}])
        self.assertNotIn("private", json.dumps(rejected))

    def test_invalid_optional_quantity_preserves_use_and_holder_must_be_explicit(self):
        raw = {"metadata_quote": "R C Q 3", "restaurant": "R", "chef": "C",
               "licences": [{"name": "Q", "grade": 3, "quote": "Q 3"}],
               "dishes": [{"name": "D", "quote": "D", "ingredients_complete": True,
                           "ingredients": [{"name": "A", "quote": "A", "quantity": "invalid", "unit": "g"}]}]}
        menu, rejected = salvage_menu(raw, "R C Q 3\nD\nIngredienti: A.", {"d": 1})
        self.assertEqual(menu.licences, [])
        self.assertEqual(menu.dishes[0].ingredients[0].name, "A")
        self.assertIsNone(menu.dishes[0].ingredients[0].quantity)
        self.assertIsNone(menu.dishes[0].ingredients[0].unit)
        self.assertFalse(menu.dishes[0].ingredients_complete)
        self.assertTrue(any(r["location"][-1] == "quantity" for r in rejected))

    def test_name_only_quotes_do_not_hide_absence_and_omitted_sibling(self):
        raw = {"metadata_quote": "R", "restaurant": "R", "dishes": [{"name": "D", "quote": "D",
               "ingredients_complete": True, "ingredients": [{"name": "A", "quote": "A"},
               {"name": "B", "quote": "B"}]}]}
        menu, _ = salvage_menu(raw, "R\nD\nIngredienti: senza A.\nE\nIngredienti: B.", {"d": 1, "e": 2})
        self.assertEqual(menu.dishes[0].ingredients, [])
        self.assertFalse(menu.dishes[0].ingredients_complete)

    def test_standalone_heading_survives_narrative_name_repeat(self):
        raw = {"metadata_quote": "R", "restaurant": "R", "dishes": [{"name": "D", "quote": "D",
               "ingredients_complete": True, "ingredients": [{"name": "A", "quote": "A"}]}]}
        menu, rejected = salvage_menu(raw, "R\nD\nIngredienti: A. Il D viene servito.", {"d": 1})
        self.assertEqual(rejected, [])
        self.assertEqual(menu.dishes[0].ingredients[0].name, "A")
        self.assertFalse(menu.dishes[0].ingredients_complete)

    def test_cached_partial_response_replay_is_deterministic_and_free(self):
        from unittest.mock import patch
        raw = json.loads(json.dumps(SECTION_FIXTURE))
        raw["metadata_quote"] = "fabricated header"
        raw["dishes"][0]["ingredients"].append({"name": "secret-value", "quote": None})
        manifest = {"documents": [{"source": "Menu/fixture.pdf", "source_sha256": "hash",
                                  "pages": [{"page": 1, "text": SECTION_TEXT}]}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gateway = OpenAIGateway(root / "cache", root / "ledger.sqlite", offline=True,
                                  transport=lambda *args: self.fail("Offline dispatch"))
            capture = FixtureGateway(raw)
            capture.config = gateway.config
            first = extract_corpus(manifest, {"d": 1}, capture, root / "first.json")
            request, kwargs = capture.requests[0]
            key = gateway.cache.key("chat/completions", request,
                  {"config_hash": kwargs["config_hash"], "model_config": digest(gateway.config)})
            gateway.cache.put(key, {"response": {"choices": [{"message": {"content": json.dumps(raw)}}]},
                                    "metadata": first["calls"][0]})
            cache_before = (root / "cache" / (key + ".json")).read_bytes()
            def environment_get(key, default=None):
                if key == "OPENAI_API_KEY":
                    raise AssertionError("Credential read")
                return default
            with patch("hackapizza.llm.os.environ.get", side_effect=environment_get):
                a = extract_corpus(manifest, {"d": 1}, gateway, root / "a.json")
                b = extract_corpus(manifest, {"d": 1}, gateway, root / "b.json")
            self.assertEqual(a, b)
            self.assertEqual(cache_before, (root / "cache" / (key + ".json")).read_bytes())
            self.assertFalse((root / "ledger.sqlite").exists())
        self.assertEqual(a["validation_version"], VALIDATION_VERSION)
        # Metadata is bound from the source header; the fabricated provider quote is not evidence.
        self.assertEqual(a["menus"][0]["value"]["restaurant"], "R")
        self.assertNotIn("fabricated", json.dumps(a["menus"]))
        self.assertEqual(a["calls"][0]["incremental_cost_usd"], "0")
        self.assertNotIn("secret-value", json.dumps(a["failures"]))

    def test_missing_lists_are_unknown_and_spans_are_checked(self):
        menu = Menu(restaurant="R", metadata_quote="R", dishes=[{"name": "D", "quote": "D"}])
        self.assertFalse(menu.dishes[0].ingredients_complete)
        validate_evidence(menu, "R D")
        with self.assertRaises(ValueError):
            validate_evidence(menu, "different text")

    def test_invalid_grade_and_unknown_schema_fields(self):
        with self.assertRaises(ValueError):
            Menu(restaurant="R", metadata_quote="R", licences=[{"name": "Q", "grade": -1, "quote": "Q"}])
        with self.assertRaises(ValueError):
            Menu(restaurant="R", metadata_quote="R", invented=True)

    def test_rule_coverage_requires_its_own_exact_source_quote(self):
        from hackapizza.extract.schema import Rules
        rules = Rules.model_validate({"rules": [], "coverage": [{"kind": "ingredient_limit", "subject": "A", "quote": "All limits for A"}]})
        validate_evidence(rules, "All limits for A")
        with self.assertRaises(ValueError):
            validate_evidence(rules, "A max 3g")

    def test_extraction_preserves_canonical_universe_and_rule_locations(self):
        import json
        import tempfile
        from pathlib import Path
        from hackapizza.extract.pipeline import extract_corpus
        from hackapizza.llm import LLMResult

        class Gateway:
            config = {"default_chat_model": "fixture", "models": {"fixture": {"reasoning_effort": "minimal"}}}

            def invoke(self, request, **kwargs):
                self.request = request
                value = {"rules": [{"kind": "ingredient_limit", "subject": "A", "value": "dish", "grade": None, "amount": 3, "unit": "g", "quote": "A max 3g"}], "coverage": [{"kind": "ingredient_limit", "subject": "A", "quote": "All limits for A"}]}
                return LLMResult({"choices": [{"message": {"content": json.dumps(value)}}]}, {"cost_usd": "0", "cache_hit": True})

        manifest = {"distance_source_sha256": "matrixhash", "documents": [{"source": "manual.pdf", "source_sha256": "rulehash", "pages": [{"page": 4, "text": "A max 3g. All limits for A"}]}]}
        gateway = Gateway()
        with tempfile.TemporaryDirectory() as directory:
            result = extract_corpus(manifest, {"missing": 3}, gateway, Path(directory) / "extraction.json")
        self.assertEqual(result["failures"], [])
        self.assertEqual(gateway.request["response_format"]["json_schema"]["name"], "hackapizza_rules")
        self.assertEqual(gateway.request["response_format"]["json_schema"]["schema"], strict_json_schema(Rules))
        self.assertEqual(result["canonical_dishes"], {"missing": 3})
        self.assertEqual(result["rules"][0]["evidence_locations"]["A max 3g"], [{"page": 4, "span": [0, 8]}])
        self.assertEqual(result["distance_source"]["source_sha256"], "matrixhash")
