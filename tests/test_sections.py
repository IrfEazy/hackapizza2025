import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from hackapizza.extract.pipeline import extract_corpus
from hackapizza.extract.rules import salvage_rules
from hackapizza.extract.schema import Licence
from hackapizza.extract.sections import (build_vocabulary, dish_title, fold, legend_orders, licence_from_header,
                                         manual_licences, manual_techniques, segment, validate_menu)
from hackapizza.llm import LLMResult
from hackapizza.qa.plan import QueryPlan, execute_plan
from hackapizza.qa.repair import planner_catalogue
from hackapizza.store.sqlite import build_store, connect_readonly, inventory

MANUAL = """Capitolo 1
Psionica (P)
Livello I: lettura
Quantistica (Q)
Livello n: stati
Capitolo 3
Marinatura
La marinatura spaziale.
Marinatura Temporale Sincronizzata
Come funziona: sfrutta una bolla temporale.
Citati: Uova di Fenice, Pane di Luce, Salsa e Salsa.
"""

MENU = """Ristorante Prova
Chef Ada. La sua abilità Psionica (licenza Psionica IV) e la Quantistica 7.
Menu
Pizza Cosmica
Un viaggio con Carne di Drago e Uova di
Fenice, cotte con la Marinatura Temporale
Sincronizzata.
Il nostro
Pizza Cosmica
 è unico.
Cosmic Harmony Infusion
Servito senza Carne di Drago ma con Pane di Luce e una salsa.
Ingredienti
Baccacedro
"""

MAPPING = {"pizza cosmica": 1, "cosmic harmony": 2, "cosmic harmony infusion": 3, "piatto assente": 4}


def candidates(*pairs):
    return [(kind, name) for kind, name in pairs]


VOCABULARY_CANDIDATES = candidates(
    ("ingredient", "Carne di Drago"), ("ingredient", "Uova di Fenice"), ("ingredient", "Fenice"),
    ("ingredient", "Pane di Luce"), ("ingredient", "Baccacedro"), ("ingredient", "Salsa"),
    ("ingredient", "Cosmic Harmony"), ("ingredient", "Tecniche"), ("ingredient", "Invented Thing"),
    ("technique", "Marinatura Temporale Sincronizzata"), ("ingredient", "Marinatura Temporale Sincronizzata"))


def vocabulary(menu=MENU):
    return build_vocabulary(VOCABULARY_CANDIDATES, {"Menu/prova.pdf": menu, "Misc/Manuale.pdf": MANUAL}, MAPPING)


# Verbatim excerpts of the menus: two list dishes, the one with the misspelled heading, one prose dish.
STEAM = "Cottura a Vapore con Flusso di Particelle Isoarmoniche"
PULSE = "Ebollizione Magneto-Cinetica Pulsante"
LIST_MENU = """Menu
L'Estasi Cosmica di Nova
Ingredienti
Polvere di Pulsar
Foglie di Mandragora
Carne di Balena spaziale
Pane di Luce
Granuli di Nebbia Arcobaleno
Funghi Orbitali
Sale Temporale
Tecniche
Cottura a Vapore con Flusso di Particelle Isoarmoniche
Sinfonia Cosmica di Luminiscenze e Contrasti
Ingredienti
Uova di Fenice
Carne di Drago
Carne di Kraken
Amido di Stellarion
Riso di Cassandra
Spezie Melange
Slurm
Tecniche
Ebollizione Magneto-Cinetica Pulsante
Grigliatura Eletro-Molecolare a Spaziatura Variabile
Sinfonia Cosmica di Terracotta
Ingredienti
Polvere di Crononite
Radici di Gravità
Foglie di Mandragora
Plasma Vitale
Sale Temporale
Techniques
Amalgamazione Sintetica Molecolare
Incisione Elettromagnetica Plasmica
Sferificazione Filamentare a Molecole Vibrazionali
Impasto Gravitazionale Vorticoso
Galassia di Sapore Interdimensionale
Un antipasto di Cristalli di Memoria in Cottura a Vapore con Flusso di Particelle Isoarmoniche,
"""
LIST_MAPPING = {"l'estasi cosmica di nova": 1, "sinfonia cosmica di luminiscenze e contrasti": 2,
                "sinfonia cosmica di terracotta": 3, "galassia di sapore interdimensionale": 4}


def list_vocabulary():
    """Every excerpt line proposed by its list's kind, as the provider would."""
    proposed, kind = [("ingredient", "Cristalli di Memoria")], None
    for line in LIST_MENU.splitlines():
        if line in {"Ingredienti", "Tecniche", "Techniques"}:
            kind = "ingredient" if line == "Ingredienti" else "technique"
        elif line.lower() in LIST_MAPPING:
            kind = None
        elif kind:
            proposed.append((kind, line))
    return build_vocabulary(proposed, {"Menu/elenchi.pdf": LIST_MENU}, LIST_MAPPING)


class ListCompletenessTests(unittest.TestCase):
    def flags(self, text):
        menu, _, diagnostics = validate_menu(None, text, LIST_MAPPING, list_vocabulary())
        return ({d.dish_id: (d.ingredients_complete, d.techniques_complete) for d in menu.dishes},
                diagnostics["incomplete_lists"], menu)

    def test_explicit_lists_are_complete_and_prose_is_not(self):
        flags, incomplete, menu = self.flags(LIST_MENU)
        self.assertEqual(flags, {1: (True, True), 2: (True, True), 3: (True, True), 4: (False, False)})
        self.assertEqual(incomplete, {"ingredients.no_list_block": 1, "techniques.no_list_block": 1})
        self.assertEqual(len(menu.dishes[2].techniques), 4)

        extraction = {"canonical_dishes": LIST_MAPPING, "rules": [], "menus": [
            {"source": "Menu/elenchi.pdf", "source_sha256": "h", "value": menu.model_dump()}]}
        with tempfile.TemporaryDirectory() as directory:
            build_store(extraction, {}, Path(directory) / "store.sqlite", mapping=LIST_MAPPING)
            with connect_readonly(Path(directory) / "store.sqlite") as db:
                only = execute_plan(db, QueryPlan.model_validate({"supported": True, "root": {
                    "kind": "condition", "condition": {"field": "technique", "operator": "only", "values": [STEAM]}}}))
        self.assertEqual(only["ids"], [1])
        self.assertEqual(only["excluded_ids"], [2, 3])
        self.assertEqual(only["unresolved_ids"], [4])

    def test_a_list_not_fully_accounted_for_stays_incomplete(self):
        cases = {
            "unmatched_line": (PULSE, PULSE.replace(" ", "\n", 1)),  # broken by the layout
            "duplicate_line": (PULSE, PULSE + "\n" + PULSE),
            "repeated_list_heading": (PULSE, PULSE + "\nTecniche\n" + PULSE),
            "empty_list": (PULSE + "\nGrigliatura Eletro-Molecolare a Spaziatura Variabile", ""),
        }
        for reason, (old, new) in cases.items():
            with self.subTest(reason=reason):
                flags, incomplete, _ = self.flags(LIST_MENU.replace(old, new))
                self.assertEqual(flags[2], (True, False))
                self.assertEqual(incomplete[f"techniques.{reason}"], 1)

    def with_prose(self, sentence):
        heading = "Sinfonia Cosmica di Luminiscenze e Contrasti\n"
        return self.flags(LIST_MENU.replace(heading, heading + sentence + "\n"))

    def test_a_fact_outside_the_list_leaves_it_incomplete(self):
        flags, incomplete, _ = self.with_prose("Servito con Pane di Luce.")
        self.assertEqual(flags[2], (False, True))
        self.assertEqual(incomplete.get("ingredients.fact_outside_list"), 1)
        flags, _, _ = self.with_prose("Servito senza Pane di Luce.")
        self.assertEqual(flags[2], (True, True))

    def test_a_hedged_mention_outside_the_list_leaves_it_incomplete_and_unknown(self):
        flags, incomplete, menu = self.with_prose("Può contenere Pane di Luce.")
        self.assertEqual(flags[2], (False, True))
        self.assertEqual(incomplete.get("ingredients.hedged_mention"), 1)
        extraction = {"canonical_dishes": LIST_MAPPING, "rules": [], "menus": [
            {"source": "Menu/elenchi.pdf", "source_sha256": "h", "value": menu.model_dump()}]}
        with tempfile.TemporaryDirectory() as directory:
            build_store(extraction, {}, Path(directory) / "store.sqlite", mapping=LIST_MAPPING)
            with connect_readonly(Path(directory) / "store.sqlite") as db:
                has = execute_plan(db, QueryPlan.model_validate({"supported": True, "root": {
                    "kind": "condition", "condition": {"field": "ingredient", "operator": "has",
                                                       "values": ["Pane di Luce"]}}}))
        self.assertIn(2, has["unresolved_ids"])


class FoldTests(unittest.TestCase):
    def test_fold_normalizes_apostrophes_wraps_hyphenation_and_keeps_offsets(self):
        text = "Nell’Etere\n  di Luce, profonda-\nmente Magneto-\nCinetica é"
        folded = fold(text)
        self.assertEqual(folded.text, "nell'etere di luce, profondamente magneto-cinetica é")
        start = folded.text.index("profondamente")
        self.assertEqual(text[slice(*folded.original(start, start + len("profondamente")))], "profonda-\nmente")
        start = folded.text.index("é")
        self.assertEqual(text[slice(*folded.original(start, start + 1))], "é")


class SegmentationTests(unittest.TestCase):
    def test_headings_wraps_repeats_and_overlaps_are_deterministic(self):
        text = ("Header\nAlba dell’Eterno\nUno.\nIl\nAlba dell'Eterno\n, ripetuto.\n"
                "Cosmic Harmony Infusion\nDue.\nPiatto Molto Lungo con\nNome Spezzato\nTre.\n"
                "Alba dell'Eterno\nQuattro.\nPiatto - Sottotitolo\nCinque.")
        mapping = {"alba dell'eterno": 1, "cosmic harmony": 2, "cosmic harmony infusion": 3,
                   "piatto molto lungo con nome spezzato": 4, "piatto": 5}
        result = segment(text, mapping)
        self.assertEqual([section.dish_id for section in result.sections], [1, 3, 4, 5])
        self.assertEqual(result.diagnostics["repeated_headings"], 1)
        self.assertGreaterEqual(result.diagnostics["overlap_suppressed"], 1)
        self.assertEqual(text[:result.header_end], "Header\n")
        first, _, long_name, _ = result.sections
        # The inline repeat and the later repeated heading stay inside the first section.
        self.assertIn("ripetuto", text[first.start:first.end])
        self.assertIn("Quattro", text[long_name.start:long_name.end])
        self.assertEqual(text[long_name.start:long_name.heading_end], "Piatto Molto Lungo con\nNome Spezzato")

    def test_hyphenated_heading_and_inline_fallback(self):
        result = segment("Intro\nAstro-\nRisotto Nobile\nTesto.", {"astro-risotto nobile": 7})
        self.assertEqual([s.dish_id for s in result.sections], [7])
        result = segment("R D A T D2 E E", {"d": 1, "e": 2})
        self.assertTrue(result.diagnostics["inline_fallback"])
        self.assertEqual(result.diagnostics["ambiguous_inline_names"], 1)
        self.assertEqual([s.dish_id for s in result.sections], [1])


class VocabularyTests(unittest.TestCase):
    def test_manual_headings_and_licence_categories(self):
        self.assertEqual(manual_techniques(MANUAL), ["Marinatura Temporale Sincronizzata"])
        self.assertEqual(manual_licences(MANUAL), {
            "psionica": {"name": "Psionica", "abbreviation": "p", "aliases": []},
            "quantistica": {"name": "Quantistica", "abbreviation": "q", "aliases": []}})

    def test_only_source_verified_specific_terms_enter_the_gazetteer(self):
        result = vocabulary()
        self.assertEqual({term: value["kind"] for term, value in result.terms.items()}, {
            "carne di drago": "ingredient", "uova di fenice": "ingredient", "pane di luce": "ingredient",
            "baccacedro": "ingredient", "salsa": "ingredient", "marinatura temporale sincronizzata": "technique"})
        self.assertEqual(result.terms["marinatura temporale sincronizzata"]["origins"], ["manual", "provider"])
        # "Fenice" occurs mostly inside "Uova di Fenice", so it is only a fragment.
        self.assertEqual(dict(result.exclusions), {"dish_name": 1, "structural_label": 1, "not_in_source": 1,
                                                   "fragment": 1})
        self.assertNotIn("Invented", json.dumps(result.export()))

    def test_tied_provider_kinds_are_excluded(self):
        result = build_vocabulary(candidates(("ingredient", "Polvere di Luna"), ("technique", "Polvere di Luna")),
                                  {"Menu/x.pdf": "Polvere di Luna"}, {"x": 1})
        self.assertEqual(result.terms, {})
        self.assertEqual(result.exclusions["ambiguous_kind"], 1)


class SectionFactTests(unittest.TestCase):
    def test_gazetteer_facts_are_section_local_boundary_aware_and_negation_aware(self):
        raw = {"restaurant": "Ristorante Prova", "metadata_quote": "Ristorante Prova", "licences": [],
               "dishes": [{"name": "Pizza Cosmica", "quote": "Pizza Cosmica", "ingredients": [
                   {"name": "Pane di Luce", "quantity": None, "unit": None, "quote": "Pane di Luce"},
                   {"name": "Invented Thing", "quantity": None, "unit": None, "quote": "x"},
                   {"name": "Marinatura Temporale Sincronizzata", "quantity": None, "unit": None, "quote": "x"}]},
                   {"name": "Cosmic Harmony Infusion", "quote": "x", "ingredients": [
                       {"name": "Carne di Drago", "quantity": None, "unit": None, "quote": "Carne di Drago"}]},
                   {"name": "Unknown dish", "quote": "x"},
                   {"name": "Piatto Assente", "quote": "x"}]}
        menu, rejected, diagnostics = validate_menu(raw, MENU, MAPPING, vocabulary())
        pizza, infusion = menu.dishes
        self.assertEqual((pizza.dish_id, infusion.dish_id), (1, 3))
        self.assertEqual([f.name for f in pizza.ingredients], ["Carne di Drago", "Uova di Fenice"])
        self.assertEqual(pizza.ingredients[1].quote, "Uova di\nFenice")
        self.assertEqual([f.name for f in pizza.techniques], ["Marinatura Temporale Sincronizzata"])
        self.assertFalse(pizza.ingredients[0].proposed)
        # Negated mention, lowercase generic word and sibling facts are not uses.
        self.assertEqual([f.name for f in infusion.ingredients], ["Pane di Luce", "Baccacedro"])
        self.assertEqual(diagnostics["rejected_mentions"], {"negated_mention": 1})
        reasons = {tuple(item["location"]): item["reason"] for item in rejected}
        self.assertEqual(reasons[("dishes", 0, "ingredients", 0)], "not_in_dish_section")
        self.assertEqual(reasons[("dishes", 0, "ingredients", 1)], "term_not_in_vocabulary")
        self.assertEqual(reasons[("dishes", 0, "ingredients", 2)], "kind_mismatch")
        self.assertEqual(reasons[("dishes", 1, "ingredients", 0)], "negated_mention")
        self.assertEqual(reasons[("dishes", 2)], "untrusted_dish_identity")
        self.assertEqual(reasons[("dishes", 3)], "dish_section_not_found")
        self.assertFalse(pizza.ingredients_complete or pizza.techniques_complete)

    def test_hedged_phrases_are_kept_apart_from_facts_with_source_spans(self):
        text = ("Menu\nPizza Cosmica\nCon Pane di Luce. Può contenere tracce di Carne di Drago. Forse Uova di Fenice.\n"
                "Cosmic Harmony Infusion\nSolo Baccacedro, senza Carne di Drago.")
        menu, _, diagnostics = validate_menu(None, text, MAPPING, vocabulary())
        pizza, infusion = menu.dishes
        self.assertEqual([f.name for f in pizza.ingredients], ["Pane di Luce"])
        self.assertEqual([(h.name, h.kind, h.cue) for h in pizza.hedged],
                         [("Carne di Drago", "ingredient", "hedged_mention"), ("Uova di Fenice", "ingredient", "hedged_mention")])
        for mention in pizza.hedged:
            span = mention.evidence[0]["document_span"]
            self.assertEqual(text[span[0]:span[1]], mention.evidence[0]["text"])
        self.assertEqual(infusion.hedged, [])  # negated, not hedged
        self.assertEqual(diagnostics["rejected_mentions"]["hedged_mention"], 2)

    def test_positive_idiom_and_substring_terms(self):
        text = "Menu\nPizza Cosmica\nNon solo Carne di Drago, ma Carne di Dragone e Pane di Lucerna."
        menu, _, _ = validate_menu(None, text, MAPPING, vocabulary())
        self.assertEqual([f.name for f in menu.dishes[0].ingredients], ["Carne di Drago"])

    def test_lowercase_single_word_needs_a_proposal_for_that_dish(self):
        raw = {"restaurant": "R", "metadata_quote": "R", "dishes": [{"name": "Cosmic Harmony Infusion", "quote": "x",
               "ingredients": [{"name": "Salsa", "quantity": None, "unit": None, "quote": "salsa"}]}]}
        menu, rejected, _ = validate_menu(raw, MENU, MAPPING, vocabulary())
        salsa = next(f for f in menu.dishes[1].ingredients if f.name == "Salsa")
        self.assertEqual((salsa.name, salsa.quote, salsa.proposed), ("Salsa", "salsa", True))
        menu, _, _ = validate_menu(None, MENU, MAPPING, vocabulary())
        self.assertNotIn("Salsa", [f.name for f in menu.dishes[1].ingredients])

    def test_header_licence_binding_and_abstentions(self):
        licences = manual_licences(MANUAL)
        header = MENU[:MENU.index("Menu\n")]
        bound, reason = licence_from_header(Licence(name="Psionica IV", grade=4, quote="x"), header, licences)
        self.assertIsNone(reason)
        self.assertEqual((bound.name, bound.grade, bound.quote), ("Psionica", 4, "Psionica (licenza Psionica IV"))
        bound, reason = licence_from_header(Licence(name="Quantistica", grade=7, quote="x"), header, licences)
        self.assertEqual((bound.grade, reason), (7, None))
        cases = [(Licence(name="Temporal", grade=1, quote="x"), header, "unknown_licence"),
                 (Licence(name="Psionica", grade=3, quote="x"), header, "unsupported_holder_or_grade"),
                 (Licence(name="Psionica", grade=4, quote="x"), "Psionica II. Psionica IV.", "ambiguous_licence_grade"),
                 (Licence(name="Psionica", grade=4, quote="x"), "Lo chef ospite ha Psionica IV.", "unsupported_holder_or_grade"),
                 (Licence(name="Psionica", grade=4, quote="x"), "Non possiede Psionica IV.", "unsupported_holder_or_grade"),
                 (Licence(name="Psionica", grade=4, quote="x"), "Se avesse Psionica IV.", "unsupported_holder_or_grade")]
        for licence, text, expected in cases:
            with self.subTest(text=text, name=licence.name):
                self.assertEqual(licence_from_header(licence, text, licences), (None, expected))

    def test_menu_licences_bind_through_header_without_exact_quote(self):
        raw = {"restaurant": "Ristorante Prova", "metadata_quote": "Ristorante Prova", "dishes": [],
               "licences": [{"name": "Psionica IV", "grade": 4, "quote": "invented"},
                            {"name": "Psionica", "grade": 4, "quote": "invented too"}]}
        menu, rejected, _ = validate_menu(raw, MENU, MAPPING, vocabulary())
        # Header licences are read from source for every manual category; provider
        # records only confirm them, so neither is duplicated nor rejected.
        self.assertEqual([(item.name, item.grade) for item in menu.licences], [("Psionica", 4), ("Quantistica", 7)])
        self.assertEqual([item["reason"] for item in rejected if item["location"][0] == "licences"], [])


class RuleSalvageTests(unittest.TestCase):
    def test_rules_are_rejected_per_fact_with_exact_spans(self):
        text = "La Marinatura Psionica richiede una licenza psionica (P) di livello III.\nCarne di Drago max 3 g per piatto."
        raw = {"coverage": [], "rules": [
            {"kind": "licence_requirement", "subject": "Marinatura Psionica", "value": "P", "grade": 3,
             "amount": None, "unit": None, "quote": "La Marinatura Psionica richiede una licenza psionica (P) di livello III"},
            {"kind": "licence_requirement", "subject": "4.1 Marinatura", "value": "P", "grade": 3,
             "amount": None, "unit": None, "quote": "Marinatura Psionica richiede"},
            {"kind": "licence_requirement", "subject": "Psionica", "value": "P-L1", "grade": None,
             "amount": None, "unit": None, "quote": "licenza psionica (P)"},
            {"kind": "ingredient_limit", "subject": "Carne di Drago", "value": "dish", "grade": None,
             "amount": 3, "unit": "kg", "quote": "Carne di Drago max 3 g"},
            {"kind": "family", "subject": "X", "value": "Y", "grade": None, "amount": None, "unit": None,
             "quote": "not in source"},
            {"kind": "family", "subject": None}]}
        result, rejected = salvage_rules(raw, text)
        self.assertEqual([(rule.subject, rule.grade) for rule in result.rules],
                         [("Marinatura Psionica", 3), ("Carne di Drago", None)])
        self.assertIsNone(result.rules[1].unit)
        self.assertEqual(result.rules[1].amount, 3)
        self.assertEqual(sorted(item["reason"] for item in rejected), sorted([
            "string_type", "unsupported_rule_evidence", "unsupported_rule_subject", "unsupported_rule_unit",
            "unsupported_rule_value", "missing", "missing"]))
        wrapped, _ = salvage_rules({"rules": [{"kind": "family", "subject": "Taglio Laser", "value": "taglio",
                                               "grade": None, "amount": None, "unit": None,
                                               "quote": "Taglio Laser è un taglio"}]}, "Taglio\nLaser è un taglio.")
        self.assertEqual(wrapped.rules[0].quote, "Taglio\nLaser è un taglio")
        self.assertEqual(salvage_rules([], "x")[1], [{"location": [], "reason": "model_type"}])


class Gateway:
    config = {"default_chat_model": "fixture", "models": {"fixture": {"reasoning_effort": "minimal"}}}

    def __init__(self, responses):
        self.responses = responses

    def invoke(self, request, **kwargs):
        source = request["messages"][1]["content"]
        for marker, value in self.responses.items():
            if marker in source:
                if isinstance(value, Exception):
                    raise value
                return LLMResult({"choices": [{"message": {"content": json.dumps(value)}}]},
                                 {"cost_usd": "0", "cache_hit": True, "incremental_cost_usd": "0"})
        raise AssertionError("unexpected request")


class CorpusTests(unittest.TestCase):
    def test_documents_fail_per_fact_and_store_loads_section_evidence(self):
        second = "Menu\nCosmic Harmony\nCon Pane di Luce."
        manifest = {"documents": [
            {"source": "Menu/prova.pdf", "source_sha256": "a", "pages": [
                {"page": 1, "text": MENU[:MENU.index("Cosmic Harmony Infusion")]},
                {"page": 2, "text": MENU[MENU.index("Cosmic Harmony Infusion"):]}]},
            {"source": "Menu/secondo.pdf", "source_sha256": "b", "pages": [{"page": 1, "text": second}]},
            {"source": "Misc/Manuale.pdf", "source_sha256": "c", "pages": [{"page": 1, "text": MANUAL}]}]}
        menu = {"restaurant": "Ristorante Prova", "planet": None, "chef": None, "metadata_quote": "Ristorante Prova",
                "licences": [], "licences_complete": False, "dishes": [{
                    "name": "Pizza Cosmica", "quote": "Pizza Cosmica", "ingredients": [
                        {"name": name, "quantity": None, "unit": None, "quote": name}
                        for name in ("Carne di Drago", "Uova di Fenice", "Pane di Luce", "Baccacedro")],
                    "techniques": [], "ingredients_complete": False, "techniques_complete": False,
                    "dietary_labels": []}]}
        rules = {"coverage": [], "rules": [{"kind": "family", "subject": "Marinatura", "value": "marinatura",
                                            "grade": None, "amount": None, "unit": None, "quote": "invented"}]}
        gateway = Gateway({"Ristorante Prova": menu, "Capitolo 1": rules,
                           "Cosmic Harmony\nCon": RuntimeError("offline miss")})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = extract_corpus(manifest, MAPPING, gateway, root / "extraction.json")
            self.assertEqual([(f["source"], f["error_type"]) for f in result["failures"]
                              if f["error_type"] != "RejectedFact"], [("Menu/secondo.pdf", "RuntimeError")])
            self.assertEqual([record["source"] for record in result["rules"]], ["Misc/Manuale.pdf"])
            # Only source-parsed licence aliases; the invented provider rule is rejected.
            self.assertEqual({rule["kind"] for rule in result["rules"][0]["value"]["rules"]}, {"licence_alias"})
            self.assertEqual(result["rejection_counts"], {"facts": {"not_in_dish_section": 2},
                                                          "records": {"unsupported_rule_evidence": 1},
                                                          "mentions": {"negated_mention": 1}})
            # A menu without a provider response keeps source-supported section facts.
            secondo = result["menus"][1]
            self.assertFalse(secondo["provider_response"])
            self.assertEqual([f["name"] for f in secondo["value"]["dishes"][0]["ingredients"]], ["Pane di Luce"])
            pizza = result["menus"][0]["value"]["dishes"][0]
            self.assertEqual(pizza["ingredients"][1]["evidence"], [
                {"page": 1, "span": [MENU.index("Uova di"), MENU.index("Uova di") + len("Uova di\nFenice")],
                 "text": "Uova di\nFenice"}])
            infusion = result["menus"][0]["value"]["dishes"][1]
            self.assertEqual(infusion["ingredients"][0]["evidence"][0]["page"], 2)
            build_store(result, {}, root / "store.sqlite", mapping=MAPPING)
            with connect_readonly(root / "store.sqlite") as db:
                self.assertEqual(db.execute("SELECT count(*) FROM dishes").fetchone()[0], 3)
                self.assertEqual(sorted(inventory(db)["ingredients"]), [
                    "baccacedro", "carne di drago", "pane di luce", "uova di fenice"])
                spans = db.execute("SELECT dish_id,kind,name,page,span_start,span_end,text,proposed FROM fact_spans "
                                   "WHERE name='uova di fenice'").fetchall()
                self.assertEqual([tuple(row) for row in spans], [
                    (1, "ingredient", "uova di fenice", 1, MENU.index("Uova di"),
                     MENU.index("Uova di") + len("Uova di\nFenice"), "Uova di\nFenice", 1)])
                self.assertIn(("technique", "marinatura temporale sincronizzata"),
                              [tuple(row) for row in db.execute("SELECT kind,name FROM vocabulary")])
                with self.assertRaises(sqlite3.OperationalError):
                    db.execute("DELETE FROM fact_spans")


ORDERS_MENU = """Ristorante Prova
Menu
Pizza Cosmica 🪐
Con Pane di Luce 🌱.
Cosmic Harmony
Per l'Ordine dei Naturalisti.
Legenda Ordini Professionali Gastronomici
🪐  Ordine della Galassia di Andromeda
🌱  Ordine dei Naturalisti
"""


class OrderMarkTests(unittest.TestCase):
    """Legend and title layout copied from the two source menus that mark culinary orders."""

    def test_title_symbol_of_the_menu_legend_decides_true_false_unknown(self):
        other = "Menu\nPiatto Assente 🪐\nTesto."  # same symbol, no legend in this menu
        manifest = {"documents": [
            {"source": "Menu/prova.pdf", "source_sha256": "a", "pages": [{"page": 1, "text": ORDERS_MENU}]},
            {"source": "Menu/altro.pdf", "source_sha256": "b", "pages": [{"page": 1, "text": other}]}]}

        def response(restaurant, dishes):
            return {"restaurant": restaurant, "planet": None, "chef": None, "metadata_quote": restaurant,
                    "licences": [], "licences_complete": False, "dishes": [
                        {"name": name, "quote": name, "ingredients": [], "techniques": [],
                         "ingredients_complete": False, "techniques_complete": False,
                         "dietary_labels": labels} for name, labels in dishes]}

        gateway = Gateway({"Ristorante Prova": response("Ristorante Prova", [
            ("Cosmic Harmony", ["Ordine dei Naturalisti"])]), "Testo": response("Altro", [])})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extraction = extract_corpus(manifest, MAPPING, gateway, root / "extraction.json")
            self.assertEqual(extraction["rejection_counts"]["records"], {"not_a_legend_mark": 1})
            build_store(extraction, {}, root / "store.sqlite")
            connection = connect_readonly(root / "store.sqlite")

            def run(order, negate=False):
                node = {"kind": "condition", "condition": {"field": "dietary", "operator": "has", "values": [order]}}
                node = {"kind": "not", "conditions": [node]} if negate else node
                result = execute_plan(connection, QueryPlan.model_validate({"supported": True, "root": node}))
                return result, (result["ids"], result["excluded_ids"], result["unresolved_ids"])

            for name in ("Ordine della Galassia di Andromeda", "Galassia di Andromeda"):
                self.assertEqual(run(name)[1], ([1], [2], [3, 4]))
                self.assertEqual(run(name, negate=True)[1], ([2], [1], [3, 4]))
            # The symbol in the description and the order named in the prose or legend mark nothing.
            self.assertEqual(run("Naturalisti")[1], ([], [1, 2], [3, 4]))
            self.assertEqual(run("Ordine degli Armonisti")[1], ([], [], [1, 2, 3, 4]))
            facts = run("Galassia di Andromeda")[0]["evidence"][0]["facts"]
            mark = next(f for f in facts if f["kind"] == "dietary" and f["marked"])
            self.assertEqual((mark["name"], mark["quote"], mark["basis"]),
                             ("ordine della galassia di andromeda", "Pizza Cosmica 🪐", "menu_mark"))
            self.assertEqual(mark["locations"][0]["page"], 1)
            connection.close()

    def test_symbol_after_a_heading_note_marks_and_the_selector_is_ignored(self):
        legend = legend_orders("Legenda Ordini\n🪐\ufe0f Ordine dei Naturalisti")
        for line in ("Pizza Cosmica - nota 🪐", "Pizza Cosmica 🪐\ufe0f"):
            text = f"Menu\n{line}\nTesto."
            section = segment(text, MAPPING).sections[0]
            self.assertEqual(dish_title(text, section, legend), (line, ["Ordine dei Naturalisti"]))
        # The selector also sits inside joined emoji, where only stripping it on both sides matches.
        flag = "🏳\ufe0f\u200d🌈"
        text = f"Menu\nPizza Cosmica {flag}\nTesto."
        legend = legend_orders(f"Legenda Ordini\n{flag} Ordine F")
        self.assertEqual(dish_title(text, segment(text, MAPPING).sections[0], legend)[1], ["Ordine F"])

    def test_ambiguous_symbols_and_lines_with_two_symbols_bind_nothing(self):
        legend = legend_orders("Legenda Ordini\n🪐 Ordine A 🌱 Ordine B\n🪐🌱 Ordine C\n🌕 Ordine D\n"
                               "🌕 Ordine E\n🔥 Ordine F\n")
        self.assertEqual({symbol: name for symbol, (name, _) in legend.items()}, {"🔥": "Ordine F"})

    def test_legend_is_evidence_of_a_no_and_an_unmatched_title_is_unknown(self):
        documents = [("Menu/prova.pdf", "Ristorante Prova\nMenu\nPizza Cosmica\nTesto."),
                     ("Menu/inline.pdf", "Menu\nOggi serviamo Piatto Assente a tutti.")]
        manifest = {"documents": [
            {"source": source, "source_sha256": source,
             "pages": [{"page": 1, "text": text + "\nLegenda Ordini\n🪐 Ordine dei Naturalisti"}]}
            for source, text in documents]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extraction = extract_corpus(manifest, MAPPING, Gateway({"Menu": RuntimeError("offline")}),
                                        root / "extraction.json")
            build_store(extraction, {}, root / "store.sqlite")
            connection = connect_readonly(root / "store.sqlite")
            result = execute_plan(connection, QueryPlan.model_validate({"supported": True, "root": {
                "kind": "condition",
                "condition": {"field": "dietary", "operator": "has", "values": ["Naturalisti"]}}}))
            self.assertEqual((result["ids"], result["excluded_ids"], result["unresolved_ids"]), ([], [1], [2, 3, 4]))
            self.assertEqual(planner_catalogue(connection)["orders"], ["ordine dei naturalisti"])
            # The "no" of dish 1 carries the legend line that makes it known.
            facts = next(item for item in result["evidence"] if item["id"] == 1)["facts"]
            self.assertIn("🪐 Ordine dei Naturalisti",
                          [fact["quote"] for fact in facts if fact["kind"] == "dietary_legend"])
            connection.close()


if __name__ == "__main__":
    unittest.main()
