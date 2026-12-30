import json
import tempfile
import unittest
from pathlib import Path

from hackapizza.extract.metadata import menu_metadata
from hackapizza.extract.pipeline import extract_corpus, planet_vocabulary
from hackapizza.extract.quantities import blog_quantities
from hackapizza.extract.rules import salvage_rules, source_rules
from hackapizza.extract.sections import build_vocabulary, header_licences, manual_licences, validate_menu
from hackapizza.llm import LLMResult
from hackapizza.qa.plan import QueryPlan, execute_plan
from hackapizza.store.sqlite import build_store, connect_readonly

PLANETS = ["Tatooine", "Pandora", "Ego", "Asgard"]

MANUAL = """Capitolo 1: Abilità e Licenze Richieste
Psionica (P)
Livello I: lettura
Livello V: galassie. Questo livello è equivalente al
Grado di influenza di livello tecnologico III (LTK III)
Livello di Sviluppo Tecnologico (LTK)
Livello I: Planetario
Capitolo 3: Tecniche di Preparazione
Marinatura
La marinatura spaziale è un'arte che sfrutta il tempo e lo spazio in ogni sua forma.
Marinatura Psionica
Come funziona: uno chef telepate concentra la propria energia.
Tecniche di Taglio
Il taglio non è solo una questione di precisione: è un'abilità da affinare.
Taglio Sinaptico Biomimetico
Come funziona: un'interfaccia neurale guida la lama.
Taglio Classico Lunare
Come funziona: una lama tradizionale.
"""

CODICE = """4 Licenze e Tecniche di Preparazione
Ogni cuoco acquisisce ope legis le seguenti autorizzazioni:
a) licenza di classe Psionica (P) di livello zero (0)
e) certificazione di grado tecnologico LTK di primo (I) livello
Le disposizioni individuano, in via tassativa ed esaustiva, le metodologie che richiedono licenze superiori.
4.1 Marinatura
La marinatura psionica richiede una licenza psionica (P) di terzo (III) livello e un grado tecnologico LTK di livello VI+
4.2 Tecniche di Taglio
Il taglio sinaptico biomimetico richiede una licenza psionica (P) di livello IV e un grado tecnologico LTK di terzo (II) livello
5 Sostanze
Se non diversamente specificato, tutte le sostanze sono soggette a un limite massimo del 5% in massa o volume.
Sostanze Psicotrope
Erba Pipa
CRP: 0.89
Cristalli di Memoria
CRP: 0.92
Le sostanze con Coefficiente (CRP) superiore a 0.90 sono soggette a un limite massimo dello 0,5% della massa totale. Per sostanze con CRP tra 0.65 e 0.90, il limite si attesta all'1%.
"""

HEADER = ('Ristorante "Il Faro"\nChef Executive: Maestro Ada "Nova" Lux\n'
          "Sul pianeta Pandora, lontano da Ego, la Chef Lux cucina con l'ego di chi sa.\n"
          "La sua Psionica (licenza Psionica IV) e i suoi piatti, LTK V.\nMenu\n")


def vocabulary(candidates=(), menus=None):
    documents = {"Misc/Manuale.pdf": MANUAL, "Codice/Codice.docx": CODICE, **(menus or {})}
    return build_vocabulary(list(candidates), documents, {"pizza nova": 1})


class MetadataTests(unittest.TestCase):
    def test_header_binds_restaurant_chef_and_planet_with_spans(self):
        values, evidence, unresolved = menu_metadata(HEADER, HEADER.index("Menu"), PLANETS)
        self.assertEqual(values, {"restaurant": "Il Faro", "planet": "Pandora", "chef": 'Ada "Nova" Lux'})
        self.assertEqual(unresolved, [])
        for field, value in values.items():
            start, end = evidence[field]["span"]
            self.assertEqual(HEADER[start:end], value)
        # The locative "Sul pianeta" wins over a mention of another planet.
        self.assertEqual(HEADER[slice(*evidence["planet"]["span"])], "Pandora")

    def test_planets_come_only_from_the_closed_vocabulary(self):
        header = "Ristorante: Oasi\nChef Bo Ra\nNel cuore di Mos Eisley, tra le dune.\n"
        values, _, unresolved = menu_metadata(header, len(header), PLANETS)
        self.assertEqual((values["restaurant"], values["planet"], values["chef"]), ("Oasi", None, "Bo Ra"))
        self.assertEqual(unresolved, ["planet_not_stated"])
        ambiguous = "Oasi\nChef Bo Ra\nNato tra Tatooine e Asgard.\n"
        self.assertEqual(menu_metadata(ambiguous, len(ambiguous), PLANETS)[2], ["ambiguous_planet"])
        guests = "Oasi\nChef Bo Ra e lo Chef Ugo Zed su Ego.\n"
        values, _, unresolved = menu_metadata(guests, len(guests), PLANETS)
        self.assertEqual((values["chef"], values["planet"], unresolved), (None, "Ego", ["ambiguous_chef"]))
        self.assertEqual(planet_vocabulary({"distance_source_sha256": "not-the-ingested-matrix"}), [])
        self.assertEqual(planet_vocabulary({}), [])

    def test_planet_binds_from_locative_or_opening_clause_and_weak_mentions_stay_unbound(self):
        def planet(header):
            values, evidence, unresolved = menu_metadata(header, len(header), PLANETS)
            return values["planet"], unresolved, evidence.get("planet", {}).get("text")
        # A locative clause wins over a later narrative mention, and the earliest span is quoted.
        self.assertEqual(planet("Oasi\nChef Bo Ra\nSotto le lune di Pandora, cucina.\nSpezie dei mercati di Ego.\n"),
                         ("Pandora", [], "Pandora"))
        self.assertEqual(planet("Oasi\nChef Bo Ra\nUn locale su Asgard, vicino a Ego e Ego.\n"), ("Asgard", [], "Asgard"))
        # A single planet named only later in the narrative is a weak mention: NULL, never guessed.
        self.assertEqual(planet("Oasi\nChef Bo Ra\nUn locale unico. Spezie rare di Ego.\n"),
                         (None, ["planet_weak_mention"], None))
        # Two planets with no locative or opening evidence stay ambiguous.
        self.assertEqual(planet("Oasi\nChef Bo Ra\nUn locale unico. Spezie di Ego e Tatooine.\n")[:2],
                         (None, ["ambiguous_planet"]))

    def test_metadata_quote_is_the_earliest_span_not_a_header_wide_range(self):
        text = HEADER + "Pizza Nova\n" + "Prosa " * 400 + "\nTesto."
        menu, _, _ = validate_menu(None, text, {"pizza nova": 1}, vocabulary(), PLANETS)
        self.assertEqual(menu.metadata_quote, "Il Faro")


class ChefLicensedTests(unittest.TestCase):
    """Lines and menu statements quoted from the sources."""

    MANUAL = ("Psionica (P)\nLivello I: a\nGravitazionale (G)\nLivello I: a\nQuantistica (Q)\nLivello I: a\n"
              "Grado di influenza di livello tecnologico III (LTK III)\n"
              "Livello di Sviluppo Tecnologico (LTK)\nLivello I: a\n")
    CODE = """4 Licenze e Tecniche di Preparazione
Ogni cuoco acquisisce ope legis le seguenti autorizzazioni:
a) licenza di classe Psionica (P) di livello zero (0)
b) licenza di classe Gravitazionale (G) di livello zero (0)
e) certificazione di grado tecnologico LTK di primo (I) livello
Le disposizioni individuano, in via tassativa ed esaustiva, le metodologie che richiedono licenze superiori.
4.1 Marinatura
La marinatura psionica richiede una licenza psionica (P) di terzo (III) livello
La fermentazione quantico biometrica richiede una licenza quantistica (Q) di livello 3 e un grado tecnologico LTK di secondo (II) livello
"""

    def outcome(self, header, techniques, *, complete=True, code=None, held=None):
        licences = manual_licences(self.MANUAL)
        rules, _ = source_rules(code or self.CODE, licences, {})
        if held is None:
            bound, _ = header_licences(header, licences)
            held = [{"name": licences[c]["name"], "grade": g, "quote": header[a:b]} for c, (g, a, b) in bound.items()]
        dish = {"dish_id": 1, "name": "D", "quote": "D", "ingredients_complete": False, "techniques_complete": complete,
                "ingredients": [], "dietary_labels": [],
                "techniques": [{"name": name, "count": 1, "quote": name} for name in techniques]}
        data = {"canonical_dishes": {"D": 1}, "menus": [{"source": "Menu/x.pdf", "source_sha256": "m", "value": {
            "restaurant": "R", "planet": None, "chef": None, "metadata_quote": "R", "licences": held,
            "licences_complete": False, "dishes": [dish]}}],
            "rules": [{"source": "Codice", "source_sha256": "c", "value": rules.model_dump()}]}
        leaf = {"kind": "condition", "condition": {"field": "chef_licensed", "operator": "has"}}
        with tempfile.TemporaryDirectory() as directory:
            path = build_store(data, {}, Path(directory) / "s.sqlite")
            with connect_readonly(path) as db:
                results = [execute_plan(db, QueryPlan.model_validate({"supported": True, "root": root}))
                           for root in (leaf, {"kind": "not", "conditions": [leaf]})]
        truth, negated = (1 if r["ids"] else 0 if r["excluded_ids"] else None for r in results)
        self.assertEqual(negated, None if truth is None else 1 - truth)
        return truth, results[0]["evidence"][0]["facts"]

    def test_true_false_and_unknown_from_source_statements(self):
        both = ["marinatura psionica", "fermentazione quantico biometrica"]
        full = "Psionica di Livello III. Quantistica Livello 8. Grado di influenza di livello tecnologico 6."
        self.assertEqual(self.outcome(full, both)[0], 1)
        low = "Quantistica certificata fino al Livello 2."
        self.assertEqual(self.outcome(low, both)[0], 0)
        self.assertEqual(self.outcome(low, both, complete=False)[0], 0)
        # An unstated class is unknown, and a base grant below the requirement proves nothing.
        self.assertIsNone(self.outcome("Psionica di Livello III.", both)[0])
        self.assertIsNone(self.outcome(full, both, complete=False)[0])
        self.assertIsNone(self.outcome(full, [*both, "tecnica senza requisito"])[0])
        # A stated technological grade below the requirement is a violation too.
        self.assertEqual(self.outcome("LTK di livello I.", both)[0], 0)

    def test_base_grant_meets_a_requirement_and_is_traced_to_the_code(self):
        # Synthetic grade: no source technique requires only what every chef already holds.
        code = self.CODE.replace("LTK di secondo (II) livello", "LTK di primo (I) livello")
        truth, facts = self.outcome("Quantistica Livello 8.", ["fermentazione quantico biometrica"], code=code)
        self.assertEqual(truth, 1)
        self.assertEqual([(f["grade"], f["quote"], f["source"]) for f in facts if f["kind"] == "base_licence"],
                         [(1, "e) certificazione di grado tecnologico LTK di primo (I) livello", "Codice")])

    def test_ungraded_licence_never_proves_a_shortfall(self):
        # Held directly: the header parser never yields an ungraded licence.
        marinatura = ["marinatura psionica"]
        ungraded = {"name": "Psionica", "grade": None, "quote": "Psionica"}
        lower = {"name": "Psionica", "grade": 1, "quote": "Psionica I"}
        self.assertIsNone(self.outcome("", marinatura, held=[ungraded])[0])
        self.assertIsNone(self.outcome("", marinatura, held=[ungraded, lower])[0])
        # Control: a stated lower grade alone is still a shortfall.
        self.assertEqual(self.outcome("", marinatura, held=[lower])[0], 0)


class LicenceGradeTests(unittest.TestCase):
    def test_roman_tokens_need_case_or_a_grade_cue_and_ordinals_need_a_grade_noun(self):
        licences = manual_licences(MANUAL)
        self.assertIn("di influenza di livello tecnologico", licences["livello di sviluppo tecnologico"]["aliases"])
        cases = [("La Psionica i suoi piatti esalta.", None), ("La Psionica I esalta.", 1),
                 ("Una psionica di livello i certificata.", 1), ("Psionica di secondo livello.", 2),
                 ("Psionica secondo la tradizione.", None), ("Gradi di influenza di livello tecnologico\nII", None),
                 ("LTK VI+ certificato.", None)]
        for text, expected in cases:
            with self.subTest(text=text):
                bound, _ = header_licences(text, licences)
                self.assertEqual(bound.get("psionica", (None,))[0], expected)
        bound, _ = header_licences("Gradi di influenza di livello tecnologico\nII", licences)
        self.assertEqual(bound["livello di sviluppo tecnologico"][0], 2)

    def test_praise_idioms_and_foreign_clauses_do_not_drop_a_licence(self):
        licences = manual_licences(MANUAL)
        cases = [("Una Psionica IV senza pari nella galassia.", 4),
                 ("La cucina non si limita ai piatti: Psionica IV.", 4),
                 ("Gli ospiti amano il pane. La Psionica IV certifica.", 4),
                 ("Gli ospiti amano la Psionica, mentre lo chef vanta Psionica IV.", 4),
                 ("Non possediamo la Psionica IV.", None),
                 ("Gli ospiti vantano la Psionica IV.", None),
                 ("Psionica\nI piatti sono ottimi.", None),
                 ("Psionica\nI", 1), ("(via licenza Psionica\nI) ristrutturano le molecole", 1),
                 ("padronanza certificata Psionica di\nLivello II, in grado", 2),
                 ("controllo sulla Psionica\ncon una licenza di III livello.", 3),
                 ("vanta una Psionica ben oltre superiore al VI.", None)]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(header_licences(text, licences)[0].get("psionica", (None,))[0], expected)

    def test_menu_licences_and_metadata_are_bound_without_a_provider_response(self):
        menu, rejected, diagnostics = validate_menu(None, HEADER + "Pizza Nova\nTesto.", {"pizza nova": 1},
                                                    vocabulary(), PLANETS)
        self.assertEqual((menu.restaurant, menu.planet, menu.chef), ("Il Faro", "Pandora", 'Ada "Nova" Lux'))
        self.assertEqual([(item.name, item.grade) for item in menu.licences],
                         [("Livello di Sviluppo Tecnologico", 5), ("Psionica", 4)])
        self.assertEqual(menu.metadata_quote, "Il Faro")
        self.assertEqual((rejected, diagnostics["metadata_unresolved"]), ([], []))

    def test_rejected_dish_records_carry_their_nested_fact_count(self):
        raw = {"restaurant": "Il Faro", "metadata_quote": "x", "dishes": [{"name": "Altro", "quote": "x",
               "ingredients": [{"name": "A", "quote": "A"}, {"name": "B", "quote": "B"}],
               "techniques": [{"name": "T", "count": 1, "quote": "T"}]}]}
        _, rejected, _ = validate_menu(raw, HEADER + "Pizza Nova\nTesto.", {"pizza nova": 1}, vocabulary(), PLANETS)
        self.assertEqual(rejected, [{"location": ["dishes", 0], "reason": "untrusted_dish_identity",
                                     "nested_facts": 3}])


class VocabularyTightenTests(unittest.TestCase):
    def test_generic_words_singletons_and_titles_are_excluded(self):
        menus = {"Menu/faro.pdf": HEADER + "Pizza Nova\nUna zuppa e una Zuppa, poi la zuppa con Luminante. "
                                           "Al centro un Risotto Galattico.\nIngredienti\nSlurm\nTecniche\n"
                                           "Taglio Sinaptico Biomimetico e Taglio Sinaptico Biomimetica.\n",
                 "Menu/altro.pdf": "Altro\nMenu\n"}
        result = vocabulary([("ingredient", "Zuppa"), ("technique", "Luminante"), ("ingredient", "Risotto Galattico"),
                             ("ingredient", "Slurm"), ("ingredient", "Il Faro"),
                             ("technique", "Taglio Sinaptico Biomimetica")], menus)
        self.assertEqual({key: result.exclusions[key] for key in ("generic_word", "single_word_technique",
                                                                  "unlisted_singleton", "restaurant_name")},
                         {"generic_word": 1, "single_word_technique": 1, "unlisted_singleton": 1,
                          "restaurant_name": 1})
        self.assertIn("slurm", result.terms)
        # A provider spelling variant of a manual technique takes the manual name.
        self.assertEqual(result.terms["taglio sinaptico biomimetica"]["name"], "Taglio Sinaptico Biomimetico")
        self.assertEqual(result.exclusions["merged_spelling_variant"], 1)
        # A one-menu pilot has no corpus frequencies: only the frequency-free tests apply.
        del menus["Menu/altro.pdf"]
        pilot = vocabulary([("ingredient", "Zuppa"), ("ingredient", "Risotto Galattico"),
                            ("technique", "Luminante")], menus)
        self.assertEqual(set(pilot.terms) & {"zuppa", "risotto galattico", "luminante"}, {"zuppa", "risotto galattico"})


class SourceRuleTests(unittest.TestCase):
    def test_manual_categories_become_family_rules(self):
        terms = vocabulary().terms
        result, counts = source_rules(MANUAL, manual_licences(MANUAL), terms)
        self.assertEqual([(row["technique"], row["category"], row["chapter"]) for row in result.technique_categories],
                         [("Marinatura Psionica", "Marinatura", "Preparazione"),
                          ("Taglio Sinaptico Biomimetico", "Taglio", "Preparazione"),
                          ("Taglio Classico Lunare", "Taglio", "Preparazione")])
        families = {(rule.subject, rule.value) for rule in result.rules if rule.kind == "family"}
        self.assertIn(("Taglio Sinaptico Biomimetico", "Taglio"), families)
        self.assertIn(("Marinatura Psionica", "Preparazione"), families)
        aliases = {(rule.subject, rule.value) for rule in result.rules if rule.kind == "licence_alias"}
        self.assertTrue({("Psionica", "P"), ("P", "Psionica"), ("LTK", "Livello di Sviluppo Tecnologico")} <= aliases)
        self.assertEqual(counts, {"technique_exact": 3})
        # The chapter listing is the complete family statement of every technique it lists.
        self.assertEqual([(c.kind, c.subject) for c in result.coverage],
                         [("family", row["technique"]) for row in result.technique_categories])

    def test_code_requirements_grades_base_licences_and_exhaustive_coverage(self):
        terms = vocabulary().terms
        result, counts = source_rules(CODICE, manual_licences(MANUAL), terms)
        rows = [(row["technique"], row["licence"], row["grade"], row["section"]) for row in result.licence_requirements]
        self.assertEqual(rows, [
            ("Marinatura Psionica", "Psionica", 3, "Marinatura"),
            ("Marinatura Psionica", "Livello di Sviluppo Tecnologico", None, "Marinatura"),
            ("Taglio Sinaptico Biomimetico", "Psionica", 4, "Taglio"),
            ("Taglio Sinaptico Biomimetico", "Livello di Sviluppo Tecnologico", None, "Taglio")])
        self.assertEqual((counts["open_grade"], counts["conflicting_grade"]), (1, 1))
        self.assertEqual([(row["name"], row["base_grade"]) for row in result.licence_categories],
                         [("Psionica", 0), ("Livello di Sviluppo Tecnologico", 1)])
        # The exhaustive list also covers the manual technique it leaves out.
        self.assertEqual([coverage.subject for coverage in result.coverage],
                         ["Marinatura Psionica", "Taglio Sinaptico Biomimetico", "Taglio Classico Lunare"])
        self.assertTrue(all("tassativa ed esaustiva" in coverage.quote for coverage in result.coverage))
        self.assertEqual([(row["coefficient"], row["comparator"], row["lower"], row["upper"], row["limit_percent"])
                          for row in result.quantity_rules],
                         [(None, None, None, None, 5.0), ("CRP", "above", 0.9, None, 0.5),
                          ("CRP", "between", 0.65, 0.9, 1.0)])
        self.assertEqual([(row["name"], row["category"], row["coefficient"], row["value"])
                          for row in result.regulated_substances],
                         [("Erba Pipa", "Sostanze Psicotrope", "CRP", 0.89),
                          ("Cristalli di Memoria", "Sostanze Psicotrope", "CRP", 0.92)])

    def test_provider_rule_with_enclosing_heading_subject_binds_to_the_heading(self):
        line = "La marinatura psionica richiede una licenza psionica (P) di terzo (III) livello"
        raw = {"rules": [{"kind": "licence_requirement", "subject": "4.1 Marinatura", "value": "P", "grade": 3,
                          "amount": None, "unit": None, "quote": line},
                         {"kind": "licence_requirement", "subject": "Fermentazione", "value": "P", "grade": 3,
                          "amount": None, "unit": None, "quote": line}],
               "coverage": [{"kind": "licence_requirement", "subject": "4.1 Marinatura", "quote": line}]}
        result, rejected = salvage_rules(raw, CODICE)
        self.assertEqual([(rule.subject, rule.grade) for rule in result.rules], [("Marinatura", 3)])
        self.assertEqual([item["reason"] for item in rejected], ["unsupported_rule_subject"] * 2)


class Gateway:
    config = {"default_chat_model": "fixture", "models": {"fixture": {"reasoning_effort": "minimal"}}}

    def __init__(self, responses):
        self.responses = responses

    def invoke(self, request, **kwargs):
        source = request["messages"][1]["content"]
        for marker, value in self.responses.items():
            if marker in source:
                return LLMResult({"choices": [{"message": {"content": json.dumps(value)}}]},
                                 {"cost_usd": "0", "cache_hit": True, "incremental_cost_usd": "0"})
        raise RuntimeError("offline miss")


class CorpusRuleTests(unittest.TestCase):
    def test_corpus_counts_units_and_store_exposes_metadata_and_rule_tables(self):
        blog = "Visitando \"Il Faro\" su Pandora: lo chef Ada Lux è bravo."
        manifest = {"documents": [
            {"source": "Menu/faro.pdf", "source_sha256": "m", "pages": [{"page": 1, "text": HEADER + "Pizza Nova\nTesto."}]},
            {"source": "Blogpost/faro.html", "source_sha256": "b", "pages": [{"page": 1, "text": blog}]},
            {"source": "Misc/Manuale.pdf", "source_sha256": "x", "pages": [{"page": 1, "text": MANUAL}]},
            {"source": "Codice/Codice.docx", "source_sha256": "c", "pages": [{"page": 1, "text": CODICE}]}]}
        menu = {"restaurant": "Il Faro", "planet": None, "chef": None, "metadata_quote": "Il Faro", "licences": [],
                "licences_complete": False, "dishes": [{"name": "Altro", "quote": "x", "ingredients": [
                    {"name": "A", "quantity": None, "unit": None, "quote": "A"}], "techniques": [],
                    "ingredients_complete": False, "techniques_complete": False, "dietary_labels": []}]}
        line = "La marinatura psionica richiede una licenza psionica (P) di terzo (III) livello"
        code = {"coverage": [], "rules": [{"kind": "licence_requirement", "subject": "4.1 Marinatura", "value": "P",
                                           "grade": 3, "amount": None, "unit": None, "quote": line}]}
        gateway = Gateway({"Il Faro\"\nChef": menu, "4 Licenze": code})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = extract_corpus(manifest, {"pizza nova": 1}, gateway, root / "extraction.json", planets=PLANETS)
            self.assertEqual(result["rejection_counts"], {"facts": {"untrusted_dish_identity": 1},
                                                          "records": {"untrusted_dish_identity": 1}, "mentions": {}})
            self.assertEqual(result["rule_counts"]["provider_rule_confirmed"], 1)
            self.assertEqual({key: result["metadata_counts"][key] for key in ("menus", "restaurant", "planet", "chef")},
                             {"menus": 1, "restaurant": 1, "planet": 1, "chef": 1})
            build_store(result, {("Pandora", "Pandora"): 0}, root / "store.sqlite", mapping={"pizza nova": 1})
            with connect_readonly(root / "store.sqlite") as db:
                self.assertEqual(tuple(db.execute("SELECT name,planet,chef FROM restaurants").fetchone()),
                                 ("il faro", "pandora", 'ada "nova" lux'))
                self.assertEqual(sorted(tuple(row) for row in db.execute(
                    "SELECT field,value,source,text FROM restaurant_metadata")), [
                    ("chef", 'ada "nova" lux', "Menu/faro.pdf", 'Ada "Nova" Lux'),
                    ("planet", "pandora", "Menu/faro.pdf", "Pandora"),
                    ("restaurant", "il faro", "Menu/faro.pdf", "Il Faro")])
                self.assertEqual(tuple(db.execute(
                    "SELECT subject,value,grade FROM rules WHERE kind='licence_requirement' ORDER BY grade DESC").fetchone()),
                    ("taglio sinaptico biomimetico", "psionica", 4))
                self.assertEqual(db.execute("SELECT base_grade FROM licence_categories WHERE name='psionica'").fetchone()[0], 0)
                self.assertEqual(db.execute("SELECT count(*) FROM technique_categories").fetchone()[0], 3)
                self.assertEqual(db.execute("SELECT count(*) FROM licence_requirements").fetchone()[0], 4)
                self.assertEqual(db.execute("SELECT count(*) FROM quantity_rules").fetchone()[0], 3)
                self.assertEqual(db.execute("SELECT count(*) FROM regulated_substances").fetchone()[0], 2)
                self.assertEqual(db.execute("SELECT count(*) FROM coverage").fetchone()[0], 6)
                self.assertEqual(db.execute("SELECT grade FROM licences WHERE name='psionica'").fetchone()[0], 4)

    def test_blog_fills_only_an_unknown_field_of_the_one_restaurant_it_names(self):
        menu = 'Ristorante "Il Faro"\nChef Ada Lux\nCucina di stelle.\nMenu\nPizza Nova\nTesto.'
        blog = 'Visitando "Il Faro" su Pandora: lo chef Ugo Zed era assente.'
        manifest = {"documents": [
            {"source": "Menu/faro.pdf", "source_sha256": "m", "pages": [{"page": 1, "text": menu}]},
            {"source": "Blogpost/faro.html", "source_sha256": "b", "pages": [{"page": 1, "text": blog}]}]}
        with tempfile.TemporaryDirectory() as directory:
            result = extract_corpus(manifest, {"pizza nova": 1}, Gateway({}), Path(directory) / "x.json",
                                    planets=PLANETS)
        value = result["menus"][0]["value"]
        self.assertEqual((value["planet"], value["chef"]), ("Pandora", "Ada Lux"))
        self.assertEqual(value["metadata_evidence"]["planet"],
                         {"source": "Blogpost/faro.html", "source_sha256": "b", "page": 1,
                          "span": [blog.index("Pandora"), blog.index("Pandora") + 7], "text": "Pandora"})
        self.assertEqual(result["rule_counts"], {"blog_metadata_planet": 1})

    def test_blog_quantities_bind_to_a_dish_and_its_ingredients_only(self):
        names = ["Carne di Drago", "Drago", "Petali di Eco", "Sale Temporale", "Funghi dell'Etere"]
        dishes = [{"dish_id": 1, "name": "Il Risveglio del Drago",
                   "ingredients": [{"name": name} for name in ("Carne di Drago", "Petali di Eco", "Funghi dell'Etere")]}]
        blog = ('Da "Il Faro": nel "Risveglio del\nDrago", la Carne di Drago (che occupa un 8% del volume di preparazione), '
                "con un 2% in massa di Funghi dell’Etere, i Petali di Eco\n e la Carne di Drago (entrambi allo 0,1%), "
                'il Sale Temporale (1%), il Pane (1%) e i Petali di Eco (3%). "Piatto Ignoto": Petali di Eco (9%).')
        facts, counts = blog_quantities(blog, dishes, names)
        self.assertEqual([(f["dish_id"], f["name"], f["percent"], f["basis"]) for f in facts], [
            (1, "Carne di Drago", 8.0, "volume"), (1, "Funghi dell'Etere", 2.0, "massa"),
            (1, "Petali di Eco", 0.1, None), (1, "Carne di Drago", 0.1, None), (1, "Petali di Eco", 3.0, None)])
        self.assertEqual(counts, {"bound": 5, "unmatched_ingredient": 2, "unmatched_dish": 1})
        self.assertTrue(all(f["quote"] in blog for f in facts))
        # An ambiguous dish name gives no fact.
        self.assertEqual(blog_quantities(blog, dishes * 2, names)[0], [])

    def test_blog_quantities_reject_anything_but_one_exact_share(self):
        names = ["Petali di Eco", "Sale Temporale", "Muffa Lunare"]
        dishes = [{"dish_id": i, "name": name, "ingredients": [{"name": n} for n in names]}
                  for i, name in enumerate(("Alfa", "Beta"), 1)]
        wordings = [f"i Petali di Eco ({w})" for w in (
            ".5%", "3-5%", "tra lo 0.1 e il 3%", "meno del 5%", "oltre lo 0.1%", "puri al 99%",
            "con uno sconto del 10%", "non 3%", "1% e 2%")]
        wordings += ["il limite di legge è 1% di Petali di Eco", "non contiene un 1% di Petali di Eco",
                     "contiene un 3-5% di Petali di Eco", "contiene un .5% di Petali di Eco",
                     "Muffa Lunare, Sale Temporale e Petali di Eco (tutti allo 0.1%)",
                     "Muffa Lunare e i Petali di Eco (1% in totale)", "Muffa Lunare e i Petali di Eco (1%)",
                     "contiene un 1% di Muffa Lunare e Petali di Eco",
                     "contiene un 1% di Muffa Lunare, Petali di Eco"]
        for wording in wordings:
            with self.subTest(wording):
                facts, counts = blog_quantities(f'In "Alfa" {wording}.', dishes, names)
                self.assertEqual(facts, [])
                self.assertTrue(counts)
                self.assertNotIn("bound", counts)
        for scope in ('"Alfa" ottimo. Poi il "beta": Petali di Eco (3%)', '"Alfa" ottimo. Poi il "altro": Petali di Eco (3%)',
                      '"Alfa" ottimo. Poi il Beta: Petali di Eco (3%)'):
            with self.subTest(scope):
                self.assertNotIn(1, [f["dish_id"] for f in blog_quantities(scope, dishes, names)[0]])

    def test_blog_quantities_are_stored_as_the_blogs_own_statement(self):
        menu = 'Ristorante "Il Faro"\nChef Ada Lux\nCucina di stelle.\nMenu\nPizza Nova\nIngredienti\nPetali di Eco\n'
        blog = 'Visitando "Il Faro" su Pandora: la "Pizza Nova" ha i Petali di Eco (3% del volume).'
        manifest = {"documents": [
            {"source": "Menu/faro.pdf", "source_sha256": "m", "pages": [{"page": 1, "text": menu}]},
            {"source": "Blogpost/faro.html", "source_sha256": "b", "pages": [{"page": 1, "text": blog}]}]}
        dish = {"name": "Pizza Nova", "quote": "Pizza Nova", "ingredients": [
            {"name": "Petali di Eco", "quantity": None, "unit": None, "quote": "Petali di Eco"}], "techniques": [],
            "ingredients_complete": False, "techniques_complete": False, "dietary_labels": []}
        raw = {"restaurant": "Il Faro", "planet": None, "chef": None, "metadata_quote": "Il Faro", "licences": [],
               "licences_complete": False, "dishes": [dish]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = extract_corpus(manifest, {"pizza nova": 1}, Gateway({"Chef Ada": raw}), root / "x.json", planets=PLANETS)
            self.assertEqual(result["rule_counts"]["blog_quantity_bound"], 1)
            build_store(result, {("Pandora", "Pandora"): 0}, root / "s.sqlite", mapping={"pizza nova": 1})
            with connect_readonly(root / "s.sqlite") as db:
                self.assertEqual(tuple(db.execute("SELECT dish_id,name,percent,basis,source,source_sha256,quote FROM reviewed_quantities").fetchone()),
                                 (1, "petali di eco", 3.0, "volume", "Blogpost/faro.html", "b", "Petali di Eco (3% del volume)"))
                self.assertIsNone(db.execute("SELECT quantity FROM ingredients").fetchone()[0])
                self.assertTrue(db.execute("SELECT 1 FROM source_locations WHERE source='Blogpost/faro.html'").fetchone())


if __name__ == "__main__":
    unittest.main()
