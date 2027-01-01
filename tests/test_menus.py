"""Menu reading stages with a scripted model; the PDF and every text here are synthetic."""
import json
import re
import sqlite3
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
import test_failures
from test_layout import LONG, line, make_pdf

from hackapizza.extract import menus
from hackapizza.extract.pipeline import extract_corpus, failed_documents
from hackapizza.ingest.sources import parse_document
from hackapizza.llm import LLMResult, LostResponseError, OpenAIGateway, ProviderError
from hackapizza.store.sqlite import build_store

ROOT = Path(__file__).resolve().parents[1]
READER = {"chat_model": "gpt-6-luna", "reasoning_effort": "low", "workers": 3}
SMOKING, SEARING = "Affumicatura Psionica Sensoriale", "Saltare in Padella Classica"
MAPPING = {"smoked eel": 1, "sea broth": 2, "late plum": 3}
TEXT = """# Harbour House
Cook Ada Reed of Vega. Light: II.
## Smoked Eel
River eel cooked classically in the pan over sea fennel and bog fennel, never with black salt.
### Pantry
- River eel
- Sea fennel
- Bog fennel
### Work
- Saltare in Padella Classica
## Sea Broth
Blue kelp with perhaps a drop of amber oil."""


def ingredient(name, quote=None):
    return {"name": name, "quote": quote or name}


def technique(name, quote=None):
    return {"technique": name, "quote": quote or name}


def metadata(field, name, quote=None):
    return {"field": field, "name": name, "quote": quote or name}


def qualification(name, grade, quote):
    return {"qualification": name, "grade": grade, "quote": quote}


def verdicts(number, **others):
    return [{"number": n, "verdict": others.get(f"n{n}", "used")} for n in range(1, number + 1)]


class Gateway:
    """Scripted replies: ``outline`` names blocks by text; the others are keyed by text in the request."""
    config = json.loads((ROOT / "config/models-gpt-6-luna.json").read_text())

    def __init__(self, outline=None, facts=None, audits=None, second=None, names=None, errors=None):
        self.outline, self.facts, self.audits = outline or {}, facts or {}, audits or {}
        self.second, self.names, self.errors = second or {}, names or {}, errors or {}
        self.requests = []

    def invoke(self, request, **identity):
        self.requests.append((request, identity["config_hash"]))
        kind = request["response_format"]["json_schema"]["name"].removeprefix("hackapizza_")
        user = request["messages"][1]["content"]
        for key, error in self.errors.items():
            if kind == key[0] and key[1] in user:
                raise error
        value = getattr(self, kind)(user)
        content = value if isinstance(value, str) else json.dumps(value)
        return LLMResult({"choices": [{"message": {"content": content}}]}, {"kind": kind})

    def seen(self, kind):
        return [request["messages"][1]["content"] for request, _ in self.requests
                if request["response_format"]["json_schema"]["name"] == "hackapizza_" + kind]

    def menuoutline(self, user):
        every = re.findall(r"^\[(\d+)\] \w+: (.*)$", user, re.M)
        return {"metadata": self.outline.get("metadata", []), "qualifications": self.outline.get("qualifications", []),
                "legend": self.outline.get("legend", []),
                "dish_headings": [name for name in self.outline.get("dishes", ()) if isinstance(name, int)] + [
                    int(n) for n, text in every if text in self.outline.get("dishes", ())],
                "list_headings": [{"block": int(n), "role": role} for n, text in every
                                  for name, role in self.outline.get("lists", {}).items() if name == text]}

    def pick(self, table, user):
        title = re.search(r"DISH TITLE:\n(.*)", user)
        return table.get(title[1] if title else "MENU", {})

    def dishfacts(self, user):
        return {"ingredients": [], "techniques": [], **self.pick(self.facts, user)}

    def audit(self, user, empty):
        count = len(re.findall(r"^\d+\. ", user.split("CANDIDATES:\n")[1], re.M))
        return {"verdicts": verdicts(count), **empty, **self.pick(self.audits, user)}

    def dishaudit(self, user):
        return self.audit(user, {"ingredients": [], "techniques": []})

    def menuaudit(self, user):
        return self.audit(user, {"metadata": [], "qualifications": []})

    def verdicts(self, user):
        count = len(re.findall(r"^\d+\. ", user.split("CANDIDATES:\n")[1], re.M))
        return {"verdicts": verdicts(count), **self.pick(self.second, user)}

    def namedecisions(self, user):
        result = []
        for number, name in re.findall(r"^(\d+)\. (.*?) -- dishes: \d+ -- quote:", user.split("NAMES:\n")[1], re.M):
            decision, target = self.names.get(name, ("new", None))
            if decision:
                result.append({"number": int(number), "decision": decision, "name": target})
        return {"names": result}


def blocks_of(path, pages):
    """Layout blocks of a marked-up text: '#' headings, '-' items, '|' rows, other lines as prose."""
    text, blocks, at = "\n".join(page["text"] for page in pages), [], 0
    for number, row in enumerate(text.split("\n")):
        mark = re.match(r"(#*|-|)\s*", row)
        start = at + mark.end()
        block = {"id": number, "kind": {"#": "heading", "-": "item"}.get(row[:1], "text"), "page": 1, "text": row[mark.end():],
                 "level": row.count("#", 0, mark.end()) or None, "span": [start, at + len(row)]}
        if "|" in row:
            block.update(kind="row", cells=[cell.strip() for cell in row.split("|")])
        blocks.append(block)
        at += len(row) + 1
    return blocks


def manifest(*texts):
    return {"documents": [{"source": f"Menu/{i}.pdf", "source_sha256": str(i), "pages": [{"page": 1, "text": text}]}
                          for i, text in enumerate(texts)]}


OUTLINE = {"dishes": ["Smoked Eel", "Sea Broth"], "lists": {"Pantry": "ingredients", "Work": "techniques"},
           "metadata": [metadata("restaurant", "Harbour House")]}
EEL = {"ingredients": [ingredient(name) for name in ("River eel", "Sea fennel", "Bog fennel")],
       "techniques": [technique(SEARING)]}


def extract(tmp_path, gateway, *texts, reader=READER, **options):
    with patch.object(menus, "read_layout", blocks_of):
        return extract_corpus(manifest(*texts or (TEXT,)), MAPPING, gateway, tmp_path / "out.json",
                              config={"menu_reader": reader}, **options)


def dish(result, dish_id, menu=0):
    return next(d for d in result["menus"][menu]["value"]["dishes"] if d["dish_id"] == dish_id)


def names(facts):
    return [fact["name"] for fact in facts]


def reasons(result):
    return sorted(failure["reason"] for failure in result["failures"])


def test_accepted_facts_carry_program_spans_and_complete_lists(tmp_path):
    result = extract(tmp_path, Gateway(OUTLINE, {"Smoked Eel": EEL}))
    eel = dish(result, 1)
    assert names(eel["ingredients"]) == ["River eel", "Sea fennel", "Bog fennel"]
    assert [e["text"] for e in eel["ingredients"][1]["evidence"]] == ["sea fennel", "Sea fennel"]
    span = eel["ingredients"][0]["evidence"][0]
    assert TEXT[slice(*span["span"])] == "River eel" and span["page"] == 1
    assert (eel["ingredients_complete"], eel["techniques_complete"]) == (True, True)
    assert eel["completeness_basis"]["ingredients"] == {
        "complete": True, "reason": None, "heading": "Pantry", "items": ["River eel", "Sea fennel", "Bog fennel"]}
    assert dish(result, 2)["completeness_basis"]["techniques"]["reason"] == "no_list"
    assert not reasons(result)
    terms = {term["name"]: term for term in result["vocabulary"]["terms"]}
    assert terms["River eel"]["kind"] == "ingredient" and terms[SMOKING]["origins"] == ["manual"]


def test_source_checks_reject_invented_foreign_and_misnamed_facts(tmp_path):
    facts = {"ingredients": [ingredient("Gold leaf"), ingredient("Blue kelp"), ingredient("Marsh eel", "River eel"),
                             ingredient("iver eel"), ingredient("Smoked eel"), ingredient("RIVER  EEL", "river\n eel cooked")]}
    result = extract(tmp_path, Gateway(OUTLINE, {"Smoked Eel": facts}))
    assert names(dish(result, 1)["ingredients"]) == ["RIVER EEL"]
    assert reasons(result) == ["name_not_in_quote"] + ["quote_not_in_scope"] * 4


def test_coordination_quote_supports_each_full_name(tmp_path):
    text = TEXT.replace("Blue kelp with", "Filetto di Luccio\ne di Carpa dell\u2019Est, with")
    quote = "Filetto di Luccio e di Carpa dell'Est"
    facts = {"ingredients": [ingredient("Filetto di Luccio", quote), ingredient("Filetto di Carpa dell'Est", quote)]}
    broth = dish(extract(tmp_path, Gateway(OUTLINE, {"Sea Broth": facts}), text), 2)
    assert names(broth["ingredients"]) == ["Filetto di Carpa dell'Est", "Filetto di Luccio"]


def test_technique_described_in_prose_and_names_outside_the_ontology(tmp_path):
    facts = {"techniques": [technique(SEARING, "cooked classically in the pan"), technique("Lunar Folding", "over sea fennel"),
                            technique(None, "over sea fennel")]}
    result = extract(tmp_path, Gateway(OUTLINE, {"Smoked Eel": facts}))
    assert [(t["name"], t["quote"]) for t in dish(result, 1)["techniques"]] == [(SEARING, "cooked classically in the pan")]
    # The list item is the technique's own name, so the list is proved by a fact quoted from the prose.
    assert dish(result, 1)["techniques_complete"]
    assert [(u["dish_id"], u["name"], u["reason"]) for u in result["menus"][0]["segmentation"]["unresolved_names"]] == [
        (1, "Lunar Folding", "unknown_technique"), (1, None, "unknown_technique")]


def test_audit_rejects_hedges_and_adds_once(tmp_path):
    facts = {"Smoked Eel": {**EEL, "ingredients": [*EEL["ingredients"][:2], ingredient("black salt")]},
             "Sea Broth": {"ingredients": [ingredient("Blue kelp"), ingredient("amber oil")]}}
    audits = {"Smoked Eel": {"verdicts": verdicts(4, n3="not_used"),
                             "ingredients": [ingredient("Bog fennel"), ingredient("pan"), ingredient("moon dust")]},
              "Sea Broth": {"verdicts": verdicts(2, n2="unclear")}}
    gateway = Gateway(OUTLINE, facts, audits, {"Smoked Eel": {"verdicts": verdicts(2, n2="not_used")}})
    result = extract(tmp_path, gateway)
    assert names(dish(result, 1)["ingredients"]) == ["River eel", "Sea fennel", "Bog fennel"]
    assert dish(result, 1)["ingredients_complete"]
    broth = dish(result, 2)
    assert names(broth["ingredients"]) == ["Blue kelp"]
    assert [(h["name"], h["kind"], h["evidence"][0]["text"]) for h in broth["hedged"]] == [("amber oil", "ingredient", "amber oil")]
    assert reasons(result) == ["audit_not_used", "audit_not_used", "quote_not_in_scope"]
    assert len(gateway.seen("verdicts")) == 1  # only the additions, only once


def test_missing_or_contradictory_verdicts_store_nothing_as_used(tmp_path):
    audit = {"verdicts": [{"number": 1, "verdict": "used"}, {"number": 1, "verdict": "not_used"}, {"number": 9, "verdict": "used"}]}
    eel = dish(extract(tmp_path, Gateway(OUTLINE, {"Smoked Eel": EEL}, {"Smoked Eel": audit})), 1)
    assert not eel["ingredients"] and not eel["techniques"] and len(eel["hedged"]) == 4


@pytest.mark.parametrize("change, facts, reason", [
    (("### Pantry", "Pantry"), EEL["ingredients"], "no_list"),
    (("### Work", "### Pantry"), EEL["ingredients"], "repeated_list"),
    (("- River eel\n- Sea fennel\n- Bog fennel\n", ""), EEL["ingredients"][:1], "empty_list"),
    (("", ""), EEL["ingredients"][:2], "unmatched_item"),
    (("- Bog fennel", "- Bog fennel\nServed with care."), EEL["ingredients"], "unmatched_item"),
    (("- Bog fennel", "- Sea fennel"), EEL["ingredients"][:2], "duplicate_item"),
    (("- Bog fennel\n", ""), EEL["ingredients"], "fact_outside_list"),
    (("- Bog fennel\n", ""), EEL["ingredients"], "hedged_mention"),
])
def test_incomplete_list_reasons(tmp_path, change, facts, reason):
    text = TEXT.replace(*change, 1) if change[0] else TEXT
    audits = {"Smoked Eel": {"verdicts": verdicts(3, n3="unclear")}} if reason == "hedged_mention" else {}
    outline = {**OUTLINE, "lists": {} if reason == "no_list" else OUTLINE["lists"]}
    result = extract(tmp_path, Gateway(outline, {"Smoked Eel": {"ingredients": facts}}, audits), text)
    eel = dish(result, 1)
    assert (eel["ingredients_complete"], eel["completeness_basis"]["ingredients"]["reason"]) == (False, reason)
    assert result["menus"][0]["segmentation"]["incomplete_lists"][f"ingredients.{reason}"] >= 1


def test_list_item_spelt_otherwise_is_matched_by_its_own_quote(tmp_path):
    text = TEXT.replace("- " + SEARING, "- Saltare alla Padella Classica")
    facts = {"techniques": [technique(SEARING, "Saltare alla Padella Classica")]}
    assert dish(extract(tmp_path, Gateway(OUTLINE, {"Smoked Eel": facts}), text), 1)["techniques_complete"]


def test_misspelt_technique_item_completes_the_list_through_its_concept(tmp_path):
    text = TEXT.replace("- " + SEARING, "- Saltare in Padela Classica")
    facts = {"techniques": [technique(SEARING, "cooked classically in the pan")]}
    assert dish(extract(tmp_path, Gateway(OUTLINE, {"Smoked Eel": facts}), text), 1)["techniques_complete"]


def test_dish_list_is_reconciled_and_spans_end_at_outer_headings(tmp_path):
    text = TEXT + "\n## House Special\nGreen moss.\n## Sea Broth\nRed moss.\n# Notices\nWhite moss.\n## Late Plum *\nPlum."
    outline = {**OUTLINE, "dishes": ["Sea Broth", "Smoked Eel", "House Special", 99]}
    facts = {"Late Plum *": {"ingredients": [ingredient("Plum")]},
             "Sea Broth": {"ingredients": [ingredient("Blue kelp"), ingredient("Green moss"), ingredient("White moss")]}}
    result = extract(tmp_path, Gateway(outline, facts), text)
    assert result["menus"][0]["segmentation"]["dish_differences"] == {
        "missing": ["late plum"], "extra": [99], "duplicate": ["sea broth"], "unmatched": ["House Special"], "unheaded": []}
    assert names(dish(result, 2)["ingredients"]) == ["Blue kelp"]
    plum = dish(result, 3)
    assert (plum["name"], plum["title_quote"], names(plum["ingredients"])) == ("Late Plum", "Late Plum *", ["Plum"])


def test_alias_and_subtitle_bind_to_the_canonical_dish(tmp_path):
    text = TEXT.replace("## Smoked Eel", "## Smoky Eel").replace("## Sea Broth", "## Sea Broth - a tale")
    outline = {**OUTLINE, "dishes": ["Smoky Eel", "Sea Broth - a tale"]}
    result = extract(tmp_path, Gateway(outline), text, aliases={"smoky eel": "Smoked Eel"})
    assert [(d["dish_id"], d["name"], d["quote"]) for d in result["menus"][0]["value"]["dishes"]] == [
        (1, "Smoked Eel", "Smoky Eel"), (2, "Sea Broth", "Sea Broth")]


def test_metadata_and_grades_are_checked_and_audited(tmp_path):
    text = TEXT.replace("Light: II.", "Light: II. Tools beyond six (VI+). Nine states at once. Mind: XII. A guest, Bo Lind. Time: I. Pull: I or II.")
    outline = {**OUTLINE, "metadata": [*OUTLINE["metadata"], metadata("planet", "Vega"), metadata("chef", "Ada Reed"), metadata("chef", "Bo Lind")],
               "qualifications": [qualification("Luce", "II", "Light: II"), qualification("LTK", "VI+", "Tools beyond six (VI+)"),
                                  qualification("Psionica", "XII", "Mind: XII"), qualification("Cooking", "I", "Time: I"),
                                  qualification("Gravitazionale", "I", "Pull: I or II"), qualification("Gravitazionale", "II", "Pull: I or II")]}
    audit = {"verdicts": verdicts(8, n4="not_used", n8="used"), "qualifications": [qualification("Quantistica", "9", "Nine states at once")]}
    gateway = Gateway(outline, audits={"MENU": audit})
    result = extract(tmp_path, gateway, text, planets=["Vega", "Lyra"])
    menu = result["menus"][0]["value"]
    assert (menu["restaurant"], menu["planet"], menu["chef"]) == ("Harbour House", "Vega", "Ada Reed")
    assert menu["metadata_evidence"]["chef"]["text"] == "Ada Reed" and menu["metadata_quote"] == "Harbour House"
    assert [(item["name"], item["grade"]) for item in menu["licences"]] == [
        ("Gravitazionale", 2), ("Livello di Sviluppo Tecnologico", 6), ("Luce", 2), ("Quantistica", 9)]
    assert result["metadata_counts"]["licence_unresolved"] == {"unknown_grade": 1, "unknown_qualification": 1}
    assert len(gateway.seen("verdicts")) == 1

    outline = {"dishes": OUTLINE["dishes"], "metadata": [metadata("planet", "Ada Reed"), metadata("chef", "Ada Reed"), metadata("chef", "Vega")]}
    result = extract(tmp_path, Gateway(outline), text, planets=["Vega", "Lyra"])
    assert result["metadata_counts"]["unresolved"] == {"ambiguous_chef": 1, "planet_not_stated": 1, "restaurant_not_stated": 1}


def test_one_licence_per_stored_grade_used_only_and_open_numbers(tmp_path):
    text = TEXT.replace("Light: II.", "Light: II. Tools: VI+, that is VI. Time: I. States: 47, or IX.")
    outline = {**OUTLINE, "metadata": [], "qualifications": [
        qualification("LTK", "VI+", "Tools: VI+"), qualification("LTK", "VI", "that is VI"), qualification("Temporale", "I", "Time: I"),
        qualification("Quantistica", "47", "States: 47"), qualification("Quantistica", "IX", "or IX")]}
    result = extract(tmp_path, Gateway(outline, audits={"MENU": {"verdicts": verdicts(4, n3="unclear")}}), text)
    assert [(item["name"], item["grade"]) for item in result["menus"][0]["value"]["licences"]] == [
        ("Livello di Sviluppo Tecnologico", 6), ("Quantistica", 47)]
    assert result["metadata_counts"]["licence_unresolved"] == {"unclear_qualification": 1, "unknown_grade": 1}


def test_several_used_grades_store_the_highest_with_its_quote(tmp_path):
    text = TEXT.replace("Light: II.", "Once Light: I. Now Light: III. Then Light: II.")
    outline = {**OUTLINE, "qualifications": [qualification("Luce", grade, f"Light: {grade}") for grade in ("I", "III", "II")]}
    result = extract(tmp_path, Gateway(outline), text)
    assert [(item["grade"], item["quote"]) for item in result["menus"][0]["value"]["licences"]] == [(3, "Light: III")]
    assert not result["metadata_counts"]["licence_unresolved"]


@pytest.mark.parametrize("name, label, grade", [
    ("LTK", "VII", 7), ("LTK", "9", 9), ("LTK", "3", None), ("LTK", "6", None), ("Luce", "IX", None),
])
def test_only_an_open_top_grade_admits_a_higher_numeral(name, label, grade):
    ontology = menus.Ontology.model_validate_json(menus.ONTOLOGY.read_text(encoding="utf-8"))
    concept = menus._Reader(None, READER, ontology, []).concept("qualification", name)
    assert menus._grade(concept.id, label, ontology) == grade


def test_qualification_rules_leave_the_dish_audit_unchanged():
    rule = "A qualification is used whenever the text states that it is held with that grade"
    assert rule in menus.MENU_AUDIT_INSTRUCTION
    # Pinned: a change here asks every dish audit again at a price.
    assert menus.digest(menus.DISH_AUDIT_INSTRUCTION) == "e26d258ed1722bf50a77c7d1f4a88dfca9b546de06b169d5427909c2655bc938"
    higher = "a higher numeral when the highest listed one ends with +"
    assert higher in menus.OUTLINE_INSTRUCTION and higher in menus.MENU_AUDIT_INSTRUCTION


def test_legend_needs_a_supported_symbol_with_one_name(tmp_path):
    text = TEXT + "\n* Order of the Tide\n+ Moon Circle\n+ Sun Circle\nX Star Guild"
    legend = [{"symbol": symbol, "name": name, "quote": quote} for symbol, name, quote in (
        ("*", "Order of the Tide", "* Order of the Tide"), ("+", "Moon Circle", "+ Moon Circle"),
        ("+", "Sun Circle", "+ Sun Circle"), ("X", "Star Guild", "X Star Guild"), ("", "Harbour House", "Harbour House"),
        ("%", "Order of the Tide", "* Order of the Tide"), ("*", "Reef Order", "* Order of the Tide"),
        ("*", "!", "* Order of the Tide"), ("*", "Order", "Absent line"))]
    result = extract(tmp_path, Gateway({**OUTLINE, "legend": legend}), text)
    menu = result["menus"][0]
    assert [entry["name"] for entry in menu["value"]["dietary_legend"]] == ["Order of the Tide"]
    assert [u["name"] for u in menu["segmentation"]["unresolved_names"]] == [
        "Star Guild", "Harbour House", "Order of the Tide", "Reef Order", "!", "Order"]


def test_other_headings_end_a_dish_and_an_unheaded_title_is_reported(tmp_path):
    text = TEXT.replace("### Pantry", "## Pantry") + "\n## Drinks\nGreen moss.\n## Late Plum\nPlum.\n# Notices\nWhite moss.\nSea Broth"
    facts = {"Smoked Eel": EEL, "Late Plum": {"ingredients": [ingredient("Plum"), ingredient("White moss")]},
             "Sea Broth": {"ingredients": [ingredient("Green moss")]}}
    result = extract(tmp_path, Gateway({**OUTLINE, "dishes": [*OUTLINE["dishes"], "Late Plum"]}, facts), text)
    assert dish(result, 1)["ingredients_complete"]  # a list heading at the level of the dish stays inside it
    assert not dish(result, 2)["ingredients"] and names(dish(result, 3)["ingredients"]) == ["Plum"]
    # "Sea Broth" alone in a text block is not reported: its heading is bound.
    assert result["menus"][0]["segmentation"]["dish_differences"]["unheaded"] == []
    result = extract(tmp_path, Gateway(), TEXT + "\nLate Plum")
    assert result["menus"][0]["segmentation"]["dish_differences"]["unheaded"] == ["late plum"]


def test_names_join_across_menus_by_key_registry_and_decision(tmp_path):
    other = ("# Harbour House\n## Late Plum\nThe eel of the river, eels of river, bog-fennel leaf, warm sauce, grey salt, salt grey, "
             "ash berry, hot sauce, sweet root, root sweet.\nPetali di Ecco")
    facts = {"Smoked Eel": EEL, "Late Plum": {"ingredients": [ingredient(name) for name in (
        "The eel of the river", "eels of river", "bog-fennel leaf", "warm sauce", "grey salt", "salt grey", "ash berry", "Petali di Ecco", "hot sauce", "sweet root", "root sweet")]}}
    decisions = {"The eel of the river": ("existing", "River eel"), "eels of river": ("existing", "river eel"),
                 "bog-fennel leaf": ("existing", "Unheard of"), "warm sauce": ("not_specific", None),
                 "salt grey": ("existing", "grey salt"), "hot sauce": ("existing", "warm sauce"),
                 "root sweet": ("existing", "sweet root"), "sweet root": ("existing", "root sweet"), "ash berry": (None, None), "Petali di Ecco": ("existing", "Petalli di Eco")}
    gateway = Gateway({**OUTLINE, "dishes": [*OUTLINE["dishes"], "Late Plum"]}, facts, names=decisions)
    result = extract(tmp_path, gateway, TEXT, other)
    [request] = gateway.seen("namedecisions")
    [limit] = [r["max_completion_tokens"] for r, _ in gateway.requests if "NAMES:" in r["messages"][1]["content"]]
    assert limit == 24000
    registry = json.loads(re.search(r"REGISTRY:\n(.*)", request)[1])
    assert {"River eel", "Sea fennel", "Petalli di Eco"} <= set(registry) and "ash berry" not in registry
    # One use of each spelling of the eel: the first in order; a registered substance no menu spells so takes the menu's.
    assert names(dish(result, 1)["ingredients"])[0] == names(dish(result, 3, 1)["ingredients"])[0]
    assert names(dish(result, 3, 1)["ingredients"])[1:] == [
        "bog-fennel leaf", "grey salt", "ash berry", "hot sauce", "root sweet", "Petali di Ecco"]  # a cycle is one name
    assert reasons(result) == ["not_specific_name"]
    assert sorted(u["name"] for u in result["menus"][1]["segmentation"]["unresolved_names"]) == ["ash berry", "bog-fennel leaf", "hot sauce"]


def test_failed_requests_fail_only_their_menu(tmp_path):
    second = TEXT.replace("Smoked Eel", "Late Plum").replace("Sea Broth", "Unknown")
    outline = {**OUTLINE, "dishes": [*OUTLINE["dishes"], "Late Plum"]}
    for key in (("menuoutline", "Unknown"), ("dishfacts", "Late Plum"), ("dishaudit", "Late Plum"), ("menuaudit", "Unknown")):
        gateway = Gateway(outline, {"Smoked Eel": EEL}, errors={key: ProviderError("fixed message")})
        result = extract(tmp_path, gateway, TEXT, second)
        assert failed_documents(result) == [{"source": "Menu/1.pdf", "error_type": "ProviderError", "message": "fixed message"}]
        assert [record["source"] for record in result["menus"]] == ["Menu/0.pdf"]
    gateway = Gateway(outline, {"Smoked Eel": EEL})
    gateway.dishfacts = lambda user: "{}"
    assert [f["error_type"] for f in failed_documents(extract(tmp_path, gateway))] == ["ValidationError"]
    gateway = Gateway(outline, {"Sea Broth": {"ingredients": [ingredient("Blue kelp")]}},
                      errors={("namedecisions", "Blue kelp"): ProviderError("fixed message")})
    assert [f["source"] for f in failed_documents(extract(tmp_path, gateway, TEXT, second))] == ["Menu/0.pdf"]


def test_lost_response_stops_the_extraction(tmp_path):
    gateway = Gateway(OUTLINE, errors={("dishfacts", "Smoked Eel"): LostResponseError("lost")})
    with pytest.raises(LostResponseError):
        extract(tmp_path, gateway)
    assert not gateway.seen("dishaudit") and not (tmp_path / "out.json").exists()


def test_lost_or_failed_request_sends_no_further_ones(tmp_path):
    text = TEXT + "\n## Late Plum\nPlum.\n## Fourth\nFig."
    outline = {**OUTLINE, "dishes": [*OUTLINE["dishes"], "Late Plum", "Fourth"]}
    mapping = {**MAPPING, "fourth": 4}
    late, asked = threading.Event(), []

    class Slow(Gateway):
        def dishfacts(self, user):
            title = re.search(r"DISH TITLE:\n(.*)", user)[1]
            asked.append(title)
            if title == "Sea Broth":
                late.wait(0.5)  # keeps the caller here, so that only the reader can drop what is queued
            elif title == "Late Plum":
                raise LostResponseError("lost")
            elif title == "Fourth":
                late.set()
            return super().dishfacts(user)

    with patch.object(menus, "read_layout", blocks_of), pytest.raises(LostResponseError):
        extract_corpus(manifest(text), mapping, Slow(outline), tmp_path / "out.json",
                       config={"menu_reader": {**READER, "workers": 2}})
    assert "Fourth" not in asked

    gateway = Gateway(OUTLINE, errors={("dishfacts", "Smoked Eel"): ProviderError("fixed message")})
    extract(tmp_path, gateway, reader={**READER, "workers": 1})
    assert len(gateway.seen("dishfacts")) == 1


def test_prompts_are_part_of_the_identity():
    before = menus.identity(READER)
    for prompt in ("OUTLINE", "FACTS", "DISH_AUDIT", "MENU_AUDIT", "NAMES"):
        with patch.object(menus, f"{prompt}_INSTRUCTION", "changed"):
            assert menus.identity(READER)["prompt_hash"] != before["prompt_hash"]
    with patch.object(menus, "REQUEST_VERSIONS", {**menus.REQUEST_VERSIONS, "menu_names": "changed"}):
        assert menus.identity(READER) != before


def test_requests_do_not_depend_on_other_menus_or_workers_and_fit_the_gateway(tmp_path):
    other = "# Hill House\n## Late Plum\nPlum."
    outline = {**OUTLINE, "dishes": [*OUTLINE["dishes"], "Late Plum"]}

    def read(*texts, workers=1):
        gateway = Gateway(outline, {"Smoked Eel": EEL, "Late Plum": {"ingredients": [ingredient("Plum")]}})
        return gateway, extract(tmp_path, gateway, *texts, reader={**READER, "workers": workers})

    (one, _), (both, first), (_, again) = read(TEXT), read(TEXT, other), read(TEXT, other, workers=4)
    assert first == again
    assert one.requests and all(request in both.requests for request in one.requests)
    checker = OpenAIGateway(tmp_path, tmp_path / "ledger", ROOT / "config/models-gpt-6-luna.json")
    for request, _ in both.requests:
        checker._bounds("chat/completions", request)
        assert request["messages"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}


def test_without_the_key_the_reader_is_not_used(tmp_path):
    class Legacy(Gateway):
        def menu(self, user):
            return {"dishes": []}

    gateway = Legacy()
    with patch.object(menus, "read_menus", side_effect=AssertionError("read")):
        result = extract_corpus(manifest(TEXT), MAPPING, gateway, tmp_path / "out.json")
    assert len(gateway.requests) == 1 and "menu_reader" not in result and "menu_reader" not in result["config"]
    assert "completeness_basis" not in result["menus"][0]["value"]["dishes"][0]


@pytest.mark.parametrize("reader", [{}, {"chat_model": "m"}, {**READER, "workers": 0}, {**READER, "other": 1}, "m"])
def test_invalid_reader_configuration(reader):
    with pytest.raises(ValueError, match="menu_reader"):
        menus.identity(reader)


def test_shipped_configuration_differs_only_where_it_must():
    plain, read = (json.loads((ROOT / f"config/{name}.json").read_text()) for name in ("planner", "planner-menus"))
    menus.identity(read.pop("menu_reader"))
    # The rule documents are read again, so no earlier extraction model is named.
    assert plain.pop("extraction_chat_model")
    changed = {key for key in plain if plain[key] != read[key]}
    assert set(plain) == set(read) and changed == {"extraction", "store"}


def test_extract_and_answer_share_the_extraction_and_notice_another_reader():
    case = test_failures.FailedDocumentTests()
    case.setUp()
    try:
        case.config |= {"chat_model": "gpt-6-luna", "menu_reader": READER, "top_k": 5}
        (case.root / "config.json").write_text(json.dumps(case.config))
        (case.root / "mapping.json").write_text(json.dumps(MAPPING))
        (case.root / "ingested.json").write_text(json.dumps(manifest(TEXT)))
        from hackapizza.qa import pipeline
        made, reused = Gateway(OUTLINE, {"Smoked Eel": EEL}), Gateway(OUTLINE, {"Smoked Eel": EEL})
        with patch.object(menus, "read_layout", blocks_of):
            assert case.extract(made)[0] == 0
            with case.patched(reused):
                pipeline.prepare_assets(case.config)[2].close()
        assert sorted(map(str, made.requests)) == sorted(map(str, reused.requests))
        assert (case.root / "out.json").read_text() == (case.root / "extraction.json").read_text()
        with case.patched(reused):
            pipeline.prepare_assets({**case.config, "menu_reader": {**READER, "workers": 1}})[2].close()
            plain = {key: value for key, value in case.config.items() if key != "menu_reader"}
            for config in (plain, {**case.config, "menu_reader": {**READER, "reasoning_effort": "high"}}):
                with pytest.raises(ValueError, match="Stale extraction"):
                    pipeline.prepare_assets(config)
    finally:
        case.doCleanups()


def test_unfamiliar_pdf_is_read_into_the_store(tmp_path):
    """Other titles, list words and a qualification table, through the real layout, extraction and store."""
    def row(y, left, right):
        return [(60, y, 10, False, left), (300, y, 10, False, " " + right)]

    def dish_page(title, prose, pantry, work):
        lines = [line(800, title, size=14, bold=True), line(770, LONG), line(756, prose)]
        y = 730
        for heading, items in (("What goes in", pantry), ("How it is done", work)):
            lines.append(line(y, heading, size=12, bold=True))
            lines += [line(y - 16 * n, item, x=90) for n, item in enumerate(items, 1)]
            y -= 16 * len(items) + 30
        return lines

    (tmp_path / "Menu").mkdir()
    path = make_pdf(tmp_path / "Menu/harbour.pdf", [
        [line(800, "The Quiet Harbour", size=20, bold=True), line(770, "At the stove: Ada Reed"), line(740, LONG),
         row(700, "Certificate", "Held"), row(684, "Mastery of light", "III"), row(668, "States at once", "12"),
         line(630, "Marks", size=14, bold=True), line(610, "* Order of the Tide")],
        dish_page("Smoked Eel *", "with river eel and a veil of black salt, smoked by a sensory psionic fire.",
                  ["River eel", "Sea fennel", "Black salt"], [SMOKING]),
        dish_page("Sea Broth", "with blue kelp and never any river eel, sauteed.", ["Blue kelp"], [SEARING])])
    doc = {**parse_document(path), "source": "Menu/harbour.pdf"}
    outline = {"dishes": ["Smoked Eel *", "Sea Broth"], "lists": {"What goes in": "ingredients", "How it is done": "techniques"},
               "metadata": [metadata("restaurant", "The Quiet Harbour"), metadata("chef", "Ada Reed", "At the stove: Ada Reed")],
               "qualifications": [qualification("Luce", "III", "Mastery of light | III"), qualification("Quantistica", "12", "States at once | 12")],
               "legend": [{"symbol": "*", "name": "Order of the Tide", "quote": "* Order of the Tide"}]}
    facts = {"Smoked Eel *": {"ingredients": [ingredient(n) for n in ("River eel", "Sea fennel", "Black salt")],
                              "techniques": [technique(SMOKING, "smoked by a sensory psionic fire")]},
             "Sea Broth": {"ingredients": [ingredient("Blue kelp"), ingredient("river eel")], "techniques": [technique(SEARING)]}}
    gateway = Gateway(outline, facts, {"Sea Broth": {"verdicts": verdicts(3, n2="not_used")}})
    result = extract_corpus({"documents": [doc]}, MAPPING, gateway, tmp_path / "out.json",
                            config={"menu_reader": READER}, data=tmp_path)
    assert not failed_documents(result) and reasons(result) == ["audit_not_used"]
    store = sqlite3.connect(build_store(result, {("P", "P"): 0}, tmp_path / "store.sqlite", mapping=MAPPING))
    rows = lambda query: store.execute(query).fetchall()  # noqa: E731
    assert rows("SELECT name,chef FROM restaurants") == [("the quiet harbour", "ada reed")]
    assert rows("SELECT name,grade FROM licences ORDER BY name") == [("luce", 3), ("quantistica", 12)]
    assert rows("SELECT id,name,ingredients_complete,techniques_complete FROM dishes ORDER BY id") == [
        (1, "smoked eel", 1, 1), (2, "sea broth", 1, 1)]
    assert rows("SELECT dish_id,name FROM ingredients ORDER BY dish_id,name") == [
        (1, "black salt"), (1, "river eel"), (1, "sea fennel"), (2, "blue kelp")]
    assert rows("SELECT dish_id,name,quote FROM techniques ORDER BY dish_id") == [
        (1, SMOKING.lower(), "smoked by a sensory psionic fire"), (2, SEARING.lower(), SEARING)]
    assert rows("SELECT dish_id,name,marked FROM dietary ORDER BY dish_id") == [
        (1, "order of the tide", 1), (2, "order of the tide", 0)]
    assert {page for page, in rows("SELECT page FROM fact_spans WHERE dish_id=1")} == {2}
    store.close()


def test_refused_candidate_returns_with_the_corrected_record(tmp_path):
    audit = {"verdicts": verdicts(1, n1="not_used"), "ingredients": [ingredient("Blue kelp", "Blue kelp with")]}
    gateway = Gateway(OUTLINE, {"Sea Broth": {"ingredients": [ingredient("Blue kelp")]}}, {"Sea Broth": audit})
    result = extract(tmp_path, gateway)
    assert [e["text"] for e in dish(result, 2)["ingredients"][0]["evidence"]] == ["Blue kelp with"]
    assert len(gateway.seen("verdicts")) == 1 and not reasons(result)


@pytest.mark.parametrize("quote, source", [
    ("cooked clasically in the pan over sea fennel", "cooked classically in the pan over sea fennel"),
    ("fennel and bog fennel, never with blak salt", "fennel and bog fennel, never with black salt"),
    ("fennel and bog fennel, ever with black salt", None),  # the negation is lost
    ("cooked classically in 3 pans over sea fennel", None),
])
def test_a_miscopied_quote_takes_the_source_text(tmp_path, quote, source):
    gateway = Gateway(OUTLINE, {"Smoked Eel": {"techniques": [technique(SEARING, quote)]}})
    result = extract(tmp_path, gateway)
    assert [t["quote"] for t in dish(result, 1)["techniques"]] == ([source] if source else [])
    assert reasons(result) == ([] if source else ["quote_not_in_scope"])


def test_miscopied_quote_rule_refuses_negations_the_words_allow():
    from hackapizza.ontology import miscopied
    text = "the sauce is mai stirred in the large copper pot"
    quote = "the sauce is ma stirred in the large copper pot"
    assert miscopied(text, [(0, len(text), text)], quote) is None


def test_miscopied_quote_rule_refuses_when_a_second_place_is_as_plausible():
    from hackapizza.ontology import miscopied
    sentence, quote = "stir the broth in the copper pot", "stir the broth in the coper pot"
    assert miscopied(sentence, [(0, len(sentence), sentence)], quote) == (0, len(sentence))
    text = f"{sentence} {sentence}"
    parts = [(at, at + len(sentence), sentence) for at in (0, len(sentence) + 1)]
    assert miscopied(text, parts, quote) is None


def test_rejected_metadata_names_its_field_and_no_source_text(tmp_path):
    outline = {**OUTLINE, "metadata": [metadata("restaurant", "Absent Inn")],
               "qualifications": [qualification("Luce", "II", "Absent words")]}
    failures = extract(tmp_path, Gateway(outline))["failures"]
    assert sorted(f["location"][0] for f in failures) == ["licences", "restaurant"]
    assert all("Absent" not in json.dumps(f) for f in failures)


def test_a_near_spelling_resolves_only_to_a_single_concept():
    ontology = menus.Ontology.model_validate_json(menus.ONTOLOGY.read_text(encoding="utf-8"))
    reader = menus._Reader(None, READER, ontology, [])
    for kind, misspelt, name in (("technique", "Saltare in Padela Classica", SEARING),
                                 ("qualification", "Gravitazionle", "Gravitazionale")):
        [concept] = [c for c in ontology.concepts if c.name == name]
        assert reader.concept(kind, misspelt).id == concept.id
        assert reader.concept(kind, "Lunar Folding").id is None
        ontology.concepts.append(concept.model_copy(update={"id": concept.id + "-2", "name": name + "e", "aliases": []}))
        assert reader.concept(kind, misspelt).id is None


def test_an_unlisted_opposite_of_a_technique_stays_unresolved():
    ontology = menus.Ontology.model_validate_json(menus.ONTOLOGY.read_text(encoding="utf-8"))
    reader = menus._Reader(None, READER, ontology, [])
    listed, opposite = (f"Stagionatura Nebulare a {word} per Risonanza Quantica" for word in ("Freddo", "Caldo"))
    [sample] = [c for c in ontology.concepts if c.name == SEARING]
    ontology.concepts.append(sample.model_copy(update={"id": "technique:invented", "name": listed, "aliases": []}))
    assert menus.near(opposite, listed)  # close letters alone would take it
    assert reader.concept("technique", opposite).id is None


def test_manual_wording_of_a_qualification_is_an_alias_shown_to_the_model():
    ontology = menus.Ontology.model_validate_json(menus.ONTOLOGY.read_text(encoding="utf-8"))
    reader = menus._Reader(None, READER, ontology, [])
    wording = "Grado di influenza di livello tecnologico"
    assert reader.concept("qualification", wording).id == "qualification:livello-di-sviluppo-tecnologico"
    assert f'"aliases": ["{wording}", "LTK"]' in reader.metadata


@pytest.mark.parametrize("text, chosen", [
    (TEXT + "\nAlso at Tide Inn.", "Harbour House"),
    (TEXT + "\n# Tide Inn\nWelcome.", None),
    (TEXT.replace("# Harbour House", "Harbour House") + "\nAlso at Tide Inn.", None),
])
def test_a_name_in_a_heading_outranks_names_in_prose(tmp_path, text, chosen):
    outline = {**OUTLINE, "metadata": [metadata("restaurant", "Harbour House"), metadata("restaurant", "Tide Inn")]}
    result = extract(tmp_path, Gateway(outline), text)
    assert result["menus"][0]["value"]["restaurant"] == chosen


def test_names_request_counts_the_dishes_of_each_name(tmp_path):
    gateway = Gateway(OUTLINE, {name: {"ingredients": [ingredient("fennel")]} for name in ("Smoked Eel", "Sea Broth")})
    extract(tmp_path, gateway, TEXT.replace("Blue kelp", "Blue fennel"))
    assert "fennel -- dishes: 2 -- quote:" in gateway.seen("namedecisions")[0]


def test_a_stage_keeps_its_keys_when_another_one_changes(tmp_path):
    def keys(change, value):
        gateway = Gateway(OUTLINE, {"Smoked Eel": EEL, "Sea Broth": {"ingredients": [ingredient("Blue kelp")]}})
        with patch.object(menus, change, value):
            extract(tmp_path, gateway)
        split = {True: [], False: []}
        for request, config_hash in gateway.requests:
            split["NAMES:" in request["messages"][1]["content"]].append((json.dumps(request), config_hash))
        return split

    before = keys("VERSION", menus.VERSION)
    for change, value in (("NAMES_INSTRUCTION", "changed"),
                          ("REQUEST_VERSIONS", {**menus.REQUEST_VERSIONS, "menu_names": "changed"}),
                          ("VERSION", "changed")):
        after = keys(change, value)
        assert after[False] == before[False]
        assert (after[True] == before[True]) == (change == "VERSION")


@pytest.mark.parametrize("title, following", [
    ("Late Plum", "## Drinks"),  # a title that is not a heading ends at any heading
    ("## Late Plum", "### Fourth"),  # a dish ends where the next one starts, however deep
])
def test_a_dish_ends_at_the_next_heading_or_title(tmp_path, title, following):
    text = f"{TEXT}\n{title}\nPlum.\n{following}\nFig."
    outline = {**OUTLINE, "dishes": [*OUTLINE["dishes"], "Late Plum", *(["Fourth"] if "Fourth" in following else [])]}
    gateway = Gateway(outline)
    with patch.object(menus, "read_layout", blocks_of):
        extract_corpus(manifest(text), {**MAPPING, "fourth": 4}, gateway, tmp_path / "out.json",
                       config={"menu_reader": READER})
    [plum] = [user for user in gateway.seen("dishfacts") if "DISH TITLE:\nLate Plum" in user]
    assert "Plum." in plum and "Fig." not in plum
