"""Invented workshop handbook and a fake gateway: no network, no ledger, no corpus text."""
import importlib.util
import json
from pathlib import Path

import pytest

from hackapizza import ontology
from hackapizza.ontology import Ontology, build, extract, passages, resolve, CoverageReply, Reply

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_ontology", ROOT / "scripts/build_ontology.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

HANDBOOK = """Guild handbook. Glazing is a finishing method: raku firing and salt
glazing belong to it. Kiln permits come in grades Bronze, Silver+, Aurum, in rising order.
Anyone may act at grade Bronze.
Raku firing needs a Kiln permit of Silver+ or better and exactly 3 fume badges.
Fume badges are counted without upper bound.
Cobalt oxide has toxicity 7. Substances with toxicity from 5 (included) to 9 are limited to 2 grams per jar.
Wet cobalt must never be stored overnight.
Welcome to the guild!"""


def reply(**values):
    return {**{name: [] for name in Reply.model_fields}, **values}


def concept(name, kind, quote, aliases=(), definition=None):
    return {"name": name, "kind": kind, "aliases": list(aliases), "definition": definition, "quote": quote}


def condition(qualification, grade, comparator="at_least"):
    return {"qualification": qualification, "comparator": comparator, "grade": grade}


def limit(**values):
    return {"scope": "property", "target": "toxicity", "category": None,
            "applies_to": "category" if values.get("category") else "all_substances", "low": 5, "high": 9, "low_inclusive": True,
            "high_inclusive": None, "amount": 2, "unit": "grams", "basis": "unstated",
            "quote": "limited to 2 grams per jar", **values}


PERMITS = "Kiln permits come in grades Bronze, Silver+, Aurum"
NEEDS = "Raku firing needs a Kiln permit of Silver+ or better and exactly 3 fume badges."
FIRST = reply(
    concepts=[concept("Raku firing", "technique", "raku firing and salt glazing belong to it"),
              concept("Glazing", "category", "Glazing is a finishing method"),
              concept("Kiln permit", "qualification", PERMITS),
              concept("Fume badge", "qualification", "Fume badges are counted", ["fume badges"]),
              concept("Cobalt oxide", "substance", "Cobalt oxide has toxicity 7"),
              concept("toxicity", "property", "Cobalt oxide has toxicity 7"),
              concept("Phantom", "technique", "this sentence is invented")],
    grades=[{"qualification": "Kiln permit", "open_numeric": False, "quote": PERMITS,
             "labels": [{"label": g, "quote": PERMITS} for g in ("Bronze", "Silver+", "Aurum")]},
            {"qualification": "Fume badge", "open_numeric": True, "labels": [],
             "quote": "Fume badges are counted without upper bound."}],
    memberships=[{"concept": "il Raku  firing", "kind": "technique", "category": "Glazing",
                  "quote": "raku firing and salt\nglazing belong to it"}],
    requirements=[{"technique": "Raku firing", "quote": NEEDS,
                   "all_of": [condition("Kiln permit", "Silver+"), condition("fume badges", "3", "exactly")]},
                  {"technique": "Raku firing", "quote": NEEDS, "all_of": [condition("Kiln permit", "Gold")]},
                  {"technique": "Sgraffito", "quote": "exactly 3 fume badges.", "all_of": [condition("Kiln permit", "Aurum")]}],
    property_values=[{"substance": "Cobalt oxide", "property": "toxicity", "value": 7,
                      "quote": "Cobalt oxide has toxicity 7"}],
    limits=[limit(), limit(low=9, high=5)])
SECOND = {**reply(defaults=[{"qualification": "Kiln permit", "grade": "Bronze",
                             "quote": "Anyone may act at grade Bronze."}]), "not_expressible": [1, 99]}


class Gateway:
    config = {"default_chat_model": "fake", "models": {"fake": {"reasoning_effort": "low"}},
              "limits": {"max_completion_tokens": 100}}

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def invoke(self, request, **identity):
        assert identity["stage"] == "ontology"
        self.requests.append(request)
        content = json.dumps(self.replies.pop(0))
        return type("Result", (), {
            "response": {"choices": [{"message": {"content": content}}]},
            "metadata": {"cache_hit": False, "cost_usd": "0.001", "reserved_usd": "0.01",
                         "usage": {"input_tokens": 5, "cached_input_tokens": 0, "output_tokens": 7}}})()


def run(*replies, mapping=None, documents=(("handbook", "abc", HANDBOOK),)):
    return extract(list(documents), Gateway(*replies), config={}, mapping=mapping)[0]


def test_records_checks_and_coverage_recovery():
    gateway = Gateway(FIRST, SECOND)
    result, metadata = extract([("handbook", "abc", HANDBOOK)], gateway, config={})
    assert len(metadata) == 2
    passages = gateway.requests[1]["messages"][2]["content"]
    assert "[1] " in passages and "] Wet cobalt must never be stored overnight." in passages
    assert "] Anyone may act at grade Bronze." in passages and "(context) " in passages
    assert "] Raku firing needs" not in passages

    assert [c.id for c in result.concepts] == [
        "category:glazing", "property:toxicity", "qualification:fume-badge", "qualification:kiln-permit",
        "substance:cobalt-oxide", "technique:raku-firing"]
    permits = next(g for g in result.grades if not g.open_numeric)
    assert [g.label for g in permits.labels] == ["Bronze", "Silver+", "Aurum"]
    [requirement] = result.requirements
    assert [(c.grade, c.comparator) for c in requirement.all_of] == [("Silver+", "at_least"), ("3", "exactly")]
    [only] = result.limits
    assert (only.scope.low_inclusive, only.scope.high_inclusive, only.basis) == (True, None, "unstated")
    assert [d.grade for d in result.defaults] == ["Bronze"]  # recovered by the second reading
    assert result.memberships[0].concept == "technique:raku-firing"

    reasons = " | ".join(u.reason for u in result.unresolved)
    for expected in ("quote does not occur", "grade 'Gold'", "unknown technique: Sgraffito",
                     "invalid interval", "relevant but not expressible"):
        assert expected in reasons
    [coverage] = result.coverage
    assert coverage.recovered == 1 and coverage.unresolved >= 1 and coverage.irrelevant >= 1
    assert coverage.captured >= 5
    assert Ontology.model_validate_json(result.model_dump_json()) == result


def test_names_mapping_candidates_conflicts_and_idempotence():
    memo = "Raku fired pots. L’Raku firing is dangerous. Cobalt oxide has toxicity 8. Rakuware."
    other = reply(
        concepts=[concept("Raku firings", "technique", "Raku fired pots"),
                  concept("la Raku Firing", "technique", "L’Raku firing is dangerous"),
                  concept("Rakuware", "technique", "Rakuware.")],
        same_as=[{"name": "Rakuware", "kind": "technique", "existing": "Raku firing"}],
        property_values=[{"substance": "Cobalt oxide", "property": "toxicity", "value": 8,
                          "quote": "Cobalt oxide has toxicity 8."}])
    texts = {"handbook": HANDBOOK, "memo": memo}
    passes = [("handbook", 1, Reply.model_validate(FIRST)), ("memo", 1, Reply.model_validate(other))]
    once = build(texts, passes).result(passes)
    assert build(texts, passes * 2).result(passes * 2) == once
    techniques = {c["id"] for c in once["concepts"] if c["kind"] == "technique"}
    assert techniques == {"technique:raku-firing", "technique:raku-firings", "technique:rakuware"}
    reasons = {(c["first"], c["second"], c["reason"]) for c in once["candidates"]}
    assert ("technique:raku-firing", "technique:raku-firings", "close names") in reasons
    assert ("technique:raku-firing", "technique:rakuware", "proposed same_as") in reasons
    assert [c["relation"] for c in once["conflicts"]] == ["property_values"]
    assert len(once["property_values"]) == 2

    mapped = build(texts, passes, {"technique": {"Rakuware": "Raku firing"}}).result(passes)
    [merged] = [c for c in mapped["concepts"] if c["id"] == "technique:raku-firing"]
    assert "Rakuware" in merged["aliases"] and merged["name"] == "Raku firing"
    with pytest.raises(ValueError):
        build(texts, passes, {"technique": {"a": "b", "b": "c"}})


def test_slug_collision_is_order_independent():
    text = "Use a-b. Use a b."
    items = [concept("a-b", "technique", "Use a-b."), concept("a b", "technique", "Use a b.")]
    ids = []
    for order in (items, items[::-1]):
        passes = [("s", 1, Reply.model_validate(reply(concepts=order)))]
        ids.append([c["id"] for c in build({"s": text}, passes).result(passes)["concepts"]])
    assert ids[0] == ids[1] and len(set(ids[0])) == 2


def test_resolve_never_guesses():
    result = run(FIRST, SECOND)
    assert resolve(result, "technique", "il raku firing").id == "technique:raku-firing"
    assert resolve(result, "qualification", "Fume Badges").id == "qualification:fume-badge"
    unknown = resolve(result, "technique", "Raku fire")
    assert unknown.id is None and unknown.candidates == ["technique:raku-firing"]
    assert resolve(result, "substance", "Raku firing").id is None


def test_script_writes_deterministic_output(tmp_path, capsys):
    manifest = {"documents": [{"source": "handbook", "source_sha256": "abc", "pages": [{"text": HANDBOOK}]}]}
    (tmp_path / "ingested.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({"ingested": str(tmp_path / "ingested.json")}))
    outputs = []
    for name in ("one.json", "two.json"):
        assert script.main(["--config", str(tmp_path / "config.json"), "--sources", "handbook",
                            "--out", str(tmp_path / name)],
                           gateways=lambda config, online: Gateway(FIRST, SECOND)) == 0
        outputs.append((tmp_path / name).read_bytes())
    assert outputs[0] == outputs[1]
    summary = json.loads(capsys.readouterr().out.splitlines()[0])
    assert summary["limits_for_all_substances"] == 1
    assert summary["concepts"] == 6 and summary["cost_usd"] == "0.002" and summary["output_tokens"] == 14
    assert CoverageReply.model_fields.keys() > Reply.model_fields.keys()


def single(text, **records):
    """One reading of one invented text."""
    passes = [("s", 1, Reply.model_validate(reply(**records)))]
    return build({"s": text}, passes).result(passes)


RULES = ("Dyeing is a craft. Vat permit ranks: low, high. Soot badge: any number. Indigo bath needs it. "
         "Madder bath too. Lime is a base.")
VAT = "Vat permit ranks: low, high."
BASE = dict(concepts=[
    concept("Indigo bath", "technique", "Indigo bath needs it", ["the bath"]),
    concept("Madder bath", "technique", "Madder bath too", ["the bath"]),
    concept("Vat permit", "qualification", VAT), concept("Soot badge", "qualification", "Soot badge: any number")],
    grades=[{"qualification": "Vat permit", "open_numeric": False, "quote": VAT,
             "labels": [{"label": g, "quote": VAT} for g in ("low", "high")]},
            {"qualification": "Soot badge", "open_numeric": True, "labels": [], "quote": "Soot badge: any number"}])


def needs(technique, qualification, grade):
    return {"technique": technique, "all_of": [condition(qualification, grade)], "quote": "Indigo bath needs it"}


def grades_of(qualification, *labels, quote=VAT):
    return {"qualification": qualification, "open_numeric": False, "quote": VAT,
            "labels": [{"label": label, "quote": quote if label == "low" else VAT} for label in labels]}


def side(grade):
    return {"qualification": "Vat permit", "grade": grade}


@pytest.mark.parametrize("relation, record, reason", [
    ("grades", grades_of("Vat permit", "high", "high"), "empty or duplicate grade label"),
    ("requirements", needs("Indigo bath", "Soot badge", "low"), "grade 'low' is not a grade"),
    ("requirements", needs("the bath", "Vat permit", "low"),
     "ambiguous technique: the bath (technique:indigo-bath, technique:madder-bath)"),
    ("equivalences", {"first": side("low"), "second": side("top"), "quote": VAT}, "grade 'top'"),
    ("defaults", {"qualification": "Vat permit", "grade": "top", "quote": VAT}, "grade 'top'"),
    ("grades", grades_of("Vat permit", "low", "high", quote="not there"), "(grade of Vat permit)"),
    ("limits", limit(scope="everything", target="Indigo bath", low=None, high=None, quote=VAT), "has no target"),
    ("limits", limit(low=None, high=None, quote=VAT), "without bounds"),
    ("limits", limit(scope="substance", target="Lime", category="Dyeing", low=None, high=None, quote=VAT),
     "only a property range"),
])
def test_rejections(relation, record, reason):
    result = single(RULES, **{**BASE, relation: [*BASE.get(relation, []), record]})
    assert any(reason in u["reason"] for u in result["unresolved"]), result["unresolved"]


def test_a_failed_label_quote_keeps_the_other_labels():
    result = single(RULES, **{**BASE, "grades": [grades_of("Vat permit", "low", "high", quote="not there")]})
    [record] = result["grades"]
    assert [g["label"] for g in record["labels"]] == ["high"] and record["incomplete"]


def test_shared_alias_is_reported_and_the_mapping_joins_it():
    records = {**BASE, "requirements": [needs("the bath", "Vat permit", "low")]}
    result = single(RULES, **records)
    assert {"first": "technique:indigo-bath", "second": "technique:madder-bath",
            "reason": "shared name or alias: the bath"} in result["candidates"]
    assert not result["requirements"]
    passes = [("s", 1, Reply.model_validate(reply(**records)))]
    mapped = build({"s": RULES}, passes, {"technique": {"Madder bath": "Indigo bath"}}).result(passes)
    assert [r["technique"] for r in mapped["requirements"]] == ["technique:indigo-bath"]


def test_equivalence_exhaustive_conflict_and_category_range():
    result = single(RULES, **{
        **BASE,
        "concepts": [*BASE["concepts"], concept("Dyeing", "category", "Dyeing is a craft"),
                     concept("toxicity", "property", "Lime is a base")],
        "equivalences": [{"first": side("low"), "second": side("high"), "quote": VAT}],
        "exhaustive": [{"relation": "grades", "scope": "Vat permit", "scope_kind": "qualification", "quote": VAT}],
        "requirements": [needs("Indigo bath", "Vat permit", "low"), needs("Indigo bath", "Vat permit", "high")],
        "limits": [limit(category="Dyeing", quote=VAT)]})
    [pair] = result["equivalences"]
    assert (pair["first"]["grade"], pair["second"]["grade"]) == ("high", "low")
    assert result["exhaustive"][0]["scope"] == "qualification:vat-permit"
    assert [c["relation"] for c in result["conflicts"]] == ["requirements"]
    assert result["limits"][0]["scope"]["category"] == "category:dyeing"


@pytest.mark.parametrize("mark", ["'", "\u2019", "\u2018", "\u02bc"])
def test_apostrophes_and_elided_articles(mark):
    text = "Take l\u2019woad of the dyer\u2019s vat."
    result = single(text, concepts=[
        concept(f"l{mark}woad", "substance", f"l{mark}woad of the dyer{mark}s vat"),
        concept("woad", "substance", "woad"), concept(f"dyer{mark}s vat", "technique", "vat"),
        concept("dyer's vat", "technique", "vat")])
    assert [c["id"] for c in result["concepts"]] == ["substance:woad", "technique:dyer-s-vat"]
    assert "l\u2019woad of the dyer\u2019s vat" in [e["quote"] for e in result["concepts"][0]["evidence"]]


def test_name_only_quotes_do_not_capture_a_passage():
    text = "Indigo bath is never left open overnight.\nMadder bath"
    gateway = Gateway(reply(concepts=[concept("Indigo bath", "technique", "Indigo bath"),
                                      concept("Madder bath", "technique", "Madder bath")]),
                      {**reply(), "not_expressible": [1]})
    result, _ = extract([("s", "abc", text)], gateway, config={})
    asked = gateway.requests[1]["messages"][2]["content"]
    assert "[1] Indigo bath is never" in asked and "(context) Madder bath" in asked
    [coverage] = result.coverage
    assert (coverage.captured, coverage.unresolved) == (1, 1)


def test_rejected_record_leaves_its_passage_unresolved():
    gateway = Gateway(reply(requirements=[needs("Unheard of", "Vat permit", "low")]), {**reply(), "not_expressible": []})
    result, _ = extract([("s", "abc", "Indigo bath needs it.")], gateway, config={})
    assert (result.coverage[0].unresolved, result.coverage[0].irrelevant) == (1, 0)


def test_long_documents_are_asked_in_parts(monkeypatch):
    monkeypatch.setattr(ontology, "PART_CHARS", 40)
    text = "Vat permit ranks: low, high.\nNothing else here at all.\nMore of nothing at all, truly."
    empty = {**reply(), "not_expressible": []}
    gateway = Gateway(reply(**{**BASE, "concepts": [BASE["concepts"][2]], "grades": BASE["grades"][:1]}),
                      reply(), reply(), empty, empty)
    extract([("s", "abc", text)], gateway, config={})
    assert len(gateway.requests) == 5  # three parts, then two coverage batches
    shared = [r["messages"][1]["content"] for r in gateway.requests]
    assert all(s == shared[0] for s in shared) and shared[0][0]["text"].endswith(text)
    assert shared[0][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    asked = [r["messages"][2]["content"] for r in gateway.requests]
    assert asked[1].endswith("PART:\nNothing else here at all.")
    assert '"grades": ["low", "high"]' in asked[1] and "KNOWN CONCEPTS:\n[]" in asked[0]
    assert "[1] " in asked[3] and "[2] " in asked[4] and "[2] " not in asked[3]


def test_wrapped_lines_are_one_passage():
    text = "The vat is kept\nwarm all night.\nColours:\nred\nBlue"
    assert [p[2] for p in passages(text)] == ["The vat is kept warm all night.", "Colours:", "red", "Blue"]


@pytest.mark.parametrize("mapping, named", [
    ({"techniqe": {}}, "techniqe"),
    ([], "Mapping must be"),
    ({"technique": ["Nobody"]}, "Mapping must be"),
    ({"technique": {"a": 1}}, "Mapping must be"),
    ({"technique": {"a": "b", "A": "c"}}, "two targets"),
])
def test_mapping_errors_come_before_any_request(mapping, named):
    gateway = Gateway(FIRST, SECOND)
    with pytest.raises(ValueError, match=named):
        extract([("handbook", "abc", HANDBOOK)], gateway, config={}, mapping=mapping)
    assert not gateway.requests


def test_the_mapping_never_changes_a_request():
    mapping = {"technique": {"Raku firing": "Pit firing"}, "category": {"Glazing": "Finishes"}}
    gateways = Gateway(FIRST, SECOND), Gateway(FIRST, SECOND)
    for gateway, names in zip(gateways, (None, mapping)):
        result, _ = extract([("handbook", "abc", HANDBOOK)], gateway, config={}, mapping=names)
    assert gateways[0].requests == gateways[1].requests
    assert {"technique:pit-firing", "category:finishes"} <= {c.id for c in result.concepts}


def test_an_unmatched_mapping_entry_is_listed_not_refused():
    mapping = {"technique": {"Nobody": "Elsewhere", "Raku firing": "Pit firing"}}
    result = run(FIRST, SECOND, mapping=mapping)
    assert ontology.unused_mapping(result, mapping) == ["technique: Nobody -> Elsewhere"]


def test_the_reviewed_name_wins_and_everything_follows():
    records = {**BASE, "requirements": [needs("Indigo bath", "Vat permit", "low"),
                                        {**needs("woad dip", "Vat permit", "low"), "quote": "Madder bath too"}]}
    gateway = Gateway(reply(**records), {**reply(), "not_expressible": []})
    mapping = {"technique": {"Indigo bath": "Blue vat", "Madder bath": "Blue vat", "woad dip": "Blue vat"}}
    result, _ = extract([("s", "abc", RULES)], gateway, config={}, mapping=mapping)
    [technique] = [c for c in result.concepts if c.kind == "technique"]
    assert (technique.id, technique.name) == ("technique:blue-vat", "Blue vat")
    assert {"Indigo bath", "Madder bath", "woad dip"} <= set(technique.aliases)
    [requirement] = result.requirements  # two records became one
    assert requirement.technique == technique.id and len(requirement.evidence) == 2
    assert not ontology.unused_mapping(result, mapping)


def test_a_variant_that_is_only_an_alias_still_resolves():
    gateway = Gateway(reply(**{**BASE, "concepts": [*BASE["concepts"][:1], *BASE["concepts"][2:]],
                               "requirements": [{**needs("the bath", "Vat permit", "low"), "quote": "Madder bath too"}]}),
                      {**reply(), "not_expressible": []})
    mapping = {"technique": {"the bath": "Blue vat"}}
    result, _ = extract([("s", "abc", RULES)], gateway, config={}, mapping=mapping)
    assert [r.technique for r in result.requirements] == ["technique:indigo-bath"]
    assert ontology.unused_mapping(result, mapping) == ["technique: the bath -> Blue vat"]


def categories(*links):
    names = sorted({name for link in links for name in link})
    return reply(concepts=[concept(n, "category", "Dyeing is a craft") for n in names],
                 memberships=[{"concept": a, "kind": "category", "category": b, "quote": "Dyeing is a craft"}
                              for a, b in links])


def test_a_membership_in_itself_made_by_joining_is_dropped():
    gateway = Gateway(categories(("Dyeing", "Dye work")), {**reply(), "not_expressible": []})
    result, _ = extract([("s", "abc", "Dyeing is a craft.")], gateway, config={},
                        mapping={"category": {"Dyeing": "Dye work"}})
    assert not result.memberships and not result.unresolved


def test_joining_categories_into_a_cycle_is_refused():
    gateway = Gateway(categories(("Dyeing", "Crafts"), ("Trades", "Dye work")), {**reply(), "not_expressible": []})
    with pytest.raises(ValueError, match="creates a category cycle"):
        extract([("s", "abc", "Dyeing is a craft. Uncited.")], gateway, config={},
                mapping={"category": {"Dye work": "Dyeing", "Crafts": "Trades"}})
    assert len(gateway.requests) == 2  # refused at assembly, after every reading


def test_a_group_can_belong_to_a_larger_group():
    text = "Dyeing is a craft. Vat dyeing"
    result = single(text, concepts=[concept("Dyeing", "category", "Dyeing is a craft"),
                                    concept("Vat dyeing", "category", "Vat dyeing")],
                    memberships=[{"concept": "Vat dyeing", "kind": "category", "category": "Dyeing",
                                  "quote": "Vat dyeing"}])
    [membership] = result["memberships"]
    assert (membership["concept"], membership["category"]) == ("category:vat-dyeing", "category:dyeing")


def test_definitions_conflict_only_between_sources():
    def reading(source, definition):
        item = concept("Lime", "substance", "Lime", definition=definition)
        return (source, 1, Reply.model_validate(reply(concepts=[item])))

    texts = {"a": "Lime", "b": "Lime"}
    same = [reading("a", "a base"), reading("a", "an alkali")]
    result = build(texts, same).result(same)
    assert not result["conflicts"] and result["concepts"][0]["definition"] == "a base"
    [conflict] = build(texts, [*same, reading("b", "a fruit")]).result(same)["conflicts"]
    assert conflict["values"] == ["a base", "a fruit"]


@pytest.mark.parametrize("other, records", [(True, 1), (False, 2)])
def test_limits_differing_in_boundary_flags(other, records):
    stated = limit(quote=VAT, high_inclusive=True)
    result = single(RULES, concepts=[concept("toxicity", "property", "Lime is a base")],
                    limits=[stated, limit(quote="Lime is a base", high_inclusive=None if other else False)])
    assert len(result["limits"]) == records and [c["relation"] for c in result["conflicts"]] == ["limits"]
    if records == 1:
        scope = result["limits"][0]["scope"]
        assert (scope["low_inclusive"], scope["high_inclusive"]) == (True, None)
        assert len(result["limits"][0]["evidence"]) == 2


@pytest.mark.parametrize("source, copied", [
    ("Use the de-\nmoulding knife.", "the de-moulding knife"),
    ("Use the de\u2013moulding knife.", "the de-moulding knife"),
    ("Use the cafe\u0301 knife.", "the caf\u00e9 knife"),
    ("Use the caf\u00e9 knife.", "the cafe\u0301 knife"),
])
def test_quotes_and_names_survive_layout_and_encoding(source, copied):
    name = copied.removeprefix("the ")
    result = single(source, concepts=[concept(name, "technique", copied)],
                    memberships=[])
    assert not result["unresolved"] and len(result["concepts"]) == 1


SHELF = "The amber varnish must rest in the dark for 3 days at grade B+."


LID = ("The amber varnish of the old workshop must not be left on the upper shelf of the long drying room "
       "after the evening bell.")


KEPT = ("The amber varnish goes on in thin coats.", "The painter lets each coat dry in the shade.")
SKIPPED = f"{KEPT[0]} It smells of resin while wet. {KEPT[1]}"


@pytest.mark.parametrize("source, copied, stored", [
    (SHELF, SHELF.replace("varnish", "varnsh"), SHELF),
    ("Keep it dry.\n" + SHELF, "Keep it dry. " + SHELF.replace("amber", "ambre"), "Keep it dry. " + SHELF),
    (SHELF, SHELF.replace("3 days", "8 days"), None),
    (SHELF, SHELF.replace("B+", "B-"), None),
    (SHELF + "\n" + SHELF.replace("dark", "bark"), SHELF.replace("dark", "dask"), None),
    (SHELF, "The amber paint may rest in the light for 3 days at grade B+.", None),
    (LID, LID.replace("varnish", "varnsh"), LID),
    (LID, LID.replace("upper", "lower"), None),
    (LID.replace("upper", "superiore"), LID.replace("upper", "inferiore"), None),
    (LID, LID.replace("not ", ""), None),
    (SKIPPED, f"{KEPT[0]} {KEPT[1]}", SKIPPED),
    (f"Varnishing\n{SKIPPED}", f"{KEPT[0]} {KEPT[1]}", SKIPPED),
    (SKIPPED.replace("It smells", "It never smells"), f"{KEPT[0]} {KEPT[1]}", None),
    (SKIPPED, f"{KEPT[0].replace('thin ', '')} {KEPT[1]}", None),
    (SKIPPED.replace(". It smells", "; it smells"), f"{KEPT[0]} {KEPT[1]}", None),
])
def test_miscopied_quote_takes_the_source_text(source, copied, stored):
    result = single(source, concepts=[concept("amber varnish", "substance", copied)])
    assert [e["quote"] for c in result["concepts"] for e in c["evidence"]] == ([stored] if stored else [])
    assert bool(result["unresolved"]) == (stored is None)


@pytest.mark.parametrize("quote, found", [
    ("The slow soak needs it.", "technique:slow-soak"),
    ("The slow soak and the cold dip need it.", "technique:slow-soak"),
    ("The double slow soak needs it.", None),
    ("The slow soaking needs it.", None),
    ("Something needs it.", None),
])
def test_miscopied_reference_is_read_off_the_quote(quote, found):
    names = ["slow soak", "cold dip", "double slow soak"]
    text = "Vat permit ranks: low, high. slow soak, cold dip, double slow soak.\n" + quote
    reading = reply(concepts=[concept(n, "technique", n) for n in names]
                    + [concept("Vat permit", "qualification", VAT)],
                    grades=[grades_of("Vat permit", "low", "high")],
                    requirements=[{**needs("slow soaak", "Vat permit", "low"), "quote": quote}])
    passes = [("s", 1, Reply.model_validate(reading))]
    builder = build({"s": text}, passes)
    assert [r["technique"] for r in builder.result(passes)["requirements"]] == ([found] if found else [])
    assert len(builder.resolved) == bool(found)


def test_a_different_name_is_not_read_off_the_quote():
    quote = "Unlike the slow soak, this needs it."
    result = single(f"{VAT} {quote}", concepts=[concept("slow soak", "technique", quote),
                                                concept("Vat permit", "qualification", VAT)],
                    grades=[grades_of("Vat permit", "low", "high")],
                    requirements=[{**needs("cold dip", "Vat permit", "low"), "quote": quote}])
    assert not result["requirements"]
    assert any(u["reason"] == "unknown technique: cold dip" for u in result["unresolved"])
    assert not ontology.near("Vat soak 2", "Vat soak 3")


def test_a_source_spelling_of_a_reference_becomes_an_alias():
    text = f"{VAT} The slow soak needs it. Also written slow soaak."
    reading = reply(concepts=[concept("slow soak", "technique", "The slow soak needs it."),
                              concept("Vat permit", "qualification", VAT)],
                    grades=[grades_of("Vat permit", "low", "high")],
                    requirements=[{**needs("slow soaak", "Vat permit", "low"), "quote": "The slow soak needs it."}])
    passes = [("s", 1, Reply.model_validate(reading))]
    concepts = build({"s": text}, passes).result(passes)["concepts"]
    assert next(c for c in concepts if c["kind"] == "technique")["aliases"] == ["slow soaak"]


@pytest.mark.parametrize("where", ["own quote", "referring record"])
def test_a_name_no_source_has_takes_the_source_spelling(where):
    own = "The amber varnish dries." if where == "own quote" else "It dries."
    text = f"{VAT} It dries. The amber varnish dries. Brush amber varnish with care."
    reading = reply(concepts=[concept("amber varnsh", "technique", own),
                              concept("Vat permit", "qualification", VAT)],
                    grades=[grades_of("Vat permit", "low", "high")],
                    requirements=[{**needs("amber varnsh", "Vat permit", "low"), "quote": "Brush amber varnish with care."}
                                  if where == "referring record" else needs("amber varnsh", "Vat permit", "low")
                                  | {"quote": own}])
    gateway = Gateway(reading, {**reply(), "not_expressible": []})
    result, _ = extract([("s", "abc", text)], gateway, config={})
    [technique] = [c for c in result.concepts if c.kind == "technique"]
    assert (technique.id, technique.name, technique.aliases) == ("technique:amber-varnish", "amber varnish", [])
    assert [r.technique for r in result.requirements] == [technique.id]
    assert '"amber varnsh"' in gateway.requests[-1]["messages"][2]["content"]  # requests are unchanged


def test_resolution_is_counted_and_a_category_never_contains_itself():
    gateway = Gateway(reply(concepts=[concept("Dyeing", "category", "Dyeing is a craft")],
                            memberships=[{"concept": "Indigo", "kind": "technique", "category": "Dying",
                                          "quote": "Dyeing is a craft"},
                                         {"concept": "Dyeing", "kind": "category", "category": "Dyeingg",
                                          "quote": "Dyeing is a craft"}],
                            exhaustive=[{"relation": "memberships", "scope": "Dying", "scope_kind": "category",
                                         "quote": "Dyeing is a craft"}]), {**reply(), "not_expressible": []})
    result, _ = extract([("s", "abc", "Dyeing is a craft. Uncited.")], gateway, config={})
    assert result.coverage[0].resolved_from_quote == 1 and not result.memberships
    assert any(u.reason == "a category cannot belong to itself" for u in result.unresolved)


def test_a_passage_is_unresolved_once_with_its_specific_reason():
    text = "The vat must face north."
    entry = {"quote": text, "reason": "orientation"}
    gateway = Gateway(reply(unresolved=[entry, {**entry, "reason": "placement"}, {**entry, "quote": "face north"}]))
    result, _ = extract([("s", "abc", text)], gateway, config={})
    assert [(u.text, u.reason) for u in result.unresolved] == [(text, "orientation"), ("face north", "orientation")]
    rejected = Gateway(reply(requirements=[needs("Unheard of", "Vat permit", "low")]),
                       {**reply(), "not_expressible": [1]})
    result, _ = extract([("s", "abc", "Indigo bath needs it.")], rejected, config={})
    [only] = result.unresolved
    assert only.reason.startswith("unknown ")


RANGED = [concept("toxicity", "property", "Lime is a base"), concept("Dyeing", "category", "Dyeing is a craft")]


@pytest.mark.parametrize("record, reason", [
    (limit(applies_to="category", quote=VAT), "names no category"),
    (limit(category="Dyeing", applies_to="all_substances", quote=VAT), "names a category"),
])
def test_a_range_whose_reach_and_category_disagree_is_refused(record, reason):
    result = single(RULES, concepts=RANGED, limits=[record])
    assert not result["limits"] and [reason in u["reason"] for u in result["unresolved"]] == [True]


def test_a_range_for_all_substances_says_so():
    other = limit(scope="everything", target=None, low=None, high=None, quote=VAT)
    result = single(RULES, concepts=RANGED, limits=[limit(quote=VAT), other])
    assert {x["scope"]["type"]: x["scope"]["applies_to"] for x in result["limits"]} == {
        "property": "all_substances", "everything": None}


@pytest.mark.parametrize("second_source, found", [("a", 1), ("b", 0)])
def test_a_range_both_narrowed_and_not_by_one_source_conflicts(second_source, found):
    def reading(source, record):
        return (source, 1, Reply.model_validate(reply(concepts=RANGED, limits=[record])))

    passes = [reading("a", limit(quote=VAT)), reading(second_source, limit(category="Dyeing", quote=VAT))]
    conflicts = build({"a": RULES, "b": RULES}, passes).result(passes)["conflicts"]
    assert len(conflicts) == found
    assert not found or conflicts[0]["values"] == ["all_substances", "category:dyeing"]


PERMIT = "Kiln permit ranks: low, high."
MISSPELT = "Raku firin needs a permit of high."
NAMING = ("\n".join([PERMIT, "Raku firing is a method.", "Glazing is a craft.", "la Raku firing", MISSPELT,
                     "Glazing happens often.", "Raku firing is forbidden.", "Raku firing hurts.",
                     "Apprentices watch raku firing.", "R\u0338q stays."]))
SAME = [{"name": "Raku firin", "kind": "technique", "existing": "Raku firing"}]
READ = reply(concepts=[concept("Raku firing", "technique", "Raku firing is a method.", ["R"]),
                       concept("Glazing", "category", "Glazing is a craft."),
                       concept("Kiln permit", "qualification", PERMIT)],
             grades=[{"qualification": "Kiln permit", "open_numeric": False, "quote": PERMIT,
                      "labels": [{"label": g, "quote": PERMIT} for g in ("low", "high")]}],
             same_as=SAME, unresolved=[{"quote": "Raku firing is forbidden.", "reason": "a ban"}])
EMPTY = {**reply(), "not_expressible": []}


def second(text):
    """A coverage reply that only repeats the spelling note and refuses one passage."""
    asked = Gateway(READ, EMPTY, EMPTY)
    extract([("s", "abc", text)], asked, config={})
    [line] = [x for x in asked.requests[1]["messages"][2]["content"].split("\n") if x.endswith("Raku firing hurts.")]
    return {**reply(same_as=SAME), "not_expressible": [int(line[1:line.index("]")])]}


def test_uncited_passages_naming_a_concept_are_asked_again():
    gateway = Gateway(READ, second(NAMING), {**reply(same_as=SAME), "not_expressible": []})
    result, _ = extract([("s", "abc", NAMING)], gateway, config={})
    *_, last = gateway.requests
    # not the heading, the category, the declared, the refused or the letter under a mark
    assert last["messages"][2]["content"].split("PASSAGES:\n")[1] == (
        f"[1] {MISSPELT}\n[2] Apprentices watch raku firing.")
    assert last["messages"][:2] == gateway.requests[0]["messages"][:2]
    assert last["response_format"] == gateway.requests[1]["response_format"]
    reason = "names a recorded concept but no record cites it"
    assert [u.text for u in result.unresolved if u.reason == reason] == ["Apprentices watch raku firing.", MISSPELT]
    [coverage] = result.coverage
    assert coverage.rechecked == 2 and coverage.recovered == 0
    assert coverage.captured + coverage.recovered + coverage.unresolved + coverage.irrelevant == len(passages(NAMING))


def test_a_rechecked_record_recovers_its_passage():
    need = {"technique": "Raku firing", "all_of": [condition("Kiln permit", "high")], "quote": MISSPELT}
    gateway = Gateway(READ, second(NAMING), {**reply(requirements=[need]), "not_expressible": []})
    result, _ = extract([("s", "abc", NAMING)], gateway, config={})
    [coverage] = result.coverage
    assert (coverage.rechecked, coverage.recovered) == (2, 1) and len(result.requirements) == 1
    assert MISSPELT not in [u.text for u in result.unresolved]


def test_rechecks_come_after_every_original_request(monkeypatch):
    documents = [("one", "abc", NAMING), ("two", "def", "Glazing is a craft.")]
    replies = [READ, second(NAMING), reply(), EMPTY]
    added = {**reply(concepts=[concept("Salt", "substance", MISSPELT)]), "not_expressible": []}
    gateway = Gateway(*replies, added)
    extract(documents, gateway, config={})
    monkeypatch.setattr(ontology, "mentions", lambda piece, keys: False)
    plain = Gateway(*replies)
    extract(documents, plain, config={})
    assert gateway.requests[:4] == plain.requests and len(gateway.requests) == 5


def test_a_reviewed_spelling_a_source_writes_is_an_alias_without_any_reply_using_it():
    mapping = {"qualification": {"Kiln permits": "Kiln permit", "Oven pass": "Kiln permit"}}
    result = run(FIRST, SECOND, mapping=mapping)
    [held] = [c for c in result.concepts if c.id == "qualification:kiln-permit"]
    assert held.aliases == ["Kiln permits"]
    assert ontology.unused_mapping(result, mapping) == ["qualification: Oven pass -> Kiln permit"]
