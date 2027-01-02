# Evidence-based QA architecture

This is a post-hackathon system. Structured extraction is a hypothesis to evaluate, not an assumed improvement. All model requests use the shared provider gateway, bounded spend reservations and disk cache. Ground truth is never supplied to extraction, retrieval or the planner.

Local PDF, DOCX and HTML parsing produces source hashes and page text. With the text rules, cached menu extraction validates a Pydantic schema for restaurants, planets, chefs, licences, dishes, ingredient quantities and technique multiplicities. Manual/code/blog extraction produces explicit family, licence requirement, ingredient limit and dietary relationship rows, the code's quantity limits and regulated substances, and the quantities blog reviews state. Every extracted record has an exact source quote; failures and unmapped dish names are logged. These checks prove the quote exists, not that the model interpreted it correctly. Parser omissions and extraction mistakes remain measurable risks.

Menu and rule requests use native strict JSON schemas generated from their Pydantic models: every object field is required, extra fields are forbidden, nullable unknowns remain nullable, and quote/name and numeric bounds are retained. Local model defaults are unchanged. Extraction prompt version and schema hashes bind the configuration and cache identity; other JSON producers retain their existing response format. The extraction prompt permits only facts used in the named dish, omits unsupported facts, and keeps unverified lists incomplete. Pydantic and exact-source validation still run after generation; a quote elsewhere in the source does not mechanically prove its association with a particular dish. Validation failures retain call accounting and sanitized field locations/types, never invalid values or full error messages. A failed extraction has no automatic retry.

SQLite stores normalized facts and provenance. Unicode NFC, case folding and whitespace normalization preserve accents; the apostrophe at dish ID 93 is normalized explicitly. Ambiguous alias collisions fail. No pickle or FAISS deserialization is used. Unknown or incomplete ingredient/technique lists are distinct from complete lists with zero matches. The extraction embeds the canonical dish mapping, and the store includes every canonical ID even when extraction missed its menu. Legacy callers can pass `mapping=` to `build_store`; without a mapping the output explicitly reports that the universe is incomplete. New stores carry a schema version; stale stores must be rebuilt at a fresh path.

The question planner receives the instruction and a catalogue of store names without rules (bounded by size), with the question last so that the unchanged text before it can reuse the provider's prefix cache. It emits a bounded typed Boolean tree. An allowlisted compiler emits parameterized SELECT templates against a read-only connection. Nested conjunction/disjunction, membership, exclusions, ingredient and technique counts over named values, chef licences, required licences, technique families (including at least N distinct techniques of one manual category) and inclusive direct planet distances are supported. A category count is true when enough distinct stored technique names belong to it, and false only for a complete technique list whose techniques all have category coverage. Repeated use of one technique is not a predicate: the stored `count` column and its extraction checks are not queried. SQL evaluates each predicate as TRUE, FALSE or NULL for every canonical dish, preserving nested AND, OR and NOT before selecting IDs. Positive membership is true when witnessed; absence is false only for a complete list. Results include matching `ids`, `excluded_ids`, `unresolved_ids`, and `status=partial` when any candidate or the canonical universe remains unresolved. A complete empty set therefore requires every candidate to be excluded. Before execution, plan names resolve to stored names (exact, normalized, then one unambiguous fuzzy match); a `technique has` with one value that names a stored family and no stored technique, exactly or as a near spelling variant, runs as `family has`, recorded as `read_from`.

The planner's structured-output schema (`PlannerPlan` in [`qa/plan.py`](../src/hackapizza/qa/plan.py)) admits only the node and leaf shapes the compiler supports: a group has at least one child and no condition, a negation exactly one child, and each group of fields has its own operators, value count and number. A strict schema cannot require a root on a supported plan, bound a count by the number of named values or forbid repeated values, so those are checked locally. An empty group, or a group carrying a condition, is rejected and never repaired by dropping a constraint. Every `invalid_plan` answer names the violated rule in `rejection`, as fixed text without plan values.

## Failed documents and dish aliases

A document whose request gave no usable response is a failed document; a rejected fact is not. `extract` still writes its file, prints the failed sources and exits 1 if there is any. With the text rules its menu facts then come from the local parser alone; the [menu reader](#menu-reader) stores nothing for that menu. Answering refuses such an extraction unless every failed source is accepted, with `answer --accept-failed SOURCE` (repeatable) or `accepted_failed_documents` in the pipeline configuration. An extraction that the refused run created itself is removed, so a later run with a filled cache extracts again. Acceptance is not part of any request or cache key. The failure entry keeps the message of the gateway's and budget's own errors, and only the type of any other one, whose text may contain source or secret data.

[`config/dish-aliases.json`](../config/dish-aliases.json) maps a reviewed source spelling to its canonical dish name. It applies to validation only, after the responses, so requests and cache keys do not depend on it; a change makes an existing extraction stale.

## Predicates and what the sources support

Every predicate is true, false or unknown. Unknown means that the sources or the extraction do not settle it; it never counts as a match.

| Predicate | True | False |
| --- | --- | --- |
| `ingredient`, `technique` `has`, `at_least` | enough named facts are stored for the dish | complete list without them |
| `ingredient`, `technique` `not_has` | parsed section or complete list without them | a named fact is stored |
| `ingredient`, `technique` `only` | complete list with nothing else | another fact is stored |
| `family` `has`, `at_least` | enough distinct techniques of one manual category | complete technique list, all categories known |
| `restaurant`, `planet`, `chef`, `distance` | menu or blog metadata and the distance matrix match | they are known and do not match |
| `chef_licence` | the restaurant states the grade | never: menus do not list every licence |
| `required_licence` | a technique of the dish requires the grade | complete technique list, all requirements known |
| `chef_licence`, `required_licence` `above_base` | a held or required grade is above the code's base grade of that class | as for the same predicate with a grade |
| `chef_licensed` | every technique of a complete list is covered | a stated grade is below a requirement |
| `dietary` | the title has the order's legend symbol | the menu has the legend, the title has no symbol |
| `known_quantities_legal` | every known regulated ingredient is within its limits | one exceeds a limit |

Not supported, because no source states it: repeated use of one technique, and proof that a whole dish is legal.
A new predicate needs a real dish that is true and one that is false, or a stated reason why false is impossible, as for `chef_licence`. Otherwise the planner must not offer it.

### Legal quantities

Quantitative checks use `known_quantities_legal`. It looks only at the known ingredients of a dish that are in the code's regulated substance table, and at quantities a blog review states about that dish; it is not proof that a dish is legal. A blog percentage is stored in `reviewed_quantities` with its own source, hash and quote, never as a menu quantity: the blog must name one restaurant, the last quoted text before the percentage must match one of its dishes (a leading article is ignored) with no other of its dishes named in between, and the ingredient must be named right before the percentage's parenthesis (two for "entrambi") or after "N% di", and belong to that dish. Only an allow-list of wordings that state one exact share is read (`extract/quantities.py`: `SHARE` for the parenthesis, `INCLUDES` for "N% di"); ranges, bounds, negations, totals, purity, discounts and legal limits are counted as `unaccepted_wording` or left unbound. Unmatched cases give no fact and are counted in `rule_counts`. Every limit whose coefficient class matches the substance applies, so the strictest comparable one decides; the default limit applies only when no class rule matches and every class is resolved. A substance class that cannot be evaluated is unknown. Assumption (approved, not stated by the sources): a percentage with no stated basis is compared with a mass or volume limit as is; "massa o volume" compares with both; two different explicit bases are not comparable. A dish is false when any stated comparable quantity exceeds an applicable limit, true only when it has at least one known regulated ingredient and each has a comparable quantity within all its limits, and unknown otherwise. An ingredient whose name is a near spelling (the resolver's near-variant rule) of a regulated substance, but is not itself one, keeps the dish from being true, never makes it false, and is listed as `unresolved_ingredients`; names are not merged. No unit conversion is done. The provider's `ingredient_limit` rules and menu `quantity`/`unit` fields are still extracted but no predicate reads them.

### Chef licences

Chef compliance (`chef_licensed`) is true only for a complete technique list where every technique has exhaustive requirement coverage, a stated requirement with a known grade, and each requirement is met by a licence the restaurant states or by a base grant the code gives every chef. It is false when the restaurant states a grade of a required class (including LTK) that is below a requirement, with no ungraded statement of that class and no base grant covering it, even on an incomplete list. An unstated class is unknown, never absent. Base grants are read from the code into `licence_categories` and do not change `chef_licence`, which compares stated licences only. `above_base` takes one class, by name or abbreviation, and compares with its base grade; a class without a stored one makes the plan `unsupported`. Unknown rules cannot establish compliance.

### Culinary orders

`dietary` means only that the menu marks the dish for a culinary order; it is not a check of ingredients or permission. A menu's own legend binds each symbol to an order name, and a symbol anywhere in the dish heading line marks the dish; a legend line with several symbols defines no order. It is true for a marked title, false for an unmarked title under a legend that defines the order, and unknown without such a legend or a matched heading line. The order resolves by its legend name, with or without the leading "Ordine dei/degli/di"; fuzzy matching ignores that prefix. Provider-proposed labels never create a mark, and extracted blog restrictions do not establish one.

## Reference concepts

`config/ontology.json` holds what the cooking manual and the Galactic Code define: techniques with their nested categories, licences with ordered grades, licence requirements and defaults, regulated substances with their properties, quantity limits and culinary orders. It is data, not code: each record carries the exact source quote. The [menu reader](#menu-reader) uses it; the question planner does not yet (#39).

`scripts/build_ontology.py` creates it with `src/hackapizza/ontology.py`:

1. The model reads each document in parts, always with the whole document as context.
2. The program accepts a record only if its quote occurs in the source and its references are known. A quote with a small copying error is replaced by the source text; different numbers, grades, negations or words refuse it.
3. A second reading receives the passages that nothing cites. A last one receives the passages that name a recorded concept and still have no record.
4. What remains is listed in `unresolved`; most entries are prose about advantages or equipment. Passages that name no recorded concept and that no record cites are only counted, as `irrelevant`.

Rules for reading and extending it:

- **Grades are ordered labels**, not numbers: `VI+` is its own grade above `VI`. The quantum licence is an open number.
- **A limit on a property range applies only to its category** (`applies_to`), because one substance can have coefficients that belong to several categories.
- **Names join only when they are equal after normalisation or listed in `config/ontology-names.json`**, a reviewed file. It is applied to the finished readings, so correcting it costs nothing; near names are reported in `candidates`.
- **A source that contradicts itself** is recorded with the symbol and listed in `unresolved`. The Code asks a "terzo (II)" technological grade for one technique.

A new definition in the same kinds needs a new reading, not new code. Readings vary between runs, so compare a new file with the committed one before replacing it.

Compared with the definitions the present rules derive (`extract/sections.py`, `extract/rules.py`): the 70 techniques, their categories and 139 of 141 licence requirements are the same. The other two had no readable grade and now have `VI+` and `II`. Both hold the same nine quantity limits; the ontology also records the category each range applies to. Spellings differ from the menus too (the Code writes "Petalli di Eco"), so the menu extraction must report near names instead of losing them.

## Menu reader

With `menu_reader` in the run configuration ([`config/planner-menus.json`](../config/planner-menus.json)), menus are read by `extract/menus.py` instead of one request per menu followed by text rules. The result has the same format, so the store and the planner do not change. Without the key nothing changes.

1. **Layout.** `ingest/layout.py` groups the PDF text into headings with levels, paragraphs, list items and table rows, by position and font. Each block is a span of the ingested text; the two are matched by their non-space characters, because pypdf versions place whitespace differently.
2. **Outline**, one request per menu: metadata, qualifications, legend, and which headings are dishes or lists. Dishes are compared with the canonical names, and the differences are kept in `segmentation.dish_differences`.
3. **Facts**, one request per dish: ingredients in the menu's words, techniques by their name in the ontology.
4. **Audit**, one request per dish and per menu, with another task: judge every record as used, not used or unclear, and look for missing ones. Facts that it adds or corrects are judged once more. Unclear facts are stored as hedged mentions.
5. **Names**, one request for all menus: list items and regulated substances form the registry, and every other ingredient name joins it, is new, or names nothing specific.

The program decides what is stored. A quote must occur in its own dish, and may be repaired only with the same numbers, grades and negations. A technique or qualification must be in the ontology, or differ from one name by a misspelling of its words. What fits nothing is listed in `segmentation.unresolved_names`.

- **Completeness:** a list is complete only when every item is a stored fact and no fact of that kind is outside it. `completeness_basis` gives the heading and the items, or the reason why not. That a printed list is exhaustive is an assumption: no menu says so.
- **Grades:** the highest stated grade of a qualification is stored, because menus also tell how it was earned. Numerals above an open top grade (`VI+`) are accepted.
- **Cache:** each stage has its own key, so changing the prompt of one stage pays only for that stage. The names request depends on all menus.
- **Failure:** a failed or unreadable reply makes its menu a failed document. The reply stays cached; to ask again, change the stage's version in `REQUEST_VERSIONS`.

Not read: text between a section title and the first dish, quantities, and repeated use of a technique.

## Fallback, identity and baselines

The `structured_fallback` ablation runs the same structured planner and executor first. Only `invalid_plan` or `unsupported` status triggers plain hybrid BM25/vector reciprocal rank fusion and a retrieval answer. Partial, unknown and complete empty results are retained without fallback. The returned record keeps the primary status, reason, plan and calls, then appends fallback calls. This is retrieval fallback, not a validated entity-repair patch or proof of all original constraints; provider errors and offline cache misses propagate rather than authorizing retries.

Execution identity inventories every file under `config/`, all `scripts/*.py` and `src/**/*.py`, dependency files and selected input/policy files. Checkpoint reuse, Public scoring, freeze, Private generation/scoring and native artifact replay bind the exact bytes. This includes security policy and scanner implementation, so changing them requires a new frozen experiment. Documentation and new report artifacts are outside that inventory. The [closing record](../artifacts/experiments/completion-status.json) describes the first, closed experiment.

Vector and hybrid comparators use the same raw-source chunks, embedding model, generator, context size and exact dish mapping. Hybrid retrieval adds BM25 with reciprocal rank fusion. Their answer quotes are checked against retrieved source text and canonical dish names. These lexical checks do not mechanically prove all query constraints; this limitation is part of the error analysis. Comparators are reproducible post-hackathon configurations, not faithful executions of undocumented notebook runs.

Evidence records include every candidate's outcome, leaf predicate truth, list completeness and unknown diagnostics. Menu facts, applicable rule and coverage statements retain source hashes, exact quotes and extracted page/span locations; direct distances include the matrix hash and selected cell coordinates/value. Legacy fixtures lacking source locations or matrix hashes are explicitly marked, never given invented provenance. Duplicate exact facts and rules do not affect truth; contradictory duplicate ingredient/technique records fail store construction for inspection.

Source-derived extraction, indexes and caches live in ignored paths. Models, prompt versions, catalogue hashes and result-affecting request settings key the cache. The experiment runner freezes configurations before Private evaluation; it must log failed runs as well as successful ones. Hand-labeled extraction evaluation must remain separate from prompts and tuning.
