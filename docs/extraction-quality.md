# Source-only extraction validation

The lead recorded seed 20250119 and nine dish annotations from three menus before
any extraction result was inspected. The ignored manual gold records source facts,
not benchmark answers, and must never enter prompts or tuning inputs.

`scripts/report_results.py` compares all nine selected dishes, including missing
dishes, with the shared cheap extraction. It reports exact normalized-name field
and relation precision/recall. Restaurant/chef/planet and chef licence relations
are counted once per menu, avoiding repeated header credit across three dishes.
Name normalization follows the repository's punctuation/case policy; it does not
silently equate semantically similar names or licence aliases.

The sample covers list-format menus with narrative descriptions only. It does
not validate prose-only dishes, quantitative legal rules, dietary icons or the
whole corpus. Report the annotator, independent source review, disagreements,
and adjudication alongside the generated artifact before claiming quality.

Generate the quality artifact before final bundle sealing and record review
metadata alongside it in an artifact JSON/CSV/Markdown file. The completed bundle
binds these files by hash. Artifact replay checks their integrity, not the
correctness of source annotations or extraction relations against absent manual
gold; independent source review remains a separate recorded procedure.

The package pins sample size (nine dishes, three menus), seed and gold-file hash.
Native artifact replay recomputes precision/recall from integer TP/FP/FN counts,
checks missing-dish and sample coverage, and binds the report to the frozen
extraction hash. These arithmetic checks require no manual-gold file. They cannot
independently establish whether the reported source relations are correct.

Cached menu validation now salvages facts independently before quality reporting.
Canonical standalone dish headings, including headings with trailing punctuation
or edge decoration, partition the source even for dishes omitted by the response;
when headings are unavailable only unique literal canonical
identities can be used. Exact quotes, name support and owning dish sections are
checked before ingredient/technique use. Literal evidence must belong to the
owning section and sentence; normalized substrings inside other words cannot
establish ownership. Sentences referring to a different canonical dish and
negated dietary labels are rejected. Quantity and multiplicity phrases must bind
directly to their named fact; chef licence holder, licence and grade require one
explicit direct clause. Metadata requires direct menu role labels or clauses
bound to the restaurant; a bare restaurant title is accepted only at the opening
of the source header. Validation checks the full source clause around every exact
quote occurrence, preserving line breaks within a clause so PDF wrapping cannot
hide a guest role, negation or hypothetical condition. Selected substrings cannot
turn guest chefs or guest origins into menu metadata. Ambiguous repeated quote
contexts remain unknown. An unknown chef also invalidates dependent licences.
Role bindings match the whole supported source clause, including any prefix or
suffix. Unexplained trailing qualifiers such as `Chef X, ospite` or
`Pianeta P, origine dell’ospite` remain unknown even when the selected quote omits
the qualifier. Minimal direct labels and explicit restaurant-on-planet clauses
are supported; unfamiliar compound wording requires separate direct role evidence.
Licence holder clauses must be positive in their containing source context.
Root/dish extra fields reject that record's structure,
and nested facts use strict typed validation without repairing null quotes or
zero counts. These local relationship checks use conservative syntax and a small
relation vocabulary, not general semantic proof; unfamiliar wording loses recall.
Ambiguous identities lose their descendants; unsupported optional quantities and
metadata stay unknown. Licence evidence must explicitly name its chef holder.
Licence lists remain incomplete. A dish's ingredient and technique flags are set
separately, from source text only; provider completeness flags are never read. A
list is complete only when the dish section has exactly one heading for it
(`Ingredienti`; `Tecniche` or `Techniques`), every non-empty line from that
heading to the next list heading or section end names one distinct stored fact of
that kind, and no stored fact or hedged mention of that kind is left out of the
list. A negated mention of something absent from the list does not matter. The
segmentation diagnostic `incomplete_lists` records one reason per unproven field:
`no_list_block`, `repeated_list_heading`, `empty_list`, `unmatched_line`,
`duplicate_line`, `fact_outside_list` or `hedged_mention`.

`Menu/Eredita Galattica.pdf` has no provider response in the cache: its 10 dishes
come from the local parser only. Under validation v11 the same offline rebuild
extracts all 287 canonical dishes. The added one is printed with a
[reviewed alias spelling](../config/dish-aliases.json); its unrecognised heading
had left its ingredients and techniques in the preceding dish's section, which
loses them now. It is prose-only, so 140 dishes have neither list; the complete
list counts below are unchanged.

An offline rebuild of the corpus from the existing cache under validation v8
extracted 286 of 287 canonical dishes: 143 have complete ingredients, 145 complete
techniques and 141 both. In 139 prose-only dishes neither list exists
(`no_list_block`). Four ingredient lists and two technique lists are
`fact_outside_list`: prose names a variant of a listed ingredient ("Filetto di
Carne di Xenodonte", "uovo di Fenice"), or the provider mislabelled "Testa di
Idra" as a technique.

Under validation v9, two menus have an order legend and six titles carry one of
its symbols: one dish per order in each of the two menus, so two true dishes for
each of the three orders. The other dishes of those menus with a matched title
are false, and dishes of every other menu are unknown. Symbols are read only on
the heading line; a symbol wrapped to another line would be read as absent.

Under validation v10, the two blog reviews give quantities for eight dishes of
two restaurants. `known_quantities_legal` is true for three, false for five and
unknown for every other dish. The verdicts assume that a percentage "of the
preparation" with no basis compares with a mass or volume limit, and they cover
only known regulated ingredients: one false dish also has a regulated ingredient
without a reviewed quantity. Binding relies on the blogs' wording (quoted dish
titles, parentheses or "N% di"); other wording gives no fact.

The proof assumes the printed list is exhaustive. A whole list line lost by PDF
text extraction cannot be detected: the remaining lines still look like a
complete list, unless the lost item is also named elsewhere in the section.

Supported positive facts remain available, while
missing records cannot establish negative evidence. Sanitized rejection
records contain source identity, schema locations and fixed reason codes, never
fact values or response payloads. Evidence locations retain all exact occurrences
of a quote, including its validated owning section and occurrences spanning pages;
these are candidate locations, not a unique ownership annotation. Derived
validation is versioned independently from the unchanged paid native v3 request
contract. Rules still use strict document validation.

A zero-cost offline replay of the retained one-menu native v3 response retained
eight dishes, 36 ingredient uses and 14 technique uses, with 40 rejection
diagnostics, including duplicate canonical records. Two replay outputs were
identical; the raw response cache and ledger were unchanged. These are acceptance
counts, not precision/recall or a
benchmark score. No labels or manual gold were read for this validation. A full
one-menu/query pilot and generated source-quality reports remain separate checks.

## Stage report on a random sample

[`scripts/stage_report.py`](../scripts/stage_report.py) scores any extraction file against gold facts, offline. The gold of 2027-01-01 covers one dish from each of 12 menus drawn with seed 20270101: 79 ingredients, 42 techniques and 71 licences, each with a source quote. Two model annotators worked from the source text only; they agreed on everything except the grade of "LTK VI+" in two menus, stored as 6. No person has reviewed it. The gold contains source text, so it stays in ignored storage and never enters prompts.

| Field | `gpt-5-nano`, text rules: precision / recall | `gpt-6-luna`, text rules: precision / recall |
| --- | ---: | ---: |
| Ingredients | 0.938 / 0.949 | 0.926 / 0.949 |
| Techniques | 1.000 / 0.929 | 0.975 / 0.929 |
| Licences | 1.000 / 0.789 | 1.000 / 0.789 |

Changing the model alone does not change what is missing. `gpt-6-luna` proposed 61 of the 71 licences, and 56 remain after the local validation rules, so both the reading and the rules lose licences. With 12 dishes these values are indicative.

## Menu reader on two samples

The [menu reader](architecture.md#menu-reader) is measured on the sample above and on a second one: one dish from each of 12 other menus, drawn with seed 20270102 (74 ingredients, 37 techniques, 80 licences). The second has one model annotator, and no person has reviewed either.

| All facts together | Text rules: precision / recall | Menu reader: precision / recall |
| --- | ---: | ---: |
| First sample, used to find causes | 0.971 / 0.885 | 0.995 / 0.990 |
| Second sample | 1.000 / 0.916 | 0.984 / 0.995 |

By field, the menu reader has on the second sample ingredients 0.961 / 0.986, techniques 1.000 / 1.000 and licences 1.000 / 1.000. Most of the gain is in licences. The cost is a few false ingredients: names that keep a preparation or a description ("brodo di ..."), a descriptive phrase, and a component of a technique read as an ingredient.

The second sample is not fully independent: its totals were seen once before the last change to the licences, although that change came from the program's own diagnostics and not from the sample's errors. Later changes need a new sample.
