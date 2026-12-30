# Phase 0 question taxonomy

Reviewed on 2026-10-11 against all 100 prompts in `data/domande.csv`, in original order. No Public or Private answer sets were read. [Annotations](../artifacts/audit/question-labels.csv) contain one row per prompt, a SHA-256 of its exact UTF-8 text, six binary labels and a manual rationale. They contain no copied question corpus or predicted answers. These are descriptive annotations, not an answer key or benchmark result.

Labels are nonexclusive. The denominator for every count and percentage is 100 prompts; totals must not be added together. [Measured counts](../artifacts/audit/counts.json) are produced from the annotations by `scripts/audit.py`, which validates row ordering, coverage, binary values and prompt hashes. It does not classify with keywords. The combined ingredient-or-technique category has **96 prompts**; the separate ingredient and technique diagnostics overlap.

| Label | Definition | Count / 100 |
| --- | --- | ---: |
| ingredient | Explicit named ingredient membership, absence, alternatives or cardinality; includes ingredient names that look like prepared dishes | 72 |
| technique | Explicit named technique membership/absence, repetition, or a preparation family such as taglio, impasto or surgelamento | 61 |
| negation | Explicit excluded ingredient/technique or exclusive technique wording; absence implied by dietary/legal rules alone is excluded from this label | 30 |
| planet_distance | An explicit named location filter or numeric distance radius; named restaurants alone and narrative references to the galaxy are excluded | 18 |
| licence_legal | Chef-held licences, dish-required licences, legal quantities/certifications or dietary-order rules | 24 |
| multi_hop | Requires joining dish facts to another entity or source: restaurant/location, chef-held licence, manual technique family, code requirement, regulatory quantity or dietary-order rule | 48 |

Multi-hop does **not** mean multiple constraints on the same dish. Prompts 9–10 combine two direct technique predicates and are not multi-hop; prompt 13 combines ingredient and technique and is not multi-hop. Prompt 53 joins a named restaurant to its dishes; prompt 57 joins chef-held licence to restaurant dishes; prompt 77 joins a manual technique category to menu preparations; prompt 97 joins menu ingredients to legal rules and any quantity evidence. These qualify even if a future extraction co-locates their facts in one database row. This operational definition measures required relationships, not a measured retrieval-hop count.

The main ambiguities to preserve for later review are:

- Prompts 15 and 44 say “exclusively”; this may mean the complete technique set must contain only the named technique, rather than just excluding the listed alternatives. Record the unresolved scope.
- Prompts 25–26 require a *double* application. No menu applies one technique twice; the dishes that describe a double cooking use two techniques of one category, so `family` counts distinct techniques.
- Prompt 22 says “vostro pianeta” without binding a planet. It receives ingredient/technique labels, but no named-location label. No planet should be guessed.
- Prompts 39–43 exclude listed alternatives: avoid each prohibited ingredient/technique, with explicit Boolean scope. Prompts 61–72 use positive OR, not AND.
- Prompts 73–76 require at least two distinct listed ingredients; duplicate mentions must not satisfy the threshold. “Spezie di Melange” in 75 needs a reviewed alias to “Spezie Melange”.
- Prompts 57–60 and 69–72 filter licences *held by a chef*. Prompts 79–90 instead concern licences *required for preparation*. These are separate relations. “Non base” depends on the class: code defaults are P/G/e+/Mx level 0 and LTK level I; temporal and quantum defaults must not be invented.
- Prompts 77–78, 83 and 86–88 contain incomplete references to the Sirius Cosmo manual. Prompts 83–88 still explicitly identify technique families. Preserve original wording and the interpretation uncertainty.
- Prompt 89 does not name the licence class; distinguish “any required class at grade >=3” from another interpretation. Prompts 89–94 include the origin planet and use an inclusive radius (`<=`), with distance zero to itself.
- Prompts 95–96 require order rules. The Armonisti rule mentions emotional resonance without a bound emotional state. Andromeda combines the fictional Via Lattea origin and lactose language. Do not invent blanket food bans or label implicit exclusions as explicit negation.
- Prompts 97–98 quantify over *every* ingredient. Most menus lack quantities; absence of a percentage cannot establish compliance. Prompt 98 is legal universal compliance, not explicit ingredient exclusion. Prompts 99–100 require comparing held certifications with code requirements, not simply checking that a licence is mentioned.

An independent reviewer should check every annotation, especially these rows, before freezing the Phase 1 evaluation configuration. Changing a definition requires re-reviewing all affected rows, updating the annotation hash and regenerating the measured counts. Annotation edits must remain separate from held-out answers.
