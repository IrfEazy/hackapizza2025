# Phase 0 findings and Phase 1 proposal

**Phase 0 is complete as an evidence audit; Phase 1 awaits human approval.** No notebooks, model requests, scorer, graph/database builder or project packaging were executed. The original submission and all corpus/index files remain unchanged. Team: **Irfan Çela, Bianca Christiana Savoiu Marinas, Mario Cela**.

The current repository is a set of hackathon experiments with several overlapping writers, rather than a reproducible evaluated system. [Source audit](audit.md), [question definitions](question-taxonomy.md) and [frozen artifacts](../artifacts/audit/) separate direct observations from proposed improvements. The original submission has 100 rows, but its producing chain is unknown. Its SHA-256 is `aa63a8010d008c9db9809f3ad6ab53ca9020239d0f982fac08c1b6740cab6973`, at original HEAD `96ce03125fdb4d705a1b6255766efd733d2414e0`. Preserve both fingerprints. After the human history decision, the proposed human-created tag `hackathon-2025-01-19` should identify the secret-sanitized rewritten counterpart of that original state, with an old-to-new commit map; a later implementation must never be tagged as the original hackathon state.

## Measured task dimensions

Manual review covers all 100 question prompts with no answer-key access. Categories overlap; denominator 100:

| Question capability | Count |
| --- | ---: |
| Ingredient or technique | 96 |
| Ingredient (diagnostic) | 72 |
| Technique (diagnostic) | 61 |
| Explicit negation / exclusivity | 30 |
| Named planet / numeric distance | 18 |
| Licence / legal / dietary rules | 24 |
| Cross-entity or cross-source joins | 48 |

Multi-hop means joining dish facts to restaurant/chef/location facts, manual categories or code/blog rules, not merely ANDing two same-dish attributes. [Row-level annotations](../artifacts/audit/question-labels.csv) specify the rationale and ambiguity. These counts motivate evaluating structured querying; they establish no performance advantage.

There are 30 menu PDFs and **30** matching headerless saved menu records. Direct CSV parsing corrects the scout's 29-row claim; an inferred header could explain a one-row undercount, but the scout's actual method is unestablished. The corpus has 32 PDFs, 236 pages, 592,847 extracted PDF characters; saved menu text has 550,218 characters. There are 287 canonical dish IDs (0–286), ten distance-matrix planets, two blogs, one code DOCX and a decorative planet map. The largest PDF is 58,361,994 bytes despite a much smaller extracted-text payload. pypdf repaired invalid pointers and PDF layout was not exhaustively visually validated. These are measured file/parser dimensions, not model tokens, extracted fact counts or budget estimates. See the inventory for per-file coverage and limitations.

## Proposed phase order

These are future deliverables; this task implements none of them.

1. **Phase 1, after human approval:** create `src/hackapizza/{ingest,extract,store,qa,eval}`, a uv-managed `pyproject.toml` and pinned lockfile. Provide CLI commands `ingest`, `extract`, `answer --questions --out`, and `eval --gt --split public|private`, with provider-agnostic LLM adapters and disk caching. Build the offline scorer using external attributed labels under the provenance limits below. Preserve the original submission as an immutable baseline and reproduce faithful feasible vector/RRF baselines. Archive the five secret-cleaned notebooks under `notebooks/hackathon` with provenance and execution-limit headers.
2. **Phase 2:** implement the SQLite/Pydantic bounded typed-plan hypothesis below, run Public ablations, and measure manual extraction precision/recall against source spans. Freeze and preregister the selected winner and requested baselines before opening the isolated Private holdout; evaluate each once.
3. **Phase 3:** add offline tests and fixtures, ruff, CI and gitleaks checks; write an English README with team credits, measured results, Mermaid architecture, limitations and reproduction instructions. Report results only with their measured artifacts and provenance qualifiers.

## Target design hypothesis

In Phase 2, test **SQLite normalized evidence tables, Pydantic extraction schemas, and a bounded typed query plan**. This is the simplest testable proposal for fixed ingredients, techniques, licences and distances; add graph infrastructure only if Public evaluation demonstrates a need for more general path reasoning. The external [corramr approach](https://github.com/corramr/hackapizza#readme), retrieved 2026-10-11, is an architectural comparison describing extraction plus Neo4j, not a result reproduced here.

Proposed tables separate sources/pages/spans, dishes/canonical IDs, restaurants/planets, chefs, ingredients, technique definitions/families/applications, chef-held licences, technique-required licences, ingredient quantities and units, regulatory limits, dietary rules/explicit menu order markers and planet distances. Use link tables for many-to-many relations. Persist assertion provenance (source SHA-256, page/span, parser/extractor version, original wording) and conflicting alternatives. A dish's absent ingredient is not implied by a missed extraction; a completeness assertion must be explicit and validated. Unknown quantities, missing certification evidence and contradictory rules remain **unknown**. A deliberate documented rule handles source precedence, and exceptions/conflicts require evidence or human interpretation.

Grades need typed class-specific ordering: Roman numerals, Q's integer states, VI+ and code base defaults are distinct from arbitrary strings. Preserve preparation multiplicity for “double” techniques. Store mass and volume separately; no unsupported conversion or merging of percentage constraints. Distances use `Distanze.csv` numeric cells, explicit units, zero origin and inclusive `<=` comparison. Do not derive them from map artwork or substitute shortest paths for the provided direct matrix without an approved semantics change.

The planner may output only allowlisted operators: ingredient/technique inclusion and exclusion, AND/OR groups, at-least-k distinct alternatives, restaurant/planet selection, direct-distance limits, licence class/grade predicates, family membership and supported compliance checks. Pydantic validates canonical identifiers, operator/type compatibility, maximum plan depth/node count, bounded result count and required fields. The executor compiles those operators to parameterized read-only SQL templates. The model cannot emit executable SQL/Cypher/Python, filesystem operations or arbitrary tool names. Invalid/unbound/unsupported plans stop with an explicit reason or enter a constrained hybrid retrieval fallback; they do not broaden a query.

For fallback, retrieve lexical and vector evidence with source/page IDs and perform the same canonical-ID/evidence validation. Fallback cannot manufacture legal compliance from missing data. Keep an internal response containing matching IDs, supporting spans, excluded IDs and unresolved facts; a submission adapter emits only approved IDs and a documented empty-set encoding. Reject ambiguous name normalization and unknown model-generated names rather than projecting every string to its nearest ID. Use the canonical map and a versioned, collision-checked alias table. ID 93 differs only by an apostrophe in the remote map; the raw files are not identical.

## Extraction validation before benchmark tuning

First establish deterministic document parsing and source inventory with local tooling. Route unsupported scans or failed parsing to a recorded queue; no silent omission. Compare saved-menu extraction to source pages by stable file identity, not CSV position. Do not deserialize existing pickles or FAISS metadata; if an index is needed, rebuild it from verified sources under the approved configuration.

In Phase 2, build a manual extraction validation sample before prompt/model tuning. Proposed review: inspect restaurant/chef/planet/licence headers from every menu; select dish spans using a recorded random seed and source strata, covering list-based and prose-only menus, large/image-heavy files, ambiguous titles, repeated techniques and conflicts. Review all legal rule rows and all blog quantity assertions because these source sets are small and consequential. Compare extracted fields against the underlying page/spans, not against answer keys. Measure field/relation precision and recall; record selected spans, reviewers, disagreements, adjudication, omitted facts, hallucinations and relation/multiplicity errors. The sample size and pass thresholds must be fixed before measuring the candidate; they have not been measured here.

Failure taxonomy: document omitted / parse-layout loss; wrong entity or title boundary; name/alias collision; missing or hallucinated ingredient; technique family or repetition loss; chef-held versus required-licence confusion; grade/default conflict; AND/OR/negation/cardinality scope error; distance origin/units/boundary error; quantity/unit or universal-compliance error; incomplete evidence treated as false/true; retrieval miss; unsupported plan; invalid ID/output schema; timeout/retry/cache corruption. Every failure stays visible in experiment logs, including rejected configurations.

## Public tuning and frozen Private protocol

The human has already authorized local development with external, attributed corramr labels whose provenance is unverified; keep them outside the repository. After human Phase 1 approval, offline packaging and scorer work may use those labels with the limitation recorded in every result artifact. The public remote mapping comparison confirms ID alignment after a single reviewed apostrophe normalization, but does not verify answer provenance, source identity or row/split alignment. Validate declared row/split coverage locally and keep Private labels isolated from all tuning and model inputs. Official Kaggle access/status, organizer rules, metric and provenance verification gate official score claims; they do not block this authorized local development. Unauthenticated inaccessibility does not establish removal or privacy.

Define a standalone offline scorer in Phase 1 and use **Public answers only** to tune. In Phase 2, compare four controlled ablations: vector-only, lexical/vector hybrid, structured-only, and structured with constrained hybrid fallback. Hold corpus version, parser/extraction artifacts, canonical map, prompt/model/parameters and output validation constant wherever meaningful; log differences rather than calling unequal setups a controlled ablation. Record every attempted configuration and failure, paired per-row outputs, category-level diagnostics, extraction failures, abstentions, latency and cost. Compare the original immutable CSV on declared Public rows without claiming its unknown producer. Local results must identify the external unverified labels; no score is asserted in Phase 0.

For prediction set P and reference set G, per-row Jaccard is `|P ∩ G| / |P ∪ G|`; the proposed local empty/empty convention is 1, exactly one empty is 0. Freeze these documented local conventions before holdout access; organizer confirmation is required before describing them as official. Parse integer IDs against the canonical map, reject malformed/unknown values and duplicate row IDs, check exactly the declared split row IDs and row-ID-to-question alignment, and deduplicate result IDs as sets. Missing predictions, duplicate IDs, malformed outputs and empty answers must have explicit scored/failed handling; never silently drop rows or turn an empty list into dish 1. Mean over the complete declared split, with parse failures retained and counted. Record the local empty encoding and any discrepancy with subsequently verified organizer rules.

After Public selection, preregister and freeze the **selected winner and all requested comparison baselines**, including the original submission and faithful feasible vector/RRF baselines. Each immutable manifest records source hashes, split/row manifest, schema/alias versions, extraction and index hashes, code revision and environment lock, planner/retrieval prompts, all model/provider IDs and decoding settings, tool bounds, retry limits, scorer/empty-set convention and cache policy. Hash every manifest before any Private answer access. Perform **one Private evaluation for each frozen winner/baseline**; the requested comparisons require no additional approval gate. Do not add or select configurations in response to Private results. Record all Private runs, prevent label access by extraction/planning code, and require a new independent holdout if Private feedback influences later selection.

## Disk cache and offline reproduction

A local disk cache must cover parsing, extraction, embeddings/index construction, query planning, retrieval evidence and generation before a paid execution is authorized. Cache keys include **every result-affecting input**: source bytes/page hash, parser options/version, extraction schema, canonical IDs/aliases, prompt/messages, provider/model exact revision, model parameters/seed, retrieval/index hash and k/weights/chunk/RRF settings, plan/executor version, applicable split row and scorer semantics. Record format version, creation/config fingerprint, payload hash, status/failure and retry history. Never share answer-label contents with planner caches.

New post-hackathon LLM calls use temperature 0 wherever supported, pin the exact model revision, record all effective decoding settings and seed, and document unavoidable provider nondeterminism or inability to pin; faithful baselines retain and record their historical parameters when different.

Save raw provider responses and usage (after secret filtering), validated parsed values, provenance, request identifiers, timings and error categories. Cache corruption/incomplete writes fail closed; completed local cache hits make no network requests. An offline replay must reproduce results from frozen artifacts with network disabled, without requiring the original opaque indices or environment secrets. A provider revision that cannot be pinned remains a documented reproducibility limit. Disk caches and generated data stay separate from source code, subject to confirmed redistribution rights.

## Cost and latency evidence

**No numeric dollar estimate, model token estimate or latency claim is available.** Provider/model and a hard spend cap are not selected. Extracted characters/pages and binary bytes above are the current measured dimensions; they do not determine billable token counts. The cap is a mandatory gate before any paid request, including extraction, embeddings and query expansion.

For stages s (parsing service if approved, extraction, embedding/index, planning/query expansion, answer generation, bounded retries), use approved rates and measured usage:

`C_total = Σ_s (T_uncached_input,s × R_input,s + T_provider_cached_input,s × R_cached_input,s + T_output,s × R_output,s + U_embedding,s × R_embedding,s + U_other,s × R_other,s)`

Express all rates in compatible units (for example per token after converting published per-million prices). Token categories are disjoint; provider-cached input must not also count as uncached input. Local disk-cache hits cost zero provider calls and are tracked separately from provider prompt caching. Count every retry/failure that incurs usage in the relevant stage, and avoid counting an embedding request in both generic input and embedding terms. Any approved parsing service's page/credit fees and storage charges belong in `U_other`, not an invented token equivalent.

Before a paid run, obtain documented model/rate/cap approval and then measure a small **Public-only**, capped pilot with tokenizer/provider counters. Its request/usage artifacts determine a revised extraction/query budget; the pilot is not authorized in Phase 0. Enforce per-request input/output bounds, stage allowances, retry limits and a cumulative reserve so a request cannot exceed the remaining cap; stop before dispatch when worst-case charge cannot be bounded. Do not rely solely on an invoice after execution.

Write an immutable cost/latency artifact linked to the configuration and source hashes: stage and request IDs, local-cache hit/miss, provider cache categories, reported token/other units, rate source and retrieval date, estimated/reserved/actual charge, response status, retry count and monotonic wall times. Script aggregation produces dollars, counts, mean/p50/p95 latency and cold/warm totals; label estimates separately from provider-reported/billed usage and identify missing counters. Any public claim must point to that artifact, not a hand-written estimate. No such paid-run artifact exists yet.

## Human approval gate and remaining actions

Stop before Phase 1. Human actions have distinct scopes:

1. Approve Phase 1 packaging/CLI/offline scorer and baseline scope; the subsequent SQLite/typed-plan experiment follows the phase order above with Public ablations and frozen Private discipline.
2. Choose provider/model(s), permitted processing/data location, current prices and a hard dollar cap; confirm whether any cloud parsing/OCR is allowed. These choices gate paid calls only; offline local code/scorer work can proceed after Phase 1 approval. No paid calls until these are recorded and enforced.
3. Verify official Kaggle URL, authenticated competition status, access terms, split membership, organizer metric/empty encoding and ground-truth provenance before official score claims. Local attributed external-label development is already authorized after Phase 1 approval; keep Private answers isolated until all winner/baseline manifests are frozen.
4. Confirm challenge corpus/illustration/third-party answer redistribution rights and data retention choice before redistribution, publication or deletion. These decisions do not block local code/scorer work. Recommend externalizing corpus, caches and generated indices with source/licence/hash manifests after approval; retain all existing files until that decision.
5. Complete credential revocation/rotation described in [security.md](security.md), then decide whether and how to rewrite historical secret exposure. Clean current files and scans do not revoke credentials or sanitize historical commits.
6. Coordinate original-submission preservation with any history rewrite. Tag creation, commits, pushes and publication remain human actions.

Recheck the audit snapshot offline with `python3 scripts/audit.py --check`. That validates hashes/counts and annotation coverage; it is not a scorer, packaging step or Phase 1 approval. No data deletion, history rewrite, tag, commit, push or publication was performed by this audit.
