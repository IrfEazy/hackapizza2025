# Hackapizza: evidence-based dish QA

[![Quality](https://github.com/IrfEazy/hackapizza2025/actions/workflows/quality.yml/badge.svg)](https://github.com/IrfEazy/hackapizza2025/actions/workflows/quality.yml)
[![Security](https://github.com/IrfEazy/hackapizza2025/actions/workflows/security.yml/badge.svg)](https://github.com/IrfEazy/hackapizza2025/actions/workflows/security.yml)

Find every fictional galactic dish satisfying an Italian question across menus, chef licences, culinary rules and planet distances.
Retrieval alone may miss exclusions or cross-source constraints; extraction can also lose facts.
This project tests whether typed evidence and bounded queries improve dish-set answers against vector and hybrid retrieval.

**Status:** the first experiment is closed with Public results only. All six frozen configurations are measured on the 50 Public questions; `structured` is the selected cheap winner and `structured_mini` a separate approved ablation. The 50 Private questions were never scored: the pinned OpenAI models were shut down on 11 December 2026 before all predictions existed, so Private is kept for a future experiment. Public scores guided development and are provisional: they do not show how the system performs on unseen questions. See the [closing record](artifacts/experiments/completion-status.json).

The original team project lives in [sanitized notebook archives](notebooks/hackathon/). The portfolio refactor adds a locked Python package, provenance-aware extraction, SQLite queries, budgeted provider caching, and an offline evaluator. The original submission is preserved; its producing model, generation cost and latency are unknown.

```mermaid
flowchart LR
    Sources[PDF / HTML / DOCX / CSV] --> Parse[Local parsing + source/page hashes]
    Parse --> Extract[Pydantic typed extraction]
    Extract --> Store[(SQLite evidence)]
    Parse --> Index[Vector + BM25 index]
    Question[Italian question] --> Plan[Bounded typed plan]
    Plan --> SQL[Allowlisted parameterized queries]
    Store --> SQL
    Question --> Retrieve[Vector / reciprocal rank fusion]
    Index --> Retrieve
    SQL --> Validate[Canonical IDs + evidence validation]
    Plan -->|Invalid / unsupported, fallback variant| Retrieve
    Plan -->|Invalid / unsupported, structured only| Abstain[Abstention + reason]
    Abstain --> Output
    Retrieve --> Validate
    Validate --> Output[Dish IDs + supporting spans]
    Output --> Eval[Offline split scorer]
```

Plans cannot execute model-generated SQL or code. Missing facts stay unknown: a missed ingredient is insufficient evidence for its absence, and an unsupported legal predicate cannot establish compliance. Supported matches can coexist with unresolved candidates; partial results are reported. Shared raw-source chunks support the vector-only and BM25/vector reciprocal rank fusion baselines. Structured-only and the named structured-with-fallback variant share validated extraction. The fallback variant uses plain hybrid retrieval only when the structured status is `invalid_plan` or `unsupported`; partial, unknown and complete empty results stay structured. The failed primary plan and its calls remain in evidence. Retrieved quotes do not prove every query constraint. Limitations and controls are recorded in [architecture](docs/architecture.md) and [evaluation](docs/evaluation.md).

| Configuration | Public mean Jaccard | Questions | Private |
| --- | ---: | ---: | --- |
| [Original saved submission](artifacts/experiments/original/public.json) | 0.099643 | 50 | Not scored |
| [Reconstructed vector-only](artifacts/experiments/vector/public.json) | 0.010714 | 50 | Not scored |
| [Reconstructed BM25 + vector RRF](artifacts/experiments/hybrid/public.json) | 0.005357 | 50 | Not scored |
| [Structured-only (selected cheap winner)](artifacts/experiments/structured/public.json) | 0.253131 | 50 | Not scored |
| [Structured + hybrid fallback](artifacts/experiments/structured_fallback/public.json) | 0.253131 | 50 | Not scored |
| [Structured mini (separate ablation)](artifacts/experiments/structured_mini/public.json) | 0.663333 | 50 | Not scored |

Values come from the linked frozen Public row-level artifacts and [checkpoint status](artifacts/experiments/completion-status.json). These are **local results using external [corramr labels](https://github.com/corramr/hackapizza), whose answer provenance is unverified**, not official competition scores. Scoring averages set Jaccard over all 50 Public questions, with empty/empty = 1. The mini ablation is excluded from cheap-winner selection. Reconstructed baselines are new runs, not historical notebook reproductions.

The [summary](artifacts/experiments/summary.md) also lists the earlier Public development rounds. At its closing, canonical ledger accounting was **USD 0.689289**, including **USD 0.016147** unknown exposure, leaving **USD 4.310711** under the USD 5 ceiling. No Private score, prediction seal, per-question cost report or sealed bundle exists. Historical submission model, cost and latency remain unknown.

### After the closed experiment

| Public run with `gpt-6-luna` | Public mean Jaccard | Rejected plans | Unsupported | Accounted cost |
| --- | ---: | ---: | ---: | ---: |
| [Previous planner contract](artifacts/eval/planner-v8-gpt-6-luna.json) | 0.663333 | 1 | 7 | USD 0.10 |
| [Shaped planner contract](artifacts/eval/planner-v9-gpt-6-luna.json) | 0.780000 | 0 | 3 | USD 0.10 |
| [Names-only catalogue](artifacts/eval/planner-v11-gpt-6-luna.json) | 0.780000 | 0 | 3 | USD 0.02 |
| [Current: non-base licences](artifacts/eval/planner-v12-gpt-6-luna.json) | 0.780556 | 0 | 3 | USD 0.02 |

All runs use the same extraction, questions and labels, and differ only in the planner. The names-only catalogue cut the input from 884,629 to 213,929 tokens, and 51% of it was served from the provider cache instead of 12%. Each version was run once, and the model also changes answers that a version does not concern: in the last one two questions became correct as intended and two unrelated ones became wrong. Small differences are therefore not evidence. Three runs of the last version give these means ([record](artifacts/eval/planner-variation-gpt-6-luna.json)):

| Reasoning effort | Mean of 3 runs | Lowest to highest | Cost per run |
| --- | ---: | ---: | ---: |
| `low` | 0.804 | 0.781 to 0.840 | USD 0.014 |
| `medium` (current) | 0.813 | 0.800 to 0.820 | USD 0.012 |

`medium` is the default because it varies less; the difference between the means is within chance. All of these are development results on the questions used for tuning: only a new frozen experiment can say how well they generalize.

The [menu reader](docs/architecture.md#menu-reader) replaces the extraction and leaves the planner unchanged ([record](artifacts/eval/menu-reader-gpt-6-luna.json), [configuration](config/planner-menus.json)):

| Extraction, 3 runs at `medium` | Mean | Lowest to highest | Exact answers | Cost per run |
| --- | ---: | ---: | ---: | ---: |
| Text rules ([configuration](config/planner.json)) | 0.813 | 0.800 to 0.820 | 36 to 37 | USD 0.012 |
| Menu reader | 0.858 | 0.841 to 0.873 | 40 to 42 | USD 0.013 |

On average over the runs 7 questions improve and 2 get worse (16, 84). The runs differ from each other only in the plans that the model writes for the same question. An earlier version, with two other example words in one prompt, scored 0.880 in each of three runs, close to the best one here; the published value is that of the current version. Reading the menus costs USD 0.36 once. The rules of the manual and the code were also read again, by `gpt-6-luna`, so a part of the difference may come from them. The [facts themselves](docs/extraction-quality.md#menu-reader-on-two-samples) are measured separately.

As a strong baseline, [`scripts/direct_reading.py`](scripts/direct_reading.py) lets the same model read every menu with the manual, the code, the distances and the blogs, for every question ([record](artifacts/eval/direct-reading-gpt-6-luna.json)):

| Design, `medium` effort | Public mean Jaccard | Exact answers | Cost of 50 questions |
| --- | ---: | ---: | ---: |
| Structured querying with the text rules, 3 runs | 0.813 | 36 to 37 | USD 0.012 |
| Direct reading, 1 run | 0.759 | 31 | USD 0.64 |

Each design is better on 11 questions and equal on 28. Four of the questions that direct reading loses name a restaurant, and the model also returned dishes of other restaurants, because it sees one menu at a time; if those four were perfect its mean would be 0.832. The [error analysis](docs/error-analysis.md#causes-of-the-public-errors-with-the-text-rules) explains what the structured design misses. The vector and hybrid baselines of the closed experiment are weak by construction: their chunks carry no dish or restaurant name and their answers are often ingredients or techniques, so they do not show how well retrieval can do.

## Run locally

Python 3.15 and uv; `uv.lock` records the resolved libraries. Keep tooling outside the scanned tree:

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/hackapizza-project-venv
export UV_CACHE_DIR=/tmp/hackapizza-uv-cache
export PYTHONDONTWRITEBYTECODE=1
uv sync --locked --group dev
uv run --offline --no-sync python -B scripts/check_project.py
uv run --offline --no-sync hackapizza --help
```

No API key or benchmark answers are needed for those checks. Security checks additionally need the verified pinned Gitleaks executable described in [security guidance](docs/security.md). See [reproduction](docs/reproduction.md) for parsing, artifact verification, local cache replay, and explicit paid-run gates. The CLI is the evidence demo; no web UI is required.

## What this demonstrates—and what remains to measure

Provenance and strict entity resolution make failures inspectable: malformed IDs, unsupported plans and missing evidence remain visible instead of silently becoming guesses. The frozen Public comparison favors structured over the two retrieval baselines locally; it does not establish holdout performance or general superiority. Three Public errors per configuration have source/evidence review with explicit uncertainty; Private was not evaluated.

Two small source-only samples measure the extracted facts ([results](docs/extraction-quality.md#menu-reader-on-two-samples)). They are too narrow to establish corpus-wide quality or legal-rule correctness. Parsing success also does not prove PDF layout fidelity. Embedding model revisions, provider nondeterminism and ignored local caches limit full replay from a fresh clone.

Only OpenAI is configured for new paid calls through `OPENAI_API_KEY`. One shared repository spend ledger guards the total, with a protective USD 5 ceiling under the human €10 cap; retries and uncertain usage reserve conservative exposure. Actual spending must be read from generated artifacts, not inferred from the cap.

Source competition data is retained in place. Redistribution terms for that data and external labels are unverified; there is no assumed data licence. No code licence has been selected by the owners. Credentials once exposed in the notebooks were revoked and removed from the published history. See [security](docs/security.md), [decisions](docs/decisions.md), and [progress](docs/progress.md).

## Team

**Irfan Çela · Bianca Cristiana Săvoiu Marinaș · Mario Çela**

The hackathon work was a team effort. This repository separates that shared experimental history from later reproducibility and engineering improvements without assigning unverified individual contributions.
