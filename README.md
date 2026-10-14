# Hackapizza: evidence-based dish QA

[![Quality](https://github.com/IrfEazy/hackapizza2025/actions/workflows/quality.yml/badge.svg)](https://github.com/IrfEazy/hackapizza2025/actions/workflows/quality.yml)
[![Security](https://github.com/IrfEazy/hackapizza2025/actions/workflows/security.yml/badge.svg)](https://github.com/IrfEazy/hackapizza2025/actions/workflows/security.yml)

Find every fictional galactic dish satisfying an Italian question across menus, chef licences, culinary rules and planet distances.
Retrieval alone may miss exclusions or cross-source constraints; extraction can also lose facts.
This project tests whether typed evidence and bounded queries improve dish-set answers against vector and hybrid retrieval.

**Status:** post-hackathon implementation and offline checks are in progress. Public comparison runs and Private evaluation are pending. GitHub CI has not run for these changes; badges link to workflows and do not establish a passing run.

The original team project lives in [sanitized notebook archives](notebooks/hackathon/). The portfolio refactor adds a pinned Python package, provenance-aware extraction, SQLite queries, budgeted provider caching, and an offline evaluator. The original submission is preserved; its producing model, generation cost and latency are unknown.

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
    Plan -->|Unsupported plan| Abstain[Abstention + reason]
    Abstain --> Output
    Retrieve --> Validate
    Validate --> Output[Dish IDs + supporting spans]
    Output --> Eval[Offline split scorer]
```

Plans cannot execute model-generated SQL or code. Missing facts stay unknown: a missed ingredient is insufficient evidence for its absence, and an unsupported legal predicate cannot establish compliance. Supported matches can coexist with unresolved candidates; partial results are reported. Shared raw-source chunks support the vector-only and BM25/vector reciprocal rank fusion baselines. Structured-only and the named structured-with-fallback variant share validated extraction. The current fallback variant abstains on unsupported plans: a deterministic proof for generic retrieval fallback is not implemented. Limitations and controls are recorded in [architecture](docs/architecture.md) and [evaluation](docs/evaluation.md).

| Configuration | Public mean Jaccard | Questions | Private | Generation cost / latency |
| --- | ---: | ---: | --- | --- |
| Original saved submission | 0.09964285714285713 | 50 | Pending | Unknown / unknown |
| Reconstructed vector-only | Not evaluated | — | Pending | Pending |
| Reconstructed BM25 + vector RRF | Not evaluated | — | Pending | Pending |
| Structured-only | Not evaluated | — | Pending | Pending |
| Structured + constrained hybrid fallback | Not evaluated | — | Pending | Pending |

Values come from [generated experiment summary](artifacts/experiments/summary.json) and [original row-level report](artifacts/experiments/original/public.json). These are **local results using external [corramr labels](https://github.com/corramr/hackapizza), whose answer provenance is unverified**, not an official competition score. ID alignment uses reviewed punctuation normalization, including ID 93. Local scoring averages set Jaccard over the complete declared split, with empty/empty = 1. The [comparison cost/latency artifact](artifacts/experiments/cost-latency.json) has no completed configuration timings yet. An [isolated paid pilot](artifacts/experiments/pilot.json) failed schema validation and produced no benchmark score; its spending is recorded separately and does not establish generation cost for the historical submission. Reconstructed baselines are new runs, not reproduced historical notebook scores.

## Run locally

Python 3.10 and uv; dependencies are pinned in `uv.lock`. Keep tooling outside the scanned tree:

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

Provenance and strict entity resolution make failures inspectable: malformed IDs, unsupported plans and missing evidence remain visible instead of silently becoming guesses. The current baseline is a reference point, not evidence that structured QA wins. Conclusions about retrieval versus structured reasoning depend on the pending paired comparisons and category-level error reports.

A small source-only extraction sample covers selected list-format menus; its measured quality report is pending. It is too narrow to establish corpus-wide quality or legal-rule correctness; [sample scope](docs/extraction-quality.md) records the boundary. Parsing success also does not prove PDF layout fidelity. Embedding model revisions, provider nondeterminism and ignored local caches limit full replay from a fresh clone.

Only OpenAI is configured for new paid calls through `OPENAI_API_KEY`. One shared repository spend ledger guards the total, with a protective USD 5 ceiling under the human €10 cap; retries and uncertain usage reserve conservative exposure. Actual spending must be read from generated artifacts, not inferred from the cap.

Source competition data is retained in place. Redistribution terms for that data and external labels are unverified; there is no assumed data licence. No code licence has been selected by the owners. Historical Git objects still contain exposed credentials; revocation and the documented human-controlled history cleanup are required before publication. See [security](docs/security.md), [decisions](docs/decisions.md), and [progress](docs/progress.md).

## Team

**Irfan Çela · Bianca Christiana Savoiu Marinas · Mario Cela**

The hackathon work was a team effort. This repository separates that shared experimental history from later reproducibility and engineering improvements without assigning unverified individual contributions.
