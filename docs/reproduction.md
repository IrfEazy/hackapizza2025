# Reproduction and evidence

## Offline package checks

Use Python 3.10 and the pinned uv lockfile. Run from the repository root with an external environment and cache:

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/hackapizza-project-venv
export UV_CACHE_DIR=/tmp/hackapizza-uv-cache
export PYTHONDONTWRITEBYTECODE=1
uv sync --locked --group dev
uv run --offline --no-sync python -B scripts/check_project.py
uv run --offline --no-sync hackapizza --help
```

Dependency installation may need network access. Once installed, package tests, lint and the frozen audit run offline without a provider credential or answer labels. Security has its own [pinned Gitleaks installation and check](security.md); `quality.yml` and `security.yml` are separate CI workflows. Both run on every push and pull request. After changing a workflow, check on GitHub that both appear in the pull request: an invalid file fails without a check there, and local checks cannot detect it.

The audit preserves the historical 53-file inventory. In a fresh clone, seven ignored regenerable index files may be absent under [declarative audit policy](../config/audit-policy.json). Every retained file is still byte/hash checked. Any missing/changed original source, original submission or saved menu CSV fails. Archived notebooks are checked after removing only the explanatory header. The audit never loads pickle metadata, executes notebooks, or accesses answer keys.

## Source parsing demo

```bash
uv run --offline --no-sync hackapizza ingest --data data --out .cache/hackapizza/ingested.json
```

This parses local documents and writes ignored source-derived evidence. No LLM runs. Empty/failed documents are reported; a successful parse does not certify layout or semantic correctness. Full source-derived parsing output is local and subject to the source data's unverified redistribution terms.

## Evaluation artifacts and cache replay

The frozen Public row-level artifacts linked in the [README](../README.md) contain current local measurements. The [closing record](../artifacts/experiments/completion-status.json) holds the final state and ledger totals, and the [summary](../artifacts/experiments/summary.md) lists every Public development round.

The native completed-bundle interface is `uv run --offline --no-sync hackapizza eval --artifact-replay artifacts/experiments`. It verifies artifacts without labels or an API key, but requires complete score artifacts and a seal. The closed experiment has no prediction seal, Private scores or bundle, so completed-bundle replay is unavailable. Do not regenerate Public, dispatch Private or reset claims to manufacture the missing artifacts; see [evaluation](evaluation.md) for the protocol.

Full LLM replay additionally needs the matching ignored local parsing, extraction, embeddings, request and plan caches. A fresh clone does not carry those caches. An offline cache miss must fail closed; installing the package or verifying a score artifact is not equivalent to reproducing model generation. Replaying recorded scores is distinct from scoring against answer keys and from rerunning providers.

For new local scoring, the CLI accepts an explicitly provided ignored external-label file and emits JSON/CSV/Markdown reports. Ground-truth download and provenance handling use corramr data, not an authenticated official competition feed. Do not vendor the labels. Normalized dish mappings are checked including ID 93, but answer provenance remains unverified. Public tuning precedes frozen, once-only Private evaluation; replay must return the unchanged artifact. See [evaluation protocol](evaluation.md).

## Paid runs

Paid dispatch is explicit (`--online` downstream) and requires the configured OpenAI model/rate evidence plus `OPENAI_API_KEY` in the process environment. Do not put credential values in files or command transcripts. All stages and runs share the canonical repository ledger; configured cache locations cannot create another budget. The USD 5 protective ceiling implements the human €10 cap with a reserve rather than a billed-EUR guarantee. Reservations, failures, unknown usage and retries count conservatively. The human cap does not imply free or completed execution.

Cold and warm generation, local artifact verification and full disk-cache replay have different timing meanings. Report only generated stage/request metrics with configuration/source hashes, and identify shared-asset allocation and missing usage. Historical notebook/submission cost, model and latency remain unknown.
