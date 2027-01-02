# Reproduction and evidence

## Offline package checks

Set up and check with the commands in the [README](../README.md#run-locally). The frozen artifacts were produced with Python 3.10 and the versions in the lock file of commit `e978fe6`.

Dependency installation may need network access. Once installed, package tests, lint and the frozen audit run offline without a provider credential or answer labels. Security has its own [pinned Gitleaks installation and check](security.md); `quality.yml` and `security.yml` are separate CI workflows. Both run on every push and pull request. After changing a workflow, check on GitHub that both appear in the pull request: an invalid file fails without a check there, and local checks cannot detect it.

The audit preserves the historical 53-file inventory. In a fresh clone, seven ignored regenerable index files may be absent under [declarative audit policy](../config/audit-policy.json). Every retained file is still byte/hash checked. Any missing/changed original source, original submission or saved menu CSV fails. Archived notebooks are checked after removing only the explanatory header. The audit never loads pickle metadata, executes notebooks, or accesses answer keys.

## Source parsing demo

```bash
uv run --offline --no-sync hackapizza ingest --data data --out .local/ingested.json
```

This parses local documents and writes ignored source-derived evidence. No LLM runs. Empty/failed documents are reported; a successful parse does not certify layout or semantic correctness. Full source-derived parsing output is local and subject to the source data's unverified redistribution terms.

`.cache/hackapizza/ingested.json` is the input of the paid responses, so never overwrite it: the cache key contains the extracted text, and pypdf 7.4.2 extracts different text than 6.1.1. With the PDFs read again, 19 of 34 responses are missing instead of 1. After a library update, rebuild offline and compare facts and verdicts before accepting it:

```bash
echo '{"chat_model": "gpt-5-nano-2025-08-07", "pipeline_version": "bounded-plan-v3-entity-repair"}' > .local/extract.json
uv run --offline --no-sync hackapizza extract --config .local/extract.json --ingested .cache/hackapizza/ingested.json --out .local/extraction.json
```

The configuration is part of the cache key: with any other content every response is missing. The command [exits 1 on any failed document](architecture.md#failed-documents-and-dish-aliases), so on the retained cache it exits 1 and `failed_documents` must list one `OfflineCacheMiss` only (`Menu/Eredita Galattica.pdf`).

## Menu reader

Rebuild the extraction of the [menu reader](architecture.md#menu-reader) from the stored replies, then answer with the same configuration:

```bash
uv run --offline --no-sync hackapizza extract --config config/planner-menus.json --ingested .cache/hackapizza/ingested.json --out .local/menus/extraction.json
```

A new paid reading needs `--online` (about 740 requests, USD 0.36). To try a change on a few menus, pass an `--ingested` file that holds only those documents: all their requests except the names request keep their keys.

## Reference concepts

Rebuild [`config/ontology.json`](architecture.md#reference-concepts) from the stored replies, without network:

```sh
uv run --offline --no-sync python -B scripts/build_ontology.py --config config/planner.json --sources "Misc/Manuale di Cucina.pdf" "Codice Galattico/Codice Galattico.docx" --mapping config/ontology-names.json --out config/ontology.json
```

Without those replies the command stops. `--online` makes a new paid reading (17 requests, USD 0.05 with `gpt-6-luna`).

## Evaluation artifacts and cache replay

The frozen Public row-level artifacts linked in the [README](../README.md) contain current local measurements. The [closing record](../artifacts/experiments/completion-status.json) holds the final state and ledger totals, and the [summary](../artifacts/experiments/summary.md) lists every Public development round.

The native completed-bundle interface is `uv run --offline --no-sync hackapizza eval --artifact-replay artifacts/experiments`. It verifies artifacts without labels or an API key, but requires complete score artifacts and a seal. The closed experiment has no prediction seal, Private scores or bundle, so completed-bundle replay is unavailable. Do not regenerate Public, dispatch Private or reset claims to manufacture the missing artifacts; see [evaluation](evaluation.md) for the protocol.

Full LLM replay additionally needs the matching ignored local parsing, extraction, embeddings, request and plan caches. A fresh clone does not carry those caches. An offline cache miss must fail closed; installing the package or verifying a score artifact is not equivalent to reproducing model generation. Replaying recorded scores is distinct from scoring against answer keys and from rerunning providers.

For new local scoring, the CLI accepts an explicitly provided ignored external-label file and emits JSON/CSV/Markdown reports. Ground-truth download and provenance handling use corramr data, not an authenticated official competition feed. Do not vendor the labels. Normalized dish mappings are checked including ID 93, but answer provenance remains unverified. Public tuning precedes frozen, once-only Private evaluation; replay must return the unchanged artifact. See [evaluation protocol](evaluation.md).

## Paid runs

Paid dispatch is explicit (`--online` downstream) and requires the configured OpenAI model/rate evidence plus `OPENAI_API_KEY` in the process environment. Do not put credential values in files or command transcripts. All stages and runs share the canonical repository ledger; configured cache locations cannot create another budget. The USD 5 protective ceiling implements the human €10 cap with a reserve rather than a billed-EUR guarantee. Reservations, failures, unknown usage and retries count conservatively. The human cap does not imply free or completed execution.

Cold and warm generation, local artifact verification and full disk-cache replay have different timing meanings. Report only generated stage/request metrics with configuration/source hashes, and identify shared-asset allocation and missing usage. Historical notebook/submission cost, model and latency remain unknown.
