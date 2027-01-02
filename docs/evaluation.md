# Local evaluation and frozen holdout

The runner reads external split row IDs and Usage only. Labels are read solely
by the offline scorer. External corramr labels have unverified provenance;
measurements are local development scores, not official competition results.

`config/runs/package.json` declares the canonical ordered 100-question digest,
expected IDs, reviewed taxonomy digest and source inventory policy. Every
question must match its taxonomy prompt hash before pilot, generation or scoring.
Synthetic tests declare their own small question universe explicitly. The package
includes the immutable original submission, four cheap variants and the approved
`structured_mini` model-size ablation; mini is excluded from cheap-winner selection.
No additional stronger-planner comparison is part of this frozen batch.

A development run outside the frozen batch uses `hackapizza answer` with a questions
file that holds only Public rows and their `row_id`, so Private questions are never
sent. The scorer needs all 100 rows: add `[]` for the Private ones, which `--split
public` does not score. To judge a planner change, run the old and the new contract
on the same model and extraction. Fix an entity that the store can recognise in the
deterministic resolution rather than in the prompt: a prompt change can alter other
answers and needs a new paid run, while a resolution change replays for free.
The run configuration can set the planner's `reasoning_effort` (default: the model
entry's) and `repeat` (2 or more), which pays for the same requests again under a new
cache identity; the same number replays. [`config/planner.json`](../config/planner.json)
and [`config/planner-menus.json`](../config/planner-menus.json) differ in the
extraction they read: the text rules or the current [menu reader](architecture.md#menu-reader);
[reproduction](reproduction.md) rebuilds both offline. The
[variation record](../artifacts/eval/planner-variation-gpt-6-luna.json) is the reason
for its effort. Compare versions by the mean of three runs each: at `medium` effort,
trust a difference above 0.02; a single `low` run moved by up to 0.06 with no change at
all. With three runs per effort these limits are rough. Delete the `.evidence.json` file and any extraction
written under `.local/` before the security check, which rejects their cache keys
there; both are rebuilt offline from the cache.

The first experiment is closed with Public results only. Its scores and status
are in the [closing record](../artifacts/experiments/completion-status.json) and
the [summary](../artifacts/experiments/summary.md). `structured` won the cheap
comparison; mini remains a separate comparison. No Private question was scored, so
the holdout stays available for a new experiment with its own frozen
configuration, available models and approved budget. The reason is recorded in
[decisions](decisions.md). Do not dispatch, score or alter the closed experiment.
The commands below describe the protocol for a new experiment.

Run commands in the external environment documented in the [README](../README.md#run-locally). All runner
commands are offline unless `--online` is explicitly supplied:

```bash
uv run --offline --no-sync python -B scripts/run_experiments.py preflight
uv run --offline --no-sync python -B scripts/run_experiments.py pilot --online
uv run --offline --no-sync python -B scripts/run_experiments.py public --online
uv run --offline --no-sync python -B scripts/run_experiments.py freeze
uv run --offline --no-sync python -B scripts/run_experiments.py private_predictions --online
uv run --offline --no-sync python -B scripts/run_experiments.py private
```

These commands describe the protocol, not evidence that a run has completed.
The pilot selects one deterministic menu and one Public question, writes isolated
assets, and never scores the incomplete corpus. Each request is checked against
the USD0.10 pilot allowance, stage allowances and unchanged USD5 project cap.
`preflight` constructs finalized shared-asset requests, records conservative
reserves and cache hits, and stops before credentials, reservation or transport.
Planner/retrieval context costs remain unavailable until full assets exist.

A checkpoint binds actual code, dependencies, configuration, question ordering,
models, ingested data, extraction, SQLite store, index and complete source
inventory. It is bound after initial asset preparation and before the first
answer. Existing checkpoints are checked before preparation or reuse; missing
identities and changed per-row question hashes fail closed. Scoring carries that
same identity and checks prediction sets against the checkpoint. Public rows
outside Public remain empty placeholders. Changing assets requires a fresh
checkpoint directory and Public generation; attaching a new fingerprint to old
answers is rejected.

Review every Public comparison before `freeze`. Freeze commits all configurations
and the winner before Private prediction. `private_predictions` completes every
row and atomically creates a write-once prediction seal. Existing bindings may be
verified unchanged, never replaced. Any started, completed or failed holdout
state closes generation. A canonical process lock serializes runner CLI phases.
`private` verifies every binding before scoring any configuration once. Failures
remain recorded and cannot be retried as fresh holdout evaluations.

Generate reports, perform Public/source-only review, then seal the complete
result bundle:

```bash
uv run --offline --no-sync python -B scripts/report_results.py
# Add reviewed annotations before sealing; see error-analysis.md.
uv run --offline --no-sync python -B scripts/report_results.py --seal
uv run --offline --no-sync hackapizza eval --artifact-replay artifacts/experiments
```

`--seal` validates existing reports without regenerating them. `bundle.json`
binds scores, exact-count sidecars, CSV/Markdown tables, summaries, cost records
and annotation JSON/CSV/Markdown files. It excludes mutable attempt logs and
itself. Existing bundles are verified rather than overwritten. Keep the bundle
and frozen code/configuration/source files together when committing results.

Native artifact replay works without ignored labels, predictions, provider cache,
registry or API key. It verifies hashes, split/configuration/question/category
coverage, duplicate IDs, integer intersection/union arithmetic in both JSON
representations and CSV, aggregate scores, summaries and integer ledger costs.
It neither reads labels nor dispatches requests. A seal detects content changes;
it is not a signature, independent label rescore or proof of authenticity. Asset
hashes identify the execution inputs; missing cache payloads are not rehashed.

`python -B scripts/replay.py --offline --require-predictions` additionally checks
local historical Public and final prediction CSVs and predicted set counts.
This is still artifact verification. Full answer regeneration is a separate
`hackapizza answer` run without `--online`; it requires the original local assets
and verified provider cache. The retained extraction and store predate the current
validation, so give a copy of the pipeline configuration fresh paths for both:

```bash
python3 -c 'import json; c = json.load(open("config/experiments.json")); c.update(extraction=".local/extraction-answer.json", store=".local/store-answer.sqlite"); json.dump(c, open(".local/answer.json", "w"))'
uv run --offline --no-sync hackapizza answer --config .local/answer.json --variant vector --questions data/domande.csv --out .local/answers.csv --accept-failed "Menu/Eredita Galattica.pdf"
```

([why the last option](architecture.md#failed-documents-and-dish-aliases)). On the
retained cache, `vector` and `hybrid` complete offline; `structured` and
`structured_fallback` stop because planner responses are missing. An offline cache
miss fails without credentials or network. Regenerated answers do not replace
sealed experiment predictions or authorize another Private score.

Accounting preserves every ledger attempt, including failed preparation and
unresolved reservations. Pilot attempts are distinguished from shared production
assets. Per-configuration incremental spend is separate from equal shared
allocation and standalone accounted cost. Standalone includes all applicable
shared attempts plus original ledger costs of reused asset/answer calls and own
attempts, each once. These overlapping configuration totals are not additive or
fresh-call price estimates. Provider request latency and warm artifact replay
timing are reported separately. Source/model payloads, prediction sets, labels
and manual gold remain ignored.

Completed reports also contain `question-metrics.json` and `question-metrics.csv`.
Each answered row records configuration, row ID, frozen split and question hash,
without question text, answer sets or source payloads. Sanitized calls preserve
origin reservation IDs and cache-hit flags. Exact requested/observed model IDs,
endpoint and configuration identity come from canonical ledger metadata. An
exact request-schema digest is recorded only when that metadata preserves it;
otherwise it is null. Current gateway records do not preserve that digest.

Token totals and cold provider latency sum distinct origin requests within each
question, including reused cached calls. Input tokens exclude cached input;
reasoning tokens are a subset of output. Missing usage or timing is null, never
invented zero. A row without provider calls has known zero provider usage and
latency. `answer_wall_seconds` is the original local measurement and can include
warm cache access; cold latency is the sum of origin provider durations, excluding
shared preparation and local answer processing.

Origin cost and actual incremental dispatch cost are separate integer-ledger
amounts. Applicable preparation includes all production shared attempts and
unique asset origins; each configuration divides that full preparation equally
across its answered rows. These allocations overlap between configurations.
The configuration summary divides full standalone accounted cost (preparation,
unique answer origins and own attempts) by answered count, and separately divides
actual incremental answer spend by that count. Failed attempts without a provable
row link remain in `unattributed_request_ids` and `unattributed_failed_request_ids`,
with their charges and configuration residuals. Their missing tokens, model IDs
and question attribution are never fabricated. Project spend still counts every
canonical ledger attempt once in `cost-latency.json`.

Native artifact replay checks complete question/configuration coverage, question
hashes, frozen masks, nullable usage, distinct origins, ledger attribution,
per-row arithmetic, configuration means, unattributed exposure and exact CSV
encoding. It returns recomputed configuration means in `question_metrics`; these
are the source for cost/latency claims. Both question artifacts are mandatory
parts of the completed seal. Timing integrity checks verify preserved measurements
and arithmetic; they do not independently reproduce historical elapsed time or
prove the authenticity of ledger metadata.

## Stage measures and the direct-reading baseline

Both scripts are offline by default; only `direct_reading.py --online` pays.

```bash
uv run --offline --no-sync python -B scripts/stage_report.py --gold GOLD.json --extraction EXTRACTION.json --ingested .cache/hackapizza/ingested.json --details
uv run --offline --no-sync python -B scripts/direct_reading.py --config config/planner.json --questions PUBLIC.csv --rows 2 4 --out OUT.csv --max-usd 0.10
```

The direct-reading cost depends on the [prompt cache](providers.md#adding-a-model): try one row first. `--max-usd` applies to each process, and a rerun resumes from the paid responses. When drawing a gold sample, match dish names against whole headings, because some names are the beginning of others.
