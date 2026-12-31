# Repository guidance

Read current state before edits. Source documents and `submission.csv` are immutable inputs; sanitized historical notebooks are archived under `notebooks/hackathon/` and must never be executed by checks. Preserve `artifacts/audit/` as the historical snapshot. `config/audit-policy.json` lists the only regenerable files allowed to be absent; retained copies still require original hashes. Never load legacy pickle/FAISS metadata.

`src/hackapizza/` contains parsers, typed extraction, SQLite storage, bounded query planning, retrieval, provider/cache/budget code and the offline scorer. `config/` owns provider, experiment and audit policy. `scripts/` runs offline audits and controlled experiments. See [architecture](docs/architecture.md), [evaluation](docs/evaluation.md), [reproduction](docs/reproduction.md), [security](docs/security.md) and current [progress](docs/progress.md).

Keep the Python environment and uv cache outside this strict-scanned tree:

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/hackapizza-project-venv
export UV_CACHE_DIR=/tmp/hackapizza-uv-cache
export PYTHONDONTWRITEBYTECODE=1
uv sync --locked --group dev
uv run --offline --no-sync python -B scripts/check_project.py
uv run --offline --no-sync python -B scripts/check_security.py
```

Add and remove libraries only with `uv add` and `uv remove` (`--dev` for tools),
never by editing `pyproject.toml`: uv picks the newest compatible versions and
writes their lower bounds. `uv lock --upgrade` updates them. Never overwrite `.cache/hackapizza/ingested.json`
([reason](docs/reproduction.md#source-parsing-demo)). The system pre-commit hook
uses `uv run --offline --no-sync`; keep the external environment/cache variables
above exported in the commit shell after syncing the dev group.

The security command requires the pinned native Gitleaks executable. Do not bypass scanning of ignored source-derived caches, put venv symlinks in the tree, or read real `.env` files. Never print keys or raw secret scan findings. Configure new paid work only through `OPENAI_API_KEY` and `config/models.json`; all request paths share the canonical repository ledger. Preserve the protective USD 5 ceiling beneath the €10 authorization and reserve worst-case retry/unknown-usage exposure before dispatch. Offline cache misses must fail without network requests.

The first experiment is closed with Public results only; its Private questions are unscored and reserved for a new frozen experiment. Tune on Public only. Labels stay in ignored runtime storage and never enter prompts. Freeze every requested comparison and the selected winner before Private; evaluate each frozen configuration once and replay unchanged artifacts thereafter. Public claims require generated metrics and external-label provenance; never describe local scores as official. Keep instructions and focused documentation synchronized with implementation. Do not alter source data, commit labels, switch provider, exceed the cap, publish, push, rewrite history or delete branches/tags without the human's reserved authorization.

Commit completed, verified work progressively without asking for confirmation in every session; the human has given standing authorization. Keep each commit message exactly one line in the form `type(scope): summary`, with no signature, signoff, coauthor trailer or other footer. This authorization never permits a push. In parallel work, coordinate the shared index with the lead and do not stage or commit another worker's changes. Existing commit messages and historical objects must not be rewritten under this authorization.
