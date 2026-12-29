# Credential handling and cleanup

All five notebooks use required `os.environ[...]` lookups for provider credentials
and the IBM Watsonx project ID. `.env.example` lists names with empty values.
Supply values privately through your shell or an ignored `.env`; most notebooks
expect shell configuration and do not automatically load `.env`. Missing names
raise immediately when the relevant setup cell runs. No defaults are provided.
The LlamaParse setup loads `.env` before its required lookup.

The notebooks remain historical experiments, and executing them can call paid
services. Security checks parse their JSON/Python source without executing cells,
importing provider SDKs, reading Git history, or deserializing indexes. Binary
data/index files were preserved during the Phase 0 cleanup. Clearing a secret-bearing output does not alter
the cell's nonsecret source. Retained outputs are scanned alongside source,
attachments and metadata; scanners cannot prove arbitrary binary or encoded
content secret-free.

The credentials once exposed in the notebooks (IBM, Google, OpenAI and Hugging
Face keys, plus a watsonx project ID) were revoked, and the providers reject the
keys. On 2026-12-29 they were also removed from the Git history (see
[below](#history-rewrite)). If a credential is exposed again, revoke it first,
then clean the history: a clean working tree does **not** remove past exposure.
GitHub secret scanning and push protection are enabled on the repository.

## Local checks and prevention

Install native Gitleaks **8.24.2** from its
[official release](https://github.com/gitleaks/gitleaks/releases/tag/v8.24.2).
For Linux x64, verify the archive SHA256 against the upstream checksums:
`fa0500f6b7e41d28791ebc680f5dd9899cd42b58629218a5f041efa899151a8e`.
Other platforms require their corresponding upstream archive/checksum. Put the
verified executable on `PATH`; the checks reject missing or different versions.
`check_security.py` verifies this first and stops, naming the expected and found
version, before running any test.
Python 3.10 or later is required. The guard parses TOML with standard-library
`tomllib` on Python 3.11+, or the explicitly pinned `tomli==2.5.0` development
dependency on Python 3.10. Keep the environment and cache outside the scanned tree:

```sh
export UV_PROJECT_ENVIRONMENT=/tmp/hackapizza-project-venv
export UV_CACHE_DIR=/tmp/hackapizza-uv-cache
export PYTHONDONTWRITEBYTECODE=1
uv sync --locked --group dev
uv run --offline --no-sync python -B scripts/check_security.py
```

This runs structural checks, synthetic-only detection/failure tests and actual
`gitleaks dir` scanning of the complete current directory (including hidden,
untracked and ignored local files, except Git internals). There is no history
scan, whole-file exclusion, fingerprint ignore file or inline allow-comment bypass.
Default Gitleaks rules remain enabled; additional contextual rules detect IBM
keys and Watsonx project literals, including escaped notebook JSON. Two literal
rules, `openai-key-literal` (`sk-` followed by at least 40 of `A-Za-z0-9_-`, which
covers `sk-proj-`, `sk-svcacct-` and legacy keys) and `huggingface-token-literal`
(`hf_` followed by at least 30 letters or digits), cover current-format OpenAI and
Hugging Face tokens. The default rules are insufficient: the OpenAI rule expects
exactly 20 characters on each side of the `T3BlbkFJ` marker, so it misses longer
project keys, and the Hugging Face rule accepts only 34 letters and does not
recognize the escaped closing quote used in notebook JSON. Errors,
unexpected versions, unsupported file types and findings fail the check. The
wrapper emits only counts, rule IDs and line numbers, never matched content or
secret fields. Provider calls are absent. Local `.env` secrets are ignored by Git
but deliberately still flagged by this complete directory scan: keep them outside
the tree/use shell variables when validating or committing.

The default generic-key rule has five narrow exceptions for generated SHA256
identifiers. Each requires a matching path **and** an exact JSON field/value
match, targets the individual scanner match (never the whole line or extracted
value), and accepts only exactly 64 lowercase hex characters after the field:

1. `key` or `cache_key` in `.cache/hackapizza/llm/<64 lowercase hex>.json`.
2. `cache_key` in `.cache/hackapizza/pilot/{measurement,extraction}.json`,
   `artifacts/experiments/pilot.json`,
   `artifacts/experiments/pilot-initial-failure.json` and
   `artifacts/experiments/cost-latency.json`.
3. `cache_key` in `.cache/hackapizza/experiments/<config>/measurement.json`,
   `.cache/hackapizza/{extraction,retrieval}.json`,
   `.cache/hackapizza/pilot/answer.json` and
   `artifacts/experiments/pilot-v<N>-failure.json`.
4. The field names `cache_key`, `Datapizza.pdf` and `scan_secrets.py` only (the
   two exact source-inventory file names observed in generated Public evidence,
   which trigger the keyword `api`) in
   `.cache/hackapizza/experiments/<config>/evidence.json`,
   `artifacts/experiments/attempts.jsonl`,
   `artifacts/experiments/<config>/public.json`,
   `artifacts/experiments/<config>/public.replay.json` and
   `artifacts/experiments/history/**/*.json[l]` (for example `public-round-N`).
   `<config>` is a single `[A-Za-z0-9_-]+` directory under
   `artifacts/experiments/`, or a single directory under
   `.cache/hackapizza/experiments/`.
5. `Datapizza.pdf` and `scan_secrets.py` only (not `cache_key`) in
   `artifacts/experiments/frozen.json`.

Gitleaks reads large files in chunks and can cut a complete hash in two, which
no closed regex matches. For this, `scan_secrets.py` (not the Gitleaks config,
so a direct `gitleaks` run still reports it) re-reads the source file and drops
a finding only if the rule is `generic-api-key`, the file is exactly
`.cache/hackapizza/experiments/<config>/evidence.json` under the scanned root
(no symlinks), and the whole line at the reported start line is optional
indentation, one of the three field names of exception 4 in quotes, a colon,
64 lowercase hex characters in quotes and an optional comma. A short, long,
unterminated or otherwise accompanied value stays reported; a read error fails
the scan. Line content is never printed.

Field names are an enumeration, not a pattern: extension-suffixed credential-like
names such as `api_key.json`, `secret.txt`, `OPENAI_API_KEY.md`, `password.toml`
or `token.lock`, and near misses (`my_scan_secrets.py`, `scan_secrets.py.bak`,
`datapizza.pdf`), still fail in every allowed path. Uppercase hex, 63 or 65
characters, trailing characters, nested or similarly named directories and
other file extensions also fail. A neighboring `api_key`, `apikey`, `secret`
or `OPENAI_API_KEY` still fails, including on the same line. Provider-specific,
IBM-key and project-ID rules remain active on every generated file, and no cache
or artifact directory is skipped.

Accepted residual risk: a genuine credential that happens to be exactly 64
lowercase hex characters under exactly one allowed field name in exactly one
allowed path is suppressed, because these exceptions classify identifiers by
context and cannot prove that data placed in a checksum field is safe. Provider
token formats (for example `sk-` and `hf_` tokens) are still detected by the
provider rules there, since the values would not match the exact hex pattern.

`config/security-policy.json` owns the reviewed path/field pairings and custom
detector definitions. The structural guard parses the complete TOML document,
permits only the declared root and nested properties, and requires the exact
paired exceptions and custom rules. Inline tables, dotted keys and escaped quoted
keys are checked by their decoded meaning. Global or custom-rule allowlists,
bounded wildcards, unrelated paths, exchanged matchers, malformed TOML, duplicates
and extra fields fail. Policy changes themselves require review: the
guard cannot establish that a changed policy is trustworthy or distinguish a real
64-character hexadecimal credential disguised as an approved checksum field.
Native synthetic regressions verify working-tree and raw staged-blob behavior,
including neighboring credentials and provider tokens in checksum fields.
Rule-specific `AND` and
`match` semantics follow the pinned release's
[configuration documentation](https://github.com/gitleaks/gitleaks/blob/v8.24.2/README.md#configuration).

Install `pre-commit`, then run `pre-commit install` when ready to enable the hook.
The local system hook uses `uv run --offline --no-sync`; keep the exported external
environment/cache paths above in the shell used for commits, and sync the dev
group before enabling the hook. It requires the same verified Gitleaks **8.24.2** release
binary on `PATH` as the standalone checks and CI; it does not build Gitleaks from
Go source, whose default version string fails the strict release-version check.
Ensure `gitleaks version` prints `8.24.2` in the environment used for commits.
Our entry runs the same complete checks and scans the **entire index snapshot**:
`git ls-files --stage -z` enumerates entries and `git cat-file blob` reads each
exact staged object into a private temporary directory, with replacement objects
disabled. Smudge filters are never applied. Unsafe paths, symlinks, gitlinks and
unmerged stages fail closed. This reads the index without editing it and catches
a secret staged while a sanitized copy exists in the working tree. Neither scan
reads history. During Phase 0, the index retained the old notebook content until
the sanitized files were staged; this caused the staged check to fail at that
time. Hook installation/staging were not performed by that cleanup. Git hooks can be bypassed; CI independently downloads the pinned,
checksum-verified scanner and validates the complete checked-out candidate tree.

Scanner coverage is bounded by Gitleaks rules and decoding support (three decode
levels), and its binary/archive behavior. Files are not size-capped by our command.
No automatic cleanup or loading of pickles/FAISS occurs. A scanner finding in a
binary requires a separate human decision; never deserialize it to investigate.

## History rewrite

Done on 2026-12-29 for `main`, `branch_ai`, the original-state tag and the
unpublished work, with file contents unchanged except for the removed values and
one machine-generated author email. [Decisions](decisions.md) maps the old commit
IDs still cited by audit files. The original commits of pull request #1 remain on
GitHub, an accepted residual exposure of revoked values. Never push from a clone
made before that date.

What to know before repeating it:

- Do not build the list of values from Gitleaks alone: it missed the OpenAI key and
  the Hugging Face token. Also search every blob for provider prefixes.
- `--sensitive-data-removal` needs Git 2.36 or later; with an older Git, omit it.
- Clone with `--no-local`, otherwise `git-filter-repo` refuses a local clone.

The procedure:

Follow the current
[git-filter-repo sensitive-data removal guidance](https://github.com/newren/git-filter-repo/blob/main/Documentation/git-filter-repo.txt)
and coordinate every collaborator and host administrator **before** publication.
History rewriting changes commit IDs/signatures, may invalidate tags and forks,
and cannot recall downloaded copies or caches. Revoke first. Keep an access-limited
backup until verification succeeds; it still contains the exposed values.

Use a disposable **fresh mirror clone** of the actual remote, outside this work
tree. Include all published branches/tags; handle any host-specific PR refs and
caches separately. Install a current `git-filter-repo` supporting
`--sensitive-data-removal`; do not bypass its fresh-clone safety check with
`--force`. These commands are for the human after explicit rewrite approval:

```sh
umask 077
mkdir -p /tmp/hackapizza-history-private
cp docs/security-replacements.template.txt /tmp/hackapizza-history-private/replacements.txt
chmod 600 /tmp/hackapizza-history-private/replacements.txt
```

Privately edit that file, replacing every placeholder with each distinct revoked
value; add separate `literal:` rules for all distinct exposed values. Remove the
LlamaParse placeholder if its value was never exposed. Never put that filled file
in Git, a chat, command argument, log or report. Include notebook **JSON-escaped
forms** as separate exact literals if they differ from the raw representation
(escapes, Unicode, slash/backslash/quote encodings); `--replace-text` acts on blob
bytes, not parsed JSON. Check commit/tag messages too. The guard checks structure
and unfilled placeholders without printing values; it cannot prove the inventory
of exposures complete.

```sh
python3 scripts/check_history_replacements.py /tmp/hackapizza-history-private/replacements.txt
```

After that passes, the following shell commands refuse an unfilled remote/clone
location. Fill these nonsecret locations manually. Save the validator's absolute
path first so the private-file guard still knows the original work tree.

```sh
validator="$PWD/scripts/check_history_replacements.py"
rewrite_remote='REPLACE_WITH_ACTUAL_REMOTE_URL'
rewrite_clone='REPLACE_WITH_ABSOLUTE_DISPOSABLE_MIRROR_PATH'
test "$rewrite_remote" != 'REPLACE_WITH_ACTUAL_REMOTE_URL' || exit 1
test "$rewrite_clone" != 'REPLACE_WITH_ABSOLUTE_DISPOSABLE_MIRROR_PATH' || exit 1
case "$rewrite_clone" in /*) ;; *) exit 1 ;; esac
python3 "$validator" /tmp/hackapizza-history-private/replacements.txt || exit 1
git clone --mirror "$rewrite_remote" "$rewrite_clone" || exit 1
cd "$rewrite_clone" || exit 1
git filter-repo --sensitive-data-removal \
  --replace-text /tmp/hackapizza-history-private/replacements.txt \
  --replace-message /tmp/hackapizza-history-private/replacements.txt
```

Do not publish immediately. Validate that branches/tags are present, notebooks
still parse, nonsecret source/data are preserved, and both historical blobs and
commit/tag messages no longer contain any listed exposed value. Use a private
metadata-only verification procedure; stock scanner diagnostics or `git log -p`
can expose missed values. Gitleaks alone is not a complete history/message check.
Inspect filter-repo's sensitive-data-removal report privately and follow the
host's purge procedure. The working-tree checker deliberately cannot establish
this history result. Archive/tag policy, any required new sanitized commit, force
publication, host cleanup and collaborator fresh clones require human action.
A history rewrite, publication and destructive remote operations always require
explicit human authorization.

## Archived notebooks and current runtime

Historical notebooks now live under `notebooks/hackathon/`, with a one-line explanatory header. The strict checker follows those paths; `scripts/audit.py --check` removes only that header in memory and verifies every cleaned original byte against the Phase 0 snapshot. The new package uses OpenAI through `OPENAI_API_KEY` only; archived multi-provider notebooks are historical evidence and must not be executed as the portfolio pipeline. The original-state tag points to the cleaned counterpart of the original commit.
