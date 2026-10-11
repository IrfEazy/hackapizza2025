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
data/index files are preserved. Clearing a secret-bearing output does not alter
the cell's nonsecret source. Retained outputs are scanned alongside source,
attachments and metadata; scanners cannot prove arbitrary binary or encoded
content secret-free.

Revoke/rotate every exposed provider credential using the providers' account
consoles, review usage/access logs, and restrict replacement credentials. Do not
test the old values. Project IDs are configuration identifiers rather than
authentication keys, but exposed IDs are removed as well. Working-tree cleanup
does **not** remove historical exposure or certify Git history clean.

## Local checks and prevention

Install native Gitleaks **8.24.2** from its
[official release](https://github.com/gitleaks/gitleaks/releases/tag/v8.24.2).
For Linux x64, verify the archive SHA256 against the upstream checksums:
`fa0500f6b7e41d28791ebc680f5dd9899cd42b58629218a5f041efa899151a8e`.
Other platforms require their corresponding upstream archive/checksum. Put the
verified executable on `PATH`; the checks reject missing or different versions.
Python 3.10 or later is required; checks need no third-party Python packages.

```sh
python3 -B scripts/check_security.py
```

This runs structural checks, synthetic-only detection/failure tests and actual
`gitleaks dir` scanning of the complete current directory (including hidden,
untracked and ignored local files, except Git internals). There is no history
scan, filename allowlist, fingerprint ignore file or inline allow-comment bypass.
Default Gitleaks rules remain enabled; additional contextual rules detect IBM
keys and Watsonx project literals, including escaped notebook JSON. Errors,
unexpected versions, unsupported file types and findings fail the check. The
wrapper emits only counts, rule IDs and line numbers, never matched content or
secret fields. Provider calls are absent. Local `.env` secrets are ignored by Git
but deliberately still flagged by this complete directory scan: keep them outside
the tree/use shell variables when validating or committing.

Install `pre-commit`, then run `pre-commit install` when ready to enable the hook.
The local system hook requires the same verified Gitleaks **8.24.2** release
binary on `PATH` as the standalone checks and CI; it does not build Gitleaks from
Go source, whose default version string fails the strict release-version check.
Ensure `gitleaks version` prints `8.24.2` in the environment used for commits.
Our entry runs the same complete checks and scans the **entire index snapshot**:
`git ls-files --stage -z` enumerates entries and `git cat-file blob` reads each
exact staged object into a private temporary directory, with replacement objects
disabled. Smudge filters are never applied. Unsafe paths, symlinks, gitlinks and
unmerged stages fail closed. This reads the index without editing it and catches
a secret staged while a sanitized copy exists in the working tree. Neither scan
reads history. Until the sanitized files
are staged, the existing index still contains the old notebook content, so the
staged check is expected to fail. Hook installation/staging were not performed by
this cleanup. Git hooks can be bypassed; CI independently downloads the pinned,
checksum-verified scanner and validates the complete checked-out candidate tree.

Scanner coverage is bounded by Gitleaks rules and decoding support (three decode
levels), and its binary/archive behavior. Files are not size-capped by our command.
No automatic cleanup or loading of pickles/FAISS occurs. A scanner finding in a
binary requires a separate human decision; never deserialize it to investigate.

## Human-operated history rewrite (not executed)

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
No commit, push, tag operation, history rewrite, remote deletion or data deletion
was performed in this cleanup.
