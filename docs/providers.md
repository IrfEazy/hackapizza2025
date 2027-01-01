# Provider, cache and spend accounting

Only OpenAI is enabled. Credentials are read from `OPENAI_API_KEY` at dispatch, never written to disk. The standard-library transport uses a fixed `https://api.openai.com/v1/` host, ignores proxy environment variables, refuses redirects and has no retry loop. Tools, images, audio, streaming, priority tiers and unbounded output are rejected. Exceptions never include response bodies, headers, credentials or transport exception text.

`config/models.json` pins the chat snapshots verified in the live model list. The main tier is `gpt-5-nano-2025-08-07`; the optional single stronger-tier ablation uses `gpt-5-mini-2025-08-07`. Both use `reasoning_effort: minimal` with an explicit `max_completion_tokens`, including reasoning. Temperature is omitted because these GPT-5 snapshots do not support setting it. Exact responses are reproducible through the cache; a fresh provider call is not guaranteed to be bitwise deterministic. The [nano](https://developers.openai.com/api/docs/models/gpt-5-nano) and [mini](https://developers.openai.com/api/docs/models/gpt-5-mini) model pages list their prices and dated snapshots. Both chat models have since been shut down, so their requests can only be replayed from the cache.

Embeddings use [`text-embedding-3-small`](https://developers.openai.com/api/docs/models/text-embedding-3-small). OpenAI exposes no dated embedding snapshot for this model. The exact requested and returned IDs are recorded, while cached embeddings provide repeatability. These model pages are the price sources recorded in configuration, not measured project expenditure.

Every production caller must share `.cache/hackapizza/spend.sqlite`, anchored to the canonical project root by the production factory. Changing ledger paths or deleting accounting state would bypass the project guard and is forbidden. Gateway, ledger and cache constructors immediately resolve their paths to absolute locations, so a later working-directory change cannot retarget accounting or cache storage. Model configuration is also resolved and loaded at construction. Tests use isolated temporary ledgers and mock transport, with no network or paid calls. The configured USD ceiling and a conservative EUR reserve factor leave room below the human's EUR10 cap for tax and exchange-rate changes. This is a protective policy estimate, not an invoice or a claim about realized currency conversion; the ECB reference and date are recorded separately in configuration.

Before any network dispatch the SQLite ledger acquires an immediate transaction, checks cumulative charges, and reserves the uncached input upper bound plus the maximum output cost. The input bound is the entire canonical request's UTF-8 byte count plus a generous protocol allowance. Only text input is accepted; embeddings additionally enforce a conservative per-input context bound. Costs use decimal arithmetic and are rounded up to integer micro-USD in the ledger. A request that is pending, interrupted, timed out, rejected, or missing usage retains its full reservation indefinitely. The same request cannot be dispatched again without its verified cache. There are no implicit retries or age-based reservation releases; only the [explicit retry](#retrying-an-unresolved-request) below allows another attempt. An impossible usage report locks further project dispatch. Known input usage is split into uncached and cached tokens; completion tokens already include reasoning and are charged once. Price or budget changes cannot silently reset the existing ledger policy; only [new models](#adding-a-model) can be added.

The full endpoint, canonical request body, model configuration digest, caller's result-affecting configuration hash and cache format version define the disk key. Callers must include source hashes, prompts, schemas, normalization, retrieval and execution settings in that configuration. Each cache document includes a payload checksum, exact response and original accounting metadata. Writes use a private temporary file and atomic replacement. A damaged cache fails closed. Offline mode is the default: a cache miss fails before credential lookup or transport. Cache hits cost zero additional API spend and retain the original usage/cost metadata separately. Cache checksums detect corruption, not malicious edits by someone who controls the filesystem; neither caches nor the ledger are trusted third-party inputs.

The response is saved to the cache before its row is settled. If the save fails, the response is lost and the row is `unknown_exposure` with the full reservation; if settlement fails after the save, the next call is a cache hit. A lost response stops extraction before the next request.

## Retrying an unresolved request

The refusal of a repeated request names its id. `hackapizza retry <request-id>` authorizes one new attempt for a `pending` or `unknown_exposure` row, without network or API key. Run it on a `pending` row only after the process that created it has ended. The old row keeps its charge under a retired cache key, so the next `--online` call reserves the full amount again. Other statuses are refused.

## Adding a model

Copy `config/models.json` to a new file, add the model and its prices there, and select it with `models_config` in the run configuration. Do not edit the original: its digest is part of every cache key, and the frozen experiment pins it. For the same reason a run with the new file reuses no earlier response: it pays again for every request, including unresolved ones, within the same ceiling. The ledger appends new models to its stored policy and refuses a change to anything already stored.

The provider stores a reusable prompt prefix only at the end of the last user message, unless the request marks other points. When a long text is shared by requests that end differently, send it as a text part with `prompt_cache_breakpoint: {"mode": "explicit"}` (the gateway accepts up to three): without it, direct reading reused 0 tokens and cost nine times as much. Check `cached_input_tokens` on one request before a long run.

[`config/models-gpt-6-luna.json`](../config/models-gpt-6-luna.json) is such a file for `gpt-6-luna`; it prices all input at the cache-write rate, so the accounted cost is never below the real one. To reuse an extraction made by another model, name that model as `extraction_chat_model` in the configuration of `hackapizza answer`; `extract` and the experiment runner ignore the key. Rebuild that extraction first with `hackapizza extract` and a model file that lists its model: from a file without it, every document fails with `KeyError`.

## Integration

Integration shape:

```python
from hackapizza.llm import OpenAIGateway

gateway = OpenAIGateway(
    ".cache/hackapizza/llm",
    ".cache/hackapizza/spend.sqlite",
    offline=True,
)
result = gateway.invoke(
    {
        "model": gateway.config["default_chat_model"],
        "messages": [{"role": "user", "content": "A bounded QA prompt"}],
        "reasoning_effort": "minimal",
        "max_completion_tokens": 1024,
    },
    run_id="recorded-run-id",
    stage="query-planning",
    config_hash="digest-of-complete-result-affecting-configuration",
)
```

`result.response` is the full provider JSON. `result.metadata` records exact model IDs, request/reservation/cache IDs, stage/config linkage, disjoint usage, observed cold-call latency, prices, measured usage-derived USD cost when available, and retained reservation. Unknown usage has a null measured cost rather than an invented value. `SpendLedger.summary()` reports the ceiling and all known/uncertain accounting together. It must be checked alongside eval artifacts when reporting project spend.
