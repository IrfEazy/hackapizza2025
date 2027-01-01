"""Provider interface and bounded OpenAI transport. Offline by default."""

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Protocol

from hackapizza.budget import BudgetError, SpendLedger
from hackapizza.cache import DiskCache, OfflineCacheMiss, canonical, digest


REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


class ProviderError(RuntimeError):
    pass


class LostResponseError(ProviderError):
    """A paid response that could not be saved: stop dispatching."""


@dataclass(frozen=True)
class LLMResult:
    response: dict
    metadata: dict


class LLMProvider(Protocol):
    def invoke(self, request: dict, *, run_id: str, stage: str, config_hash: str, endpoint: str = "chat/completions") -> LLMResult: ...


def _is_text_part(part):
    return (isinstance(part, dict) and {"type", "text"} <= set(part) <= {"type", "text", "prompt_cache_breakpoint"}
            and part["type"] == "text" and isinstance(part["text"], str)
            and part.get("prompt_cache_breakpoint", {"mode": "explicit"}) == {"mode": "explicit"})


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenAIGateway:
    def __init__(self, cache_dir, ledger_path, model_config_path="config/models.json", *, offline=True, transport=None):
        self.cache = DiskCache(cache_dir)
        self.ledger_path = Path(ledger_path).resolve()
        self.model_config_path = Path(model_config_path).resolve()
        self.config = json.loads(self.model_config_path.read_text(encoding="utf-8"))
        self.offline = offline
        self.transport = transport or self._send
        if self.config.get("provider") != "openai":
            raise ProviderError("Unsupported provider configuration")
        budget = self.config["budget"]
        try:
            cap, reserve_factor, human_cap = (Decimal(budget[name]) for name in ("project_cap_usd", "eur_per_usd_reserve", "human_cap_eur"))
            valid = all(value.is_finite() and value > 0 for value in (cap, reserve_factor, human_cap))
        except (KeyError, ValueError, TypeError, InvalidOperation):
            raise BudgetError("Invalid project budget policy") from None
        if not valid or cap * reserve_factor > human_cap:
            raise BudgetError("Configured ceiling exceeds declared project budget")
        for model in self.config["models"].values():
            for name in ("input_usd_per_million", "cached_input_usd_per_million", "output_usd_per_million"):
                try:
                    rate = Decimal(model[name])
                except (ValueError, TypeError, InvalidOperation):
                    raise ProviderError("Invalid price configuration") from None
                if not rate.is_finite() or rate < 0:
                    raise ProviderError("Invalid price configuration")
            if Decimal(model["input_usd_per_million"]) == 0:
                raise ProviderError("Input pricing must be positive")
            if Decimal(model["cached_input_usd_per_million"]) > Decimal(model["input_usd_per_million"]):
                raise ProviderError("Cached input price exceeds reservation price")

    def _send(self, endpoint, request, key):
        # Proxy environment ignored: keys go directly to this fixed official host.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        req = urllib.request.Request("https://api.openai.com/v1/" + endpoint, data=canonical(request), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}, method="POST")
        try:
            with opener.open(req, timeout=self.config["limits"]["timeout_seconds"]) as response:
                data = response.read(self.config["limits"]["max_response_bytes"] + 1)
                if len(data) > self.config["limits"]["max_response_bytes"]:
                    raise ProviderError("Provider response exceeds storage bound")
                return json.loads(data), response.headers.get("x-request-id")
        except urllib.error.HTTPError as error:
            raise ProviderError(f"OpenAI HTTP status {error.code}; response body suppressed") from None
        except Exception:
            raise ProviderError("OpenAI transport failed; exposure retained and no automatic retry") from None

    def _bounds(self, endpoint, request):
        model = self.config["models"].get(request.get("model"))
        if model is None or endpoint != model["endpoint"] or endpoint not in {"chat/completions", "embeddings"}:
            raise ProviderError("Model or endpoint not approved")
        data = canonical(request)
        if len(data) > self.config["limits"]["max_request_bytes"]:
            raise ProviderError("Request exceeds configured bound")
        if endpoint == "chat/completions":
            allowed = {"model", "messages", "max_completion_tokens", "reasoning_effort", "response_format"}
            if set(request) - allowed or request.get("reasoning_effort") not in REASONING_EFFORTS:
                raise ProviderError("Unsupported chat setting; use a documented reasoning effort without temperature")
            messages = request.get("messages")
            if not isinstance(messages, list) or not messages or any(not isinstance(item, dict) or set(item) != {"role", "content"} or item["role"] not in {"system", "developer", "user", "assistant"} or not (isinstance(item["content"], str) or isinstance(item["content"], list) and item["content"] and all(map(_is_text_part, item["content"]))) for item in messages):
                raise ProviderError("Only text messages without tools are approved")
            if sum("prompt_cache_breakpoint" in part for item in messages if isinstance(item["content"], list) for part in item["content"]) > 3:
                raise ProviderError("Too many prompt cache breakpoints")
            output = request.get("max_completion_tokens")
            if type(output) is not int or not 0 < output <= self.config["limits"]["max_completion_tokens"]:
                raise ProviderError("Completion must have an explicit finite token bound")
            if "response_format" in request:
                form = request["response_format"]
                if not isinstance(form, dict) or form.get("type") not in {"json_schema", "json_object", "text"}:
                    raise ProviderError("Unsupported response format")
            # One UTF-8 byte per token upper bound plus generous protocol allowance.
            input_bound = len(data) + self.config["limits"]["prompt_protocol_tokens"]
        else:
            if set(request) - {"model", "input", "dimensions", "encoding_format"}:
                raise ProviderError("Unsupported embedding setting")
            inputs = request.get("input")
            inputs = [inputs] if isinstance(inputs, str) else inputs
            if not isinstance(inputs, list) or not inputs or any(not isinstance(item, str) or not item for item in inputs):
                raise ProviderError("Only nonempty text embedding inputs are approved")
            if any(len(item.encode("utf-8")) > model["context_tokens"] for item in inputs):
                raise ProviderError("Embedding input exceeds conservative context bound")
            if "dimensions" in request and (type(request["dimensions"]) is not int or not 0 < request["dimensions"] <= 1536):
                raise ProviderError("Invalid embedding dimensions")
            if request.get("encoding_format", "float") != "float":
                raise ProviderError("Use JSON float embeddings")
            input_bound = len(data) + self.config["limits"]["prompt_protocol_tokens"]
            output = 0
        if endpoint == "chat/completions" and input_bound + output > model["context_tokens"]:
            raise ProviderError("Request exceeds conservative context bound")
        cost = (Decimal(input_bound) * Decimal(model["input_usd_per_million"]) + Decimal(output) * Decimal(model["output_usd_per_million"])) / 1_000_000
        return model, input_bound, output, cost

    @staticmethod
    def _usage(response, model, input_bound, output_bound, endpoint):
        try:
            usage = response["usage"]
            prompt = usage["prompt_tokens"]
            output = usage.get("completion_tokens", 0) if endpoint == "embeddings" else usage["completion_tokens"]
            cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            if any(type(value) is not int or value < 0 for value in (prompt, output, cached)) or cached > prompt or prompt > input_bound or output > output_bound:
                raise BudgetError("Provider usage violates declared bounds")
            reasoning = usage.get("completion_tokens_details", {}).get("reasoning_tokens")
            if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= output):
                raise BudgetError("Provider reasoning usage violates declared bounds")
            cost = (Decimal(prompt - cached) * Decimal(model["input_usd_per_million"]) + Decimal(cached) * Decimal(model["cached_input_usd_per_million"]) + Decimal(output) * Decimal(model["output_usd_per_million"])) / 1_000_000
            return {"input_tokens": prompt - cached, "cached_input_tokens": cached, "output_tokens": output, "reasoning_tokens": reasoning}, cost
        except (KeyError, TypeError, AttributeError):
            return None, None

    def ledger(self):
        return SpendLedger(self.ledger_path, {"budget": self.config["budget"], "prices": self.config["models"], "project_cap_usd": self.config["budget"]["project_cap_usd"]})

    def invoke(self, request, *, run_id, stage, config_hash, endpoint="chat/completions"):
        # Freeze inputs before keying/dispatch so callers cannot mutate a billed request.
        request = json.loads(canonical(request))
        model, input_bound, output_bound, reserve = self._bounds(endpoint, request)
        key = self.cache.key(endpoint, request, {"config_hash": config_hash, "model_config": digest(self.config)})
        payload = self.cache.get(key)
        if payload is not None:
            metadata = dict(payload["metadata"], cache_hit=True, incremental_cost_usd="0", run_id=run_id, stage=stage)
            return LLMResult(payload["response"], metadata)
        if self.offline:
            raise OfflineCacheMiss("Offline cache miss; network and credential access disabled")
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ProviderError("OPENAI_API_KEY environment variable is required")
        ledger = self.ledger()
        reservation_id = ledger.reserve(key, reserve, run_id, stage, config_hash)
        started = time.perf_counter()
        try:
            response, provider_request_id = self.transport(endpoint, request, api_key)
            if not isinstance(response, dict) or api_key in canonical(response).decode("utf-8") or (provider_request_id and api_key in provider_request_id):
                raise ProviderError("Unsafe provider response suppressed")
            observed_model = response.get("model")
            if observed_model != request["model"]:
                raise ProviderError("Provider returned an unpriced or unexpected model")
        except Exception:
            ledger.finish(reservation_id, status="unknown_exposure")
            raise ProviderError("Provider request failed; full exposure retained, no automatic retry") from None
        elapsed = time.perf_counter() - started
        try:
            usage, actual = self._usage(response, model, input_bound, output_bound, endpoint)
        except BudgetError:
            ledger.finish(reservation_id, status="bound_violation")
            raise BudgetError("Usage violates declared bounds; project dispatch locked") from None
        metadata = {"provider": "openai", "endpoint": endpoint, "requested_model": request["model"], "observed_model": observed_model, "provider_request_id": provider_request_id, "reservation_id": reservation_id, "run_id": run_id, "stage": stage, "config_hash": config_hash, "cache_key": key, "cache_hit": False, "latency_seconds": elapsed, "usage": usage, "cost_usd": str(actual) if actual is not None else None, "incremental_cost_usd": str(actual) if actual is not None else None, "reserved_usd": str(reserve), "pricing": model, "model_config_hash": digest(self.config)}
        # Save before settling: a row must never be complete without its cached response.
        try:
            self.cache.put(key, {"response": response, "metadata": metadata})
        except Exception:
            ledger.finish(reservation_id, status="unknown_exposure")
            raise LostResponseError("Paid response was lost: cache save failed; full exposure retained") from None
        ledger.finish(reservation_id, actual=actual, metadata=metadata, status="complete" if actual is not None else "unknown_usage")
        return LLMResult(response, metadata)
