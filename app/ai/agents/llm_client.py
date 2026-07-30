import dataclasses
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from app.application.http import HttpClient
from app.application.platform_config import (
    AIReasoningConfig,
    ApiProviderConfig,
    AuthMode,
    LLMProviderConfig,
)
from app.domain.ai import AIProviderUsage, ProviderAttempt

logger = logging.getLogger("mios.ai")

# Circuit breaker: auto-reset after this many seconds so transient outages don't
# permanently disable a provider for the whole session.
_CIRCUIT_RESET_SECONDS = 600  # 10 minutes

# Retryable failures try the next model within the same provider — the failure looks
# transient (rate limit, server hiccup, garbled output) and a sibling model plausibly
# succeeds. Anything else (401/403, missing credentials, or an otherwise-unlisted 4xx)
# is treated as permanent: every model behind the same API key would fail identically,
# so we skip straight to the next provider instead of burning through the rest of the
# model list.
_RETRYABLE_STATUS = frozenset(
    {"429", "500", "502", "503", "504", "timeout", "invalid_json", "schema_invalid"}
)

_ProviderCall = Callable[[str, str, str], tuple["LLMJsonCompletion | None", str | None, str]]


class AIProviderError(RuntimeError):
    """Raised when no configured LLM provider returns a usable JSON completion."""

    def __init__(self, message: str, attempts: tuple[ProviderAttempt, ...] = ()) -> None:
        super().__init__(message)
        self.attempts = attempts


@dataclass(frozen=True)
class LLMJsonCompletion:
    raw_json: str
    provider: str
    usage: AIProviderUsage
    attempts: tuple[ProviderAttempt, ...] = ()


@dataclass
class _CircuitEntry:
    reason: str
    opened_at: float = field(default_factory=time.monotonic)

    def is_expired(self) -> bool:
        return (time.monotonic() - self.opened_at) >= _CIRCUIT_RESET_SECONDS


class LLMJsonClient:
    """Shared provider client with per-run circuit breaking (with TTL reset) for LLM JSON calls.

    Try-order and try-*what* both come from ``reasoning_config.providers``: each entry names a
    provider ("gemini", "groq") and an ordered list of models for that provider. Every model in
    a provider is tried in order until one succeeds or a permanent failure is hit; if the whole
    provider is exhausted, the client moves to the next provider in the list. This is the one
    provider order used everywhere — the research desk and the lighter per-article news agent
    both build their ``LLMJsonClient`` from the same ``AIReasoningConfig``, so there's a single
    fallback chain to reason about instead of two hardcoded ones.
    """

    def __init__(
        self,
        *,
        http_client: HttpClient,
        groq_config: ApiProviderConfig,
        gemini_config: ApiProviderConfig,
        reasoning_config: AIReasoningConfig,
    ) -> None:
        self._http_client = http_client
        self._groq_config = groq_config
        self._gemini_config = gemini_config
        self._reasoning_config = reasoning_config
        self._provider_failures: dict[str, _CircuitEntry] = {}
        self._calls: dict[str, _ProviderCall] = {
            "groq": self._call_groq,
            "gemini": self._call_gemini,
        }

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        is_valid: Callable[[str], bool] | None = None,
    ) -> LLMJsonCompletion:
        """Get a completion from the first available provider/model, in provider/model order.

        If ``is_valid`` is given, a response that fails it (e.g. a caller's Pydantic schema
        check) is treated the same as an HTTP-level failure: the next model in this provider
        is tried, and once the provider's models are exhausted, the next provider is tried -
        instead of returning malformed-but-parseable JSON as if it were a real success.
        LLMJsonClient stays schema-agnostic (it never imports a specific payload type); it
        just asks the caller whether it's happy with what came back.
        """
        attempts: list[ProviderAttempt] = []
        for provider_cfg in self._reasoning_config.providers:
            if not provider_cfg.enabled:
                continue
            call = self._calls.get(provider_cfg.provider)
            if call is None:
                attempts.append(
                    ProviderAttempt(
                        provider=provider_cfg.provider,
                        status="unsupported_provider",
                        error=f"No LLM call is implemented for provider {provider_cfg.provider!r}.",
                    )
                )
                continue
            # Check circuit breaker — auto-reset after TTL. Circuit-broken at the provider
            # level (not per model): if every model in a provider was exhausted last cycle,
            # there's little point re-trying all of them again within the reset window.
            entry = self._provider_failures.get(provider_cfg.provider)
            if entry is not None:
                if entry.is_expired():
                    logger.info(
                        "LLM circuit breaker for %s reset after timeout.", provider_cfg.provider
                    )
                    del self._provider_failures[provider_cfg.provider]
                else:
                    attempts.append(
                        ProviderAttempt(
                            provider=provider_cfg.provider,
                            status="circuit_open",
                            error=entry.reason,
                        )
                    )
                    continue
            completion, provider_attempts = self._try_provider(
                provider_cfg, call, system_prompt, user_prompt, is_valid
            )
            attempts.extend(provider_attempts)
            if completion is not None:
                return dataclasses.replace(completion, attempts=tuple(attempts))
            last_attempt = provider_attempts[-1] if provider_attempts else None
            reason = last_attempt.error if last_attempt else "unknown provider error"
            self._provider_failures[provider_cfg.provider] = _CircuitEntry(
                reason=_truncate_error(reason or "unknown provider error")
            )
            logger.warning(
                "LLM provider %s unavailable after %d model attempt(s): %s",
                provider_cfg.provider,
                len(provider_attempts),
                reason,
            )
        summary = "; ".join(f"{a.provider}/{a.model or '-'}: {a.status}" for a in attempts)
        raise AIProviderError(summary or "No LLM provider is configured", attempts=tuple(attempts))

    def _try_provider(
        self,
        provider_cfg: LLMProviderConfig,
        call: _ProviderCall,
        system_prompt: str,
        user_prompt: str,
        is_valid: Callable[[str], bool] | None,
    ) -> tuple[LLMJsonCompletion | None, list[ProviderAttempt]]:
        attempts: list[ProviderAttempt] = []
        for model in provider_cfg.models:
            started_at = time.perf_counter()
            completion, error, status = call(system_prompt, user_prompt, model)
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            is_schema_valid = is_valid is None or (
                completion is not None and is_valid(completion.raw_json)
            )
            if completion is not None and not is_schema_valid:
                completion = None
                error = "response did not match the expected schema"
                status = "schema_invalid"
            if completion is not None:
                attempts.append(
                    ProviderAttempt(
                        provider=provider_cfg.provider,
                        model=model,
                        status="SUCCESS",
                        latency_ms=latency_ms,
                    )
                )
                return completion, attempts
            attempts.append(
                ProviderAttempt(
                    provider=provider_cfg.provider,
                    model=model,
                    status=status,
                    latency_ms=latency_ms,
                    error=_truncate_error(error or "unknown error"),
                )
            )
            if status not in _RETRYABLE_STATUS:
                logger.info(
                    "%s/%s failed with permanent status %s; skipping remaining models for "
                    "this provider.",
                    provider_cfg.provider,
                    model,
                    status,
                )
                break
        return None, attempts

    def _call_groq(
        self, system_prompt: str, user_prompt: str, model: str
    ) -> tuple[LLMJsonCompletion | None, str | None, str]:
        api_key = _api_key(self._groq_config)
        if api_key is None:
            return (
                None,
                f"Required environment variable {self._groq_config.api_key_env} is not set.",
                "missing_api_key",
            )
        payload = {
            "model": model,
            "temperature": self._reasoning_config.temperature,
            "max_tokens": self._reasoning_config.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        started_at = time.perf_counter()
        try:
            response = self._http_client.post(
                _endpoint_url(self._groq_config, "chat_completions"),
                body=json.dumps(payload),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                timeout_seconds=self._groq_config.timeout_seconds,
            )
        except TimeoutError as error:
            return None, str(error), "timeout"
        except Exception as error:
            return None, str(error), "network_error"
        runtime_ms = int((time.perf_counter() - started_at) * 1000)
        if response.status_code >= 400:
            return None, response.body, str(response.status_code)
        try:
            data = json.loads(response.body)
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return (
                LLMJsonCompletion(
                    raw_json=_extract_json(str(content)),
                    provider="groq",
                    usage=AIProviderUsage(
                        provider="groq",
                        model=model,
                        prompt_tokens=int(usage.get("prompt_tokens") or 0),
                        completion_tokens=int(usage.get("completion_tokens") or 0),
                        runtime_ms=runtime_ms,
                    ),
                ),
                None,
                "SUCCESS",
            )
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
            return None, f"Invalid Groq response: {error}", "invalid_json"

    def _call_gemini(
        self, system_prompt: str, user_prompt: str, model: str
    ) -> tuple[LLMJsonCompletion | None, str | None, str]:
        api_key = _api_key(self._gemini_config)
        if api_key is None:
            return (
                None,
                f"Required environment variable {self._gemini_config.api_key_env} is not set.",
                "missing_api_key",
            )
        # Use proper system_instruction field for role separation (fixes prompt quality issue)
        payload = {
            "systemInstruction": {
                "parts": [{"text": system_prompt}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}],
                }
            ],
            "generationConfig": _gemini_generation_config(self._reasoning_config, model),
        }
        started_at = time.perf_counter()
        try:
            response = self._http_client.post(
                _endpoint_url(self._gemini_config, "generate_content", model=model),
                body=json.dumps(payload),
                params=_auth_params(self._gemini_config),
                headers={"Content-Type": "application/json"},
                timeout_seconds=self._gemini_config.timeout_seconds,
            )
        except TimeoutError as error:
            return None, str(error), "timeout"
        except Exception as error:
            return None, str(error), "network_error"
        runtime_ms = int((time.perf_counter() - started_at) * 1000)
        if response.status_code >= 400:
            return None, response.body, str(response.status_code)
        try:
            data = json.loads(response.body)
            content = data["candidates"][0]["content"]["parts"][0]["text"]
            usage = data.get("usageMetadata", {})
            return (
                LLMJsonCompletion(
                    raw_json=_extract_json(str(content)),
                    provider="gemini",
                    usage=AIProviderUsage(
                        provider="gemini",
                        model=model,
                        prompt_tokens=int(usage.get("promptTokenCount") or 0),
                        completion_tokens=int(usage.get("candidatesTokenCount") or 0),
                        runtime_ms=runtime_ms,
                    ),
                ),
                None,
                "SUCCESS",
            )
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
            return None, f"Invalid Gemini response: {error}", "invalid_json"


def _api_key(config: ApiProviderConfig) -> str | None:
    if config.api_key_env is None:
        return None
    value = os.getenv(config.api_key_env)
    return value or None


def _auth_params(config: ApiProviderConfig) -> dict[str, str]:
    if config.auth_mode != AuthMode.QUERY_PARAM or config.api_key_param is None:
        return {}
    api_key = _api_key(config)
    return {config.api_key_param: api_key} if api_key else {}


def _gemini_generation_config(reasoning_config: AIReasoningConfig, model: str) -> dict[str, object]:
    config: dict[str, object] = {
        "temperature": reasoning_config.temperature,
        "maxOutputTokens": reasoning_config.max_tokens,
    }
    thinking_config = _gemini_thinking_config(model)
    if thinking_config is not None:
        config["thinkingConfig"] = thinking_config
    return config


def _gemini_thinking_config(model: str) -> dict[str, object] | None:
    """Gemini 2.5+/3.x models "think" by default, and those thinking tokens are deducted
    from the same maxOutputTokens budget as the visible answer — when the budget runs out
    mid-thought, the visible text comes back empty (a documented Gemini API behavior, not a
    bug in this client). This keeps that from silently consuming the whole budget.

    Gemini 3.x uses ``thinkingLevel``; Gemini 2.5.x uses ``thinkingBudget`` (0 disables it
    outright). Sending both in the same request is a 400 error, so exactly one is chosen based
    on the model name. Older, non-thinking models (e.g. gemini-2.0-flash) don't support this
    field at all, so nothing is sent for anything outside the two known families.
    """
    if model.startswith("gemini-3"):
        return {"thinkingLevel": "LOW"}
    if model.startswith("gemini-2.5"):
        return {"thinkingBudget": 0}
    return None


def _endpoint_url(config: ApiProviderConfig, endpoint_name: str, **values: str) -> str:
    endpoint = config.endpoints[endpoint_name]
    path = endpoint.path.format(**values)
    if path.startswith("http"):
        return path
    return f"{config.base_url}{path}"


def _extract_json(value: str) -> str:
    """Safely extract a JSON object from LLM output, handling fenced code blocks."""
    import re

    stripped = value.strip()
    # Handle fenced code blocks: ```json ... ``` or ``` ... ```
    fence_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", stripped)
    if fence_match:
        stripped = fence_match.group(1).strip()
    # Extract outermost JSON object
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end >= start:
        return stripped[start : end + 1]
    return stripped


def _truncate_error(value: str) -> str:
    return value[:1000]
