import json

import pytest

from app.ai.agents.llm_client import AIProviderError, LLMJsonClient
from app.application.http import HttpResponse
from app.application.platform_config import AIReasoningConfig, LLMProviderConfig
from app.domain.market_data import DataProviderId
from app.infrastructure.config_loader import load_platform_config


class ScriptedHttpClient:
    """Returns one scripted response per URL substring; records every POST's url and body.

    Gemini's endpoint path embeds the model name (``/models/{model}:generateContent``), so a
    fragment like ``"gemini-2.5-flash"`` targets one specific model in the router's try-list
    without needing a sequential response queue.
    """

    def __init__(self, responses_by_url_fragment: dict[str, HttpResponse]) -> None:
        self._responses = responses_by_url_fragment
        self.posts: list[str] = []
        self.bodies: list[str] = []

    def get(self, url, params=None, headers=None, timeout_seconds=10.0):
        raise AssertionError("LLM client should not issue GET requests")

    def post(self, url, body, params=None, headers=None, timeout_seconds=10.0):
        self.posts.append(url)
        self.bodies.append(body)
        for fragment, response in self._responses.items():
            if fragment in url:
                return response
        raise AssertionError(f"Unexpected POST to {url}")


def _reasoning_config(
    *,
    gemini_models: tuple[str, ...] = (),
    groq_models: tuple[str, ...] = (),
    gemini_enabled: bool = True,
    groq_enabled: bool = True,
) -> AIReasoningConfig:
    providers = []
    if gemini_models:
        providers.append(
            LLMProviderConfig(provider="gemini", enabled=gemini_enabled, models=gemini_models)
        )
    if groq_models:
        providers.append(
            LLMProviderConfig(provider="groq", enabled=groq_enabled, models=groq_models)
        )
    return AIReasoningConfig(providers=tuple(providers))


def _client(http, reasoning_config: AIReasoningConfig | None = None) -> LLMJsonClient:
    platform_config = load_platform_config("config/platform.json")
    return LLMJsonClient(
        http_client=http,
        groq_config=platform_config.providers[DataProviderId.GROQ],
        gemini_config=platform_config.providers[DataProviderId.GEMINI],
        reasoning_config=reasoning_config or platform_config.ai_reasoning,
    )


def _chat_completion_response(marker: str) -> HttpResponse:
    return HttpResponse(
        status_code=200,
        body=json.dumps(
            {
                "choices": [{"message": {"content": json.dumps({"marker": marker})}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            }
        ),
    )


def _gemini_response(marker: str) -> HttpResponse:
    return HttpResponse(
        status_code=200,
        body=json.dumps(
            {
                "candidates": [{"content": {"parts": [{"text": json.dumps({"marker": marker})}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
            }
        ),
    )


def test_default_config_tries_groq_before_gemini(monkeypatch):
    """platform.json's default order is groq-first, gemini-second — this is now the one
    order shared by both the committee and the lighter per-article news agent, since
    there's a single config-driven chain instead of two hardcoded ones. Groq is primary
    because it has zero observed failures in this project's history and no meaningful
    rate limit; Gemini's free tier is the scarcer resource (previously measured at 22/20
    RPD, 7/5 RPM under real usage) and belongs as the fallback, not the everyday call."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    http = ScriptedHttpClient({"api.groq.com": _chat_completion_response("groq")})
    client = _client(http)

    completion = client.complete("system", "user")

    assert completion.provider == "groq"
    assert completion.usage.model == "llama-3.3-70b-versatile"
    assert len(http.posts) == 1


def test_gemini_router_retries_next_model_on_rate_limit_then_succeeds(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    http = ScriptedHttpClient(
        {
            "gemini-3.5-flash": HttpResponse(status_code=429, body="rate limited"),
            "gemini-2.5-flash": _gemini_response("gemini"),
        }
    )
    reasoning_config = _reasoning_config(gemini_models=("gemini-3.5-flash", "gemini-2.5-flash"))
    client = _client(http, reasoning_config)

    completion = client.complete("system", "user")

    assert completion.provider == "gemini"
    assert completion.usage.model == "gemini-2.5-flash"
    assert len(http.posts) == 2
    assert [a.status for a in completion.attempts] == ["429", "SUCCESS"]
    assert [a.model for a in completion.attempts] == ["gemini-3.5-flash", "gemini-2.5-flash"]


def test_permanent_gemini_failure_skips_remaining_models_and_moves_to_groq(monkeypatch):
    """401/403 mean every model behind that key fails identically — don't burn through the
    rest of the Gemini model list, go straight to Groq instead."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    http = ScriptedHttpClient(
        {
            "generativelanguage.googleapis.com": HttpResponse(status_code=401, body="bad key"),
            "api.groq.com": _chat_completion_response("groq"),
        }
    )
    reasoning_config = _reasoning_config(
        gemini_models=("gemini-3.5-flash", "gemini-2.5-flash", "gemini-3-flash"),
        groq_models=("llama-3.3-70b-versatile",),
    )
    client = _client(http, reasoning_config)

    completion = client.complete("system", "user")

    assert completion.provider == "groq"
    gemini_posts = [p for p in http.posts if "generativelanguage" in p]
    assert len(gemini_posts) == 1
    assert len(http.posts) == 2
    assert completion.attempts[0].status == "401"


def test_retryable_gemini_failures_exhaust_every_model_before_falling_back_to_groq(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    http = ScriptedHttpClient(
        {
            "generativelanguage.googleapis.com": HttpResponse(status_code=503, body="busy"),
            "api.groq.com": _chat_completion_response("groq"),
        }
    )
    reasoning_config = _reasoning_config(
        gemini_models=("gemini-3.5-flash", "gemini-2.5-flash"),
        groq_models=("llama-3.3-70b-versatile",),
    )
    client = _client(http, reasoning_config)

    completion = client.complete("system", "user")

    assert completion.provider == "groq"
    gemini_posts = [p for p in http.posts if "generativelanguage" in p]
    assert len(gemini_posts) == 2
    assert len(http.posts) == 3


def test_disabled_provider_is_never_called(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    http = ScriptedHttpClient({"api.groq.com": _chat_completion_response("groq")})
    reasoning_config = _reasoning_config(
        gemini_models=("gemini-3.5-flash",),
        gemini_enabled=False,
        groq_models=("llama-3.3-70b-versatile",),
    )
    client = _client(http, reasoning_config)

    completion = client.complete("system", "user")

    assert completion.provider == "groq"
    assert len(http.posts) == 1


def test_unsupported_provider_name_is_skipped_without_crashing(monkeypatch):
    """A stale/unrecognized provider entry in config (e.g. a leftover "cerebras" block
    someone pastes back in later) is skipped gracefully, not a crash."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    http = ScriptedHttpClient({"api.groq.com": _chat_completion_response("groq")})
    reasoning_config = AIReasoningConfig(
        providers=(
            LLMProviderConfig(provider="cerebras", models=("gpt-oss-120b",)),
            LLMProviderConfig(provider="groq", models=("llama-3.3-70b-versatile",)),
        )
    )
    client = _client(http, reasoning_config)

    completion = client.complete("system", "user")

    assert completion.provider == "groq"
    assert completion.attempts[0].provider == "cerebras"
    assert completion.attempts[0].status == "unsupported_provider"


def test_all_providers_failing_raises_with_full_attempts_trail(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    http = ScriptedHttpClient(
        {
            "generativelanguage.googleapis.com": HttpResponse(status_code=500, body="gemini down"),
            "api.groq.com": HttpResponse(status_code=500, body="groq down"),
        }
    )
    reasoning_config = _reasoning_config(
        gemini_models=("gemini-3.5-flash", "gemini-2.5-flash"),
        groq_models=("llama-3.3-70b-versatile",),
    )
    client = _client(http, reasoning_config)

    with pytest.raises(AIProviderError) as excinfo:
        client.complete("system", "user")

    # Every model across every provider was tried — a clean raise, not a crash — so the
    # caller (AIResearchDesk.analyze) can degrade to its deterministic committee synthesis.
    assert len(http.posts) == 3
    assert len(excinfo.value.attempts) == 3
    assert all(a.status == "500" for a in excinfo.value.attempts)


def test_provider_attempts_are_recorded_on_a_successful_completion(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    http = ScriptedHttpClient(
        {
            "gemini-3.5-flash": HttpResponse(status_code=503, body="busy"),
            "gemini-2.5-flash": _gemini_response("gemini"),
        }
    )
    reasoning_config = _reasoning_config(gemini_models=("gemini-3.5-flash", "gemini-2.5-flash"))
    client = _client(http, reasoning_config)

    completion = client.complete("system", "user")

    assert len(completion.attempts) == 2
    first, second = completion.attempts
    assert first.provider == "gemini" and first.model == "gemini-3.5-flash"
    assert first.status == "503"
    assert second.status == "SUCCESS" and second.model == "gemini-2.5-flash"
    assert second.latency_ms is not None


def test_gemini_3_models_get_thinking_level_not_thinking_budget(monkeypatch):
    # Gemini 3.x models "think" by default; those tokens are deducted from the same
    # maxOutputTokens budget as the visible answer, and can silently return empty text when
    # the budget runs out mid-thought. Gemini 3.x only accepts thinkingLevel — sending
    # thinkingBudget alongside/instead is a 400 error on this model family.
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    http = ScriptedHttpClient({"generativelanguage.googleapis.com": _gemini_response("gemini")})
    reasoning_config = _reasoning_config(gemini_models=("gemini-3.5-flash",))
    client = _client(http, reasoning_config)

    client.complete("system", "user")

    sent_body = json.loads(http.bodies[0])
    assert sent_body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}


def test_gemini_2_5_models_get_thinking_budget_zero(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    http = ScriptedHttpClient({"generativelanguage.googleapis.com": _gemini_response("gemini")})
    reasoning_config = _reasoning_config(gemini_models=("gemini-2.5-flash",))
    client = _client(http, reasoning_config)

    client.complete("system", "user")

    sent_body = json.loads(http.bodies[0])
    assert sent_body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}


def test_gemini_2_0_models_get_no_thinking_config_at_all(monkeypatch):
    # gemini-2.0-flash predates "thinking" and doesn't support the field, so nothing should
    # be sent rather than risk a rejected request on a model that doesn't understand it.
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    http = ScriptedHttpClient({"generativelanguage.googleapis.com": _gemini_response("gemini")})
    reasoning_config = _reasoning_config(gemini_models=("gemini-2.0-flash",))
    client = _client(http, reasoning_config)

    client.complete("system", "user")

    sent_body = json.loads(http.bodies[0])
    assert "thinkingConfig" not in sent_body["generationConfig"]


def test_gemini_empty_text_from_a_stalled_thinking_response_does_not_crash_the_call(monkeypatch):
    # Reproduces the real failure mode: a 200 response where candidates[0].content.parts[0].text
    # is empty (finishReason MAX_TOKENS hit while still "thinking"). The HTTP layer should not
    # raise for this — it hands back an empty raw_json, and it's the caller's contract
    # validation that correctly rejects it and triggers the deterministic fallback.
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    empty_response = HttpResponse(
        status_code=200,
        body=json.dumps(
            {
                "candidates": [
                    {"content": {"parts": [{"text": ""}]}, "finishReason": "MAX_TOKENS"}
                ],
                "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 600},
            }
        ),
    )
    http = ScriptedHttpClient({"generativelanguage.googleapis.com": empty_response})
    reasoning_config = _reasoning_config(gemini_models=("gemini-3.5-flash",))
    client = _client(http, reasoning_config)

    completion = client.complete("system", "user")

    assert completion.provider == "gemini"
    assert completion.raw_json == ""
