import json

from app.ai.agents.llm_client import AIProviderError, LLMJsonClient
from app.ai.validator import AIJsonValidator
from app.application.http import HttpClient
from app.application.platform_config import AIReasoningConfig, ApiProviderConfig
from app.domain.ai import (
    AgentRole,
    AIContext,
    AINewsImpactAssessment,
    AIResponseEnvelope,
)


class GroqNewsAnalystAgent:
    """Backward-compatible news-impact specialist backed by the shared LLM client."""

    def __init__(
        self,
        *,
        http_client: HttpClient,
        groq_config: ApiProviderConfig,
        gemini_config: ApiProviderConfig,
        reasoning_config: AIReasoningConfig,
        validator: AIJsonValidator | None = None,
    ) -> None:
        self._client = LLMJsonClient(
            http_client=http_client,
            groq_config=groq_config,
            gemini_config=gemini_config,
            reasoning_config=reasoning_config,
        )
        self._validator = validator or AIJsonValidator()

    @property
    def role(self) -> AgentRole:
        return AgentRole.NEWS_ANALYST

    def analyze(self, context: AIContext) -> AIResponseEnvelope:
        assessment, raw_json, provider = self.analyze_impact(context)
        return AIResponseEnvelope(
            role=self.role,
            prompt_version=f"news-impact/{provider}",
            raw_json=raw_json,
            validated=assessment is not None,
            validation_error=None if assessment is not None else "AI assessment was not validated.",
        )

    def analyze_impact(self, context: AIContext) -> tuple[AINewsImpactAssessment, str, str]:
        def is_valid(raw_json: str) -> bool:
            assessment, _error = self._validator.validate(raw_json, AINewsImpactAssessment)
            return assessment is not None

        completion = self._client.complete(
            _system_prompt(), _user_prompt(context), is_valid=is_valid
        )
        assessment, validation_error = self._validator.validate(
            completion.raw_json,
            AINewsImpactAssessment,
        )
        if assessment is None:
            raise AIProviderError(
                f"{completion.provider}: validated JSON did not match news assessment: "
                f"{validation_error}"
            )
        return assessment, completion.raw_json, completion.provider


def _system_prompt() -> str:
    return (
        "You are an institutional gold market news analyst for physical XAU/USD "
        "investors. Analyze only the supplied facts. Return strict JSON only with "
        "keys severity, gold_impact_direction, gold_impact_magnitude, reliability, "
        "reasoning. Directions must be BULLISH, BEARISH, NEUTRAL, or MIXED. Numeric "
        "values are 0-100. Do not make a final investment recommendation."
    )


def _user_prompt(context: AIContext) -> str:
    return (
        f"Objective: {context.objective}\n"
        "Facts JSON:\n"
        f"{json.dumps(context.facts, default=str, ensure_ascii=True)}"
    )
