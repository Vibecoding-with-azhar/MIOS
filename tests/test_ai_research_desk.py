import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from app.ai.agents.llm_client import LLMJsonClient
from app.ai.context_builder import AIContextBuilder
from app.ai.research_desk import AIResearchDesk
from app.application.engines.decision_engine import (
    DecisionEngine,
    InvestmentScoringEngine,
    OpportunityFilter,
)
from app.application.engines.fundamental_engine import FundamentalIntelligenceEngine
from app.application.engines.geopolitical_engine import GeopoliticalIntelligenceEngine
from app.application.engines.institutional_engine import InstitutionalIntelligenceEngine
from app.application.engines.news_engine import NewsIntelligenceEngine
from app.application.engines.regime_engine import MarketRegimeEngine
from app.application.engines.technical_engine import TechnicalIntelligenceEngine
from app.application.http import HttpResponse
from app.domain.ai import AgentRole
from app.domain.enums import Recommendation
from app.domain.intelligence import AnalysisBundle, DecisionContext, MarketDataSnapshot
from app.domain.market_data import (
    CotPositioningSnapshot,
    DataProviderId,
    EtfFlowSnapshot,
    MacroSeriesObservation,
    MarketSymbol,
    NewsArticle,
    OhlcBar,
    Timeframe,
)
from app.infrastructure.config_loader import (
    load_ai_research_config,
    load_decision_engine_config,
    load_platform_config,
)


class FakeAIHttpClient:
    """Records every POST made and always answers with a committee-style payload.

    The research desk now makes exactly one LLM call per cycle (the committee synthesis),
    so there is no longer a per-specialist payload branch to choose between.
    """

    def __init__(self) -> None:
        self.posts: list[dict] = []

    def get(self, url, params=None, headers=None, timeout_seconds=10.0):
        raise AssertionError("AI research should not issue GET requests")

    def post(self, url, body, params=None, headers=None, timeout_seconds=10.0):
        request = {
            "url": url,
            "body": json.loads(body),
            "params": params or {},
            "headers": headers or {},
        }
        self.posts.append(request)
        return HttpResponse(
            status_code=200,
            body=json.dumps(
                {
                    "choices": [{"message": {"content": json.dumps(_committee_payload())}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7},
                }
            ),
        )


def test_research_desk_makes_a_single_llm_call_for_committee_synthesis(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    platform_config = load_platform_config("config/platform.json")
    research_config = load_ai_research_config("config/ai_research.json")
    http = FakeAIHttpClient()
    desk = AIResearchDesk(
        config=research_config,
        client=LLMJsonClient(
            http_client=http,
            groq_config=platform_config.providers[DataProviderId.GROQ],
            gemini_config=platform_config.providers[DataProviderId.GEMINI],
            reasoning_config=platform_config.ai_reasoning,
        ),
    )

    report = desk.analyze(_analysis_bundle())

    assert len(report.analyst_reports) == 8
    assert {item.role for item in report.analyst_reports} == {
        AgentRole.TECHNICAL_ANALYST,
        AgentRole.MACRO_ECONOMIST,
        AgentRole.FEDERAL_RESERVE_ANALYST,
        AgentRole.INSTITUTIONAL_ANALYST,
        AgentRole.ETF_FLOW_ANALYST,
        AgentRole.NEWS_ANALYST,
        AgentRole.GEOPOLITICAL_ANALYST,
        AgentRole.RISK_ANALYST,
    }
    # Every specialist report is built straight from its deterministic engine now — no
    # per-specialist LLM call is made for it.
    assert all(item.provider == "deterministic_fallback" for item in report.analyst_reports)
    assert all(item.usage is None for item in report.analyst_reports)
    # The single combined call produces only the committee-style synthesis.
    assert report.committee_report.provider == "groq"
    assert report.committee_report.conflicting_evidence
    assert report.committee_report.usage is not None
    assert report.committee_report.usage.prompt_tokens == 11
    assert len(http.posts) == 1


def test_research_desk_combined_context_covers_every_deterministic_engine():
    bundle = _analysis_bundle()
    contexts = AIContextBuilder()

    combined = contexts.for_research_desk(bundle)

    assert set(combined.facts) == {
        "technical",
        "price_context",
        "fundamental",
        "us_events",
        "institutional",
        "etf_flow",
        "news",
        "geopolitical",
        "regime",
        "data_status",
    }
    assert combined.facts["regime"]["regime_classification"] == bundle.regime.regime.value
    assert combined.facts["data_status"]["technical"] == bundle.technical.status.value


def test_specialists_receive_only_their_scoped_facts():
    bundle = _analysis_bundle()
    contexts = AIContextBuilder()

    technical = contexts.for_specialist(AgentRole.TECHNICAL_ANALYST, bundle)
    news = contexts.for_specialist(AgentRole.NEWS_ANALYST, bundle)
    risk = contexts.for_specialist(AgentRole.RISK_ANALYST, bundle)

    assert set(technical.facts) == {"technical", "price_context"}
    assert set(news.facts) == {"news", "articles"}
    assert "technical" not in news.facts
    assert set(risk.facts) == {"risks", "data_status"}


def test_research_desk_degrades_committee_to_deterministic_synthesis_when_the_call_fails(
    monkeypatch,
):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    platform_config = load_platform_config("config/platform.json")
    research_config = load_ai_research_config("config/ai_research.json")
    http = FakeAIHttpClient()
    desk = AIResearchDesk(
        config=research_config,
        client=LLMJsonClient(
            http_client=http,
            groq_config=platform_config.providers[DataProviderId.GROQ],
            gemini_config=platform_config.providers[DataProviderId.GEMINI],
            reasoning_config=platform_config.ai_reasoning,
        ),
    )

    report = desk.analyze(_analysis_bundle())

    assert len(report.analyst_reports) == 8
    assert all(item.provider == "deterministic_fallback" for item in report.analyst_reports)
    # These are the normal, intended path (no per-specialist LLM call is made at all) rather
    # than a degraded AI-failure fallback, so they carry real confidence and no fallback_reason
    # even when the committee call itself has no credentials to work with.
    assert all(item.fallback_reason is None for item in report.analyst_reports)
    assert report.committee_report.provider == "deterministic_fallback"
    assert report.committee_report.confidence_adjustment < 0
    assert not http.posts


def test_committee_trace_is_advisory_and_cannot_override_deterministic_wait(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    platform_config = load_platform_config("config/platform.json")
    research_config = load_ai_research_config("config/ai_research.json")
    decision_config = load_decision_engine_config("config/decision_engine.json")
    desk = AIResearchDesk(
        config=research_config,
        client=LLMJsonClient(
            http_client=FakeAIHttpClient(),
            groq_config=platform_config.providers[DataProviderId.GROQ],
            gemini_config=platform_config.providers[DataProviderId.GEMINI],
            reasoning_config=platform_config.ai_reasoning,
        ),
    )
    analysis = _analysis_bundle()
    research = desk.analyze(analysis)
    bullish_committee = research.committee_report.model_copy(
        update={"final_recommendation": Recommendation.STRONG_BUY, "confidence_adjustment": 10}
    )
    context = DecisionContext(
        market_data=analysis.market_data,
        technical=analysis.technical,
        fundamental=analysis.fundamental,
        news=analysis.news,
        geopolitical=analysis.geopolitical,
        institutional=analysis.institutional,
        regime=analysis.regime,
        opportunity=OpportunityFilter(decision_config).assess(analysis),
        investment_score=InvestmentScoringEngine().score(analysis),
        research_desk_report=research.model_copy(update={"committee_report": bullish_committee}),
    )

    decision = DecisionEngine(decision_config).decide(context)

    assert decision.recommendation is Recommendation.WAIT
    assert decision.decision_trace is not None
    assert decision.decision_trace.committee_adjustment == 10
    assert decision.decision_trace.required_confirmations
    assert decision.research_desk_report is not None


def _committee_payload() -> dict:
    return {
        "final_recommendation": "Hold",
        "confidence": 61,
        "summary": "Specialists agree on support but differ on conviction.",
        "disagreements": ["Macro confidence is lower than technical confidence."],
        "missing_evidence": ["No validated real-yield series is present."],
        "weak_evidence": ["News confirmation is limited."],
        "conflicting_evidence": ["Positioning can amplify either direction."],
        "required_confirmations": ["Wait for release and price confirmation."],
        "confidence_adjustment": -4,
        "why_not_buy": "The committee lacks independent macro confirmation.",
        "why_not_sell": "The technical and institutional evidence remains constructive.",
        "alternative_scenarios": ["A stronger dollar would weaken the gold case."],
    }


def _analysis_bundle() -> AnalysisBundle:
    now = datetime(2026, 7, 13, 12, 0, tzinfo=UTC)
    bars = tuple(
        OhlcBar(
            symbol=MarketSymbol.XAU_USD,
            provider_symbol="XAU/USD",
            timeframe=Timeframe.ONE_HOUR,
            timestamp=now - timedelta(hours=34 - index),
            open=Decimal("2300") + Decimal(index),
            high=Decimal("2303") + Decimal(index),
            low=Decimal("2298") + Decimal(index),
            close=Decimal("2301") + Decimal(index),
            volume=Decimal("1000"),
            provider=DataProviderId.TWELVE_DATA,
        )
        for index in range(35)
    )
    dxy = (
        MacroSeriesObservation(
            series_id="DTWEXBGS",
            date=now - timedelta(days=1),
            value=Decimal("105"),
            provider=DataProviderId.FRED,
        ),
        MacroSeriesObservation(
            series_id="DTWEXBGS",
            date=now,
            value=Decimal("104"),
            provider=DataProviderId.FRED,
        ),
    )
    article = NewsArticle(
        article_id="research-news",
        title="Gold finds support as rate-cut expectations rise",
        url="https://example.test/gold",
        source_name="Example",
        published_at=now,
        summary="Policy expectations support gold.",
        provider=DataProviderId.NEWSAPI,
    )
    cot = (
        CotPositioningSnapshot(
            report_date=now,
            market_name="GOLD - COMMODITY EXCHANGE INC.",
            managed_money_long=180000,
            managed_money_short=90000,
            managed_money_net=90000,
        ),
    )
    flow = EtfFlowSnapshot(
        date=now,
        fund="GLD",
        total_ounces=Decimal("25100000"),
        daily_ounce_change=Decimal("100000"),
    )
    market_data = MarketDataSnapshot(
        bars=bars,
        dxy_observations=dxy,
        news_articles=(article,),
        geopolitical_articles=(article,),
        cot_positioning=cot,
        gld_flow=flow,
        collected_at=now,
    )
    technical = TechnicalIntelligenceEngine().analyze(bars)
    fundamental = FundamentalIntelligenceEngine().analyze(dxy, ())
    institutional = InstitutionalIntelligenceEngine().analyze(cot, flow)
    news = NewsIntelligenceEngine().analyze((article,))
    geopolitical = GeopoliticalIntelligenceEngine().analyze((article,))
    decision_config = load_decision_engine_config("config/decision_engine.json")
    regime = MarketRegimeEngine(decision_config.weights).analyze(
        technical,
        fundamental,
        news,
        geopolitical,
    )
    return AnalysisBundle(
        market_data=market_data,
        technical=technical,
        fundamental=fundamental,
        news=news,
        geopolitical=geopolitical,
        institutional=institutional,
        regime=regime,
    )
