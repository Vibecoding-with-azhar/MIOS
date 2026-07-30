from app.domain.ai import AgentRole, AIContext, AnalystReport
from app.domain.common import EvidenceRecord, RiskRecord
from app.domain.intelligence import AnalysisBundle, DecisionContext


class AIContextBuilder:
    def from_analysis_bundle(self, bundle: AnalysisBundle) -> AIContext:
        return AIContext(
            context_id=f"analysis-{bundle.market_data.collected_at.isoformat()}",
            objective="Evaluate current XAU/USD evidence without making a final recommendation.",
            facts={
                "technical_score": bundle.technical.score,
                "fundamental_score": bundle.fundamental.score,
                "institutional_score": bundle.institutional.score,
                "news_score": bundle.news.score,
                "geopolitical_score": bundle.geopolitical.score,
                "market_regime": bundle.regime.regime.value,
            },
        )

    def from_decision_context(self, context: DecisionContext) -> AIContext:
        return AIContext(
            context_id=f"decision-{context.market_data.collected_at.isoformat()}",
            objective="Challenge the current decision context and identify uncertainty.",
            facts={
                "investment_score": context.investment_score.score,
                "opportunity_score": context.opportunity.opportunity_score,
                "opportunity_passed": context.opportunity.passed,
                "regime": context.regime.regime.value,
            },
        )

    def for_specialist(self, role: AgentRole, bundle: AnalysisBundle) -> AIContext:
        """Build the minimum fact set required for one specialist's mandate."""
        facts = _specialist_facts(role, bundle)
        return AIContext(
            context_id=f"{role.value}-{bundle.market_data.collected_at.isoformat()}",
            objective=f"Produce a bounded {role.value} report for physical gold investors.",
            facts=facts,
        )

    def for_committee(self, reports: tuple[AnalystReport, ...], context_id: str) -> AIContext:
        """The committee receives reports, never the raw market data world state."""
        return AIContext(
            context_id=f"committee-{context_id}",
            objective="Challenge specialist reports and form an advisory gold recommendation.",
            facts={
                "specialist_reports": [
                    {
                        "role": report.role.value,
                        "summary": report.summary,
                        "bullish_arguments": report.bullish_arguments,
                        "bearish_arguments": report.bearish_arguments,
                        "confidence": report.confidence,
                        "risks": report.risks,
                        "recommendation": report.recommendation.value,
                        "missing_evidence": report.missing_evidence,
                        "required_confirmations": report.required_confirmations,
                    }
                    for report in reports
                ]
            },
        )

    def for_research_desk(self, bundle: AnalysisBundle) -> AIContext:
        """One combined context spanning every deterministic engine.

        Used for the single research-desk LLM call: it replaces the eight scoped
        per-specialist contexts with one payload covering technical signals, macro/DXY
        reading, institutional COT/GLD data, news tone, geopolitical risk cues, and regime
        classification, so the committee-style synthesis is produced directly from
        deterministic evidence in one call instead of from eight LLM sub-reports.
        """
        return AIContext(
            context_id=f"research-desk-{bundle.market_data.collected_at.isoformat()}",
            objective=(
                "Synthesize technical, macro, institutional, news, geopolitical, and regime "
                "evidence into one committee-style bull/bear case, key risks, and a bounded "
                "confidence adjustment."
            ),
            facts={
                "technical": _analysis_facts(bundle.technical),
                "price_context": {
                    "quote": bundle.market_data.quote.model_dump(mode="json")
                    if bundle.market_data.quote is not None
                    else None,
                    "bar_count": len(bundle.market_data.bars),
                },
                "fundamental": _analysis_facts(bundle.fundamental),
                "us_events": [
                    event.model_dump(mode="json")
                    for event in bundle.market_data.economic_events
                    if event.country.upper() == "US"
                ],
                "institutional": _analysis_facts(bundle.institutional),
                "etf_flow": (
                    bundle.market_data.gld_flow.model_dump(mode="json")
                    if bundle.market_data.gld_flow is not None
                    else None
                ),
                "news": _analysis_facts(bundle.news),
                "geopolitical": _analysis_facts(bundle.geopolitical),
                "regime": {
                    **_analysis_facts(bundle.regime),
                    "regime_classification": bundle.regime.regime.value,
                },
                "data_status": {
                    "technical": bundle.technical.status.value,
                    "fundamental": bundle.fundamental.status.value,
                    "institutional": bundle.institutional.status.value,
                    "news": bundle.news.status.value,
                    "geopolitical": bundle.geopolitical.status.value,
                    "regime": bundle.regime.status.value,
                },
            },
        )


def _specialist_facts(role: AgentRole, bundle: AnalysisBundle) -> dict:
    if role == AgentRole.TECHNICAL_ANALYST:
        return {
            "technical": _analysis_facts(bundle.technical),
            "price_context": {
                "quote": bundle.market_data.quote.model_dump(mode="json")
                if bundle.market_data.quote is not None
                else None,
                "bar_count": len(bundle.market_data.bars),
            },
        }
    if role in {AgentRole.MACRO_ECONOMIST, AgentRole.FEDERAL_RESERVE_ANALYST}:
        us_events = [
            event.model_dump(mode="json")
            for event in bundle.market_data.economic_events
            if event.country.upper() == "US"
        ]
        return {"fundamental": _analysis_facts(bundle.fundamental), "us_events": us_events}
    if role == AgentRole.INSTITUTIONAL_ANALYST:
        return {"institutional": _analysis_facts(bundle.institutional)}
    if role == AgentRole.ETF_FLOW_ANALYST:
        return {
            "etf_flow": bundle.market_data.gld_flow.model_dump(mode="json")
            if bundle.market_data.gld_flow is not None
            else None,
            "institutional_evidence": _evidence_facts(bundle.institutional.evidence),
            "institutional_risks": _risk_facts(bundle.institutional.risks),
        }
    if role == AgentRole.NEWS_ANALYST:
        return {
            "news": _analysis_facts(bundle.news),
            "articles": [
                article.model_dump(mode="json") for article in bundle.market_data.news_articles[:20]
            ],
        }
    if role == AgentRole.GEOPOLITICAL_ANALYST:
        return {
            "geopolitical": _analysis_facts(bundle.geopolitical),
            "articles": [
                article.model_dump(mode="json")
                for article in bundle.market_data.geopolitical_articles[:20]
            ],
        }
    if role == AgentRole.RISK_ANALYST:
        return {
            "risks": {
                "technical": _risk_facts(bundle.technical.risks),
                "fundamental": _risk_facts(bundle.fundamental.risks),
                "institutional": _risk_facts(bundle.institutional.risks),
                "news": _risk_facts(bundle.news.risks),
                "geopolitical": _risk_facts(bundle.geopolitical.risks),
                "regime": _risk_facts(bundle.regime.risks),
            },
            "data_status": {
                "technical": bundle.technical.status.value,
                "fundamental": bundle.fundamental.status.value,
                "institutional": bundle.institutional.status.value,
                "news": bundle.news.status.value,
                "geopolitical": bundle.geopolitical.status.value,
                "regime": bundle.regime.status.value,
            },
        }
    raise ValueError(f"Unsupported specialist role: {role.value}")


def _analysis_facts(analysis) -> dict:
    return {
        "status": analysis.status.value,
        "score": analysis.score,
        "confidence": analysis.confidence.value,
        "bias": analysis.bias.value,
        "evidence": _evidence_facts(analysis.evidence),
        "risks": _risk_facts(analysis.risks),
    }


def _evidence_facts(evidence: tuple[EvidenceRecord, ...]) -> list[dict]:
    return [item.model_dump(mode="json") for item in evidence]


def _risk_facts(risks: tuple[RiskRecord, ...]) -> list[dict]:
    return [item.model_dump(mode="json") for item in risks]
