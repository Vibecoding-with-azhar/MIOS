# ruff: noqa: E501
import json
import logging
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from app.application.decision_journal import DecisionJournalRepository
from app.backtesting.metrics import hit_rate_from_outcomes
from app.domain.intelligence import DecisionReport, EngineId
from app.paper_trading.repository import JsonPaperTradingRepository, PaperTradingRepository

ENGINE_ROUTES = {
    "/api/engines/technical": EngineId.TECHNICAL,
    "/api/engines/fundamental": EngineId.FUNDAMENTAL,
    "/api/engines/institutional": EngineId.INSTITUTIONAL,
    "/api/engines/news": EngineId.NEWS,
    "/api/engines/geopolitical": EngineId.GEOPOLITICAL,
    "/api/engines/regime": EngineId.MARKET_REGIME,
}

logger = logging.getLogger("mios.dashboard")


def create_dashboard_handler(
    decision_journal: DecisionJournalRepository,
    paper_trading_repository: PaperTradingRepository | None = None,
) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                self._send_html(_dashboard_html())
                return
            if self.path == "/api/latest":
                latest = decision_journal.latest()
                payload = latest.model_dump(mode="json") if latest is not None else None
                self._send_json({"latest": payload})
                return
            if self.path.startswith("/api/history"):
                reports = [
                    report.model_dump(mode="json") for report in decision_journal.list_recent()
                ]
                self._send_json({"reports": reports})
                return
            if self.path == "/api/health":
                self._send_json(_health_payload(decision_journal.latest()))
                return
            if self.path == "/api/provider-status":
                self._send_json(_provider_status_payload(decision_journal.latest()))
                return
            if self.path == "/api/research":
                self._send_json(_research_payload(decision_journal.latest()))
                return
            if self.path == "/api/decision-trace":
                self._send_json(_decision_trace_payload(decision_journal.latest()))
                return
            if self.path == "/api/backtesting":
                self._send_json(_backtesting_payload(decision_journal))
                return
            if self.path == "/api/paper-trading":
                self._send_json(_paper_trading_payload(paper_trading_repository))
                return
            if self.path in ENGINE_ROUTES:
                self._send_json(
                    _engine_payload(decision_journal.latest(), ENGINE_ROUTES[self.path])
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def log_message(self, format: str, *args: object) -> None:
            logger.debug(format, *args)

        def _send_html(self, html: str) -> None:
            encoded = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _send_json(self, payload: object) -> None:
            encoded = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return DashboardHandler


def serve_dashboard(
    decision_journal: DecisionJournalRepository,
    host: str = "127.0.0.1",
    port: int = 8765,
    paper_trading_repository: PaperTradingRepository | None = None,
) -> None:
    warn_if_insecure_flask_secret()
    handler = create_dashboard_handler(decision_journal, paper_trading_repository)
    server = ThreadingHTTPServer((host, port), handler)
    server.serve_forever()


def write_static_dashboard(path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_dashboard_html(), encoding="utf-8")


def warn_if_insecure_flask_secret() -> None:
    secret = os.getenv("FLASK_SECRET", "").strip()
    if not secret or secret == "change_me":
        logger.warning(
            "FLASK_SECRET is unset or still set to 'change_me'; change it before using the dashboard outside localhost."
        )


def _engine_payload(report: DecisionReport | None, engine: EngineId) -> dict[str, object]:
    if report is None:
        return {"engine": engine.value, "latest": None}
    breakdown = next((item for item in report.engine_breakdown if item.engine == engine), None)
    if breakdown is None:
        return {"engine": engine.value, "latest": None}
    return {
        "engine": engine.value,
        "latest": {
            "status": breakdown.status.value,
            "score": breakdown.score,
            "confidence": breakdown.confidence,
            "evidence": [item.model_dump(mode="json") for item in breakdown.evidence],
            "timestamp": report.timestamp.isoformat(),
        },
    }


def _paper_trading_payload(repository: PaperTradingRepository | None) -> dict[str, object]:
    if repository is None:
        repository = JsonPaperTradingRepository(Path("data") / "paper_trading.json")
    state = repository.load()
    open_pnl = (
        state.open_position.unrealized_pnl(state.last_price)
        if state.open_position is not None and state.last_price is not None
        else None
    )
    closed_pnl = [
        position.realized_pnl
        for position in state.closed_positions
        if position.realized_pnl is not None
    ]
    hit_rate = hit_rate_from_outcomes(tuple(pnl > 0 for pnl in closed_pnl))
    return {
        "open_position": (
            state.open_position.model_dump(mode="json") if state.open_position else None
        ),
        "closed_positions": [
            position.model_dump(mode="json") for position in state.closed_positions
        ],
        "open_unrealized_pnl": str(open_pnl) if open_pnl is not None else None,
        "closed_realized_pnl": str(sum(closed_pnl)) if closed_pnl else "0",
        "hit_rate": str(hit_rate),
        "last_price": str(state.last_price) if state.last_price is not None else None,
        "last_updated_at": (
            state.last_updated_at.isoformat() if state.last_updated_at is not None else None
        ),
    }


def _health_payload(report: DecisionReport | None) -> dict[str, object]:
    if report is None:
        return {"status": "NO_DECISION", "service": "MIOS Dashboard", "engines": []}
    engines = [
        {
            "engine": item.engine.value,
            "status": item.status.value,
            "score": item.score,
            "confidence": item.confidence,
            "runtime_ms": item.runtime_ms,
        }
        for item in report.engine_breakdown
    ]
    healthy = all(item["status"] == "SUCCESS" for item in engines)
    research = report.research_desk_report
    ai_usage = [
        analyst.usage
        for analyst in (research.analyst_reports if research is not None else ())
        if analyst.usage is not None
    ]
    return {
        "status": "HEALTHY" if healthy else "DEGRADED",
        "service": "MIOS Dashboard",
        "timestamp": report.timestamp.isoformat(),
        "engines": engines,
        "ai": {
            "requests": len(ai_usage),
            "runtime_ms": sum(item.runtime_ms for item in ai_usage),
            "prompt_tokens": sum(item.prompt_tokens for item in ai_usage),
            "completion_tokens": sum(item.completion_tokens for item in ai_usage),
        },
    }


def _provider_status_payload(report: DecisionReport | None) -> dict[str, object]:
    if report is None:
        return {"providers": []}
    return {
        "providers": [
            {"provider": name, "status": status.value}
            for name, status in sorted(report.provider_statuses.items())
        ],
        "timestamp": report.timestamp.isoformat(),
    }


def _research_payload(report: DecisionReport | None) -> dict[str, object]:
    if report is None or report.research_desk_report is None:
        return {"research": None}
    return {"research": report.research_desk_report.model_dump(mode="json")}


def _decision_trace_payload(report: DecisionReport | None) -> dict[str, object]:
    if report is None or report.decision_trace is None:
        return {"trace": None}
    return {"trace": report.decision_trace.model_dump(mode="json")}


def _backtesting_payload(journal: DecisionJournalRepository) -> dict[str, object]:
    reports = journal.list_recent(limit=500)
    actions = sum(
        1
        for report in reports
        if report.recommendation.value not in {"Wait", "Hold"}
    )
    return {
        "available": False,
        "reason": "No persisted backtest run is available in the decision journal.",
        "historical_decision_count": len(reports),
        "action_decision_count": actions,
    }


def _dashboard_html() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MIOS Gold Intelligence Dashboard</title>
  <style>
    :root { color-scheme: dark; --bg:#0d1014; --surface:#151b22; --surface2:#10161c; --line:#2b343e; --text:#edf2f5; --muted:#9da8b4; --gold:#d5ad4c; --green:#40ba78; --red:#e76c62; --amber:#d7a532; }
    * { box-sizing:border-box; } body { margin:0; background:var(--bg); color:var(--text); font:14px/1.45 Inter,Segoe UI,Arial,sans-serif; }
    header { height:58px; display:flex; align-items:center; justify-content:space-between; padding:0 20px; border-bottom:1px solid var(--line); background:#11171d; }
    .brand { display:flex; gap:12px; align-items:baseline; } .brand strong { color:var(--gold); letter-spacing:0; font-size:17px; } .brand span,.muted { color:var(--muted); }
    .shell { display:grid; grid-template-columns:218px minmax(0,1fr); min-height:calc(100vh - 58px); }
    nav { border-right:1px solid var(--line); padding:12px 8px; background:#10151b; display:flex; flex-direction:column; gap:3px; }
    nav button { border:0; border-left:3px solid transparent; background:transparent; color:var(--muted); text-align:left; padding:9px 12px; cursor:pointer; font:inherit; }
    nav button:hover,nav button.active { color:var(--text); background:#1a222b; border-left-color:var(--gold); }
    main { padding:18px; max-width:1600px; width:100%; margin:0 auto; } .view { display:none; } .view.active { display:block; }
    .view-title { display:flex; justify-content:space-between; align-items:end; border-bottom:1px solid var(--line); padding-bottom:12px; margin-bottom:16px; } h1 { margin:0; font-size:20px; } h2 { margin:0; font-size:14px; } p { color:var(--muted); margin:6px 0 0; }
    .grid { display:grid; gap:12px; } .kpis { grid-template-columns:repeat(4,minmax(0,1fr)); } .two { grid-template-columns:repeat(2,minmax(0,1fr)); } .three { grid-template-columns:repeat(3,minmax(0,1fr)); }
    .panel { background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:14px; min-width:0; } .panel h2 { margin-bottom:10px; }
    .label { color:var(--muted); text-transform:uppercase; font-size:11px; } .metric { font-size:24px; font-weight:700; margin-top:5px; letter-spacing:0; } .gold { color:var(--gold); } .good { color:var(--green); } .bad { color:var(--red); } .warn { color:var(--amber); }
    .stack { display:grid; gap:10px; } .row { display:flex; justify-content:space-between; gap:12px; align-items:start; border-top:1px solid var(--line); padding-top:9px; } .row:first-child { border-top:0; padding-top:0; }
    .evidence { margin:0; padding:0; list-style:none; } .evidence li { border-top:1px solid var(--line); padding:9px 0; } .evidence li:first-child { border-top:0; padding-top:0; } .evidence b { display:block; font-size:12px; color:var(--gold); margin-bottom:3px; }
    .engine-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; } .engine-score { font-size:28px; font-weight:700; margin:6px 0; } .bar { height:7px; background:#28313a; margin-top:9px; overflow:hidden; } .bar i { display:block; height:100%; background:var(--gold); }
    .timeline { display:grid; grid-template-columns:repeat(20,minmax(6px,1fr)); gap:4px; height:120px; align-items:end; } .timeline i { display:block; background:var(--gold); min-height:4px; }
    .tag { border:1px solid var(--line); padding:2px 6px; color:var(--muted); font-size:11px; white-space:nowrap; } .empty { color:var(--muted); padding:28px 0; }
    .wide { grid-column:1/-1; } @media(max-width:900px){ .shell{grid-template-columns:1fr;} nav{border-right:0;border-bottom:1px solid var(--line); flex-direction:row; overflow:auto;} nav button{white-space:nowrap;} main{padding:12px}.kpis,.two,.three,.engine-grid{grid-template-columns:1fr 1fr;} }
    @media(max-width:620px){ .kpis,.two,.three,.engine-grid{grid-template-columns:1fr;} header{padding:0 12px}.brand span{display:none;} }
  </style>
</head>
<body>
  <header><div class="brand"><strong>MIOS</strong><span>Gold Intelligence Platform</span></div><div id="timestamp" class="label">Awaiting decision journal</div></header>
  <div class="shell">
    <nav id="nav">
      <button class="active" data-view="overview">Overview</button><button data-view="technical">Technical</button><button data-view="macro">Macro</button><button data-view="institutional">Institutional</button><button data-view="news">News</button><button data-view="geopolitical">Geopolitical</button><button data-view="decision">Decision</button><button data-view="paper">Paper Trading</button><button data-view="backtesting">Backtesting</button><button data-view="history">Historical Decisions</button><button data-view="health">System Health</button><button data-view="providers">Provider Status</button><button data-view="research">Research</button>
    </nav>
    <main>
      <section id="overview" class="view active"><div class="view-title"><div><h1>Market Overview</h1><p>Evidence-led physical gold decision support.</p></div><span id="overall-status" class="tag">NO DATA</span></div><div id="overview-content"></div></section>
      <section id="technical" class="view"><div class="view-title"><div><h1>Technical Intelligence</h1><p>Structure, levels, volatility, and multi-timeframe confirmation.</p></div></div><div id="technical-content"></div></section>
      <section id="macro" class="view"><div class="view-title"><div><h1>Macro Intelligence</h1><p>Dollar, policy, yields, releases, and macro breadth.</p></div></div><div id="fundamental-content"></div></section>
      <section id="institutional" class="view"><div class="view-title"><div><h1>Institutional Positioning</h1><p>COT positioning and GLD flow evidence.</p></div></div><div id="institutional-content"></div></section>
      <section id="news" class="view"><div class="view-title"><div><h1>News Intelligence</h1><p>Deduplicated narratives, relevance, and specialist assessment.</p></div></div><div id="news-content"></div></section>
      <section id="geopolitical" class="view"><div class="view-title"><div><h1>Geopolitical Intelligence</h1><p>Conflict, sanctions, regional risk, and safe-haven demand.</p></div></div><div id="geopolitical-content"></div></section>
      <section id="decision" class="view"><div class="view-title"><div><h1>Decision Report</h1><p>Confidence attribution, contradictions, and required confirmations.</p></div></div><div id="decision-content"></div></section>
      <section id="paper" class="view"><div class="view-title"><div><h1>Paper Trading</h1><p>Hypothetical physical-gold validation only.</p></div></div><div id="paper-content"></div></section>
      <section id="backtesting" class="view"><div class="view-title"><div><h1>Backtesting</h1><p>Persisted research results are shown when available.</p></div></div><div id="backtesting-content"></div></section>
      <section id="history" class="view"><div class="view-title"><div><h1>Historical Decisions</h1><p>Recommendation and confidence evolution from the decision journal.</p></div></div><div id="history-content"></div></section>
      <section id="health" class="view"><div class="view-title"><div><h1>System Health</h1><p>Engine status and current operating state.</p></div></div><div id="health-content"></div></section>
      <section id="providers" class="view"><div class="view-title"><div><h1>Provider Status</h1><p>Latest provider outcomes preserved with the decision.</p></div></div><div id="providers-content"></div></section>
      <section id="research" class="view"><div class="view-title"><div><h1>Research Desk</h1><p>Specialist reports and investment committee minutes.</p></div></div><div id="research-content"></div></section>
    </main>
  </div>
  <script>
    const engineNames={technical:'Technical',fundamental:'Macro',institutional:'Institutional',news:'News',geopolitical:'Geopolitical',regime:'Market Regime'};
    const state={latest:null,engines:{},paper:null,history:[],health:null,providers:null,research:null,trace:null,backtesting:null};
    const escape=value=>String(value??'').replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[ch]));
    const evidence=items=>(items&&items.length?`<ul class="evidence">${items.map(i=>`<li><b>${escape(i.category||i.source||'Evidence')}</b>${escape(i.description||i.claim||i.risk||i.rationale||'')}</li>`).join('')}</ul>`:'<div class="empty">No evidence recorded.</div>');
    const panel=(title,body,klass='')=>`<article class="panel ${klass}"><h2>${escape(title)}</h2>${body}</article>`;
    async function json(url){const response=await fetch(url);if(!response.ok)throw new Error(url);return response.json();}
    async function load(){try{const [latest,history,health,providers,research,trace,paper,backtesting]=await Promise.all([json('/api/latest'),json('/api/history'),json('/api/health'),json('/api/provider-status'),json('/api/research'),json('/api/decision-trace'),json('/api/paper-trading'),json('/api/backtesting')]);state.latest=latest.latest;state.history=history.reports||[];state.health=health;state.providers=providers;state.research=research.research;state.trace=trace.trace;state.paper=paper;state.backtesting=backtesting;await Promise.all(Object.keys(engineNames).map(async id=>{state.engines[id]=(await json(`/api/engines/${id}`)).latest;}));render();}catch(error){document.getElementById('overall-status').textContent='OFFLINE';}}
    function render(){const d=state.latest;document.getElementById('timestamp').textContent=d?new Date(d.timestamp).toLocaleString():'Awaiting decision journal';document.getElementById('overall-status').textContent=state.health?.status||'NO DATA';renderOverview(d);Object.keys(engineNames).forEach(id=>renderEngine(id));renderDecision(d);renderPaper();renderBacktesting();renderHistory();renderHealth();renderProviders();renderResearch();}
    function renderOverview(d){if(!d){document.getElementById('overview-content').innerHTML='<div class="empty">Run an intelligence cycle to populate the terminal.</div>';return;}const cards=[['Recommendation',d.recommendation,'gold'],['Investment Score',`${d.investment_score}/100`,''],['Confidence',`${d.confidence}%`,''],['Regime',d.market_regime,'']];const engines=Object.entries(engineNames).map(([id,name])=>engineCard(name,state.engines[id])).join('');document.getElementById('overview-content').innerHTML=`<div class="grid kpis">${cards.map(c=>panel(`<span class="label">${c[0]}</span>`,`<div class="metric ${c[2]}">${escape(c[1])}</div>`)).join('')}</div><div class="grid two" style="margin-top:12px">${panel('Decision Summary',`<p>${escape(d.explanation)}</p>`)}${panel('Risk Summary',evidence(d.risk_summary))}</div><div style="margin-top:16px"><div class="label">Engine Panels</div><div class="engine-grid" style="margin-top:8px">${engines}</div></div>`;}
    function engineCard(name,data){if(!data)return panel(name,'<div class="empty">No data</div>');return panel(name,`<div class="label">${escape(data.status)}</div><div class="engine-score">${escape(data.score)}/100</div><div class="label">Confidence ${escape(data.confidence)}%</div><div class="bar"><i style="width:${Math.max(0,Math.min(100,data.score))}%"></i></div>`);}
    function renderEngine(id){const data=state.engines[id];const target=document.getElementById(`${id}-content`);if(!data){target.innerHTML='<div class="empty">No engine report in the journal.</div>';return;}target.innerHTML=`<div class="grid three">${panel('Score',`<div class="metric">${data.score}/100</div>`)}${panel('Confidence',`<div class="metric">${data.confidence}%</div>`)}${panel('Status',`<div class="metric ${data.status==='SUCCESS'?'good':'warn'}">${escape(data.status)}</div>`)}</div><div class="grid two" style="margin-top:12px">${panel(`${engineNames[id]} Evidence`,evidence(data.evidence),'wide')}</div>`;}
    function renderDecision(d){if(!d){document.getElementById('decision-content').innerHTML='<div class="empty">No decision report.</div>';return;}const t=state.trace;const summary=panel('Recommendation',`<div class="metric gold">${escape(d.recommendation)}</div><p>${escape(d.explanation)}</p>`)+panel('Expected Move',`<div class="metric">${escape(d.expected_move?.direction||'SIDEWAYS')}</div><p>${escape(d.expected_move?.summary||'')}</p><p>${escape(d.expected_holding_period)}</p>`);let traceHtml='';if(t){const confirmations=(t.required_confirmations||[]).map(item=>({category:'Confirmation',description:item}));const metrics=panel('Evidence Prior',`<div class="metric">${t.base_confidence}%</div>`)+panel('Posterior Confidence',`<div class="metric">${t.posterior_confidence}%</div>`)+panel('Committee Adjustment',`<div class="metric">${t.committee_adjustment>0?'+':''}${t.committee_adjustment}</div>`);const challenges=panel('Why Not Buy',`<p>${escape(t.why_not_buy)}</p>`)+panel('Why Not Sell',`<p>${escape(t.why_not_sell)}</p>`)+panel('Confidence Attribution',evidence(t.confidence_attribution))+panel('Required Confirmations',evidence(confirmations));traceHtml=`<div class="grid three" style="margin-top:12px">${metrics}</div><div class="grid two" style="margin-top:12px">${challenges}</div>`;}document.getElementById('decision-content').innerHTML=`<div class="grid two">${summary}</div>${traceHtml}`;}
    function renderPaper(){const p=state.paper||{};const open=p.open_position;const closed=(p.closed_positions||[]).map(x=>({category:x.entry_recommendation,description:`${x.entry_price} to ${x.exit_price||'open'} | P&L ${x.realized_pnl??'--'}`}));const cards=panel('Open Position',`<div class="metric">${open?escape(open.entry_recommendation):'None'}</div><p>${open?`Entry ${escape(open.entry_price)}`:'No active hypothetical position.'}</p>`)+panel('Open P&L',`<div class="metric ${String(p.open_unrealized_pnl||'').startsWith('-')?'bad':'good'}">${escape(p.open_unrealized_pnl??'--')}</div>`)+panel('Hit Rate',`<div class="metric">${escape(p.hit_rate??'0')}%</div><p>Closed P&L ${escape(p.closed_realized_pnl??'0')}</p>`);document.getElementById('paper-content').innerHTML=`<div class="grid three">${cards}</div><div class="grid two" style="margin-top:12px">${panel('Closed Positions',evidence(closed))}</div>`;}
    function renderBacktesting(){const b=state.backtesting||{};document.getElementById('backtesting-content').innerHTML=`<div class="grid three">${panel('Persisted Backtest',`<div class="metric ${b.available?'good':'warn'}">${b.available?'Available':'Not Run'}</div><p>${escape(b.reason||'')}</p>`)}${panel('Journal Decisions',`<div class="metric">${escape(b.historical_decision_count||0)}</div>`)}${panel('Action Decisions',`<div class="metric">${escape(b.action_decision_count||0)}</div>`)}</div>`;}
    function renderHistory(){const reports=state.history||[];const bars=reports.slice(0,20).reverse().map(r=>`<i title="${escape(r.recommendation)} ${escape(r.confidence)}%" style="height:${Math.max(4,r.confidence)}%"></i>`).join('');const entries=reports.slice(0,12).map(r=>({category:`${r.recommendation} | ${r.confidence}%`,description:`${new Date(r.timestamp).toLocaleString()} | Score ${r.investment_score}/100`}));document.getElementById('history-content').innerHTML=`<div class="grid two">${panel('Confidence Evolution',`<div class="timeline">${bars||'<span class="empty">No decisions</span>'}</div>`)}${panel('Recent Recommendations',evidence(entries))}</div>`;}
    function renderHealth(){const h=state.health||{};const engineRows=(h.engines||[]).map(x=>({category:`${x.engine} | ${x.status}`,description:`Score ${x.score}/100 | confidence ${x.confidence}%`}));const cards=panel('Service',`<div class="metric ${h.status==='HEALTHY'?'good':'warn'}">${escape(h.status||'UNKNOWN')}</div>`)+panel('Engine Count',`<div class="metric">${(h.engines||[]).length}</div>`)+panel('Last Decision',`<p>${escape(h.timestamp||'--')}</p>`);document.getElementById('health-content').innerHTML=`<div class="grid three">${cards}</div><div style="margin-top:12px">${panel('Engine Runtime State',evidence(engineRows))}</div>`;}
    function renderProviders(){const p=state.providers||{};document.getElementById('providers-content').innerHTML=panel('Latest Provider Outcomes',evidence((p.providers||[]).map(x=>({category:x.provider,description:x.status})))||'<div class="empty">Provider status is recorded after the next cycle.</div>');}
    function renderResearch(){const r=state.research;if(!r){document.getElementById('research-content').innerHTML='<div class="empty">AI research has not been journaled yet.</div>';return;}const c=r.committee_report;const analysts=(r.analyst_reports||[]).map(a=>panel(a.role,`<div class="row"><span class="tag">${escape(a.provider)}</span><span class="tag">${escape(a.confidence)}%</span></div><p>${escape(a.summary)}</p>${evidence(a.structured_evidence)}`)).join('');document.getElementById('research-content').innerHTML=`<div class="grid two">${panel('Investment Committee Minutes',`<div class="metric gold">${escape(c.final_recommendation)}</div><p>${escape(c.summary)}</p>${evidence((c.disagreements||[]).map(x=>({category:'Disagreement',description:x})))}`)}${panel('Committee Challenges',evidence([...(c.missing_evidence||[]).map(x=>({category:'Missing Evidence',description:x})),...(c.conflicting_evidence||[]).map(x=>({category:'Conflict',description:x}))]))}</div><div class="engine-grid" style="margin-top:12px">${analysts}</div>`;}
    document.getElementById('nav').addEventListener('click',event=>{const button=event.target.closest('button[data-view]');if(!button)return;document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('active',x===button));document.querySelectorAll('.view').forEach(x=>x.classList.toggle('active',x.id===button.dataset.view));});
    load(); setInterval(load,30000);
  </script>
</body>
</html>"""
