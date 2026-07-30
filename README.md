# Market Intelligence Operating System (MIOS)

Gold Intelligence Platform - Version 1 Asset Pack.

MIOS is a gold-only decision-support system for XAU/USD intelligence. It collects configured
market, macro, news, geopolitical, and institutional data; runs independent intelligence engines;
produces one explainable recommendation; stores every decision report; and can notify Discord
when alert rules are met.

It does not execute trades, manage a portfolio, size positions, support multiple users, or provide
a trading interface.

## Run

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Create local environment variables from `.env.example`. Keep real secrets in `.env`; it is ignored
by git.

Run one intelligence cycle:

```powershell
.\.venv\Scripts\python.exe -m app.main run-once
```

Run one cycle with Discord alerts enabled:

```powershell
.\.venv\Scripts\python.exe -m app.main run-once --notify
```

Start the local dashboard:

```powershell
.\.venv\Scripts\python.exe -m app.main serve --host 127.0.0.1 --port 8765
```

Open:

```text
http://127.0.0.1:8765
```

## Files

- `config/platform.json` configures API providers and polling intervals.
- `config/decision_engine.json` configures scoring weights and action thresholds.
- `config/notifications.discord.json` configures Discord embeds and alert throttling.
- `config/database.json` documents the development JSON adapters and production storage target.
- `data/decision_journal.json` stores historical decision reports when generated.
- `contracts/schemas/` contains exported JSON Schemas for the typed contracts.
- `app/ai/` contains the independent AI subsystem boundaries.
- `app/features/` contains feature engineering between ingestion and intelligence engines.
- `app/backtesting/` contains replay, evaluation, metrics, and statistics boundaries.
- `app/infrastructure/providers/` contains source-specific provider adapters.
- `app/infrastructure/repositories/provider_repositories.py` adds cache-aware provider repositories.
- `app/scheduler/` contains continuous-runner support and polling cadence utilities.

Current data flow:

```text
Scheduler
  -> Provider
  -> Repository
  -> Cache fallback
  -> Feature Engineering
  -> Intelligence Engines
  -> Market Regime
  -> Decision Engine
  -> Discord + Decision Journal
```

## Planned / Not Yet Wired In

- `app/reports/` exists, but the running pipeline does not call it yet.
- `app/events/` defines event types, but no active scheduler publisher/subscriber loop uses them yet.
- `knowledge/` folders are placeholders; they do not contain stored research data yet.

Export contract schemas:

```powershell
.\.venv\Scripts\python.exe -m app.contracts.export_schemas
```

## Safety

If live data is missing, stale, or contradictory, the Decision Engine should prefer `Wait`. That is
intentional. Version 1 is optimized for disciplined physical-gold decisions, not frequent alerts.
