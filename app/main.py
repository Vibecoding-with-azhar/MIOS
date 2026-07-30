import argparse
import logging
from logging.handlers import RotatingFileHandler
import os
import signal
from pathlib import Path

from app.ai.agents.llm_client import LLMJsonClient
from app.ai.agents.news_analyst import GroqNewsAnalystAgent
from app.ai.research_desk import AIResearchDesk
from app.ai.validator import AIJsonValidator
from app.application.engines.geopolitical_engine import GeopoliticalIntelligenceEngine
from app.application.engines.news_engine import NewsIntelligenceEngine
from app.application.notification_engine import NotificationEngine
from app.application.orchestrator import GoldIntelligenceOrchestrator
from app.application.platform_config import PlatformConfig
from app.domain.market_data import DataProviderId
from app.infrastructure.config_loader import (
    load_ai_research_config,
    load_decision_engine_config,
    load_notification_config,
    load_platform_config,
)
from app.infrastructure.discord.webhook_client import DiscordWebhookPublisher
from app.infrastructure.http.urllib_http_client import UrlLibHttpClient
from app.infrastructure.providers.factory import build_provider_runtime
from app.infrastructure.repositories.json_decision_journal_repository import (
    JsonDecisionJournalRepository,
)
from app.infrastructure.repositories.json_notification_state_repository import (
    JsonNotificationStateRepository,
)
from app.ingestion.factory import IngestionClients
from app.paper_trading.engine import PaperTradingEngine
from app.paper_trading.repository import JsonPaperTradingRepository
from app.presentation.dashboard import (
    serve_dashboard,
    warn_if_insecure_flask_secret,
    write_static_dashboard,
)
from app.scheduler.continuous_runner import ContinuousRunner

DEFAULT_CONFIG_DIR = Path("config")
DEFAULT_DATA_DIR = Path("data")
LOG_FILE = Path("logs") / "mios.log"


def main() -> None:
    parser = argparse.ArgumentParser(description="MIOS Gold Intelligence Platform")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_once = subparsers.add_parser("run-once", help="Run one intelligence cycle")
    run_once.add_argument("--notify", action="store_true", help="Send Discord alerts if warranted")
    run_once.add_argument("--env", default=".env", help="Optional environment file path")

    run_forever = subparsers.add_parser("run-forever", help="Continuously monitor gold markets")
    run_forever.add_argument(
        "--notify", action="store_true", help="Send Discord alerts if warranted"
    )
    run_forever.add_argument("--env", default=".env", help="Optional environment file path")
    run_forever.add_argument(
        "--interval-seconds",
        type=int,
        default=None,
        help="Override config polling.run_forever_interval_seconds",
    )

    serve = subparsers.add_parser("serve", help="Serve the local dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--env", default=".env", help="Optional environment file path")

    export_dashboard = subparsers.add_parser(
        "export-dashboard", help="Write standalone HTML dashboard"
    )
    export_dashboard.add_argument("--output", default="data/dashboard.html")

    args = parser.parse_args()

    if args.command == "run-once":
        _configure_logging()
        _load_env_file(Path(args.env))
        orchestrator = _build_orchestrator(enable_notifications=args.notify)
        result = orchestrator.run_once(send_notifications=args.notify)
        print(result.decision.model_dump_json(indent=2))
        return

    if args.command == "run-forever":
        _configure_logging()
        _load_env_file(Path(args.env))
        platform_config = load_platform_config(DEFAULT_CONFIG_DIR / "platform.json")
        interval_seconds = (
            args.interval_seconds
            if args.interval_seconds is not None
            else platform_config.polling.run_forever_interval_seconds
        )
        orchestrator = _build_orchestrator(enable_notifications=args.notify)
        runner = ContinuousRunner(
            lambda: orchestrator.run_once(send_notifications=args.notify),
            interval_seconds=interval_seconds,
            logger=logging.getLogger("mios.run_forever"),
        )

        def request_shutdown(_signum: int, _frame: object) -> None:
            logging.getLogger("mios.run_forever").info("Shutdown requested")
            runner.request_stop()

        signal.signal(signal.SIGINT, request_shutdown)
        signal.signal(signal.SIGTERM, request_shutdown)
        logging.getLogger("mios.run_forever").info(
            "Starting MIOS continuous monitoring at %s second intervals",
            interval_seconds,
        )
        runner.run()
        logging.getLogger("mios.run_forever").info("MIOS continuous monitoring stopped")
        return

    if args.command == "serve":
        _configure_logging()
        _load_env_file(Path(args.env))
        journal = JsonDecisionJournalRepository(DEFAULT_DATA_DIR / "decision_journal.json")
        paper_repository = JsonPaperTradingRepository(DEFAULT_DATA_DIR / "paper_trading.json")
        serve_dashboard(
            journal,
            host=args.host,
            port=args.port,
            paper_trading_repository=paper_repository,
        )
        return

    if args.command == "export-dashboard":
        write_static_dashboard(args.output)
        print(Path(args.output).resolve())


def _build_orchestrator(enable_notifications: bool) -> GoldIntelligenceOrchestrator:
    platform_config = load_platform_config(DEFAULT_CONFIG_DIR / "platform.json")
    decision_config = load_decision_engine_config(DEFAULT_CONFIG_DIR / "decision_engine.json")
    provider_runtime = build_provider_runtime(platform_config)
    research_desk = _build_research_desk(platform_config)
    ai_agent = _build_ai_agent(platform_config) if research_desk is None else None
    journal = JsonDecisionJournalRepository(DEFAULT_DATA_DIR / "decision_journal.json")
    paper_trading_engine = PaperTradingEngine(
        JsonPaperTradingRepository(DEFAULT_DATA_DIR / "paper_trading.json")
    )
    notification_engine = None
    if enable_notifications:
        notification_config = load_notification_config(
            DEFAULT_CONFIG_DIR / "notifications.discord.json"
        )
        notification_engine = NotificationEngine(
            publisher=DiscordWebhookPublisher(notification_config.discord),
            state_repository=JsonNotificationStateRepository(
                DEFAULT_DATA_DIR / "notification_state.json"
            ),
            config=notification_config,
        )
    return GoldIntelligenceOrchestrator(
        ingestion_clients=IngestionClients(),
        decision_config=decision_config,
        decision_journal=journal,
        notification_engine=notification_engine,
        market_data_collector=provider_runtime.collector,
        news_engine=NewsIntelligenceEngine(
            ai_agent=ai_agent,
            ai_reasoning_enabled=platform_config.ai_reasoning_enabled,
        ),
        geopolitical_engine=GeopoliticalIntelligenceEngine(
            ai_agent=ai_agent,
            ai_reasoning_enabled=platform_config.ai_reasoning_enabled,
        ),
        paper_trading_engine=paper_trading_engine,
        research_desk=research_desk,
    )


def _build_ai_agent(platform_config: PlatformConfig) -> GroqNewsAnalystAgent | None:
    if not platform_config.ai_reasoning_enabled:
        return None
    return GroqNewsAnalystAgent(
        http_client=UrlLibHttpClient(),
        groq_config=platform_config.providers[DataProviderId.GROQ],
        gemini_config=platform_config.providers[DataProviderId.GEMINI],
        reasoning_config=platform_config.ai_reasoning,
        validator=AIJsonValidator(),
    )


def _build_research_desk(platform_config: PlatformConfig) -> AIResearchDesk | None:
    research_config = load_ai_research_config(DEFAULT_CONFIG_DIR / "ai_research.json")
    if not platform_config.ai_reasoning_enabled or not research_config.enabled:
        return None
    return AIResearchDesk(
        config=research_config,
        client=LLMJsonClient(
            http_client=UrlLibHttpClient(),
            groq_config=platform_config.providers[DataProviderId.GROQ],
            gemini_config=platform_config.providers[DataProviderId.GEMINI],
            reasoning_config=platform_config.ai_reasoning,
        ),
        validator=AIJsonValidator(),
    )


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _configure_logging() -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=(
            logging.StreamHandler(),
            RotatingFileHandler(
                LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
            ),
        ),
    )
    logging.getLogger("mios.providers").setLevel(logging.WARNING)
    logging.getLogger("mios.providers").propagate = True


if __name__ == "__main__":
    main()
