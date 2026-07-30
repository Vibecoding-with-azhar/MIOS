from pathlib import Path

from app.application.notification_engine import NotificationEngine
from app.infrastructure.config_loader import load_notification_config
from app.infrastructure.discord.webhook_client import DiscordWebhookPublisher
from app.infrastructure.repositories.json_notification_state_repository import (
    JsonNotificationStateRepository,
)


def build_discord_notification_engine(
    config_path: str | Path,
    state_path: str | Path,
) -> NotificationEngine:
    config = load_notification_config(config_path)
    publisher = DiscordWebhookPublisher(config.discord)
    state_repository = JsonNotificationStateRepository(state_path)
    return NotificationEngine(
        publisher=publisher,
        state_repository=state_repository,
        config=config,
    )
