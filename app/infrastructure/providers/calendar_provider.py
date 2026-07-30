import hashlib

from app.domain.common import ContractStatus, ProviderResult
from app.domain.provider_snapshots import EconomicEventSnapshot
from app.infrastructure.providers.base import ProviderBase, logger, parse_datetime


class CalendarProvider(ProviderBase):
    async def economic_events(self) -> ProviderResult[tuple[EconomicEventSnapshot, ...]]:
        status, payload, error = self._get_json("economic_calendar")
        if status != ContractStatus.SUCCESS:
            return self._result(status, error=error)
        try:
            rows = payload.get("economicCalendar", payload if isinstance(payload, list) else ())
            events = tuple(
                EconomicEventSnapshot(
                    title=str(row.get("event") or row.get("title")),
                    time=parse_datetime(row.get("time") or row.get("date")),
                    importance=str(row.get("impact", "unknown")).lower(),
                    country=str(row.get("country", "UNKNOWN")),
                    actual=_optional_text(row.get("actual")),
                    forecast=_optional_text(row.get("estimate") or row.get("forecast")),
                    previous=_optional_text(row.get("prev") or row.get("previous")),
                )
                for row in rows
                if row.get("event") or row.get("title")
            )
            return self._result(ContractStatus.SUCCESS, data=events)
        except (TypeError, ValueError) as exc:
            logger.warning("%s parsing failed: %s", self.__class__.__name__, exc)
            return self._result(ContractStatus.INVALID_INPUT, error=str(exc))


def stable_event_id(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def _optional_text(value: object) -> str | None:
    if value in (None, ""):
        return None
    return str(value)
