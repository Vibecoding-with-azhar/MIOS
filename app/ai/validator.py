import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

TModel = TypeVar("TModel", bound=BaseModel)


class AIJsonValidator:
    def validate(self, raw_json: str, model: type[TModel]) -> tuple[TModel | None, str | None]:
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as error:
            return None, str(error)
        try:
            return model.model_validate(payload), None
        except ValidationError as error:
            return None, str(error)
