from app.application.knowledge_base import KnowledgeRepository
from app.domain.ai import AIContext
from app.domain.knowledge import KnowledgeCategory


class KnowledgeRetriever:
    def __init__(self, repository: KnowledgeRepository) -> None:
        self._repository = repository

    def enrich(
        self,
        context: AIContext,
        query: str,
        category: KnowledgeCategory | None = None,
        limit: int = 5,
    ) -> AIContext:
        records = self._repository.search(query=query, category=category, limit=limit)
        return context.model_copy(
            update={"retrieved_record_ids": tuple(record.record_id for record in records)}
        )
