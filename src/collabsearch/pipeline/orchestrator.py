"""Run the full pipeline: rewrite -> route -> roles -> experts -> synthesis -> log."""

from __future__ import annotations

from typing import TYPE_CHECKING

from collabsearch.llm.base import LLMClient
from collabsearch.pipeline.models import PipelineResult

if TYPE_CHECKING:  # avoid a circular import with storage.query_db
    from collabsearch.storage.query_db import QueryDatabase


class CollabSearchPipeline:
    """Owns the LLM and query database; stateless between queries."""

    def __init__(self, llm: LLMClient, query_db: QueryDatabase | None = None) -> None:
        self.llm = llm
        self.query_db = query_db

    def intent_options(self, query: str) -> list[str]:
        """Step 1 of disambiguation (topic/domain)."""
        raise NotImplementedError

    def answer_type_options(self, query: str, selected_topic: str) -> list[str]:
        """Step 2 of disambiguation (answer type)."""
        raise NotImplementedError

    def run(self, original_query: str, selected_topic_intent: str, selected_answer_type: str, query_id: int | None = None) -> PipelineResult:
        """Process one fully clarified query and record the result in the database."""
        raise NotImplementedError
