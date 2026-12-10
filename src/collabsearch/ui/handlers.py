"""Event handlers for the CollabSearch UI.

The three copied Option 1/2/3 handlers from the notebook become one
``select_option(index, ...)`` bound with functools.partial.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from collabsearch.pipeline.orchestrator import CollabSearchPipeline
from collabsearch.rag.enhancer import RAGEnhancer
from collabsearch.storage.query_db import QueryDatabase

History = list[dict[str, str]]


class CollabSearchHandlers:
    def __init__(self, pipeline: CollabSearchPipeline, query_db: QueryDatabase, rag: RAGEnhancer | None) -> None:
        self.pipeline = pipeline
        self.query_db = query_db
        self.rag = rag

    def submit_query(self, message: str, history: History, state: dict[str, Any]) -> Iterator[tuple]:
        """New query: log it, generate topic options, show option buttons."""
        raise NotImplementedError

    def select_option(self, index: int, history: History, state: dict[str, Any]) -> Iterator[tuple]:
        """Option 1-3: pick a topic (then show answer types) or an answer type (then run the pipeline)."""
        raise NotImplementedError

    def other_option(self, history: History, state: dict[str, Any]) -> tuple:
        """Option 4: ask for a custom topic or answer type."""
        raise NotImplementedError

    def submit_custom(self, custom_input: str, history: History, state: dict[str, Any]) -> Iterator[tuple]:
        raise NotImplementedError

    def cancel_custom(self, history: History, state: dict[str, Any]) -> tuple:
        raise NotImplementedError

    def fact_check(self, history: History, state: dict[str, Any]) -> Iterator[tuple]:
        """RAG enhancement of the last answer."""
        raise NotImplementedError

    def show_stats(self) -> tuple:
        raise NotImplementedError
