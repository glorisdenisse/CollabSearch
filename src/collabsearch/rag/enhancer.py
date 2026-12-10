"""Validate/update a previous answer with fresh search results."""

from __future__ import annotations

from dataclasses import dataclass, field

from collabsearch.llm.base import LLMClient
from collabsearch.rag.search import WebSearch


@dataclass
class RAGResult:
    response: str
    source_urls: list[str] = field(default_factory=list)
    processing_time_seconds: float = 0.0


class RAGEnhancer:
    def __init__(self, llm: LLMClient, search: WebSearch, max_previous_analysis_chars: int = 1000) -> None:
        self.llm = llm
        self.search = search
        self.max_previous_analysis_chars = max_previous_analysis_chars

    def enhance(self, original_query: str, working_query: str, previous_analysis: str) -> RAGResult:
        """Search, ask the LLM to validate the previous answer, and attach sources."""
        raise NotImplementedError
