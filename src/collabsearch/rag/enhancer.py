"""Validate/update a previous answer with fresh search results."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from collabsearch import prompts
from collabsearch.llm.base import LLMClient
from collabsearch.rag.search import WebSearch
from collabsearch.rag.sources import format_response_with_sources

logger = logging.getLogger(__name__)

NO_RESULTS_MESSAGE = (
    "Based on current information, the original expert recommendation remains valid.\n\n---\n\n"
    "📚 **Note:** Web search was performed but no relevant results were found."
)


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
        """Search, ask the LLM to validate the previous answer, and attach sources.

        The search uses the rewritten query. (The notebook sent its whole
        1000-character context prompt to Google as the search string.)
        """
        start = time.time()
        query = working_query or original_query
        logger.info("RAG: searching for %r", query[:100])

        results = self.search.search(query)
        urls = [r.link for r in results if r.link]
        snippets = "\n".join(f"{r.title}: {r.snippet}" for r in results if r.title and r.snippet)

        if not snippets.strip():
            logger.info("RAG: no usable search results")
            return RAGResult(NO_RESULTS_MESSAGE, [], round(time.time() - start, 2))

        recommendation = prompts.rag_context_prompt(previous_analysis[: self.max_previous_analysis_chars], query)
        enhanced = self.llm.complete([
            {"role": "system", "content": prompts.RAG_SYSTEM_PROMPT},
            {"role": "user", "content": prompts.rag_validation_prompt(recommendation, snippets)},
        ])

        elapsed = round(time.time() - start, 2)
        logger.info("RAG completed in %.2fs with %d sources", elapsed, len(urls))
        return RAGResult(format_response_with_sources(enhanced, urls), urls, elapsed)
