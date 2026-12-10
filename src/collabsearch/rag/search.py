"""Google Custom Search wrapper (GOOGLE_API_KEY / GOOGLE_CSE_ID from the environment)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SearchResult:
    title: str
    snippet: str
    link: str


class WebSearch:
    """Lazily creates langchain_google_community.GoogleSearchAPIWrapper."""

    def __init__(self, num_results: int = 5) -> None:
        self.num_results = num_results

    def search(self, query: str) -> list[SearchResult]:
        raise NotImplementedError
