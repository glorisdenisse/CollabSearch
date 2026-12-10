"""Google Custom Search wrapper (GOOGLE_API_KEY / GOOGLE_CSE_ID from the environment)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class SearchResult:
    title: str
    snippet: str
    link: str


class SearchNotConfiguredError(RuntimeError):
    """GOOGLE_API_KEY or GOOGLE_CSE_ID is missing."""


class WebSearch:
    """Lazily creates langchain_google_community.GoogleSearchAPIWrapper."""

    def __init__(self, num_results: int = 5) -> None:
        self.num_results = num_results
        self._wrapper = None

    def _get_wrapper(self):
        if self._wrapper is None:
            missing = [k for k in ("GOOGLE_API_KEY", "GOOGLE_CSE_ID") if not os.environ.get(k)]
            if missing:
                raise SearchNotConfiguredError(f"Set {' and '.join(missing)} in .env to use Google fact checking.")
            from langchain_google_community import GoogleSearchAPIWrapper

            self._wrapper = GoogleSearchAPIWrapper()
        return self._wrapper

    def search(self, query: str) -> list[SearchResult]:
        raw = self._get_wrapper().results(query, num_results=self.num_results)
        return [
            SearchResult(title=r.get("title", ""), snippet=r.get("snippet", ""), link=r.get("link", ""))
            for r in raw
            if r.get("link") or r.get("snippet")
        ]
