"""Source URL formatting and extraction."""

from __future__ import annotations


def format_response_with_sources(response: str, source_urls: list[str]) -> str:
    """Append a numbered markdown list of source links (by domain)."""
    raise NotImplementedError


def extract_source_urls(text: str) -> list[str]:
    """Find unique URLs in text."""
    raise NotImplementedError
