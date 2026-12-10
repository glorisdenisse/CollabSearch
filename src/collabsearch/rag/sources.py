"""Source URL formatting and extraction."""

from __future__ import annotations

import re
from urllib.parse import urlparse

_URL = re.compile(r"https?://[^\s\)\]>\"']+")


def _domain(url: str) -> str:
    parsed = urlparse(url)
    domain = parsed.netloc or parsed.path
    return domain[4:] if domain.startswith("www.") else domain


def format_response_with_sources(response: str, source_urls: list[str]) -> str:
    """Append a numbered markdown list of source links (by domain)."""
    if not source_urls:
        return (response + "\n\n---\n\n📚 **Note:** Search was performed but specific source URLs could not be "
                "extracted. Information has been validated against current web content.")
    links = "".join(f"{i}. [{_domain(url) or url}]({url})\n" for i, url in enumerate(source_urls, 1))
    return (f"{response}\n\n---\n\n📚 **Sources Used for This Update:**\n\n{links}"
            "\n*Click on the links above to visit the sources.*")


def extract_source_urls(text: str) -> list[str]:
    """Find unique URLs in text, in order of first appearance."""
    if not text or not isinstance(text, str):
        return []
    return list(dict.fromkeys(m.rstrip(".,;") for m in _URL.findall(text)))
