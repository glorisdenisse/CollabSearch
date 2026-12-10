"""Dual-intent disambiguation: topic options, answer-type options, and custom input cleanup."""

from __future__ import annotations

from collabsearch.llm.base import LLMClient


def parse_option_lines(response: str, skip_phrases: list[str]) -> list[str]:
    """Split an LLM reply into option lines, dropping instruction echoes and list markers."""
    raise NotImplementedError


def fallback_intent_options(original_query: str) -> list[str]:
    """Hard-coded disambiguations (Java, Python, Tesla) or generic contexts."""
    raise NotImplementedError


def generate_intent_options(llm: LLMClient, original_query: str) -> list[str]:
    """Return exactly 3 topic/domain options for the query."""
    raise NotImplementedError


def fallback_answer_type_options(query: str) -> list[str]:
    """Keyword-based answer-type options when the LLM reply can't be parsed."""
    raise NotImplementedError


def generate_answer_type_options(llm: LLMClient, query: str, selected_topic: str) -> list[str]:
    """Return exactly 3 answer-type options for the query and chosen topic."""
    raise NotImplementedError


def clean_custom_input(user_input: str) -> str:
    """Trim and spell-correct common technical terms in a custom topic/answer type."""
    raise NotImplementedError
