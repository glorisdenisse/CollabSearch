"""Markdown for chat bubbles (option lists, prompts for custom input, status and errors)."""

from __future__ import annotations


def intent_options_message(options: list[str]) -> str:
    raise NotImplementedError


def answer_type_options_message(options: list[str]) -> str:
    raise NotImplementedError


def custom_topic_request() -> str:
    raise NotImplementedError


def custom_answer_type_request() -> str:
    raise NotImplementedError


def processing_message(query: str, custom_answer_type: str | None = None) -> str:
    raise NotImplementedError


def rag_unavailable_message(reason: str) -> str:
    """Explain why fact-checking can't run yet (no query, analysis incomplete, ...)."""
    raise NotImplementedError
