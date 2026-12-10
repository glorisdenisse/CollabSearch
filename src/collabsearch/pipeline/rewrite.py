"""REW: rewrite the query using the chosen topic and answer type."""

from __future__ import annotations

from collabsearch.llm.base import LLMClient


def split_answer_type(answer_type: str) -> tuple[str, str]:
    """'Practical Tips (step-by-step guidance)' -> ('Practical Tips', 'step-by-step guidance')."""
    raise NotImplementedError


def rewrite_query(llm: LLMClient, original_query: str, selected_topic: str, selected_answer_type: str) -> str:
    """Return the rewritten (working) query, with surrounding quotes stripped."""
    raise NotImplementedError
