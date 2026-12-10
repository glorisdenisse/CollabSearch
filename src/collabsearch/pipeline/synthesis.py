"""Combine expert analyses: stance debate + judgement, solution synthesis, or summary."""

from __future__ import annotations

from collabsearch.llm.base import LLMClient
from collabsearch.pipeline.models import RoleMap

STANCE_DESCRIPTIONS = {
    "positive": "highly beneficial, well-founded, and strongly recommended",
    "negative": "problematic, risky, or not advisable",
}


def stance_analysis(
    llm: LLMClient, query: str, roles: RoleMap, analyses: tuple[str, str, str], stance: str, answer_type: str
) -> str:
    """Argue the positive or negative stance from the three analyses."""
    raise NotImplementedError


def final_judgement(llm: LLMClient, query: str, topic: str, favor: str, against: str, answer_type: str) -> str:
    """Synthesize the two stances into the final answer."""
    raise NotImplementedError


def solution_synthesis(llm: LLMClient, query: str, roles: RoleMap, analyses: tuple[str, str, str], answer_type: str) -> str:
    raise NotImplementedError


def summary_synthesis(llm: LLMClient, query: str, roles: RoleMap, analyses: tuple[str, str, str], answer_type: str) -> str:
    raise NotImplementedError
