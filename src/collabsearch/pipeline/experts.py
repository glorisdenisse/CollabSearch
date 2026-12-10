"""The three role-played expert analyses and the answer-type format instructions."""

from __future__ import annotations

from collabsearch.llm.base import LLMClient
from collabsearch.pipeline.models import RoleMap

ANSWER_TYPE_INSTRUCTIONS: dict[str, str] = {}  # TODO: Informative, Practical Tips, Basic Overview, ...


def get_answer_type_instructions(answer_type_main: str) -> str:
    """Formatting bullet list for an answer type (defaults to Informative)."""
    raise NotImplementedError


def local_analysis(llm: LLMClient, query: str, roles: RoleMap, answer_type: str) -> str:
    raise NotImplementedError


def expert_analysis(llm: LLMClient, query: str, roles: RoleMap, answer_type: str) -> str:
    raise NotImplementedError


def user_analysis(llm: LLMClient, query: str, roles: RoleMap, answer_type: str) -> str:
    raise NotImplementedError
