"""ARPP: generate three expert roles for the clarified topic."""

from __future__ import annotations

from collabsearch.llm.base import LLMClient
from collabsearch.pipeline.models import RoleMap

FALLBACK_ROLES = ["General Knowledge", "Subject Matter Expert", "Technical Specialist", "End User Analyst"]


def parse_roles(response_text: str) -> list[str] | None:
    """Parse '["topic", "role1", "role2", "role3"]' safely (ast.literal_eval, not eval)."""
    raise NotImplementedError


def get_roles(llm: LLMClient, topic: str, max_attempts: int = 3) -> RoleMap:
    """Ask for roles, retrying on unparsable output; use FALLBACK_ROLES if all attempts fail."""
    raise NotImplementedError
