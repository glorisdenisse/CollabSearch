"""ARPP: generate three expert roles for the clarified topic."""

from __future__ import annotations

import ast
import logging
import re

from collabsearch import prompts
from collabsearch.llm.base import LLMClient
from collabsearch.pipeline.models import RoleMap

logger = logging.getLogger(__name__)

FALLBACK_ROLES = ["General Knowledge", "Subject Matter Expert", "Technical Specialist", "End User Analyst"]

_LIST_PATTERN = re.compile(r"\[.*?\]", re.DOTALL)


def parse_roles(response_text: str) -> list[str] | None:
    """Parse '["topic", "role1", "role2", "role3"]' safely (ast.literal_eval, not eval).

    Also accepts a list surrounded by extra text. Returns None if no valid list is found.
    """
    match = _LIST_PATTERN.search(response_text or "")
    if not match:
        return None
    try:
        value = ast.literal_eval(match.group(0))
    except (ValueError, SyntaxError):
        return None
    if isinstance(value, list) and len(value) >= 4 and all(isinstance(v, str) and v.strip() for v in value[:4]):
        return [v.strip() for v in value]
    return None


def get_roles(llm: LLMClient, topic: str, max_attempts: int = 3) -> RoleMap:
    """Ask for roles, retrying on unparsable output; use FALLBACK_ROLES if all attempts fail."""
    prompt = prompts.roles_prompt(topic)
    for attempt in range(1, max_attempts + 1):
        try:
            parsed = parse_roles(llm.ask(prompt))
        except Exception as exc:
            logger.warning("Role generation attempt %d failed: %s", attempt, exc)
            continue
        if parsed:
            return RoleMap(topic=parsed[0], local=parsed[1], expert=parsed[2], user_analysis=parsed[3])
        logger.warning("Role generation attempt %d returned an invalid list", attempt)
    logger.warning("Using fallback roles")
    t, local, expert, user = FALLBACK_ROLES
    return RoleMap(topic=t, local=local, expert=expert, user_analysis=user)
