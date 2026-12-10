"""REW: rewrite the query using the chosen topic and answer type."""

from __future__ import annotations

from collabsearch import prompts
from collabsearch.llm.base import LLMClient


def split_answer_type(answer_type: str) -> tuple[str, str]:
    """'Practical Tips (step-by-step guidance)' -> ('Practical Tips', 'step-by-step guidance')."""
    main, _, rest = answer_type.partition("(")
    return main.strip(), rest.rstrip().rstrip(")").strip()


def rewrite_query(llm: LLMClient, original_query: str, selected_topic: str, selected_answer_type: str) -> str:
    """Return the rewritten (working) query, with surrounding quotes stripped."""
    main, description = split_answer_type(selected_answer_type)
    working = llm.ask(prompts.rewrite_prompt(original_query, selected_topic, main, description)).strip()
    if len(working) >= 2 and working[0] == working[-1] == '"':
        working = working[1:-1].strip()
    return working or original_query
