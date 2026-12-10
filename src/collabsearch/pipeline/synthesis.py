"""Combine expert analyses: stance debate + judgement, solution synthesis, or summary."""

from __future__ import annotations

from collabsearch import prompts
from collabsearch.llm.base import LLMClient
from collabsearch.pipeline.experts import format_instructions_for
from collabsearch.pipeline.models import RoleMap

STANCE_DESCRIPTIONS = {
    "positive": "highly beneficial, well-founded, and strongly recommended",
    "negative": "problematic, risky, or not advisable",
}


def stance_analysis(
    llm: LLMClient, query: str, roles: RoleMap, analyses: tuple[str, str, str], stance: str, answer_type: str
) -> str:
    """Argue the positive or negative stance from the three analyses."""
    prompt = prompts.stance_prompt(
        query=query,
        topic=roles.topic,
        answer_type=answer_type,
        roles=roles.as_tuple(),
        analyses=analyses,
        stance=stance,
        stance_description=STANCE_DESCRIPTIONS.get(stance, stance),
        format_instructions=format_instructions_for(answer_type),
    )
    return llm.ask(prompt)


def final_judgement(llm: LLMClient, query: str, topic: str, favor: str, against: str, answer_type: str) -> str:
    """Synthesize the two stances into the final answer."""
    return llm.ask(prompts.final_judgement_prompt(query, topic, answer_type, favor, against, format_instructions_for(answer_type)))


def solution_synthesis(llm: LLMClient, query: str, roles: RoleMap, analyses: tuple[str, str, str], answer_type: str) -> str:
    return llm.ask(prompts.solution_synthesis_prompt(
        query, roles.topic, answer_type, roles.as_tuple(), analyses, format_instructions_for(answer_type)
    ))


def summary_synthesis(llm: LLMClient, query: str, roles: RoleMap, analyses: tuple[str, str, str], answer_type: str) -> str:
    return llm.ask(prompts.summary_synthesis_prompt(
        query, roles.topic, answer_type, roles.as_tuple(), analyses, format_instructions_for(answer_type)
    ))
