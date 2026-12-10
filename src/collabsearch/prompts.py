"""All prompt templates, moved from the notebook with their wording unchanged.

Each function returns the finished prompt string for one pipeline stage.
"""

from __future__ import annotations


def intent_options_prompt(original_query: str) -> str:
    """Topic/domain disambiguation (3 options)."""
    raise NotImplementedError


def answer_type_options_prompt(query: str, selected_topic: str) -> str:
    """Answer-type options (3 options)."""
    raise NotImplementedError


def rewrite_prompt(original_query: str, selected_topic: str, answer_type_main: str, answer_type_description: str) -> str:
    """REW dual-intent query rewriting."""
    raise NotImplementedError


def routing_prompt(analysis_target: str) -> str:
    """LLM router: DECISION_MAKING / SOLUTION_FOCUSED / INFORMATIONAL."""
    raise NotImplementedError


def roles_prompt(topic: str) -> str:
    """ARPP recruiting-manager prompt that returns a Python list of roles."""
    raise NotImplementedError


def local_analysis_instruction(role: str, topic: str, query: str, answer_type: str, format_instructions: str) -> str:
    raise NotImplementedError


def expert_analysis_instruction(role: str, topic: str, query: str, answer_type: str, format_instructions: str) -> str:
    raise NotImplementedError


def user_analysis_instruction(role: str, topic: str, query: str, answer_type: str, format_instructions: str) -> str:
    raise NotImplementedError


def stance_prompt(
    query: str,
    topic: str,
    answer_type: str,
    roles: tuple[str, str, str],
    analyses: tuple[str, str, str],
    stance: str,
    stance_description: str,
    format_instructions: str,
) -> str:
    raise NotImplementedError


def final_judgement_prompt(query: str, topic: str, answer_type: str, favor: str, against: str, format_instructions: str) -> str:
    raise NotImplementedError


def summary_synthesis_prompt(
    query: str, topic: str, answer_type: str, roles: tuple[str, str, str], analyses: tuple[str, str, str], format_instructions: str
) -> str:
    raise NotImplementedError


def solution_synthesis_prompt(
    query: str, topic: str, answer_type: str, roles: tuple[str, str, str], analyses: tuple[str, str, str], format_instructions: str
) -> str:
    raise NotImplementedError


RAG_SYSTEM_PROMPT = ""  # TODO: research-analyst system message from simple_rag_with_private_llm


def rag_validation_prompt(recommendation: str, search_results: str) -> str:
    """Prompt that validates/updates an answer against search snippets."""
    raise NotImplementedError


def rag_context_prompt(previous_analysis: str, query: str) -> str:
    """Prompt built from the previous answer, used as the RAG search input."""
    raise NotImplementedError
