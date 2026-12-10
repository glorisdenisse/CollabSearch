"""The three role-played expert analyses and the answer-type format instructions."""

from __future__ import annotations

from collabsearch import prompts
from collabsearch.llm.base import LLMClient
from collabsearch.pipeline.models import RoleMap

ANSWER_TYPE_INSTRUCTIONS: dict[str, str] = {
    "Informative": "\n".join([
        "- Provide comprehensive background information and facts",
        "- Include detailed explanations and context",
        "- Cover multiple aspects of the topic",
        "- Use evidence and examples to support points",
        "- Structure information clearly and logically",
    ]),
    "Practical Tips": "\n".join([
        "- Focus on actionable advice and guidance",
        "- Provide step-by-step instructions where applicable",
        "- Include specific recommendations and best practices",
        "- Emphasize what the user can actually do",
        "- Make suggestions concrete and implementable",
    ]),
    "Basic Overview": "\n".join([
        "- Keep explanations simple and accessible",
        "- Focus on key points and essential information",
        "- Avoid technical jargon or complex details",
        "- Provide a clear, easy-to-understand introduction",
        "- Structure information in a beginner-friendly way",
    ]),
    "Expert Analysis": "\n".join([
        "- Provide in-depth professional perspective",
        "- Include technical details and advanced insights",
        "- Reference industry standards and best practices",
        "- Demonstrate specialized knowledge and expertise",
        "- Address complex aspects and nuances",
    ]),
    "Comparison": "\n".join([
        "- Present pros and cons clearly",
        "- Compare different options or approaches",
        "- Provide balanced evaluation of alternatives",
        "- Include recommendations based on comparison",
        "- Help user understand trade-offs",
    ]),
    "Problem-Solving": "\n".join([
        "- Focus on solutions and troubleshooting",
        "- Address specific issues and challenges",
        "- Provide practical problem-solving approaches",
        "- Include preventive measures where applicable",
        "- Emphasize resolution strategies",
    ]),
}


def get_answer_type_instructions(answer_type_main: str) -> str:
    """Formatting bullet list for an answer type (defaults to Informative)."""
    return ANSWER_TYPE_INSTRUCTIONS.get(answer_type_main, ANSWER_TYPE_INSTRUCTIONS["Informative"])


def format_instructions_for(answer_type: str) -> str:
    """Instructions for a full answer-type label such as 'Practical Tips (step-by-step guidance)'."""
    return get_answer_type_instructions(answer_type.split("(")[0].strip())


def local_analysis(llm: LLMClient, query: str, roles: RoleMap, answer_type: str) -> str:
    instruction = prompts.local_analysis_instruction(
        roles.local, roles.topic, query, answer_type, format_instructions_for(answer_type)
    )
    return llm.ask_with_role(roles.local, instruction, query)


def expert_analysis(llm: LLMClient, query: str, roles: RoleMap, answer_type: str) -> str:
    instruction = prompts.expert_analysis_instruction(
        roles.expert, roles.topic, query, answer_type, format_instructions_for(answer_type)
    )
    return llm.ask_with_role(roles.expert, instruction, query)


def user_analysis(llm: LLMClient, query: str, roles: RoleMap, answer_type: str) -> str:
    instruction = prompts.user_analysis_instruction(
        roles.user_analysis, roles.topic, query, answer_type, format_instructions_for(answer_type)
    )
    return llm.ask_with_role(roles.user_analysis, instruction, query)
