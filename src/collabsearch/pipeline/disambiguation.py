"""Dual-intent disambiguation: topic options, answer-type options, and custom input cleanup."""

from __future__ import annotations

import logging
import re

from collabsearch import prompts
from collabsearch.llm.base import LLMClient

logger = logging.getLogger(__name__)

INTENT_SKIP_PHRASES = [
    "here are", "results", "the query", "could refer", "examples",
    "format", "write only", "respond with", "provide", "interpretations",
    "different meanings", "ambiguous", "critical",
]

ANSWER_TYPE_SKIP_PHRASES = [
    "here are", "results", "the query", "could refer", "examples",
    "format", "write only", "respond with", "provide", "options",
    "different types", "answer type",
]

SPELL_CORRECTIONS = {
    "phyton": "Python", "pyhton": "Python", "pythn": "Python",
    "javas": "Java", "jave": "Java",
    "javascript": "JavaScript", "js": "JavaScript",
    "machien learning": "machine learning",
    "artifical intelligence": "artificial intelligence",
    "blockchian": "blockchain",
    "cyrptocurrency": "cryptocurrency",
    "tutorail": "tutorial", "tutoral": "tutorial",
    "comparision": "comparison", "comparsion": "comparison",
    "recomendation": "recommendation", "recomendations": "recommendations",
}

_NUMBERING = re.compile(r"^[0-9]+[\.\)\-\s]+")
_BULLET = re.compile(r"^[\-\*•]\s+")


def parse_option_lines(response: str, skip_phrases: list[str]) -> list[str]:
    """Split an LLM reply into option lines, dropping instruction echoes and list markers."""
    options: list[str] = []
    for line in (ln.strip() for ln in response.strip().splitlines()):
        if not line or any(p in line.lower() for p in skip_phrases):
            continue
        cleaned = _BULLET.sub("", _NUMBERING.sub("", line)).strip()
        if len(cleaned) > 3:
            options.append(cleaned)
    return options


def fallback_intent_options(original_query: str) -> list[str]:
    """Hard-coded disambiguations (Java, Python, Tesla) or generic contexts."""
    q = original_query.lower()
    if "java" in q:
        return ["Java (programming language)", "Java (Indonesian island)", "Java (coffee culture)"]
    if "python" in q:
        return ["Python (programming language)", "Python (snake species)", "Python (Monty Python comedy)"]
    if "tesla" in q:
        return ["Tesla (car company)", "Tesla (Nikola Tesla scientist)", "Tesla (band/music)"]
    return [
        f"Technical/professional information about {original_query}",
        f"General educational information about {original_query}",
        f"Practical applications of {original_query}",
    ]


def generate_intent_options(llm: LLMClient, original_query: str) -> list[str]:
    """Return exactly 3 topic/domain options for the query."""
    try:
        options = parse_option_lines(llm.ask(prompts.intent_options_prompt(original_query)), INTENT_SKIP_PHRASES)
        if len(options) >= 3:
            return options[:3]
        logger.info("Only %d intent options parsed; using fallback", len(options))
    except Exception as exc:
        logger.warning("Intent option generation failed: %s", exc)
    return fallback_intent_options(original_query)


def fallback_answer_type_options(query: str) -> list[str]:
    """Keyword-based answer-type options when the LLM reply can't be parsed."""
    q = query.lower()
    if any(w in q for w in ("how to", "steps", "guide", "tutorial")):
        return [
            "Practical Tips (step-by-step actionable guidance)",
            "Informative (detailed explanation and background)",
            "Basic Overview (simple introduction for beginners)",
        ]
    if any(w in q for w in ("what is", "explain", "about")):
        return [
            "Informative (comprehensive background and facts)",
            "Basic Overview (simple introduction for beginners)",
            "Expert Analysis (in-depth professional perspective)",
        ]
    return [
        "Informative (comprehensive background and facts)",
        "Practical Tips (actionable advice and guidance)",
        "Basic Overview (simple introduction and key points)",
    ]


def generate_answer_type_options(llm: LLMClient, query: str, selected_topic: str) -> list[str]:
    """Return exactly 3 answer-type options for the query and chosen topic."""
    try:
        reply = llm.ask(prompts.answer_type_options_prompt(query, selected_topic))
        options = parse_option_lines(reply, ANSWER_TYPE_SKIP_PHRASES)
        if len(options) >= 3:
            return options[:3]
        logger.info("Only %d answer-type options parsed; using fallback", len(options))
    except Exception as exc:
        logger.warning("Answer-type option generation failed: %s", exc)
    return fallback_answer_type_options(query)


def clean_custom_input(user_input: str) -> str:
    """Trim and spell-correct common technical terms in a custom topic/answer type.

    Corrections apply to whole words only, so e.g. "json" is not turned into "JavaScripton".
    """
    cleaned = user_input.strip()
    for wrong, correct in SPELL_CORRECTIONS.items():
        cleaned = re.sub(rf"\b{re.escape(wrong)}\b", correct, cleaned, flags=re.IGNORECASE)
    return cleaned
