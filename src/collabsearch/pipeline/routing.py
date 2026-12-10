"""Choose a synthesis method: dictionary exact match -> partial match -> LLM -> keyword fallback."""

from __future__ import annotations

import logging

from collabsearch import prompts
from collabsearch.llm.base import LLMClient
from collabsearch.pipeline.models import RoutingInfo, SynthesisMethod

logger = logging.getLogger(__name__)

_D, _S, _I = SynthesisMethod.DECISION_MAKING, SynthesisMethod.SOLUTION_FOCUSED, SynthesisMethod.INFORMATIONAL

SYNTHESIS_ROUTING: dict[str, SynthesisMethod] = {
    # Decision-making patterns
    "comparison": _D, "recommendation": _D, "advice": _D, "evaluation": _D, "assessment": _D,
    "pros and cons": _D, "which is better": _D, "should i": _D, "best option": _D, "choose": _D,
    "decision": _D, "versus": _D, "vs": _D,
    # Solution-focused patterns
    "practical tips": _S, "problem-solving": _S, "how to": _S, "step by step": _S,
    "step-by-step tutorial": _S, "guide": _S, "tutorial": _S, "implementation": _S,
    "troubleshooting": _S, "fix": _S, "solve": _S, "create": _S, "build": _S, "actionable": _S,
    # Informational patterns
    "expert analysis": _I, "informative": _I, "basic overview": _I, "explanation": _I,
    "background": _I, "what is": _I, "overview": _I, "summary": _I, "details": _I,
    "information": _I, "facts": _I, "learn": _I, "understand": _I,
}

DECISION_KEYWORDS = [
    "should i", "which", "better", "best", "recommend", "choose", "decide",
    "compare", "versus", "vs", "pros and cons", "advantages", "disadvantages",
    "worth it", "advice", "suggest", "opinion", "prefer", "evaluation",
]

SOLUTION_KEYWORDS = [
    "how to", "steps", "guide", "tutorial", "solve", "fix", "implement",
    "create", "build", "make", "do", "achieve", "accomplish", "tips",
    "practical", "actionable", "process", "method", "technique",
]


def keyword_fallback(original_query: str, selected_answer_type: str | None) -> SynthesisMethod:
    """Score decision vs. solution keywords; default to INFORMATIONAL.

    Fixes the notebook bug where this returned upper-case strings that never matched.
    """
    text = f"{(original_query or '').lower()} {(selected_answer_type or '').lower()}"
    decision = sum(1 for k in DECISION_KEYWORDS if k in text)
    solution = sum(1 for k in SOLUTION_KEYWORDS if k in text)
    if decision > solution and decision > 0:
        method = _D
    elif solution > 0:
        method = _S
    else:
        method = _I
    logger.info("Keyword fallback routing -> %s (decision=%d, solution=%d)", method.value, decision, solution)
    return method


def llm_route(llm: LLMClient, original_query: str, selected_answer_type: str | None) -> SynthesisMethod:
    """Ask the LLM for one of the three methods; fall back to keywords on bad output."""
    if selected_answer_type:
        target = f"Query: {original_query}\nAnswer Type Requested: {selected_answer_type}"
    else:
        target = original_query
    try:
        decision = llm.ask(prompts.routing_prompt(target)).strip().upper().strip(" .\"'*")
        method = SynthesisMethod(decision.lower())
        logger.info("LLM routing -> %s", method.value)
        return method
    except ValueError:
        logger.warning("LLM returned an invalid routing method; using keyword fallback")
    except Exception as exc:
        logger.warning("LLM routing failed: %s; using keyword fallback", exc)
    return keyword_fallback(original_query, selected_answer_type)


def route_synthesis(
    llm: LLMClient, selected_answer_type: str | None, original_query: str
) -> tuple[SynthesisMethod, RoutingInfo]:
    """Return the synthesis method and how it was decided."""
    info = RoutingInfo(answer_type_processed=selected_answer_type or "None")

    if not selected_answer_type or not selected_answer_type.strip():
        info.routing_type, info.routing_method = "LLM", "no_answer_type_provided"
        return llm_route(llm, original_query, selected_answer_type), info

    main = selected_answer_type.split("(")[0].strip().lower()

    if main in SYNTHESIS_ROUTING:
        info.routing_type, info.routing_method = "DICTIONARY", "exact_match"
        info.dictionary_match, info.match_found = main, True
        logger.info("Exact dictionary match: %r -> %s", main, SYNTHESIS_ROUTING[main].value)
        return SYNTHESIS_ROUTING[main], info

    for key, method in SYNTHESIS_ROUTING.items():
        if key in main or main in key:
            info.routing_type, info.routing_method = "DICTIONARY", "partial_match"
            info.dictionary_match, info.match_found = key, True
            logger.info("Partial dictionary match: %r ~ %r -> %s", main, key, method.value)
            return method, info

    info.routing_type, info.routing_method = "LLM", "dictionary_fallback"
    return llm_route(llm, original_query, selected_answer_type), info
