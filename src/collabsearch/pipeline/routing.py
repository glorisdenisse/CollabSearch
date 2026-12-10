"""Choose a synthesis method: dictionary exact match -> partial match -> LLM -> keyword fallback."""

from __future__ import annotations

from collabsearch.llm.base import LLMClient
from collabsearch.pipeline.models import RoutingInfo, SynthesisMethod

SYNTHESIS_ROUTING: dict[str, SynthesisMethod] = {}  # TODO: answer-type keyword -> method table


def keyword_fallback(original_query: str, selected_answer_type: str | None) -> SynthesisMethod:
    """Score decision vs. solution keywords; default to INFORMATIONAL.

    Fixes the notebook bug where this returned upper-case strings that never matched.
    """
    raise NotImplementedError


def llm_route(llm: LLMClient, original_query: str, selected_answer_type: str | None) -> SynthesisMethod:
    """Ask the LLM for one of the three methods; fall back to keywords on bad output."""
    raise NotImplementedError


def route_synthesis(
    llm: LLMClient, selected_answer_type: str | None, original_query: str
) -> tuple[SynthesisMethod, RoutingInfo]:
    """Return the synthesis method and how it was decided."""
    raise NotImplementedError
