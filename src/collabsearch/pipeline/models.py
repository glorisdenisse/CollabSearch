"""Data passed between pipeline stages (replaces the notebook's shared state dict)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SynthesisMethod(str, Enum):
    DECISION_MAKING = "decision_making"
    SOLUTION_FOCUSED = "solution_focused"
    INFORMATIONAL = "informational"


@dataclass
class RoutingInfo:
    routing_type: str = "UNKNOWN"      # DICTIONARY | LLM | UNKNOWN
    routing_method: str = "fallback"   # exact_match | partial_match | dictionary_fallback | no_answer_type_provided
    dictionary_match: str = ""
    match_found: bool = False
    answer_type_processed: str = "None"


@dataclass
class RoleMap:
    topic: str
    local: str
    expert: str
    user_analysis: str

    def as_tuple(self) -> tuple[str, str, str]:
        return (self.local, self.expert, self.user_analysis)


@dataclass
class PipelineResult:
    original_query: str
    working_query: str
    selected_topic_intent: str
    selected_answer_type: str
    synthesis_method: SynthesisMethod
    routing: RoutingInfo
    roles: RoleMap
    local_analysis: str = ""
    expert_analysis: str = ""
    user_analysis: str = ""
    in_favor: str = ""
    against: str = ""
    final_answer: str = ""
    processing_time_seconds: float = 0.0
    extra: dict = field(default_factory=dict)
