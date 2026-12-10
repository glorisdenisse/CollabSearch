"""Run the full pipeline: rewrite -> route -> roles -> experts -> synthesis -> log."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from collabsearch.llm.base import LLMClient
from collabsearch.pipeline import disambiguation, experts, rewrite, roles, routing, synthesis
from collabsearch.pipeline.models import PipelineResult, SynthesisMethod

if TYPE_CHECKING:  # avoid a circular import with storage.query_db
    from collabsearch.storage.query_db import QueryDatabase

logger = logging.getLogger(__name__)


class CollabSearchPipeline:
    """Owns the LLM and query database; stateless between queries."""

    def __init__(self, llm: LLMClient, query_db: QueryDatabase | None = None) -> None:
        self.llm = llm
        self.query_db = query_db

    def intent_options(self, query: str) -> list[str]:
        """Step 1 of disambiguation (topic/domain)."""
        return disambiguation.generate_intent_options(self.llm, query)

    def answer_type_options(self, query: str, selected_topic: str) -> list[str]:
        """Step 2 of disambiguation (answer type)."""
        return disambiguation.generate_answer_type_options(self.llm, query, selected_topic)

    def run(self, original_query: str, selected_topic_intent: str, selected_answer_type: str, query_id: int | None = None) -> PipelineResult:
        """Process one fully clarified query and record the result in the database.

        Raises the underlying exception on failure (after marking the row as an error).
        """
        start = time.time()
        logger.info("Processing query %s: %r | topic=%r | answer type=%r",
                    query_id, original_query, selected_topic_intent, selected_answer_type)
        try:
            result = self._run(original_query, selected_topic_intent, selected_answer_type)
        except Exception as exc:
            logger.exception("Pipeline failed for query %s", query_id)
            if self.query_db is not None and query_id is not None:
                self.query_db.mark_error(query_id, str(exc))
            raise

        result.processing_time_seconds = round(time.time() - start, 2)
        if self.query_db is not None and query_id is not None:
            self.query_db.save_result(query_id, result)
        logger.info("Query %s completed in %.2fs", query_id, result.processing_time_seconds)
        return result

    def _run(self, original_query: str, topic_intent: str, answer_type: str) -> PipelineResult:
        llm = self.llm

        # Step 1: REW query rewriting
        working_query = rewrite.rewrite_query(llm, original_query, topic_intent, answer_type)
        logger.info("Rewritten query: %s", working_query)

        # Step 2: routing
        method, routing_info = routing.route_synthesis(llm, answer_type, original_query)
        logger.info("Synthesis method: %s (%s/%s)", method.value, routing_info.routing_type, routing_info.routing_method)

        # Step 3: ARPP role assignment
        role_map = roles.get_roles(llm, topic_intent)
        logger.info("Topic: %s | roles: %s", role_map.topic, role_map.as_tuple())

        # Step 4: expert analyses
        local = experts.local_analysis(llm, working_query, role_map, answer_type)
        expert = experts.expert_analysis(llm, working_query, role_map, answer_type)
        user = experts.user_analysis(llm, working_query, role_map, answer_type)
        analyses = (local, expert, user)

        # Step 5: synthesis
        favor = against = ""
        if method is SynthesisMethod.DECISION_MAKING:
            favor = synthesis.stance_analysis(llm, working_query, role_map, analyses, "positive", answer_type)
            against = synthesis.stance_analysis(llm, working_query, role_map, analyses, "negative", answer_type)
            final = synthesis.final_judgement(llm, working_query, role_map.topic, favor, against, answer_type)
        elif method is SynthesisMethod.SOLUTION_FOCUSED:
            final = synthesis.solution_synthesis(llm, working_query, role_map, analyses, answer_type)
        else:
            final = synthesis.summary_synthesis(llm, working_query, role_map, analyses, answer_type)

        return PipelineResult(
            original_query=original_query,
            working_query=working_query,
            selected_topic_intent=topic_intent,
            selected_answer_type=answer_type,
            synthesis_method=method,
            routing=routing_info,
            roles=role_map,
            local_analysis=local,
            expert_analysis=expert,
            user_analysis=user,
            in_favor=favor,
            against=against,
            final_answer=final,
        )
