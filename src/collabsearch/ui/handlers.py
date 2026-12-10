"""Event handlers for the CollabSearch UI.

The three copied Option 1/2/3 handlers from the notebook become one
``select_option(index, ...)``.

Output shapes (must match the wiring in ui/app.py):
    submit_query                       -> (history, state, msg, main_row, options_row, custom_row)
    select_option                      -> (history, state, main_row, options_row, custom_row)
    other_option / submit_custom / cancel_custom
                                       -> (history, state, main_row, options_row, custom_row, custom_text)
    fact_check                         -> (history, state, msg)
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any

import gradio as gr

from collabsearch.pipeline.disambiguation import clean_custom_input
from collabsearch.pipeline.orchestrator import CollabSearchPipeline
from collabsearch.rag.enhancer import RAGEnhancer
from collabsearch.storage.query_db import QueryDatabase
from collabsearch.ui import messages
from collabsearch.ui.state import new_session_state, reset_for_new_query

logger = logging.getLogger(__name__)

History = list[dict[str, str]]
State = dict[str, Any]
Rows = tuple[Any, Any, Any]


def _rows(main: bool = True, options: bool = False, custom: bool = False) -> Rows:
    return gr.update(visible=main), gr.update(visible=options), gr.update(visible=custom)


def _assistant(content: str) -> dict[str, str]:
    return {"role": "assistant", "content": content}


def _drop_last_assistant(history: History) -> History:
    """Remove the last bubble if it is an assistant message (an options list or a prompt)."""
    history = list(history or [])
    if history and history[-1].get("role") == "assistant":
        return history[:-1]
    return history


class CollabSearchHandlers:
    def __init__(self, pipeline: CollabSearchPipeline, query_db: QueryDatabase, rag: RAGEnhancer | None) -> None:
        self.pipeline = pipeline
        self.query_db = query_db
        self.rag = rag

    # -- shared steps ------------------------------------------------------

    def _show_answer_types(self, history: History, state: State) -> tuple:
        options = self.pipeline.answer_type_options(state.get("original_query", ""), state["selected_topic_intent"])
        state.update(answer_type_options=options, step="answer_type_selection", show_options=True)
        return history + [_assistant(messages.answer_type_options_message(options))], state, *_rows(options=True)

    def _run_pipeline(self, history: History, state: State, answer_type: str, custom: bool = False) -> Iterator[tuple]:
        """Yield a processing bubble, run the pipeline, then replace the bubble with the answer."""
        query_id = state.get("query_id")
        if state.get("currently_processing") == query_id:
            logger.warning("Duplicate processing prevented for query %s", query_id)
            yield history, state, *_rows()
            return

        query = state.get("original_query", "")
        state.update(selected_answer_type=answer_type, processing=True, show_options=False,
                     processing_query_id=query_id, currently_processing=query_id)
        bubble = messages.processing_message(query, answer_type if custom else None)
        yield history + [_assistant(bubble)], state, *_rows()

        try:
            result = self.pipeline.run(query, state.get("selected_topic_intent", ""), answer_type, query_id)
            state.update(
                working_query=result.working_query,
                topic=result.roles.topic,
                target_role_map={"Local": result.roles.local, "Expert": result.roles.expert,
                                 "User Analysis": result.roles.user_analysis},
            )
            answer = result.final_answer
        except Exception as exc:
            answer = messages.pipeline_error(str(exc))
        finally:
            state.update(processing=False, currently_processing=None)

        yield history + [_assistant(answer)], state, *_rows()

    # -- events ------------------------------------------------------------

    def submit_query(self, message: str, history: History, state: State) -> Iterator[tuple]:
        """New query: log it, generate topic options, show option buttons."""
        history = list(history or [])
        if not message or not message.strip():
            yield history, state, "", *_rows(options=bool(state and state.get("show_options")))
            return

        message = message.strip()
        query_id = int(time.time() * 1_000_000)
        state = reset_for_new_query(state, query_id, message)
        history = history + [{"role": "user", "content": message}]
        yield history, state, "", *_rows()

        try:
            self.query_db.add_query(query_id, message)
            options = self.pipeline.intent_options(message)
            state["intent_options"] = options
            yield history + [_assistant(messages.intent_options_message(options))], state, "", *_rows(options=True)
        except Exception as exc:
            logger.exception("Intent disambiguation failed")
            state.update(show_options=False, processing=False)
            yield history + [_assistant(messages.disambiguation_error(str(exc)))], state, "", *_rows()

    def select_option(self, index: int, history: History, state: State) -> Iterator[tuple]:
        """Option 1-3: pick a topic (then show answer types) or an answer type (then run the pipeline)."""
        state = state if isinstance(state, dict) else new_session_state()
        history = list(history or [])
        step = state.get("step")

        if state.get("processing"):
            yield history, state, *_rows()
            return

        if step == "topic_selection" and len(state.get("intent_options", [])) > index:
            state["selected_topic_intent"] = state["intent_options"][index]
            yield self._show_answer_types(_drop_last_assistant(history), state)
        elif step == "answer_type_selection" and len(state.get("answer_type_options", [])) > index:
            answer_type = state["answer_type_options"][index]
            yield from self._run_pipeline(_drop_last_assistant(history), state, answer_type)
        else:
            yield history, state, *_rows(options=state.get("show_options", False))

    def other_option(self, history: History, state: State) -> tuple:
        """Option 4: ask for a custom topic or answer type."""
        state = state if isinstance(state, dict) else new_session_state()
        history = list(history or [])
        step = state.get("step")
        if state.get("processing") or step not in ("topic_selection", "answer_type_selection") or not state.get("show_options"):
            return history, state, *_rows(options=state.get("show_options", False)), ""

        is_topic = step == "topic_selection"
        state.update(waiting_for_custom=True, custom_input_type="topic" if is_topic else "answer_type",
                     show_options=False, show_main_input=False)
        prompt = messages.custom_topic_request() if is_topic else messages.custom_answer_type_request()
        return _drop_last_assistant(history) + [_assistant(prompt)], state, *_rows(main=False, custom=True), ""

    def submit_custom(self, custom_input: str, history: History, state: State) -> Iterator[tuple]:
        history = list(history or [])
        if not state or not state.get("waiting_for_custom"):
            yield history, state, *_rows(), ""
            return
        if not custom_input or not custom_input.strip():
            yield history + [_assistant(messages.EMPTY_CUSTOM_INPUT)], state, *_rows(main=False, custom=True), custom_input
            return

        value = clean_custom_input(custom_input)
        state.update(waiting_for_custom=False, custom_input_type="", show_main_input=True)
        cleaned = _drop_last_assistant(history)

        if state.get("step") == "topic_selection":
            state["selected_topic_intent"] = value
            yield (*self._show_answer_types(cleaned, state), "")
        else:
            for update in self._run_pipeline(cleaned, state, value, custom=True):
                yield (*update, "")

    def cancel_custom(self, history: History, state: State) -> tuple:
        if not state:
            return list(history or []), new_session_state(), *_rows(), ""
        state.update(waiting_for_custom=False, custom_input_type="", show_options=True, show_main_input=True)
        if state.get("step") == "answer_type_selection":
            options_msg = messages.answer_type_options_message(state.get("answer_type_options", []))
        else:
            options_msg = messages.intent_options_message(state.get("intent_options", []))
        cleaned = _drop_last_assistant(history)
        return cleaned + [_assistant(messages.CUSTOM_CANCELLED), _assistant(options_msg)], state, *_rows(options=True), ""

    def fact_check(self, history: History, state: State) -> Iterator[tuple]:
        """RAG enhancement of the last answer."""
        history = list(history or [])
        state = state if isinstance(state, dict) else new_session_state()

        def notice(reason: str) -> tuple:
            return history + [_assistant(messages.rag_unavailable_message(reason))], state, ""

        if self.rag is None:
            yield notice("disabled")
            return

        original, working = state.get("original_query", ""), state.get("working_query", "")
        if not original and not working:
            yield notice("no_query")
            return
        if state.get("processing") or (original and not working):
            yield notice("in_progress")
            return

        previous = next(
            (m["content"] for m in reversed(history)
             if m.get("role") == "assistant" and m.get("content") and not m["content"].startswith(messages.STATUS_PREFIXES)),
            "",
        )
        if not previous:
            yield notice("no_answer")
            return

        yield history + [_assistant(messages.rag_processing_message(original))], state, ""

        try:
            result = self.rag.enhance(original, working, previous)
            enhanced = result.response
            state.update(rag_sources=result.source_urls, rag_timestamp=time.time())
            if state.get("processing_query_id") is not None:
                try:
                    self.query_db.log_rag(state["processing_query_id"], result.response,
                                          result.source_urls, result.processing_time_seconds)
                except Exception as exc:  # logging must never break the chat
                    logger.warning("RAG database logging failed: %s", exc)
        except Exception as exc:
            logger.exception("RAG enhancement failed")
            enhanced = messages.rag_failure_message(str(exc))

        yield history + [_assistant(messages.rag_success_message(enhanced))], state, ""

    def show_stats(self):
        try:
            report = self.query_db.stats_report()
        except Exception as exc:
            report = f"Error loading stats: {exc}"
        return gr.update(visible=True, value=report)
