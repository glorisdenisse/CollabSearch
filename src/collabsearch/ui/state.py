"""Per-session UI state (kept in gr.State)."""

from __future__ import annotations

from typing import Any


def new_session_state() -> dict[str, Any]:
    """Fresh state with the keys the notebook's UI used."""
    return {
        "query_id": None,
        "original_query": "",
        "processing_query_id": None,
        "intent_options": [],
        "answer_type_options": [],
        "selected_topic_intent": "",
        "selected_answer_type": "",
        "step": "topic_selection",
        "working_query": "",
        "topic": "",
        "target_role_map": {},
        "waiting_for_custom": False,
        "custom_input_type": "",
        "show_options": False,
        "processing": False,
        "show_main_input": True,
        "currently_processing": None,
    }


def reset_for_new_query(state: dict[str, Any] | None, query_id: int, query: str) -> dict[str, Any]:
    """Clear per-query fields and start topic selection for a new query."""
    state = state if isinstance(state, dict) else {}
    state.update(new_session_state())
    state.update(query_id=query_id, original_query=query, step="topic_selection", show_options=True)
    return state
