"""Per-session UI state (kept in gr.State)."""

from __future__ import annotations

from typing import Any


def new_session_state() -> dict[str, Any]:
    """Fresh state with the keys the notebook's UI used."""
    raise NotImplementedError


def reset_for_new_query(state: dict[str, Any], query_id: int, query: str) -> dict[str, Any]:
    """Clear per-query fields and start topic selection for a new query."""
    raise NotImplementedError
