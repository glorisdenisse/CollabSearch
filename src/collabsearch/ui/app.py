"""Build the CollabSearch Gradio app (same layout as the notebook)."""

from __future__ import annotations

from collabsearch.config import Settings
from collabsearch.ui.handlers import CollabSearchHandlers


def build_app(handlers: CollabSearchHandlers):
    """Return a gr.Blocks with chat, option buttons, custom input, fact-check and stats."""
    raise NotImplementedError


def launch(settings: Settings) -> None:
    """Create LLM, database, pipeline and RAG from settings, then launch the app."""
    raise NotImplementedError
