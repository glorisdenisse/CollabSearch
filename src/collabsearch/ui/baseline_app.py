"""Baseline single-turn chat app (from Baseline_UI.ipynb), used for comparison."""

from __future__ import annotations

from collabsearch.config import Settings
from collabsearch.llm.base import LLMClient
from collabsearch.storage.interactions_db import InteractionsLog


def build_baseline_app(llm: LLMClient, log: InteractionsLog):
    """Return a gr.Blocks chat with send/clear, connection test and stats."""
    raise NotImplementedError


def launch_baseline(settings: Settings) -> None:
    raise NotImplementedError
