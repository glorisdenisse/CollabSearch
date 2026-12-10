"""Pick a backend from settings."""

from __future__ import annotations

from collabsearch.config import LLMSettings
from collabsearch.llm.base import LLMClient


def create_llm(settings: LLMSettings, temperature: float | None = None, max_retries: int | None = None) -> LLMClient:
    """Return a TransformersLLM or OpenAICompatibleLLM according to settings.backend.

    ``temperature`` / ``max_retries`` override the settings (the baseline app uses 0.7).
    """
    raise NotImplementedError
