"""Pick a backend from settings."""

from __future__ import annotations

from collabsearch.config import LLMSettings
from collabsearch.llm.base import LLMClient


def create_llm(settings: LLMSettings, temperature: float | None = None, max_retries: int | None = None) -> LLMClient:
    """Return a TransformersLLM or OpenAICompatibleLLM according to settings.backend.

    ``temperature`` / ``max_retries`` override the settings (the baseline app uses 0.7).
    Backends are imported lazily so torch is only needed for the transformers backend.
    """
    backend = settings.backend.lower()
    if backend == "transformers":
        from collabsearch.llm.transformers_backend import TransformersLLM

        return TransformersLLM(settings, temperature=temperature, max_retries=max_retries)
    if backend in ("openai_compatible", "openai"):
        from collabsearch.llm.openai_backend import OpenAICompatibleLLM

        return OpenAICompatibleLLM(settings, temperature=temperature, max_retries=max_retries)
    raise ValueError(f"Unknown llm.backend '{settings.backend}' (use transformers or openai_compatible)")
