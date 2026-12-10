"""Any OpenAI-compatible server: Ollama, llama.cpp, vLLM, or the university endpoint."""

from __future__ import annotations

from collabsearch.config import LLMSettings
from collabsearch.llm.base import LLMClient, Message


class OpenAICompatibleLLM(LLMClient):
    """Thin wrapper around openai.OpenAI(base_url=...)."""

    def __init__(self, settings: LLMSettings, temperature: float | None = None, max_retries: int | None = None) -> None:
        raise NotImplementedError

    def _generate(self, messages: list[Message], temperature: float) -> str:
        raise NotImplementedError
