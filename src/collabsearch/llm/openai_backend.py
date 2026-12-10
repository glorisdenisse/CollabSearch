"""Any OpenAI-compatible server: Ollama, llama.cpp, vLLM, or the university endpoint."""

from __future__ import annotations

import os

from collabsearch.config import LLMSettings
from collabsearch.llm.base import LLMClient, Message


class OpenAICompatibleLLM(LLMClient):
    """Thin wrapper around openai.OpenAI(base_url=...)."""

    def __init__(self, settings: LLMSettings, temperature: float | None = None, max_retries: int | None = None) -> None:
        super().__init__(
            temperature=settings.temperature if temperature is None else temperature,
            max_retries=settings.max_retries if max_retries is None else max_retries,
            retry_delay_seconds=settings.retry_delay_seconds,
        )
        from openai import OpenAI

        cfg = settings.openai_compatible
        # Local servers such as Ollama ignore the key, but the client requires one.
        api_key = os.environ.get(cfg.api_key_env) or "not-needed"
        # Retries are handled by LLMClient.complete, so disable the SDK's own.
        self.client = OpenAI(base_url=cfg.base_url, api_key=api_key, max_retries=0)
        self.model = cfg.model
        self.max_new_tokens = settings.max_new_tokens

    def _generate(self, messages: list[Message], temperature: float) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=list(messages),
            temperature=temperature,
            max_tokens=self.max_new_tokens,
        )
        return (response.choices[0].message.content or "").strip()
