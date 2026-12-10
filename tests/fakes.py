"""A scripted LLM so tests run without a GPU or network."""

from __future__ import annotations

from collections.abc import Callable

from collabsearch.llm.base import LLMClient, Message


class FakeLLM(LLMClient):
    """Returns replies from a list, or from a function of the messages."""

    def __init__(self, replies: list[str] | Callable[[list[Message]], str]) -> None:
        super().__init__(temperature=0.0, max_retries=1, retry_delay_seconds=0)
        self.replies = replies
        self.calls: list[list[Message]] = []

    def _generate(self, messages: list[Message], temperature: float) -> str:
        raise NotImplementedError
