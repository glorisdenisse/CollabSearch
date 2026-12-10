"""The interface every backend implements, plus shared helpers.

Pipeline code only ever calls ``complete``, ``ask`` or ``ask_with_role``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal, TypedDict


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMError(RuntimeError):
    """Raised when a backend fails after all retries."""


class LLMClient(ABC):
    """Base class for LLM backends."""

    def __init__(self, temperature: float = 0.0, max_retries: int = 3, retry_delay_seconds: float = 2.0) -> None:
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds

    @abstractmethod
    def _generate(self, messages: list[Message], temperature: float) -> str:
        """Backend-specific single attempt. May raise."""

    def complete(self, messages: list[Message], temperature: float | None = None) -> str:
        """Generate a reply with retries; raise LLMError when all attempts fail."""
        raise NotImplementedError

    def ask(self, prompt: str, temperature: float | None = None) -> str:
        """Single user-message prompt (notebook: get_completion)."""
        raise NotImplementedError

    def ask_with_role(self, role: str, instruction: str, content: str, temperature: float | None = None) -> str:
        """System role + instruction/content (notebook: get_completion_with_role)."""
        raise NotImplementedError
