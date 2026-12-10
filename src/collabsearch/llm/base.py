"""The interface every backend implements, plus shared helpers.

Pipeline code only ever calls ``complete``, ``ask`` or ``ask_with_role``.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Literal, TypedDict

logger = logging.getLogger(__name__)


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMError(RuntimeError):
    """Raised when a backend fails after all retries."""


class LLMClient(ABC):
    """Base class for LLM backends."""

    def __init__(self, temperature: float = 0.0, max_retries: int = 3, retry_delay_seconds: float = 2.0) -> None:
        self.temperature = temperature
        self.max_retries = max(1, int(max_retries))
        self.retry_delay_seconds = retry_delay_seconds

    @abstractmethod
    def _generate(self, messages: list[Message], temperature: float) -> str:
        """Backend-specific single attempt. May raise."""

    def complete(self, messages: list[Message], temperature: float | None = None) -> str:
        """Generate a reply with retries; raise LLMError when all attempts fail."""
        temp = self.temperature if temperature is None else temperature
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._generate(messages, temp)
            except Exception as exc:  # backends raise many different error types
                last_error = exc
                if attempt < self.max_retries:
                    logger.warning("LLM attempt %d/%d failed: %s", attempt, self.max_retries, exc)
                    time.sleep(self.retry_delay_seconds)
        preview = messages[-1]["content"][:80] if messages else ""
        logger.error("LLM failed after %d attempts (prompt starts: %r): %s", self.max_retries, preview, last_error)
        raise LLMError(str(last_error)) from last_error

    def ask(self, prompt: str, temperature: float | None = None) -> str:
        """Single user-message prompt (notebook: get_completion)."""
        return self.complete([{"role": "user", "content": prompt}], temperature)

    def ask_with_role(self, role: str, instruction: str, content: str, temperature: float | None = None) -> str:
        """System role + instruction/content (notebook: get_completion_with_role)."""
        messages: list[Message] = [
            {"role": "system", "content": f"You are a {role}."},
            {"role": "user", "content": f"{instruction}\n{content}"},
        ]
        return self.complete(messages, temperature)
