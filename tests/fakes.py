"""A scripted LLM so tests run without a GPU or network."""

from __future__ import annotations

from collections.abc import Callable

from collabsearch.llm.base import LLMClient, Message


class FakeLLM(LLMClient):
    """Returns replies from a list (in order), or from a function of the messages."""

    def __init__(self, replies: list[str] | Callable[[list[Message]], str], max_retries: int = 1) -> None:
        super().__init__(temperature=0.0, max_retries=max_retries, retry_delay_seconds=0)
        self.replies = replies if callable(replies) else list(replies)
        self.calls: list[list[Message]] = []

    def _generate(self, messages: list[Message], temperature: float) -> str:
        self.calls.append(list(messages))
        if callable(self.replies):
            return self.replies(messages)
        if not self.replies:
            raise AssertionError("FakeLLM ran out of scripted replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def prompts(self) -> list[str]:
        """The text of every message sent, joined per call."""
        return ["\n".join(m["content"] for m in call) for call in self.calls]


ROLES_REPLY = '["Python (programming language)", "Senior Python Developer", "Software Architect", "Python Educator"]'


def scripted_pipeline_llm(routing_reply: str = "INFORMATIONAL") -> FakeLLM:
    """A FakeLLM that answers every pipeline stage based on the prompt's content."""

    def reply(messages: list[Message]) -> str:
        text = "\n".join(m["content"] for m in messages)
        if "Recruiting Manager" in text:
            return ROLES_REPLY
        if "Rewrite the query" in text:
            return '"How do I start learning Python programming?"'
        if "intelligent routing agent" in text:
            return routing_reply
        if "stance detection" in text:
            return "STANCE"
        if "final decision-maker" in text:
            return "FINAL JUDGEMENT"
        if "Summary Synthesis Agent" in text:
            return "SUMMARY"
        if "Solution Synthesis Agent" in text:
            return "SOLUTION"
        if "AMBIGUOUS WORDS" in text:
            return "Python (programming language)\nPython (snake species)\nPython (Monty Python comedy)"
        if "ANSWER TYPE options" in text:
            return "Informative (facts)\nPractical Tips (steps)\nComparison (pros and cons)"
        return "EXPERT ANALYSIS"

    return FakeLLM(reply)
