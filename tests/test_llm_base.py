import pytest
from fakes import FakeLLM

from collabsearch.llm.base import LLMError


def test_retries_then_succeeds():
    llm = FakeLLM([RuntimeError("boom"), "ok"], max_retries=3)
    assert llm.ask("hi") == "ok"
    assert len(llm.calls) == 2


def test_raises_after_max_retries():
    llm = FakeLLM([RuntimeError("a"), RuntimeError("b")], max_retries=2)
    with pytest.raises(LLMError, match="b"):
        llm.ask("hi")


def test_ask_with_role_builds_messages():
    llm = FakeLLM(["reply"])
    llm.ask_with_role("Chef", "Explain:", "pasta")
    assert llm.calls[0] == [
        {"role": "system", "content": "You are a Chef."},
        {"role": "user", "content": "Explain:\npasta"},
    ]
