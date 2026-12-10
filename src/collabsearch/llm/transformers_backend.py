"""In-process inference on CUDA with Hugging Face transformers (optional 4/8-bit)."""

from __future__ import annotations

from collabsearch.config import LLMSettings
from collabsearch.llm.base import LLMClient, Message


class TransformersLLM(LLMClient):
    """Loads the model once onto the GPU and serves chat completions."""

    def __init__(self, settings: LLMSettings, temperature: float | None = None, max_retries: int | None = None) -> None:
        raise NotImplementedError

    def _build_quantization_config(self):
        """Return a BitsAndBytesConfig for 4bit/8bit, or None for full precision."""
        raise NotImplementedError

    def _load(self) -> None:
        """Load tokenizer and model (uses HF_TOKEN for the gated Llama-3 repo)."""
        raise NotImplementedError

    def _generate(self, messages: list[Message], temperature: float) -> str:
        """Apply the chat template, generate (greedy when temperature == 0), decode new tokens."""
        raise NotImplementedError
