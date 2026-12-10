"""In-process inference on CUDA with Hugging Face transformers (optional 4/8-bit)."""

from __future__ import annotations

import logging
import os
import threading

from collabsearch.config import LLMSettings
from collabsearch.llm.base import LLMClient, Message

logger = logging.getLogger(__name__)


class TransformersLLM(LLMClient):
    """Loads the model once onto the GPU and serves chat completions."""

    def __init__(self, settings: LLMSettings, temperature: float | None = None, max_retries: int | None = None) -> None:
        super().__init__(
            temperature=settings.temperature if temperature is None else temperature,
            max_retries=settings.max_retries if max_retries is None else max_retries,
            retry_delay_seconds=settings.retry_delay_seconds,
        )
        self.settings = settings
        self.model_id = settings.model_id
        self.max_new_tokens = settings.max_new_tokens
        # Gradio can call handlers concurrently; one GPU model means one generation at a time.
        self._lock = threading.Lock()
        self._load()

    def _build_quantization_config(self):
        """Return a BitsAndBytesConfig for 4bit/8bit, or None for full precision."""
        import torch
        from transformers import BitsAndBytesConfig

        tcfg = self.settings.transformers
        mode = str(tcfg.quantization).lower()
        if mode == "4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=tcfg.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=getattr(torch, tcfg.bnb_4bit_compute_dtype),
                bnb_4bit_use_double_quant=tcfg.bnb_4bit_use_double_quant,
            )
        if mode == "8bit":
            return BitsAndBytesConfig(load_in_8bit=True)
        if mode in ("none", "", "false"):
            return None
        raise ValueError(f"Unknown quantization '{tcfg.quantization}' (use 4bit, 8bit or none)")

    def _load(self) -> None:
        """Load tokenizer and model (uses HF_TOKEN for the gated Llama-3 repo)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Install the CUDA build of PyTorch (see requirements.txt) "
                "or switch llm.backend to openai_compatible in config/config.yaml."
            )

        token = os.environ.get("HF_TOKEN") or None
        quant = self._build_quantization_config()
        logger.info("Loading %s (quantization=%s) on %s", self.model_id,
                    self.settings.transformers.quantization, torch.cuda.get_device_name(0))

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            token=token,
            device_map=self.settings.transformers.device_map,
            quantization_config=quant,
            torch_dtype=torch.bfloat16 if quant is None else None,
        )
        self.model.eval()

        # Llama-3 ends assistant turns with <|eot_id|>, not only the generic EOS token.
        terminators = [self.tokenizer.eos_token_id]
        eot = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot, int) and eot != self.tokenizer.unk_token_id:
            terminators.append(eot)
        self._terminators = [t for t in terminators if t is not None]
        logger.info("Model loaded; allocated VRAM: %.1f GB", torch.cuda.memory_allocated() / 1e9)

    def _generate(self, messages: list[Message], temperature: float) -> str:
        """Apply the chat template, generate (greedy when temperature == 0), decode new tokens."""
        import torch

        inputs = self.tokenizer.apply_chat_template(
            list(messages), add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)

        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "eos_token_id": self._terminators,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False, temperature=None, top_p=None)

        with self._lock, torch.inference_mode():
            output = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
