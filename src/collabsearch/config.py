"""Load config/config.yaml and .env into typed settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG_PATH = Path("config/config.yaml")


@dataclass
class TransformersSettings:
    device_map: str = "auto"
    quantization: str = "4bit"  # 4bit | 8bit | none
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class OpenAICompatibleSettings:
    base_url: str = "http://api.llm.apps.os.dcs.gla.ac.uk/v1"
    model: str = "llama-3-8b-instruct"
    api_key_env: str = "LLM_API_KEY"


@dataclass
class LLMSettings:
    backend: str = "transformers"  # transformers | openai_compatible
    model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    temperature: float = 0.0
    max_new_tokens: int = 1024
    max_retries: int = 3
    retry_delay_seconds: float = 2.0
    transformers: TransformersSettings = field(default_factory=TransformersSettings)
    openai_compatible: OpenAICompatibleSettings = field(default_factory=OpenAICompatibleSettings)


@dataclass
class BaselineSettings:
    temperature: float = 0.7
    max_retries: int = 3


@dataclass
class RAGSettings:
    enabled: bool = True
    num_results: int = 5
    max_previous_analysis_chars: int = 1000


@dataclass
class StorageSettings:
    data_dir: Path = Path("data")
    query_db_file: str = "cola_database.csv"
    interactions_file: str = "chat_interactions.xlsx"

    @property
    def query_db_path(self) -> Path:
        return self.data_dir / self.query_db_file

    @property
    def interactions_path(self) -> Path:
        return self.data_dir / self.interactions_file


@dataclass
class UISettings:
    host: str = "127.0.0.1"
    port: int = 7860
    share: bool = False


@dataclass
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    baseline: BaselineSettings = field(default_factory=BaselineSettings)
    rag: RAGSettings = field(default_factory=RAGSettings)
    storage: StorageSettings = field(default_factory=StorageSettings)
    ui: UISettings = field(default_factory=UISettings)
    log_level: str = "INFO"


def load_settings(path: Path | str = DEFAULT_CONFIG_PATH, env_file: Path | str | None = ".env") -> Settings:
    """Read the YAML file, load .env into os.environ, and return Settings.

    Missing keys fall back to the dataclass defaults above.
    """
    raise NotImplementedError
