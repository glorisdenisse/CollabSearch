from pathlib import Path

from collabsearch.config import Settings, load_settings


def test_defaults_when_file_missing(tmp_path):
    settings = load_settings(tmp_path / "missing.yaml", env_file=None)
    assert settings == Settings()
    assert settings.llm.transformers.quantization == "4bit"
    assert settings.ui.share is False


def test_nested_overrides(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "llm:\n"
        "  backend: openai_compatible\n"
        "  max_retries: 5\n"
        "  transformers:\n"
        "    quantization: 8bit\n"
        "storage:\n"
        "  data_dir: out\n"
        "logging:\n"
        "  level: DEBUG\n",
        encoding="utf-8",
    )
    settings = load_settings(cfg, env_file=None)
    assert settings.llm.backend == "openai_compatible"
    assert settings.llm.max_retries == 5
    assert settings.llm.transformers.quantization == "8bit"
    assert settings.llm.transformers.bnb_4bit_quant_type == "nf4"  # untouched default
    assert settings.storage.query_db_path == Path("out") / "cola_database.csv"
    assert settings.log_level == "DEBUG"


def test_repo_config_loads():
    settings = load_settings(Path(__file__).parents[1] / "config" / "config.yaml", env_file=None)
    assert settings.llm.model_id == "meta-llama/Meta-Llama-3-8B-Instruct"
    assert settings.llm.backend == "transformers"
