import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

APP_VERSION = "0.2.0-phase1"
PROMPT_VERSION = "2026-12-phase1"
SCHEMA_VERSION = "2"
CALIBRATION_VERSION = "1.1"

LIGHTWEIGHT_OLLAMA_MODELS = (
    "gemma3:4b",
    "gemma2:2b",
    "qwen2.5:3b",
    "llama3.2:3b",
    "phi3.5:3.8b",
    "mistral:7b-instruct-q4_0",
)

# Reference USD pricing per 1M tokens (input, output) for cost estimation in benchmarks.
DEFAULT_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini": (0.15, 0.60),
    "groq": (0.10, 0.30),
    "ollama": (0.0, 0.0),
    "baseline": (0.0, 0.0),
}


@dataclass
class Settings:
    """Central runtime settings for orchestration, memory bounds, and LLM routing."""

    max_personas: int = 10
    recent_turns_window: int = 5
    recall_top_k: int = 2
    summary_max_tokens: int = 150

    # KV-cache / context limits for local <6 GB Ollama models
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_local_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_LOCAL_MODEL", "qwen3.5:4b")
    )
    ollama_num_ctx: int = field(
        default_factory=lambda: int(os.getenv("OLLAMA_NUM_CTX", "3072"))
    )

    # Cloud providers (excluded from repr to prevent accidental credential exposure)
    gemini_api_key: str | None = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or None,
        repr=False,
    )
    groq_api_key: str | None = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY") or None,
        repr=False,
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini/gemini-3.5-flash-lite")
    )
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "groq/qwen/qwen3.8-27b")
    )

    # Storage paths
    db_path: Path = field(default_factory=lambda: Path("data/research.db"))
    experiments_dir: Path = field(default_factory=lambda: Path("data/experiments"))
    benchmarks_dir: Path = field(default_factory=lambda: Path("data/benchmarks"))


def get_settings() -> Settings:
    """Return a fresh Settings snapshot from environment variables."""
    return Settings()
