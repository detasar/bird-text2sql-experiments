"""Configuration management for BIRD benchmark."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
import os

load_dotenv()


@dataclass
class LLMConfig:
    """LLM configuration settings."""

    provider: Literal["anthropic", "openai", "local"] = "anthropic"
    model: str = field(default_factory=lambda: os.getenv("DEFAULT_MODEL", "claude-sonnet-4-20250514"))
    api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("MAX_TOKENS", "4096")))
    temperature: float = field(default_factory=lambda: float(os.getenv("TEMPERATURE", "0.0")))


@dataclass
class PathConfig:
    """Path configuration settings."""

    base_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    bird_data: Path = field(default_factory=lambda: Path(os.getenv("BIRD_DATA_PATH", "./data/bird")))
    ontologies: Path = field(default_factory=lambda: Path(os.getenv("ONTOLOGY_PATH", "./data/ontologies")))
    results: Path = field(default_factory=lambda: Path(os.getenv("RESULTS_PATH", "./results")))

    def __post_init__(self) -> None:
        """Ensure all paths exist."""
        for path_attr in ["bird_data", "ontologies", "results"]:
            path = getattr(self, path_attr)
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class EvalConfig:
    """Evaluation configuration settings."""

    execution_timeout: int = field(default_factory=lambda: int(os.getenv("EXECUTION_TIMEOUT", "30")))
    max_retries: int = field(default_factory=lambda: int(os.getenv("MAX_RETRIES", "3")))
    sample_rows: int = 3  # Number of sample rows to include in prompts


@dataclass
class Config:
    """Main configuration container."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @classmethod
    def load(cls) -> "Config":
        """Load configuration from environment."""
        return cls()


# Global config instance
config = Config.load()
