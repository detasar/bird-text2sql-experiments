"""
Configuration settings for the Text-to-SQL pipeline.
"""

import os
from typing import Dict, Any
from dataclasses import dataclass, field
from enum import Enum


class ModelTier(str, Enum):
    """Model tiers for different complexity levels."""
    MINI = "gpt-4o-mini"
    STANDARD = "gpt-4o"
    ADVANCED = "gpt-4o"  # Using gpt-4o for advanced as well (best available)


class Difficulty(str, Enum):
    """Query difficulty levels."""
    SIMPLE = "SIMPLE"
    MODERATE = "MODERATE"
    CHALLENGING = "CHALLENGING"


@dataclass
class ModelConfig:
    """Model selection configuration."""

    # Default models per task type
    task_models: Dict[str, str] = field(default_factory=lambda: {
        # Knowledge agents
        "evidence_parser": ModelTier.MINI.value,
        "context_compiler": ModelTier.MINI.value,

        # Question comprehension agents
        "tokenizer": ModelTier.MINI.value,
        "number_date_recognizer": ModelTier.MINI.value,
        "pos_tagger": ModelTier.MINI.value,
        "dependency_parser": ModelTier.MINI.value,
        "question_classifier": ModelTier.MINI.value,
        "entity_extractor": ModelTier.MINI.value,
        "intent_disambiguator": ModelTier.STANDARD.value,
        "ambiguity_detector": ModelTier.STANDARD.value,
        "guidance_provider": ModelTier.STANDARD.value,
        "clarity_verifier": ModelTier.STANDARD.value,

        # Schema comprehension agents
        "table_identifier": ModelTier.MINI.value,
        "column_identifier": ModelTier.MINI.value,
        "relationship_discoverer": ModelTier.MINI.value,
        "completeness_checker": ModelTier.MINI.value,

        # Semantic bridging agents
        "value_resolver": ModelTier.MINI.value,
        "calculation_inferencer": ModelTier.STANDARD.value,
        "join_optimizer": ModelTier.MINI.value,

        # Planning agents
        "blueprint_generator": ModelTier.STANDARD.value,
        "difficulty_classifier": ModelTier.MINI.value,

        # Synthesis agents (dynamic based on difficulty)
        "sql_generator_simple": ModelTier.MINI.value,
        "sql_generator_moderate": ModelTier.STANDARD.value,
        "sql_generator_challenging": ModelTier.ADVANCED.value,

        # Validation agents
        "reasonableness_checker": ModelTier.MINI.value,
        "error_diagnostician": ModelTier.STANDARD.value,
        "sql_refiner": ModelTier.STANDARD.value,
    })

    # Model selection by difficulty
    difficulty_models: Dict[str, str] = field(default_factory=lambda: {
        Difficulty.SIMPLE.value: ModelTier.MINI.value,
        Difficulty.MODERATE.value: ModelTier.STANDARD.value,
        Difficulty.CHALLENGING.value: ModelTier.ADVANCED.value,
    })

    # Temperature settings
    temperature: float = 0.0

    # Embedding model
    embedding_model: str = "text-embedding-3-small"

    def get_model_for_task(self, task_type: str, difficulty: str = None) -> str:
        """Get the appropriate model for a task and difficulty level."""
        if difficulty and task_type.startswith("sql_generator"):
            return self.difficulty_models.get(difficulty, ModelTier.STANDARD.value)
        return self.task_models.get(task_type, ModelTier.MINI.value)


@dataclass
class PipelineConfig:
    """Pipeline configuration settings."""

    # Paths
    data_dir: str = "data"
    ontology_dir: str = "data/ontologies"
    kg_dir: str = "data/knowledge_graphs"
    vector_store_dir: str = "data/vector_stores"

    # RAG settings
    rag_top_k: int = 5
    similarity_threshold: float = 0.7

    # Retry settings
    max_retries: int = 3
    retry_delay: float = 1.0

    # Validation settings
    max_refinement_iterations: int = 3
    confidence_threshold: float = 0.9

    # Candidate generation
    num_candidates: int = 3

    # Caching
    enable_cache: bool = True
    cache_ttl: int = 3600  # seconds

    # Logging
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


@dataclass
class Config:
    """Main configuration class."""

    model: ModelConfig = field(default_factory=ModelConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)

    # OpenAI API settings
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))

    @classmethod
    def from_env(cls) -> "Config":
        """Create configuration from environment variables."""
        config = cls()
        config.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        return config


# Global default configuration
DEFAULT_CONFIG = Config()
