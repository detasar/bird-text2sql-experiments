"""
Agents for the text-to-SQL pipeline.

Organized into groups by function:
- knowledge: Domain knowledge retrieval and compilation
- question: Question comprehension and analysis
- schema: Schema mapping and comprehension
- bridging: Semantic bridging between question and schema
- synthesis: SQL generation
- validation: SQL validation and refinement
"""

from .base import BaseAgent, StatelessAgent, LLMAgent, AgentResponse, retry_on_failure

# Knowledge agents
from .knowledge import (
    SchemaRetriever,
    OntologyLoader,
    EvidenceParser,
    RAGRetriever,
    ContextCompiler,
    SemanticRetriever,
    HybridRetriever
)

# Question comprehension agents
from .question import (
    Tokenizer,
    QuestionClassifier,
    EntityExtractor,
    IntentDisambiguator,
    AmbiguityDetector,
    GuidanceProvider,
    ClarityVerifier
)

# Schema comprehension agents
from .schema import (
    TableIdentifier,
    ColumnIdentifier,
    JoinPathFinder,
    JoinPathAdvisor,
    QuickJoinAdvisor
)

# Semantic bridging agents
from .bridging import (
    ValueResolver,
    CalculationInferencer
)

# Synthesis agents
from .synthesis import (
    BlueprintGenerator,
    SQLGenerator
)

# Validation agents
from .validation import (
    SQLExecutor,
    ErrorHandler
)

__all__ = [
    # Base classes
    "BaseAgent",
    "StatelessAgent",
    "LLMAgent",
    "AgentResponse",
    "retry_on_failure",
    # Knowledge agents
    "SchemaRetriever",
    "OntologyLoader",
    "EvidenceParser",
    "RAGRetriever",
    "ContextCompiler",
    "SemanticRetriever",
    "HybridRetriever",
    # Question agents
    "Tokenizer",
    "QuestionClassifier",
    "EntityExtractor",
    "IntentDisambiguator",
    "AmbiguityDetector",
    "GuidanceProvider",
    "ClarityVerifier",
    # Schema agents
    "TableIdentifier",
    "ColumnIdentifier",
    "JoinPathFinder",
    "JoinPathAdvisor",
    "QuickJoinAdvisor",
    # Bridging agents
    "ValueResolver",
    "CalculationInferencer",
    # Synthesis agents
    "BlueprintGenerator",
    "SQLGenerator",
    # Validation agents
    "SQLExecutor",
    "ErrorHandler",
]
