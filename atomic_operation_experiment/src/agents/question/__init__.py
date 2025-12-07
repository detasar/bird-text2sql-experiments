"""
Question comprehension agents for the text-to-SQL pipeline.

These agents analyze the natural language question to extract:
- Tokens and compound terms
- Question type and classification
- Entities, attributes, and values
- Disambiguated intent
- Ambiguity detection and human-style guidance

Agent execution order:
1. Tokenizer - Tokenize the question
2. QuestionClassifier - Classify question type
3. EntityExtractor - Extract entities and values
4. IntentDisambiguator - Resolve obvious ambiguities
5. AmbiguityDetector - Detect critical ambiguities needing clarification
6. GuidanceProvider - Provide human-style guidance for ambiguous questions
"""

from .tokenizer import Tokenizer
from .question_classifier import QuestionClassifier
from .entity_extractor import EntityExtractor
from .intent_disambiguator import IntentDisambiguator
from .ambiguity_detector import AmbiguityDetector
from .guidance_provider import GuidanceProvider
from .clarity_verifier import ClarityVerifier

__all__ = [
    "Tokenizer",
    "QuestionClassifier",
    "EntityExtractor",
    "IntentDisambiguator",
    "AmbiguityDetector",
    "GuidanceProvider",
    "ClarityVerifier"
]
