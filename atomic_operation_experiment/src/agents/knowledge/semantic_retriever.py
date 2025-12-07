"""
Semantic Retriever Agent

Runtime agent that retrieves RELEVANT portions of the semantic ontology
based on the question's semantic content.

This solves the key retrieval problem:
- Question: "How many credit card withdrawals..."
- Traditional: Dumps entire ontology, hopes LLM finds VYBER KARTOU
- Semantic: Embeds question, finds "credit card withdrawal" → VYBER KARTOU

Key Features:
1. Embeds question at runtime
2. Semantic search against pre-computed ontology embeddings
3. Returns ONLY relevant value mappings
4. Provides join path recommendations based on question intent
5. Surfaces applicable business rules
"""

import json
import logging
import os
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None

from src.agents.base import StatelessAgent, AgentResponse
from src.config import Config


class SemanticRetriever(StatelessAgent):
    """
    Agent for semantic retrieval from the ontology.

    Unlike OntologyLoader which dumps everything, this agent:
    1. Analyzes the question semantically
    2. Retrieves only relevant value mappings
    3. Recommends correct join paths
    4. Surfaces applicable business rules
    """

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None,
        semantic_ontology_dir: str = None,
        embedding_model: str = "text-embedding-3-small",
        top_k_values: int = 10,
        top_k_rules: int = 3,
        similarity_threshold: float = 0.5
    ):
        """
        Initialize the semantic retriever.

        Args:
            config: Pipeline configuration
            logger: Optional logger
            semantic_ontology_dir: Directory containing semantic ontologies
            embedding_model: Model for runtime embeddings
            top_k_values: Number of values to retrieve
            top_k_rules: Number of business rules to retrieve
            similarity_threshold: Minimum similarity for retrieval
        """
        super().__init__(config=config, task_type="semantic_retriever", logger=logger)

        self.semantic_ontology_dir = semantic_ontology_dir or (
            config.pipeline.semantic_ontology_dir if config and hasattr(config.pipeline, 'semantic_ontology_dir')
            else "data/ontologies"
        )
        self.embedding_model = embedding_model
        self.top_k_values = top_k_values
        self.top_k_rules = top_k_rules
        self.similarity_threshold = similarity_threshold

        # Initialize OpenAI client
        api_key = config.openai_api_key if config else os.getenv("OPENAI_API_KEY")
        if OPENAI_AVAILABLE and api_key:
            self.client = OpenAI(api_key=api_key)
        else:
            self.client = None
            self.logger.warning("OpenAI not available - semantic retrieval will be limited")

        # Cache for loaded ontologies
        self._ontology_cache: Dict[str, Dict[str, Any]] = {}

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Retrieve semantically relevant ontology information.

        Expected state keys:
            - question: Natural language question
            - db_id: Database identifier

        Returns:
            AgentResponse with semantic_context data
        """
        error = self.validate_state_requirements(state, ["question", "db_id"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        question = state["question"]
        db_id = state["db_id"]
        evidence = state.get("evidence", "")

        try:
            semantic_context = self._retrieve_semantic_context(question, evidence, db_id)
            return AgentResponse(
                success=True,
                data={"semantic_context": semantic_context}
            )
        except Exception as e:
            self.logger.exception(f"Semantic retrieval failed for: {question[:50]}...")
            return AgentResponse(
                success=False,
                data={},
                error=f"Semantic retrieval failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"semantic_context": response.data.get("semantic_context", {})}
        return {}

    def _retrieve_semantic_context(
        self,
        question: str,
        evidence: str,
        db_id: str
    ) -> Dict[str, Any]:
        """
        Retrieve semantically relevant context.

        Args:
            question: Natural language question
            evidence: Any provided evidence/hints
            db_id: Database identifier

        Returns:
            Semantic context dictionary
        """
        # Load semantic ontology
        semantic_ontology = self._load_semantic_ontology(db_id)

        if not semantic_ontology:
            self.logger.warning(f"No semantic ontology found for {db_id}")
            return self._empty_context()

        # Combine question and evidence for embedding
        query_text = question
        if evidence:
            query_text = f"{question} {evidence}"

        # Get query embedding
        query_embedding = self._get_embedding(query_text)

        if not query_embedding:
            self.logger.warning("Failed to get query embedding")
            return self._empty_context()

        # Retrieve relevant values
        relevant_values = self._retrieve_values(
            query_embedding,
            semantic_ontology.get("semantic_values", [])
        )

        # Retrieve applicable business rules
        applicable_rules = self._retrieve_rules(
            query_embedding,
            semantic_ontology.get("business_rules", [])
        )

        # Recommend join paths
        join_recommendations = self._recommend_joins(
            query_embedding,
            semantic_ontology.get("join_semantics", [])
        )

        return {
            "relevant_values": relevant_values,
            "applicable_rules": applicable_rules,
            "join_recommendations": join_recommendations,
            "retrieval_method": "semantic_embedding"
        }

    def _load_semantic_ontology(self, db_id: str) -> Optional[Dict[str, Any]]:
        """Load semantic ontology from cache or disk."""
        if db_id in self._ontology_cache:
            return self._ontology_cache[db_id]

        ontology_path = Path(self.semantic_ontology_dir) / f"{db_id}_semantic_ontology.json"

        if not ontology_path.exists():
            # Fall back to regular ontology path
            ontology_path = Path(self.semantic_ontology_dir) / f"{db_id}_ontology.json"
            if not ontology_path.exists():
                return None

        with open(ontology_path, 'r', encoding='utf-8') as f:
            ontology = json.load(f)

        self._ontology_cache[db_id] = ontology
        return ontology

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        """Get embedding for text."""
        if not self.client:
            return None

        try:
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            self.logger.warning(f"Failed to get embedding: {e}")
            return None

    def _cosine_similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """Calculate cosine similarity between two embeddings."""
        if not embedding1 or not embedding2:
            return 0.0

        if np is None:
            # Fallback: simple dot product without numpy
            dot = sum(a * b for a, b in zip(embedding1, embedding2))
            norm1 = sum(a * a for a in embedding1) ** 0.5
            norm2 = sum(b * b for b in embedding2) ** 0.5
            if norm1 == 0 or norm2 == 0:
                return 0.0
            return dot / (norm1 * norm2)

        a = np.array(embedding1)
        b = np.array(embedding2)

        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _retrieve_values(
        self,
        query_embedding: List[float],
        semantic_values: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Retrieve semantically similar values."""
        scored_values = []

        for value in semantic_values:
            value_embedding = value.get("embedding", [])
            if not value_embedding:
                continue

            similarity = self._cosine_similarity(query_embedding, value_embedding)

            if similarity >= self.similarity_threshold:
                scored_values.append({
                    "column": value["column"],
                    "db_value": value["db_value"],
                    "meaning": value["meaning"],
                    "aliases": value.get("aliases", []),
                    "similarity": similarity,
                    "category": value.get("category", "value")
                })

        # Sort by similarity and take top_k
        scored_values.sort(key=lambda x: x["similarity"], reverse=True)
        return scored_values[:self.top_k_values]

    def _retrieve_rules(
        self,
        query_embedding: List[float],
        business_rules: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Retrieve applicable business rules."""
        scored_rules = []

        for rule in business_rules:
            rule_embedding = rule.get("embedding", [])
            if not rule_embedding:
                continue

            similarity = self._cosine_similarity(query_embedding, rule_embedding)

            if similarity >= self.similarity_threshold:
                scored_rules.append({
                    "rule_id": rule["rule_id"],
                    "rule": rule["rule"],
                    "keywords": rule.get("keywords", []),
                    "sql_pattern": rule.get("sql_pattern"),
                    "column": rule.get("column"),
                    "similarity": similarity
                })

        # Sort by similarity and take top_k
        scored_rules.sort(key=lambda x: x["similarity"], reverse=True)
        return scored_rules[:self.top_k_rules]

    def _recommend_joins(
        self,
        query_embedding: List[float],
        join_semantics: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Recommend join paths based on question semantics."""
        recommendations = []

        for join in join_semantics:
            join_embedding = join.get("embedding", [])
            if not join_embedding:
                continue

            similarity = self._cosine_similarity(query_embedding, join_embedding)

            if similarity >= self.similarity_threshold:
                recommendations.append({
                    "table": join["table"],
                    "column": join["column"],
                    "target_table": join["target_table"],
                    "meaning": join["meaning"],
                    "use_when": join.get("use_when", []),
                    "avoid_when": join.get("avoid_when", []),
                    "similarity": similarity
                })

        # Sort by similarity
        recommendations.sort(key=lambda x: x["similarity"], reverse=True)
        return recommendations

    def _empty_context(self) -> Dict[str, Any]:
        """Return empty semantic context."""
        return {
            "relevant_values": [],
            "applicable_rules": [],
            "join_recommendations": [],
            "retrieval_method": "none"
        }

    def format_semantic_context_for_prompt(
        self,
        semantic_context: Dict[str, Any]
    ) -> str:
        """
        Format semantic context for LLM prompts.

        Args:
            semantic_context: Retrieved semantic context

        Returns:
            Formatted string for prompt
        """
        lines = ["SEMANTIC CONTEXT (retrieved based on question meaning):"]

        # Value mappings
        values = semantic_context.get("relevant_values", [])
        if values:
            lines.append("\n**RELEVANT VALUE MAPPINGS** (use these exact database values):")
            for v in values:
                aliases = ", ".join(v.get("aliases", [])[:3])
                lines.append(
                    f"  - \"{v['meaning']}\" → {v['column']} = '{v['db_value']}'"
                    f"\n    (aliases: {aliases})"
                )

        # Business rules
        rules = semantic_context.get("applicable_rules", [])
        if rules:
            lines.append("\n**APPLICABLE BUSINESS RULES** (follow these patterns):")
            for r in rules:
                lines.append(f"  - {r['rule']}")
                if r.get("sql_pattern"):
                    lines.append(f"    SQL: {r['sql_pattern']}")
                if r.get("column"):
                    lines.append(f"    Column: {r['column']}")

        # Join recommendations
        joins = semantic_context.get("join_recommendations", [])
        if joins:
            lines.append("\n**JOIN PATH RECOMMENDATIONS** (use correct paths):")
            for j in joins:
                lines.append(
                    f"  - {j['table']}.{j['column']} → {j['target_table']}"
                    f"\n    Meaning: {j['meaning']}"
                )
                if j.get("use_when"):
                    lines.append(f"    Use when: {', '.join(j['use_when'][:3])}")

        if not values and not rules and not joins:
            lines.append("  No specific semantic context retrieved for this question.")

        return "\n".join(lines)


class HybridRetriever(StatelessAgent):
    """
    Combines semantic retrieval with traditional ontology loading.

    Uses semantic retrieval for precise matching while keeping
    full ontology available as fallback.
    """

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None,
        **kwargs
    ):
        """Initialize hybrid retriever."""
        super().__init__(config=config, task_type="hybrid_retriever", logger=logger)
        self.semantic_retriever = SemanticRetriever(config=config, logger=logger, **kwargs)

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Perform hybrid retrieval.

        Combines:
        1. Semantic retrieval (precise, relevant)
        2. Full ontology (complete, fallback)

        Returns:
            AgentResponse with enhanced retrieval data
        """
        # Get semantic context
        semantic_response = self.semantic_retriever.process(state)

        if not semantic_response.success:
            return semantic_response

        semantic_context = semantic_response.data.get("semantic_context", {})

        # Merge with existing ontology if available
        existing_ontology = state.get("ontology", {})

        # Create enhanced context
        enhanced_context = {
            "semantic_context": semantic_context,
            "full_ontology_available": bool(existing_ontology),
            "retrieval_mode": "hybrid"
        }

        return AgentResponse(
            success=True,
            data={"enhanced_retrieval": enhanced_context}
        )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            data = response.data.get("enhanced_retrieval", {})
            return {
                "semantic_context": data.get("semantic_context", {}),
                "retrieval_mode": data.get("retrieval_mode", "none")
            }
        return {}
