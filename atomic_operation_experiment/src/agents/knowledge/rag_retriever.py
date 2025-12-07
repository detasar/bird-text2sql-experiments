"""
RAG Retriever Agent

Retrieves similar examples from the RAG vector store.
Uses semantic search to find:
- Similar questions from the same domain
- Similar questions from other domains (for pattern transfer)
- SQL patterns that match the question structure
"""

import json
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path

from src.agents.base import StatelessAgent, AgentResponse
from src.config import Config
from src.knowledge_builders.rag_builder import RAGBuilder


class RAGRetriever(StatelessAgent):
    """
    Agent for retrieving similar examples from RAG store.

    Uses the pre-built RAG vector store to find:
    1. Questions similar to the input
    2. SQL patterns that might apply
    3. Cross-domain examples for pattern transfer
    """

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None,
        vector_store_dir: str = None,
        top_k: int = None
    ):
        """
        Initialize the RAG retriever.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
            vector_store_dir: Directory containing vector stores
            top_k: Number of examples to retrieve
        """
        super().__init__(config=config, task_type="rag_retriever", logger=logger)
        self.vector_store_dir = vector_store_dir or (
            config.pipeline.vector_store_dir if config else "data/vector_stores"
        )
        self.top_k = top_k or (
            config.pipeline.rag_top_k if config else 5
        )

        # Cache for loaded RAG builders
        self._rag_cache: Dict[str, RAGBuilder] = {}

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Retrieve similar examples from RAG store.

        Expected state keys:
            - question: The natural language question
            - db_id: Database identifier

        Returns:
            AgentResponse with rag_examples data
        """
        # Validate required state
        error = self.validate_state_requirements(state, ["question", "db_id"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        question = state["question"]
        db_id = state["db_id"]

        try:
            rag_result = self._retrieve_examples(question, db_id)
            return AgentResponse(
                success=True,
                data={"rag_examples": rag_result}
            )
        except Exception as e:
            self.logger.exception(f"Failed to retrieve RAG examples for: {question[:50]}...")
            return AgentResponse(
                success=False,
                data={},
                error=f"RAG retrieval failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"rag_examples": response.data.get("rag_examples", {})}
        return {}

    def _get_rag_builder(self, db_id: str) -> Optional[RAGBuilder]:
        """
        Get or load RAG builder for a database.

        Args:
            db_id: Database identifier

        Returns:
            RAGBuilder instance or None
        """
        if db_id in self._rag_cache:
            return self._rag_cache[db_id]

        rag_path = Path(self.vector_store_dir) / f"{db_id}_rag"

        # Try to load existing RAG store
        try:
            rag_builder = RAGBuilder(cache_dir=self.vector_store_dir)
            rag_builder.load(f"{db_id}_rag")
            self._rag_cache[db_id] = rag_builder
            return rag_builder
        except Exception as e:
            self.logger.warning(f"Could not load RAG store for {db_id}: {e}")

        # Try general store
        try:
            general_path = Path(self.vector_store_dir) / "general_rag"
            if general_path.exists():
                rag_builder = RAGBuilder(cache_dir=self.vector_store_dir)
                rag_builder.load("general_rag")
                self._rag_cache["general"] = rag_builder
                return rag_builder
        except Exception as e:
            self.logger.warning(f"Could not load general RAG store: {e}")

        return None

    def _retrieve_examples(self, question: str, db_id: str) -> Dict[str, Any]:
        """
        Retrieve similar examples from RAG store.

        Args:
            question: Natural language question
            db_id: Database identifier

        Returns:
            Dictionary with examples and patterns
        """
        rag_builder = self._get_rag_builder(db_id)

        if not rag_builder:
            self.logger.warning(f"No RAG store available for {db_id}")
            return {
                "examples": [],
                "patterns_identified": [],
                "retrieval_method": "none"
            }

        # Retrieve examples
        examples = rag_builder.search(
            question=question,
            db_id=db_id,
            top_k=self.top_k
        )

        # Convert to standard format
        formatted_examples = []
        patterns_identified = set()

        for example in examples:
            # RAGSearchResult is a dataclass, access attributes directly
            formatted = {
                "question": example.question,
                "sql": example.sql,
                "db_id": example.db_id,
                "similarity_score": example.similarity_score,
                "same_domain": example.same_domain
            }
            formatted_examples.append(formatted)

            # Extract patterns from SQL
            sql_patterns = self._extract_sql_patterns(example.sql)
            patterns_identified.update(sql_patterns)

            # Add patterns from the example itself
            if example.patterns:
                patterns_identified.update(example.patterns)

        # Also do cross-domain retrieval if we have few same-domain results
        same_domain_count = sum(1 for ex in formatted_examples if ex["same_domain"])
        if same_domain_count < 3:
            cross_domain = self._retrieve_cross_domain(question, db_id, rag_builder)
            formatted_examples.extend(cross_domain)

        # Sort by relevance (same domain first, then by score)
        formatted_examples.sort(
            key=lambda x: (not x["same_domain"], -x["similarity_score"])
        )

        # Limit to top_k
        formatted_examples = formatted_examples[:self.top_k]

        return {
            "examples": formatted_examples,
            "patterns_identified": list(patterns_identified),
            "retrieval_method": "vector" if rag_builder._vector_store else "keyword"
        }

    def _retrieve_cross_domain(
        self,
        question: str,
        db_id: str,
        rag_builder: RAGBuilder
    ) -> List[Dict[str, Any]]:
        """
        Retrieve examples from other domains for pattern transfer.

        Args:
            question: Natural language question
            db_id: Current database ID
            rag_builder: RAG builder instance

        Returns:
            List of cross-domain examples
        """
        # Retrieve without domain filter
        all_examples = rag_builder.search(
            question=question,
            db_id=None,  # No domain filter
            top_k=self.top_k
        )

        cross_domain = []
        for example in all_examples:
            # RAGSearchResult is a dataclass, access attributes directly
            if example.db_id != db_id:
                cross_domain.append({
                    "question": example.question,
                    "sql": example.sql,
                    "db_id": example.db_id,
                    "similarity_score": example.similarity_score * 0.8,  # Discount cross-domain
                    "same_domain": False
                })

        return cross_domain[:3]  # Limit cross-domain examples

    def _extract_sql_patterns(self, sql: str) -> List[str]:
        """
        Extract SQL patterns from a SQL query.

        Args:
            sql: SQL query string

        Returns:
            List of identified patterns
        """
        patterns = []
        sql_upper = sql.upper()

        # Aggregation patterns
        if "COUNT(" in sql_upper:
            patterns.append("COUNT_AGGREGATION")
        if "SUM(" in sql_upper:
            patterns.append("SUM_AGGREGATION")
        if "AVG(" in sql_upper:
            patterns.append("AVG_AGGREGATION")
        if "MAX(" in sql_upper:
            patterns.append("MAX_AGGREGATION")
        if "MIN(" in sql_upper:
            patterns.append("MIN_AGGREGATION")

        # Join patterns
        if "JOIN" in sql_upper:
            if "LEFT JOIN" in sql_upper:
                patterns.append("LEFT_JOIN")
            elif "RIGHT JOIN" in sql_upper:
                patterns.append("RIGHT_JOIN")
            elif "INNER JOIN" in sql_upper or "JOIN" in sql_upper:
                patterns.append("INNER_JOIN")

        # Subquery patterns
        if sql_upper.count("SELECT") > 1:
            patterns.append("SUBQUERY")
            if "IN (" in sql_upper and "SELECT" in sql_upper:
                patterns.append("IN_SUBQUERY")
            if "EXISTS" in sql_upper:
                patterns.append("EXISTS_SUBQUERY")

        # Grouping patterns
        if "GROUP BY" in sql_upper:
            patterns.append("GROUP_BY")
        if "HAVING" in sql_upper:
            patterns.append("HAVING")

        # Ordering and limiting
        if "ORDER BY" in sql_upper:
            patterns.append("ORDER_BY")
            if "DESC" in sql_upper:
                patterns.append("DESC_ORDER")
        if "LIMIT" in sql_upper:
            patterns.append("LIMIT")

        # Filtering patterns
        if "WHERE" in sql_upper:
            patterns.append("WHERE_FILTER")
            if "LIKE" in sql_upper:
                patterns.append("LIKE_FILTER")
            if "BETWEEN" in sql_upper:
                patterns.append("BETWEEN_FILTER")
            if " IN " in sql_upper:
                patterns.append("IN_FILTER")
            if " OR " in sql_upper:
                patterns.append("OR_CONDITION")
            if " AND " in sql_upper:
                patterns.append("AND_CONDITION")

        # Date patterns
        if any(d in sql_upper for d in ["DATE", "STRFTIME", "YEAR", "MONTH", "DAY"]):
            patterns.append("DATE_OPERATION")

        # String patterns
        if any(s in sql_upper for s in ["SUBSTR", "CONCAT", "UPPER", "LOWER", "LENGTH"]):
            patterns.append("STRING_OPERATION")

        # Distinct
        if "DISTINCT" in sql_upper:
            patterns.append("DISTINCT")

        # CASE
        if "CASE" in sql_upper:
            patterns.append("CASE_EXPRESSION")

        # UNION
        if "UNION" in sql_upper:
            patterns.append("UNION")

        return patterns

    def format_rag_for_prompt(
        self,
        rag_examples: Dict[str, Any],
        include_sql: bool = True
    ) -> str:
        """
        Format RAG results for LLM prompts.

        Args:
            rag_examples: RAG retrieval results
            include_sql: Whether to include full SQL in output

        Returns:
            Formatted string for prompt
        """
        examples = rag_examples.get("examples", [])
        patterns = rag_examples.get("patterns_identified", [])

        if not examples:
            return "No similar examples found in knowledge base."

        lines = ["SIMILAR EXAMPLES FROM KNOWLEDGE BASE:"]

        # Group by same domain / cross domain
        same_domain = [ex for ex in examples if ex.get("same_domain")]
        cross_domain = [ex for ex in examples if not ex.get("same_domain")]

        if same_domain:
            lines.append("\nSAME DOMAIN EXAMPLES:")
            for i, ex in enumerate(same_domain[:3], 1):
                lines.append(f"\n  Example {i} (score: {ex['similarity_score']:.2f}):")
                lines.append(f"  Q: {ex['question']}")
                if include_sql:
                    sql_formatted = ex['sql'].replace('\n', '\n     ')
                    lines.append(f"  SQL: {sql_formatted}")

        if cross_domain:
            lines.append("\nCROSS-DOMAIN EXAMPLES (for pattern reference):")
            for i, ex in enumerate(cross_domain[:2], 1):
                lines.append(f"\n  Example {i} (domain: {ex['db_id']}, score: {ex['similarity_score']:.2f}):")
                lines.append(f"  Q: {ex['question']}")
                if include_sql:
                    sql_formatted = ex['sql'].replace('\n', '\n     ')
                    lines.append(f"  SQL: {sql_formatted}")

        if patterns:
            lines.append(f"\nIDENTIFIED SQL PATTERNS: {', '.join(patterns[:10])}")

        return "\n".join(lines)

    def get_pattern_templates(self, patterns: List[str]) -> Dict[str, str]:
        """
        Get SQL templates for identified patterns.

        Args:
            patterns: List of pattern names

        Returns:
            Dictionary of pattern name to SQL template
        """
        templates = {
            "COUNT_AGGREGATION": "SELECT COUNT(*) FROM table WHERE ...",
            "SUM_AGGREGATION": "SELECT SUM(column) FROM table WHERE ...",
            "AVG_AGGREGATION": "SELECT AVG(column) FROM table WHERE ...",
            "GROUP_BY": "SELECT column, AGG(column) FROM table GROUP BY column",
            "HAVING": "SELECT column, AGG(column) FROM table GROUP BY column HAVING AGG(column) > value",
            "LEFT_JOIN": "SELECT ... FROM table1 LEFT JOIN table2 ON table1.col = table2.col",
            "INNER_JOIN": "SELECT ... FROM table1 INNER JOIN table2 ON table1.col = table2.col",
            "IN_SUBQUERY": "SELECT ... FROM table WHERE column IN (SELECT column FROM ...)",
            "EXISTS_SUBQUERY": "SELECT ... FROM table WHERE EXISTS (SELECT 1 FROM ...)",
            "ORDER_BY": "SELECT ... FROM table ORDER BY column [ASC|DESC]",
            "LIMIT": "SELECT ... FROM table LIMIT n",
            "CASE_EXPRESSION": "SELECT CASE WHEN condition THEN value ELSE value END FROM ...",
        }

        return {p: templates[p] for p in patterns if p in templates}
