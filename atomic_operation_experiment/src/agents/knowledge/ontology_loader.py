"""
Ontology Loader Agent

Loads domain ontology from pre-built ontology files.
The ontology contains:
- Value mappings (natural language -> database values)
- Column meanings
- Join patterns
- Business rules
- Compound terms
"""

import json
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

from src.agents.base import StatelessAgent, AgentResponse
from src.config import Config


class OntologyLoader(StatelessAgent):
    """
    Agent for loading domain ontology from files.

    Ontologies are pre-built using the OntologyGenerator from training data.
    This agent loads them at runtime for query processing.
    """

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None,
        ontology_dir: str = None
    ):
        """
        Initialize the ontology loader.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
            ontology_dir: Directory containing ontology files
        """
        super().__init__(config=config, task_type="ontology_loader", logger=logger)
        self.ontology_dir = ontology_dir or (
            config.pipeline.ontology_dir if config else "data/ontologies"
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Load ontology for the database.

        Expected state keys:
            - db_id: Database identifier

        Returns:
            AgentResponse with ontology data
        """
        # Validate required state
        error = self.validate_state_requirements(state, ["db_id"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        db_id = state["db_id"]
        ontology_dir = state.get("ontology_dir", self.ontology_dir)

        try:
            ontology = self._load_ontology(db_id, ontology_dir)
            return AgentResponse(
                success=True,
                data={"ontology": ontology}
            )
        except Exception as e:
            self.logger.exception(f"Failed to load ontology for {db_id}")
            return AgentResponse(
                success=False,
                data={},
                error=f"Ontology loading failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"ontology": response.data.get("ontology", {})}
        return {}

    def _load_ontology(self, db_id: str, ontology_dir: str) -> Dict[str, Any]:
        """
        Load ontology from file.

        Args:
            db_id: Database identifier
            ontology_dir: Directory containing ontology files

        Returns:
            Ontology dictionary
        """
        ontology_path = Path(ontology_dir) / f"{db_id}_ontology.json"

        if not ontology_path.exists():
            self.logger.warning(f"Ontology file not found: {ontology_path}")
            return self._create_empty_ontology()

        with open(ontology_path, 'r', encoding='utf-8') as f:
            raw_ontology = json.load(f)

        # Validate and normalize the ontology structure
        return self._normalize_ontology(raw_ontology)

    def _create_empty_ontology(self) -> Dict[str, Any]:
        """Create an empty ontology structure."""
        return {
            "status": "NOT_FOUND",
            "value_mappings": {},
            "column_meanings": {},
            "join_patterns": [],
            "business_rules": [],
            "compound_terms": []
        }

    def _normalize_ontology(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize ontology to expected structure.

        Args:
            raw: Raw ontology from file

        Returns:
            Normalized ontology dictionary
        """
        # Handle both flat and nested structures
        value_mappings = raw.get("value_mappings", {})

        # Normalize value mappings to consistent format
        # Expected: {column: {natural_term: db_value}}
        normalized_mappings = {}
        for key, value in value_mappings.items():
            if isinstance(value, dict):
                # Already in correct format
                normalized_mappings[key] = value
            elif isinstance(value, list):
                # Convert list to dict
                normalized_mappings[key] = {str(v): v for v in value}

        return {
            "status": "LOADED",
            "value_mappings": normalized_mappings,
            "column_meanings": raw.get("column_meanings", {}),
            "join_patterns": raw.get("join_patterns", []),
            "business_rules": raw.get("business_rules", []),
            "compound_terms": raw.get("compound_terms", [])
        }

    def lookup_value_mapping(
        self,
        ontology: Dict[str, Any],
        natural_value: str,
        column: str = None
    ) -> Optional[Dict[str, Any]]:
        """
        Look up a value mapping in the ontology.

        Args:
            ontology: Loaded ontology
            natural_value: Natural language value to look up
            column: Optional specific column to search

        Returns:
            Mapping dict with column, db_value, and confidence, or None
        """
        natural_lower = natural_value.lower().strip()
        value_mappings = ontology.get("value_mappings", {})

        # Search specific column first if provided
        if column and column in value_mappings:
            for natural, db_value in value_mappings[column].items():
                if natural.lower() == natural_lower:
                    return {
                        "column": column,
                        "natural_value": natural_value,
                        "db_value": db_value,
                        "confidence": 1.0,
                        "source": "ontology_exact"
                    }

        # Search all columns
        matches = []
        for col, mappings in value_mappings.items():
            if column and col != column:
                continue

            for natural, db_value in mappings.items():
                natural_l = natural.lower()

                # Exact match
                if natural_l == natural_lower:
                    matches.append({
                        "column": col,
                        "natural_value": natural,
                        "db_value": db_value,
                        "confidence": 1.0,
                        "source": "ontology_exact"
                    })

                # Partial match (natural value contains query)
                elif natural_lower in natural_l or natural_l in natural_lower:
                    matches.append({
                        "column": col,
                        "natural_value": natural,
                        "db_value": db_value,
                        "confidence": 0.8,
                        "source": "ontology_partial"
                    })

        if matches:
            # Return best match by confidence
            matches.sort(key=lambda x: x["confidence"], reverse=True)
            return matches[0]

        return None

    def lookup_column_meaning(
        self,
        ontology: Dict[str, Any],
        table: str,
        column: str
    ) -> Optional[str]:
        """
        Look up the meaning of a column.

        Args:
            ontology: Loaded ontology
            table: Table name
            column: Column name

        Returns:
            Column meaning or None
        """
        column_meanings = ontology.get("column_meanings", {})

        # Try table.column format
        full_name = f"{table}.{column}"
        if full_name in column_meanings:
            return column_meanings[full_name]

        # Try just column name
        if column in column_meanings:
            return column_meanings[column]

        return None

    def get_join_pattern(
        self,
        ontology: Dict[str, Any],
        table1: str,
        table2: str
    ) -> Optional[Dict[str, Any]]:
        """
        Get the join pattern between two tables.

        Args:
            ontology: Loaded ontology
            table1: First table
            table2: Second table

        Returns:
            Join pattern dict or None
        """
        join_patterns = ontology.get("join_patterns", [])

        for pattern in join_patterns:
            tables = pattern.get("tables", [])
            if set([table1, table2]).issubset(set(tables)):
                return pattern

        return None

    def get_compound_terms(self, ontology: Dict[str, Any]) -> List[str]:
        """
        Get list of compound terms that should be kept together.

        Args:
            ontology: Loaded ontology

        Returns:
            List of compound terms
        """
        return ontology.get("compound_terms", [])

    def format_ontology_for_prompt(self, ontology: Dict[str, Any]) -> str:
        """
        Format ontology into a string suitable for LLM prompts.

        Args:
            ontology: Ontology dictionary

        Returns:
            Formatted ontology string
        """
        if ontology.get("status") == "NOT_FOUND":
            return "No domain ontology available."

        lines = ["DOMAIN ONTOLOGY:"]

        # Value mappings
        value_mappings = ontology.get("value_mappings", {})
        if value_mappings:
            lines.append("\nVALUE MAPPINGS (natural language -> database value):")
            for column, mappings in value_mappings.items():
                if mappings:
                    lines.append(f"  Column: {column}")
                    for natural, db_value in list(mappings.items())[:10]:
                        lines.append(f"    '{natural}' -> '{db_value}'")

        # Column meanings
        column_meanings = ontology.get("column_meanings", {})
        if column_meanings:
            lines.append("\nCOLUMN MEANINGS:")
            for col, meaning in list(column_meanings.items())[:20]:
                lines.append(f"  {col}: {meaning}")

        # Join patterns
        join_patterns = ontology.get("join_patterns", [])
        if join_patterns:
            lines.append("\nCOMMON JOIN PATTERNS:")
            for pattern in join_patterns[:5]:
                tables = pattern.get("tables", [])
                condition = pattern.get("condition", "")
                lines.append(f"  {' -> '.join(tables)}: {condition}")

        # Compound terms
        compound_terms = ontology.get("compound_terms", [])
        if compound_terms:
            lines.append("\nCOMPOUND TERMS (keep together):")
            lines.append(f"  {', '.join(compound_terms[:20])}")

        return "\n".join(lines)

    def merge_ontologies(self, base: Dict[str, Any], additional: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge two ontologies, with additional overriding base on conflicts.

        Args:
            base: Base ontology
            additional: Additional ontology to merge

        Returns:
            Merged ontology
        """
        merged = {
            "status": "LOADED",
            "value_mappings": {**base.get("value_mappings", {}), **additional.get("value_mappings", {})},
            "column_meanings": {**base.get("column_meanings", {}), **additional.get("column_meanings", {})},
            "join_patterns": base.get("join_patterns", []) + additional.get("join_patterns", []),
            "business_rules": base.get("business_rules", []) + additional.get("business_rules", []),
            "compound_terms": list(set(
                base.get("compound_terms", []) + additional.get("compound_terms", [])
            ))
        }

        # Deduplicate join patterns
        seen_joins = set()
        unique_joins = []
        for pattern in merged["join_patterns"]:
            key = tuple(sorted(pattern.get("tables", [])))
            if key not in seen_joins:
                seen_joins.add(key)
                unique_joins.append(pattern)
        merged["join_patterns"] = unique_joins

        return merged
