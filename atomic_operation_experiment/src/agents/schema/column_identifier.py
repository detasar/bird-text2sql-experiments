"""
Column Identifier Agent

Maps extracted attributes to database columns.
Uses:
- Exact name matching
- Semantic similarity
- Domain context column meanings
- Table-scoped search
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from difflib import SequenceMatcher

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class ColumnIdentifier(LLMAgent):
    """
    Agent for mapping attributes to database columns.

    Uses multiple strategies:
    1. Exact match within identified tables
    2. Semantic similarity
    3. Column meaning from ontology
    4. LLM for complex cases
    """

    SYSTEM_PROMPT = """You are a column identifier for text-to-SQL conversion.
Your task is to map natural language attributes to database columns.

For each attribute, determine:
1. Which column it maps to
2. Which table the column belongs to
3. The confidence level
4. Whether it's for SELECT, WHERE, GROUP BY, or ORDER BY

Consider:
- Column names may differ from attribute names (e.g., "balance" → "account_balance")
- Some attributes may require calculations (e.g., "age" may need DATE calculation)
- Use table context to narrow down column choices
- Some columns have semantic meanings from the ontology

Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "column_mappings": [
    {
      "attribute": "extracted attribute",
      "column": "column_name",
      "table": "table_name",
      "confidence": 0.0-1.0,
      "mapping_source": "exact|semantic|ontology|context",
      "usage": "select|filter|group|order",
      "needs_calculation": false,
      "calculation_hint": null
    }
  ],
  "unmapped_attributes": ["attributes that couldn't be mapped"],
  "additional_columns_needed": ["columns needed for joins or calculations"]
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the column identifier.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="column_identifier",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Identify columns for extracted attributes.

        Expected state keys:
            - extracted_entities: From EntityExtractor
            - table_mappings: From TableIdentifier
            - DOMAIN_CONTEXT: Domain knowledge

        Returns:
            AgentResponse with column_mappings data
        """
        # Validate required state
        required = ["extracted_entities", "DOMAIN_CONTEXT"]
        error = self.validate_state_requirements(state, required)
        if error:
            return AgentResponse(success=False, data={}, error=error)

        try:
            # Rule-based mapping first
            rule_mappings = self._rule_based_identify(state)

            # Check if all attributes are mapped with high confidence
            all_mapped = all(
                m.get("confidence", 0) >= 0.8
                for m in rule_mappings.get("column_mappings", [])
            )

            if all_mapped and not rule_mappings.get("unmapped_attributes"):
                return AgentResponse(
                    success=True,
                    data={"column_mappings": rule_mappings}
                )

            # Use LLM for complex cases
            llm_mappings = self._llm_identify(state, rule_mappings)

            # Merge results
            merged = self._merge_mappings(rule_mappings, llm_mappings)

            return AgentResponse(
                success=True,
                data={"column_mappings": merged}
            )

        except Exception as e:
            self.logger.exception("Failed to identify columns")
            return AgentResponse(
                success=False,
                data={},
                error=f"Column identification failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"column_mappings": response.data.get("column_mappings", {})}
        return {}

    def _rule_based_identify(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Rule-based column identification.

        Args:
            state: Current state

        Returns:
            Mapping result
        """
        extracted = state.get("extracted_entities", {})
        table_mappings_data = state.get("table_mappings", {})
        domain_context = state.get("DOMAIN_CONTEXT", {})

        attributes = extracted.get("attributes", [])
        columns = domain_context.get("columns", {})
        tables = domain_context.get("tables", {})

        # Get mapped tables
        mapped_tables = set()
        table_mappings = table_mappings_data.get("table_mappings", [])
        for tm in table_mappings:
            mapped_tables.add(tm.get("table", ""))

        # Add implied tables
        implied = table_mappings_data.get("implied_tables", [])
        mapped_tables.update(implied)

        mappings = []
        unmapped = []
        additional_needed = set()

        for attr in attributes:
            attr_text = attr.get("text", "")
            attr_lower = attr_text.lower()
            attr_type = attr.get("attr_type", "filter")
            entity_ref = attr.get("entity_ref")

            best_match = None
            best_confidence = 0
            best_source = None
            best_table = None

            # Determine which tables to search
            search_tables = mapped_tables.copy()
            if entity_ref:
                # Find table for the entity reference
                for tm in table_mappings:
                    if tm.get("entity", "").lower() == entity_ref.lower():
                        search_tables = {tm.get("table")}
                        break

            # If attribute already has column match from extraction
            if "column_match" in attr:
                col_full = attr["column_match"]
                if "." in col_full:
                    table, col = col_full.split(".", 1)
                    best_match = col
                    best_table = table
                    best_confidence = 0.9
                    best_source = "context"

            # Search columns in relevant tables
            if not best_match:
                for col_full, col_info in columns.items():
                    table, col = col_full.split(".", 1)

                    # Skip if not in search tables (unless search_tables is empty)
                    if search_tables and table not in search_tables:
                        continue

                    col_lower = col.lower()

                    # 1. Exact match
                    if col_lower == attr_lower:
                        best_match = col
                        best_table = table
                        best_confidence = 1.0
                        best_source = "exact"
                        break

                    # 2. Contains match
                    if attr_lower in col_lower or col_lower in attr_lower:
                        similarity = self._calculate_similarity(attr_lower, col_lower)
                        if similarity > best_confidence:
                            best_match = col
                            best_table = table
                            best_confidence = similarity
                            best_source = "semantic"

                    # 3. Check column meaning from ontology
                    meaning = col_info.get("meaning", "").lower()
                    if meaning and attr_lower in meaning:
                        if best_confidence < 0.8:
                            best_match = col
                            best_table = table
                            best_confidence = 0.85
                            best_source = "ontology"

            # 4. Search all tables if not found in relevant ones
            if not best_match and search_tables:
                for col_full, col_info in columns.items():
                    table, col = col_full.split(".", 1)
                    col_lower = col.lower()

                    if col_lower == attr_lower:
                        best_match = col
                        best_table = table
                        best_confidence = 0.7  # Lower confidence for out-of-scope match
                        best_source = "semantic"
                        additional_needed.add(table)
                        break

            if best_match:
                # Determine usage
                usage = self._determine_usage(attr_type, best_match, state)

                mappings.append({
                    "attribute": attr_text,
                    "column": best_match,
                    "table": best_table,
                    "confidence": best_confidence,
                    "mapping_source": best_source,
                    "usage": usage,
                    "needs_calculation": False,
                    "calculation_hint": None
                })
            else:
                unmapped.append(attr_text)

        return {
            "column_mappings": mappings,
            "unmapped_attributes": unmapped,
            "additional_columns_needed": list(additional_needed)
        }

    def _calculate_similarity(self, s1: str, s2: str) -> float:
        """Calculate string similarity."""
        return SequenceMatcher(None, s1, s2).ratio()

    def _determine_usage(
        self,
        attr_type: str,
        column: str,
        state: Dict[str, Any]
    ) -> str:
        """
        Determine how a column will be used.

        Args:
            attr_type: Attribute type from extraction
            column: Column name
            state: Current state

        Returns:
            Usage type: select, filter, group, order
        """
        question_type = state.get("question_type", {})
        agg_scope = question_type.get("aggregation_scope", "NONE")

        if attr_type == "filter":
            return "filter"
        elif attr_type == "group":
            return "group"
        elif attr_type == "select":
            return "select"
        else:
            # Infer from context
            if agg_scope == "GROUPED":
                # Could be group or select
                return "select"
            return "select"

    def _llm_identify(
        self,
        state: Dict[str, Any],
        rule_mappings: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        LLM-based column identification.

        Args:
            state: Current state
            rule_mappings: Rule-based results

        Returns:
            LLM mapping result
        """
        extracted = state.get("extracted_entities", {})
        domain_context = state.get("DOMAIN_CONTEXT", {})
        question = state.get("question", "")
        table_mappings_data = state.get("table_mappings", {})

        # Build context
        context_parts = [f"Question: {question}"]

        # Add attributes to map
        attributes = extracted.get("attributes", [])
        context_parts.append(f"\nAttributes to map: {', '.join(a.get('text', '') for a in attributes)}")

        # Add unmapped
        unmapped = rule_mappings.get("unmapped_attributes", [])
        if unmapped:
            context_parts.append(f"Unmapped attributes: {', '.join(unmapped)}")

        # Add low-confidence mappings
        low_conf = [m for m in rule_mappings.get("column_mappings", []) if m.get("confidence", 0) < 0.8]
        if low_conf:
            low_str = ", ".join(f"{m['attribute']} → {m['table']}.{m['column']}" for m in low_conf)
            context_parts.append(f"Low confidence mappings: {low_str}")

        # Add identified tables
        table_mappings = table_mappings_data.get("table_mappings", [])
        if table_mappings:
            tables_str = ", ".join(f"{m['entity']} → {m['table']}" for m in table_mappings)
            context_parts.append(f"\nTable mappings: {tables_str}")

        # Add relevant columns
        context_parts.append("\nAvailable columns:")
        columns = domain_context.get("columns", {})
        mapped_tables = {m.get("table") for m in table_mappings}
        mapped_tables.update(table_mappings_data.get("implied_tables", []))

        for col_full, col_info in columns.items():
            table, col = col_full.split(".", 1)
            if not mapped_tables or table in mapped_tables:
                meaning = col_info.get("meaning", "")
                type_str = col_info.get("type", "")
                meaning_str = f" - {meaning}" if meaning else ""
                context_parts.append(f"  - {table}.{col} ({type_str}){meaning_str}")

        # Add question type context
        question_type = state.get("question_type", {})
        if question_type:
            context_parts.append(f"\nQuestion type: {question_type.get('question_type', 'unknown')}")

        user_prompt = f"""{chr(10).join(context_parts)}

Map the attributes to database columns. Focus on unmapped or low-confidence attributes.
Consider column meanings and types.

Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        response = self.call_llm_json(
            messages=self.create_messages(user_prompt),
            model=self.default_model
        )

        return response.get("parsed", {"column_mappings": [], "unmapped_attributes": [], "additional_columns_needed": []})

    def _merge_mappings(
        self,
        rule_mappings: Dict[str, Any],
        llm_mappings: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Merge rule-based and LLM mappings.

        Args:
            rule_mappings: Rule-based results
            llm_mappings: LLM results

        Returns:
            Merged results
        """
        # Create a map of attribute -> best mapping
        best_mappings = {}

        # Add rule-based mappings
        for mapping in rule_mappings.get("column_mappings", []):
            attr = mapping["attribute"].lower()
            best_mappings[attr] = mapping

        # Merge LLM mappings (prefer higher confidence)
        for mapping in llm_mappings.get("column_mappings", []):
            attr = mapping.get("attribute", "").lower()
            if attr:
                existing = best_mappings.get(attr)
                if not existing or mapping.get("confidence", 0) > existing.get("confidence", 0):
                    best_mappings[attr] = mapping

        # Combine additional columns
        additional = set(rule_mappings.get("additional_columns_needed", []))
        additional.update(llm_mappings.get("additional_columns_needed", []))

        # Get final unmapped
        mapped_attrs = set(m["attribute"].lower() for m in best_mappings.values())
        all_unmapped = set(rule_mappings.get("unmapped_attributes", []))
        all_unmapped.update(llm_mappings.get("unmapped_attributes", []))
        final_unmapped = [u for u in all_unmapped if u.lower() not in mapped_attrs]

        return {
            "column_mappings": list(best_mappings.values()),
            "unmapped_attributes": final_unmapped,
            "additional_columns_needed": list(additional)
        }

    def format_mappings_for_prompt(self, mappings: Dict[str, Any]) -> str:
        """
        Format column mappings for LLM prompts.

        Args:
            mappings: Mapping result

        Returns:
            Formatted string
        """
        lines = ["COLUMN MAPPINGS:"]

        for m in mappings.get("column_mappings", []):
            usage = m.get("usage", "select")
            conf = m.get("confidence", 0)
            lines.append(f"  {m['attribute']} → {m['table']}.{m['column']} ({usage}, conf: {conf:.2f})")

        unmapped = mappings.get("unmapped_attributes", [])
        if unmapped:
            lines.append(f"\nUnmapped: {', '.join(unmapped)}")

        additional = mappings.get("additional_columns_needed", [])
        if additional:
            lines.append(f"Additional needed: {', '.join(additional)}")

        return "\n".join(lines)
