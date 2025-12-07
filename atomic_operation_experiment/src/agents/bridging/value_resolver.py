"""
Value Resolver Agent

Resolves natural language values to database values.
Uses:
- Ontology value mappings
- Evidence-provided mappings
- Schema sample values
- LLM for fuzzy matching
"""

import logging
from typing import Dict, Any, List, Optional
from difflib import SequenceMatcher

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class ValueResolver(LLMAgent):
    """
    Agent for resolving natural language values to database values.

    Critical for domains with encoded values (e.g., Czech banking terms).
    Uses multiple sources:
    1. Evidence (highest priority - question-specific)
    2. Ontology (domain knowledge)
    3. Schema samples (data-derived)
    4. LLM fuzzy matching (fallback)
    """

    SYSTEM_PROMPT = """You are a value resolver for text-to-SQL conversion.
Your task is to map natural language values mentioned in questions to actual database values.

For each value, determine:
1. The exact database value to use
2. Which column it applies to
3. The confidence level
4. The source of the mapping

Common scenarios:
- "credit" → "PRIJEM" (Czech for income)
- "withdrawal" → "VYDAJ" (Czech for withdrawal)
- "active" → status values like 'A', 1, 'active'
- Date expressions → actual dates

Consider:
- Values from evidence have highest priority
- Some databases use coded values
- Case sensitivity matters in comparisons
- NULL handling for missing values

Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "resolved_values": [
    {
      "natural_value": "value from question",
      "database_value": "actual DB value",
      "column": "table.column",
      "confidence": 0.0-1.0,
      "source": "evidence|ontology|schema|llm",
      "operator": "=|LIKE|IN|>|<|BETWEEN",
      "case_sensitive": false
    }
  ],
  "unresolved_values": ["values that couldn't be resolved"]
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the value resolver.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="value_resolver",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Resolve values from the question.

        Expected state keys:
            - extracted_entities: Contains values to resolve
            - parsed_evidence: Evidence-provided mappings
            - DOMAIN_CONTEXT: Domain knowledge including value_dictionary
            - column_mappings: To determine which columns to check

        Returns:
            AgentResponse with resolved_values data
        """
        try:
            resolved = self._resolve_values(state)
            return AgentResponse(
                success=True,
                data={"resolved_values": resolved}
            )

        except Exception as e:
            self.logger.exception("Failed to resolve values")
            return AgentResponse(
                success=False,
                data={},
                error=f"Value resolution failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"resolved_values": response.data.get("resolved_values", {})}
        return {}

    def _resolve_values(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Resolve all values from the question.

        Args:
            state: Current state

        Returns:
            Resolution result
        """
        extracted = state.get("extracted_entities", {})
        parsed_evidence = state.get("parsed_evidence", {})
        domain_context = state.get("DOMAIN_CONTEXT", {})
        column_mappings = state.get("column_mappings", {})

        values = extracted.get("values", [])
        value_dict = domain_context.get("value_dictionary", {})

        resolved = []
        unresolved = []

        for value in values:
            value_text = value.get("text", "")
            value_lower = value_text.lower()

            resolution = None

            # 1. Check if already mapped in extraction
            if value.get("mapped_value"):
                resolution = {
                    "natural_value": value_text,
                    "database_value": value["mapped_value"],
                    "column": value.get("mapped_column", value.get("attribute_hint", "")),
                    "confidence": 0.95,
                    "source": value.get("mapping_source", "context"),
                    "operator": "=",
                    "case_sensitive": False
                }

            # 2. Check evidence mappings
            if not resolution:
                for ev_mapping in parsed_evidence.get("value_mappings", []):
                    if ev_mapping.get("natural", "").lower() == value_lower:
                        resolution = {
                            "natural_value": value_text,
                            "database_value": ev_mapping["db_value"],
                            "column": ev_mapping.get("column_hint", ""),
                            "confidence": 1.0,
                            "source": "evidence",
                            "operator": "=",
                            "case_sensitive": False
                        }
                        break

            # 3. Check domain context value dictionary
            if not resolution:
                if value_lower in value_dict:
                    mapping = value_dict[value_lower]
                    resolution = {
                        "natural_value": value_text,
                        "database_value": mapping["value"],
                        "column": mapping["column"],
                        "confidence": mapping.get("confidence", 0.9),
                        "source": mapping.get("source", "ontology"),
                        "operator": "=",
                        "case_sensitive": False
                    }

            # 4. Check for partial matches in value dictionary
            if not resolution:
                partial_matches = []
                for natural, mapping in value_dict.items():
                    if value_lower in natural or natural in value_lower:
                        similarity = SequenceMatcher(None, value_lower, natural).ratio()
                        partial_matches.append((similarity, natural, mapping))

                if partial_matches:
                    partial_matches.sort(reverse=True)
                    best = partial_matches[0]
                    if best[0] > 0.7:
                        resolution = {
                            "natural_value": value_text,
                            "database_value": best[2]["value"],
                            "column": best[2]["column"],
                            "confidence": best[0] * 0.9,
                            "source": "ontology_partial",
                            "operator": "=",
                            "case_sensitive": False
                        }

            # 5. Check if it's a literal value (number, date, already in DB format)
            if not resolution:
                value_type = value.get("value_type", "string")

                if value_type == "number":
                    # Numbers don't need mapping
                    resolution = {
                        "natural_value": value_text,
                        "database_value": value_text,
                        "column": value.get("attribute_hint", ""),
                        "confidence": 1.0,
                        "source": "literal",
                        "operator": "=",
                        "case_sensitive": False
                    }
                elif value_type == "date":
                    # Dates might need formatting
                    resolution = {
                        "natural_value": value_text,
                        "database_value": value_text,
                        "column": value.get("attribute_hint", ""),
                        "confidence": 0.9,
                        "source": "literal",
                        "operator": "=",
                        "case_sensitive": False
                    }

            # 6. Check schema samples for exact matches
            if not resolution:
                columns = domain_context.get("columns", {})
                for col_full, col_info in columns.items():
                    samples = col_info.get("samples", {})
                    if samples.get("is_categorical"):
                        sample_values = samples.get("samples", [])
                        for sample in sample_values:
                            if str(sample).lower() == value_lower:
                                resolution = {
                                    "natural_value": value_text,
                                    "database_value": sample,
                                    "column": col_full,
                                    "confidence": 1.0,
                                    "source": "schema",
                                    "operator": "=",
                                    "case_sensitive": True
                                }
                                break
                    if resolution:
                        break

            if resolution:
                resolved.append(resolution)
            else:
                unresolved.append(value_text)

        # If there are unresolved values, try LLM
        if unresolved:
            llm_resolved = self._llm_resolve(unresolved, state)
            resolved.extend(llm_resolved.get("resolved_values", []))
            unresolved = llm_resolved.get("unresolved_values", unresolved)

        return {
            "resolved_values": resolved,
            "unresolved_values": unresolved
        }

    def _llm_resolve(
        self,
        unresolved: List[str],
        state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Use LLM to resolve remaining values.

        Args:
            unresolved: List of unresolved value strings
            state: Current state

        Returns:
            LLM resolution result
        """
        question = state.get("question", "")
        domain_context = state.get("DOMAIN_CONTEXT", {})

        # Build context
        context_parts = [
            f"Question: {question}",
            f"\nValues to resolve: {', '.join(unresolved)}"
        ]

        # Add column context
        column_mappings = state.get("column_mappings", {})
        if column_mappings:
            cols = column_mappings.get("column_mappings", [])
            if cols:
                cols_str = ", ".join(f"{m['table']}.{m['column']}" for m in cols)
                context_parts.append(f"\nRelevant columns: {cols_str}")

        # Add sample value mappings
        value_dict = domain_context.get("value_dictionary", {})
        if value_dict:
            samples = list(value_dict.items())[:20]
            mappings_str = "\n".join(f"  '{k}' → '{v.get('value')}' (column: {v.get('column')})" for k, v in samples)
            context_parts.append(f"\nKnown value mappings:\n{mappings_str}")

        # Add schema samples
        columns = domain_context.get("columns", {})
        categorical_samples = []
        for col_full, col_info in columns.items():
            if col_info.get("is_categorical"):
                samples = col_info.get("samples", {}).get("samples", [])[:5]
                if samples:
                    categorical_samples.append(f"  {col_full}: {', '.join(str(s) for s in samples)}")

        if categorical_samples:
            context_parts.append(f"\nCategorical column samples:\n" + "\n".join(categorical_samples[:10]))

        user_prompt = f"""{chr(10).join(context_parts)}

Resolve these values to their database equivalents.
If a value cannot be resolved, include it in unresolved_values.

Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        try:
            response = self.call_llm_json(
                messages=self.create_messages(user_prompt),
                model=self.default_model
            )
            return response.get("parsed", {"resolved_values": [], "unresolved_values": unresolved})
        except Exception as e:
            self.logger.warning(f"LLM value resolution failed: {e}")
            return {"resolved_values": [], "unresolved_values": unresolved}

    def format_resolved_for_prompt(self, resolved: Dict[str, Any]) -> str:
        """
        Format resolved values for LLM prompts.

        Args:
            resolved: Resolution result

        Returns:
            Formatted string
        """
        lines = ["RESOLVED VALUES:"]

        for r in resolved.get("resolved_values", []):
            db_val = r.get("database_value", "")
            col = r.get("column", "?")
            op = r.get("operator", "=")
            source = r.get("source", "?")
            lines.append(f"  '{r['natural_value']}' → {col} {op} '{db_val}' (source: {source})")

        unresolved = resolved.get("unresolved_values", [])
        if unresolved:
            lines.append(f"\nUnresolved: {', '.join(unresolved)}")

        return "\n".join(lines)
