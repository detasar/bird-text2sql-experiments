"""
Table Identifier Agent

Maps extracted entities to database tables.
Uses:
- Exact name matching
- Semantic similarity matching
- Domain context knowledge
- Plural/singular handling
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from difflib import SequenceMatcher

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class TableIdentifier(LLMAgent):
    """
    Agent for mapping entities to database tables.

    Uses multiple strategies:
    1. Exact match (case-insensitive)
    2. Plural/singular normalization
    3. Semantic similarity
    4. Domain context hints
    5. LLM for complex cases
    """

    SYSTEM_PROMPT = """You are a table identifier for text-to-SQL conversion.
Your task is to map natural language entities to database tables.

For each entity, determine:
1. Which table(s) it could map to
2. The confidence level of the mapping
3. The type of match (exact, semantic, context-based)
4. The reasoning behind the mapping

Consider:
- Entity names may be plural/singular versions of table names
- Entities may be synonyms (e.g., "customer" → "client" table)
- Some entities may map to junction tables indirectly
- Use the schema context to make informed decisions

Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "table_mappings": [
    {
      "entity": "extracted entity",
      "table": "matched table name",
      "confidence": 0.0-1.0,
      "match_type": "exact|plural|semantic|context|implied",
      "reason": "why this mapping",
      "alternatives": ["other possible tables"]
    }
  ],
  "unmapped_entities": ["entities that couldn't be mapped"],
  "implied_tables": ["tables needed but not directly mentioned"]
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the table identifier.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="table_identifier",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Identify tables for extracted entities.

        Expected state keys:
            - extracted_entities: From EntityExtractor
            - DOMAIN_CONTEXT: Domain knowledge
            - raw_schema: Database schema

        Returns:
            AgentResponse with table_mappings data
        """
        # Validate required state
        required = ["extracted_entities", "DOMAIN_CONTEXT"]
        error = self.validate_state_requirements(state, required)
        if error:
            return AgentResponse(success=False, data={}, error=error)

        try:
            # Rule-based mapping first
            rule_mappings = self._rule_based_identify(state)

            # Check if all entities are mapped with high confidence
            all_mapped = all(
                m.get("confidence", 0) >= 0.8
                for m in rule_mappings.get("table_mappings", [])
            )

            if all_mapped and not rule_mappings.get("unmapped_entities"):
                return AgentResponse(
                    success=True,
                    data={"table_mappings": rule_mappings}
                )

            # Use LLM for complex cases
            llm_mappings = self._llm_identify(state, rule_mappings)

            # Merge results
            merged = self._merge_mappings(rule_mappings, llm_mappings)

            return AgentResponse(
                success=True,
                data={"table_mappings": merged}
            )

        except Exception as e:
            self.logger.exception("Failed to identify tables")
            return AgentResponse(
                success=False,
                data={},
                error=f"Table identification failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"table_mappings": response.data.get("table_mappings", {})}
        return {}

    def _rule_based_identify(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Rule-based table identification.

        Args:
            state: Current state

        Returns:
            Mapping result
        """
        extracted = state.get("extracted_entities", {})
        domain_context = state.get("DOMAIN_CONTEXT", {})
        tables = domain_context.get("tables", {})

        entities = extracted.get("entities", [])
        table_names = list(tables.keys())
        table_names_lower = {t.lower(): t for t in table_names}

        mappings = []
        unmapped = []
        implied = set()

        for entity in entities:
            entity_text = entity.get("text", "")
            entity_lower = entity_text.lower()

            best_match = None
            best_confidence = 0
            best_type = None
            alternatives = []

            # 1. Exact match
            if entity_lower in table_names_lower:
                best_match = table_names_lower[entity_lower]
                best_confidence = 1.0
                best_type = "exact"
            else:
                # 2. Plural/singular normalization
                singular = entity_lower.rstrip("s") if entity_lower.endswith("s") else entity_lower
                plural = entity_lower + "s" if not entity_lower.endswith("s") else entity_lower

                for form in [singular, plural]:
                    if form in table_names_lower:
                        best_match = table_names_lower[form]
                        best_confidence = 0.95
                        best_type = "plural"
                        break

                # 3. Semantic similarity
                if not best_match:
                    for table_name in table_names:
                        similarity = self._calculate_similarity(entity_lower, table_name.lower())
                        if similarity > 0.6 and similarity > best_confidence:
                            best_match = table_name
                            best_confidence = similarity
                            best_type = "semantic"

                # 4. Check if entity already has a table match from extraction
                if not best_match and "table_match" in entity:
                    best_match = entity["table_match"]
                    best_confidence = 0.85
                    best_type = "context"

                # 5. Substring matching
                if not best_match:
                    for table_name in table_names:
                        table_lower = table_name.lower()
                        if entity_lower in table_lower or table_lower in entity_lower:
                            if len(entity_lower) >= 3:  # Avoid very short matches
                                alternatives.append(table_name)
                                if not best_match:
                                    best_match = table_name
                                    best_confidence = 0.7
                                    best_type = "semantic"

            if best_match:
                mappings.append({
                    "entity": entity_text,
                    "table": best_match,
                    "confidence": best_confidence,
                    "match_type": best_type,
                    "reason": f"{best_type} match with {best_match}",
                    "alternatives": [a for a in alternatives if a != best_match][:3]
                })

                # Check for implied tables (junction tables, related tables)
                table_info = tables.get(best_match, {})
                fks = table_info.get("foreign_keys", [])
                for fk in fks:
                    implied.add(fk.get("to_table", ""))
            else:
                unmapped.append(entity_text)

        return {
            "table_mappings": mappings,
            "unmapped_entities": unmapped,
            "implied_tables": list(implied - {m["table"] for m in mappings})
        }

    def _calculate_similarity(self, s1: str, s2: str) -> float:
        """Calculate string similarity using SequenceMatcher."""
        return SequenceMatcher(None, s1, s2).ratio()

    def _llm_identify(
        self,
        state: Dict[str, Any],
        rule_mappings: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        LLM-based table identification.

        Args:
            state: Current state
            rule_mappings: Rule-based mapping results

        Returns:
            LLM mapping result
        """
        extracted = state.get("extracted_entities", {})
        domain_context = state.get("DOMAIN_CONTEXT", {})
        tables = domain_context.get("tables", {})
        question = state.get("question", "")

        # Build context
        context_parts = [f"Question: {question}"]

        # Add entities to map
        entities = extracted.get("entities", [])
        unmapped = rule_mappings.get("unmapped_entities", [])

        context_parts.append(f"\nEntities to map: {', '.join(e.get('text', '') for e in entities)}")

        if unmapped:
            context_parts.append(f"Unmapped entities: {', '.join(unmapped)}")

        # Add low-confidence mappings
        low_conf = [m for m in rule_mappings.get("table_mappings", []) if m.get("confidence", 0) < 0.8]
        if low_conf:
            low_str = ", ".join(f"{m['entity']} → {m['table']} ({m['confidence']:.2f})" for m in low_conf)
            context_parts.append(f"Low confidence mappings: {low_str}")

        # Add schema information
        context_parts.append("\nAvailable tables:")
        for table_name, table_info in tables.items():
            cols = table_info.get("columns", [])[:5]
            role = table_info.get("role", "entity")
            context_parts.append(f"  - {table_name} ({role}): {', '.join(cols)}")

        # Add relationships
        relationships = domain_context.get("relationships", [])
        if relationships:
            context_parts.append("\nTable relationships:")
            for rel in relationships[:10]:
                context_parts.append(f"  - {rel['from_table']} → {rel['to_table']}")

        user_prompt = f"""{chr(10).join(context_parts)}

Map the entities to database tables. Focus especially on unmapped or low-confidence entities.
Consider semantic meanings and table roles.

Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        response = self.call_llm_json(
            messages=self.create_messages(user_prompt),
            model=self.default_model
        )

        return response.get("parsed", {"table_mappings": [], "unmapped_entities": [], "implied_tables": []})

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
        # Create a map of entity -> best mapping
        best_mappings = {}

        # Add rule-based mappings
        for mapping in rule_mappings.get("table_mappings", []):
            entity = mapping["entity"].lower()
            best_mappings[entity] = mapping

        # Merge LLM mappings (prefer higher confidence)
        for mapping in llm_mappings.get("table_mappings", []):
            entity = mapping.get("entity", "").lower()
            if entity:
                existing = best_mappings.get(entity)
                if not existing or mapping.get("confidence", 0) > existing.get("confidence", 0):
                    best_mappings[entity] = mapping

        # Combine implied tables
        implied = set(rule_mappings.get("implied_tables", []))
        implied.update(llm_mappings.get("implied_tables", []))

        # Get final unmapped
        mapped_entities = set(m["entity"].lower() for m in best_mappings.values())
        all_unmapped = set(rule_mappings.get("unmapped_entities", []))
        all_unmapped.update(llm_mappings.get("unmapped_entities", []))
        final_unmapped = [u for u in all_unmapped if u.lower() not in mapped_entities]

        return {
            "table_mappings": list(best_mappings.values()),
            "unmapped_entities": final_unmapped,
            "implied_tables": list(implied)
        }

    def format_mappings_for_prompt(self, mappings: Dict[str, Any]) -> str:
        """
        Format table mappings for LLM prompts.

        Args:
            mappings: Mapping result

        Returns:
            Formatted string
        """
        lines = ["TABLE MAPPINGS:"]

        for m in mappings.get("table_mappings", []):
            conf = m.get("confidence", 0)
            lines.append(f"  {m['entity']} → {m['table']} ({m['match_type']}, conf: {conf:.2f})")
            if m.get("alternatives"):
                lines.append(f"    Alternatives: {', '.join(m['alternatives'])}")

        unmapped = mappings.get("unmapped_entities", [])
        if unmapped:
            lines.append(f"\nUnmapped: {', '.join(unmapped)}")

        implied = mappings.get("implied_tables", [])
        if implied:
            lines.append(f"Implied tables: {', '.join(implied)}")

        return "\n".join(lines)
