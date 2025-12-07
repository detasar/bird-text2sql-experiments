"""
Entity Extractor Agent

Extracts entities, attributes, and values from natural language questions.
Identifies:
- Entities (nouns that map to tables)
- Attributes (properties that map to columns)
- Values (filter values)
- Relationships between entities
"""

import re
import logging
from typing import Dict, Any, List, Optional, Tuple

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class EntityExtractor(LLMAgent):
    """
    Agent for extracting entities, attributes, and values from questions.

    Uses domain context to inform extraction and provide initial mappings.
    """

    SYSTEM_PROMPT = """You are an entity extractor for text-to-SQL conversion.
Your task is to identify database-relevant components in natural language questions.

Extract the following:

1. ENTITIES: Nouns that likely map to database tables
   - Primary entity: Main subject of the query
   - Secondary entities: Other mentioned entities
   - Include both explicit mentions and implied entities

2. ATTRIBUTES: Properties that likely map to columns
   - Filter attributes: Used for filtering (WHERE clause)
   - Select attributes: What to retrieve (SELECT clause)
   - Group attributes: Used for grouping

3. VALUES: Specific values to filter by
   - Include the natural language form
   - Note if it might need mapping to a database value

4. RELATIONSHIPS: How entities relate to each other
   - ownership (client's accounts)
   - association (transactions for account)
   - temporal (orders in 2024)

Use the provided domain context to inform your extraction.
Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "entities": [
    {"text": "extracted text", "entity_type": "primary|secondary|filter", "confidence": 0.9}
  ],
  "attributes": [
    {"text": "attribute", "entity_ref": "parent entity", "attr_type": "filter|select|group"}
  ],
  "values": [
    {"text": "value", "value_type": "string|number|date", "attribute_hint": "likely attribute", "needs_mapping": true|false}
  ],
  "relationships": [
    {"from_entity": "entity1", "to_entity": "entity2", "relationship": "has|belongs_to|is_in"}
  ]
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the entity extractor.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="entity_extractor",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Extract entities from the question.

        Expected state keys:
            - question: Natural language question
            - tokens (optional): Tokenization result
            - DOMAIN_CONTEXT (optional): Domain knowledge

        Returns:
            AgentResponse with extracted_entities data
        """
        # Validate required state
        error = self.validate_state_requirements(state, ["question"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        question = state["question"]

        try:
            # Rule-based extraction first
            rule_entities = self._rule_based_extract(question, state)

            # LLM extraction for comprehensive results
            llm_entities = self._llm_extract(question, state)

            # Merge results
            merged = self._merge_extractions(rule_entities, llm_entities)

            # Enhance with domain context
            enhanced = self._enhance_with_context(merged, state.get("DOMAIN_CONTEXT", {}))

            return AgentResponse(
                success=True,
                data={"extracted_entities": enhanced}
            )

        except Exception as e:
            self.logger.exception(f"Failed to extract entities: {question[:50]}...")
            return AgentResponse(
                success=False,
                data={},
                error=f"Entity extraction failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"extracted_entities": response.data.get("extracted_entities", {})}
        return {}

    def _rule_based_extract(
        self,
        question: str,
        state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Rule-based entity extraction.

        Args:
            question: Question string
            state: Current state

        Returns:
            Extraction result
        """
        entities = []
        attributes = []
        values = []
        relationships = []

        # Get tokens if available
        tokens = state.get("tokens", {}).get("tokens", [])
        domain_context = state.get("DOMAIN_CONTEXT", {})

        # Get table names from domain context
        table_names = set(domain_context.get("tables", {}).keys())
        table_name_lower = {t.lower(): t for t in table_names}

        # Get column info
        columns = domain_context.get("columns", {})
        column_names = {c.split(".")[-1].lower(): c for c in columns.keys()}

        # Get value dictionary
        value_dict = domain_context.get("value_dictionary", {})

        question_lower = question.lower()

        # Extract entities from known tables
        for table_lower, table_name in table_name_lower.items():
            # Check singular and plural forms
            forms = [table_lower, table_lower + "s", table_lower.rstrip("s")]
            for form in forms:
                if form in question_lower:
                    entities.append({
                        "text": table_name,
                        "entity_type": "primary" if len(entities) == 0 else "secondary",
                        "confidence": 0.9
                    })
                    break

        # Extract attributes from known columns
        for col_lower, col_full in column_names.items():
            if col_lower in question_lower and col_lower not in ["id", "name", "type", "date"]:
                table, col = col_full.split(".")
                attributes.append({
                    "text": col,
                    "entity_ref": table,
                    "attr_type": "filter"  # Default, will be refined
                })

        # Extract values
        # Numbers
        numbers = re.findall(r'\b\d+(?:\.\d+)?\b', question)
        for num in numbers:
            values.append({
                "text": num,
                "value_type": "number",
                "attribute_hint": None,
                "needs_mapping": False
            })

        # Dates
        dates = re.findall(
            r'\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b',
            question
        )
        for date in dates:
            values.append({
                "text": date,
                "value_type": "date",
                "attribute_hint": None,
                "needs_mapping": False
            })

        # Quoted strings
        quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', question)
        for q in quoted:
            value = q[0] or q[1]
            values.append({
                "text": value,
                "value_type": "string",
                "attribute_hint": None,
                "needs_mapping": value.lower() in value_dict
            })

        # Check for known value mappings
        for natural_term, info in value_dict.items():
            if natural_term in question_lower:
                values.append({
                    "text": natural_term,
                    "value_type": "string",
                    "attribute_hint": info.get("column"),
                    "needs_mapping": True,
                    "mapped_value": info.get("value")
                })

        return {
            "entities": entities,
            "attributes": attributes,
            "values": values,
            "relationships": relationships
        }

    def _llm_extract(self, question: str, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        LLM-based entity extraction.

        Args:
            question: Question string
            state: Current state

        Returns:
            Extraction result
        """
        # Build context
        context_parts = [f"Question: {question}"]

        # Add domain context summary
        domain_context = state.get("DOMAIN_CONTEXT", {})
        if domain_context:
            tables = list(domain_context.get("tables", {}).keys())
            if tables:
                context_parts.append(f"Available tables: {', '.join(tables)}")

            # Sample columns
            columns = domain_context.get("columns", {})
            sample_cols = list(columns.keys())[:20]
            if sample_cols:
                context_parts.append(f"Sample columns: {', '.join(sample_cols)}")

            # Value mappings
            value_dict = domain_context.get("value_dictionary", {})
            if value_dict:
                samples = list(value_dict.items())[:10]
                mappings_str = ", ".join(f"'{k}' → '{v.get('value')}'" for k, v in samples)
                context_parts.append(f"Known value mappings: {mappings_str}")

        # Add tokens if available
        tokens = state.get("tokens", {})
        if tokens:
            normalized = tokens.get("normalized_question", "")
            if normalized:
                context_parts.append(f"Normalized: {normalized}")

        user_prompt = f"""{chr(10).join(context_parts)}

Extract entities, attributes, values, and relationships from this question.
Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        response = self.call_llm_json(
            messages=self.create_messages(user_prompt),
            model=self.default_model
        )

        return response.get("parsed", {
            "entities": [],
            "attributes": [],
            "values": [],
            "relationships": []
        })

    def _merge_extractions(
        self,
        rule_based: Dict[str, Any],
        llm_based: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Merge rule-based and LLM extractions.

        Args:
            rule_based: Rule-based result
            llm_based: LLM result

        Returns:
            Merged result
        """
        # Merge entities - prefer rule-based for known tables
        entities = []
        seen_entities = set()

        for entity in rule_based.get("entities", []):
            text_lower = entity["text"].lower()
            if text_lower not in seen_entities:
                seen_entities.add(text_lower)
                entities.append(entity)

        for entity in llm_based.get("entities", []):
            text_lower = entity.get("text", "").lower()
            if text_lower and text_lower not in seen_entities:
                seen_entities.add(text_lower)
                entities.append(entity)

        # Merge attributes
        attributes = []
        seen_attrs = set()

        for attr in rule_based.get("attributes", []):
            text_lower = attr["text"].lower()
            if text_lower not in seen_attrs:
                seen_attrs.add(text_lower)
                attributes.append(attr)

        for attr in llm_based.get("attributes", []):
            text_lower = attr.get("text", "").lower()
            if text_lower and text_lower not in seen_attrs:
                seen_attrs.add(text_lower)
                attributes.append(attr)

        # Merge values - prefer rule-based for those with mappings
        values = []
        seen_values = set()

        for value in rule_based.get("values", []):
            text_lower = value["text"].lower()
            if text_lower not in seen_values:
                seen_values.add(text_lower)
                values.append(value)

        for value in llm_based.get("values", []):
            text_lower = value.get("text", "").lower()
            if text_lower and text_lower not in seen_values:
                seen_values.add(text_lower)
                values.append(value)

        # Merge relationships - prefer LLM
        relationships = llm_based.get("relationships", [])

        return {
            "entities": entities,
            "attributes": attributes,
            "values": values,
            "relationships": relationships
        }

    def _enhance_with_context(
        self,
        extraction: Dict[str, Any],
        domain_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Enhance extraction with domain context.

        Args:
            extraction: Merged extraction result
            domain_context: Domain context

        Returns:
            Enhanced extraction
        """
        tables = domain_context.get("tables", {})
        columns = domain_context.get("columns", {})
        value_dict = domain_context.get("value_dictionary", {})

        # Enhance entities with table info
        for entity in extraction["entities"]:
            entity_lower = entity["text"].lower()
            for table_name, table_info in tables.items():
                if table_name.lower() == entity_lower or entity_lower in table_name.lower():
                    entity["table_match"] = table_name
                    entity["table_info"] = {
                        "role": table_info.get("role"),
                        "columns": table_info.get("columns", [])[:5]
                    }
                    break

        # Enhance attributes with column info
        for attr in extraction["attributes"]:
            attr_lower = attr["text"].lower()
            for col_full, col_info in columns.items():
                col_name = col_full.split(".")[-1].lower()
                if col_name == attr_lower:
                    attr["column_match"] = col_full
                    attr["column_info"] = {
                        "type": col_info.get("type"),
                        "is_categorical": col_info.get("is_categorical", False)
                    }
                    break

        # Enhance values with mappings
        for value in extraction["values"]:
            value_lower = value["text"].lower()
            if value_lower in value_dict:
                mapping = value_dict[value_lower]
                value["mapped_value"] = mapping.get("value")
                value["mapped_column"] = mapping.get("column")
                value["mapping_source"] = mapping.get("source")
                value["needs_mapping"] = True

        return extraction

    def format_entities_for_prompt(self, extraction: Dict[str, Any]) -> str:
        """
        Format extraction for LLM prompts.

        Args:
            extraction: Extraction result

        Returns:
            Formatted string
        """
        lines = ["EXTRACTED COMPONENTS:"]

        # Entities
        entities = extraction.get("entities", [])
        if entities:
            lines.append("\nEntities:")
            for e in entities:
                match = e.get("table_match", "?")
                lines.append(f"  - {e['text']} ({e['entity_type']}) → table: {match}")

        # Attributes
        attributes = extraction.get("attributes", [])
        if attributes:
            lines.append("\nAttributes:")
            for a in attributes:
                match = a.get("column_match", "?")
                lines.append(f"  - {a['text']} ({a['attr_type']}) → column: {match}")

        # Values
        values = extraction.get("values", [])
        if values:
            lines.append("\nValues:")
            for v in values:
                mapped = v.get("mapped_value")
                if mapped:
                    lines.append(f"  - '{v['text']}' → '{mapped}' (column: {v.get('mapped_column', '?')})")
                else:
                    lines.append(f"  - '{v['text']}' ({v['value_type']})")

        # Relationships
        relationships = extraction.get("relationships", [])
        if relationships:
            lines.append("\nRelationships:")
            for r in relationships:
                lines.append(f"  - {r['from_entity']} {r['relationship']} {r['to_entity']}")

        return "\n".join(lines)
