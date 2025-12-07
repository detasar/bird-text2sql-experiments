"""
Context Compiler Agent

Compiles all knowledge sources into a unified DOMAIN_CONTEXT object.
This is the most critical agent for runtime knowledge assembly.

The DOMAIN_CONTEXT contains:
- tables: Enriched table metadata
- columns: Column meanings and value mappings
- relationships: Table relationships
- value_dictionary: Natural term to DB value mappings
- compound_terms: Terms to keep together
- sql_patterns: Applicable SQL patterns
"""

import logging
from typing import Dict, Any, List, Optional, Set
from collections import defaultdict

from src.agents.base import StatelessAgent, AgentResponse
from src.config import Config


class ContextCompiler(StatelessAgent):
    """
    Agent for compiling DOMAIN_CONTEXT from all knowledge sources.

    This agent runs after:
    - SchemaRetriever (raw_schema)
    - OntologyLoader (ontology)
    - EvidenceParser (parsed_evidence)
    - RAGRetriever (rag_examples)

    It merges all this information into a single DOMAIN_CONTEXT
    object that other agents can use for query processing.
    """

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the context compiler.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(config=config, task_type="context_compiler", logger=logger)

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Compile DOMAIN_CONTEXT from all knowledge sources.

        Expected state keys:
            - raw_schema: From SchemaRetriever
            - ontology: From OntologyLoader
            - parsed_evidence: From EvidenceParser
            - rag_examples: From RAGRetriever

        Returns:
            AgentResponse with DOMAIN_CONTEXT
        """
        try:
            domain_context = self._compile_context(state)
            return AgentResponse(
                success=True,
                data={"DOMAIN_CONTEXT": domain_context}
            )
        except Exception as e:
            self.logger.exception("Failed to compile DOMAIN_CONTEXT")
            return AgentResponse(
                success=False,
                data={},
                error=f"Context compilation failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"DOMAIN_CONTEXT": response.data.get("DOMAIN_CONTEXT", {})}
        return {}

    def _compile_context(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compile all knowledge sources into DOMAIN_CONTEXT.

        Args:
            state: Current pipeline state

        Returns:
            Compiled DOMAIN_CONTEXT dictionary
        """
        raw_schema = state.get("raw_schema", {})
        ontology = state.get("ontology", {})
        parsed_evidence = state.get("parsed_evidence", {})
        rag_examples = state.get("rag_examples", {})

        # Build tables information
        tables = self._compile_tables(raw_schema, ontology)

        # Build columns information
        columns = self._compile_columns(raw_schema, ontology, parsed_evidence)

        # Build relationships
        relationships = self._compile_relationships(raw_schema, ontology)

        # Build value dictionary
        value_dictionary = self._compile_value_dictionary(ontology, parsed_evidence, raw_schema)

        # Get compound terms
        compound_terms = self._compile_compound_terms(ontology, parsed_evidence)

        # Extract SQL patterns
        sql_patterns = self._compile_sql_patterns(rag_examples, parsed_evidence)

        return {
            "tables": tables,
            "columns": columns,
            "relationships": relationships,
            "value_dictionary": value_dictionary,
            "compound_terms": compound_terms,
            "sql_patterns": sql_patterns
        }

    def _compile_tables(
        self,
        raw_schema: Dict[str, Any],
        ontology: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compile enriched table metadata.

        Args:
            raw_schema: Raw schema from SchemaRetriever
            ontology: Loaded ontology

        Returns:
            Dictionary of table name to enriched metadata
        """
        tables = {}

        for table in raw_schema.get("tables", []):
            table_name = table["name"]

            # Get column meanings for this table
            column_meanings = ontology.get("column_meanings", {})
            table_description = column_meanings.get(table_name, "")

            # Identify key columns
            key_columns = []
            if table.get("primary_key"):
                key_columns.append(table["primary_key"])

            # Identify role based on relationships
            role = self._infer_table_role(table_name, raw_schema)

            # Get column list
            column_names = [col["name"] for col in table.get("columns", [])]

            tables[table_name] = {
                "description": table_description,
                "key_columns": key_columns,
                "role": role,
                "columns": column_names,
                "row_count": table.get("row_count", 0),
                "primary_key": table.get("primary_key"),
                "foreign_keys": table.get("foreign_keys", [])
            }

        return tables

    def _infer_table_role(self, table_name: str, raw_schema: Dict[str, Any]) -> str:
        """
        Infer the role of a table in the schema.

        Args:
            table_name: Name of the table
            raw_schema: Raw schema

        Returns:
            Role string: "entity", "junction", "lookup", or "fact"
        """
        foreign_keys = raw_schema.get("foreign_keys", [])

        # Count incoming and outgoing FKs
        outgoing_fks = sum(1 for fk in foreign_keys if fk["from_table"] == table_name)
        incoming_fks = sum(1 for fk in foreign_keys if fk["to_table"] == table_name)

        # Junction tables have many outgoing FKs and few or no incoming
        if outgoing_fks >= 2 and incoming_fks == 0:
            return "junction"

        # Lookup tables are referenced but don't reference others
        if incoming_fks > 0 and outgoing_fks == 0:
            return "lookup"

        # Fact tables reference many dimension tables
        if outgoing_fks >= 2:
            return "fact"

        # Default to entity
        return "entity"

    def _compile_columns(
        self,
        raw_schema: Dict[str, Any],
        ontology: Dict[str, Any],
        parsed_evidence: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compile enriched column metadata.

        Args:
            raw_schema: Raw schema
            ontology: Loaded ontology
            parsed_evidence: Parsed evidence

        Returns:
            Dictionary of table.column to enriched metadata
        """
        columns = {}
        column_meanings = ontology.get("column_meanings", {})
        value_mappings = ontology.get("value_mappings", {})

        for table in raw_schema.get("tables", []):
            table_name = table["name"]

            for col in table.get("columns", []):
                col_name = col["name"]
                full_name = f"{table_name}.{col_name}"

                # Get meaning from ontology
                meaning = column_meanings.get(full_name) or column_meanings.get(col_name, "")

                # Get value mapping if exists
                col_value_mapping = {}
                if col_name in value_mappings:
                    col_value_mapping = value_mappings[col_name]
                elif full_name in value_mappings:
                    col_value_mapping = value_mappings[full_name]

                # Get samples from schema
                samples = table.get("sample_values", {}).get(col_name, {})

                # Check if column is mentioned in evidence hints
                evidence_hint = self._get_evidence_column_hint(col_name, parsed_evidence)

                columns[full_name] = {
                    "table": table_name,
                    "column": col_name,
                    "meaning": meaning,
                    "type": col["type"],
                    "nullable": col.get("nullable", True),
                    "is_pk": col.get("is_pk", False),
                    "value_mapping": col_value_mapping,
                    "samples": samples,
                    "evidence_hint": evidence_hint,
                    "is_categorical": samples.get("is_categorical", False)
                }

        return columns

    def _get_evidence_column_hint(
        self,
        column: str,
        parsed_evidence: Dict[str, Any]
    ) -> Optional[str]:
        """
        Get any evidence hint about a column.

        Args:
            column: Column name
            parsed_evidence: Parsed evidence

        Returns:
            Hint string or None
        """
        column_hints = parsed_evidence.get("column_hints", [])

        for hint in column_hints:
            if hint.get("column") == column:
                return hint.get("term")

        return None

    def _compile_relationships(
        self,
        raw_schema: Dict[str, Any],
        ontology: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Compile table relationships.

        Args:
            raw_schema: Raw schema
            ontology: Loaded ontology

        Returns:
            List of relationship dictionaries
        """
        relationships = []
        seen = set()

        # Get relationships from foreign keys
        for fk in raw_schema.get("foreign_keys", []):
            key = (fk["from_table"], fk["to_table"])
            if key not in seen:
                seen.add(key)
                relationships.append({
                    "from_table": fk["from_table"],
                    "from_column": fk["from_column"],
                    "to_table": fk["to_table"],
                    "to_column": fk["to_column"],
                    "relationship_type": "foreign_key",
                    "join_condition": f"{fk['from_table']}.{fk['from_column']} = {fk['to_table']}.{fk['to_column']}"
                })

        # Add relationships from ontology join patterns
        for pattern in ontology.get("join_patterns", []):
            tables = pattern.get("tables", [])
            condition = pattern.get("condition", "")

            if len(tables) >= 2:
                for i in range(len(tables) - 1):
                    key = (tables[i], tables[i + 1])
                    if key not in seen:
                        seen.add(key)
                        relationships.append({
                            "from_table": tables[i],
                            "from_column": None,
                            "to_table": tables[i + 1],
                            "to_column": None,
                            "relationship_type": "learned_pattern",
                            "join_condition": condition,
                            "frequency": pattern.get("frequency", 1)
                        })

        return relationships

    def _compile_value_dictionary(
        self,
        ontology: Dict[str, Any],
        parsed_evidence: Dict[str, Any],
        raw_schema: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compile natural term to database value mappings.

        Priority order:
        1. Evidence (highest - question-specific)
        2. Ontology (domain knowledge)
        3. Schema samples (schema-derived)

        Args:
            ontology: Loaded ontology
            parsed_evidence: Parsed evidence
            raw_schema: Raw schema

        Returns:
            Dictionary of natural term to value info
        """
        value_dict = {}

        # 1. Add from schema samples (lowest priority)
        for table in raw_schema.get("tables", []):
            table_name = table["name"]
            for col_name, samples in table.get("sample_values", {}).items():
                if samples.get("is_categorical"):
                    for value in samples.get("samples", []):
                        if value:
                            natural_lower = str(value).lower()
                            if natural_lower not in value_dict:
                                value_dict[natural_lower] = {
                                    "column": f"{table_name}.{col_name}",
                                    "value": value,
                                    "source": "schema_sample",
                                    "confidence": 0.5
                                }

        # 2. Add from ontology (medium priority)
        for column, mappings in ontology.get("value_mappings", {}).items():
            for natural, db_value in mappings.items():
                natural_lower = natural.lower()
                value_dict[natural_lower] = {
                    "column": column,
                    "value": db_value,
                    "source": "ontology",
                    "confidence": 0.9
                }

        # 3. Add from evidence (highest priority)
        for vm in parsed_evidence.get("value_mappings", []):
            natural_lower = vm["natural"].lower()
            value_dict[natural_lower] = {
                "column": vm.get("column_hint", "unknown"),
                "value": vm["db_value"],
                "source": "evidence",
                "confidence": 1.0
            }

        return value_dict

    def _compile_compound_terms(
        self,
        ontology: Dict[str, Any],
        parsed_evidence: Dict[str, Any]
    ) -> List[str]:
        """
        Compile compound terms that should be kept together.

        Args:
            ontology: Loaded ontology
            parsed_evidence: Parsed evidence

        Returns:
            List of compound term strings
        """
        compound_terms = set()

        # From ontology
        compound_terms.update(ontology.get("compound_terms", []))

        # From evidence - calculations often introduce compound terms
        for calc in parsed_evidence.get("calculations", []):
            name = calc.get("name", "")
            if " " in name:
                compound_terms.add(name)

        return list(compound_terms)

    def _compile_sql_patterns(
        self,
        rag_examples: Dict[str, Any],
        parsed_evidence: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """
        Compile applicable SQL patterns.

        Args:
            rag_examples: RAG retrieval results
            parsed_evidence: Parsed evidence

        Returns:
            List of pattern dictionaries
        """
        patterns = []

        # Patterns from RAG
        rag_patterns = rag_examples.get("patterns_identified", [])
        for pattern in rag_patterns:
            patterns.append({
                "name": pattern,
                "source": "rag_examples"
            })

        # Patterns implied by evidence
        calculations = parsed_evidence.get("calculations", [])
        if calculations:
            patterns.append({
                "name": "CALCULATED_FIELD",
                "source": "evidence",
                "formulas": [c["formula"] for c in calculations]
            })

        business_rules = parsed_evidence.get("business_rules", [])
        if business_rules:
            patterns.append({
                "name": "BUSINESS_RULE_FILTER",
                "source": "evidence",
                "rules": [r.get("condition", "") for r in business_rules]
            })

        return patterns

    def format_context_for_prompt(
        self,
        domain_context: Dict[str, Any],
        focus_areas: List[str] = None
    ) -> str:
        """
        Format DOMAIN_CONTEXT for LLM prompts.

        Args:
            domain_context: Compiled DOMAIN_CONTEXT
            focus_areas: Optional list of areas to include
                        (tables, columns, values, patterns)

        Returns:
            Formatted context string
        """
        focus_areas = focus_areas or ["tables", "columns", "values", "patterns"]
        lines = ["DOMAIN CONTEXT:"]

        # Tables
        if "tables" in focus_areas:
            tables = domain_context.get("tables", {})
            if tables:
                lines.append("\nTABLES:")
                for name, info in tables.items():
                    role = info.get("role", "entity")
                    pk = info.get("primary_key", "")
                    desc = info.get("description", "")
                    lines.append(f"  {name} ({role})")
                    if pk:
                        lines.append(f"    PK: {pk}")
                    if desc:
                        lines.append(f"    Description: {desc[:100]}")
                    cols = info.get("columns", [])[:8]
                    if cols:
                        lines.append(f"    Columns: {', '.join(cols)}")

        # Columns with value mappings
        if "columns" in focus_areas:
            columns = domain_context.get("columns", {})
            categorical_cols = {k: v for k, v in columns.items() if v.get("is_categorical")}
            if categorical_cols:
                lines.append("\nCATEGORICAL COLUMNS:")
                for full_name, info in list(categorical_cols.items())[:10]:
                    mapping = info.get("value_mapping", {})
                    if mapping:
                        samples = list(mapping.items())[:5]
                        samples_str = ", ".join(f"'{k}' → '{v}'" for k, v in samples)
                        lines.append(f"  {full_name}: {samples_str}")

        # Value dictionary
        if "values" in focus_areas:
            value_dict = domain_context.get("value_dictionary", {})
            if value_dict:
                lines.append("\nKNOWN VALUE MAPPINGS:")
                # Group by source
                by_source = defaultdict(list)
                for natural, info in value_dict.items():
                    by_source[info.get("source", "unknown")].append(
                        (natural, info.get("value"), info.get("column"))
                    )

                for source in ["evidence", "ontology"]:
                    if source in by_source:
                        items = by_source[source][:10]
                        lines.append(f"  From {source}:")
                        for natural, value, column in items:
                            lines.append(f"    '{natural}' → '{value}' (column: {column})")

        # SQL patterns
        if "patterns" in focus_areas:
            patterns = domain_context.get("sql_patterns", [])
            if patterns:
                pattern_names = [p.get("name", "") for p in patterns]
                lines.append(f"\nSUGGESTED SQL PATTERNS: {', '.join(pattern_names)}")

        # Relationships
        relationships = domain_context.get("relationships", [])
        if relationships:
            lines.append("\nTABLE RELATIONSHIPS:")
            for rel in relationships[:10]:
                from_t = rel.get("from_table", "")
                to_t = rel.get("to_table", "")
                join = rel.get("join_condition", "")
                lines.append(f"  {from_t} → {to_t}: {join}")

        return "\n".join(lines)
