"""
SQL Generator Agent

Generates SQL from the query blueprint and all accumulated context.
This is the core agent for SQL synthesis.
"""

import logging
from typing import Dict, Any, List, Optional

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config, ModelTier, Difficulty


class SQLGenerator(LLMAgent):
    """
    Agent for generating SQL queries.

    Uses all accumulated context (blueprint, mappings, evidence)
    to generate accurate SQL. Supports multiple model tiers
    based on query difficulty.
    """

    SYSTEM_PROMPT = """You are an expert SQL generator for SQLite databases.
Your task is to generate accurate SQL queries from the provided context.

Guidelines:
1. Use EXACT column and table names from the schema
2. Use EXACT values from resolved_values (database_value, not natural_value)
3. Follow the blueprint structure precisely
4. Handle NULL values appropriately
5. Use proper string quoting (single quotes)
6. Include proper JOIN conditions
7. Handle aggregations correctly (GROUP BY for non-aggregated columns)

SQLite-specific notes:
- Use STRFTIME for date functions
- Use || for string concatenation
- Use CAST for type conversion
- Use COALESCE for NULL handling
- SQLite is case-insensitive for ASCII, use UPPER/LOWER for Unicode

Output ONLY the SQL query, no explanations."""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the SQL generator.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="sql_generator",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Generate SQL from state.

        Expected state keys:
            - question: Original question
            - query_blueprint: From BlueprintGenerator
            - DOMAIN_CONTEXT: Domain knowledge
            - All mapping results
            - difficulty_classification (optional): For model selection
            - human_guidance (optional): Clarification from GuidanceProvider

        Returns:
            AgentResponse with primary_sql data
        """
        try:
            # Determine model based on difficulty and ambiguity
            difficulty = state.get("difficulty_classification", {})
            human_guidance = state.get("human_guidance", {})

            # Upgrade model if ambiguity was detected (needs more reasoning)
            if human_guidance.get("guidance_provided"):
                model = ModelTier.STANDARD.value  # Use better model for ambiguous queries
            else:
                model = self._select_model(difficulty)

            sql_result = self._generate_sql(state, model)

            return AgentResponse(
                success=True,
                data={"primary_sql": sql_result},
                model_used=model
            )

        except Exception as e:
            self.logger.exception("Failed to generate SQL")
            return AgentResponse(
                success=False,
                data={},
                error=f"SQL generation failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"primary_sql": response.data.get("primary_sql", {})}
        return {}

    def _select_model(self, difficulty: Dict[str, Any]) -> str:
        """
        Select model based on difficulty.

        Args:
            difficulty: Difficulty classification

        Returns:
            Model identifier string
        """
        diff_level = difficulty.get("difficulty", Difficulty.MODERATE.value)

        model_map = {
            Difficulty.SIMPLE.value: ModelTier.MINI.value,
            Difficulty.MODERATE.value: ModelTier.STANDARD.value,
            Difficulty.CHALLENGING.value: ModelTier.ADVANCED.value,
        }

        return model_map.get(diff_level, ModelTier.STANDARD.value)

    def _generate_sql(self, state: Dict[str, Any], model: str) -> Dict[str, Any]:
        """
        Generate SQL using LLM.

        Args:
            state: Current state
            model: Model to use

        Returns:
            SQL result dictionary
        """
        # Build comprehensive prompt
        prompt = self._build_generation_prompt(state)

        # Call LLM
        response = self.call_llm(
            messages=self.create_messages(prompt),
            model=model,
            temperature=0.0  # Low temperature for deterministic SQL
        )

        sql = response["content"].strip()

        # Clean SQL (remove markdown code blocks if present)
        sql = self._clean_sql(sql)

        # Generate explanation
        explanation = self._generate_explanation(sql, state)

        return {
            "sql": sql,
            "explanation": explanation,
            "confidence": self._assess_confidence(sql, state),
            "model_used": model
        }

    def _build_generation_prompt(self, state: Dict[str, Any]) -> str:
        """
        Build comprehensive prompt for SQL generation.

        Args:
            state: Current state

        Returns:
            Prompt string
        """
        parts = []

        # 1. Question - prefer clarified question if available
        original_question = state.get("question", "")
        clarified_question = state.get("clarified_question", "")

        if clarified_question and clarified_question != original_question:
            parts.append(f"ORIGINAL QUESTION:\n{original_question}")
            parts.append(f"\nCLARIFIED QUESTION (use this interpretation):\n{clarified_question}")
        else:
            parts.append(f"QUESTION:\n{original_question}")

        # 2. Human guidance if available (critical for ambiguous questions)
        human_guidance = state.get("human_guidance", {})
        if human_guidance.get("guidance_provided"):
            likely_intent = human_guidance.get("likely_intent", {})
            if likely_intent:
                parts.append(f"\nINTENT CLARIFICATION:")
                parts.append(f"  What user wants: {likely_intent.get('what_user_wants', '')}")
                constraints = likely_intent.get('key_constraints', [])
                if constraints:
                    parts.append(f"  Key constraints: {', '.join(constraints)}")
                parts.append(f"  Expected result: {likely_intent.get('expected_result_type', 'unknown')}")

            # Semantic clarifications (CRITICAL for correct SQL generation)
            semantic = human_guidance.get("semantic_clarifications", {})
            if semantic:
                parts.append(f"\nSEMANTIC MEANINGS (use these interpretations):")
                for term, meaning in semantic.items():
                    parts.append(f"  - '{term}' means: {meaning}")

        # 2b. Verified semantics from ClarityVerifier (takes precedence if available)
        verified_clarity = state.get("verified_clarity", {})
        verified_semantics = state.get("verified_semantics", {})

        if verified_clarity.get("verification_performed"):
            parts.append(f"\nVERIFIED UNDERSTANDING (IMPORTANT - use this interpretation):")
            final_understanding = verified_clarity.get("final_understanding", {})
            if final_understanding:
                parts.append(f"  User wants: {final_understanding.get('what_user_wants', '')}")

            # Use verified semantics (these override previous ones)
            v_semantics = verified_clarity.get("semantic_clarifications", {}) or verified_semantics
            if v_semantics:
                parts.append(f"\nCRITICAL SEMANTIC RULES (MUST follow):")
                for term, meaning in v_semantics.items():
                    parts.append(f"  - '{term}' = {meaning}")

            # If there was a correction, emphasize it
            if not verified_clarity.get("was_correct", True):
                parts.append(f"\n  NOTE: Initial interpretation was CORRECTED. Use the verified understanding above.")

        # 3. Evidence if available
        evidence = state.get("evidence", "")
        if evidence:
            parts.append(f"\nEVIDENCE:\n{evidence}")

        # 3. Schema (from DOMAIN_CONTEXT)
        domain_context = state.get("DOMAIN_CONTEXT", {})
        schema_str = self._format_schema(domain_context)
        if schema_str:
            parts.append(f"\nSCHEMA:\n{schema_str}")

        # 4. Value mappings (critical for correct filtering)
        resolved_values = state.get("resolved_values", {})
        values_str = self._format_value_mappings(resolved_values, domain_context)
        if values_str:
            parts.append(f"\nVALUE MAPPINGS (use database_value in SQL):\n{values_str}")

        # 5. Blueprint
        blueprint = state.get("query_blueprint", {})
        blueprint_str = self._format_blueprint(blueprint)
        if blueprint_str:
            parts.append(f"\nQUERY BLUEPRINT:\n{blueprint_str}")

        # 6. Similar examples (from RAG)
        rag_examples = state.get("rag_examples", {})
        examples_str = self._format_examples(rag_examples)
        if examples_str:
            parts.append(f"\nSIMILAR EXAMPLES:\n{examples_str}")

        # 7. Question type context
        question_type = state.get("question_type", {})
        if question_type:
            parts.append(f"\nQUERY TYPE: {question_type.get('question_type', 'unknown')}")
            parts.append(f"EXPECTED: {question_type.get('expected_output_description', '')}")

        # 8. Final instruction
        parts.append("\nGenerate the SQL query. Output ONLY the SQL, no explanations.")

        return "\n".join(parts)

    def _format_schema(self, domain_context: Dict[str, Any]) -> str:
        """Format schema for prompt."""
        tables = domain_context.get("tables", {})
        columns = domain_context.get("columns", {})
        relationships = domain_context.get("relationships", [])

        lines = []

        for table_name, table_info in tables.items():
            lines.append(f"TABLE: {table_name}")

            # Get columns for this table
            table_cols = []
            for col_full, col_info in columns.items():
                if col_info.get("table") == table_name:
                    col_name = col_info.get("column", col_full.split(".")[-1])
                    col_type = col_info.get("type", "")
                    pk = " [PK]" if col_info.get("is_pk") else ""
                    table_cols.append(f"  - {col_name}: {col_type}{pk}")

            lines.extend(table_cols)

            # Foreign keys
            fks = table_info.get("foreign_keys", [])
            for fk in fks:
                lines.append(f"  FK: {fk.get('from_column')} -> {fk.get('to_table')}.{fk.get('to_column')}")

            lines.append("")

        return "\n".join(lines)

    def _format_value_mappings(
        self,
        resolved_values: Dict[str, Any],
        domain_context: Dict[str, Any]
    ) -> str:
        """Format value mappings for prompt."""
        lines = []

        # From resolved values
        for rv in resolved_values.get("resolved_values", []):
            natural = rv.get("natural_value", "")
            db_val = rv.get("database_value", "")
            column = rv.get("column", "")
            lines.append(f"  '{natural}' -> Use '{db_val}' for column {column}")

        # Critical value mappings from domain context
        value_dict = domain_context.get("value_dictionary", {})
        # Only add high-confidence mappings not already in resolved
        resolved_naturals = {rv.get("natural_value", "").lower() for rv in resolved_values.get("resolved_values", [])}

        for natural, info in list(value_dict.items())[:10]:
            if natural not in resolved_naturals and info.get("confidence", 0) >= 0.9:
                lines.append(f"  '{natural}' -> '{info.get('value')}' (column: {info.get('column')})")

        return "\n".join(lines)

    def _format_blueprint(self, blueprint: Dict[str, Any]) -> str:
        """Format blueprint for prompt."""
        lines = []

        # SELECT
        select = blueprint.get("select", {})
        elements = select.get("elements", [])
        if elements:
            select_parts = []
            for e in elements:
                expr = e.get("expression", "")
                alias = e.get("alias")
                if alias:
                    select_parts.append(f"{expr} AS {alias}")
                else:
                    select_parts.append(expr)
            distinct = "DISTINCT " if select.get("distinct") else ""
            lines.append(f"SELECT {distinct}{', '.join(select_parts)}")

        # FROM
        from_clause = blueprint.get("from_clause", {})
        if from_clause.get("base_table"):
            lines.append(f"FROM {from_clause['base_table']}")

        # JOINs
        for join in blueprint.get("joins", []):
            join_type = join.get("type", "INNER JOIN")
            table = join.get("table", "")
            condition = join.get("condition", "")
            lines.append(f"{join_type} {table} ON {condition}")

        # WHERE
        where = blueprint.get("where", {})
        conditions = where.get("conditions", [])
        if conditions:
            logic = where.get("logic", "AND")
            cond_parts = []
            for c in conditions:
                col = c.get("column", "")
                op = c.get("operator", "=")
                val = c.get("value", "")
                # Quote string values
                if isinstance(val, str) and val not in ["NULL", "NOT NULL"]:
                    val = f"'{val}'"
                cond_parts.append(f"{col} {op} {val}")
            lines.append(f"WHERE {f' {logic} '.join(cond_parts)}")

        # GROUP BY
        group_by = blueprint.get("group_by", [])
        if group_by:
            lines.append(f"GROUP BY {', '.join(group_by)}")

        # HAVING
        having = blueprint.get("having", {})
        having_conds = having.get("conditions", [])
        if having_conds:
            # Similar to WHERE
            pass

        # ORDER BY
        order_by = blueprint.get("order_by", [])
        if order_by:
            order_parts = [f"{o['column']} {o.get('direction', 'ASC')}" for o in order_by]
            lines.append(f"ORDER BY {', '.join(order_parts)}")

        # LIMIT
        if blueprint.get("limit"):
            lines.append(f"LIMIT {blueprint['limit']}")

        return "\n".join(lines)

    def _format_examples(self, rag_examples: Dict[str, Any]) -> str:
        """Format RAG examples for prompt."""
        examples = rag_examples.get("examples", [])

        if not examples:
            return ""

        lines = []
        # Only include same-domain examples
        same_domain = [e for e in examples if e.get("same_domain")][:3]

        for i, ex in enumerate(same_domain, 1):
            lines.append(f"Example {i}:")
            lines.append(f"  Q: {ex.get('question', '')}")
            lines.append(f"  SQL: {ex.get('sql', '')}")

        return "\n".join(lines)

    def _clean_sql(self, sql: str) -> str:
        """Clean SQL output from LLM."""
        # Remove markdown code blocks
        if sql.startswith("```"):
            lines = sql.split("\n")
            # Remove first and last lines if they're code block markers
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            sql = "\n".join(lines)

        # Remove leading/trailing whitespace
        sql = sql.strip()

        # Remove trailing semicolon (BIRD benchmark format)
        if sql.endswith(";"):
            sql = sql[:-1].strip()

        return sql

    def _generate_explanation(self, sql: str, state: Dict[str, Any]) -> str:
        """Generate brief explanation of the SQL."""
        question_type = state.get("question_type", {})
        q_type = question_type.get("question_type", "")

        explanation_parts = []

        if "COUNT" in sql.upper():
            explanation_parts.append("Counts records")
        if "SUM" in sql.upper():
            explanation_parts.append("Sums values")
        if "AVG" in sql.upper():
            explanation_parts.append("Calculates average")
        if "JOIN" in sql.upper():
            explanation_parts.append("Joins multiple tables")
        if "GROUP BY" in sql.upper():
            explanation_parts.append("Groups by category")
        if "ORDER BY" in sql.upper():
            explanation_parts.append("Orders results")
        if "WHERE" in sql.upper():
            explanation_parts.append("Filters data")

        if explanation_parts:
            return ". ".join(explanation_parts) + f" for {q_type} query."
        return f"Generated for {q_type} query."

    def _assess_confidence(self, sql: str, state: Dict[str, Any]) -> float:
        """Assess confidence in generated SQL."""
        confidence = 0.7  # Base confidence

        # Increase if we have resolved values
        resolved = state.get("resolved_values", {})
        if resolved.get("resolved_values"):
            confidence += 0.1

        # Increase if blueprint was complete
        blueprint = state.get("query_blueprint", {})
        if blueprint.get("from_clause", {}).get("base_table"):
            confidence += 0.1

        # Increase if we have similar examples
        rag = state.get("rag_examples", {})
        same_domain = [e for e in rag.get("examples", []) if e.get("same_domain")]
        if same_domain:
            confidence += 0.1

        # Decrease if query is complex
        if sql.upper().count("SELECT") > 1:  # Subquery
            confidence -= 0.1

        return min(max(confidence, 0.3), 0.99)

    def format_sql_for_prompt(self, sql_result: Dict[str, Any]) -> str:
        """
        Format SQL result for display.

        Args:
            sql_result: SQL generation result

        Returns:
            Formatted string
        """
        lines = [
            "GENERATED SQL:",
            sql_result.get("sql", ""),
            f"\nExplanation: {sql_result.get('explanation', '')}",
            f"Confidence: {sql_result.get('confidence', 0):.2f}",
            f"Model: {sql_result.get('model_used', 'unknown')}"
        ]
        return "\n".join(lines)
