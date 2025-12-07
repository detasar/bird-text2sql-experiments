"""
Blueprint Generator Agent

Generates a structured query blueprint before SQL synthesis.
The blueprint provides a clear plan for:
- SELECT clause elements
- FROM and JOIN structure
- WHERE conditions
- GROUP BY / HAVING
- ORDER BY / LIMIT
"""

import logging
from typing import Dict, Any, List, Optional

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class BlueprintGenerator(LLMAgent):
    """
    Agent for generating query blueprints.

    A blueprint is a structured representation of the query
    that is easier to translate to SQL than raw mappings.
    """

    SYSTEM_PROMPT = """You are a SQL query blueprint generator.
Your task is to create a detailed blueprint that will guide SQL generation.

The blueprint should specify:

1. SELECT CLAUSE
   - What columns/expressions to select
   - Aggregations (COUNT, SUM, AVG, etc.)
   - Aliases for computed fields
   - DISTINCT if needed

2. FROM CLAUSE
   - Base table
   - Join sequence with conditions

3. WHERE CLAUSE
   - Filter conditions
   - Value comparisons
   - NULL handling

4. GROUP BY CLAUSE (if aggregating)
   - Grouping columns
   - HAVING conditions if needed

5. ORDER BY CLAUSE
   - Sort columns
   - ASC/DESC direction

6. LIMIT (if applicable)

For each element, be specific about:
- Exact column names (table.column format)
- Exact values (from resolved values)
- Operators and functions

Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "select": {
    "distinct": false,
    "elements": [
      {"type": "column|aggregation|expression", "expression": "expr", "alias": "optional alias"}
    ]
  },
  "from_clause": {
    "base_table": "table_name"
  },
  "joins": [
    {"type": "INNER JOIN|LEFT JOIN", "table": "table_name", "condition": "join condition"}
  ],
  "where": {
    "conditions": [
      {"column": "table.column", "operator": "=|>|<|LIKE|IN|BETWEEN", "value": "value"}
    ],
    "logic": "AND|OR"
  },
  "group_by": ["column1", "column2"],
  "having": {
    "conditions": []
  },
  "order_by": [
    {"column": "column", "direction": "ASC|DESC"}
  ],
  "limit": null
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the blueprint generator.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="blueprint_generator",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Generate query blueprint.

        Expected state keys:
            - question: Original question
            - question_type: Question classification
            - table_mappings: Mapped tables
            - column_mappings: Mapped columns
            - join_path: Join path between tables
            - resolved_values: Resolved filter values
            - calculations: Needed calculations
            - disambiguated_intent: Resolved intent

        Returns:
            AgentResponse with query_blueprint data
        """
        try:
            blueprint = self._generate_blueprint(state)
            return AgentResponse(
                success=True,
                data={"query_blueprint": blueprint}
            )

        except Exception as e:
            self.logger.exception("Failed to generate blueprint")
            return AgentResponse(
                success=False,
                data={},
                error=f"Blueprint generation failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"query_blueprint": response.data.get("query_blueprint", {})}
        return {}

    def _generate_blueprint(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate the query blueprint.

        Args:
            state: Current state

        Returns:
            Blueprint dictionary
        """
        # Try rule-based generation first
        rule_blueprint = self._rule_based_blueprint(state)

        # Validate completeness
        is_complete = self._validate_blueprint(rule_blueprint)

        if is_complete:
            return rule_blueprint

        # Use LLM for complex cases
        llm_blueprint = self._llm_generate_blueprint(state, rule_blueprint)

        # Merge results
        return self._merge_blueprints(rule_blueprint, llm_blueprint)

    def _rule_based_blueprint(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate blueprint using rule-based logic.

        Args:
            state: Current state

        Returns:
            Blueprint dictionary
        """
        question_type = state.get("question_type", {})
        column_mappings = state.get("column_mappings", {})
        join_path = state.get("join_path", {})
        resolved_values = state.get("resolved_values", {})
        calculations = state.get("calculations", {})

        # Build SELECT
        select_elements = self._build_select_elements(
            question_type, column_mappings, calculations
        )

        # Build FROM
        base_table = join_path.get("base_table", "")

        # Build JOINs
        joins = join_path.get("joins", [])

        # Build WHERE
        where = self._build_where_conditions(resolved_values, column_mappings)

        # Build GROUP BY
        group_by = self._build_group_by(question_type, column_mappings)

        # Build ORDER BY
        order_by = self._build_order_by(question_type, column_mappings)

        # Build LIMIT
        limit = self._determine_limit(question_type)

        return {
            "select": {
                "distinct": self._needs_distinct(question_type),
                "elements": select_elements
            },
            "from_clause": {
                "base_table": base_table
            },
            "joins": joins,
            "where": where,
            "group_by": group_by,
            "having": {"conditions": []},
            "order_by": order_by,
            "limit": limit
        }

    def _build_select_elements(
        self,
        question_type: Dict[str, Any],
        column_mappings: Dict[str, Any],
        calculations: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Build SELECT clause elements."""
        elements = []
        q_type = question_type.get("question_type", "")
        agg_scope = question_type.get("aggregation_scope", "NONE")

        # Add aggregations based on question type
        if q_type == "COUNT_QUERY":
            elements.append({
                "type": "aggregation",
                "expression": "COUNT(*)",
                "alias": "count"
            })
        elif q_type == "SUM_QUERY":
            # Find column to sum
            for mapping in column_mappings.get("column_mappings", []):
                if mapping.get("usage") == "select":
                    elements.append({
                        "type": "aggregation",
                        "expression": f"SUM({mapping['table']}.{mapping['column']})",
                        "alias": "total"
                    })
                    break
        elif q_type == "AVG_QUERY":
            for mapping in column_mappings.get("column_mappings", []):
                if mapping.get("usage") == "select":
                    elements.append({
                        "type": "aggregation",
                        "expression": f"AVG({mapping['table']}.{mapping['column']})",
                        "alias": "average"
                    })
                    break

        # Add select columns
        for mapping in column_mappings.get("column_mappings", []):
            if mapping.get("usage") == "select":
                if q_type not in ["COUNT_QUERY", "SUM_QUERY", "AVG_QUERY"]:
                    elements.append({
                        "type": "column",
                        "expression": f"{mapping['table']}.{mapping['column']}",
                        "alias": None
                    })
            elif mapping.get("usage") == "group" and agg_scope == "GROUPED":
                elements.append({
                    "type": "column",
                    "expression": f"{mapping['table']}.{mapping['column']}",
                    "alias": None
                })

        # Add calculations
        for calc in calculations.get("calculations", []):
            elements.append({
                "type": "expression",
                "expression": calc["sql_expression"],
                "alias": calc.get("alias", calc["name"])
            })

        # Ensure at least one element
        if not elements:
            elements.append({
                "type": "column",
                "expression": "*",
                "alias": None
            })

        return elements

    def _build_where_conditions(
        self,
        resolved_values: Dict[str, Any],
        column_mappings: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build WHERE clause conditions."""
        conditions = []

        for resolved in resolved_values.get("resolved_values", []):
            column = resolved.get("column", "")
            operator = resolved.get("operator", "=")
            value = resolved.get("database_value", "")

            if column and value:
                conditions.append({
                    "column": column,
                    "operator": operator,
                    "value": value
                })

        # Add filter conditions from column mappings
        for mapping in column_mappings.get("column_mappings", []):
            if mapping.get("usage") == "filter":
                # This will be handled by resolved values
                pass

        return {
            "conditions": conditions,
            "logic": "AND"
        }

    def _build_group_by(
        self,
        question_type: Dict[str, Any],
        column_mappings: Dict[str, Any]
    ) -> List[str]:
        """Build GROUP BY columns."""
        agg_scope = question_type.get("aggregation_scope", "NONE")

        if agg_scope != "GROUPED":
            return []

        group_cols = []
        for mapping in column_mappings.get("column_mappings", []):
            if mapping.get("usage") == "group":
                group_cols.append(f"{mapping['table']}.{mapping['column']}")

        return group_cols

    def _build_order_by(
        self,
        question_type: Dict[str, Any],
        column_mappings: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """Build ORDER BY elements."""
        q_type = question_type.get("question_type", "")

        order_elements = []

        if q_type == "MAX_QUERY":
            for mapping in column_mappings.get("column_mappings", []):
                if mapping.get("usage") == "select":
                    order_elements.append({
                        "column": f"{mapping['table']}.{mapping['column']}",
                        "direction": "DESC"
                    })
                    break
        elif q_type == "MIN_QUERY":
            for mapping in column_mappings.get("column_mappings", []):
                if mapping.get("usage") == "select":
                    order_elements.append({
                        "column": f"{mapping['table']}.{mapping['column']}",
                        "direction": "ASC"
                    })
                    break

        return order_elements

    def _determine_limit(self, question_type: Dict[str, Any]) -> Optional[int]:
        """Determine LIMIT value."""
        q_type = question_type.get("question_type", "")
        cardinality = question_type.get("result_cardinality", "")

        if cardinality == "SINGLE_ROW":
            return 1
        elif q_type in ["MAX_QUERY", "MIN_QUERY"]:
            return 1

        return None

    def _needs_distinct(self, question_type: Dict[str, Any]) -> bool:
        """Determine if DISTINCT is needed."""
        q_type = question_type.get("question_type", "")
        return q_type == "LIST_QUERY"

    def _validate_blueprint(self, blueprint: Dict[str, Any]) -> bool:
        """Validate blueprint completeness."""
        # Must have at least SELECT and FROM
        select = blueprint.get("select", {})
        from_clause = blueprint.get("from_clause", {})

        if not select.get("elements"):
            return False

        if not from_clause.get("base_table"):
            return False

        return True

    def _llm_generate_blueprint(
        self,
        state: Dict[str, Any],
        partial_blueprint: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Use LLM to generate/complete blueprint.

        Args:
            state: Current state
            partial_blueprint: Rule-based partial result

        Returns:
            LLM-generated blueprint
        """
        question = state.get("question", "")
        question_type = state.get("question_type", {})

        # Build comprehensive context
        context_parts = [f"Question: {question}"]

        # Add question type
        context_parts.append(f"\nQuestion type: {question_type.get('question_type', 'unknown')}")
        context_parts.append(f"Cardinality: {question_type.get('result_cardinality', 'unknown')}")
        context_parts.append(f"Aggregation: {question_type.get('aggregation_scope', 'NONE')}")

        # Add table mappings
        table_mappings = state.get("table_mappings", {})
        tables_str = ", ".join(m.get("table", "") for m in table_mappings.get("table_mappings", []))
        context_parts.append(f"\nTables: {tables_str}")

        # Add column mappings
        column_mappings = state.get("column_mappings", {})
        cols_str = ", ".join(
            f"{m['table']}.{m['column']} ({m.get('usage', 'select')})"
            for m in column_mappings.get("column_mappings", [])
        )
        context_parts.append(f"Columns: {cols_str}")

        # Add join path
        join_path = state.get("join_path", {})
        if join_path.get("joins"):
            joins_str = " -> ".join(j["table"] for j in join_path["joins"])
            context_parts.append(f"Joins: {join_path.get('base_table')} -> {joins_str}")

        # Add resolved values
        resolved = state.get("resolved_values", {})
        if resolved.get("resolved_values"):
            values_str = ", ".join(
                f"{r['column']} {r['operator']} '{r['database_value']}'"
                for r in resolved["resolved_values"]
            )
            context_parts.append(f"Filters: {values_str}")

        # Add calculations
        calcs = state.get("calculations", {})
        if calcs.get("calculations"):
            calcs_str = ", ".join(c["name"] for c in calcs["calculations"])
            context_parts.append(f"Calculations: {calcs_str}")

        # Add partial blueprint if any
        if partial_blueprint.get("from_clause", {}).get("base_table"):
            context_parts.append(f"\nPartial blueprint available")

        user_prompt = f"""{chr(10).join(context_parts)}

Generate a complete query blueprint for this question.
Be specific about column names and values.

Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        try:
            response = self.call_llm_json(
                messages=self.create_messages(user_prompt),
                model=self.default_model
            )
            return response.get("parsed", {})
        except Exception as e:
            self.logger.warning(f"LLM blueprint generation failed: {e}")
            return {}

    def _merge_blueprints(
        self,
        rule_blueprint: Dict[str, Any],
        llm_blueprint: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Merge rule-based and LLM blueprints.

        Args:
            rule_blueprint: Rule-based result
            llm_blueprint: LLM result

        Returns:
            Merged blueprint
        """
        # Prefer LLM for structure if available, rule-based for specific values
        merged = {
            "select": llm_blueprint.get("select") or rule_blueprint.get("select", {}),
            "from_clause": rule_blueprint.get("from_clause") or llm_blueprint.get("from_clause", {}),
            "joins": rule_blueprint.get("joins") or llm_blueprint.get("joins", []),
            "where": rule_blueprint.get("where") if rule_blueprint.get("where", {}).get("conditions") else llm_blueprint.get("where", {}),
            "group_by": rule_blueprint.get("group_by") or llm_blueprint.get("group_by", []),
            "having": llm_blueprint.get("having") or rule_blueprint.get("having", {}),
            "order_by": rule_blueprint.get("order_by") or llm_blueprint.get("order_by", []),
            "limit": rule_blueprint.get("limit") or llm_blueprint.get("limit")
        }

        return merged

    def format_blueprint_for_prompt(self, blueprint: Dict[str, Any]) -> str:
        """
        Format blueprint for LLM prompts.

        Args:
            blueprint: Query blueprint

        Returns:
            Formatted string
        """
        lines = ["QUERY BLUEPRINT:"]

        # SELECT
        select = blueprint.get("select", {})
        elements = select.get("elements", [])
        if elements:
            select_str = ", ".join(
                e.get("expression", "") + (f" AS {e['alias']}" if e.get("alias") else "")
                for e in elements
            )
            distinct = "DISTINCT " if select.get("distinct") else ""
            lines.append(f"  SELECT {distinct}{select_str}")

        # FROM
        from_clause = blueprint.get("from_clause", {})
        if from_clause.get("base_table"):
            lines.append(f"  FROM {from_clause['base_table']}")

        # JOINs
        for join in blueprint.get("joins", []):
            lines.append(f"  {join.get('type', 'JOIN')} {join.get('table')} ON {join.get('condition')}")

        # WHERE
        where = blueprint.get("where", {})
        conditions = where.get("conditions", [])
        if conditions:
            cond_str = f" {where.get('logic', 'AND')} ".join(
                f"{c['column']} {c['operator']} '{c['value']}'"
                for c in conditions
            )
            lines.append(f"  WHERE {cond_str}")

        # GROUP BY
        group_by = blueprint.get("group_by", [])
        if group_by:
            lines.append(f"  GROUP BY {', '.join(group_by)}")

        # ORDER BY
        order_by = blueprint.get("order_by", [])
        if order_by:
            order_str = ", ".join(
                f"{o['column']} {o.get('direction', 'ASC')}"
                for o in order_by
            )
            lines.append(f"  ORDER BY {order_str}")

        # LIMIT
        if blueprint.get("limit"):
            lines.append(f"  LIMIT {blueprint['limit']}")

        return "\n".join(lines)
