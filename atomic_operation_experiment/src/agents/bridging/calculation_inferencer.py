"""
Calculation Inferencer Agent

Infers calculations needed for the query.
Handles:
- Evidence-provided formulas
- Derived attributes (age from birth_date)
- Percentage and ratio calculations
- Aggregation expressions
"""

import re
import logging
from typing import Dict, Any, List, Optional

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class CalculationInferencer(LLMAgent):
    """
    Agent for inferring calculations needed in SQL queries.

    Identifies and translates calculations from:
    1. Evidence-provided formulas
    2. Question semantics (percentages, rates, differences)
    3. Derived attributes
    """

    SYSTEM_PROMPT = """You are a calculation inferencer for text-to-SQL conversion.
Your task is to identify calculations needed for the SQL query.

Types of calculations to detect:

1. EVIDENCE-PROVIDED FORMULAS
   - Explicit formulas in evidence (e.g., "rate = amount / 12")
   - Convert to SQL expressions

2. DERIVED ATTRIBUTES
   - Age from birth date: STRFTIME('%Y', 'now') - STRFTIME('%Y', birth_date)
   - Duration: end_date - start_date
   - Full name: first_name || ' ' || last_name

3. PERCENTAGE/RATIO CALCULATIONS
   - "percentage of X" → (COUNT with condition) * 100.0 / (total COUNT)
   - "ratio of A to B" → SUM(A) * 1.0 / SUM(B)

4. AGGREGATION EXPRESSIONS
   - "average monthly" → AVG(amount) per month
   - "total yearly" → SUM(amount) GROUP BY year

For each calculation:
- Provide the SQL expression
- List columns used
- Note if it needs subquery or CTE

Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "calculations": [
    {
      "name": "calculation name",
      "sql_expression": "SQL expression",
      "columns_used": ["table.column1", "table.column2"],
      "calculation_type": "formula|derived|percentage|aggregation",
      "needs_subquery": false,
      "alias": "result_alias"
    }
  ],
  "has_calculations": true,
  "complexity_note": "note about calculation complexity"
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the calculation inferencer.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="calculation_inferencer",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Infer calculations for the query.

        Expected state keys:
            - question: Natural language question
            - parsed_evidence: Evidence-provided calculations
            - question_type: Question classification
            - column_mappings: Mapped columns

        Returns:
            AgentResponse with calculations data
        """
        try:
            calculations = self._infer_calculations(state)

            # Set flag if calculations are needed
            has_calculations = len(calculations.get("calculations", [])) > 0

            return AgentResponse(
                success=True,
                data={
                    "calculations": calculations,
                    "has_calculation_hints": has_calculations
                }
            )

        except Exception as e:
            self.logger.exception("Failed to infer calculations")
            return AgentResponse(
                success=False,
                data={},
                error=f"Calculation inference failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {
                "calculations": response.data.get("calculations", {}),
                "has_calculation_hints": response.data.get("has_calculation_hints", False)
            }
        return {}

    def _infer_calculations(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Infer all calculations needed.

        Args:
            state: Current state

        Returns:
            Calculations result
        """
        calculations = []

        # 1. Extract from evidence
        evidence_calcs = self._extract_evidence_calculations(state)
        calculations.extend(evidence_calcs)

        # 2. Detect derived attributes
        derived_calcs = self._detect_derived_calculations(state)
        calculations.extend(derived_calcs)

        # 3. Detect percentage/ratio calculations
        ratio_calcs = self._detect_ratio_calculations(state)
        calculations.extend(ratio_calcs)

        # If we have complex calculations or few detections, use LLM
        question = state.get("question", "")
        needs_llm = (
            len(calculations) == 0 and self._question_implies_calculation(question)
        ) or any(c.get("needs_subquery") for c in calculations)

        if needs_llm:
            llm_calcs = self._llm_infer_calculations(state, calculations)
            # Merge, avoiding duplicates
            existing_names = {c["name"].lower() for c in calculations}
            for calc in llm_calcs.get("calculations", []):
                if calc.get("name", "").lower() not in existing_names:
                    calculations.append(calc)

        return {
            "calculations": calculations,
            "has_calculations": len(calculations) > 0,
            "complexity_note": self._assess_complexity(calculations)
        }

    def _extract_evidence_calculations(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract calculations from evidence.

        Args:
            state: Current state

        Returns:
            List of calculation dictionaries
        """
        parsed_evidence = state.get("parsed_evidence", {})
        evidence_calcs = parsed_evidence.get("calculations", [])
        column_mappings = state.get("column_mappings", {})

        calculations = []

        for calc in evidence_calcs:
            name = calc.get("name", "calculated_value")
            formula = calc.get("formula", "")
            columns = calc.get("columns", [])

            # Map column names to actual columns
            sql_expr = formula
            columns_used = []

            col_mapping_list = column_mappings.get("column_mappings", [])
            for col in columns:
                # Find matching column
                for mapping in col_mapping_list:
                    if mapping.get("attribute", "").lower() == col.lower():
                        actual_col = f"{mapping['table']}.{mapping['column']}"
                        sql_expr = sql_expr.replace(col, actual_col)
                        columns_used.append(actual_col)
                        break

            calculations.append({
                "name": name,
                "sql_expression": sql_expr,
                "columns_used": columns_used or columns,
                "calculation_type": "formula",
                "needs_subquery": False,
                "alias": name.replace(" ", "_")
            })

        return calculations

    def _detect_derived_calculations(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Detect derived attribute calculations.

        Args:
            state: Current state

        Returns:
            List of calculation dictionaries
        """
        question = state.get("question", "").lower()
        domain_context = state.get("DOMAIN_CONTEXT", {})
        columns = domain_context.get("columns", {})

        calculations = []

        # Age calculation patterns
        if "age" in question:
            # Look for birth date columns
            for col_full, col_info in columns.items():
                col_lower = col_full.lower()
                if "birth" in col_lower or "dob" in col_lower or "birth_date" in col_lower:
                    calculations.append({
                        "name": "age",
                        "sql_expression": f"(STRFTIME('%Y', 'now') - STRFTIME('%Y', {col_full}))",
                        "columns_used": [col_full],
                        "calculation_type": "derived",
                        "needs_subquery": False,
                        "alias": "age"
                    })
                    break

        # Duration calculation patterns
        if any(word in question for word in ["duration", "how long", "period"]):
            # Look for start/end date pairs
            start_cols = []
            end_cols = []
            for col_full, col_info in columns.items():
                col_lower = col_full.lower()
                if "start" in col_lower or "begin" in col_lower or "open" in col_lower:
                    start_cols.append(col_full)
                elif "end" in col_lower or "close" in col_lower or "finish" in col_lower:
                    end_cols.append(col_full)

            if start_cols and end_cols:
                start_col = start_cols[0]
                end_col = end_cols[0]
                calculations.append({
                    "name": "duration",
                    "sql_expression": f"JULIANDAY({end_col}) - JULIANDAY({start_col})",
                    "columns_used": [start_col, end_col],
                    "calculation_type": "derived",
                    "needs_subquery": False,
                    "alias": "duration_days"
                })

        # Year extraction patterns
        if "year" in question or "yearly" in question:
            # Look for date columns
            for col_full, col_info in columns.items():
                col_type = col_info.get("type", "").upper()
                if "DATE" in col_type or "date" in col_full.lower():
                    calculations.append({
                        "name": "year",
                        "sql_expression": f"STRFTIME('%Y', {col_full})",
                        "columns_used": [col_full],
                        "calculation_type": "derived",
                        "needs_subquery": False,
                        "alias": "year"
                    })
                    break

        return calculations

    def _detect_ratio_calculations(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Detect percentage and ratio calculations.

        Args:
            state: Current state

        Returns:
            List of calculation dictionaries
        """
        question = state.get("question", "").lower()
        question_type = state.get("question_type", {})

        calculations = []

        # Percentage patterns
        if any(word in question for word in ["percentage", "percent", "%", "proportion"]):
            q_type = question_type.get("question_type", "")

            if q_type == "RATIO_QUERY":
                calculations.append({
                    "name": "percentage",
                    "sql_expression": "CAST(filtered_count AS REAL) * 100.0 / total_count",
                    "columns_used": [],
                    "calculation_type": "percentage",
                    "needs_subquery": True,
                    "alias": "percentage"
                })

        # Ratio patterns
        if "ratio" in question:
            calculations.append({
                "name": "ratio",
                "sql_expression": "CAST(value1 AS REAL) / NULLIF(value2, 0)",
                "columns_used": [],
                "calculation_type": "percentage",
                "needs_subquery": True,
                "alias": "ratio"
            })

        # Difference patterns
        if "difference" in question or "change" in question:
            calculations.append({
                "name": "difference",
                "sql_expression": "value1 - value2",
                "columns_used": [],
                "calculation_type": "formula",
                "needs_subquery": False,
                "alias": "difference"
            })

        return calculations

    def _question_implies_calculation(self, question: str) -> bool:
        """Check if question implies a calculation."""
        calculation_indicators = [
            "percentage", "percent", "%", "ratio", "rate",
            "average", "total", "sum", "difference", "change",
            "per", "monthly", "yearly", "daily", "weekly",
            "growth", "increase", "decrease", "compare"
        ]
        question_lower = question.lower()
        return any(indicator in question_lower for indicator in calculation_indicators)

    def _llm_infer_calculations(
        self,
        state: Dict[str, Any],
        existing_calcs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Use LLM to infer calculations.

        Args:
            state: Current state
            existing_calcs: Already detected calculations

        Returns:
            LLM inference result
        """
        question = state.get("question", "")
        domain_context = state.get("DOMAIN_CONTEXT", {})
        column_mappings = state.get("column_mappings", {})

        # Build context
        context_parts = [f"Question: {question}"]

        # Add existing calculations
        if existing_calcs:
            calcs_str = ", ".join(c["name"] for c in existing_calcs)
            context_parts.append(f"\nAlready detected: {calcs_str}")

        # Add column mappings
        cols = column_mappings.get("column_mappings", [])
        if cols:
            cols_str = "\n".join(f"  - {m['table']}.{m['column']} ({m.get('usage', 'select')})" for m in cols)
            context_parts.append(f"\nMapped columns:\n{cols_str}")

        # Add question type
        question_type = state.get("question_type", {})
        if question_type:
            context_parts.append(f"\nQuestion type: {question_type.get('question_type', 'unknown')}")
            context_parts.append(f"Aggregation: {question_type.get('aggregation_scope', 'NONE')}")

        # Add evidence calculations if any
        parsed_evidence = state.get("parsed_evidence", {})
        ev_calcs = parsed_evidence.get("calculations", [])
        if ev_calcs:
            ev_str = ", ".join(f"{c['name']} = {c['formula']}" for c in ev_calcs)
            context_parts.append(f"\nEvidence formulas: {ev_str}")

        user_prompt = f"""{chr(10).join(context_parts)}

Identify any additional calculations needed for this SQL query.
Focus on calculations not yet detected.

Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        try:
            response = self.call_llm_json(
                messages=self.create_messages(user_prompt),
                model=self.default_model
            )
            return response.get("parsed", {"calculations": []})
        except Exception as e:
            self.logger.warning(f"LLM calculation inference failed: {e}")
            return {"calculations": []}

    def _assess_complexity(self, calculations: List[Dict[str, Any]]) -> str:
        """Assess overall calculation complexity."""
        if not calculations:
            return "No calculations needed"

        has_subquery = any(c.get("needs_subquery") for c in calculations)
        num_calcs = len(calculations)

        if has_subquery:
            return "Complex - requires subqueries"
        elif num_calcs > 2:
            return "Moderate - multiple calculations"
        else:
            return "Simple - inline calculations"

    def format_calculations_for_prompt(self, calculations: Dict[str, Any]) -> str:
        """
        Format calculations for LLM prompts.

        Args:
            calculations: Calculations result

        Returns:
            Formatted string
        """
        lines = ["CALCULATIONS:"]

        for calc in calculations.get("calculations", []):
            lines.append(f"  {calc['name']}: {calc['sql_expression']}")
            if calc.get("needs_subquery"):
                lines.append("    (requires subquery)")

        if calculations.get("complexity_note"):
            lines.append(f"\nComplexity: {calculations['complexity_note']}")

        return "\n".join(lines)
