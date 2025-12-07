"""
Error Handler Agent

Diagnoses SQL errors and attempts to fix them.
Handles:
- Syntax errors
- Missing tables/columns
- Type mismatches
- Constraint violations
"""

import re
import logging
from typing import Dict, Any, List, Optional, Tuple

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class ErrorHandler(LLMAgent):
    """
    Agent for handling SQL execution errors.

    Diagnoses errors and attempts to generate corrected SQL.
    """

    SYSTEM_PROMPT = """You are a SQL error diagnostician and fixer.
Your task is to analyze SQL execution errors and generate corrected queries.

Common error types:

1. SYNTAX ERRORS
   - Mismatched parentheses
   - Missing commas or keywords
   - Invalid SQL syntax

2. MISSING OBJECT ERRORS
   - "no such table" - table name is wrong
   - "no such column" - column name is wrong

3. TYPE ERRORS
   - Type mismatch in comparisons
   - Invalid type for function

4. LOGICAL ERRORS
   - GROUP BY errors (missing columns)
   - Aggregation errors
   - NULL handling issues

For each error:
1. Identify the error type and root cause
2. Explain what went wrong
3. Provide corrected SQL

Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "error_type": "SYNTAX|MISSING_TABLE|MISSING_COLUMN|TYPE_ERROR|LOGIC_ERROR|UNKNOWN",
  "root_cause": "description of what went wrong",
  "fix_strategy": "how to fix it",
  "corrected_sql": "fixed SQL query",
  "confidence": 0.0-1.0,
  "notes": "any additional notes"
}"""

    # Common error patterns
    ERROR_PATTERNS = {
        "no such table": ("MISSING_TABLE", "Table name is incorrect"),
        "no such column": ("MISSING_COLUMN", "Column name is incorrect"),
        "syntax error": ("SYNTAX", "SQL syntax is invalid"),
        "aggregate": ("LOGIC_ERROR", "Aggregation issue"),
        "group by": ("LOGIC_ERROR", "GROUP BY clause issue"),
        "type mismatch": ("TYPE_ERROR", "Data type mismatch"),
        "ambiguous": ("MISSING_COLUMN", "Column reference is ambiguous"),
        "operand": ("TYPE_ERROR", "Operator type issue"),
    }

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None,
        max_retries: int = 3
    ):
        """
        Initialize the error handler.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
            max_retries: Maximum correction attempts
        """
        super().__init__(
            config=config,
            task_type="error_diagnostician",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )
        self.max_retries = max_retries

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Handle SQL execution error.

        Expected state keys:
            - execution_result: Contains error
            - primary_sql: Original SQL
            - DOMAIN_CONTEXT: For schema info

        Returns:
            AgentResponse with error_diagnosis and refined_sql
        """
        execution_result = state.get("execution_result", {})

        # Check if there's actually an error
        if execution_result.get("success", False):
            return AgentResponse(
                success=True,
                data={
                    "error_diagnosis": None,
                    "needs_refinement": False
                }
            )

        error_msg = execution_result.get("error", "")
        if not error_msg:
            return AgentResponse(
                success=True,
                data={
                    "error_diagnosis": None,
                    "needs_refinement": False
                }
            )

        # Get iteration count
        iteration = state.get("refinement_iteration", 0)

        if iteration >= self.max_retries:
            return AgentResponse(
                success=False,
                data={},
                error=f"Max refinement iterations ({self.max_retries}) exceeded"
            )

        try:
            diagnosis = self._diagnose_and_fix(state, error_msg)
            return AgentResponse(
                success=True,
                data={
                    "error_diagnosis": diagnosis,
                    "refined_sql": {
                        "sql": diagnosis.get("corrected_sql", ""),
                        "fix_applied": diagnosis.get("fix_strategy", ""),
                        "iteration": iteration + 1
                    },
                    "needs_refinement": bool(diagnosis.get("corrected_sql"))
                }
            )

        except Exception as e:
            self.logger.exception(f"Error handling failed: {error_msg}")
            return AgentResponse(
                success=False,
                data={},
                error=f"Error handling failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            updates = {
                "error_diagnosis": response.data.get("error_diagnosis"),
                "needs_refinement": response.data.get("needs_refinement", False)
            }

            refined = response.data.get("refined_sql")
            if refined and refined.get("sql"):
                updates["refined_sql"] = refined
                updates["refinement_iteration"] = refined.get("iteration", 1)

            return updates
        return {}

    def _diagnose_and_fix(
        self,
        state: Dict[str, Any],
        error_msg: str
    ) -> Dict[str, Any]:
        """
        Diagnose error and generate fix.

        Args:
            state: Current state
            error_msg: Error message from execution

        Returns:
            Diagnosis and fix dictionary
        """
        # Quick pattern matching for common errors
        quick_fix = self._try_quick_fix(state, error_msg)
        if quick_fix:
            return quick_fix

        # Use LLM for complex errors
        return self._llm_diagnose(state, error_msg)

    def _try_quick_fix(
        self,
        state: Dict[str, Any],
        error_msg: str
    ) -> Optional[Dict[str, Any]]:
        """
        Try quick pattern-based fixes.

        Args:
            state: Current state
            error_msg: Error message

        Returns:
            Quick fix result or None
        """
        error_lower = error_msg.lower()
        original_sql = state.get("primary_sql", {}).get("sql", "")
        domain_context = state.get("DOMAIN_CONTEXT", {})

        # Detect error type
        error_type = "UNKNOWN"
        error_hint = ""
        for pattern, (etype, hint) in self.ERROR_PATTERNS.items():
            if pattern in error_lower:
                error_type = etype
                error_hint = hint
                break

        # Try to fix missing table
        if error_type == "MISSING_TABLE":
            # Extract table name from error
            match = re.search(r"no such table:\s*(\w+)", error_lower)
            if match:
                wrong_table = match.group(1)
                tables = domain_context.get("tables", {})

                # Find similar table
                correct_table = self._find_similar_name(wrong_table, list(tables.keys()))
                if correct_table:
                    fixed_sql = re.sub(
                        rf'\b{wrong_table}\b',
                        correct_table,
                        original_sql,
                        flags=re.IGNORECASE
                    )
                    return {
                        "error_type": error_type,
                        "root_cause": f"Table '{wrong_table}' doesn't exist",
                        "fix_strategy": f"Replaced '{wrong_table}' with '{correct_table}'",
                        "corrected_sql": fixed_sql,
                        "confidence": 0.85,
                        "notes": "Quick fix - table name correction"
                    }

        # Try to fix missing column
        if error_type == "MISSING_COLUMN":
            match = re.search(r"no such column:\s*(\w+(?:\.\w+)?)", error_lower)
            if match:
                wrong_col = match.group(1)
                columns = domain_context.get("columns", {})

                # Get all column names
                col_names = []
                for full_name, info in columns.items():
                    col_names.append(full_name)
                    col_names.append(info.get("column", ""))

                correct_col = self._find_similar_name(wrong_col, col_names)
                if correct_col:
                    # Use full qualified name if found
                    for full_name, info in columns.items():
                        if info.get("column") == correct_col or full_name == correct_col:
                            correct_col = full_name
                            break

                    fixed_sql = re.sub(
                        rf'\b{re.escape(wrong_col)}\b',
                        correct_col,
                        original_sql,
                        flags=re.IGNORECASE
                    )
                    return {
                        "error_type": error_type,
                        "root_cause": f"Column '{wrong_col}' doesn't exist",
                        "fix_strategy": f"Replaced '{wrong_col}' with '{correct_col}'",
                        "corrected_sql": fixed_sql,
                        "confidence": 0.8,
                        "notes": "Quick fix - column name correction"
                    }

        # Ambiguous column - qualify with table name
        if "ambiguous" in error_lower:
            match = re.search(r"ambiguous column name:\s*(\w+)", error_lower)
            if match:
                ambig_col = match.group(1)
                columns = domain_context.get("columns", {})

                # Find tables that have this column
                tables_with_col = []
                for full_name, info in columns.items():
                    if info.get("column", "").lower() == ambig_col.lower():
                        tables_with_col.append(full_name)

                if tables_with_col:
                    # Use first matching table
                    qualified = tables_with_col[0]
                    fixed_sql = re.sub(
                        rf'\b(?<!\.)({ambig_col})\b',
                        qualified,
                        original_sql,
                        flags=re.IGNORECASE
                    )
                    return {
                        "error_type": "MISSING_COLUMN",
                        "root_cause": f"Column '{ambig_col}' is ambiguous",
                        "fix_strategy": f"Qualified as '{qualified}'",
                        "corrected_sql": fixed_sql,
                        "confidence": 0.75,
                        "notes": "Quick fix - column qualification"
                    }

        return None

    def _find_similar_name(
        self,
        target: str,
        candidates: List[str]
    ) -> Optional[str]:
        """Find most similar name from candidates."""
        from difflib import SequenceMatcher

        target_lower = target.lower()
        best_match = None
        best_score = 0

        for candidate in candidates:
            candidate_lower = candidate.lower()

            # Exact match (case-insensitive)
            if target_lower == candidate_lower:
                return candidate

            # Similarity score
            score = SequenceMatcher(None, target_lower, candidate_lower).ratio()
            if score > best_score and score > 0.6:
                best_score = score
                best_match = candidate

        return best_match

    def _llm_diagnose(
        self,
        state: Dict[str, Any],
        error_msg: str
    ) -> Dict[str, Any]:
        """
        Use LLM to diagnose and fix error.

        Args:
            state: Current state
            error_msg: Error message

        Returns:
            Diagnosis dictionary
        """
        original_sql = state.get("primary_sql", {}).get("sql", "")
        question = state.get("question", "")
        domain_context = state.get("DOMAIN_CONTEXT", {})

        # Build context
        context_parts = [
            f"ORIGINAL QUESTION:\n{question}",
            f"\nFAILED SQL:\n{original_sql}",
            f"\nERROR MESSAGE:\n{error_msg}"
        ]

        # Add schema
        tables = domain_context.get("tables", {})
        if tables:
            tables_str = []
            for table, info in tables.items():
                cols = info.get("columns", [])
                tables_str.append(f"  {table}: {', '.join(cols[:10])}")
            context_parts.append(f"\nAVAILABLE TABLES:\n" + "\n".join(tables_str))

        # Add value mappings if relevant
        if "no such column" in error_msg.lower() or "syntax" in error_msg.lower():
            resolved = state.get("resolved_values", {})
            if resolved.get("resolved_values"):
                vals_str = ", ".join(
                    f"'{r['natural_value']}' -> '{r['database_value']}'"
                    for r in resolved["resolved_values"]
                )
                context_parts.append(f"\nVALUE MAPPINGS:\n  {vals_str}")

        user_prompt = f"""{chr(10).join(context_parts)}

Diagnose this SQL error and provide a corrected query.
Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        try:
            response = self.call_llm_json(
                messages=self.create_messages(user_prompt),
                model=self.default_model
            )
            return response.get("parsed", {
                "error_type": "UNKNOWN",
                "root_cause": "Unable to diagnose",
                "corrected_sql": "",
                "confidence": 0.0
            })
        except Exception as e:
            self.logger.warning(f"LLM diagnosis failed: {e}")
            return {
                "error_type": "UNKNOWN",
                "root_cause": f"Diagnosis failed: {str(e)}",
                "corrected_sql": "",
                "confidence": 0.0
            }

    def format_diagnosis_for_prompt(self, diagnosis: Dict[str, Any]) -> str:
        """
        Format diagnosis for display.

        Args:
            diagnosis: Diagnosis dictionary

        Returns:
            Formatted string
        """
        if not diagnosis:
            return "No diagnosis available"

        lines = [
            "ERROR DIAGNOSIS:",
            f"  Type: {diagnosis.get('error_type', 'UNKNOWN')}",
            f"  Cause: {diagnosis.get('root_cause', '')}",
            f"  Fix: {diagnosis.get('fix_strategy', '')}",
            f"  Confidence: {diagnosis.get('confidence', 0):.2f}"
        ]

        if diagnosis.get("corrected_sql"):
            lines.append(f"\nCorrected SQL:\n{diagnosis['corrected_sql']}")

        return "\n".join(lines)
