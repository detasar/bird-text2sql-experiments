"""
SQL Executor Agent

Executes SQL queries against the database and captures results.
Handles:
- Safe execution with timeouts
- Result capture and formatting
- Error handling
"""

import sqlite3
import logging
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

from src.agents.base import StatelessAgent, AgentResponse
from src.config import Config


class SQLExecutor(StatelessAgent):
    """
    Agent for executing SQL queries.

    Executes generated SQL against the database and captures:
    - Success/failure status
    - Result data
    - Row count
    - Column names
    - Error messages
    """

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None,
        timeout: int = 30
    ):
        """
        Initialize the SQL executor.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
            timeout: Query timeout in seconds
        """
        super().__init__(config=config, task_type="sql_executor", logger=logger)
        self.timeout = timeout

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Execute SQL from state.

        Expected state keys:
            - primary_sql or voting_result: SQL to execute
            - db_path: Path to database

        Returns:
            AgentResponse with execution_result data
        """
        # Validate required state
        error = self.validate_state_requirements(state, ["db_path"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        # Get SQL to execute
        sql = self._get_sql_to_execute(state)
        if not sql:
            return AgentResponse(
                success=False,
                data={},
                error="No SQL to execute"
            )

        db_path = state["db_path"]

        # Check database exists
        if not Path(db_path).exists():
            return AgentResponse(
                success=False,
                data={},
                error=f"Database not found: {db_path}"
            )

        try:
            result = self._execute_sql(db_path, sql)
            return AgentResponse(
                success=True,
                data={"execution_result": result}
            )

        except Exception as e:
            self.logger.exception(f"Execution failed: {sql[:100]}...")
            return AgentResponse(
                success=False,
                data={
                    "execution_result": {
                        "success": False,
                        "result": None,
                        "row_count": None,
                        "columns": None,
                        "error": str(e)
                    }
                },
                error=f"Execution failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        result = response.data.get("execution_result", {})
        updates = {"execution_result": result}

        # Set execution_failed flag
        if not result.get("success", False):
            updates["execution_failed"] = True

        return updates

    def _get_sql_to_execute(self, state: Dict[str, Any]) -> Optional[str]:
        """
        Get SQL query to execute from state.

        Priority:
        1. refined_sql (if available)
        2. voting_result.winning_sql
        3. primary_sql.sql

        Args:
            state: Current state

        Returns:
            SQL string or None
        """
        # Check refined SQL
        refined = state.get("refined_sql", {})
        if refined.get("sql"):
            return refined["sql"]

        # Check voting result
        voting = state.get("voting_result", {})
        if voting.get("winning_sql"):
            return voting["winning_sql"]

        # Check primary SQL
        primary = state.get("primary_sql", {})
        if primary.get("sql"):
            return primary["sql"]

        return None

    def _execute_sql(self, db_path: str, sql: str) -> Dict[str, Any]:
        """
        Execute SQL against the database.

        Args:
            db_path: Path to SQLite database
            sql: SQL query to execute

        Returns:
            Execution result dictionary
        """
        conn = None
        try:
            conn = sqlite3.connect(db_path, timeout=self.timeout)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            # Execute query
            cursor.execute(sql)

            # Fetch results
            rows = cursor.fetchall()

            # Get column names
            columns = [desc[0] for desc in cursor.description] if cursor.description else []

            # Convert rows to list of dicts
            result_data = [dict(row) for row in rows]

            return {
                "success": True,
                "result": result_data,
                "row_count": len(result_data),
                "columns": columns,
                "error": None
            }

        except sqlite3.Error as e:
            return {
                "success": False,
                "result": None,
                "row_count": None,
                "columns": None,
                "error": str(e)
            }

        finally:
            if conn:
                conn.close()

    def execute_and_compare(
        self,
        db_path: str,
        sql_candidates: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Execute multiple SQL candidates and compare results.

        Args:
            db_path: Path to database
            sql_candidates: List of SQL queries

        Returns:
            List of execution results with comparison info
        """
        results = []

        for sql in sql_candidates:
            result = self._execute_sql(db_path, sql)
            result["sql"] = sql
            results.append(result)

        # Compare results for voting
        if results:
            self._add_comparison_info(results)

        return results

    def _add_comparison_info(self, results: List[Dict[str, Any]]):
        """Add comparison info to results for voting."""
        successful = [r for r in results if r.get("success")]

        if len(successful) < 2:
            return

        # Group by result
        result_groups = {}
        for r in successful:
            # Create result key (simplified - just row count and first value)
            key = self._result_key(r)
            if key not in result_groups:
                result_groups[key] = []
            result_groups[key].append(r)

        # Add vote count to each result
        for r in results:
            key = self._result_key(r) if r.get("success") else None
            if key and key in result_groups:
                r["vote_count"] = len(result_groups[key])
            else:
                r["vote_count"] = 0

    def _result_key(self, result: Dict[str, Any]) -> str:
        """Create a key for result comparison."""
        if not result.get("success"):
            return "error"

        data = result.get("result", [])
        row_count = result.get("row_count", 0)

        if row_count == 0:
            return "empty"

        # Use first row's first value as part of key
        first_value = None
        if data and isinstance(data[0], dict):
            values = list(data[0].values())
            if values:
                first_value = str(values[0])

        return f"{row_count}:{first_value}"

    def format_result_for_prompt(self, execution_result: Dict[str, Any]) -> str:
        """
        Format execution result for LLM prompts.

        Args:
            execution_result: Execution result dictionary

        Returns:
            Formatted string
        """
        if not execution_result.get("success"):
            return f"EXECUTION FAILED:\n  Error: {execution_result.get('error', 'Unknown error')}"

        lines = ["EXECUTION SUCCESS:"]
        lines.append(f"  Rows: {execution_result.get('row_count', 0)}")

        columns = execution_result.get("columns", [])
        if columns:
            lines.append(f"  Columns: {', '.join(columns)}")

        # Show sample results
        result = execution_result.get("result", [])
        if result:
            lines.append("  Sample results:")
            for row in result[:5]:
                if isinstance(row, dict):
                    row_str = ", ".join(f"{k}={v}" for k, v in list(row.items())[:5])
                    lines.append(f"    {row_str}")

        return "\n".join(lines)
