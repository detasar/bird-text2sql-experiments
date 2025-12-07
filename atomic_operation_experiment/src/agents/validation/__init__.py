"""
Validation agents for the text-to-SQL pipeline.

These agents validate and refine SQL queries:
- SQLExecutor - Execute SQL and capture results
- ErrorHandler - Diagnose and fix errors

Agent execution order:
1. SQLExecutor - Execute generated SQL
2. ErrorHandler - Handle any errors (if execution failed)
"""

from .sql_executor import SQLExecutor
from .error_handler import ErrorHandler

__all__ = [
    "SQLExecutor",
    "ErrorHandler"
]
