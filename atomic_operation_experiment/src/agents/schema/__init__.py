"""
Schema comprehension agents for the text-to-SQL pipeline.

These agents map question components to database schema elements:
- Entities to tables
- Attributes to columns
- Discover join paths

Agent execution order:
1. TableIdentifier - Map entities to tables
2. ColumnIdentifier - Map attributes to columns
3. JoinPathFinder - Find join paths between tables
"""

from .table_identifier import TableIdentifier
from .column_identifier import ColumnIdentifier
from .join_path_finder import JoinPathFinder
from .join_path_advisor import JoinPathAdvisor, QuickJoinAdvisor

__all__ = [
    "TableIdentifier",
    "ColumnIdentifier",
    "JoinPathFinder",
    "JoinPathAdvisor",
    "QuickJoinAdvisor"
]
