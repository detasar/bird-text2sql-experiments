"""
Join Path Finder Agent

Discovers the optimal join path between tables needed for a query.
Uses:
- Foreign key relationships
- Knowledge graph paths
- Domain context patterns
"""

import logging
from typing import Dict, Any, List, Optional, Tuple, Set
from collections import defaultdict, deque

from src.agents.base import StatelessAgent, AgentResponse
from src.config import Config


class JoinPathFinder(StatelessAgent):
    """
    Agent for finding join paths between tables.

    Uses BFS to find shortest paths and considers:
    - Foreign key relationships
    - Learned join patterns from ontology
    - Junction tables for many-to-many relationships
    """

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the join path finder.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(config=config, task_type="join_path_finder", logger=logger)

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Find join paths for the query.

        Expected state keys:
            - table_mappings: From TableIdentifier
            - column_mappings: From ColumnIdentifier
            - DOMAIN_CONTEXT: Domain knowledge
            - raw_schema: Database schema

        Returns:
            AgentResponse with join_path data
        """
        # Validate required state
        required = ["table_mappings", "DOMAIN_CONTEXT"]
        error = self.validate_state_requirements(state, required)
        if error:
            return AgentResponse(success=False, data={}, error=error)

        try:
            join_path = self._find_join_path(state)
            return AgentResponse(
                success=True,
                data={"join_path": join_path}
            )

        except Exception as e:
            self.logger.exception("Failed to find join path")
            return AgentResponse(
                success=False,
                data={},
                error=f"Join path finding failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"join_path": response.data.get("join_path", {})}
        return {}

    def _find_join_path(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Find the optimal join path.

        Args:
            state: Current state

        Returns:
            Join path result
        """
        table_mappings = state.get("table_mappings", {})
        column_mappings = state.get("column_mappings", {})
        domain_context = state.get("DOMAIN_CONTEXT", {})
        raw_schema = state.get("raw_schema", {})

        # Get all tables needed
        needed_tables = self._get_needed_tables(table_mappings, column_mappings)

        if len(needed_tables) == 0:
            return self._create_empty_join_path()

        if len(needed_tables) == 1:
            return self._create_single_table_path(list(needed_tables)[0])

        # Build graph from relationships
        graph = self._build_relationship_graph(domain_context, raw_schema)

        # Find path connecting all tables
        join_sequence = self._find_connecting_path(needed_tables, graph, domain_context)

        # Generate join conditions
        joins = self._generate_join_conditions(join_sequence, graph, domain_context)

        return {
            "tables": list(needed_tables),
            "base_table": join_sequence[0] if join_sequence else None,
            "join_sequence": join_sequence,
            "joins": joins,
            "has_junction_table": any(j.get("is_junction") for j in joins)
        }

    def _get_needed_tables(
        self,
        table_mappings: Dict[str, Any],
        column_mappings: Dict[str, Any]
    ) -> Set[str]:
        """Get all tables needed for the query."""
        tables = set()

        # From table mappings
        for mapping in table_mappings.get("table_mappings", []):
            tables.add(mapping.get("table", ""))

        # From implied tables
        tables.update(table_mappings.get("implied_tables", []))

        # From column mappings
        for mapping in column_mappings.get("column_mappings", []):
            tables.add(mapping.get("table", ""))

        # From additional columns needed
        tables.update(column_mappings.get("additional_columns_needed", []))

        # Remove empty strings
        tables.discard("")

        return tables

    def _build_relationship_graph(
        self,
        domain_context: Dict[str, Any],
        raw_schema: Dict[str, Any]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Build a graph of table relationships.

        Returns:
            Adjacency list: table -> list of {to_table, from_col, to_col, type}
        """
        graph = defaultdict(list)

        # Add relationships from domain context
        for rel in domain_context.get("relationships", []):
            from_table = rel.get("from_table", "")
            to_table = rel.get("to_table", "")

            if from_table and to_table:
                graph[from_table].append({
                    "to_table": to_table,
                    "from_col": rel.get("from_column"),
                    "to_col": rel.get("to_column"),
                    "condition": rel.get("join_condition", ""),
                    "type": rel.get("relationship_type", "foreign_key")
                })

                # Add reverse edge for undirected traversal
                graph[to_table].append({
                    "to_table": from_table,
                    "from_col": rel.get("to_column"),
                    "to_col": rel.get("from_column"),
                    "condition": rel.get("join_condition", ""),
                    "type": "reverse_" + rel.get("relationship_type", "foreign_key")
                })

        # Add from raw schema foreign keys
        for fk in raw_schema.get("foreign_keys", []):
            from_table = fk.get("from_table", "")
            to_table = fk.get("to_table", "")

            if from_table and to_table:
                # Check if already exists
                existing = [e for e in graph[from_table] if e["to_table"] == to_table]
                if not existing:
                    graph[from_table].append({
                        "to_table": to_table,
                        "from_col": fk.get("from_column"),
                        "to_col": fk.get("to_column"),
                        "condition": f"{from_table}.{fk.get('from_column')} = {to_table}.{fk.get('to_column')}",
                        "type": "foreign_key"
                    })

                    graph[to_table].append({
                        "to_table": from_table,
                        "from_col": fk.get("to_column"),
                        "to_col": fk.get("from_column"),
                        "condition": f"{to_table}.{fk.get('to_column')} = {from_table}.{fk.get('from_column')}",
                        "type": "reverse_foreign_key"
                    })

        return dict(graph)

    def _find_connecting_path(
        self,
        tables: Set[str],
        graph: Dict[str, List[Dict[str, Any]]],
        domain_context: Dict[str, Any]
    ) -> List[str]:
        """
        Find a path that connects all needed tables.

        Uses Steiner tree approximation - find paths between all pairs
        and combine them.

        Args:
            tables: Set of tables to connect
            graph: Relationship graph
            domain_context: Domain context

        Returns:
            Ordered list of tables in join sequence
        """
        if not tables:
            return []

        tables_list = list(tables)

        if len(tables_list) == 1:
            return tables_list

        # For 2 tables, find direct path
        if len(tables_list) == 2:
            path = self._bfs_path(tables_list[0], tables_list[1], graph)
            return path if path else tables_list

        # For multiple tables, use greedy Steiner tree
        # Start with the table that has most connections
        connection_count = {t: len(graph.get(t, [])) for t in tables}
        start_table = max(tables, key=lambda t: connection_count.get(t, 0))

        result = [start_table]
        remaining = tables - {start_table}

        while remaining:
            # Find closest remaining table from current tree
            best_path = None
            best_target = None
            best_length = float('inf')

            for target in remaining:
                for source in result:
                    path = self._bfs_path(source, target, graph)
                    if path and len(path) < best_length:
                        best_path = path
                        best_target = target
                        best_length = len(path)

            if best_path:
                # Add new tables from path (excluding source which is already in result)
                for table in best_path[1:]:
                    if table not in result:
                        result.append(table)
                remaining.discard(best_target)

                # Also remove any intermediate tables that were added
                for table in best_path:
                    remaining.discard(table)
            else:
                # No path found - add remaining table anyway
                result.append(remaining.pop())

        return result

    def _bfs_path(
        self,
        start: str,
        end: str,
        graph: Dict[str, List[Dict[str, Any]]]
    ) -> Optional[List[str]]:
        """
        Find shortest path between two tables using BFS.

        Args:
            start: Starting table
            end: Target table
            graph: Relationship graph

        Returns:
            List of tables in path, or None if no path
        """
        if start == end:
            return [start]

        visited = {start}
        queue = deque([(start, [start])])

        while queue:
            current, path = queue.popleft()

            for edge in graph.get(current, []):
                neighbor = edge["to_table"]

                if neighbor == end:
                    return path + [neighbor]

                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))

        return None

    def _generate_join_conditions(
        self,
        join_sequence: List[str],
        graph: Dict[str, List[Dict[str, Any]]],
        domain_context: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Generate JOIN conditions for the sequence.

        Args:
            join_sequence: Ordered list of tables
            graph: Relationship graph
            domain_context: Domain context

        Returns:
            List of join condition dictionaries
        """
        if len(join_sequence) <= 1:
            return []

        joins = []
        tables_info = domain_context.get("tables", {})

        for i in range(1, len(join_sequence)):
            prev_table = join_sequence[i - 1]
            curr_table = join_sequence[i]

            # Find the relationship between these tables
            edge = None
            for e in graph.get(prev_table, []):
                if e["to_table"] == curr_table:
                    edge = e
                    break

            # If no direct edge, search from curr to prev
            if not edge:
                for e in graph.get(curr_table, []):
                    if e["to_table"] == prev_table:
                        edge = {
                            "to_table": curr_table,
                            "from_col": e["to_col"],
                            "to_col": e["from_col"],
                            "condition": e.get("condition", ""),
                            "type": e.get("type", "")
                        }
                        break

            if edge:
                # Check if it's a junction table
                table_info = tables_info.get(curr_table, {})
                is_junction = table_info.get("role") == "junction"

                # Generate condition
                condition = edge.get("condition", "")
                if not condition and edge.get("from_col") and edge.get("to_col"):
                    condition = f"{prev_table}.{edge['to_col']} = {curr_table}.{edge['from_col']}"

                joins.append({
                    "table": curr_table,
                    "join_type": "INNER JOIN",
                    "condition": condition,
                    "is_junction": is_junction
                })
            else:
                # No known relationship - log warning
                self.logger.warning(f"No relationship found between {prev_table} and {curr_table}")
                joins.append({
                    "table": curr_table,
                    "join_type": "INNER JOIN",
                    "condition": f"/* Unknown join condition: {prev_table} - {curr_table} */",
                    "is_junction": False
                })

        return joins

    def _create_empty_join_path(self) -> Dict[str, Any]:
        """Create empty join path result."""
        return {
            "tables": [],
            "base_table": None,
            "join_sequence": [],
            "joins": [],
            "has_junction_table": False
        }

    def _create_single_table_path(self, table: str) -> Dict[str, Any]:
        """Create single table join path result."""
        return {
            "tables": [table],
            "base_table": table,
            "join_sequence": [table],
            "joins": [],
            "has_junction_table": False
        }

    def format_join_path_for_prompt(self, join_path: Dict[str, Any]) -> str:
        """
        Format join path for LLM prompts.

        Args:
            join_path: Join path result

        Returns:
            Formatted string
        """
        lines = ["JOIN PATH:"]

        base = join_path.get("base_table")
        if base:
            lines.append(f"  FROM {base}")

        for join in join_path.get("joins", []):
            join_type = join.get("join_type", "INNER JOIN")
            table = join.get("table", "")
            condition = join.get("condition", "")
            lines.append(f"  {join_type} {table} ON {condition}")

        if join_path.get("has_junction_table"):
            lines.append("  (includes junction table)")

        return "\n".join(lines)
