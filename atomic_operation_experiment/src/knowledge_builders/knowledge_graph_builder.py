"""
Knowledge Graph Builder - Builds semantic relationships from schema and training data.

The Knowledge Graph captures:
1. Table-to-table relationships (foreign keys, semantic links)
2. Column-to-column relationships (same entity, derived from)
3. Entity hierarchies (e.g., client -> account -> transaction)
4. Query path patterns (how to navigate from A to B)
"""

import json
import sqlite3
from typing import Dict, List, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict
import logging
import re

# Optional: try to import networkx for graph operations
try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    nx = None

logger = logging.getLogger(__name__)


@dataclass
class Node:
    """A node in the knowledge graph."""
    node_id: str
    node_type: str  # table, column, entity, value
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Edge:
    """An edge in the knowledge graph."""
    source: str
    target: str
    edge_type: str  # foreign_key, semantic_link, has_column, joins_via
    properties: Dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0


@dataclass
class QueryPath:
    """A path for navigating between entities."""
    source_table: str
    target_table: str
    path: List[str]  # List of tables in order
    joins: List[str]  # JOIN conditions
    description: str
    frequency: int = 0


class KnowledgeGraphBuilder:
    """
    Builds a knowledge graph from database schema and training examples.

    The graph captures relationships that enable:
    - Efficient join path discovery
    - Entity resolution
    - Semantic similarity between concepts
    """

    def __init__(self, db_path: str):
        """
        Initialize the knowledge graph builder.

        Args:
            db_path: Path to the SQLite database
        """
        self.db_path = db_path
        self.db_id = Path(db_path).stem
        self.schema = self._load_schema()

        # Graph components
        self.nodes: Dict[str, Node] = {}
        self.edges: List[Edge] = []
        self.query_paths: Dict[Tuple[str, str], QueryPath] = {}

        # Adjacency list for efficient traversal
        self.adjacency: Dict[str, List[Tuple[str, str, float]]] = defaultdict(list)

        # NetworkX graph (if available)
        self.nx_graph = None
        if HAS_NETWORKX:
            self.nx_graph = nx.DiGraph()

    def _load_schema(self) -> Dict[str, Any]:
        """Load database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        schema = {"tables": {}, "foreign_keys": []}

        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]

        for table in tables:
            cursor.execute(f'PRAGMA table_info("{table}")')
            columns = {}
            pk_columns = []
            for col in cursor.fetchall():
                col_name = col[1]
                columns[col_name] = {
                    "type": col[2],
                    "nullable": not col[3],
                    "primary_key": col[5] == 1
                }
                if col[5] == 1:
                    pk_columns.append(col_name)

            cursor.execute(f'PRAGMA foreign_key_list("{table}")')
            fks = []
            for fk in cursor.fetchall():
                fk_info = {
                    "column": fk[3],
                    "references_table": fk[2],
                    "references_column": fk[4]
                }
                fks.append(fk_info)
                schema["foreign_keys"].append({
                    "from_table": table,
                    "from_column": fk[3],
                    "to_table": fk[2],
                    "to_column": fk[4]
                })

            schema["tables"][table] = {
                "columns": columns,
                "primary_keys": pk_columns,
                "foreign_keys": fks
            }

        conn.close()
        return schema

    def build_from_schema(self) -> None:
        """Build the basic knowledge graph from schema."""
        logger.info(f"Building knowledge graph from schema for {self.db_id}")

        # Add table nodes
        for table_name, table_info in self.schema["tables"].items():
            self._add_table_node(table_name, table_info)

            # Add column nodes
            for col_name, col_info in table_info["columns"].items():
                self._add_column_node(table_name, col_name, col_info)

        # Add foreign key edges
        for fk in self.schema["foreign_keys"]:
            self._add_foreign_key_edge(fk)

        # Infer additional semantic relationships
        self._infer_semantic_relationships()

        # Compute all query paths
        self._compute_query_paths()

        logger.info(f"Built graph with {len(self.nodes)} nodes and {len(self.edges)} edges")

    def _add_table_node(self, table_name: str, table_info: Dict[str, Any]) -> None:
        """Add a table node to the graph."""
        node_id = f"table:{table_name}"
        self.nodes[node_id] = Node(
            node_id=node_id,
            node_type="table",
            properties={
                "name": table_name,
                "columns": list(table_info["columns"].keys()),
                "primary_keys": table_info["primary_keys"],
                "column_count": len(table_info["columns"])
            }
        )

        if self.nx_graph:
            self.nx_graph.add_node(node_id, **self.nodes[node_id].properties)

    def _add_column_node(self, table_name: str, col_name: str, col_info: Dict[str, Any]) -> None:
        """Add a column node to the graph."""
        node_id = f"column:{table_name}.{col_name}"
        table_node_id = f"table:{table_name}"

        self.nodes[node_id] = Node(
            node_id=node_id,
            node_type="column",
            properties={
                "table": table_name,
                "column": col_name,
                "data_type": col_info["type"],
                "is_primary_key": col_info["primary_key"],
                "nullable": col_info["nullable"]
            }
        )

        # Add edge from table to column
        edge = Edge(
            source=table_node_id,
            target=node_id,
            edge_type="has_column",
            properties={"column_name": col_name}
        )
        self.edges.append(edge)
        self.adjacency[table_node_id].append((node_id, "has_column", 1.0))

        if self.nx_graph:
            self.nx_graph.add_node(node_id, **self.nodes[node_id].properties)
            self.nx_graph.add_edge(table_node_id, node_id, edge_type="has_column")

    def _add_foreign_key_edge(self, fk: Dict[str, str]) -> None:
        """Add a foreign key edge to the graph."""
        source_table = f"table:{fk['from_table']}"
        target_table = f"table:{fk['to_table']}"
        source_col = f"column:{fk['from_table']}.{fk['from_column']}"
        target_col = f"column:{fk['to_table']}.{fk['to_column']}"

        # Table to table edge
        edge = Edge(
            source=source_table,
            target=target_table,
            edge_type="foreign_key",
            properties={
                "from_column": fk['from_column'],
                "to_column": fk['to_column'],
                "join_condition": f"{fk['from_table']}.{fk['from_column']} = {fk['to_table']}.{fk['to_column']}"
            },
            weight=0.8  # High weight for direct FK relationships
        )
        self.edges.append(edge)
        self.adjacency[source_table].append((target_table, "foreign_key", 0.8))
        self.adjacency[target_table].append((source_table, "foreign_key", 0.8))  # Bidirectional

        # Column to column edge
        col_edge = Edge(
            source=source_col,
            target=target_col,
            edge_type="references",
            properties={"relationship": "foreign_key"}
        )
        self.edges.append(col_edge)

        if self.nx_graph:
            self.nx_graph.add_edge(source_table, target_table, edge_type="foreign_key", weight=0.8)
            self.nx_graph.add_edge(target_table, source_table, edge_type="foreign_key_reverse", weight=0.8)
            self.nx_graph.add_edge(source_col, target_col, edge_type="references")

    def _infer_semantic_relationships(self) -> None:
        """Infer additional semantic relationships from naming patterns."""
        # Look for columns with same name across tables (potential join candidates)
        column_tables: Dict[str, List[str]] = defaultdict(list)

        for table_name, table_info in self.schema["tables"].items():
            for col_name in table_info["columns"].keys():
                column_tables[col_name].append(table_name)

        # Add semantic links for columns with same name
        for col_name, tables in column_tables.items():
            if len(tables) > 1:
                for i, t1 in enumerate(tables):
                    for t2 in tables[i+1:]:
                        # Check if already connected via FK
                        already_connected = False
                        for fk in self.schema["foreign_keys"]:
                            if ((fk["from_table"] == t1 and fk["to_table"] == t2) or
                                (fk["from_table"] == t2 and fk["to_table"] == t1)):
                                if fk["from_column"] == col_name or fk["to_column"] == col_name:
                                    already_connected = True
                                    break

                        if not already_connected:
                            # Add semantic link
                            edge = Edge(
                                source=f"table:{t1}",
                                target=f"table:{t2}",
                                edge_type="semantic_link",
                                properties={
                                    "shared_column": col_name,
                                    "potential_join": f"{t1}.{col_name} = {t2}.{col_name}"
                                },
                                weight=0.5  # Lower weight for inferred relationships
                            )
                            self.edges.append(edge)
                            self.adjacency[f"table:{t1}"].append((f"table:{t2}", "semantic_link", 0.5))
                            self.adjacency[f"table:{t2}"].append((f"table:{t1}", "semantic_link", 0.5))

        # Add domain-specific relationships for financial database
        if self.db_id == "financial":
            self._add_financial_domain_relationships()

    def _add_financial_domain_relationships(self) -> None:
        """Add domain-specific relationships for the financial database."""
        # Critical: disp table is junction between client and account
        domain_edges = [
            # Client to Account must go through disp
            {
                "source": "table:client",
                "target": "table:disp",
                "edge_type": "required_path",
                "properties": {
                    "description": "Client connects to Account via Disposition",
                    "join_condition": "client.client_id = disp.client_id"
                },
                "weight": 1.0
            },
            {
                "source": "table:disp",
                "target": "table:account",
                "edge_type": "required_path",
                "properties": {
                    "description": "Disposition connects to Account",
                    "join_condition": "disp.account_id = account.account_id"
                },
                "weight": 1.0
            },
            # Client to Card must go through disp
            {
                "source": "table:client",
                "target": "table:card",
                "edge_type": "indirect_path",
                "properties": {
                    "description": "Client to Card requires going through disp",
                    "path": ["client", "disp", "card"],
                    "joins": [
                        "client.client_id = disp.client_id",
                        "disp.disp_id = card.disp_id"
                    ]
                },
                "weight": 0.9
            },
            # Account is central hub
            {
                "source": "table:account",
                "target": "table:loan",
                "edge_type": "direct_relationship",
                "properties": {
                    "description": "Account has loans",
                    "join_condition": "account.account_id = loan.account_id"
                },
                "weight": 0.9
            },
            {
                "source": "table:account",
                "target": "table:trans",
                "edge_type": "direct_relationship",
                "properties": {
                    "description": "Account has transactions",
                    "join_condition": "account.account_id = trans.account_id"
                },
                "weight": 0.9
            },
        ]

        for edge_info in domain_edges:
            edge = Edge(**edge_info)
            self.edges.append(edge)
            source = edge_info["source"]
            target = edge_info["target"]
            weight = edge_info.get("weight", 1.0)
            self.adjacency[source].append((target, edge_info["edge_type"], weight))

    def _compute_query_paths(self) -> None:
        """Compute all shortest paths between tables for query planning."""
        tables = [name for name in self.schema["tables"].keys()]

        for source in tables:
            for target in tables:
                if source != target:
                    path = self._find_path(source, target)
                    if path:
                        key = (source, target)
                        self.query_paths[key] = path

    def _find_path(self, source: str, target: str) -> Optional[QueryPath]:
        """Find the best path between two tables using BFS."""
        if HAS_NETWORKX and self.nx_graph:
            return self._find_path_nx(source, target)
        else:
            return self._find_path_bfs(source, target)

    def _find_path_nx(self, source: str, target: str) -> Optional[QueryPath]:
        """Find path using NetworkX."""
        source_node = f"table:{source}"
        target_node = f"table:{target}"

        try:
            path_nodes = nx.shortest_path(self.nx_graph, source_node, target_node)
            path_tables = [n.replace("table:", "") for n in path_nodes if n.startswith("table:")]

            # Build join conditions
            joins = []
            for i in range(len(path_nodes) - 1):
                for edge in self.edges:
                    if edge.source == path_nodes[i] and edge.target == path_nodes[i+1]:
                        if "join_condition" in edge.properties:
                            joins.append(edge.properties["join_condition"])
                        break

            return QueryPath(
                source_table=source,
                target_table=target,
                path=path_tables,
                joins=joins,
                description=f"Path from {source} to {target} via {' -> '.join(path_tables)}"
            )
        except nx.NetworkXNoPath:
            return None

    def _find_path_bfs(self, source: str, target: str) -> Optional[QueryPath]:
        """Find path using BFS (fallback without NetworkX)."""
        source_node = f"table:{source}"
        target_node = f"table:{target}"

        # BFS
        from collections import deque
        queue = deque([(source_node, [source_node])])
        visited = {source_node}

        while queue:
            current, path = queue.popleft()

            if current == target_node:
                path_tables = [n.replace("table:", "") for n in path]
                joins = self._build_joins_for_path(path)
                return QueryPath(
                    source_table=source,
                    target_table=target,
                    path=path_tables,
                    joins=joins,
                    description=f"Path from {source} to {target}"
                )

            for neighbor, edge_type, weight in self.adjacency[current]:
                if neighbor not in visited and neighbor.startswith("table:"):
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))

        return None

    def _build_joins_for_path(self, path: List[str]) -> List[str]:
        """Build JOIN conditions for a path."""
        joins = []
        for i in range(len(path) - 1):
            source = path[i]
            target = path[i + 1]

            # Find the edge
            for edge in self.edges:
                if ((edge.source == source and edge.target == target) or
                    (edge.source == target and edge.target == source)):
                    if "join_condition" in edge.properties:
                        joins.append(edge.properties["join_condition"])
                        break
                    elif "potential_join" in edge.properties:
                        joins.append(edge.properties["potential_join"])
                        break

        return joins

    def learn_from_examples(self, examples: List[Dict[str, Any]]) -> None:
        """Learn from training examples to improve paths."""
        db_examples = [ex for ex in examples if ex.get("db_id") == self.db_id]

        for example in db_examples:
            sql = example.get("SQL", "")
            self._learn_from_sql(sql)

    def _learn_from_sql(self, sql: str) -> None:
        """Learn join patterns from SQL queries."""
        # Extract JOIN patterns
        join_pattern = r'(?:INNER\s+|LEFT\s+|RIGHT\s+)?JOIN\s+(\w+)\s+(?:AS\s+\w+\s+)?ON\s+([^WHERE|JOIN|GROUP|ORDER|LIMIT]+)'

        tables_in_query = set()
        joins_in_query = []

        # Get FROM table
        from_match = re.search(r'FROM\s+(\w+)', sql, re.IGNORECASE)
        if from_match:
            tables_in_query.add(from_match.group(1).lower())

        # Get JOIN tables
        matches = re.finditer(join_pattern, sql, re.IGNORECASE)
        for match in matches:
            table = match.group(1).lower()
            condition = match.group(2).strip()
            tables_in_query.add(table)
            joins_in_query.append(condition)

        # Update path frequencies
        tables_list = list(tables_in_query)
        for i, t1 in enumerate(tables_list):
            for t2 in tables_list[i+1:]:
                key = (t1, t2)
                reverse_key = (t2, t1)
                if key in self.query_paths:
                    self.query_paths[key].frequency += 1
                if reverse_key in self.query_paths:
                    self.query_paths[reverse_key].frequency += 1

    def get_path(self, source: str, target: str) -> Optional[QueryPath]:
        """Get the path between two tables."""
        key = (source, target)
        return self.query_paths.get(key)

    def get_join_conditions(self, tables: List[str]) -> List[str]:
        """Get optimal join conditions for a list of tables."""
        if len(tables) < 2:
            return []

        # Build a spanning path through all tables
        joins = []
        visited = {tables[0]}
        remaining = set(tables[1:])

        current = tables[0]
        while remaining:
            # Find closest unvisited table
            best_path = None
            best_table = None
            best_length = float('inf')

            for target in remaining:
                path = self.get_path(current, target)
                if path and len(path.path) < best_length:
                    best_path = path
                    best_table = target
                    best_length = len(path.path)

            if best_path:
                joins.extend(best_path.joins)
                visited.update(set(best_path.path))
                remaining.discard(best_table)
                current = best_table
            else:
                break

        return joins

    def save_graph(self, output_path: str) -> None:
        """Save the knowledge graph to a JSON file."""
        graph_data = {
            "db_id": self.db_id,
            "nodes": {k: {"node_id": v.node_id, "node_type": v.node_type, "properties": v.properties}
                     for k, v in self.nodes.items()},
            "edges": [{"source": e.source, "target": e.target, "edge_type": e.edge_type,
                      "properties": e.properties, "weight": e.weight} for e in self.edges],
            "query_paths": {
                f"{k[0]}->{k[1]}": {
                    "source_table": v.source_table,
                    "target_table": v.target_table,
                    "path": v.path,
                    "joins": v.joins,
                    "description": v.description,
                    "frequency": v.frequency
                }
                for k, v in self.query_paths.items()
            },
            "statistics": {
                "node_count": len(self.nodes),
                "edge_count": len(self.edges),
                "path_count": len(self.query_paths)
            }
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved knowledge graph to {output_path}")

    @classmethod
    def load_graph(cls, graph_path: str) -> Dict[str, Any]:
        """Load a knowledge graph from a JSON file."""
        with open(graph_path, 'r', encoding='utf-8') as f:
            return json.load(f)


def build_knowledge_graph(
    db_path: str,
    examples: List[Dict[str, Any]],
    output_path: str
) -> Dict[str, Any]:
    """
    Build a knowledge graph and save it.

    Args:
        db_path: Path to the SQLite database
        examples: Training examples to learn from
        output_path: Where to save the graph JSON

    Returns:
        Statistics about the built graph
    """
    builder = KnowledgeGraphBuilder(db_path)
    builder.build_from_schema()
    builder.learn_from_examples(examples)
    builder.save_graph(output_path)

    return {
        "node_count": len(builder.nodes),
        "edge_count": len(builder.edges),
        "path_count": len(builder.query_paths)
    }


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    # Load dev examples
    dev_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev.json"
    with open(dev_path, 'r') as f:
        dev_examples = json.load(f)

    # Build financial knowledge graph
    db_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev_databases/financial/financial.sqlite"
    output_path = "/Users/Lenovo1/Desktop/bird-poc/atomic_operation_experiment/data/knowledge_graphs/financial_kg.json"

    stats = build_knowledge_graph(db_path, dev_examples, output_path)
    print(f"Built knowledge graph: {stats}")
