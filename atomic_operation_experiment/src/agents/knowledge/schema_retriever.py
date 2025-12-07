"""
Schema Retriever Agent

Retrieves and parses database schema information from SQLite databases.
Extracts:
- Table definitions
- Column information with types
- Primary and foreign key relationships
- Sample values for categorical columns
"""

import sqlite3
import logging
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

from src.agents.base import StatelessAgent, AgentResponse
from src.config import Config


class SchemaRetriever(StatelessAgent):
    """
    Agent for retrieving database schema information.

    This is a stateless agent that directly queries SQLite databases
    to extract schema metadata without using LLM calls.
    """

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None,
        sample_limit: int = 10
    ):
        """
        Initialize the schema retriever.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
            sample_limit: Maximum sample values to retrieve per column
        """
        super().__init__(config=config, task_type="schema_retriever", logger=logger)
        self.sample_limit = sample_limit

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Retrieve schema from the database.

        Expected state keys:
            - db_path: Path to SQLite database

        Returns:
            AgentResponse with raw_schema data
        """
        # Validate required state
        error = self.validate_state_requirements(state, ["db_path"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        db_path = state["db_path"]

        # Check if file exists
        if not Path(db_path).exists():
            return AgentResponse(
                success=False,
                data={},
                error=f"Database file not found: {db_path}"
            )

        try:
            schema = self._extract_full_schema(db_path)
            return AgentResponse(
                success=True,
                data={"raw_schema": schema}
            )
        except Exception as e:
            self.logger.exception(f"Failed to extract schema from {db_path}")
            return AgentResponse(
                success=False,
                data={},
                error=f"Schema extraction failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"raw_schema": response.data.get("raw_schema", {})}
        return {}

    def _extract_full_schema(self, db_path: str) -> Dict[str, Any]:
        """
        Extract complete schema information from a SQLite database.

        Args:
            db_path: Path to SQLite database

        Returns:
            Dictionary with tables and foreign_keys
        """
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        try:
            # Get all tables
            cursor.execute("""
                SELECT name FROM sqlite_master
                WHERE type='table' AND name NOT LIKE 'sqlite_%'
                ORDER BY name
            """)
            table_names = [row[0] for row in cursor.fetchall()]

            tables = []
            all_foreign_keys = []

            for table_name in table_names:
                table_info = self._extract_table_info(cursor, table_name)
                tables.append(table_info)

                # Collect foreign keys
                for fk in table_info.get("foreign_keys", []):
                    all_foreign_keys.append({
                        "from_table": table_name,
                        "from_column": fk["from_column"],
                        "to_table": fk["to_table"],
                        "to_column": fk["to_column"]
                    })

            return {
                "tables": tables,
                "foreign_keys": all_foreign_keys
            }

        finally:
            conn.close()

    def _extract_table_info(self, cursor: sqlite3.Cursor, table_name: str) -> Dict[str, Any]:
        """
        Extract information about a single table.

        Args:
            cursor: Database cursor
            table_name: Name of the table

        Returns:
            Dictionary with table information
        """
        # Get column info
        cursor.execute(f'PRAGMA table_info("{table_name}")')
        columns_raw = cursor.fetchall()

        columns = []
        primary_key = None

        for col in columns_raw:
            col_info = {
                "name": col[1],
                "type": col[2] or "TEXT",
                "nullable": not col[3],
                "default": col[4],
                "is_pk": bool(col[5])
            }
            columns.append(col_info)

            if col[5]:  # Primary key
                primary_key = col[1]

        # Get foreign keys
        cursor.execute(f'PRAGMA foreign_key_list("{table_name}")')
        fk_raw = cursor.fetchall()

        foreign_keys = []
        for fk in fk_raw:
            foreign_keys.append({
                "from_column": fk[3],
                "to_table": fk[2],
                "to_column": fk[4]
            })

        # Get sample values for each column
        sample_values = self._get_sample_values(cursor, table_name, columns)

        # Get row count
        cursor.execute(f'SELECT COUNT(*) FROM "{table_name}"')
        row_count = cursor.fetchone()[0]

        return {
            "name": table_name,
            "columns": columns,
            "primary_key": primary_key,
            "foreign_keys": foreign_keys,
            "sample_values": sample_values,
            "row_count": row_count
        }

    def _get_sample_values(
        self,
        cursor: sqlite3.Cursor,
        table_name: str,
        columns: List[Dict[str, Any]]
    ) -> Dict[str, List[Any]]:
        """
        Get sample values for columns, focusing on categorical/text columns.

        Args:
            cursor: Database cursor
            table_name: Name of the table
            columns: List of column information

        Returns:
            Dictionary of column name to sample values
        """
        sample_values = {}

        for col in columns:
            col_name = col["name"]
            col_type = col["type"].upper()

            # Skip binary/blob types
            if "BLOB" in col_type:
                continue

            try:
                # Get distinct values for text/categorical columns
                if any(t in col_type for t in ["TEXT", "VARCHAR", "CHAR"]):
                    cursor.execute(f'''
                        SELECT DISTINCT "{col_name}"
                        FROM "{table_name}"
                        WHERE "{col_name}" IS NOT NULL
                        LIMIT {self.sample_limit}
                    ''')
                    values = [row[0] for row in cursor.fetchall()]

                    # If few distinct values, it's likely categorical
                    cursor.execute(f'''
                        SELECT COUNT(DISTINCT "{col_name}")
                        FROM "{table_name}"
                        WHERE "{col_name}" IS NOT NULL
                    ''')
                    distinct_count = cursor.fetchone()[0]

                    if distinct_count <= 50:  # Likely categorical
                        sample_values[col_name] = {
                            "samples": values,
                            "distinct_count": distinct_count,
                            "is_categorical": True
                        }
                    else:
                        sample_values[col_name] = {
                            "samples": values[:5],
                            "distinct_count": distinct_count,
                            "is_categorical": False
                        }

                # Get min/max for numeric columns
                elif any(t in col_type for t in ["INT", "REAL", "FLOAT", "NUMERIC", "DECIMAL"]):
                    cursor.execute(f'''
                        SELECT MIN("{col_name}"), MAX("{col_name}"), AVG("{col_name}")
                        FROM "{table_name}"
                        WHERE "{col_name}" IS NOT NULL
                    ''')
                    result = cursor.fetchone()
                    sample_values[col_name] = {
                        "min": result[0],
                        "max": result[1],
                        "avg": result[2],
                        "is_categorical": False
                    }

                # Get sample dates for date columns
                elif any(t in col_type for t in ["DATE", "TIME", "DATETIME"]):
                    cursor.execute(f'''
                        SELECT DISTINCT "{col_name}"
                        FROM "{table_name}"
                        WHERE "{col_name}" IS NOT NULL
                        ORDER BY "{col_name}"
                        LIMIT 5
                    ''')
                    values = [row[0] for row in cursor.fetchall()]
                    sample_values[col_name] = {
                        "samples": values,
                        "is_categorical": False
                    }

            except sqlite3.Error as e:
                self.logger.warning(f"Failed to get samples for {table_name}.{col_name}: {e}")
                continue

        return sample_values

    def get_table_ddl(self, db_path: str, table_name: str) -> Optional[str]:
        """
        Get the DDL (CREATE TABLE statement) for a table.

        Args:
            db_path: Path to database
            table_name: Name of the table

        Returns:
            DDL string or None
        """
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
                (table_name,)
            )
            result = cursor.fetchone()
            conn.close()
            return result[0] if result else None
        except Exception as e:
            self.logger.error(f"Failed to get DDL for {table_name}: {e}")
            return None

    def get_table_relationships(self, schema: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract relationships between tables from foreign keys.

        Args:
            schema: Schema dictionary from _extract_full_schema

        Returns:
            List of relationship dictionaries
        """
        relationships = []

        for fk in schema.get("foreign_keys", []):
            relationships.append({
                "from_table": fk["from_table"],
                "from_column": fk["from_column"],
                "to_table": fk["to_table"],
                "to_column": fk["to_column"],
                "relationship_type": "many-to-one"
            })

            # Add reverse relationship
            relationships.append({
                "from_table": fk["to_table"],
                "from_column": fk["to_column"],
                "to_table": fk["from_table"],
                "to_column": fk["from_column"],
                "relationship_type": "one-to-many"
            })

        return relationships

    def format_schema_for_prompt(self, schema: Dict[str, Any]) -> str:
        """
        Format schema into a string suitable for LLM prompts.

        Args:
            schema: Schema dictionary

        Returns:
            Formatted schema string
        """
        lines = []

        for table in schema.get("tables", []):
            lines.append(f"TABLE: {table['name']}")
            lines.append(f"  Rows: {table.get('row_count', 'unknown')}")

            for col in table.get("columns", []):
                pk_marker = " [PK]" if col.get("is_pk") else ""
                nullable = "" if col.get("nullable") else " NOT NULL"
                lines.append(f"  - {col['name']}: {col['type']}{pk_marker}{nullable}")

                # Add sample values if available
                samples = table.get("sample_values", {}).get(col["name"])
                if samples:
                    if samples.get("is_categorical") and "samples" in samples:
                        sample_str = ", ".join(str(v) for v in samples["samples"][:5])
                        lines.append(f"      Values: {sample_str}")
                    elif "min" in samples:
                        lines.append(f"      Range: {samples['min']} to {samples['max']}")

            # Add foreign keys
            for fk in table.get("foreign_keys", []):
                lines.append(f"  FK: {fk['from_column']} -> {fk['to_table']}.{fk['to_column']}")

            lines.append("")

        return "\n".join(lines)
