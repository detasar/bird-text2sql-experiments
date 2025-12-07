"""SQLite schema extractor.

Extracts DDL, foreign keys, and metadata from SQLite databases.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import config


@dataclass
class ColumnInfo:
    """Column metadata."""

    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    default_value: Optional[str] = None


@dataclass
class ForeignKey:
    """Foreign key relationship."""

    column: str
    ref_table: str
    ref_column: str


@dataclass
class TableInfo:
    """Table metadata."""

    name: str
    columns: List[ColumnInfo] = field(default_factory=list)
    foreign_keys: List[ForeignKey] = field(default_factory=list)
    row_count: int = 0
    ddl: str = ""
    sample_rows: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def column_names(self) -> List[str]:
        """Get list of column names."""
        return [col.name for col in self.columns]

    @property
    def primary_keys(self) -> List[str]:
        """Get list of primary key columns."""
        return [col.name for col in self.columns if col.primary_key]


@dataclass
class DatabaseSchema:
    """Complete database schema."""

    db_id: str
    tables: Dict[str, TableInfo] = field(default_factory=dict)
    db_path: Optional[Path] = None

    @property
    def table_names(self) -> List[str]:
        """Get list of table names."""
        return list(self.tables.keys())

    def get_full_ddl(self) -> str:
        """Get full DDL for all tables."""
        return "\n\n".join(table.ddl for table in self.tables.values())

    def get_foreign_key_graph(self) -> Dict[str, List[Tuple[str, str, str]]]:
        """Get foreign key relationships as graph.

        Returns:
            Dict mapping table -> list of (column, ref_table, ref_column)
        """
        graph = {}
        for table_name, table_info in self.tables.items():
            if table_info.foreign_keys:
                graph[table_name] = [
                    (fk.column, fk.ref_table, fk.ref_column)
                    for fk in table_info.foreign_keys
                ]
        return graph


class SchemaExtractor:
    """Extract schema information from SQLite databases."""

    def __init__(self, sample_rows: int = 3):
        """Initialize extractor.

        Args:
            sample_rows: Number of sample rows to fetch per table.
        """
        self.sample_rows = sample_rows

    def extract(self, db_path: Path, db_id: Optional[str] = None) -> DatabaseSchema:
        """Extract complete schema from database.

        Args:
            db_path: Path to SQLite database file.
            db_id: Database identifier (defaults to filename stem).

        Returns:
            DatabaseSchema object with all metadata.

        Raises:
            FileNotFoundError: If database file doesn't exist.
            sqlite3.Error: If database cannot be read.
        """
        if not db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")

        db_id = db_id or db_path.stem

        schema = DatabaseSchema(db_id=db_id, db_path=db_path)

        conn = sqlite3.connect(str(db_path))
        try:
            # Get all table names
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
            table_names = [row[0] for row in cursor.fetchall()]

            for table_name in table_names:
                table_info = self._extract_table(conn, table_name)
                schema.tables[table_name] = table_info

        finally:
            conn.close()

        return schema

    def _extract_table(self, conn: sqlite3.Connection, table_name: str) -> TableInfo:
        """Extract metadata for a single table.

        Args:
            conn: SQLite connection.
            table_name: Name of table to extract.

        Returns:
            TableInfo object with metadata.
        """
        table_info = TableInfo(name=table_name)

        # Get DDL
        cursor = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,)
        )
        row = cursor.fetchone()
        if row and row[0]:
            table_info.ddl = row[0]

        # Get column info
        cursor = conn.execute(f"PRAGMA table_info('{table_name}')")
        for row in cursor.fetchall():
            col_info = ColumnInfo(
                name=row[1],
                data_type=row[2] or "TEXT",
                nullable=not row[3],  # notnull flag
                primary_key=bool(row[5]),  # pk flag
                default_value=row[4],
            )
            table_info.columns.append(col_info)

        # Get foreign keys
        cursor = conn.execute(f"PRAGMA foreign_key_list('{table_name}')")
        for row in cursor.fetchall():
            fk = ForeignKey(
                column=row[3],  # from column
                ref_table=row[2],  # to table
                ref_column=row[4],  # to column
            )
            table_info.foreign_keys.append(fk)

        # Get row count
        try:
            cursor = conn.execute(f"SELECT COUNT(*) FROM '{table_name}'")
            table_info.row_count = cursor.fetchone()[0]
        except sqlite3.Error:
            table_info.row_count = 0

        # Get sample rows
        if self.sample_rows > 0:
            try:
                cursor = conn.execute(f"SELECT * FROM '{table_name}' LIMIT {self.sample_rows}")
                columns = [desc[0] for desc in cursor.description]
                for row in cursor.fetchall():
                    table_info.sample_rows.append(dict(zip(columns, row)))
            except sqlite3.Error:
                pass

        return table_info

    def get_ddl_string(
        self,
        schema: DatabaseSchema,
        include_foreign_keys: bool = True,
        include_row_counts: bool = True,
    ) -> str:
        """Format schema as DDL string for prompts.

        Args:
            schema: Database schema object.
            include_foreign_keys: Whether to add FK comments.
            include_row_counts: Whether to add row count comments.

        Returns:
            Formatted DDL string.
        """
        parts = []

        for table_name, table_info in schema.tables.items():
            ddl_part = table_info.ddl

            if include_row_counts and table_info.row_count > 0:
                ddl_part = f"-- {table_info.row_count} rows\n{ddl_part}"

            parts.append(ddl_part)

        ddl_string = "\n\n".join(parts)

        if include_foreign_keys:
            fk_graph = schema.get_foreign_key_graph()
            if fk_graph:
                fk_comments = ["\n-- Foreign Key Relationships:"]
                for table, fks in fk_graph.items():
                    for col, ref_table, ref_col in fks:
                        fk_comments.append(f"-- {table}.{col} -> {ref_table}.{ref_col}")
                ddl_string += "\n" + "\n".join(fk_comments)

        return ddl_string

    def get_sample_data_string(
        self, schema: DatabaseSchema, max_tables: int = 5
    ) -> str:
        """Format sample data as string for prompts.

        Args:
            schema: Database schema object.
            max_tables: Maximum number of tables to include.

        Returns:
            Formatted sample data string.
        """
        parts = []

        for i, (table_name, table_info) in enumerate(schema.tables.items()):
            if i >= max_tables:
                break

            if not table_info.sample_rows:
                continue

            part = f"-- Sample from {table_name}:\n"
            columns = table_info.column_names
            part += f"-- Columns: {', '.join(columns)}\n"

            for row in table_info.sample_rows[:3]:
                values = [str(row.get(col, "NULL"))[:50] for col in columns]
                part += f"-- ({', '.join(values)})\n"

            parts.append(part)

        return "\n".join(parts)


# Convenience functions
def extract_schema(db_path: Path, sample_rows: int = 3) -> DatabaseSchema:
    """Extract schema from database file."""
    extractor = SchemaExtractor(sample_rows=sample_rows)
    return extractor.extract(db_path)


def get_schema_ddl(db_path: Path) -> str:
    """Get formatted DDL string from database."""
    extractor = SchemaExtractor()
    schema = extractor.extract(db_path)
    return extractor.get_ddl_string(schema)


if __name__ == "__main__":
    from rich.console import Console
    from rich.panel import Panel
    from rich.syntax import Syntax
    from rich.table import Table

    from src.data_loader import BirdDataLoader

    console = Console()

    # Load BIRD data and get financial database
    loader = BirdDataLoader()
    db_path = loader.get_database_path("financial", "dev")

    console.print(f"\n[bold]Extracting schema from:[/bold] {db_path}\n")

    # Extract schema
    extractor = SchemaExtractor(sample_rows=3)
    schema = extractor.extract(db_path, db_id="financial")

    # Display tables
    table = Table(title=f"Tables in {schema.db_id}")
    table.add_column("Table", style="cyan")
    table.add_column("Columns", style="magenta")
    table.add_column("Rows", style="green")
    table.add_column("Foreign Keys", style="yellow")

    for table_name, table_info in schema.tables.items():
        fk_count = len(table_info.foreign_keys)
        fk_str = str(fk_count) if fk_count > 0 else "-"
        table.add_row(
            table_name,
            str(len(table_info.columns)),
            f"{table_info.row_count:,}",
            fk_str
        )

    console.print(table)

    # Show FK graph
    fk_graph = schema.get_foreign_key_graph()
    if fk_graph:
        console.print("\n[bold]Foreign Key Relationships:[/bold]")
        for src_table, fks in fk_graph.items():
            for col, ref_table, ref_col in fks:
                console.print(f"  {src_table}.[cyan]{col}[/cyan] -> {ref_table}.[green]{ref_col}[/green]")

    # Show DDL for one table
    console.print("\n[bold]Sample DDL (account table):[/bold]")
    if "account" in schema.tables:
        ddl = schema.tables["account"].ddl
        syntax = Syntax(ddl, "sql", theme="monokai")
        console.print(Panel(syntax, title="account DDL"))

    # Show full DDL summary
    full_ddl = extractor.get_ddl_string(schema)
    console.print(f"\n[bold]Full DDL length:[/bold] {len(full_ddl):,} characters")

    # Show sample data
    console.print("\n[bold]Sample Data:[/bold]")
    sample_str = extractor.get_sample_data_string(schema, max_tables=3)
    console.print(Syntax(sample_str, "sql", theme="monokai"))
