"""RAG-based method: Retrieve relevant schema before generation.

This method:
1. Embeds table/column descriptions
2. Retrieves top-k relevant tables for each question
3. Only includes relevant schema in the prompt
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from src.data_loader import BirdExample
from src.schema_extractor import DatabaseSchema, SchemaExtractor
from src.utils.embeddings import SchemaIndex
from src.utils.llm_client import BaseLLMClient, LLMResponse


SYSTEM_PROMPT = """You are an expert SQL query generator. Given a database schema and a natural language question, generate a valid SQLite query that answers the question.

Rules:
1. Only output the SQL query, no explanations
2. Use SQLite syntax
3. Be precise with table and column names (they are case-sensitive)
4. Use appropriate JOINs when needed based on foreign key relationships
5. Handle NULL values appropriately
6. Wrap the SQL in ```sql code blocks"""


USER_PROMPT_TEMPLATE = """Database Schema (relevant tables only):
{schema}

Foreign Key Relationships:
{foreign_keys}

{sample_data}

Question: {question}

{evidence}

Generate a SQL query to answer the question. Output only the SQL query wrapped in ```sql code blocks."""


@dataclass
class RAGResult:
    """Result from RAG method."""

    question: str
    predicted_sql: str
    ground_truth_sql: str
    db_id: str
    raw_response: str
    tokens_used: int
    retrieved_tables: List[str]
    total_tables: int


class RAGMethod:
    """RAG-based schema retrieval method."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        top_k_tables: int = 5,
        include_sample_data: bool = True,
        sample_rows: int = 3,
    ):
        """Initialize RAG method.

        Args:
            llm_client: LLM client to use for generation.
            top_k_tables: Number of tables to retrieve.
            include_sample_data: Whether to include sample data in prompt.
            sample_rows: Number of sample rows per table.
        """
        self.llm_client = llm_client
        self.top_k_tables = top_k_tables
        self.include_sample_data = include_sample_data
        self.extractor = SchemaExtractor(sample_rows=sample_rows)

        self._schema_cache: Dict[str, DatabaseSchema] = {}
        self._index_cache: Dict[str, SchemaIndex] = {}

    def get_schema(self, db_path: Path, db_id: str) -> DatabaseSchema:
        """Get schema with caching."""
        if db_id not in self._schema_cache:
            self._schema_cache[db_id] = self.extractor.extract(db_path, db_id)
        return self._schema_cache[db_id]

    def get_index(self, db_path: Path, db_id: str) -> SchemaIndex:
        """Get schema index with caching."""
        if db_id not in self._index_cache:
            schema = self.get_schema(db_path, db_id)
            index = SchemaIndex(db_id)
            index.build(schema)
            self._index_cache[db_id] = index
        return self._index_cache[db_id]

    def retrieve_tables(
        self, db_path: Path, db_id: str, question: str, evidence: str = ""
    ) -> List[str]:
        """Retrieve relevant tables for a question.

        Args:
            db_path: Path to database.
            db_id: Database identifier.
            question: Natural language question.
            evidence: Additional context/hints.

        Returns:
            List of relevant table names.
        """
        index = self.get_index(db_path, db_id)

        # Combine question and evidence for better retrieval
        query = question
        if evidence:
            query = f"{question} {evidence}"

        retrieved = index.query(query, top_k=self.top_k_tables)

        # Also include FK-related tables
        schema = self.get_schema(db_path, db_id)
        extended = set(retrieved)

        for table_name in retrieved:
            if table_name in schema.tables:
                table_info = schema.tables[table_name]
                for fk in table_info.foreign_keys:
                    extended.add(fk.ref_table)

        return list(extended)[:self.top_k_tables + 2]  # Allow slightly more

    def build_prompt(
        self,
        schema: DatabaseSchema,
        question: str,
        retrieved_tables: List[str],
        evidence: str = "",
    ) -> str:
        """Build prompt with only retrieved tables.

        Args:
            schema: Full database schema.
            question: Natural language question.
            retrieved_tables: List of tables to include.
            evidence: Additional context/hints.

        Returns:
            Formatted prompt string.
        """
        # Build DDL for retrieved tables only
        ddl_parts = []
        for table_name in retrieved_tables:
            if table_name in schema.tables:
                table_info = schema.tables[table_name]
                ddl_parts.append(f"-- {table_info.row_count} rows\n{table_info.ddl}")

        schema_str = "\n\n".join(ddl_parts)

        # Build foreign key info for retrieved tables
        fk_parts = []
        for table_name in retrieved_tables:
            if table_name in schema.tables:
                table_info = schema.tables[table_name]
                for fk in table_info.foreign_keys:
                    fk_parts.append(f"-- {table_name}.{fk.column} -> {fk.ref_table}.{fk.ref_column}")

        foreign_keys_str = "\n".join(fk_parts) if fk_parts else "-- (none in selected tables)"

        # Build sample data
        sample_data = ""
        if self.include_sample_data:
            sample_parts = []
            for table_name in retrieved_tables[:3]:  # Limit sample data
                if table_name in schema.tables:
                    table_info = schema.tables[table_name]
                    if table_info.sample_rows:
                        part = f"-- Sample from {table_name}:\n"
                        columns = table_info.column_names
                        part += f"-- Columns: {', '.join(columns)}\n"
                        for row in table_info.sample_rows[:2]:
                            values = [str(row.get(col, "NULL"))[:30] for col in columns]
                            part += f"-- ({', '.join(values)})\n"
                        sample_parts.append(part)

            if sample_parts:
                sample_data = "Sample Data:\n" + "\n".join(sample_parts)

        # Format evidence
        evidence_str = f"Hint: {evidence}" if evidence else ""

        return USER_PROMPT_TEMPLATE.format(
            schema=schema_str,
            foreign_keys=foreign_keys_str,
            sample_data=sample_data,
            question=question,
            evidence=evidence_str,
        )

    def generate(
        self,
        example: BirdExample,
        db_path: Path,
    ) -> RAGResult:
        """Generate SQL for a single example using RAG.

        Args:
            example: BIRD example to process.
            db_path: Path to database file.

        Returns:
            RAGResult with predicted SQL.
        """
        # Get full schema
        schema = self.get_schema(db_path, example.db_id)

        # Retrieve relevant tables (including evidence for better retrieval)
        retrieved_tables = self.retrieve_tables(
            db_path, example.db_id, example.question, example.evidence
        )

        # Build prompt with retrieved tables
        prompt = self.build_prompt(
            schema, example.question, retrieved_tables, example.evidence
        )

        # Generate
        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=1024,
        )

        return RAGResult(
            question=example.question,
            predicted_sql=response.sql,
            ground_truth_sql=example.sql,
            db_id=example.db_id,
            raw_response=response.content,
            tokens_used=response.total_tokens,
            retrieved_tables=retrieved_tables,
            total_tables=len(schema.tables),
        )


if __name__ == "__main__":
    from rich.console import Console
    from rich.panel import Panel
    from rich.syntax import Syntax

    from src.data_loader import BirdDataLoader
    from src.utils.llm_client import get_llm_client

    console = Console()

    # Setup
    loader = BirdDataLoader()
    llm_client = get_llm_client("openai", model="gpt-4o-mini")
    method = RAGMethod(llm_client, top_k_tables=4)

    # Get a sample example from financial database
    examples = list(loader.iterate_examples(db_id="financial"))
    db_path = loader.get_database_path("financial")

    console.print(f"\n[bold]Testing RAG Method[/bold]")
    console.print(f"Database: financial ({len(examples)} examples)")
    console.print(f"Model: {llm_client.get_model_name()}\n")

    # Test with first example
    example = examples[0]
    console.print(Panel(
        f"[cyan]Question:[/cyan] {example.question}\n"
        f"[cyan]Evidence:[/cyan] {example.evidence or '(none)'}\n"
        f"[cyan]Difficulty:[/cyan] {example.difficulty}",
        title="Input"
    ))

    # Generate
    console.print("\n[dim]Retrieving relevant tables and generating SQL...[/dim]\n")
    result = method.generate(example, db_path)

    # Show retrieved tables
    console.print(f"[yellow]Retrieved tables ({len(result.retrieved_tables)}/{result.total_tables}):[/yellow] {', '.join(result.retrieved_tables)}")

    # Show results
    console.print(Panel(
        Syntax(result.predicted_sql, "sql", theme="monokai"),
        title="Predicted SQL"
    ))

    console.print(Panel(
        Syntax(result.ground_truth_sql, "sql", theme="monokai"),
        title="Ground Truth SQL"
    ))

    console.print(f"\n[dim]Tokens used: {result.tokens_used}[/dim]")
