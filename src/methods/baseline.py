"""Baseline method: Full schema in context.

This method provides the entire database DDL to the LLM
and asks it to generate SQL from natural language questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.data_loader import BirdExample
from src.schema_extractor import DatabaseSchema, SchemaExtractor
from src.utils.llm_client import BaseLLMClient, LLMResponse


SYSTEM_PROMPT = """You are an expert SQL query generator. Given a database schema and a natural language question, generate a valid SQLite query that answers the question.

Rules:
1. Only output the SQL query, no explanations
2. Use SQLite syntax
3. Be precise with table and column names
4. Use appropriate JOINs when needed
5. Handle NULL values appropriately
6. Wrap the SQL in ```sql code blocks"""


USER_PROMPT_TEMPLATE = """Database Schema:
{schema}

{sample_data}

Question: {question}

{evidence}

Generate a SQL query to answer the question. Output only the SQL query wrapped in ```sql code blocks."""


@dataclass
class BaselineResult:
    """Result from baseline method."""

    question: str
    predicted_sql: str
    ground_truth_sql: str
    db_id: str
    raw_response: str
    tokens_used: int


class BaselineMethod:
    """Full schema in context baseline method."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        include_sample_data: bool = True,
        sample_tables: int = 5,
        sample_rows: int = 3,
    ):
        """Initialize baseline method.

        Args:
            llm_client: LLM client to use for generation.
            include_sample_data: Whether to include sample data in prompt.
            sample_tables: Number of tables to include sample data for.
            sample_rows: Number of sample rows per table.
        """
        self.llm_client = llm_client
        self.include_sample_data = include_sample_data
        self.sample_tables = sample_tables
        self.extractor = SchemaExtractor(sample_rows=sample_rows)
        self._schema_cache: dict[str, DatabaseSchema] = {}

    def get_schema(self, db_path: Path, db_id: str) -> DatabaseSchema:
        """Get schema with caching.

        Args:
            db_path: Path to database file.
            db_id: Database identifier.

        Returns:
            DatabaseSchema object.
        """
        if db_id not in self._schema_cache:
            self._schema_cache[db_id] = self.extractor.extract(db_path, db_id)
        return self._schema_cache[db_id]

    def build_prompt(
        self,
        schema: DatabaseSchema,
        question: str,
        evidence: str = "",
    ) -> str:
        """Build prompt for LLM.

        Args:
            schema: Database schema.
            question: Natural language question.
            evidence: Additional context/hints.

        Returns:
            Formatted prompt string.
        """
        # Get full DDL
        schema_str = self.extractor.get_ddl_string(schema)

        # Get sample data if enabled
        sample_data = ""
        if self.include_sample_data:
            sample_data = f"Sample Data:\n{self.extractor.get_sample_data_string(schema, self.sample_tables)}"

        # Format evidence
        evidence_str = f"Hint: {evidence}" if evidence else ""

        return USER_PROMPT_TEMPLATE.format(
            schema=schema_str,
            sample_data=sample_data,
            question=question,
            evidence=evidence_str,
        )

    def generate(
        self,
        example: BirdExample,
        db_path: Path,
    ) -> BaselineResult:
        """Generate SQL for a single example.

        Args:
            example: BIRD example to process.
            db_path: Path to database file.

        Returns:
            BaselineResult with predicted SQL.
        """
        # Get schema
        schema = self.get_schema(db_path, example.db_id)

        # Build prompt
        prompt = self.build_prompt(schema, example.question, example.evidence)

        # Generate
        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=1024,
        )

        return BaselineResult(
            question=example.question,
            predicted_sql=response.sql,
            ground_truth_sql=example.sql,
            db_id=example.db_id,
            raw_response=response.content,
            tokens_used=response.total_tokens,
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
    method = BaselineMethod(llm_client)

    # Get a sample example from financial database
    examples = list(loader.iterate_examples(db_id="financial"))
    db_path = loader.get_database_path("financial")

    console.print(f"\n[bold]Testing Baseline Method[/bold]")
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
    console.print("\n[dim]Generating SQL...[/dim]\n")
    result = method.generate(example, db_path)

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

    # Check if they match (simple string comparison)
    pred_normalized = " ".join(result.predicted_sql.lower().split())
    gt_normalized = " ".join(result.ground_truth_sql.lower().split())

    if pred_normalized == gt_normalized:
        console.print("[green]✓ Exact match![/green]")
    else:
        console.print("[yellow]≈ SQL differs (may still be semantically correct)[/yellow]")
