"""Ontology-grounded method: Use semantic knowledge for SQL generation.

This method uses a hand-crafted rich ontology with:
- Value mappings (natural language -> DB values)
- Column meanings
- Join patterns
- Business rules
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any

from src.data_loader import BirdExample
from src.schema_extractor import DatabaseSchema, SchemaExtractor
from src.utils.llm_client import BaseLLMClient


SYSTEM_PROMPT = """You are an expert SQL query generator. You have access to:
1. Database schema with exact column types
2. Semantic ontology with value mappings and business rules
3. Join patterns showing how tables connect

CRITICAL: Use the value_mappings to convert natural language to exact database values.
For example: "issuance after transaction" -> frequency = 'POPLATEK PO OBRATU'

Rules:
1. Only output the SQL query, no explanations
2. Use SQLite syntax
3. Use EXACT values from value_mappings (case-sensitive!)
4. Use the join patterns for multi-table queries
5. Wrap the SQL in ```sql code blocks"""


USER_PROMPT_TEMPLATE = """## Database Schema
{schema}

## Value Mappings (CRITICAL - use exact DB values!)
{value_mappings}

## Column Meanings
{column_meanings}

## Join Patterns
{join_patterns}

## Business Rules
{business_rules}

## Question
{question}

## Hint
{evidence}

Generate a SQL query. Use the value mappings to convert natural language to exact database values.
Output only the SQL query wrapped in ```sql code blocks."""


@dataclass
class OntologyResult:
    """Result from ontology-grounded method."""

    question: str
    predicted_sql: str
    ground_truth_sql: str
    db_id: str
    raw_response: str
    tokens_used: int
    detected_entities: List[str]
    relevant_tables: List[str]


class OntologyGroundedMethod:
    """Ontology-grounded SQL generation using hand-crafted semantic knowledge."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        ontology_dir: Optional[Path] = None,
    ):
        """Initialize method.

        Args:
            llm_client: LLM client for generation.
            ontology_dir: Directory with ontology files.
        """
        self.llm_client = llm_client
        self.ontology_dir = ontology_dir or Path("data/ontologies")
        self.extractor = SchemaExtractor(sample_rows=2)

        self._schema_cache: Dict[str, DatabaseSchema] = {}
        self._ontology_cache: Dict[str, dict] = {}

    def get_schema(self, db_path: Path, db_id: str) -> DatabaseSchema:
        """Get schema with caching."""
        if db_id not in self._schema_cache:
            self._schema_cache[db_id] = self.extractor.extract(db_path, db_id)
        return self._schema_cache[db_id]

    def load_ontology(self, db_id: str) -> dict:
        """Load ontology from file."""
        if db_id not in self._ontology_cache:
            ontology_path = self.ontology_dir / f"{db_id}_ontology.json"
            if ontology_path.exists():
                with open(ontology_path) as f:
                    self._ontology_cache[db_id] = json.load(f)
            else:
                self._ontology_cache[db_id] = {}
        return self._ontology_cache[db_id]

    def find_relevant_mappings(
        self, question: str, evidence: str, ontology: dict
    ) -> str:
        """Find value mappings relevant to the question.

        Args:
            question: Natural language question.
            evidence: Additional hints.
            ontology: Loaded ontology.

        Returns:
            Formatted string of relevant mappings.
        """
        text = f"{question} {evidence}".lower()
        value_mappings = ontology.get("value_mappings", {})

        relevant = []
        for column, info in value_mappings.items():
            mappings = info.get("mappings", {})
            column_meaning = info.get("column_meaning", "")

            # Check if any mapping phrase appears in the question
            matched_mappings = {}
            for phrase, value in mappings.items():
                if phrase.lower() in text:
                    matched_mappings[phrase] = value

            if matched_mappings:
                relevant.append(f"**{column}** ({column_meaning}):")
                for phrase, value in matched_mappings.items():
                    relevant.append(f"  '{phrase}' -> '{value}'")

        # If nothing matched, include all mappings for key columns
        if not relevant:
            for column in ["account.frequency", "card.type", "loan.status", "district.A3", "client.gender"]:
                if column in value_mappings:
                    info = value_mappings[column]
                    relevant.append(f"**{column}** ({info.get('column_meaning', '')}):")
                    for phrase, value in list(info.get("mappings", {}).items())[:5]:
                        relevant.append(f"  '{phrase}' -> '{value}'")

        return "\n".join(relevant) if relevant else "(no specific mappings found)"

    def get_column_meanings(self, ontology: dict) -> str:
        """Format column meanings."""
        meanings = ontology.get("column_meanings", {})
        if not meanings:
            return "(no column meanings)"

        lines = []
        for col, meaning in meanings.items():
            lines.append(f"- {col}: {meaning}")
        return "\n".join(lines)

    def get_join_patterns(self, ontology: dict) -> str:
        """Format join patterns."""
        patterns = ontology.get("join_patterns", [])
        if not patterns:
            return "(no join patterns)"

        lines = []
        for p in patterns:
            desc = p.get("description", "")
            tables = ", ".join(p.get("tables", []))
            joins = " AND ".join(p.get("joins", []))
            lines.append(f"- {desc}: [{tables}] -> {joins}")
        return "\n".join(lines)

    def get_business_rules(self, ontology: dict) -> str:
        """Format business rules."""
        rules = ontology.get("business_rules", [])
        common = ontology.get("common_patterns", {})

        lines = []
        for rule in rules:
            lines.append(f"- {rule}")

        if common:
            lines.append("\nCommon patterns:")
            for pattern, hint in common.items():
                lines.append(f"- '{pattern}': {hint}")

        return "\n".join(lines) if lines else "(no rules)"

    def detect_tables(
        self, question: str, evidence: str, ontology: dict, schema: DatabaseSchema
    ) -> List[str]:
        """Detect which tables are needed based on question content."""
        text = f"{question} {evidence}".lower()

        # Keywords -> tables mapping
        table_keywords = {
            "account": ["account", "accounts", "frequency", "issuance"],
            "client": ["client", "customer", "male", "female", "gender", "birth"],
            "card": ["card", "cards", "gold", "classic", "junior"],
            "loan": ["loan", "loans", "debt", "paid", "unpaid", "status"],
            "trans": ["transaction", "transactions", "credit", "debit", "withdrawal", "balance"],
            "order": ["order", "orders", "standing order", "permanent"],
            "district": ["district", "region", "bohemia", "moravia", "prague", "inhabitants", "unemployment", "salary"],
            "disp": ["disposition", "owner", "disponent"]
        }

        detected = set()
        for table, keywords in table_keywords.items():
            for kw in keywords:
                if kw in text:
                    detected.add(table)
                    break

        # Add related tables via joins
        join_patterns = ontology.get("join_patterns", [])
        extended = set(detected)
        for pattern in join_patterns:
            tables = set(pattern.get("tables", []))
            if tables & detected:  # If any table matches
                extended.update(tables)

        # Ensure we have at least one table
        if not extended:
            extended = set(schema.table_names)

        return list(extended)

    def build_prompt(
        self,
        schema: DatabaseSchema,
        ontology: dict,
        question: str,
        evidence: str,
        relevant_tables: List[str],
    ) -> str:
        """Build prompt with semantic context."""
        # Build schema for relevant tables
        ddl_parts = []
        for table_name in relevant_tables:
            if table_name in schema.tables:
                table_info = schema.tables[table_name]
                ddl_parts.append(table_info.ddl)

        schema_str = "\n\n".join(ddl_parts)

        # Get semantic context
        value_mappings = self.find_relevant_mappings(question, evidence, ontology)
        column_meanings = self.get_column_meanings(ontology)
        join_patterns = self.get_join_patterns(ontology)
        business_rules = self.get_business_rules(ontology)

        return USER_PROMPT_TEMPLATE.format(
            schema=schema_str,
            value_mappings=value_mappings,
            column_meanings=column_meanings,
            join_patterns=join_patterns,
            business_rules=business_rules,
            question=question,
            evidence=evidence or "(none)",
        )

    def generate(
        self,
        example: BirdExample,
        db_path: Path,
    ) -> OntologyResult:
        """Generate SQL using ontology-grounded approach."""
        # Get schema and ontology
        schema = self.get_schema(db_path, example.db_id)
        ontology = self.load_ontology(example.db_id)

        # Detect relevant tables
        relevant_tables = self.detect_tables(
            example.question, example.evidence, ontology, schema
        )

        # Build prompt
        prompt = self.build_prompt(
            schema, ontology, example.question, example.evidence, relevant_tables
        )

        # Generate SQL
        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=1024,
        )

        return OntologyResult(
            question=example.question,
            predicted_sql=response.sql,
            ground_truth_sql=example.sql,
            db_id=example.db_id,
            raw_response=response.content,
            tokens_used=response.total_tokens,
            detected_entities=[],  # Not used in this version
            relevant_tables=relevant_tables,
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
    method = OntologyGroundedMethod(llm_client)

    # Get example
    examples = list(loader.iterate_examples(db_id="financial"))
    db_path = loader.get_database_path("financial")

    console.print(f"\n[bold]Testing Ontology-Grounded Method (v2)[/bold]")
    console.print(f"Using hand-crafted ontology with value mappings\n")

    # Test with first few examples
    for i, example in enumerate(examples[:3]):
        console.print(Panel(
            f"[cyan]Q:[/cyan] {example.question}\n"
            f"[cyan]Evidence:[/cyan] {example.evidence or '(none)'}\n"
            f"[cyan]Difficulty:[/cyan] {example.difficulty}",
            title=f"Example {i+1}"
        ))

        result = method.generate(example, db_path)

        console.print(f"[yellow]Tables:[/yellow] {', '.join(result.relevant_tables)}")
        console.print(Panel(Syntax(result.predicted_sql, "sql", theme="monokai"), title="Predicted"))
        console.print(Panel(Syntax(result.ground_truth_sql, "sql", theme="monokai"), title="Ground Truth"))
        console.print(f"[dim]Tokens: {result.tokens_used}[/dim]\n")
