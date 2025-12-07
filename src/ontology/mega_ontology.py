"""Mega-Ontology: Complete database understanding for text-to-SQL.

Contains:
1. Value Dictionary - ALL distinct values from DB
2. Value Statistics - counts per value
3. Semantic Mappings - learned from training
4. SQL Templates - extracted from training
5. Join Paths - all valid FK paths
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional, Any
from collections import Counter

from src.schema_extractor import DatabaseSchema, SchemaExtractor


@dataclass
class ValueStats:
    """Statistics for column values."""
    column: str
    distinct_count: int
    total_count: int
    top_values: List[Tuple[str, int]]  # (value, count)
    null_count: int
    sample_values: List[str]


@dataclass
class JoinPath:
    """Valid join path between tables."""
    from_table: str
    to_table: str
    path: List[str]  # List of tables in order
    joins: List[str]  # JOIN conditions
    description: str


@dataclass
class SQLTemplate:
    """SQL template learned from training."""
    question_pattern: str  # e.g., "count X in Y"
    template: str  # e.g., "SELECT COUNT(*) FROM {table} WHERE {condition}"
    tables: List[str]
    example_question: str
    example_sql: str


@dataclass
class SemanticMapping:
    """Mapping from natural language to DB value."""
    phrase: str  # e.g., "gold card"
    column: str  # e.g., "card.type"
    value: str   # e.g., "gold"
    confidence: float
    source: str  # "training" or "ontology"


@dataclass
class MegaOntology:
    """Complete database knowledge for text-to-SQL."""

    db_id: str
    schema: DatabaseSchema

    # Value Dictionary - ALL distinct values per column
    value_dictionary: Dict[str, Set[str]] = field(default_factory=dict)

    # Value Statistics per column
    value_stats: Dict[str, ValueStats] = field(default_factory=dict)

    # Semantic Mappings (phrase -> column.value)
    semantic_mappings: List[SemanticMapping] = field(default_factory=list)

    # Column Meanings
    column_meanings: Dict[str, str] = field(default_factory=dict)

    # Join Paths (all valid FK paths)
    join_paths: List[JoinPath] = field(default_factory=list)

    # SQL Templates from training
    sql_templates: List[SQLTemplate] = field(default_factory=list)

    # Business Rules
    business_rules: List[str] = field(default_factory=list)

    def get_value_mapping(self, phrase: str) -> Optional[SemanticMapping]:
        """Find semantic mapping for phrase."""
        phrase_lower = phrase.lower()
        for mapping in self.semantic_mappings:
            if mapping.phrase.lower() == phrase_lower:
                return mapping
        # Partial match
        for mapping in self.semantic_mappings:
            if mapping.phrase.lower() in phrase_lower or phrase_lower in mapping.phrase.lower():
                return mapping
        return None

    def get_column_values(self, column: str) -> Set[str]:
        """Get all distinct values for a column."""
        return self.value_dictionary.get(column, set())

    def find_closest_value(self, column: str, target: str) -> Optional[str]:
        """Find closest matching value in column."""
        values = self.value_dictionary.get(column, set())
        if not values:
            return None

        target_lower = target.lower()

        # Exact match (case-insensitive)
        for v in values:
            if v.lower() == target_lower:
                return v

        # Partial match
        for v in values:
            if target_lower in v.lower() or v.lower() in target_lower:
                return v

        return None

    def get_join_path(self, from_table: str, to_table: str) -> Optional[JoinPath]:
        """Get join path between two tables."""
        for jp in self.join_paths:
            if jp.from_table == from_table and jp.to_table == to_table:
                return jp
            if jp.to_table == from_table and jp.from_table == to_table:
                # Reverse path
                return JoinPath(
                    from_table=from_table,
                    to_table=to_table,
                    path=list(reversed(jp.path)),
                    joins=jp.joins,  # Joins are symmetric
                    description=f"Reverse of: {jp.description}"
                )
        return None

    def match_template(self, question: str) -> Optional[SQLTemplate]:
        """Match question to SQL template."""
        q_lower = question.lower()
        best_match = None
        best_score = 0

        for template in self.sql_templates:
            # Simple keyword matching
            pattern_words = set(template.question_pattern.lower().split())
            question_words = set(q_lower.split())
            overlap = len(pattern_words & question_words)
            score = overlap / len(pattern_words) if pattern_words else 0

            if score > best_score and score > 0.5:
                best_score = score
                best_match = template

        return best_match

    def to_context_string(self, relevant_tables: List[str] = None) -> str:
        """Convert to string for LLM context."""
        parts = []

        # Value Mappings
        parts.append("## Value Mappings (CRITICAL)")
        mappings_by_col = {}
        for m in self.semantic_mappings:
            if m.column not in mappings_by_col:
                mappings_by_col[m.column] = []
            mappings_by_col[m.column].append(m)

        for col, maps in mappings_by_col.items():
            meaning = self.column_meanings.get(col, "")
            parts.append(f"\n**{col}** ({meaning}):")
            for m in maps[:10]:  # Limit per column
                parts.append(f"  '{m.phrase}' -> '{m.value}'")

        # Column Meanings
        parts.append("\n## Column Meanings")
        for col, meaning in self.column_meanings.items():
            parts.append(f"- {col}: {meaning}")

        # Join Patterns
        parts.append("\n## Join Patterns")
        for jp in self.join_paths:
            parts.append(f"- {jp.description}: {' -> '.join(jp.path)}")
            parts.append(f"  Joins: {' AND '.join(jp.joins)}")

        # Business Rules
        if self.business_rules:
            parts.append("\n## Business Rules")
            for rule in self.business_rules:
                parts.append(f"- {rule}")

        return "\n".join(parts)

    def save(self, filepath: Path) -> None:
        """Save ontology to JSON."""
        data = {
            "db_id": self.db_id,
            "value_dictionary": {k: list(v) for k, v in self.value_dictionary.items()},
            "value_stats": {
                k: {
                    "column": v.column,
                    "distinct_count": v.distinct_count,
                    "total_count": v.total_count,
                    "top_values": v.top_values,
                    "null_count": v.null_count,
                    "sample_values": v.sample_values,
                }
                for k, v in self.value_stats.items()
            },
            "semantic_mappings": [
                {
                    "phrase": m.phrase,
                    "column": m.column,
                    "value": m.value,
                    "confidence": m.confidence,
                    "source": m.source,
                }
                for m in self.semantic_mappings
            ],
            "column_meanings": self.column_meanings,
            "join_paths": [
                {
                    "from_table": jp.from_table,
                    "to_table": jp.to_table,
                    "path": jp.path,
                    "joins": jp.joins,
                    "description": jp.description,
                }
                for jp in self.join_paths
            ],
            "sql_templates": [
                {
                    "question_pattern": t.question_pattern,
                    "template": t.template,
                    "tables": t.tables,
                    "example_question": t.example_question,
                    "example_sql": t.example_sql,
                }
                for t in self.sql_templates
            ],
            "business_rules": self.business_rules,
        }

        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, filepath: Path, schema: DatabaseSchema) -> "MegaOntology":
        """Load ontology from JSON."""
        with open(filepath) as f:
            data = json.load(f)

        ontology = cls(db_id=data["db_id"], schema=schema)

        ontology.value_dictionary = {
            k: set(v) for k, v in data.get("value_dictionary", {}).items()
        }

        for k, v in data.get("value_stats", {}).items():
            ontology.value_stats[k] = ValueStats(
                column=v["column"],
                distinct_count=v["distinct_count"],
                total_count=v["total_count"],
                top_values=v["top_values"],
                null_count=v["null_count"],
                sample_values=v["sample_values"],
            )

        for m in data.get("semantic_mappings", []):
            ontology.semantic_mappings.append(SemanticMapping(
                phrase=m["phrase"],
                column=m["column"],
                value=m["value"],
                confidence=m.get("confidence", 1.0),
                source=m.get("source", "loaded"),
            ))

        ontology.column_meanings = data.get("column_meanings", {})

        for jp in data.get("join_paths", []):
            ontology.join_paths.append(JoinPath(
                from_table=jp["from_table"],
                to_table=jp["to_table"],
                path=jp["path"],
                joins=jp["joins"],
                description=jp["description"],
            ))

        for t in data.get("sql_templates", []):
            ontology.sql_templates.append(SQLTemplate(
                question_pattern=t["question_pattern"],
                template=t["template"],
                tables=t["tables"],
                example_question=t["example_question"],
                example_sql=t["example_sql"],
            ))

        ontology.business_rules = data.get("business_rules", [])

        return ontology


class MegaOntologyBuilder:
    """Build MegaOntology from database and training data."""

    def __init__(self, db_path: Path, db_id: str):
        self.db_path = db_path
        self.db_id = db_id
        self.extractor = SchemaExtractor(sample_rows=5)
        self.schema = self.extractor.extract(db_path, db_id)

    def build(
        self,
        train_examples: List[Any] = None,
        base_ontology_path: Path = None,
    ) -> MegaOntology:
        """Build complete MegaOntology.

        Args:
            train_examples: Training examples (ONLY train, not test!)
            base_ontology_path: Path to hand-crafted base ontology
        """
        ontology = MegaOntology(db_id=self.db_id, schema=self.schema)

        # 1. Profile database - get ALL distinct values
        self._profile_database(ontology)

        # 2. Build join paths from FK relationships
        self._build_join_paths(ontology)

        # 3. Load base ontology (hand-crafted semantic mappings)
        if base_ontology_path and base_ontology_path.exists():
            self._load_base_ontology(ontology, base_ontology_path)

        # 4. Learn from training examples (if provided)
        if train_examples:
            self._learn_from_training(ontology, train_examples)

        # 5. Add business rules
        self._add_business_rules(ontology)

        return ontology

    def _profile_database(self, ontology: MegaOntology) -> None:
        """Profile all columns in database."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        for table_name, table_info in self.schema.tables.items():
            for col in table_info.columns:
                col_key = f"{table_name}.{col.name}"

                try:
                    # Get distinct values
                    cursor.execute(f'SELECT DISTINCT "{col.name}" FROM "{table_name}" WHERE "{col.name}" IS NOT NULL')
                    values = [str(row[0]) for row in cursor.fetchall()]
                    ontology.value_dictionary[col_key] = set(values)

                    # Get value counts
                    cursor.execute(f'SELECT "{col.name}", COUNT(*) FROM "{table_name}" GROUP BY "{col.name}" ORDER BY COUNT(*) DESC LIMIT 20')
                    top_values = [(str(row[0]), row[1]) for row in cursor.fetchall()]

                    # Get total and null counts
                    cursor.execute(f'SELECT COUNT(*), SUM(CASE WHEN "{col.name}" IS NULL THEN 1 ELSE 0 END) FROM "{table_name}"')
                    total, nulls = cursor.fetchone()

                    ontology.value_stats[col_key] = ValueStats(
                        column=col_key,
                        distinct_count=len(values),
                        total_count=total,
                        top_values=top_values,
                        null_count=nulls or 0,
                        sample_values=values[:10],
                    )
                except Exception as e:
                    # Skip columns that can't be profiled
                    continue

        conn.close()

    def _build_join_paths(self, ontology: MegaOntology) -> None:
        """Build join paths from FK relationships."""
        # Get FK graph
        fk_graph = self.schema.get_foreign_key_graph()

        # Direct relationships
        for table, fks in fk_graph.items():
            for fk_col, ref_table, ref_col in fks:
                ontology.join_paths.append(JoinPath(
                    from_table=table,
                    to_table=ref_table,
                    path=[table, ref_table],
                    joins=[f"{table}.{fk_col} = {ref_table}.{ref_col}"],
                    description=f"{table} to {ref_table}"
                ))

        # Common multi-hop paths (hardcoded for financial)
        common_paths = [
            JoinPath(
                from_table="card",
                to_table="client",
                path=["card", "disp", "client"],
                joins=["card.disp_id = disp.disp_id", "disp.client_id = client.client_id"],
                description="Card to Client (via disp)"
            ),
            JoinPath(
                from_table="card",
                to_table="account",
                path=["card", "disp", "account"],
                joins=["card.disp_id = disp.disp_id", "disp.account_id = account.account_id"],
                description="Card to Account (via disp)"
            ),
            JoinPath(
                from_table="loan",
                to_table="client",
                path=["loan", "account", "disp", "client"],
                joins=[
                    "loan.account_id = account.account_id",
                    "account.account_id = disp.account_id",
                    "disp.client_id = client.client_id"
                ],
                description="Loan to Client (via account, disp)"
            ),
            JoinPath(
                from_table="account",
                to_table="client",
                path=["account", "disp", "client"],
                joins=["account.account_id = disp.account_id", "disp.client_id = client.client_id"],
                description="Account to Client (via disp)"
            ),
            JoinPath(
                from_table="client",
                to_table="district",
                path=["client", "district"],
                joins=["client.district_id = district.district_id"],
                description="Client to District (residence)"
            ),
            JoinPath(
                from_table="account",
                to_table="district",
                path=["account", "district"],
                joins=["account.district_id = district.district_id"],
                description="Account to District (branch location)"
            ),
        ]

        for path in common_paths:
            if path not in ontology.join_paths:
                ontology.join_paths.append(path)

    def _load_base_ontology(self, ontology: MegaOntology, path: Path) -> None:
        """Load hand-crafted base ontology."""
        with open(path) as f:
            base = json.load(f)

        # Load value mappings
        for col, info in base.get("value_mappings", {}).items():
            meaning = info.get("column_meaning", "")
            ontology.column_meanings[col] = meaning

            for phrase, value in info.get("mappings", {}).items():
                ontology.semantic_mappings.append(SemanticMapping(
                    phrase=phrase,
                    column=col,
                    value=value,
                    confidence=1.0,
                    source="ontology"
                ))

        # Load column meanings
        ontology.column_meanings.update(base.get("column_meanings", {}))

        # Load business rules
        ontology.business_rules.extend(base.get("business_rules", []))

    def _learn_from_training(self, ontology: MegaOntology, examples: List[Any]) -> None:
        """Learn patterns from training examples."""
        for ex in examples:
            # Extract value mappings from SQL
            self._extract_value_mappings(ontology, ex.question, ex.sql, ex.evidence)

            # Extract SQL template
            self._extract_sql_template(ontology, ex.question, ex.sql)

    def _extract_value_mappings(
        self,
        ontology: MegaOntology,
        question: str,
        sql: str,
        evidence: str
    ) -> None:
        """Extract value mappings from question-SQL pair."""
        # Find quoted values in SQL
        quoted_values = re.findall(r"'([^']+)'", sql)

        question_lower = question.lower()
        evidence_lower = (evidence or "").lower()
        text = f"{question_lower} {evidence_lower}"

        for value in quoted_values:
            value_lower = value.lower()

            # Skip numeric and common SQL values
            if value_lower in ('asc', 'desc', '%', 'null'):
                continue

            # Check if value or similar phrase appears in question/evidence
            if value_lower in text:
                # Find which column this value belongs to
                for col, values in ontology.value_dictionary.items():
                    if value in values:
                        # Check if mapping already exists
                        exists = any(
                            m.phrase.lower() == value_lower and m.column == col
                            for m in ontology.semantic_mappings
                        )
                        if not exists:
                            ontology.semantic_mappings.append(SemanticMapping(
                                phrase=value,
                                column=col,
                                value=value,
                                confidence=0.8,
                                source="training"
                            ))
                        break

    def _extract_sql_template(
        self,
        ontology: MegaOntology,
        question: str,
        sql: str
    ) -> None:
        """Extract SQL template from example."""
        # Classify question type
        q_lower = question.lower()

        if q_lower.startswith("how many") or "count" in q_lower:
            pattern = "count query"
        elif "average" in q_lower or "avg" in q_lower:
            pattern = "average query"
        elif "maximum" in q_lower or "highest" in q_lower or "most" in q_lower:
            pattern = "maximum query"
        elif "minimum" in q_lower or "lowest" in q_lower or "least" in q_lower:
            pattern = "minimum query"
        elif "list" in q_lower or "what are" in q_lower:
            pattern = "list query"
        elif "which" in q_lower and "higher" in q_lower:
            pattern = "comparison query"
        else:
            pattern = "general query"

        # Extract tables from SQL
        tables = re.findall(r'FROM\s+(\w+)|JOIN\s+(\w+)', sql, re.IGNORECASE)
        tables = [t[0] or t[1] for t in tables]

        # Add template if new
        exists = any(
            t.example_sql == sql for t in ontology.sql_templates
        )
        if not exists and len(ontology.sql_templates) < 50:  # Limit templates
            ontology.sql_templates.append(SQLTemplate(
                question_pattern=pattern,
                template=sql,  # Full SQL as template
                tables=list(set(tables)),
                example_question=question,
                example_sql=sql,
            ))

    def _add_business_rules(self, ontology: MegaOntology) -> None:
        """Add domain-specific business rules."""
        financial_rules = [
            "loan.status: A=finished paid, B=finished unpaid, C=running OK, D=running in debt",
            "account.frequency: POPLATEK MESICNE=monthly, POPLATEK PO OBRATU=after transaction, POPLATEK TYDNE=weekly",
            "client.gender: M=male, F=female",
            "disp.type: OWNER=account owner, DISPONENT=authorized user",
            "Card-to-client requires JOIN through disp table",
            "Loan-to-client requires JOIN through account and disp tables",
            "district.A3 = region name, district.A11 = average salary, district.A12/A13 = unemployment rate",
            "eligible for loan typically means status IN ('A', 'C')",
        ]

        for rule in financial_rules:
            if rule not in ontology.business_rules:
                ontology.business_rules.append(rule)


if __name__ == "__main__":
    from rich.console import Console
    from rich.table import Table
    from src.data_loader import BirdDataLoader

    console = Console()

    # Setup
    loader = BirdDataLoader()
    db_path = loader.get_database_path("financial")
    base_ontology = Path("data/ontologies/financial_ontology.json")

    # Get training examples (first half of dev for demo)
    all_examples = list(loader.iterate_examples(db_id="financial"))
    train_examples = all_examples[:len(all_examples)//2]

    console.print("\n[bold]Building Mega-Ontology for Financial Database[/bold]")
    console.print(f"Using {len(train_examples)} training examples\n")

    # Build
    builder = MegaOntologyBuilder(db_path, "financial")
    ontology = builder.build(
        train_examples=train_examples,
        base_ontology_path=base_ontology,
    )

    # Display stats
    console.print(f"[green]Mega-Ontology built:[/green]")
    console.print(f"  - Columns profiled: {len(ontology.value_dictionary)}")
    console.print(f"  - Semantic mappings: {len(ontology.semantic_mappings)}")
    console.print(f"  - Join paths: {len(ontology.join_paths)}")
    console.print(f"  - SQL templates: {len(ontology.sql_templates)}")
    console.print(f"  - Business rules: {len(ontology.business_rules)}")

    # Show sample value stats
    table = Table(title="Sample Column Statistics")
    table.add_column("Column", style="cyan")
    table.add_column("Distinct", style="green")
    table.add_column("Top Values", style="yellow")

    for col in ["card.type", "loan.status", "account.frequency", "district.A3"]:
        if col in ontology.value_stats:
            stats = ontology.value_stats[col]
            top = ", ".join(f"{v[0]}({v[1]})" for v in stats.top_values[:3])
            table.add_row(col, str(stats.distinct_count), top)

    console.print(table)

    # Save
    output_path = Path("data/ontologies/financial_mega_ontology.json")
    ontology.save(output_path)
    console.print(f"\n[dim]Saved to: {output_path}[/dim]")
