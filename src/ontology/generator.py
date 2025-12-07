"""LLM-assisted ontology generator.

Generates semantic ontology from database schema using LLM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from src.schema_extractor import DatabaseSchema, SchemaExtractor
from src.utils.llm_client import BaseLLMClient


ONTOLOGY_GENERATION_PROMPT = """You are a database semantics expert. Analyze this database and training examples to create a semantic ontology for text-to-SQL conversion.

## Database Schema
{schema}

## Sample Data
{sample_data}

## Training Examples (LEARN FROM THESE!)
{train_examples}

Generate a JSON ontology. FOCUS on what helps SQL generation:

{{
  "entities": [
    {{
      "name": "Account",
      "table": "account",
      "description": "Bank account"
    }}
  ],
  "relationships": [
    {{
      "from_table": "account",
      "to_table": "district",
      "join": "account.district_id = district.district_id",
      "meaning": "account location"
    }}
  ],
  "value_mappings": [
    {{
      "phrase": "issuance after transaction",
      "column": "account.frequency",
      "value": "POPLATEK PO OBRATU"
    }},
    {{
      "phrase": "East Bohemia region",
      "column": "district.A3",
      "value": "east Bohemia"
    }}
  ],
  "sql_patterns": [
    {{
      "question_type": "count accounts by region",
      "tables": ["account", "district"],
      "template": "SELECT COUNT(*) FROM account JOIN district ON account.district_id = district.district_id WHERE district.A3 = ?"
    }}
  ],
  "column_meanings": {{
    "district.A3": "region name",
    "district.A4": "number of inhabitants",
    "account.frequency": "statement issuance frequency"
  }}
}}

CRITICAL - Learn from training examples:
1. Map natural language phrases to EXACT database values (e.g., "gold card" -> card.type = 'gold')
2. Identify which JOINs are needed for which questions
3. Note column meanings from context (e.g., A3, A4 column names)

Output ONLY valid JSON, no markdown."""


@dataclass
class Entity:
    """Semantic entity from ontology."""

    name: str
    table: str
    description: str
    key_attributes: List[str] = field(default_factory=list)
    business_meaning: str = ""


@dataclass
class Relationship:
    """Relationship between entities."""

    from_entity: str
    to_entity: str
    relationship_type: str
    description: str
    join_condition: str = ""


@dataclass
class BusinessRule:
    """Business rule from ontology."""

    rule: str
    affected_entities: List[str] = field(default_factory=list)
    sql_hint: str = ""


@dataclass
class DatabaseOntology:
    """Complete ontology for a database."""

    db_id: str
    entities: List[Entity] = field(default_factory=list)
    relationships: List[Relationship] = field(default_factory=list)
    business_rules: List[BusinessRule] = field(default_factory=list)
    domain_vocabulary: Dict[str, str] = field(default_factory=dict)

    def get_entity_by_table(self, table_name: str) -> Optional[Entity]:
        """Get entity for a table name."""
        for entity in self.entities:
            if entity.table.lower() == table_name.lower():
                return entity
        return None

    def get_related_entities(self, entity_name: str) -> List[str]:
        """Get entities related to given entity."""
        related = set()
        for rel in self.relationships:
            if rel.from_entity == entity_name:
                related.add(rel.to_entity)
            elif rel.to_entity == entity_name:
                related.add(rel.from_entity)
        return list(related)

    def to_context_string(self) -> str:
        """Convert ontology to string for LLM context."""
        parts = []

        # Entities
        parts.append("## Entities")
        for entity in self.entities:
            parts.append(f"- **{entity.name}** (table: {entity.table}): {entity.description}")
            if entity.business_meaning:
                parts.append(f"  Business context: {entity.business_meaning}")

        # Relationships
        parts.append("\n## Relationships")
        for rel in self.relationships:
            parts.append(f"- {rel.from_entity} -> {rel.to_entity} ({rel.relationship_type}): {rel.description}")

        # Business Rules
        if self.business_rules:
            parts.append("\n## Business Rules")
            for rule in self.business_rules:
                parts.append(f"- {rule.rule}")
                if rule.sql_hint:
                    parts.append(f"  SQL hint: {rule.sql_hint}")

        # Vocabulary
        if self.domain_vocabulary:
            parts.append("\n## Domain Vocabulary")
            for term, definition in self.domain_vocabulary.items():
                parts.append(f"- **{term}**: {definition}")

        return "\n".join(parts)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "db_id": self.db_id,
            "entities": [
                {
                    "name": e.name,
                    "table": e.table,
                    "description": e.description,
                    "key_attributes": e.key_attributes,
                    "business_meaning": e.business_meaning,
                }
                for e in self.entities
            ],
            "relationships": [
                {
                    "from_entity": r.from_entity,
                    "to_entity": r.to_entity,
                    "relationship_type": r.relationship_type,
                    "description": r.description,
                    "join_condition": r.join_condition,
                }
                for r in self.relationships
            ],
            "business_rules": [
                {
                    "rule": b.rule,
                    "affected_entities": b.affected_entities,
                    "sql_hint": b.sql_hint,
                }
                for b in self.business_rules
            ],
            "domain_vocabulary": self.domain_vocabulary,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DatabaseOntology":
        """Create from dictionary."""
        ontology = cls(db_id=data["db_id"])

        for e in data.get("entities", []):
            ontology.entities.append(Entity(
                name=e["name"],
                table=e["table"],
                description=e["description"],
                key_attributes=e.get("key_attributes", []),
                business_meaning=e.get("business_meaning", ""),
            ))

        for r in data.get("relationships", []):
            ontology.relationships.append(Relationship(
                from_entity=r["from_entity"],
                to_entity=r["to_entity"],
                relationship_type=r["relationship_type"],
                description=r["description"],
                join_condition=r.get("join_condition", ""),
            ))

        for b in data.get("business_rules", []):
            ontology.business_rules.append(BusinessRule(
                rule=b["rule"],
                affected_entities=b.get("affected_entities", []),
                sql_hint=b.get("sql_hint", ""),
            ))

        ontology.domain_vocabulary = data.get("domain_vocabulary", {})

        return ontology


class OntologyGenerator:
    """Generate ontology from database schema using LLM."""

    def __init__(self, llm_client: BaseLLMClient, cache_dir: Optional[Path] = None):
        """Initialize generator.

        Args:
            llm_client: LLM client for generation.
            cache_dir: Directory to cache generated ontologies.
        """
        self.llm_client = llm_client
        self.cache_dir = cache_dir
        self.extractor = SchemaExtractor(sample_rows=3)

    def generate(
        self,
        db_path: Path,
        db_id: str,
        train_examples: Optional[List[str]] = None,
    ) -> DatabaseOntology:
        """Generate ontology for a database.

        IMPORTANT: Only use train data to avoid data leakage!
        Do NOT pass test/dev examples here.

        Args:
            db_path: Path to database file.
            db_id: Database identifier.
            train_examples: List of TRAINING questions (not test!) to understand patterns.

        Returns:
            Generated ontology.
        """
        # Check cache
        if self.cache_dir:
            cached = self._load_cached(db_id)
            if cached:
                return cached

        # Extract schema
        schema = self.extractor.extract(db_path, db_id)

        # Build prompt
        schema_str = self.extractor.get_ddl_string(schema)
        sample_str = self.extractor.get_sample_data_string(schema, max_tables=8)

        # Format train examples (if provided)
        train_str = ""
        if train_examples:
            if isinstance(train_examples[0], str) and "\n" in train_examples[0]:
                # Already formatted with Q/SQL pairs
                train_str = train_examples[0]
            else:
                train_str = "\n".join(f"- {q}" for q in train_examples[:20])
        else:
            train_str = "(No training examples provided - using schema only)"

        prompt = ONTOLOGY_GENERATION_PROMPT.format(
            schema=schema_str,
            sample_data=sample_str,
            train_examples=train_str,
        )

        # Generate
        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=4096,
        )

        # Parse response
        ontology = self._parse_response(response.content, db_id)

        # Cache
        if self.cache_dir:
            self._save_cached(ontology)

        return ontology

    def _parse_response(self, content: str, db_id: str) -> DatabaseOntology:
        """Parse LLM response into ontology.

        Args:
            content: LLM response content.
            db_id: Database identifier.

        Returns:
            Parsed ontology.
        """
        # Extract JSON from response
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]

        try:
            data = json.loads(content)
            data["db_id"] = db_id
            return DatabaseOntology.from_dict(data)
        except json.JSONDecodeError as e:
            # Return empty ontology on parse error
            return DatabaseOntology(db_id=db_id)

    def _load_cached(self, db_id: str) -> Optional[DatabaseOntology]:
        """Load cached ontology."""
        if not self.cache_dir:
            return None

        cache_file = self.cache_dir / f"{db_id}_ontology.json"
        if cache_file.exists():
            with open(cache_file) as f:
                data = json.load(f)
                return DatabaseOntology.from_dict(data)

        return None

    def _save_cached(self, ontology: DatabaseOntology) -> None:
        """Save ontology to cache."""
        if not self.cache_dir:
            return

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"{ontology.db_id}_ontology.json"

        with open(cache_file, "w") as f:
            json.dump(ontology.to_dict(), f, indent=2)


if __name__ == "__main__":
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel

    from src.data_loader import BirdDataLoader
    from src.utils.llm_client import get_llm_client

    console = Console()

    # Setup
    loader = BirdDataLoader()
    llm_client = get_llm_client("openai", model="gpt-4o")  # Use better model for ontology
    cache_dir = Path("data/ontologies")
    generator = OntologyGenerator(llm_client, cache_dir=cache_dir)

    # Generate for financial database
    db_path = loader.get_database_path("financial")

    # Try to load train examples if available
    train_examples = None
    try:
        # Load train data if available (only questions, no test data!)
        train_data = loader.load_train()
        train_for_db = [ex.question for ex in train_data if ex.db_id == "financial"]
        if train_for_db:
            train_examples = train_for_db
            console.print(f"[cyan]Using {len(train_examples)} training examples[/cyan]")
    except FileNotFoundError:
        console.print("[yellow]Train data not found, using schema-only ontology[/yellow]")

    console.print("\n[bold]Generating Ontology for Financial Database...[/bold]")
    console.print("[dim]Note: Using ONLY schema + train data (no test data) to avoid leakage[/dim]\n")

    ontology = generator.generate(db_path, "financial", train_examples=train_examples)

    # Display results
    console.print(f"[green]Generated ontology with:[/green]")
    console.print(f"  - {len(ontology.entities)} entities")
    console.print(f"  - {len(ontology.relationships)} relationships")
    console.print(f"  - {len(ontology.business_rules)} business rules")
    console.print(f"  - {len(ontology.domain_vocabulary)} vocabulary terms")

    # Show ontology
    console.print(Panel(
        Markdown(ontology.to_context_string()),
        title="Generated Ontology"
    ))
