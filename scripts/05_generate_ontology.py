#!/usr/bin/env python3
"""Generate rich ontology from training data.

Uses first half of dev data as "pseudo-train" to avoid data leakage.
The second half will be used for testing.
"""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from src.data_loader import BirdDataLoader
from src.ontology.generator import OntologyGenerator
from src.utils.llm_client import get_llm_client

console = Console()


def main():
    # Setup
    loader = BirdDataLoader()
    llm_client = get_llm_client("openai", model="gpt-4o")  # Use best model for ontology
    cache_dir = Path("data/ontologies")
    generator = OntologyGenerator(llm_client, cache_dir=cache_dir)

    db_path = loader.get_database_path("financial")

    # Get examples and split
    all_examples = list(loader.iterate_examples(db_id="financial"))
    split_point = len(all_examples) // 2

    # First half for training ontology (with question + SQL + evidence)
    train_examples = all_examples[:split_point]

    console.print(f"\n[bold]Generating Rich Ontology for Financial Database[/bold]")
    console.print(f"Using {len(train_examples)} examples as training data")
    console.print(f"Remaining {len(all_examples) - split_point} examples for testing")
    console.print("[dim]Note: No data leakage - test examples not seen during ontology generation[/dim]\n")

    # Format training examples with SQL (this is the key!)
    train_str_parts = []
    for ex in train_examples[:30]:  # Use 30 examples with full context
        train_str_parts.append(
            f"Q: {ex.question}\n"
            f"Evidence: {ex.evidence or 'none'}\n"
            f"SQL: {ex.sql}"
        )

    train_examples_text = "\n\n".join(train_str_parts)

    # Generate with rich context
    console.print("[cyan]Generating ontology with GPT-4o...[/cyan]")

    # Clear cache to force regeneration
    cache_file = cache_dir / "financial_ontology.json"
    if cache_file.exists():
        cache_file.unlink()

    ontology = generator.generate(
        db_path,
        "financial",
        train_examples=[train_examples_text],  # Pass as single combined string
    )

    # Display results
    console.print(f"\n[green]Generated ontology with:[/green]")
    console.print(f"  - {len(ontology.entities)} entities")
    console.print(f"  - {len(ontology.relationships)} relationships")
    console.print(f"  - {len(ontology.business_rules)} business rules")
    console.print(f"  - {len(ontology.domain_vocabulary)} vocabulary terms")

    # Show ontology
    console.print(Panel(
        Markdown(ontology.to_context_string()),
        title="Generated Ontology"
    ))

    console.print(f"\n[dim]Ontology saved to: {cache_file}[/dim]")


if __name__ == "__main__":
    main()
