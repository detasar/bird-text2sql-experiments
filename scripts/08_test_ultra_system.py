#!/usr/bin/env python3
"""Test Ultra Text-to-SQL system.

Tests the 6-phase mega-architecture for text-to-SQL.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table
from rich.panel import Panel

from src.data_loader import BirdDataLoader, BirdExample
from src.evaluation.executor import BirdEvaluator
from src.methods.ultra_text2sql import create_ultra_system, UltraTextToSQL
from src.utils.llm_client import get_llm_client

console = Console()


def run_ultra_benchmark(
    db_id: str = "financial",
    model: str = "gpt-4o-mini",
    limit: int = None,
    train_ratio: float = 0.5,  # First half for training ontology
) -> Dict:
    """Run benchmark with Ultra Text-to-SQL system."""
    # Load data
    loader = BirdDataLoader()
    all_examples = list(loader.iterate_examples(db_id=db_id))
    db_path = loader.get_database_path(db_id)
    base_ontology = Path("data/ontologies/financial_ontology.json")

    # Split: first half for ontology training, second half for testing
    split_point = int(len(all_examples) * train_ratio)
    train_examples = all_examples[:split_point]
    test_examples = all_examples[split_point:]

    if limit:
        test_examples = test_examples[:limit]

    console.print(f"\n[bold]Ultra Text-to-SQL Benchmark[/bold]")
    console.print(f"Database: {db_id}")
    console.print(f"Model: {model}")
    console.print(f"Train examples (for ontology): {len(train_examples)}")
    console.print(f"Test examples: {len(test_examples)}")
    console.print(f"[dim]No data leakage: test examples NOT used in ontology[/dim]\n")

    # Create system
    console.print("[cyan]Building Mega-Ontology...[/cyan]")
    llm_client = get_llm_client("openai", model=model)
    system = create_ultra_system(
        db_path=db_path,
        db_id=db_id,
        llm_client=llm_client,
        train_examples=train_examples,
        base_ontology_path=base_ontology,
    )
    console.print(f"[green]Ontology built with {len(system.ontology.semantic_mappings)} mappings[/green]\n")

    # Run evaluation
    evaluator = BirdEvaluator()
    results = []
    total_tokens = 0
    total_candidates = 0
    total_refinements = 0
    start_time = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Running Ultra System...", total=len(test_examples))

        for example in test_examples:
            try:
                result = system.generate(example)
                total_tokens += result.tokens_used
                total_candidates += result.candidates_generated
                total_refinements += result.refinement_rounds

                eval_result = evaluator.evaluate_single(
                    db_path=db_path,
                    question_id=example.question_id,
                    db_id=example.db_id,
                    question=example.question,
                    predicted_sql=result.predicted_sql,
                    ground_truth_sql=example.sql,
                )

                results.append({
                    "question_id": example.question_id,
                    "question": example.question,
                    "match": eval_result.execution_match,
                    "valid": eval_result.predicted_success,
                    "difficulty": example.difficulty,
                    "predicted_sql": result.predicted_sql,
                    "ground_truth_sql": example.sql,
                    "tokens": result.tokens_used,
                    "candidates": result.candidates_generated,
                    "refinements": result.refinement_rounds,
                    "confidence": result.confidence,
                    "source": result.verification_details.get("source", "unknown"),
                })

            except Exception as e:
                console.print(f"[red]Error on Q{example.question_id}: {e}[/red]")
                results.append({
                    "question_id": example.question_id,
                    "question": example.question,
                    "match": False,
                    "valid": False,
                    "difficulty": example.difficulty,
                    "error": str(e),
                })

            progress.update(task, advance=1)

    elapsed = time.time() - start_time

    # Calculate metrics
    total = len(results)
    matches = sum(1 for r in results if r.get("match", False))
    valid = sum(1 for r in results if r.get("valid", False))

    by_difficulty = {}
    for diff in ["simple", "moderate", "challenging"]:
        diff_results = [r for r in results if r.get("difficulty") == diff]
        if diff_results:
            diff_matches = sum(1 for r in diff_results if r.get("match", False))
            by_difficulty[diff] = {
                "total": len(diff_results),
                "matches": diff_matches,
                "accuracy": diff_matches / len(diff_results) * 100,
            }

    # Source distribution
    source_counts = {}
    for r in results:
        src = r.get("source", "unknown")
        if src not in source_counts:
            source_counts[src] = {"total": 0, "correct": 0}
        source_counts[src]["total"] += 1
        if r.get("match", False):
            source_counts[src]["correct"] += 1

    return {
        "model": model,
        "total": total,
        "execution_accuracy": matches / total * 100 if total else 0,
        "valid_sql_rate": valid / total * 100 if total else 0,
        "elapsed_seconds": elapsed,
        "total_tokens": total_tokens,
        "avg_tokens": total_tokens / total if total else 0,
        "avg_candidates": total_candidates / total if total else 0,
        "avg_refinements": total_refinements / total if total else 0,
        "by_difficulty": by_difficulty,
        "by_source": source_counts,
        "raw_results": results,
    }


def print_results(results: Dict) -> None:
    """Print detailed results."""
    # Main metrics
    console.print(Panel(
        f"[bold green]Execution Accuracy: {results['execution_accuracy']:.1f}%[/bold green]\n"
        f"Valid SQL Rate: {results['valid_sql_rate']:.1f}%\n"
        f"Total Examples: {results['total']}\n"
        f"Time: {results['elapsed_seconds']:.1f}s\n"
        f"Avg Tokens: {results['avg_tokens']:.0f}\n"
        f"Avg Candidates: {results['avg_candidates']:.1f}\n"
        f"Avg Refinements: {results['avg_refinements']:.2f}",
        title=f"Ultra System Results - {results['model']}"
    ))

    # Difficulty breakdown
    if results["by_difficulty"]:
        table = Table(title="Accuracy by Difficulty")
        table.add_column("Difficulty", style="cyan")
        table.add_column("Total", style="white")
        table.add_column("Correct", style="green")
        table.add_column("Accuracy", style="yellow")

        for diff in ["simple", "moderate", "challenging"]:
            if diff in results["by_difficulty"]:
                d = results["by_difficulty"][diff]
                table.add_row(
                    diff,
                    str(d["total"]),
                    str(d["matches"]),
                    f"{d['accuracy']:.1f}%"
                )

        console.print(table)

    # Source distribution
    if results.get("by_source"):
        table = Table(title="Accuracy by Generation Source")
        table.add_column("Source", style="cyan")
        table.add_column("Total", style="white")
        table.add_column("Correct", style="green")
        table.add_column("Accuracy", style="yellow")

        for src, data in results["by_source"].items():
            acc = data["correct"] / data["total"] * 100 if data["total"] else 0
            table.add_row(src, str(data["total"]), str(data["correct"]), f"{acc:.1f}%")

        console.print(table)

    # Sample failures
    failures = [r for r in results["raw_results"] if not r.get("match", False)][:5]
    if failures:
        console.print("\n[bold red]Sample Failures:[/bold red]")
        for f in failures:
            console.print(f"\n[cyan]Q:[/cyan] {f.get('question', 'N/A')[:100]}...")
            console.print(f"[yellow]Predicted:[/yellow] {f.get('predicted_sql', 'N/A')[:150]}...")
            console.print(f"[green]Ground Truth:[/green] {f.get('ground_truth_sql', 'N/A')[:150]}...")


def save_results(results: Dict, output_dir: Path, db_id: str) -> Path:
    """Save results to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = output_dir / f"ultra_system_{db_id}_{timestamp}.json"

    # Clean results
    clean_results = {k: v for k, v in results.items() if k != "raw_results"}
    clean_results["failures"] = [
        {k: v for k, v in r.items() if k not in ["predicted_sql", "ground_truth_sql"]}
        for r in results["raw_results"] if not r.get("match", False)
    ][:20]

    output = {
        "metadata": {
            "method": "ultra_text2sql",
            "db_id": db_id,
            "timestamp": timestamp,
            "model": results["model"],
        },
        "results": clean_results,
    }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    return filepath


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="financial")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.5)
    args = parser.parse_args()

    # Run benchmark
    results = run_ultra_benchmark(
        db_id=args.db,
        model=args.model,
        limit=args.limit,
        train_ratio=args.train_ratio,
    )

    # Print results
    print_results(results)

    # Save results
    output_path = save_results(results, Path("results"), args.db)
    console.print(f"\n[dim]Results saved to: {output_path}[/dim]")


if __name__ == "__main__":
    main()
