#!/usr/bin/env python3
"""Test advanced ontology method with detailed analysis.

Tests self-consistency, execution refinement, and dynamic evidence.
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
from src.methods.ontology_advanced import AdvancedOntologyMethod
from src.utils.llm_client import get_llm_client

console = Console()


def run_advanced_benchmark(
    db_id: str = "financial",
    model: str = "gpt-4o-mini",
    limit: int = None,
    num_candidates: int = 5,
    max_refinement: int = 3,
    use_dynamic_evidence: bool = True,
) -> Dict:
    """Run benchmark with advanced ontology method."""
    # Load data
    loader = BirdDataLoader()
    examples = list(loader.iterate_examples(db_id=db_id))
    db_path = loader.get_database_path(db_id)

    if limit:
        examples = examples[:limit]

    evaluator = BirdEvaluator()

    # Initialize method
    llm_client = get_llm_client("openai", model=model)
    method = AdvancedOntologyMethod(
        llm_client,
        num_candidates=num_candidates,
        max_refinement_rounds=max_refinement,
        use_dynamic_evidence=use_dynamic_evidence,
    )

    console.print(f"\n[bold]Advanced Ontology Benchmark[/bold]")
    console.print(f"Database: {db_id} ({len(examples)} examples)")
    console.print(f"Model: {model}")
    console.print(f"Candidates: {num_candidates}, Refinement rounds: {max_refinement}")
    console.print(f"Dynamic evidence: {use_dynamic_evidence}\n")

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
        task = progress.add_task("[cyan]Running...", total=len(examples))

        for example in examples:
            try:
                result = method.generate(example, db_path)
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
                })

            except Exception as e:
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
        title=f"Results - {results['model']}"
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

    # Show some failures for analysis
    failures = [r for r in results["raw_results"] if not r.get("match", False)][:5]
    if failures:
        console.print("\n[bold red]Sample Failures (for analysis):[/bold red]")
        for f in failures:
            console.print(f"\n[cyan]Q:[/cyan] {f.get('question', 'N/A')[:100]}...")
            console.print(f"[yellow]Predicted:[/yellow] {f.get('predicted_sql', 'N/A')[:150]}...")
            console.print(f"[green]Ground Truth:[/green] {f.get('ground_truth_sql', 'N/A')[:150]}...")


def save_results(results: Dict, output_dir: Path, db_id: str) -> Path:
    """Save results to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = output_dir / f"advanced_ontology_{db_id}_{timestamp}.json"

    # Clean results for saving
    clean_results = {k: v for k, v in results.items() if k != "raw_results"}
    clean_results["failures"] = [
        {k: v for k, v in r.items() if k not in ["predicted_sql", "ground_truth_sql"]}
        for r in results["raw_results"] if not r.get("match", False)
    ][:20]

    output = {
        "metadata": {
            "method": "advanced_ontology",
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
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--refinement", type=int, default=3)
    parser.add_argument("--no-dynamic-evidence", action="store_true")
    args = parser.parse_args()

    # Run benchmark
    results = run_advanced_benchmark(
        db_id=args.db,
        model=args.model,
        limit=args.limit,
        num_candidates=args.candidates,
        max_refinement=args.refinement,
        use_dynamic_evidence=not args.no_dynamic_evidence,
    )

    # Print results
    print_results(results)

    # Save results
    output_path = save_results(results, Path("results"), args.db)
    console.print(f"\n[dim]Results saved to: {output_path}[/dim]")


if __name__ == "__main__":
    main()
