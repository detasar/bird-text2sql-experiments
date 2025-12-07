#!/usr/bin/env python3
"""Full benchmark: 3 methods × 2 models × all examples.

Runs comprehensive evaluation and generates detailed report.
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

from src.data_loader import BirdDataLoader, BirdExample
from src.evaluation.executor import BirdEvaluator, EvaluationResult, calculate_metrics
from src.methods.baseline import BaselineMethod
from src.methods.rag_based import RAGMethod
from src.methods.ontology_grounded import OntologyGroundedMethod
from src.utils.llm_client import get_llm_client

console = Console()


def run_method(
    method_name: str,
    method,
    examples: List[BirdExample],
    db_path: Path,
    evaluator: BirdEvaluator,
    progress,
    task_id,
) -> Dict:
    """Run a single method on all examples."""
    results = []
    total_tokens = 0
    start_time = time.time()

    for example in examples:
        try:
            result = method.generate(example, db_path)
            total_tokens += result.tokens_used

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
                "match": eval_result.execution_match,
                "valid": eval_result.predicted_success,
                "difficulty": example.difficulty,
            })

        except Exception as e:
            results.append({
                "question_id": example.question_id,
                "match": False,
                "valid": False,
                "difficulty": example.difficulty,
                "error": str(e),
            })

        progress.update(task_id, advance=1)

    elapsed = time.time() - start_time

    # Calculate metrics
    total = len(results)
    matches = sum(1 for r in results if r["match"])
    valid = sum(1 for r in results if r["valid"])

    by_difficulty = {}
    for diff in ["simple", "moderate", "challenging"]:
        diff_results = [r for r in results if r["difficulty"] == diff]
        if diff_results:
            by_difficulty[diff] = {
                "total": len(diff_results),
                "matches": sum(1 for r in diff_results if r["match"]),
                "accuracy": sum(1 for r in diff_results if r["match"]) / len(diff_results) * 100,
            }

    return {
        "method": method_name,
        "total": total,
        "execution_accuracy": matches / total * 100 if total else 0,
        "valid_sql_rate": valid / total * 100 if total else 0,
        "elapsed_seconds": elapsed,
        "total_tokens": total_tokens,
        "avg_tokens": total_tokens / total if total else 0,
        "by_difficulty": by_difficulty,
        "raw_results": results,
    }


def run_full_benchmark(
    db_id: str = "financial",
    models: List[str] = ["gpt-4o-mini", "gpt-4o"],
    limit: int = None,
) -> Dict:
    """Run full benchmark with all methods and models."""
    # Load data
    loader = BirdDataLoader()
    examples = list(loader.iterate_examples(db_id=db_id))
    db_path = loader.get_database_path(db_id)

    if limit:
        examples = examples[:limit]

    total_tasks = len(examples) * 3 * len(models)  # 3 methods per model
    evaluator = BirdEvaluator()

    all_results = {}

    console.print(f"\n[bold]Full BIRD Benchmark[/bold]")
    console.print(f"Database: {db_id} ({len(examples)} examples)")
    console.print(f"Models: {', '.join(models)}")
    console.print(f"Methods: Baseline, RAG, Ontology")
    console.print(f"Total evaluations: {total_tasks}\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        for model in models:
            console.print(f"\n[cyan]Running with {model}...[/cyan]")

            # Initialize methods for this model
            llm_client = get_llm_client("openai", model=model)
            baseline = BaselineMethod(llm_client, include_sample_data=True)
            rag = RAGMethod(llm_client, top_k_tables=5)
            ontology = OntologyGroundedMethod(llm_client)

            all_results[model] = {}

            # Baseline
            task = progress.add_task(f"[yellow]{model} - Baseline", total=len(examples))
            all_results[model]["baseline"] = run_method(
                "baseline", baseline, examples, db_path, evaluator, progress, task
            )

            # RAG
            task = progress.add_task(f"[green]{model} - RAG", total=len(examples))
            all_results[model]["rag"] = run_method(
                "rag", rag, examples, db_path, evaluator, progress, task
            )

            # Ontology
            task = progress.add_task(f"[blue]{model} - Ontology", total=len(examples))
            all_results[model]["ontology"] = run_method(
                "ontology", ontology, examples, db_path, evaluator, progress, task
            )

    return all_results


def print_results(results: Dict) -> None:
    """Print comprehensive results tables."""
    # Main comparison table
    table = Table(title="BIRD Benchmark Results - Execution Accuracy (%)")
    table.add_column("Model", style="cyan")
    table.add_column("Baseline", style="yellow")
    table.add_column("RAG", style="green")
    table.add_column("Ontology", style="blue")
    table.add_column("Best", style="magenta")

    for model, model_results in results.items():
        baseline_acc = model_results["baseline"]["execution_accuracy"]
        rag_acc = model_results["rag"]["execution_accuracy"]
        onto_acc = model_results["ontology"]["execution_accuracy"]

        best = max(baseline_acc, rag_acc, onto_acc)
        best_method = "Baseline" if best == baseline_acc else ("RAG" if best == rag_acc else "Ontology")

        table.add_row(
            model,
            f"{baseline_acc:.1f}%",
            f"{rag_acc:.1f}%",
            f"{onto_acc:.1f}%",
            f"{best_method} ({best:.1f}%)"
        )

    console.print(table)

    # Token usage table
    token_table = Table(title="Token Usage (avg per example)")
    token_table.add_column("Model", style="cyan")
    token_table.add_column("Baseline", style="yellow")
    token_table.add_column("RAG", style="green")
    token_table.add_column("Ontology", style="blue")

    for model, model_results in results.items():
        token_table.add_row(
            model,
            f"{model_results['baseline']['avg_tokens']:.0f}",
            f"{model_results['rag']['avg_tokens']:.0f}",
            f"{model_results['ontology']['avg_tokens']:.0f}",
        )

    console.print(token_table)

    # Difficulty breakdown
    for model, model_results in results.items():
        diff_table = Table(title=f"Accuracy by Difficulty - {model}")
        diff_table.add_column("Difficulty", style="cyan")
        diff_table.add_column("Baseline", style="yellow")
        diff_table.add_column("RAG", style="green")
        diff_table.add_column("Ontology", style="blue")

        for diff in ["simple", "moderate", "challenging"]:
            b = model_results["baseline"]["by_difficulty"].get(diff, {})
            r = model_results["rag"]["by_difficulty"].get(diff, {})
            o = model_results["ontology"]["by_difficulty"].get(diff, {})

            if b:
                diff_table.add_row(
                    f"{diff} (n={b.get('total', 0)})",
                    f"{b.get('accuracy', 0):.1f}%",
                    f"{r.get('accuracy', 0):.1f}%",
                    f"{o.get('accuracy', 0):.1f}%",
                )

        console.print(diff_table)


def save_results(results: Dict, output_dir: Path, db_id: str) -> Path:
    """Save results to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = output_dir / f"full_benchmark_{db_id}_{timestamp}.json"

    # Remove raw results for cleaner output
    clean_results = {}
    for model, model_data in results.items():
        clean_results[model] = {}
        for method, method_data in model_data.items():
            clean_results[model][method] = {k: v for k, v in method_data.items() if k != "raw_results"}

    output = {
        "metadata": {
            "db_id": db_id,
            "timestamp": timestamp,
            "models": list(results.keys()),
            "methods": ["baseline", "rag", "ontology"],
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
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=["gpt-4o-mini", "gpt-4o"])
    args = parser.parse_args()

    # Run benchmark
    results = run_full_benchmark(
        db_id=args.db,
        models=args.models,
        limit=args.limit,
    )

    # Print results
    print_results(results)

    # Save results
    output_path = save_results(results, Path("results"), args.db)
    console.print(f"\n[dim]Results saved to: {output_path}[/dim]")


if __name__ == "__main__":
    main()
