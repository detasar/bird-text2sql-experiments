#!/usr/bin/env python3
"""Run benchmark evaluation on BIRD dataset.

Usage:
    python scripts/03_run_benchmark.py --method baseline --db financial --limit 10
    python scripts/03_run_benchmark.py --method baseline --db financial  # Full run
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

from src.data_loader import BirdDataLoader, BirdExample
from src.evaluation.executor import BirdEvaluator, EvaluationResult, calculate_metrics
from src.methods.baseline import BaselineMethod
from src.methods.rag_based import RAGMethod
from src.utils.llm_client import get_llm_client

console = Console()


def run_baseline_benchmark(
    examples: List[BirdExample],
    db_path: Path,
    model: str = "gpt-4o-mini",
    limit: Optional[int] = None,
) -> tuple[List[EvaluationResult], dict]:
    """Run baseline method benchmark.

    Args:
        examples: List of examples to evaluate.
        db_path: Path to database file.
        model: Model to use.
        limit: Optional limit on examples.

    Returns:
        Tuple of (results, metadata).
    """
    if limit:
        examples = examples[:limit]

    # Initialize
    llm_client = get_llm_client("openai", model=model)
    method = BaselineMethod(llm_client, include_sample_data=True)
    evaluator = BirdEvaluator()

    results = []
    total_tokens = 0
    start_time = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"[cyan]Running baseline ({model})...", total=len(examples))

        for example in examples:
            try:
                # Generate SQL
                baseline_result = method.generate(example, db_path)
                total_tokens += baseline_result.tokens_used

                # Evaluate
                eval_result = evaluator.evaluate_single(
                    db_path=db_path,
                    question_id=example.question_id,
                    db_id=example.db_id,
                    question=example.question,
                    predicted_sql=baseline_result.predicted_sql,
                    ground_truth_sql=example.sql,
                )
                results.append(eval_result)

            except Exception as e:
                console.print(f"[red]Error on {example.question_id}: {e}[/red]")
                # Create failed result
                results.append(EvaluationResult(
                    question_id=example.question_id,
                    db_id=example.db_id,
                    question=example.question,
                    predicted_sql="",
                    ground_truth_sql=example.sql,
                    execution_match=False,
                    predicted_success=False,
                    ground_truth_success=True,
                    match_reason=f"Generation error: {e}",
                ))

            progress.update(task, advance=1)

    elapsed = time.time() - start_time

    metadata = {
        "method": "baseline",
        "model": model,
        "total_examples": len(examples),
        "elapsed_seconds": elapsed,
        "total_tokens": total_tokens,
        "avg_tokens_per_example": total_tokens / len(examples) if examples else 0,
    }

    return results, metadata


def run_rag_benchmark(
    examples: List[BirdExample],
    db_path: Path,
    model: str = "gpt-4o-mini",
    limit: Optional[int] = None,
    top_k_tables: int = 5,
) -> tuple[List[EvaluationResult], dict]:
    """Run RAG method benchmark.

    Args:
        examples: List of examples to evaluate.
        db_path: Path to database file.
        model: Model to use.
        limit: Optional limit on examples.
        top_k_tables: Number of tables to retrieve.

    Returns:
        Tuple of (results, metadata).
    """
    if limit:
        examples = examples[:limit]

    # Initialize
    llm_client = get_llm_client("openai", model=model)
    method = RAGMethod(llm_client, top_k_tables=top_k_tables, include_sample_data=True)
    evaluator = BirdEvaluator()

    results = []
    total_tokens = 0
    start_time = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"[cyan]Running RAG ({model}, top_k={top_k_tables})...", total=len(examples))

        for example in examples:
            try:
                # Generate SQL
                rag_result = method.generate(example, db_path)
                total_tokens += rag_result.tokens_used

                # Evaluate
                eval_result = evaluator.evaluate_single(
                    db_path=db_path,
                    question_id=example.question_id,
                    db_id=example.db_id,
                    question=example.question,
                    predicted_sql=rag_result.predicted_sql,
                    ground_truth_sql=example.sql,
                )
                results.append(eval_result)

            except Exception as e:
                console.print(f"[red]Error on {example.question_id}: {e}[/red]")
                results.append(EvaluationResult(
                    question_id=example.question_id,
                    db_id=example.db_id,
                    question=example.question,
                    predicted_sql="",
                    ground_truth_sql=example.sql,
                    execution_match=False,
                    predicted_success=False,
                    ground_truth_success=True,
                    match_reason=f"Generation error: {e}",
                ))

            progress.update(task, advance=1)

    elapsed = time.time() - start_time

    metadata = {
        "method": "rag",
        "model": model,
        "top_k_tables": top_k_tables,
        "total_examples": len(examples),
        "elapsed_seconds": elapsed,
        "total_tokens": total_tokens,
        "avg_tokens_per_example": total_tokens / len(examples) if examples else 0,
    }

    return results, metadata


def save_results(
    results: List[EvaluationResult],
    metrics: dict,
    metadata: dict,
    output_dir: Path,
    db_id: str,
    method_name: str,
) -> Path:
    """Save benchmark results to JSON.

    Args:
        results: Evaluation results.
        metrics: Computed metrics.
        metadata: Run metadata.
        output_dir: Output directory.
        db_id: Database ID.
        method_name: Method name.

    Returns:
        Path to saved file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{method_name}_{db_id}_{timestamp}.json"
    filepath = output_dir / filename

    output = {
        "metadata": metadata,
        "metrics": metrics,
        "results": [
            {
                "question_id": r.question_id,
                "db_id": r.db_id,
                "question": r.question,
                "predicted_sql": r.predicted_sql,
                "ground_truth_sql": r.ground_truth_sql,
                "execution_match": r.execution_match,
                "predicted_success": r.predicted_success,
                "match_reason": r.match_reason,
                "predicted_error": r.predicted_error,
            }
            for r in results
        ],
    }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    return filepath


def print_results_table(results: List[EvaluationResult], metrics: dict, metadata: dict) -> None:
    """Print results summary table."""
    # Summary table
    table = Table(title=f"Benchmark Results: {metadata['method']} on {metadata.get('db_id', 'all')}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")

    table.add_row("Model", metadata["model"])
    table.add_row("Total Examples", str(metrics["total"]))
    table.add_row("Execution Accuracy", f"{metrics['execution_accuracy']:.1f}%")
    table.add_row("Valid SQL Rate", f"{metrics['predicted_valid_rate']:.1f}%")
    table.add_row("Elapsed Time", f"{metadata['elapsed_seconds']:.1f}s")
    table.add_row("Avg Tokens/Example", f"{metadata['avg_tokens_per_example']:.0f}")

    console.print(table)

    # Breakdown by difficulty if available
    difficulty_results = {}
    for r in results:
        # We don't have difficulty in EvaluationResult, so skip for now
        pass

    # Show some failures
    failures = [r for r in results if not r.execution_match][:3]
    if failures:
        console.print("\n[bold]Sample Failures:[/bold]")
        for f in failures:
            console.print(f"  [red]✗[/red] {f.question[:60]}...")
            console.print(f"    Reason: {f.match_reason}")


def main():
    parser = argparse.ArgumentParser(description="Run BIRD benchmark")
    parser.add_argument("--method", choices=["baseline", "rag", "ontology"], default="baseline")
    parser.add_argument("--db", type=str, default="financial", help="Database ID")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="Model to use")
    parser.add_argument("--limit", type=int, default=None, help="Limit examples")
    parser.add_argument("--output", type=str, default="results", help="Output directory")

    args = parser.parse_args()

    console.print(f"\n[bold]BIRD Benchmark Runner[/bold]")
    console.print(f"Method: {args.method} | DB: {args.db} | Model: {args.model}\n")

    # Load data
    loader = BirdDataLoader()
    examples = list(loader.iterate_examples(db_id=args.db))
    db_path = loader.get_database_path(args.db)

    console.print(f"Found {len(examples)} examples for {args.db}")

    if args.limit:
        console.print(f"Limiting to {args.limit} examples")

    # Run benchmark
    if args.method == "baseline":
        results, metadata = run_baseline_benchmark(
            examples, db_path, model=args.model, limit=args.limit
        )
    elif args.method == "rag":
        results, metadata = run_rag_benchmark(
            examples, db_path, model=args.model, limit=args.limit, top_k_tables=5
        )
    else:
        console.print(f"[red]Method {args.method} not implemented yet[/red]")
        return

    # Calculate metrics
    metrics = calculate_metrics(results)
    metadata["db_id"] = args.db

    # Print results
    print_results_table(results, metrics, metadata)

    # Save results
    output_path = save_results(
        results, metrics, metadata,
        Path(args.output), args.db, args.method
    )
    console.print(f"\n[dim]Results saved to: {output_path}[/dim]")


if __name__ == "__main__":
    main()
