#!/usr/bin/env python3
"""Test DAIL-SQL style method.

Evidence + Few-Shot + Self-Consistency approach.
Target: 80%+ accuracy.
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
from src.methods.dail_style import create_dail_method, DAILStyleMethod
from src.utils.llm_client import get_llm_client

console = Console()


def run_dail_benchmark(
    db_id: str = "financial",
    model: str = "gpt-4o-mini",
    limit: int = None,
    train_ratio: float = 0.5,
) -> Dict:
    """Run benchmark with DAIL-style method."""

    # Load data
    loader = BirdDataLoader()
    all_examples = list(loader.iterate_examples(db_id=db_id))
    db_path = loader.get_database_path(db_id)
    ontology_path = Path("data/ontologies/financial_ontology.json")

    # Split
    split_point = int(len(all_examples) * train_ratio)
    train_examples = all_examples[:split_point]
    test_examples = all_examples[split_point:]

    if limit:
        test_examples = test_examples[:limit]

    console.print(f"\n[bold]DAIL-Style Benchmark[/bold]")
    console.print(f"Database: {db_id}")
    console.print(f"Model: {model}")
    console.print(f"Train (for few-shot): {len(train_examples)}")
    console.print(f"Test: {len(test_examples)}")
    console.print("[dim]No data leakage: test NOT used in few-shot index[/dim]\n")

    # Create method
    console.print("[cyan]Building few-shot index with OpenAI embeddings...[/cyan]")
    llm_client = get_llm_client("openai", model=model)
    method = create_dail_method(
        db_path=db_path,
        db_id=db_id,
        llm_client=llm_client,
        train_examples=train_examples,
        ontology_path=ontology_path,
    )
    console.print(f"[green]Index built with {len(method.train_index)} examples[/green]\n")

    # Run evaluation
    evaluator = BirdEvaluator()
    results = []
    total_tokens = 0
    start_time = time.time()

    total = len(test_examples)
    for idx, example in enumerate(test_examples):
        # Print progress every example
        elapsed_so_far = time.time() - start_time
        eta = (elapsed_so_far / (idx + 1)) * (total - idx - 1) if idx > 0 else 0
        print(f"[{idx+1}/{total}] Processing Q{example.question_id} ({example.difficulty}) - Elapsed: {elapsed_so_far:.0f}s, ETA: {eta:.0f}s", flush=True)

        try:
            result = method.generate(example)
            total_tokens += result.tokens_used

            eval_result = evaluator.evaluate_single(
                db_path=db_path,
                question_id=example.question_id,
                db_id=example.db_id,
                question=example.question,
                predicted_sql=result.predicted_sql,
                ground_truth_sql=example.sql,
            )

            match = eval_result.execution_match
            status = "OK" if match else "FAIL"
            print(f"  -> {status} (source: {result.selected_source})", flush=True)

            results.append({
                "question_id": example.question_id,
                "question": example.question,
                "match": match,
                "valid": eval_result.predicted_success,
                "difficulty": example.difficulty,
                "predicted_sql": result.predicted_sql,
                "ground_truth_sql": example.sql,
                "tokens": result.tokens_used,
                "source": result.selected_source,
                "confidence": result.confidence,
            })

        except Exception as e:
            print(f"  -> ERROR: {e}", flush=True)
            results.append({
                "question_id": example.question_id,
                "question": example.question,
                "match": False,
                "valid": False,
                "difficulty": example.difficulty,
                "error": str(e),
            })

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

    by_source = {}
    for r in results:
        src = r.get("source", "unknown")
        if src not in by_source:
            by_source[src] = {"total": 0, "correct": 0}
        by_source[src]["total"] += 1
        if r.get("match", False):
            by_source[src]["correct"] += 1

    return {
        "model": model,
        "total": total,
        "execution_accuracy": matches / total * 100 if total else 0,
        "valid_sql_rate": valid / total * 100 if total else 0,
        "elapsed_seconds": elapsed,
        "total_tokens": total_tokens,
        "avg_tokens": total_tokens / total if total else 0,
        "by_difficulty": by_difficulty,
        "by_source": by_source,
        "raw_results": results,
    }


def print_results(results: Dict) -> None:
    """Print results."""
    console.print(Panel(
        f"[bold green]Execution Accuracy: {results['execution_accuracy']:.1f}%[/bold green]\n"
        f"Valid SQL Rate: {results['valid_sql_rate']:.1f}%\n"
        f"Total: {results['total']}\n"
        f"Time: {results['elapsed_seconds']:.1f}s\n"
        f"Avg Tokens: {results['avg_tokens']:.0f}",
        title=f"DAIL-Style Results - {results['model']}"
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
                table.add_row(diff, str(d["total"]), str(d["matches"]), f"{d['accuracy']:.1f}%")

        console.print(table)

    # Source breakdown
    if results.get("by_source"):
        table = Table(title="Accuracy by Source")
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
            console.print(f"\n[cyan]Q:[/cyan] {f.get('question', '')[:100]}...")
            console.print(f"[yellow]Pred:[/yellow] {f.get('predicted_sql', '')[:150]}...")
            console.print(f"[green]Gold:[/green] {f.get('ground_truth_sql', '')[:150]}...")


def save_results(results: Dict, output_dir: Path, db_id: str) -> Path:
    """Save results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = output_dir / f"dail_style_{db_id}_{timestamp}.json"

    clean_results = {k: v for k, v in results.items() if k != "raw_results"}

    with open(filepath, "w") as f:
        json.dump({"results": clean_results}, f, indent=2)

    return filepath


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="financial")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.5)
    args = parser.parse_args()

    results = run_dail_benchmark(
        db_id=args.db,
        model=args.model,
        limit=args.limit,
        train_ratio=args.train_ratio,
    )

    print_results(results)

    output_path = save_results(results, Path("results"), args.db)
    console.print(f"\n[dim]Results saved to: {output_path}[/dim]")


if __name__ == "__main__":
    main()
