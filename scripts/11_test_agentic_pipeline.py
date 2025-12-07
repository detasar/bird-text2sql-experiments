#!/usr/bin/env python3
"""Test Agentic Pipeline with PROPER train/test split.

DATA STRATEGY (NO LEAKAGE):
- TRAIN (9,428 examples, 69 databases) → Few-shot index
- DEV (1,534 examples, 11 databases) → Test only

Target: 80%+ accuracy on financial database.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from src.data_loader import BirdDataLoader, BirdExample
from src.evaluation.executor import BirdEvaluator
from src.methods.agentic_pipeline import create_agentic_pipeline, AgenticPipeline
from src.utils.llm_client import get_llm_client

console = Console()


def run_agentic_benchmark(
    db_id: str = "financial",
    model: str = "gpt-4o",
    limit: int = None,
    num_shots: int = 5,
) -> Dict:
    """Run benchmark with agentic pipeline using TRAIN for few-shot, DEV for test."""

    console.print("\n[bold cyan]=" * 60)
    console.print("[bold cyan]AGENTIC PIPELINE BENCHMARK")
    console.print("[bold cyan]=" * 60)

    # Load data
    loader = BirdDataLoader()

    # TRAIN data → Few-shot index (NO DATA LEAKAGE!)
    console.print("\n[yellow]Loading TRAIN data for few-shot index...[/yellow]")
    train_examples = loader.load_train()
    console.print(f"  [green]Loaded {len(train_examples)} TRAIN examples from {len(set(ex.db_id for ex in train_examples))} databases[/green]")

    # DEV data → Test only
    console.print("\n[yellow]Loading DEV data for testing...[/yellow]")
    dev_examples = list(loader.iterate_examples(split="dev", db_id=db_id))
    console.print(f"  [green]Loaded {len(dev_examples)} DEV examples for {db_id}[/green]")

    if limit:
        dev_examples = dev_examples[:limit]
        console.print(f"  [dim]Limited to {limit} examples for testing[/dim]")

    # Get database path (from DEV)
    db_path = loader.get_database_path(db_id, split="dev")

    # Select ontology based on database (if exists)
    ontology_path = Path(f"data/ontologies/{db_id}_ontology.json")
    if not ontology_path.exists():
        ontology_path = None
        console.print(f"  [yellow]No ontology found for {db_id}, using schema only[/yellow]")
    else:
        console.print(f"  [green]Using ontology: {ontology_path}[/green]")

    console.print(f"\n[bold]Configuration:[/bold]")
    console.print(f"  Database: {db_id}")
    console.print(f"  Model: {model}")
    console.print(f"  Train examples (few-shot): {len(train_examples)}")
    console.print(f"  Test examples (dev): {len(dev_examples)}")
    console.print(f"  Few-shot K: {num_shots}")
    console.print(f"  [bold green]NO DATA LEAKAGE: Train and Dev are completely separate![/bold green]")

    # Create agentic pipeline
    console.print("\n[cyan]Building agentic pipeline with TRAIN few-shot index...[/cyan]")
    console.print("  [dim]This may take a few minutes for embedding 9,428 examples...[/dim]")

    llm_client = get_llm_client("openai", model=model)
    pipeline = create_agentic_pipeline(
        db_path=db_path,
        db_id=db_id,
        llm_client=llm_client,
        train_examples=train_examples,
        ontology_path=ontology_path,
        num_shots=num_shots,
    )
    console.print(f"[green]Pipeline ready with {len(pipeline.few_shot_index)} few-shot examples[/green]\n")

    # Run evaluation
    evaluator = BirdEvaluator()
    results = []
    total_tokens = 0
    start_time = time.time()

    total = len(dev_examples)
    for idx, example in enumerate(dev_examples):
        elapsed_so_far = time.time() - start_time
        eta = (elapsed_so_far / (idx + 1)) * (total - idx - 1) if idx > 0 else 0
        print(f"[{idx+1}/{total}] Processing Q{example.question_id} ({example.difficulty}) - Elapsed: {elapsed_so_far:.0f}s, ETA: {eta:.0f}s", flush=True)

        try:
            result = pipeline.generate(example)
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
            print(f"  -> {status} (source: {result.selected_source}, confidence: {result.confidence:.2f})", flush=True)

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
                "refinement_attempts": result.refinement_attempts,
            })

        except Exception as e:
            print(f"  -> ERROR: {e}", flush=True)
            import traceback
            traceback.print_exc()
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
    total_count = len(results)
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
        "db_id": db_id,
        "total": total_count,
        "execution_accuracy": matches / total_count * 100 if total_count else 0,
        "valid_sql_rate": valid / total_count * 100 if total_count else 0,
        "elapsed_seconds": elapsed,
        "total_tokens": total_tokens,
        "avg_tokens": total_tokens / total_count if total_count else 0,
        "by_difficulty": by_difficulty,
        "by_source": by_source,
        "train_examples_used": len(train_examples),
        "num_shots": num_shots,
        "raw_results": results,
    }


def print_results(results: Dict) -> None:
    """Print results."""
    console.print(Panel(
        f"[bold green]Execution Accuracy: {results['execution_accuracy']:.1f}%[/bold green]\n"
        f"Valid SQL Rate: {results['valid_sql_rate']:.1f}%\n"
        f"Total: {results['total']}\n"
        f"Time: {results['elapsed_seconds']:.1f}s\n"
        f"Avg Tokens: {results['avg_tokens']:.0f}\n"
        f"Train Examples Used: {results['train_examples_used']}\n"
        f"Few-Shot K: {results['num_shots']}",
        title=f"Agentic Pipeline Results - {results['model']} on {results['db_id']}"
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
    filepath = output_dir / f"agentic_pipeline_{db_id}_{timestamp}.json"

    clean_results = {k: v for k, v in results.items() if k != "raw_results"}

    with open(filepath, "w") as f:
        json.dump({"results": clean_results}, f, indent=2)

    return filepath


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Test Agentic Pipeline with proper train/test split")
    parser.add_argument("--db", default="financial", help="Database ID to test")
    parser.add_argument("--model", default="gpt-4o", help="Model to use")
    parser.add_argument("--limit", type=int, default=None, help="Limit test examples")
    parser.add_argument("--num-shots", type=int, default=5, help="Number of few-shot examples")
    args = parser.parse_args()

    results = run_agentic_benchmark(
        db_id=args.db,
        model=args.model,
        limit=args.limit,
        num_shots=args.num_shots,
    )

    print_results(results)

    output_path = save_results(results, Path("results"), args.db)
    console.print(f"\n[dim]Results saved to: {output_path}[/dim]")


if __name__ == "__main__":
    main()
