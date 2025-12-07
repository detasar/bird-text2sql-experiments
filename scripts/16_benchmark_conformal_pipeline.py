#!/usr/bin/env python3
"""Benchmark the Conformal Prediction Pipeline on BIRD DEV set.

This script runs the full conformal pipeline with two-shot clarification
on the BIRD benchmark and compares results with the baseline.

Philosophy: "It's never a problem to ask for clarity,
             but it IS a problem to NOT ask when needed."
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from src.conformal.pipeline_integration import load_conformal_pipeline
from src.data_loader import BirdDataLoader, BirdExample
from src.methods.agentic_pipeline import create_agentic_pipeline
from src.utils.llm_client import OpenAIClient
from src.evaluation.executor import BirdEvaluator

console = Console()


def run_benchmark(
    db_id: str = "financial",
    model: str = "gpt-4o",
    limit: int = None,
    clarity_threshold: float = 0.6,
):
    """Run the conformal pipeline benchmark.

    Args:
        db_id: Database to test on
        model: LLM model to use
        limit: Limit number of examples (for testing)
        clarity_threshold: Threshold for asking clarification
    """
    console.print(Panel.fit(
        "[bold cyan]CONFORMAL PREDICTION PIPELINE BENCHMARK[/bold cyan]\n"
        f"Database: {db_id} | Model: {model} | Clarity threshold: {clarity_threshold}",
        border_style="cyan"
    ))

    # Load data
    console.print("\n[1] Loading data...")
    loader = BirdDataLoader()
    train_examples = loader.load_train()
    dev_examples = list(loader.iterate_examples(split="dev", db_id=db_id))

    if limit:
        dev_examples = dev_examples[:limit]

    db_path = loader.get_database_path(db_id, split="dev")

    console.print(f"    Train examples: {len(train_examples)}")
    console.print(f"    DEV examples for {db_id}: {len(dev_examples)}")

    # Create LLM client
    console.print("\n[2] Creating LLM client...")
    llm = OpenAIClient(model=model)

    # Create base pipeline
    console.print("\n[3] Creating base agentic pipeline...")
    base_pipeline = create_agentic_pipeline(
        llm_client=llm,
        db_path=db_path,
        db_id=db_id,
        train_examples=train_examples,
    )
    console.print("    Base pipeline ready")

    # Load conformal wrapper
    console.print("\n[4] Loading conformal prediction wrapper...")
    conformal_pipeline = load_conformal_pipeline(
        base_pipeline,
        clarity_threshold=clarity_threshold,
    )
    console.print(f"    Model: {conformal_pipeline.classifier.best_model_name}")
    console.print(f"    Threshold: {conformal_pipeline.calibrator.threshold:.4f}")
    console.print(f"    Clarity threshold: {clarity_threshold}")

    # Create evaluator
    evaluator = BirdEvaluator(timeout=30)

    # Run benchmark
    console.print("\n[5] Running benchmark...")

    results = []
    start_time = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            f"Processing {len(dev_examples)} examples...",
            total=len(dev_examples)
        )

        for i, example in enumerate(dev_examples):
            try:
                # Run conformal pipeline
                sql, metadata = conformal_pipeline.generate_sql(
                    question=example.question,
                    evidence=example.evidence,
                    provide_clarification=True,
                )

                # Evaluate
                eval_result = evaluator.evaluate_single(
                    db_path=db_path,
                    question_id=example.question_id,
                    db_id=example.db_id,
                    question=example.question,
                    predicted_sql=sql,
                    ground_truth_sql=example.sql,
                )
                is_correct = eval_result.execution_match

                result = {
                    "question_id": example.question_id,
                    "question": example.question,
                    "evidence": example.evidence,
                    "difficulty": example.difficulty,
                    "ground_truth_sql": example.sql,
                    "predicted_sql": sql,
                    "is_correct": is_correct,
                    "clarification_triggered": metadata["clarification_triggered"],
                    "prob_answerable": metadata["probabilities"][1],
                    "final_question": metadata["final_question"],
                }

                if metadata["clarification_triggered"]:
                    result["dialogue"] = metadata["dialogue"]

                results.append(result)

                status = "OK" if is_correct else "FAIL"
                clarified = "CLARIFIED" if metadata["clarification_triggered"] else "DIRECT"

                progress.update(
                    task,
                    advance=1,
                    description=f"Q{example.question_id} [{clarified}] {status}"
                )

            except Exception as e:
                console.print(f"[red]Error on Q{example.question_id}: {e}[/red]")
                results.append({
                    "question_id": example.question_id,
                    "question": example.question,
                    "is_correct": False,
                    "error": str(e),
                })
                progress.update(task, advance=1)

    elapsed = time.time() - start_time

    # Calculate statistics
    total = len(results)
    correct = sum(1 for r in results if r.get("is_correct", False))
    accuracy = 100 * correct / total if total > 0 else 0

    clarified = sum(1 for r in results if r.get("clarification_triggered", False))
    direct = total - clarified

    # Accuracy by clarification status
    clarified_results = [r for r in results if r.get("clarification_triggered", False)]
    direct_results = [r for r in results if not r.get("clarification_triggered", False)]

    clarified_correct = sum(1 for r in clarified_results if r.get("is_correct", False))
    direct_correct = sum(1 for r in direct_results if r.get("is_correct", False))

    clarified_acc = 100 * clarified_correct / len(clarified_results) if clarified_results else 0
    direct_acc = 100 * direct_correct / len(direct_results) if direct_results else 0

    # Accuracy by difficulty
    by_difficulty = {}
    for diff in ["simple", "moderate", "challenging"]:
        diff_results = [r for r in results if r.get("difficulty") == diff]
        diff_correct = sum(1 for r in diff_results if r.get("is_correct", False))
        if diff_results:
            by_difficulty[diff] = {
                "total": len(diff_results),
                "correct": diff_correct,
                "accuracy": 100 * diff_correct / len(diff_results),
            }

    # Pipeline stats
    pipeline_stats = conformal_pipeline.get_stats()

    # Display results
    console.print("\n" + "=" * 70)

    # Main results table
    table = Table(title=f"Conformal Pipeline Results - {model} on {db_id}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Execution Accuracy", f"{accuracy:.1f}%")
    table.add_row("Total Examples", str(total))
    table.add_row("Correct", str(correct))
    table.add_row("Time", f"{elapsed:.1f}s")
    table.add_row("", "")
    table.add_row("Clarified Questions", f"{clarified} ({100*clarified/total:.1f}%)")
    table.add_row("Direct Questions", f"{direct} ({100*direct/total:.1f}%)")
    table.add_row("", "")
    table.add_row("Clarified Accuracy", f"{clarified_acc:.1f}%")
    table.add_row("Direct Accuracy", f"{direct_acc:.1f}%")

    console.print(table)

    # Difficulty breakdown
    diff_table = Table(title="Accuracy by Difficulty")
    diff_table.add_column("Difficulty")
    diff_table.add_column("Total")
    diff_table.add_column("Correct")
    diff_table.add_column("Accuracy")

    for diff, stats in by_difficulty.items():
        diff_table.add_row(
            diff,
            str(stats["total"]),
            str(stats["correct"]),
            f"{stats['accuracy']:.1f}%"
        )

    console.print(diff_table)

    # Sample results
    console.print("\n[bold]Sample Clarified Questions (correct):[/bold]")
    clarified_correct_samples = [
        r for r in results
        if r.get("clarification_triggered") and r.get("is_correct")
    ][:3]

    for r in clarified_correct_samples:
        console.print(f"\n  Q{r['question_id']}: {r['question'][:60]}...")
        if r.get("dialogue"):
            console.print(f"    Clarifying Q: {r['dialogue']['clarifying_question'][:50]}...")
            console.print(f"    Refined: {r['final_question'][:50]}...")

    console.print("\n[bold]Sample Clarified Questions (failed):[/bold]")
    clarified_failed_samples = [
        r for r in results
        if r.get("clarification_triggered") and not r.get("is_correct")
    ][:3]

    for r in clarified_failed_samples:
        console.print(f"\n  Q{r['question_id']}: {r['question'][:60]}...")
        if r.get("dialogue"):
            console.print(f"    Clarifying Q: {r['dialogue']['clarifying_question'][:50]}...")
            console.print(f"    Refined: {r['final_question'][:50]}...")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(f"results/conformal_benchmark_{db_id}_{timestamp}.json")
    output_path.parent.mkdir(exist_ok=True)

    summary = {
        "config": {
            "db_id": db_id,
            "model": model,
            "clarity_threshold": clarity_threshold,
            "timestamp": timestamp,
        },
        "results": {
            "total": total,
            "correct": correct,
            "accuracy": accuracy,
            "elapsed_seconds": elapsed,
            "clarified": clarified,
            "direct": direct,
            "clarified_accuracy": clarified_acc,
            "direct_accuracy": direct_acc,
            "by_difficulty": by_difficulty,
        },
        "pipeline_stats": pipeline_stats,
        "examples": results,
    }

    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    console.print(f"\n[green]Results saved to: {output_path}[/green]")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Benchmark Conformal Pipeline")
    parser.add_argument("--db", default="financial", help="Database ID")
    parser.add_argument("--model", default="gpt-4o", help="LLM model")
    parser.add_argument("--limit", type=int, help="Limit examples")
    parser.add_argument("--clarity-threshold", type=float, default=0.6,
                        help="Clarity threshold (lower = more questions)")

    args = parser.parse_args()

    run_benchmark(
        db_id=args.db,
        model=args.model,
        limit=args.limit,
        clarity_threshold=args.clarity_threshold,
    )


if __name__ == "__main__":
    main()
