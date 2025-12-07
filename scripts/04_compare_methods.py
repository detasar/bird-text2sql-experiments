#!/usr/bin/env python3
"""Compare different text-to-SQL methods on BIRD benchmark.

Usage:
    python scripts/04_compare_methods.py --db financial --limit 30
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
from src.methods.ontology_grounded import OntologyGroundedMethod
from src.utils.llm_client import get_llm_client

console = Console()


def run_comparison(
    examples: List[BirdExample],
    db_path: Path,
    model: str = "gpt-4o-mini",
    limit: Optional[int] = None,
    include_ontology: bool = True,
) -> dict:
    """Run all methods and compare.

    Args:
        examples: List of examples.
        db_path: Path to database.
        model: Model to use.
        limit: Optional limit.
        include_ontology: Whether to include ontology method.

    Returns:
        Comparison results.
    """
    if limit:
        examples = examples[:limit]

    # Initialize clients and methods
    llm_client = get_llm_client("openai", model=model)
    baseline_method = BaselineMethod(llm_client, include_sample_data=True)
    rag_method = RAGMethod(llm_client, top_k_tables=5, include_sample_data=True)
    ontology_method = OntologyGroundedMethod(llm_client) if include_ontology else None
    evaluator = BirdEvaluator()

    methods_count = 3 if include_ontology else 2
    results = {
        "baseline": {"predictions": [], "total_tokens": 0, "elapsed": 0},
        "rag": {"predictions": [], "total_tokens": 0, "elapsed": 0},
    }
    if include_ontology:
        results["ontology"] = {"predictions": [], "total_tokens": 0, "elapsed": 0}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"[cyan]Comparing {methods_count} methods...", total=len(examples) * methods_count)

        for example in examples:
            # Run baseline
            try:
                start = time.time()
                baseline_result = baseline_method.generate(example, db_path)
                results["baseline"]["elapsed"] += time.time() - start
                results["baseline"]["total_tokens"] += baseline_result.tokens_used

                eval_result = evaluator.evaluate_single(
                    db_path=db_path,
                    question_id=example.question_id,
                    db_id=example.db_id,
                    question=example.question,
                    predicted_sql=baseline_result.predicted_sql,
                    ground_truth_sql=example.sql,
                )
                results["baseline"]["predictions"].append({
                    "question_id": example.question_id,
                    "match": eval_result.execution_match,
                    "valid": eval_result.predicted_success,
                    "difficulty": example.difficulty,
                })
            except Exception as e:
                results["baseline"]["predictions"].append({
                    "question_id": example.question_id,
                    "match": False,
                    "valid": False,
                    "difficulty": example.difficulty,
                    "error": str(e),
                })

            progress.update(task, advance=1)

            # Run RAG
            try:
                start = time.time()
                rag_result = rag_method.generate(example, db_path)
                results["rag"]["elapsed"] += time.time() - start
                results["rag"]["total_tokens"] += rag_result.tokens_used

                eval_result = evaluator.evaluate_single(
                    db_path=db_path,
                    question_id=example.question_id,
                    db_id=example.db_id,
                    question=example.question,
                    predicted_sql=rag_result.predicted_sql,
                    ground_truth_sql=example.sql,
                )
                results["rag"]["predictions"].append({
                    "question_id": example.question_id,
                    "match": eval_result.execution_match,
                    "valid": eval_result.predicted_success,
                    "difficulty": example.difficulty,
                    "tables_retrieved": len(rag_result.retrieved_tables),
                })
            except Exception as e:
                results["rag"]["predictions"].append({
                    "question_id": example.question_id,
                    "match": False,
                    "valid": False,
                    "difficulty": example.difficulty,
                    "error": str(e),
                })

            progress.update(task, advance=1)

            # Run Ontology-grounded
            if include_ontology and ontology_method:
                try:
                    start = time.time()
                    onto_result = ontology_method.generate(example, db_path)
                    results["ontology"]["elapsed"] += time.time() - start
                    results["ontology"]["total_tokens"] += onto_result.tokens_used

                    eval_result = evaluator.evaluate_single(
                        db_path=db_path,
                        question_id=example.question_id,
                        db_id=example.db_id,
                        question=example.question,
                        predicted_sql=onto_result.predicted_sql,
                        ground_truth_sql=example.sql,
                    )
                    results["ontology"]["predictions"].append({
                        "question_id": example.question_id,
                        "match": eval_result.execution_match,
                        "valid": eval_result.predicted_success,
                        "difficulty": example.difficulty,
                        "entities_detected": len(onto_result.detected_entities),
                    })
                except Exception as e:
                    results["ontology"]["predictions"].append({
                        "question_id": example.question_id,
                        "match": False,
                        "valid": False,
                        "difficulty": example.difficulty,
                        "error": str(e),
                    })

                progress.update(task, advance=1)

    return results


def analyze_results(results: dict) -> dict:
    """Analyze comparison results.

    Args:
        results: Raw results from comparison.

    Returns:
        Analysis summary.
    """
    analysis = {}

    methods = list(results.keys())
    for method in methods:
        preds = results[method]["predictions"]
        total = len(preds)

        matches = sum(1 for p in preds if p["match"])
        valid = sum(1 for p in preds if p["valid"])

        # By difficulty
        by_difficulty = {}
        for diff in ["simple", "moderate", "challenging"]:
            diff_preds = [p for p in preds if p["difficulty"] == diff]
            if diff_preds:
                by_difficulty[diff] = {
                    "total": len(diff_preds),
                    "matches": sum(1 for p in diff_preds if p["match"]),
                    "accuracy": sum(1 for p in diff_preds if p["match"]) / len(diff_preds) * 100,
                }

        analysis[method] = {
            "total": total,
            "execution_accuracy": matches / total * 100 if total else 0,
            "valid_sql_rate": valid / total * 100 if total else 0,
            "elapsed_seconds": results[method]["elapsed"],
            "total_tokens": results[method]["total_tokens"],
            "avg_tokens": results[method]["total_tokens"] / total if total else 0,
            "by_difficulty": by_difficulty,
        }

    return analysis


def print_comparison(analysis: dict, model: str) -> None:
    """Print comparison table.

    Args:
        analysis: Analysis results.
        model: Model used.
    """
    methods = list(analysis.keys())
    has_ontology = "ontology" in methods

    # Main comparison table
    table = Table(title=f"Method Comparison ({model})")
    table.add_column("Metric", style="cyan")
    table.add_column("Baseline", style="yellow")
    table.add_column("RAG", style="green")
    if has_ontology:
        table.add_column("Ontology", style="blue")

    baseline = analysis["baseline"]
    rag = analysis["rag"]
    ontology = analysis.get("ontology", {})

    # Execution accuracy
    row = [
        "Execution Accuracy",
        f"{baseline['execution_accuracy']:.1f}%",
        f"{rag['execution_accuracy']:.1f}%",
    ]
    if has_ontology:
        row.append(f"{ontology['execution_accuracy']:.1f}%")
    table.add_row(*row)

    # Valid SQL rate
    row = [
        "Valid SQL Rate",
        f"{baseline['valid_sql_rate']:.1f}%",
        f"{rag['valid_sql_rate']:.1f}%",
    ]
    if has_ontology:
        row.append(f"{ontology['valid_sql_rate']:.1f}%")
    table.add_row(*row)

    # Tokens
    row = [
        "Avg Tokens/Example",
        f"{baseline['avg_tokens']:.0f}",
        f"{rag['avg_tokens']:.0f}",
    ]
    if has_ontology:
        row.append(f"{ontology['avg_tokens']:.0f}")
    table.add_row(*row)

    # Time
    row = [
        "Total Time (s)",
        f"{baseline['elapsed_seconds']:.1f}",
        f"{rag['elapsed_seconds']:.1f}",
    ]
    if has_ontology:
        row.append(f"{ontology['elapsed_seconds']:.1f}")
    table.add_row(*row)

    console.print(table)

    # Difficulty breakdown
    if baseline["by_difficulty"]:
        diff_table = Table(title="Accuracy by Difficulty")
        diff_table.add_column("Difficulty", style="cyan")
        diff_table.add_column("Baseline", style="yellow")
        diff_table.add_column("RAG", style="green")
        if has_ontology:
            diff_table.add_column("Ontology", style="blue")

        for diff_level in ["simple", "moderate", "challenging"]:
            if diff_level in baseline["by_difficulty"]:
                b = baseline["by_difficulty"][diff_level]
                r = rag["by_difficulty"].get(diff_level, {"accuracy": 0, "total": 0})
                row = [
                    f"{diff_level} (n={b['total']})",
                    f"{b['accuracy']:.1f}%",
                    f"{r['accuracy']:.1f}%",
                ]
                if has_ontology:
                    o = ontology["by_difficulty"].get(diff_level, {"accuracy": 0, "total": 0})
                    row.append(f"{o['accuracy']:.1f}%")
                diff_table.add_row(*row)

        console.print(diff_table)


def main():
    parser = argparse.ArgumentParser(description="Compare text-to-SQL methods")
    parser.add_argument("--db", type=str, default="financial", help="Database ID")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="Model to use")
    parser.add_argument("--limit", type=int, default=30, help="Limit examples")
    parser.add_argument("--output", type=str, default="results", help="Output directory")

    args = parser.parse_args()

    console.print(f"\n[bold]BIRD Method Comparison[/bold]")
    console.print(f"Database: {args.db} | Model: {args.model} | Limit: {args.limit}\n")

    # Load data
    loader = BirdDataLoader()
    examples = list(loader.iterate_examples(db_id=args.db))
    db_path = loader.get_database_path(args.db)

    console.print(f"Found {len(examples)} examples, using {min(args.limit, len(examples))}\n")

    # Run comparison
    results = run_comparison(examples, db_path, model=args.model, limit=args.limit)

    # Analyze
    analysis = analyze_results(results)

    # Print comparison
    print_comparison(analysis, args.model)

    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"comparison_{args.db}_{timestamp}.json"

    with open(output_path, "w") as f:
        json.dump({
            "metadata": {
                "db_id": args.db,
                "model": args.model,
                "limit": args.limit,
                "timestamp": timestamp,
            },
            "analysis": analysis,
            "raw_results": results,
        }, f, indent=2)

    console.print(f"\n[dim]Results saved to: {output_path}[/dim]")


if __name__ == "__main__":
    main()
