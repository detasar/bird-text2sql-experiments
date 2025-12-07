#!/usr/bin/env python3
"""Error Analysis: Classify failures to prioritize fixes.

Error categories:
- SYNTAX_ERROR: SQL didn't execute
- VALUE_ERROR: Wrong filter value (case, spelling)
- JOIN_ERROR: Wrong/missing join
- COLUMN_ERROR: Wrong column selected
- AGG_ERROR: Wrong aggregation
- FILTER_ERROR: Missing/wrong WHERE condition
- BENCHMARK_ERROR: Gold SQL is wrong (both return diff but pred seems correct)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from src.data_loader import BirdDataLoader
from src.methods.baseline import BaselineMethod
from src.evaluation.executor import BirdEvaluator
from src.utils.llm_client import get_llm_client

console = Console()


@dataclass
class ErrorAnalysisResult:
    question_id: int
    question: str
    difficulty: str
    predicted_sql: str
    ground_truth_sql: str
    pred_success: bool
    pred_error: str
    pred_result: Any
    gold_success: bool
    gold_error: str
    gold_result: Any
    error_type: str
    error_details: str


def execute_sql(db_path: Path, sql: str) -> Tuple[bool, str, Any]:
    """Execute SQL and return (success, error, result)."""
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute(sql)
        results = cursor.fetchall()
        conn.close()
        return True, "", results
    except Exception as e:
        return False, str(e), None


def classify_error(
    question: str,
    pred_sql: str,
    gold_sql: str,
    pred_success: bool,
    pred_error: str,
    pred_result: Any,
    gold_success: bool,
    gold_result: Any,
) -> Tuple[str, str]:
    """Classify error type and details."""

    # Syntax error in prediction
    if not pred_success:
        if "no such column" in pred_error.lower():
            return "COLUMN_ERROR", f"Column not found: {pred_error}"
        elif "no such table" in pred_error.lower():
            return "TABLE_ERROR", f"Table not found: {pred_error}"
        else:
            return "SYNTAX_ERROR", pred_error

    # Prediction executed but returned empty
    if pred_result is not None and len(pred_result) == 0:
        # Check if gold also returns empty
        if gold_result is not None and len(gold_result) == 0:
            return "EMPTY_BOTH", "Both pred and gold return empty"
        else:
            return "FILTER_ERROR", "Pred returns empty but gold doesn't - likely wrong filter value"

    # Different results
    if pred_result != gold_result:
        pred_sql_lower = pred_sql.lower()
        gold_sql_lower = gold_sql.lower()

        # Check for aggregation differences
        pred_has_count = "count(" in pred_sql_lower
        gold_has_count = "count(" in gold_sql_lower
        pred_has_avg = "avg(" in pred_sql_lower
        gold_has_avg = "avg(" in gold_sql_lower
        pred_has_sum = "sum(" in pred_sql_lower
        gold_has_sum = "sum(" in gold_sql_lower

        if pred_has_count != gold_has_count or pred_has_avg != gold_has_avg or pred_has_sum != gold_has_sum:
            return "AGG_ERROR", "Different aggregation functions used"

        # Check for JOIN differences
        pred_joins = pred_sql_lower.count("join")
        gold_joins = gold_sql_lower.count("join")
        if abs(pred_joins - gold_joins) >= 1:
            return "JOIN_ERROR", f"Different number of JOINs: pred={pred_joins}, gold={gold_joins}"

        # Check for GROUP BY
        pred_has_group = "group by" in pred_sql_lower
        gold_has_group = "group by" in gold_sql_lower
        if pred_has_group != gold_has_group:
            return "AGG_ERROR", "GROUP BY mismatch"

        # Value comparison
        # Extract quoted values
        import re
        pred_values = set(re.findall(r"'([^']+)'", pred_sql))
        gold_values = set(re.findall(r"'([^']+)'", gold_sql))
        if pred_values != gold_values:
            diff = pred_values.symmetric_difference(gold_values)
            return "VALUE_ERROR", f"Different values: {diff}"

        # Column selection
        return "LOGIC_ERROR", "Different logic (columns, conditions, or order)"

    return "UNKNOWN", "Results differ for unknown reason"


def run_error_analysis(
    db_id: str = "financial",
    model: str = "gpt-4o-mini",
    limit: int = 30,
) -> List[ErrorAnalysisResult]:
    """Run baseline and analyze all errors."""

    # Load data
    loader = BirdDataLoader()
    examples = list(loader.iterate_examples(db_id=db_id))
    db_path = loader.get_database_path(db_id)

    if limit:
        examples = examples[:limit]

    console.print(f"\n[bold]Error Analysis[/bold]")
    console.print(f"Database: {db_id}")
    console.print(f"Examples: {len(examples)}")
    console.print(f"Model: {model}\n")

    # Initialize
    llm_client = get_llm_client("openai", model=model)
    method = BaselineMethod(llm_client, include_sample_data=True)

    results = []

    for i, example in enumerate(examples):
        console.print(f"[dim]Processing {i+1}/{len(examples)}...[/dim]", end="\r")

        # Generate prediction
        try:
            result = method.generate(example, db_path)
            pred_sql = result.predicted_sql
        except Exception as e:
            pred_sql = f"ERROR: {e}"

        gold_sql = example.sql

        # Execute both
        pred_success, pred_error, pred_result = execute_sql(db_path, pred_sql)
        gold_success, gold_error, gold_result = execute_sql(db_path, gold_sql)

        # Check if match
        is_match = pred_success and gold_success and pred_result == gold_result

        if not is_match:
            error_type, error_details = classify_error(
                example.question,
                pred_sql,
                gold_sql,
                pred_success,
                pred_error,
                pred_result,
                gold_success,
                gold_result,
            )

            results.append(ErrorAnalysisResult(
                question_id=example.question_id,
                question=example.question,
                difficulty=example.difficulty,
                predicted_sql=pred_sql,
                ground_truth_sql=gold_sql,
                pred_success=pred_success,
                pred_error=pred_error,
                pred_result=pred_result[:3] if pred_result else None,
                gold_success=gold_success,
                gold_error=gold_error,
                gold_result=gold_result[:3] if gold_result else None,
                error_type=error_type,
                error_details=error_details,
            ))

    console.print()
    return results


def print_analysis(results: List[ErrorAnalysisResult], total_examples: int) -> None:
    """Print error analysis summary."""

    # Count by error type
    error_counts = {}
    for r in results:
        error_counts[r.error_type] = error_counts.get(r.error_type, 0) + 1

    # Summary table
    table = Table(title="Error Type Distribution")
    table.add_column("Error Type", style="cyan")
    table.add_column("Count", style="yellow")
    table.add_column("% of Errors", style="green")
    table.add_column("% of Total", style="magenta")

    for error_type, count in sorted(error_counts.items(), key=lambda x: -x[1]):
        pct_errors = count / len(results) * 100 if results else 0
        pct_total = count / total_examples * 100
        table.add_row(
            error_type,
            str(count),
            f"{pct_errors:.1f}%",
            f"{pct_total:.1f}%"
        )

    console.print(table)

    # Overall stats
    correct = total_examples - len(results)
    console.print(Panel(
        f"[green]Correct: {correct}/{total_examples} ({correct/total_examples*100:.1f}%)[/green]\n"
        f"[red]Errors: {len(results)}/{total_examples} ({len(results)/total_examples*100:.1f}%)[/red]",
        title="Summary"
    ))

    # Sample errors by type
    console.print("\n[bold]Sample Errors by Type:[/bold]")

    shown_types = set()
    for r in results:
        if r.error_type not in shown_types:
            shown_types.add(r.error_type)
            console.print(f"\n[cyan]{r.error_type}:[/cyan]")
            console.print(f"  Q: {r.question[:100]}...")
            console.print(f"  [yellow]Pred:[/yellow] {r.predicted_sql[:150]}...")
            console.print(f"  [green]Gold:[/green] {r.ground_truth_sql[:150]}...")
            console.print(f"  [red]Details:[/red] {r.error_details}")
            if r.pred_result:
                console.print(f"  [dim]Pred result: {r.pred_result}[/dim]")
            if r.gold_result:
                console.print(f"  [dim]Gold result: {r.gold_result}[/dim]")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="financial")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    results = run_error_analysis(
        db_id=args.db,
        model=args.model,
        limit=args.limit,
    )

    print_analysis(results, args.limit)

    # Save detailed results
    output_path = Path("results") / f"error_analysis_{args.db}.json"
    output_path.parent.mkdir(exist_ok=True)

    with open(output_path, "w") as f:
        json.dump([
            {
                "question_id": r.question_id,
                "question": r.question,
                "difficulty": r.difficulty,
                "error_type": r.error_type,
                "error_details": r.error_details,
                "predicted_sql": r.predicted_sql,
                "ground_truth_sql": r.ground_truth_sql,
            }
            for r in results
        ], f, indent=2)

    console.print(f"\n[dim]Detailed results saved to: {output_path}[/dim]")


if __name__ == "__main__":
    main()
