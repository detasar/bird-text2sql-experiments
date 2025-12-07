"""SQL execution and result comparison.

Executes SQL queries against SQLite databases and compares results.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Set, Tuple


@dataclass
class ExecutionResult:
    """Result of SQL execution."""

    success: bool
    results: List[Tuple[Any, ...]]
    columns: List[str]
    error: Optional[str] = None
    row_count: int = 0

    @classmethod
    def from_error(cls, error: str) -> "ExecutionResult":
        """Create error result."""
        return cls(
            success=False,
            results=[],
            columns=[],
            error=error,
            row_count=0,
        )

    def result_set(self) -> Set[Tuple[Any, ...]]:
        """Get results as set for comparison."""
        return set(self.results)


class SQLExecutor:
    """Execute SQL queries against SQLite databases."""

    def __init__(self, timeout: int = 30):
        """Initialize executor.

        Args:
            timeout: Query timeout in seconds.
        """
        self.timeout = timeout

    def execute(self, db_path: Path, sql: str) -> ExecutionResult:
        """Execute SQL query.

        Args:
            db_path: Path to SQLite database.
            sql: SQL query to execute.

        Returns:
            ExecutionResult object.
        """
        try:
            conn = sqlite3.connect(str(db_path), timeout=self.timeout)
            conn.text_factory = str

            cursor = conn.cursor()
            cursor.execute(sql)

            # Get column names
            columns = [desc[0] for desc in cursor.description] if cursor.description else []

            # Fetch all results
            results = cursor.fetchall()

            conn.close()

            return ExecutionResult(
                success=True,
                results=results,
                columns=columns,
                row_count=len(results),
            )

        except sqlite3.Error as e:
            return ExecutionResult.from_error(f"SQLite error: {e}")
        except Exception as e:
            return ExecutionResult.from_error(f"Execution error: {e}")

    def compare_results(
        self,
        predicted_result: ExecutionResult,
        ground_truth_result: ExecutionResult,
    ) -> Tuple[bool, str]:
        """Compare two execution results.

        Args:
            predicted_result: Result from predicted SQL.
            ground_truth_result: Result from ground truth SQL.

        Returns:
            Tuple of (match, reason).
        """
        # Both must succeed
        if not predicted_result.success:
            return False, f"Predicted SQL failed: {predicted_result.error}"

        if not ground_truth_result.success:
            return False, f"Ground truth SQL failed: {ground_truth_result.error}"

        # Compare result sets (order-independent)
        pred_set = predicted_result.result_set()
        gt_set = ground_truth_result.result_set()

        if pred_set == gt_set:
            return True, "Exact match"

        # Check if results match after type normalization
        def normalize_value(v: Any) -> Any:
            if v is None:
                return None
            if isinstance(v, (int, float)):
                return float(v)
            return str(v).strip().lower()

        def normalize_row(row: Tuple[Any, ...]) -> Tuple[Any, ...]:
            return tuple(normalize_value(v) for v in row)

        pred_normalized = {normalize_row(r) for r in predicted_result.results}
        gt_normalized = {normalize_row(r) for r in ground_truth_result.results}

        if pred_normalized == gt_normalized:
            return True, "Match after normalization"

        # Partial match info
        if len(pred_set) == len(gt_set):
            return False, f"Same row count ({len(pred_set)}) but different values"

        return False, f"Different results: {len(pred_set)} vs {len(gt_set)} rows"


@dataclass
class EvaluationResult:
    """Result of evaluating a single example."""

    question_id: int
    db_id: str
    question: str
    predicted_sql: str
    ground_truth_sql: str
    execution_match: bool
    predicted_success: bool
    ground_truth_success: bool
    match_reason: str
    predicted_error: Optional[str] = None
    ground_truth_error: Optional[str] = None


class BirdEvaluator:
    """Evaluate text-to-SQL predictions on BIRD benchmark."""

    def __init__(self, timeout: int = 30):
        """Initialize evaluator.

        Args:
            timeout: Query timeout in seconds.
        """
        self.executor = SQLExecutor(timeout=timeout)

    def evaluate_single(
        self,
        db_path: Path,
        question_id: int,
        db_id: str,
        question: str,
        predicted_sql: str,
        ground_truth_sql: str,
    ) -> EvaluationResult:
        """Evaluate a single prediction.

        Args:
            db_path: Path to database file.
            question_id: Question ID.
            db_id: Database ID.
            question: Natural language question.
            predicted_sql: Predicted SQL query.
            ground_truth_sql: Ground truth SQL query.

        Returns:
            EvaluationResult object.
        """
        # Execute both queries
        pred_result = self.executor.execute(db_path, predicted_sql)
        gt_result = self.executor.execute(db_path, ground_truth_sql)

        # Compare results
        match, reason = self.executor.compare_results(pred_result, gt_result)

        return EvaluationResult(
            question_id=question_id,
            db_id=db_id,
            question=question,
            predicted_sql=predicted_sql,
            ground_truth_sql=ground_truth_sql,
            execution_match=match,
            predicted_success=pred_result.success,
            ground_truth_success=gt_result.success,
            match_reason=reason,
            predicted_error=pred_result.error,
            ground_truth_error=gt_result.error,
        )


def calculate_metrics(results: List[EvaluationResult]) -> dict:
    """Calculate evaluation metrics.

    Args:
        results: List of evaluation results.

    Returns:
        Dictionary with metrics.
    """
    total = len(results)
    if total == 0:
        return {"total": 0, "execution_accuracy": 0.0}

    matches = sum(1 for r in results if r.execution_match)
    pred_success = sum(1 for r in results if r.predicted_success)
    gt_success = sum(1 for r in results if r.ground_truth_success)

    return {
        "total": total,
        "execution_accuracy": matches / total * 100,
        "execution_matches": matches,
        "predicted_valid_sql": pred_success,
        "predicted_valid_rate": pred_success / total * 100,
        "ground_truth_valid": gt_success,
    }


if __name__ == "__main__":
    from rich.console import Console
    from rich.table import Table

    from src.data_loader import BirdDataLoader
    from src.methods.baseline import BaselineMethod
    from src.utils.llm_client import get_llm_client

    console = Console()

    # Setup
    loader = BirdDataLoader()
    llm_client = get_llm_client("openai", model="gpt-4o-mini")
    method = BaselineMethod(llm_client)
    evaluator = BirdEvaluator()

    # Get financial examples
    examples = list(loader.iterate_examples(db_id="financial"))[:5]  # First 5
    db_path = loader.get_database_path("financial")

    console.print(f"\n[bold]End-to-End Test: Baseline Method on Financial DB[/bold]")
    console.print(f"Testing {len(examples)} examples...\n")

    results = []
    for i, example in enumerate(examples):
        console.print(f"[dim]Processing {i+1}/{len(examples)}: {example.question[:50]}...[/dim]")

        # Generate SQL
        baseline_result = method.generate(example, db_path)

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

        # Show result
        status = "[green]✓[/green]" if eval_result.execution_match else "[red]✗[/red]"
        console.print(f"  {status} {eval_result.match_reason}")

    # Calculate and show metrics
    metrics = calculate_metrics(results)

    console.print("\n")
    table = Table(title="Results Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")

    table.add_row("Total Examples", str(metrics["total"]))
    table.add_row("Execution Accuracy", f"{metrics['execution_accuracy']:.1f}%")
    table.add_row("Valid SQL Generated", f"{metrics['predicted_valid_rate']:.1f}%")

    console.print(table)
