#!/usr/bin/env python3
"""
Parallelized runner for 106 financial examples.

Features:
- Async execution with rate limiting
- Training data collection in JSONL format
- Progress tracking and resumability
"""

import asyncio
import json
import os
import sys
import time
import sqlite3
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
import logging

# Load environment variables from .env
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ[key] = value

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.orchestrator import create_orchestrator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# RATE LIMITING CONFIGURATION
# ============================================================================

@dataclass
class RateLimits:
    """Rate limit configuration."""
    gpt4o_tpm: int = 30_000        # Tokens per minute
    gpt4o_rpm: int = 500           # Requests per minute
    gpt4o_mini_tpm: int = 200_000  # Tokens per minute
    gpt4o_mini_rpm: int = 500      # Requests per minute

    # Estimated tokens per example
    gpt4o_tokens_per_example: int = 14_000
    gpt4o_mini_tokens_per_example: int = 8_000

    # Safe concurrent requests (conservative)
    max_concurrent: int = 3
    delay_between_examples: float = 25.0  # seconds (safe for 30K TPM with ~14K per example)


# ============================================================================
# TRAINING DATA STRUCTURES
# ============================================================================

@dataclass
class TrainingExample:
    """A single training example for fine-tuning."""
    question: str
    evidence: str
    db_id: str

    # Pipeline outputs
    generated_sql: str
    ground_truth_sql: str
    is_correct: bool

    # Clarification data (for fine-tuning clarification layer)
    ambiguity_analysis: Optional[Dict] = None
    human_guidance: Optional[Dict] = None
    verified_clarity: Optional[Dict] = None
    clarified_question: Optional[str] = None

    # Full state for debugging
    full_state: Optional[Dict] = None

    # Metadata
    execution_success: bool = False
    confidence: float = 0.0
    model_used: str = ""
    timestamp: str = ""


class TrainingDataCollector:
    """Collects and saves training data for fine-tuning."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        self.jsonl_dir = output_dir / "jsonl"
        self.jsonl_dir.mkdir(exist_ok=True)

        self.raw_dir = output_dir / "raw_states"
        self.raw_dir.mkdir(exist_ok=True)

        # Files
        self.main_jsonl = self.jsonl_dir / "training_data.jsonl"
        self.clarification_jsonl = self.jsonl_dir / "clarification_training.jsonl"
        self.sql_generation_jsonl = self.jsonl_dir / "sql_generation_training.jsonl"

    def save_example(self, example: TrainingExample, example_idx: int):
        """Save a single training example."""
        timestamp = datetime.now().isoformat()
        example.timestamp = timestamp

        # 1. Save raw state for debugging
        raw_path = self.raw_dir / f"example_{example_idx:03d}.json"
        with open(raw_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(example), f, indent=2, default=str)

        # 2. Append to main JSONL
        self._append_jsonl(self.main_jsonl, self._to_main_format(example))

        # 3. Create clarification training data (if clarification was used)
        if example.ambiguity_analysis and example.ambiguity_analysis.get("has_ambiguity"):
            self._append_jsonl(
                self.clarification_jsonl,
                self._to_clarification_format(example)
            )

        # 4. Create SQL generation training data (for correct examples only)
        if example.is_correct:
            self._append_jsonl(
                self.sql_generation_jsonl,
                self._to_sql_format(example)
            )

    def _append_jsonl(self, path: Path, data: Dict):
        """Append a line to JSONL file."""
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(data, default=str) + '\n')

    def _to_main_format(self, example: TrainingExample) -> Dict:
        """Convert to main training format."""
        return {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a text-to-SQL expert. Convert natural language questions to SQL queries."
                },
                {
                    "role": "user",
                    "content": f"Question: {example.question}\n\nEvidence: {example.evidence}" if example.evidence else f"Question: {example.question}"
                },
                {
                    "role": "assistant",
                    "content": example.ground_truth_sql  # Use ground truth for training
                }
            ],
            "metadata": {
                "db_id": example.db_id,
                "is_correct": example.is_correct,
                "generated_sql": example.generated_sql,
                "clarified_question": example.clarified_question
            }
        }

    def _to_clarification_format(self, example: TrainingExample) -> Dict:
        """Convert to clarification training format."""
        guidance = example.human_guidance or {}
        return {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful mentor clarifying ambiguous data questions. Never mention SQL, tables, or database concepts. Provide human-style guidance."
                },
                {
                    "role": "user",
                    "content": f"Original question: {example.question}\n\nAmbiguities detected: {json.dumps(example.ambiguity_analysis, default=str)}"
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "likely_intent": guidance.get("likely_intent", {}),
                        "clarified_question": guidance.get("clarified_question", example.question),
                        "semantic_clarifications": guidance.get("semantic_clarifications", {})
                    }, default=str)
                }
            ],
            "metadata": {
                "original_question": example.question,
                "final_sql_correct": example.is_correct
            }
        }

    def _to_sql_format(self, example: TrainingExample) -> Dict:
        """Convert to SQL generation training format (correct examples only)."""
        context = f"Question: {example.question}"
        if example.evidence:
            context += f"\nEvidence: {example.evidence}"
        if example.clarified_question and example.clarified_question != example.question:
            context += f"\nClarified interpretation: {example.clarified_question}"

        return {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert SQL generator for SQLite databases. Generate accurate SQL queries from the provided context."
                },
                {
                    "role": "user",
                    "content": context
                },
                {
                    "role": "assistant",
                    "content": example.ground_truth_sql
                }
            ],
            "metadata": {
                "db_id": example.db_id,
                "generated_sql": example.generated_sql,
                "confidence": example.confidence
            }
        }

    def save_summary(self, results: List[Dict]):
        """Save summary of all results."""
        summary_path = self.output_dir / "run_summary.json"

        total = len(results)
        correct = sum(1 for r in results if r.get("is_correct", False))

        summary = {
            "run_date": datetime.now().isoformat(),
            "total_examples": total,
            "correct": correct,
            "accuracy": correct / total if total > 0 else 0,
            "by_status": {
                "correct": correct,
                "incorrect": total - correct
            }
        }

        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)

        return summary


# ============================================================================
# PARALLEL RUNNER
# ============================================================================

class ParallelRunner:
    """Runs pipeline on multiple examples with rate limiting."""

    def __init__(
        self,
        orchestrator,
        db_path: str,
        rate_limits: RateLimits,
        training_collector: TrainingDataCollector
    ):
        self.orchestrator = orchestrator
        self.db_path = db_path
        self.rate_limits = rate_limits
        self.training_collector = training_collector
        self.semaphore = None  # Created lazily in run_all
        self.results = []

    async def process_example(
        self,
        example: Dict[str, Any],
        idx: int,
        total: int
    ) -> Dict[str, Any]:
        """Process a single example with rate limiting."""
        async with self.semaphore:
            logger.info(f"Processing example {idx + 1}/{total}")

            question = example.get("question", "")
            evidence = example.get("evidence", "")
            ground_truth = example.get("SQL", "")
            db_id = example.get("db_id", "financial")

            try:
                # Run pipeline (blocking call in thread pool)
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: self._run_single(question, db_id, evidence)
                )

                generated_sql = result.get("final_sql", "")
                success = result.get("success", False)

                # Compare results
                is_correct = False
                if success:
                    is_correct = self._compare_with_ground_truth(
                        generated_sql,
                        ground_truth,
                        result.get("result")
                    )

                # Extract state data for training
                full_state = result.get("_full_state", {})

                training_example = TrainingExample(
                    question=question,
                    evidence=evidence,
                    db_id=db_id,
                    generated_sql=generated_sql,
                    ground_truth_sql=ground_truth,
                    is_correct=is_correct,
                    ambiguity_analysis=full_state.get("ambiguity_analysis"),
                    human_guidance=full_state.get("human_guidance"),
                    verified_clarity=full_state.get("verified_clarity"),
                    clarified_question=full_state.get("clarified_question"),
                    full_state=full_state,
                    execution_success=success,
                    confidence=result.get("metadata", {}).get("confidence", 0),
                    model_used=result.get("metadata", {}).get("model_used", "")
                )

                # Save training data
                self.training_collector.save_example(training_example, idx)

                status = "✓" if is_correct else "✗"
                logger.info(f"  {status} Example {idx + 1}: {'CORRECT' if is_correct else 'INCORRECT'}")

                result_entry = {
                    "idx": idx,
                    "question": question,
                    "generated_sql": generated_sql,
                    "ground_truth_sql": ground_truth,
                    "is_correct": is_correct,
                    "success": success
                }

            except Exception as e:
                logger.error(f"  ✗ Example {idx + 1} FAILED: {e}")
                result_entry = {
                    "idx": idx,
                    "question": question,
                    "error": str(e),
                    "is_correct": False,
                    "success": False
                }

            # Rate limiting delay
            await asyncio.sleep(self.rate_limits.delay_between_examples)

            return result_entry

    def _run_single(self, question: str, db_id: str, evidence: str) -> Dict:
        """Run pipeline on single example and capture full state."""
        # We need to modify the orchestrator run to return full state
        initial_state = {
            "question": question,
            "db_id": db_id,
            "db_path": self.db_path,
            "evidence": evidence,
            "ontology_dir": self.orchestrator.ontology_dir,
            "refinement_iteration": 0,
            "needs_disambiguation": False,
            "needs_clarification": False,
            "has_calculation_hints": False,
            "needs_candidates": False,
            "execution_failed": False,
            "needs_refinement": False,
            "errors": []
        }

        try:
            final_state = self.orchestrator.compiled_graph.invoke(initial_state)

            return {
                "question": question,
                "final_sql": final_state.get("final_sql", ""),
                "result": final_state.get("final_result"),
                "metadata": final_state.get("metadata", {}),
                "success": final_state.get("metadata", {}).get("success", False),
                "_full_state": {
                    "ambiguity_analysis": final_state.get("ambiguity_analysis"),
                    "human_guidance": final_state.get("human_guidance"),
                    "verified_clarity": final_state.get("verified_clarity"),
                    "clarified_question": final_state.get("clarified_question"),
                    "question_type": final_state.get("question_type"),
                    "extracted_entities": final_state.get("extracted_entities"),
                }
            }
        except Exception as e:
            return {
                "question": question,
                "final_sql": "",
                "result": None,
                "metadata": {"error": str(e), "success": False},
                "success": False,
                "_full_state": {}
            }

    def _compare_with_ground_truth(
        self,
        generated_sql: str,
        ground_truth_sql: str,
        generated_result: Any
    ) -> bool:
        """Compare generated SQL result with ground truth."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(ground_truth_sql)
            gt_result = cursor.fetchall()
            conn.close()

            # Normalize generated result
            gen_result = generated_result
            if isinstance(gen_result, list) and gen_result:
                gen_result = [
                    tuple(r.values()) if isinstance(r, dict) else r
                    for r in gen_result
                ]

            return self._compare_results(gen_result, gt_result)

        except Exception as e:
            logger.warning(f"Comparison failed: {e}")
            return False

    def _compare_results(self, gen_result, gt_result) -> bool:
        """Compare two result sets."""
        if gen_result is None or gt_result is None:
            return False

        if len(gen_result) == 0 and len(gt_result) == 0:
            return True

        if len(gen_result) != len(gt_result):
            return False

        # Single value comparison
        if len(gen_result) == 1 and len(gt_result) == 1:
            gen_val = gen_result[0]
            gt_val = gt_result[0]

            if isinstance(gen_val, dict):
                gen_val = tuple(gen_val.values())
            if isinstance(gen_val, (list, tuple)) and len(gen_val) == 1:
                gen_val = gen_val[0]
            if isinstance(gt_val, (list, tuple)) and len(gt_val) == 1:
                gt_val = gt_val[0]

            try:
                if str(gen_val) == str(gt_val):
                    return True
                if float(gen_val) == float(gt_val):
                    return True
            except:
                pass

        # Set comparison for multi-row
        try:
            gen_set = set()
            gt_set = set()

            for r in gen_result:
                if isinstance(r, dict):
                    gen_set.add(tuple(sorted(r.values())))
                else:
                    gen_set.add(tuple(r) if isinstance(r, (list, tuple)) else (r,))

            for r in gt_result:
                gt_set.add(tuple(r) if isinstance(r, (list, tuple)) else (r,))

            return gen_set == gt_set
        except:
            return False

    async def run_all(self, examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run all examples with parallelization."""
        total = len(examples)
        logger.info(f"Starting parallel run of {total} examples")
        logger.info(f"Max concurrent: {self.rate_limits.max_concurrent}")
        logger.info(f"Delay between examples: {self.rate_limits.delay_between_examples}s")

        # Create semaphore inside the event loop
        self.semaphore = asyncio.Semaphore(self.rate_limits.max_concurrent)

        start_time = time.time()

        # Create tasks
        tasks = [
            self.process_example(example, idx, total)
            for idx, example in enumerate(examples)
        ]

        # Run with gather
        self.results = await asyncio.gather(*tasks)

        elapsed = time.time() - start_time
        logger.info(f"Completed {total} examples in {elapsed:.1f}s ({elapsed/60:.1f} minutes)")

        return self.results


# ============================================================================
# MAIN
# ============================================================================

def main():
    base_dir = Path(__file__).parent
    dev_data_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev.json"
    db_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev_databases/financial/financial.sqlite"

    # Load examples
    print("Loading examples...")
    with open(dev_data_path, 'r', encoding='utf-8') as f:
        all_examples = json.load(f)

    # Filter financial examples
    financial_examples = [ex for ex in all_examples if ex.get("db_id") == "financial"]

    # Take 106 examples
    test_examples = financial_examples[:106]

    print("=" * 80)
    print("RUNNING 106 FINANCIAL DATABASE EXAMPLES (PARALLEL)")
    print("=" * 80)
    print(f"Total financial examples available: {len(financial_examples)}")
    print(f"Testing: {len(test_examples)}")
    print()

    # Setup training data collection
    training_dir = base_dir / "data" / "training_data" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    training_collector = TrainingDataCollector(training_dir)
    print(f"Training data will be saved to: {training_dir}")

    # Create orchestrator
    print("Initializing orchestrator...")
    orchestrator = create_orchestrator(
        ontology_dir=str(base_dir / "data" / "ontologies"),
        vector_store_dir=str(base_dir / "data" / "vector_stores")
    )
    print("Orchestrator ready!")
    print()

    # Configure rate limits
    rate_limits = RateLimits(
        max_concurrent=3,
        delay_between_examples=25.0  # ~2.4 examples per minute, safe for 30K TPM
    )

    # Create runner
    runner = ParallelRunner(
        orchestrator=orchestrator,
        db_path=db_path,
        rate_limits=rate_limits,
        training_collector=training_collector
    )

    # Run asynchronously
    print("Starting parallel execution...")
    print(f"Estimated time: ~{len(test_examples) * rate_limits.delay_between_examples / 60:.1f} minutes")
    print()

    results = asyncio.run(runner.run_all(test_examples))

    # Calculate summary
    correct = sum(1 for r in results if r.get("is_correct", False))
    total = len(results)

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {correct/total*100:.1f}%")
    print("=" * 80)

    # Save summary
    summary = training_collector.save_summary(results)
    print(f"\nTraining data saved to: {training_dir}")
    print(f"  - jsonl/training_data.jsonl: All examples")
    print(f"  - jsonl/clarification_training.jsonl: Clarification examples")
    print(f"  - jsonl/sql_generation_training.jsonl: Correct SQL examples")
    print(f"  - raw_states/: Full pipeline states for each example")

    # Save detailed results
    results_path = base_dir / f"test_106_results.json"
    with open(results_path, 'w') as f:
        json.dump({
            "summary": summary,
            "results": results
        }, f, indent=2, default=str)
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
