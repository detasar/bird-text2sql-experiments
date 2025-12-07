#!/usr/bin/env python3
"""
Main entry point for the Text-to-SQL Pipeline

This script provides:
1. Knowledge base building (ontology, knowledge graph, RAG)
2. Single question execution
3. Batch evaluation on BIRD dataset
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config, DEFAULT_CONFIG
from src.orchestrator import create_orchestrator
from src.knowledge_builders.build_all import build_all_knowledge_bases


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def build_knowledge_bases(args):
    """Build all knowledge bases for a database."""
    logger.info("Building knowledge bases...")

    results = build_all_knowledge_bases(
        dev_data_path=args.dev_data,
        db_path=args.db_path,
        output_base=args.output_dir
    )

    logger.info("Knowledge bases built successfully!")
    print("\nBuild Results:")
    print(json.dumps(results, indent=2))


def run_single_question(args):
    """Run pipeline on a single question."""
    logger.info(f"Running single question: {args.question[:50]}...")

    # Create orchestrator
    orchestrator = create_orchestrator(
        ontology_dir=args.ontology_dir,
        vector_store_dir=args.vector_store_dir
    )

    # Run pipeline
    result = orchestrator.run(
        question=args.question,
        db_id=args.db_id,
        db_path=args.db_path,
        evidence=args.evidence or ""
    )

    # Print results
    print("\n" + "=" * 60)
    print("QUESTION:")
    print(f"  {result['question']}")
    print("\nGENERATED SQL:")
    print(f"  {result['final_sql']}")

    if result.get('result'):
        print("\nRESULT:")
        if isinstance(result['result'], list) and len(result['result']) > 0:
            for row in result['result'][:5]:
                print(f"  {row}")
            if len(result['result']) > 5:
                print(f"  ... ({len(result['result'])} total rows)")
        else:
            print(f"  {result['result']}")

    print("\nMETADATA:")
    metadata = result.get('metadata', {})
    print(f"  Success: {metadata.get('success', False)}")
    print(f"  Confidence: {metadata.get('confidence', 'N/A')}")
    print(f"  Model: {metadata.get('model_used', 'N/A')}")
    print(f"  Refinements: {metadata.get('refinement_iterations', 0)}")
    print("=" * 60)

    return result


def run_evaluation(args):
    """Run evaluation on BIRD dataset examples."""
    logger.info("Running evaluation...")

    # Load dev data
    with open(args.dev_data, 'r', encoding='utf-8') as f:
        all_examples = json.load(f)

    # Filter by database if specified
    if args.db_id:
        examples = [ex for ex in all_examples if ex.get("db_id") == args.db_id]
    else:
        examples = all_examples

    # Limit examples if specified
    if args.limit:
        examples = examples[:args.limit]

    logger.info(f"Evaluating {len(examples)} examples")

    # Create orchestrator
    orchestrator = create_orchestrator(
        ontology_dir=args.ontology_dir,
        vector_store_dir=args.vector_store_dir
    )

    # Run evaluation
    results = []
    correct = 0
    total = 0

    for i, example in enumerate(examples):
        logger.info(f"Processing {i+1}/{len(examples)}: {example['question'][:50]}...")

        try:
            result = orchestrator.run(
                question=example.get("question", ""),
                db_id=example.get("db_id", ""),
                db_path=args.db_path,
                evidence=example.get("evidence", "")
            )

            # Add ground truth
            result["ground_truth"] = example.get("SQL", "")
            result["question_id"] = example.get("question_id", i)

            # Simple accuracy check (execution match)
            if result.get("success") and result.get("final_sql"):
                # Compare results if we can execute ground truth
                ground_truth_result = _execute_sql(args.db_path, example.get("SQL", ""))
                if _results_match(result.get("result"), ground_truth_result):
                    result["correct"] = True
                    correct += 1
                else:
                    result["correct"] = False
            else:
                result["correct"] = False

            total += 1
            results.append(result)

        except Exception as e:
            logger.error(f"Failed on example {i}: {e}")
            results.append({
                "question": example.get("question", ""),
                "error": str(e),
                "correct": False
            })
            total += 1

    # Print summary
    accuracy = correct / total if total > 0 else 0
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total examples: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.2%}")
    print("=" * 60)

    # Save results
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump({
                "summary": {
                    "total": total,
                    "correct": correct,
                    "accuracy": accuracy
                },
                "results": results
            }, f, indent=2, default=str)
        logger.info(f"Results saved to {args.output}")

    return results


def _execute_sql(db_path: str, sql: str) -> Any:
    """Execute SQL and return result."""
    import sqlite3

    if not sql:
        return None

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(sql)
        result = cursor.fetchall()
        conn.close()
        return result
    except Exception:
        return None


def _results_match(result1: Any, result2: Any) -> bool:
    """Check if two SQL results match."""
    if result1 is None or result2 is None:
        return False

    # Convert to comparable format
    def normalize(r):
        if isinstance(r, list):
            if len(r) == 0:
                return []
            if isinstance(r[0], dict):
                return sorted([tuple(sorted(d.values())) for d in r])
            return sorted([tuple(row) if isinstance(row, (list, tuple)) else (row,) for row in r])
        return r

    try:
        return normalize(result1) == normalize(result2)
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Text-to-SQL Pipeline for BIRD Benchmark"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Build command
    build_parser = subparsers.add_parser("build", help="Build knowledge bases")
    build_parser.add_argument(
        "--dev-data",
        default="data/bird/dev/dev.json",
        help="Path to dev.json"
    )
    build_parser.add_argument(
        "--db-path",
        default="data/bird/dev/dev_databases/financial/financial.sqlite",
        help="Path to database"
    )
    build_parser.add_argument(
        "--output-dir",
        default="data",
        help="Output directory for knowledge bases"
    )

    # Run command
    run_parser = subparsers.add_parser("run", help="Run single question")
    run_parser.add_argument(
        "question",
        help="Natural language question"
    )
    run_parser.add_argument(
        "--db-id",
        default="financial",
        help="Database identifier"
    )
    run_parser.add_argument(
        "--db-path",
        default="data/bird/dev/dev_databases/financial/financial.sqlite",
        help="Path to database"
    )
    run_parser.add_argument(
        "--evidence",
        default="",
        help="Evidence/hints for the question"
    )
    run_parser.add_argument(
        "--ontology-dir",
        default="data/ontologies",
        help="Directory containing ontology files"
    )
    run_parser.add_argument(
        "--vector-store-dir",
        default="data/vector_stores",
        help="Directory containing vector stores"
    )

    # Eval command
    eval_parser = subparsers.add_parser("eval", help="Run evaluation")
    eval_parser.add_argument(
        "--dev-data",
        default="data/bird/dev/dev.json",
        help="Path to dev.json"
    )
    eval_parser.add_argument(
        "--db-id",
        default=None,
        help="Filter by database ID (optional)"
    )
    eval_parser.add_argument(
        "--db-path",
        default="data/bird/dev/dev_databases/financial/financial.sqlite",
        help="Path to database"
    )
    eval_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of examples"
    )
    eval_parser.add_argument(
        "--output",
        default="evaluation_results.json",
        help="Output file for results"
    )
    eval_parser.add_argument(
        "--ontology-dir",
        default="data/ontologies",
        help="Directory containing ontology files"
    )
    eval_parser.add_argument(
        "--vector-store-dir",
        default="data/vector_stores",
        help="Directory containing vector stores"
    )

    args = parser.parse_args()

    if args.command == "build":
        build_knowledge_bases(args)
    elif args.command == "run":
        run_single_question(args)
    elif args.command == "eval":
        run_evaluation(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
