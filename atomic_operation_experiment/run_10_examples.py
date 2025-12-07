#!/usr/bin/env python3
"""
Run 10 financial examples through the pipeline.
"""

import json
import os
import sys
from pathlib import Path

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


def main():
    # Paths
    base_dir = Path(__file__).parent
    dev_data_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev.json"
    db_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev_databases/financial/financial.sqlite"

    # Load examples
    with open(dev_data_path, 'r', encoding='utf-8') as f:
        all_examples = json.load(f)

    # Filter financial examples
    financial_examples = [ex for ex in all_examples if ex.get("db_id") == "financial"]

    # Take first 10
    test_examples = financial_examples[:10]

    print("=" * 80)
    print("TESTING 10 FINANCIAL DATABASE EXAMPLES")
    print("=" * 80)
    print(f"Total financial examples available: {len(financial_examples)}")
    print(f"Testing: {len(test_examples)}")
    print()

    # Create orchestrator
    print("Initializing orchestrator...")
    orchestrator = create_orchestrator(
        ontology_dir=str(base_dir / "data" / "ontologies"),
        vector_store_dir=str(base_dir / "data" / "vector_stores")
    )
    print("Orchestrator ready!")
    print()

    # Run examples
    results = []
    correct = 0

    for i, example in enumerate(test_examples, 1):
        question = example.get("question", "")
        evidence = example.get("evidence", "")
        ground_truth = example.get("SQL", "")

        print(f"\n{'='*80}")
        print(f"EXAMPLE {i}/10")
        print(f"{'='*80}")
        print(f"Q: {question}")
        if evidence:
            print(f"Evidence: {evidence}")
        print(f"Ground Truth SQL: {ground_truth}")
        print()

        try:
            result = orchestrator.run(
                question=question,
                db_id="financial",
                db_path=db_path,
                evidence=evidence
            )

            generated_sql = result.get("final_sql", "")
            success = result.get("success", False)

            print(f"Generated SQL: {generated_sql}")
            print(f"Execution Success: {success}")

            if result.get("result"):
                res = result["result"]
                if isinstance(res, list):
                    print(f"Result: {res[:3]}{'...' if len(res) > 3 else ''}")
                else:
                    print(f"Result: {res}")

            # Compare results
            if success:
                # Execute ground truth
                import sqlite3
                try:
                    conn = sqlite3.connect(db_path)
                    cursor = conn.cursor()
                    cursor.execute(ground_truth)
                    gt_result = cursor.fetchall()
                    conn.close()

                    # Compare
                    gen_result = result.get("result", [])
                    if isinstance(gen_result, list) and gen_result:
                        gen_result = [tuple(r.values()) if isinstance(r, dict) else r for r in gen_result]

                    is_correct = _compare_results(gen_result, gt_result)
                    if is_correct:
                        correct += 1
                        print("✓ CORRECT (results match)")
                    else:
                        print("✗ INCORRECT (results differ)")
                        print(f"  Generated result: {gen_result[:2] if gen_result else None}")
                        print(f"  Ground truth result: {gt_result[:2] if gt_result else None}")

                except Exception as e:
                    print(f"✗ Error comparing: {e}")
            else:
                print("✗ INCORRECT (execution failed)")

            results.append({
                "question": question,
                "generated_sql": generated_sql,
                "ground_truth_sql": ground_truth,
                "success": success,
                "correct": is_correct if success else False
            })

        except Exception as e:
            print(f"✗ FAILED: {e}")
            results.append({
                "question": question,
                "error": str(e),
                "success": False,
                "correct": False
            })

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total: {len(test_examples)}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {correct/len(test_examples)*100:.1f}%")
    print("=" * 80)

    # Save results
    output_path = base_dir / "test_10_results.json"
    with open(output_path, 'w') as f:
        json.dump({
            "summary": {
                "total": len(test_examples),
                "correct": correct,
                "accuracy": correct/len(test_examples)
            },
            "results": results
        }, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")


def _compare_results(gen_result, gt_result):
    """Compare generated and ground truth results."""
    if gen_result is None or gt_result is None:
        return False

    # Handle empty results
    if len(gen_result) == 0 and len(gt_result) == 0:
        return True

    if len(gen_result) != len(gt_result):
        return False

    # For single value results (COUNT, SUM, etc.)
    if len(gen_result) == 1 and len(gt_result) == 1:
        gen_val = gen_result[0]
        gt_val = gt_result[0]

        # Handle dict vs tuple
        if isinstance(gen_val, dict):
            gen_val = tuple(gen_val.values())
        if isinstance(gen_val, (list, tuple)) and len(gen_val) == 1:
            gen_val = gen_val[0]
        if isinstance(gt_val, (list, tuple)) and len(gt_val) == 1:
            gt_val = gt_val[0]

        # Compare values
        try:
            if str(gen_val) == str(gt_val):
                return True
            # Try numeric comparison
            if float(gen_val) == float(gt_val):
                return True
        except:
            pass

    # Try set comparison for multi-row results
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


if __name__ == "__main__":
    main()
