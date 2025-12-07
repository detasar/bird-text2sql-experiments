"""
Test the clarification layer with the previously failed example.

Example 7 failed because of ambiguity:
"List out the account numbers of clients who are youngest and have highest average salary?"

The ambiguity: Does "youngest AND highest salary" mean:
- Intersection: clients who are BOTH youngest AND in highest salary areas
- Just youngest: the youngest client, grouped by salary
- Single person: THE one youngest person with highest salary
"""

import json
import logging
import os
import sqlite3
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

# Setup detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Add debug logging for clarification agents
logging.getLogger("AmbiguityDetector").setLevel(logging.DEBUG)
logging.getLogger("GuidanceProvider").setLevel(logging.DEBUG)

from src.orchestrator import create_orchestrator

# The failed example
FAILED_EXAMPLE = {
    "question": "List out the account numbers of clients who are youngest and have highest average salary?",
    "evidence": "A11 refers to average salary",
    "SQL": "SELECT T1.account_id  FROM account AS T1 INNER JOIN disp AS T2 ON T1.account_id = T2.account_id INNER JOIN client AS T3 ON T2.client_id = T3.client_id INNER JOIN district AS T4 on T4.district_id = T1.district_id WHERE T2.client_id = ( SELECT client_id FROM client ORDER BY birth_date DESC LIMIT 1) GROUP BY T4.A11, T1.account_id",
    "db_id": "financial"
}

# Paths - use the correct paths
BASE_DIR = Path(__file__).parent
DB_PATH = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev_databases/financial/financial.sqlite"
ONTOLOGY_DIR = BASE_DIR / "data" / "ontologies"
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_stores"


def execute_sql(db_path: str, sql: str) -> tuple:
    """Execute SQL and return success status and result."""
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(sql)
        results = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return True, results
    except Exception as e:
        return False, str(e)


def compare_results(result1, result2) -> bool:
    """Compare two SQL results."""
    if not result1 or not result2:
        return result1 == result2

    # Normalize for comparison
    def normalize(r):
        if isinstance(r, list):
            return sorted([str(dict(sorted(row.items()))) for row in r])
        return str(r)

    return normalize(result1) == normalize(result2)


def main():
    print("=" * 80)
    print("TESTING CLARIFICATION LAYER ON FAILED EXAMPLE")
    print("=" * 80)

    print(f"\nQuestion: {FAILED_EXAMPLE['question']}")
    print(f"Evidence: {FAILED_EXAMPLE['evidence']}")
    print(f"\nGround Truth SQL:\n{FAILED_EXAMPLE['SQL']}")

    # Initialize orchestrator
    print("\n" + "=" * 80)
    print("INITIALIZING ORCHESTRATOR WITH CLARIFICATION LAYER")
    print("=" * 80)

    orchestrator = create_orchestrator(
        ontology_dir=str(ONTOLOGY_DIR),
        vector_store_dir=str(VECTOR_STORE_DIR)
    )

    # Run pipeline
    print("\n" + "=" * 80)
    print("RUNNING PIPELINE")
    print("=" * 80)

    result = orchestrator.run(
        question=FAILED_EXAMPLE["question"],
        db_id=FAILED_EXAMPLE["db_id"],
        db_path=str(DB_PATH),
        evidence=FAILED_EXAMPLE["evidence"]
    )

    # Get the final state to inspect clarification
    # Note: We need to access internal state for debugging
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    generated_sql = result.get("final_sql", "")
    print(f"\nGenerated SQL:\n{generated_sql}")

    # Execute both
    print("\n" + "-" * 40)
    gt_success, gt_result = execute_sql(str(DB_PATH), FAILED_EXAMPLE["SQL"])
    gen_success, gen_result = execute_sql(str(DB_PATH), generated_sql)

    print(f"\nGround Truth Result: {gt_result}")
    print(f"Generated Result: {gen_result}")

    # Compare
    is_correct = compare_results(gt_result, gen_result) if gt_success and gen_success else False

    print("\n" + "=" * 80)
    if is_correct:
        print("RESULT: CORRECT - Clarification layer helped!")
    else:
        print("RESULT: INCORRECT - Still needs investigation")
        print(f"\nExpected: {gt_result}")
        print(f"Got: {gen_result}")
    print("=" * 80)

    # Save detailed results
    detailed_result = {
        "question": FAILED_EXAMPLE["question"],
        "evidence": FAILED_EXAMPLE["evidence"],
        "ground_truth_sql": FAILED_EXAMPLE["SQL"],
        "generated_sql": generated_sql,
        "ground_truth_result": gt_result if gt_success else f"Error: {gt_result}",
        "generated_result": gen_result if gen_success else f"Error: {gen_result}",
        "is_correct": is_correct,
        "metadata": result.get("metadata", {})
    }

    with open("clarification_test_result.json", "w") as f:
        json.dump(detailed_result, f, indent=2, default=str)

    print(f"\nDetailed results saved to: clarification_test_result.json")

    return is_correct


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
