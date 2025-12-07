#!/usr/bin/env python3
"""Full end-to-end demo of the Conformal Prediction Pipeline.

This script demonstrates:
1. Loading the trained conformal model
2. Processing questions through the conformal predictor
3. Two-shot clarification dialogue for uncertain questions
4. SQL generation with verified understanding

Philosophy: "It's never a problem to ask for clarity,
             but it IS a problem to NOT ask when needed."
"""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.conformal.calibrator import ConformalCalibrator
from src.conformal.classifier import ConformalClassifier
from src.conformal.pipeline_integration import (
    ConformalAgenticPipeline,
    ClarificationDialogue,
    load_conformal_pipeline,
)
from src.data_loader import BirdDataLoader
from src.methods.agentic_pipeline import create_agentic_pipeline
from src.utils.llm_client import OpenAIClient


def print_separator(title: str = ""):
    """Print a visual separator."""
    print("\n" + "=" * 70)
    if title:
        print(f" {title}")
        print("=" * 70)


def print_dialogue(dialogue: dict):
    """Pretty print a two-shot dialogue."""
    print("\n┌─────────────────────────────────────────────────────────────────────┐")
    print("│                    TWO-SHOT CLARIFICATION DIALOGUE                  │")
    print("├─────────────────────────────────────────────────────────────────────┤")
    print("│ SHOT 1: Clarification                                              │")
    print("├─────────────────────────────────────────────────────────────────────┤")
    print(f"│ Q: {dialogue['clarifying_question'][:65]}")
    print(f"│ A: {dialogue['user_response'][:65]}")
    print("├─────────────────────────────────────────────────────────────────────┤")
    print("│ SHOT 2: Verification                                               │")
    print("├─────────────────────────────────────────────────────────────────────┤")
    print(f"│ Summary: {dialogue['understanding_summary'][:60]}")
    print(f"│ Confirm: {dialogue['user_confirmation'][:60]}")
    print("├─────────────────────────────────────────────────────────────────────┤")
    print("│ REFINED QUESTION                                                   │")
    print("├─────────────────────────────────────────────────────────────────────┤")
    print(f"│ {dialogue['refined_question'][:67]}")
    print("└─────────────────────────────────────────────────────────────────────┘")


def run_demo():
    """Run the full conformal pipeline demo."""
    print_separator("CONFORMAL PREDICTION PIPELINE - FULL DEMO")
    print("\nPhilosophy: It's never a problem to ask for clarity,")
    print("            but it IS a problem to NOT ask when needed.\n")

    # Load components
    print("[1] Loading components...")

    # Load data
    loader = BirdDataLoader()
    train_examples = loader.load_train()
    db_path = loader.get_database_path("financial")

    print(f"    Train examples: {len(train_examples)}")
    print(f"    Database: financial")

    # Create LLM client
    llm = OpenAIClient(model="gpt-4o")
    print(f"    LLM: gpt-4o")

    # Create base pipeline
    print("\n[2] Creating base agentic pipeline...")
    base_pipeline = create_agentic_pipeline(
        llm_client=llm,
        db_path=db_path,
        db_id="financial",
        train_examples=train_examples,
    )
    print("    Base pipeline ready")

    # Load conformal wrapper
    print("\n[3] Loading conformal prediction wrapper...")
    conformal_pipeline = load_conformal_pipeline(
        base_pipeline,
        clarity_threshold=0.6,  # Ask if P(answerable) < 60%
    )
    print(f"    Model: {conformal_pipeline.classifier.best_model_name}")
    print(f"    Threshold: {conformal_pipeline.calibrator.threshold:.4f}")
    print(f"    Clarity threshold: {conformal_pipeline.clarity_threshold}")

    # Test questions - mix of clear and ambiguous
    test_questions = [
        {
            "question": "What is the total number of accounts in the database?",
            "evidence": "",
            "expected": "clear - should proceed directly",
        },
        {
            "question": "Show me the high-value transactions",
            "evidence": "",
            "expected": "ambiguous - undefined 'high-value'",
        },
        {
            "question": "List customers with good credit scores",
            "evidence": "",
            "expected": "ambiguous - undefined 'good'",
        },
        {
            "question": "What is the average loan amount for the financial database?",
            "evidence": "Loan amounts are stored in the amount column of the loan table",
            "expected": "clear - specific with evidence",
        },
        {
            "question": "Get the recent transactions",
            "evidence": "",
            "expected": "ambiguous - undefined 'recent'",
        },
    ]

    print_separator("PROCESSING QUESTIONS")

    results = []
    for i, test in enumerate(test_questions, 1):
        print(f"\n[Q{i}] {test['question'][:60]}...")
        print(f"     Expected: {test['expected']}")

        if test["evidence"]:
            print(f"     Evidence: {test['evidence'][:50]}...")

        # Process through conformal pipeline
        try:
            sql, metadata = conformal_pipeline.generate_sql(
                question=test["question"],
                evidence=test["evidence"],
                provide_clarification=True,
            )

            # Display results
            prob_answerable = metadata["probabilities"][1]
            prob_needs_clarif = metadata["probabilities"][0]

            print(f"\n     Conformal Prediction:")
            print(f"       P(answerable): {prob_answerable:.3f}")
            print(f"       P(needs clarif): {prob_needs_clarif:.3f}")
            print(f"       Is certain: {metadata['is_certain']}")

            if metadata["clarification_triggered"]:
                print(f"\n     ACTION: Clarification dialogue triggered")
                print_dialogue(metadata["dialogue"])
                print(f"\n     Final question: {metadata['final_question'][:60]}...")
            else:
                print(f"\n     ACTION: Proceeded directly (confident)")

            print(f"\n     Generated SQL:")
            print(f"       {sql[:80]}...")

            results.append({
                "question": test["question"],
                "expected": test["expected"],
                "prob_answerable": prob_answerable,
                "clarification_triggered": metadata["clarification_triggered"],
                "sql": sql,
                "success": True,
            })

        except Exception as e:
            print(f"\n     ERROR: {str(e)[:60]}...")
            results.append({
                "question": test["question"],
                "expected": test["expected"],
                "error": str(e),
                "success": False,
            })

    # Summary
    print_separator("SUMMARY")

    stats = conformal_pipeline.get_stats()
    print(f"\nPipeline Statistics:")
    print(f"  Total queries: {stats['total_queries']}")
    print(f"  Confident (direct): {stats['confident_answerable']}")
    print(f"  Needs clarification: {stats['needs_clarification']}")
    print(f"  Two-shot dialogues: {stats['two_shot_dialogues']}")

    if stats['total_queries'] > 0:
        print(f"\n  Clarification rate: {100*stats.get('clarification_rate', 0):.1f}%")
        print(f"  Confidence rate: {100*stats.get('confidence_rate', 0):.1f}%")

    # Results table
    print("\n\nResults by Question:")
    print("-" * 70)
    for i, r in enumerate(results, 1):
        status = "CLARIFIED" if r.get("clarification_triggered") else "DIRECT"
        prob = r.get("prob_answerable", 0)
        print(f"  Q{i}: [{status}] P(ans)={prob:.2f} - {r['question'][:45]}...")

    print("\n" + "=" * 70)
    print(" DEMO COMPLETE")
    print("=" * 70)

    # Save results
    output_path = Path("results/conformal_pipeline_demo.json")
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "stats": stats,
            "results": results,
        }, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    run_demo()
