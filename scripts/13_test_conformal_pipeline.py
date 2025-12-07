#!/usr/bin/env python3
"""Test the conformal prediction pipeline on sample questions.

This script demonstrates the two-shot clarification dialogue in action.
"""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.conformal.calibrator import ConformalCalibrator
from src.conformal.classifier import ConformalClassifier


def test_conformal_predictions():
    """Test conformal predictions on sample questions."""
    print("=" * 60)
    print("Testing Conformal Prediction Pipeline")
    print("=" * 60)

    # Load model and calibrator
    model_dir = Path("data/conformal/model")
    calibrator_dir = Path("data/conformal/calibrator")

    print("\n[1] Loading trained model...")
    classifier = ConformalClassifier()
    classifier.load(model_dir)
    print(f"  Model: {classifier.best_model_name}")

    print("\n[2] Loading calibrator...")
    calibrator = ConformalCalibrator(classifier, alpha=0.1)
    calibrator.load(calibrator_dir)
    print(f"  Threshold: {calibrator.threshold:.4f}")

    # Test questions - mix of clear and ambiguous
    test_cases = [
        # Clear questions (should predict 1 - answerable)
        {
            "question": "What is the total balance of all accounts?",
            "evidence": "Balance is stored in account.balance column",
            "expected": "clear",
        },
        {
            "question": "How many customers are there in the database?",
            "evidence": "",
            "expected": "clear",
        },
        {
            "question": "List all transactions from account A1234 in January 2023",
            "evidence": "Transactions have date and account_id fields",
            "expected": "clear",
        },

        # Ambiguous questions (should predict 0 - needs clarification)
        {
            "question": "Show me the high-value transactions",
            "evidence": "",
            "expected": "ambiguous (undefined threshold)",
        },
        {
            "question": "What is the account balance?",
            "evidence": "",
            "expected": "ambiguous (which account?)",
        },
        {
            "question": "How many active users do we have?",
            "evidence": "",
            "expected": "ambiguous (what is 'active'?)",
        },
        {
            "question": "Get the recent orders",
            "evidence": "",
            "expected": "ambiguous (what is 'recent'?)",
        },
        {
            "question": "Show customers with good credit",
            "evidence": "",
            "expected": "ambiguous (undefined 'good')",
        },
        {
            "question": "What is the average transaction amount for VIP customers?",
            "evidence": "",
            "expected": "ambiguous (undefined 'VIP')",
        },
        {
            "question": "List the top performers",
            "evidence": "",
            "expected": "ambiguous (by what metric?)",
        },
    ]

    print("\n[3] Testing predictions...")
    print("-" * 60)

    correct = 0
    total = len(test_cases)

    for i, case in enumerate(test_cases, 1):
        prediction = calibrator.predict_single(
            question=case["question"],
            evidence=case["evidence"],
        )

        is_expected_clear = case["expected"] == "clear"
        predicted_clear = prediction.prediction == 1

        # For our philosophy: it's never a problem to ask, but it IS a problem to not ask
        # So we consider it correct if:
        # - Clear question predicted as clear (correct)
        # - Ambiguous question predicted as needs clarification (correct)
        # - Clear question predicted as needs clarification (acceptable - cautious)
        # - Ambiguous question predicted as clear (WRONG - dangerous)

        if is_expected_clear:
            is_correct = True  # Either prediction is fine for clear questions
        else:
            is_correct = not predicted_clear  # Ambiguous MUST be flagged

        if is_correct:
            correct += 1
            status = "✓"
        else:
            status = "✗"

        print(f"\n[{i}] {status} Q: {case['question'][:50]}...")
        print(f"    Expected: {case['expected']}")
        print(f"    Predicted: {'answerable' if predicted_clear else 'needs clarification'}")
        print(f"    P(answerable): {prediction.probabilities[1]:.3f}")
        print(f"    P(needs clarif): {prediction.probabilities[0]:.3f}")
        print(f"    Is certain: {prediction.is_certain}")

    print("\n" + "-" * 60)
    print(f"Results: {correct}/{total} correct ({100*correct/total:.1f}%)")
    print("\nNote: 'Correct' means ambiguous questions are flagged for clarification.")
    print("It's OK to flag clear questions (cautious), but NOT OK to miss ambiguous ones.")

    # Load test split and check predictions
    print("\n\n" + "=" * 60)
    print("Testing on Dataset Examples")
    print("=" * 60)

    from src.conformal.dataset_generator import ConformalDatasetGenerator

    generator = ConformalDatasetGenerator(
        Path("data/bird/train/train.json"),
        Path("data/conformal"),
    )
    splits = generator.load_splits()
    test_split = splits["test"]

    print(f"\nTest set: {len(test_split.examples)} examples")
    print(f"  Positive (answerable): {test_split.positive_count}")
    print(f"  Negative (needs clarification): {test_split.negative_count}")

    # Sample some examples from each class
    pos_examples = [ex for ex in test_split.examples if ex.label == 1][:3]
    neg_examples = [ex for ex in test_split.examples if ex.label == 0][:3]

    print("\n--- Positive Examples (should predict 'answerable') ---")
    for ex in pos_examples:
        pred = calibrator.predict_single(ex.question, ex.evidence)
        status = "✓" if pred.prediction == 1 else "✗"
        print(f"\n{status} Q: {ex.question[:60]}...")
        print(f"   P(answerable): {pred.probabilities[1]:.3f}")

    print("\n--- Negative Examples (should predict 'needs clarification') ---")
    for ex in neg_examples:
        pred = calibrator.predict_single(ex.question, ex.evidence)
        status = "✓" if pred.prediction == 0 else "✗"
        print(f"\n{status} Q: {ex.question[:60]}...")
        print(f"   Category: {ex.category}")
        print(f"   P(needs clarif): {pred.probabilities[0]:.3f}")

    print("\n[DONE]")


if __name__ == "__main__":
    test_conformal_predictions()
