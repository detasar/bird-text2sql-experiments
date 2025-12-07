#!/usr/bin/env python3
"""Analyze benchmark failures with conformal prediction.

This script validates whether the conformal predictor would have flagged
questions that led to failures in the benchmark.

Philosophy: "It's never a problem to ask for clarity, but it IS a problem
to not ask for clarity when needed."
"""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.conformal.calibrator import ConformalCalibrator
from src.conformal.classifier import ConformalClassifier
from src.data_loader import BirdDataLoader


def analyze_failures():
    """Analyze benchmark failures with conformal predictions."""
    print("=" * 70)
    print("CONFORMAL PREDICTION ANALYSIS ON BENCHMARK FAILURES")
    print("=" * 70)
    print("\nPhilosophy: It's never a problem to ask for clarity,")
    print("            but it IS a problem to NOT ask when needed.\n")

    # Load conformal model
    model_dir = Path("data/conformal/model")
    calibrator_dir = Path("data/conformal/calibrator")

    print("[1] Loading conformal model...")
    classifier = ConformalClassifier()
    classifier.load(model_dir)
    print(f"    Model: {classifier.best_model_name}")

    print("[2] Loading calibrator...")
    calibrator = ConformalCalibrator(classifier, alpha=0.1)
    calibrator.load(calibrator_dir)
    print(f"    Threshold: {calibrator.threshold:.4f}")

    # Load DEV examples for financial database
    print("\n[3] Loading DEV examples for 'financial' database...")
    loader = BirdDataLoader()
    all_dev = loader.load_dev()
    dev_examples = [ex for ex in all_dev if ex.db_id == "financial"]
    print(f"    Loaded {len(dev_examples)} examples")

    # Manual list of failed question IDs from the benchmark output
    # These are the questions that failed in the agentic pipeline
    failed_question_ids = [
        91, 94, 95, 101, 107, 108, 109, 110, 115, 124, 125, 128, 129, 130,
        133, 134, 135, 137, 141, 142, 144, 145, 150, 152, 159, 165, 166,
        168, 169, 171, 172, 173, 176, 179, 180, 182, 183, 185, 186, 193, 194
    ]

    # Run conformal predictions on all DEV examples
    print("\n[4] Running conformal predictions on all DEV examples...")

    results = []
    for ex in dev_examples:
        question_id = ex.question_id

        pred = calibrator.predict_single(
            question=ex.question,
            evidence=ex.evidence,
        )

        is_failed = question_id in failed_question_ids
        needs_clarification = pred.prediction == 0  # Model says needs clarification
        prob_needs_clarif = pred.probabilities[0]
        prob_answerable = pred.probabilities[1]

        results.append({
            "question_id": question_id,
            "question": ex.question,
            "evidence": ex.evidence,
            "difficulty": ex.difficulty,
            "is_failed": is_failed,
            "prediction": "needs_clarification" if needs_clarification else "answerable",
            "prob_needs_clarif": prob_needs_clarif,
            "prob_answerable": prob_answerable,
            "is_certain": pred.is_certain,
            "would_ask_for_clarity": needs_clarification or prob_answerable < 0.6,
        })

    # Analyze results
    print("\n" + "=" * 70)
    print("ANALYSIS RESULTS")
    print("=" * 70)

    # Key metrics
    total = len(results)
    total_failed = sum(1 for r in results if r["is_failed"])
    total_passed = total - total_failed

    # For failed questions: how many would have triggered clarification?
    failed_with_clarification = sum(
        1 for r in results
        if r["is_failed"] and r["would_ask_for_clarity"]
    )
    failed_without_clarification = total_failed - failed_with_clarification

    # For passed questions: how many would have triggered clarification?
    passed_with_clarification = sum(
        1 for r in results
        if not r["is_failed"] and r["would_ask_for_clarity"]
    )
    passed_without_clarification = total_passed - passed_with_clarification

    print(f"\nTotal examples: {total}")
    print(f"  Failed in benchmark: {total_failed} ({100*total_failed/total:.1f}%)")
    print(f"  Passed in benchmark: {total_passed} ({100*total_passed/total:.1f}%)")

    print(f"\n--- FAILED QUESTIONS ---")
    print(f"  Would ask for clarity: {failed_with_clarification}/{total_failed} ({100*failed_with_clarification/total_failed:.1f}%)")
    print(f"  Would NOT ask:         {failed_without_clarification}/{total_failed} ({100*failed_without_clarification/total_failed:.1f}%)")

    print(f"\n--- PASSED QUESTIONS ---")
    print(f"  Would ask for clarity: {passed_with_clarification}/{total_passed} ({100*passed_with_clarification/total_passed:.1f}%)")
    print(f"  Would NOT ask:         {passed_without_clarification}/{total_passed} ({100*passed_without_clarification/total_passed:.1f}%)")

    # Calculate precision/recall for "needs clarification"
    # True Positive: Failed AND would ask for clarity
    # False Positive: Passed AND would ask for clarity (unnecessary question)
    # False Negative: Failed AND would NOT ask (missed opportunity!)
    # True Negative: Passed AND would NOT ask

    tp = failed_with_clarification
    fp = passed_with_clarification
    fn = failed_without_clarification
    tn = passed_without_clarification

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n--- CONFORMAL PREDICTION QUALITY ---")
    print(f"  Precision (if we ask, is it actually ambiguous?): {precision:.3f}")
    print(f"  Recall (do we catch all ambiguous questions?):    {recall:.3f}")
    print(f"  F1 Score:                                          {f1:.3f}")
    print(f"\n  True Positives (correctly flagged failures):  {tp}")
    print(f"  False Positives (unnecessary questions):      {fp}")
    print(f"  False Negatives (missed failures - BAD!):     {fn}")
    print(f"  True Negatives (correctly confident):         {tn}")

    # Show the most dangerous cases: Failed but NOT flagged
    print("\n" + "=" * 70)
    print("CRITICAL: FAILED QUESTIONS THAT WERE NOT FLAGGED")
    print("(These are the dangerous cases - we should have asked)")
    print("=" * 70)

    missed_failures = [r for r in results if r["is_failed"] and not r["would_ask_for_clarity"]]
    for r in missed_failures[:10]:
        print(f"\n  Q{r['question_id']} [{r['difficulty']}]:")
        print(f"    {r['question'][:80]}...")
        print(f"    P(answerable): {r['prob_answerable']:.3f}")
        if r["evidence"]:
            print(f"    Evidence: {r['evidence'][:60]}...")

    # Show correctly flagged failures
    print("\n" + "=" * 70)
    print("SUCCESS: FAILED QUESTIONS CORRECTLY FLAGGED FOR CLARIFICATION")
    print("(Two-shot dialogue would have helped here)")
    print("=" * 70)

    caught_failures = [r for r in results if r["is_failed"] and r["would_ask_for_clarity"]]
    for r in caught_failures[:10]:
        print(f"\n  Q{r['question_id']} [{r['difficulty']}]:")
        print(f"    {r['question'][:80]}...")
        print(f"    P(needs clarif): {r['prob_needs_clarif']:.3f}")
        if r["evidence"]:
            print(f"    Evidence: {r['evidence'][:60]}...")

    # Analyze by difficulty
    print("\n" + "=" * 70)
    print("ANALYSIS BY DIFFICULTY")
    print("=" * 70)

    for diff in ["simple", "moderate", "challenging"]:
        diff_results = [r for r in results if r["difficulty"] == diff]
        if not diff_results:
            continue

        diff_failed = [r for r in diff_results if r["is_failed"]]
        diff_caught = [r for r in diff_failed if r["would_ask_for_clarity"]]

        if diff_failed:
            catch_rate = 100 * len(diff_caught) / len(diff_failed)
        else:
            catch_rate = 0

        print(f"\n  {diff.upper()}:")
        print(f"    Total: {len(diff_results)}")
        print(f"    Failed: {len(diff_failed)}")
        print(f"    Caught by conformal: {len(diff_caught)} ({catch_rate:.1f}%)")

    # Average probabilities for failed vs passed
    print("\n" + "=" * 70)
    print("PROBABILITY DISTRIBUTIONS")
    print("=" * 70)

    failed_probs = [r["prob_answerable"] for r in results if r["is_failed"]]
    passed_probs = [r["prob_answerable"] for r in results if not r["is_failed"]]

    avg_failed = sum(failed_probs) / len(failed_probs) if failed_probs else 0
    avg_passed = sum(passed_probs) / len(passed_probs) if passed_probs else 0

    print(f"\n  Average P(answerable) for FAILED questions: {avg_failed:.3f}")
    print(f"  Average P(answerable) for PASSED questions: {avg_passed:.3f}")
    print(f"  Difference: {avg_passed - avg_failed:.3f}")

    if avg_passed > avg_failed:
        print("\n  The model correctly assigns lower answerability to failed questions.")
    else:
        print("\n  WARNING: Model may need improvement in distinguishing failed cases.")

    # Save detailed results (convert numpy types to Python types)
    import numpy as np
    output_path = Path("data/conformal/failure_analysis.json")

    def make_serializable(obj):
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [make_serializable(v) for v in obj]
        return obj

    serializable_results = [make_serializable(r) for r in results]

    with open(output_path, "w") as f:
        json.dump({
            "summary": {
                "total": total,
                "failed": total_failed,
                "passed": total_passed,
                "failed_with_clarification": failed_with_clarification,
                "failed_without_clarification": failed_without_clarification,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "avg_prob_failed": float(avg_failed),
                "avg_prob_passed": float(avg_passed),
            },
            "results": serializable_results,
        }, f, indent=2)

    print(f"\n\nDetailed results saved to: {output_path}")
    print("\n[DONE]")


if __name__ == "__main__":
    analyze_failures()
