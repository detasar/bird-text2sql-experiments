#!/usr/bin/env python3
"""Train and calibrate conformal prediction model.

This script:
1. Loads the generated dataset (train, calibration, test splits)
2. Trains multiple classifier models (LogReg, SVM, MLP)
3. Selects the best model based on F1 score
4. Calibrates using conformal prediction
5. Evaluates on test set
6. Saves the trained model and calibrator
"""

import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.conformal.calibrator import ConformalCalibrator
from src.conformal.classifier import ConformalClassifier
from src.conformal.dataset_generator import ConformalDatasetGenerator


def main():
    parser = argparse.ArgumentParser(description="Train conformal prediction model")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/conformal"),
        help="Directory containing dataset splits",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/conformal"),
        help="Directory to save model and calibrator",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.1,
        help="Desired error rate for conformal prediction (default: 0.1 = 90% coverage)",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training and only calibrate/evaluate",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Conformal Prediction Model Training")
    print("=" * 60)

    # Load datasets
    print("\n[1] Loading datasets...")
    generator = ConformalDatasetGenerator(
        Path("data/bird/train/train.json"),
        args.data_dir,
    )
    splits = generator.load_splits()

    if not splits:
        print("ERROR: No dataset found. Run dataset generation first.")
        return 1

    for name, split in splits.items():
        print(f"  {name}: {len(split.examples)} examples "
              f"({split.positive_count} pos, {split.negative_count} neg)")

    # Train classifier
    classifier = ConformalClassifier(cache_dir=args.data_dir / "embeddings")
    model_path = args.output_dir / "model"

    if not args.skip_training:
        print("\n[2] Training classifiers...")
        results = classifier.train(
            splits["train"],
            splits.get("calibration"),
        )

        print("\n[3] Training Results:")
        for name, metrics in results.items():
            print(f"  {name}:")
            print(f"    F1: {metrics.f1:.4f}")
            print(f"    Accuracy: {metrics.accuracy:.4f}")
            print(f"    Best params: {metrics.best_params}")

        # Save trained model
        classifier.save(model_path)
    else:
        print("\n[2] Loading existing model...")
        classifier.load(model_path)

    # Calibrate
    print("\n[4] Calibrating with conformal prediction...")
    calibrator = ConformalCalibrator(classifier, alpha=args.alpha)
    cal_stats = calibrator.calibrate(splits["calibration"])

    print("\nCalibration Statistics:")
    for key, value in cal_stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    # Evaluate on test
    print("\n[5] Evaluating on test set...")
    test_stats = calibrator.evaluate(splits["test"])

    print("\nTest Statistics:")
    for key, value in test_stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    # Check coverage guarantee
    if test_stats["coverage"] >= (1 - args.alpha):
        print(f"\n[OK] Coverage guarantee satisfied: {test_stats['coverage']:.4f} >= {1 - args.alpha:.4f}")
    else:
        print(f"\n[WARN] Coverage below target: {test_stats['coverage']:.4f} < {1 - args.alpha:.4f}")

    # Save calibrator
    calibrator.save(args.output_dir / "calibrator")

    # Save summary
    summary = {
        "alpha": args.alpha,
        "target_coverage": 1 - args.alpha,
        "calibration": cal_stats,
        "test": test_stats,
        "best_model": classifier.best_model_name,
    }
    with open(args.output_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[DONE] Model and calibrator saved to {args.output_dir}")

    # Print sample predictions
    print("\n" + "=" * 60)
    print("Sample Predictions")
    print("=" * 60)

    # Sample positive (should predict 1)
    pos_examples = [e for e in splits["test"].examples if e.label == 1][:3]
    print("\nPositive examples (should predict 'answerable'):")
    for ex in pos_examples:
        pred = calibrator.predict_single(ex.question, ex.evidence)
        print(f"  Q: {ex.question[:60]}...")
        print(f"  -> Prediction: {'answerable' if pred.prediction == 1 else 'needs clarification'}")
        print(f"     P(answerable): {pred.probabilities[1]:.3f}")
        print()

    # Sample negative (should predict 0)
    neg_examples = [e for e in splits["test"].examples if e.label == 0][:3]
    print("Negative examples (should predict 'needs clarification'):")
    for ex in neg_examples:
        pred = calibrator.predict_single(ex.question, ex.evidence)
        print(f"  Q: {ex.question[:60]}...")
        print(f"  Category: {ex.category}")
        print(f"  -> Prediction: {'answerable' if pred.prediction == 1 else 'needs clarification'}")
        print(f"     P(needs clarification): {pred.probabilities[0]:.3f}")
        print()

    return 0


if __name__ == "__main__":
    exit(main())
