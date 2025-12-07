"""Conformal prediction calibrator.

Implements split conformal prediction for binary classification with
statistical coverage guarantees.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.conformal.classifier import ConformalClassifier
from src.conformal.dataset_generator import ConformalExample, DatasetSplit


@dataclass
class ConformalPrediction:
    """Result of conformal prediction."""

    prediction: int  # 0 = needs clarification, 1 = answerable
    prediction_set: List[int]  # Classes in the prediction set
    probabilities: Tuple[float, float]  # (P(class 0), P(class 1))
    non_conformity_scores: Tuple[float, float]  # Scores for each class
    is_certain: bool  # True if only one class in prediction set


class ConformalCalibrator:
    """Calibrate classifier using conformal prediction.

    Implements split conformal prediction to provide prediction sets
    with guaranteed coverage.
    """

    def __init__(
        self,
        classifier: ConformalClassifier,
        alpha: float = 0.1,
    ):
        """Initialize calibrator.

        Args:
            classifier: Trained classifier with predict_proba method
            alpha: Desired error rate (1 - alpha = coverage guarantee)
        """
        self.classifier = classifier
        self.alpha = alpha
        self.threshold: Optional[float] = None
        self.calibration_scores: Optional[np.ndarray] = None

    def calibrate(self, cal_split: DatasetSplit) -> dict:
        """Calibrate using calibration set.

        Args:
            cal_split: Calibration dataset

        Returns:
            Calibration statistics
        """
        print(f"\nCalibrating with {len(cal_split.examples)} examples (alpha={self.alpha})...")

        # Get probability predictions
        probs = self.classifier.predict_proba(cal_split.examples)
        y_cal = np.array([ex.label for ex in cal_split.examples])

        # Compute non-conformity scores: 1 - P(true class)
        # This is high when the model is uncertain about the true class
        scores = 1 - probs[np.arange(len(y_cal)), y_cal]
        self.calibration_scores = scores

        # Compute threshold at (1 - alpha) quantile
        # Using the adjusted quantile for finite-sample validity
        n = len(scores)
        q_level = np.ceil((n + 1) * (1 - self.alpha)) / n
        self.threshold = np.quantile(scores, min(q_level, 1.0))

        print(f"  Calibration threshold: {self.threshold:.4f}")
        print(f"  Score statistics: min={scores.min():.4f}, max={scores.max():.4f}, mean={scores.mean():.4f}")

        # Compute empirical coverage
        coverage = self._compute_coverage(probs, y_cal)
        print(f"  Empirical coverage on calibration set: {coverage:.4f}")

        return {
            "threshold": self.threshold,
            "alpha": self.alpha,
            "n_calibration": n,
            "score_mean": float(scores.mean()),
            "score_std": float(scores.std()),
            "empirical_coverage": coverage,
        }

    def _compute_coverage(self, probs: np.ndarray, y_true: np.ndarray) -> float:
        """Compute empirical coverage: fraction of true labels in prediction sets."""
        covered = 0
        for i in range(len(y_true)):
            pred_set = self._get_prediction_set(probs[i])
            if y_true[i] in pred_set:
                covered += 1
        return covered / len(y_true)

    def _get_prediction_set(self, probs: np.ndarray) -> List[int]:
        """Get prediction set for a single example.

        Args:
            probs: Probability vector [P(class 0), P(class 1)]

        Returns:
            List of classes in the prediction set
        """
        if self.threshold is None:
            raise ValueError("Calibrator not calibrated. Call calibrate() first.")

        prediction_set = []
        for c in range(2):
            score = 1 - probs[c]
            if score <= self.threshold:
                prediction_set.append(c)

        return prediction_set

    def predict(self, examples: List[ConformalExample]) -> List[ConformalPrediction]:
        """Make conformal predictions.

        Args:
            examples: Examples to predict

        Returns:
            List of ConformalPrediction results
        """
        if self.threshold is None:
            raise ValueError("Calibrator not calibrated. Call calibrate() first.")

        probs = self.classifier.predict_proba(examples)
        predictions = []

        for i, ex in enumerate(examples):
            pred_set = self._get_prediction_set(probs[i])

            # Determine final prediction based on prediction set
            if len(pred_set) == 0:
                # Empty set (rare) - default to class 0 (needs clarification)
                prediction = 0
            elif len(pred_set) == 1:
                # Confident prediction
                prediction = pred_set[0]
            else:
                # Both classes in set - uncertain, default to class 0
                # (conservative: ask for clarification when uncertain)
                prediction = 0

            predictions.append(ConformalPrediction(
                prediction=prediction,
                prediction_set=pred_set,
                probabilities=(probs[i, 0], probs[i, 1]),
                non_conformity_scores=(1 - probs[i, 0], 1 - probs[i, 1]),
                is_certain=len(pred_set) == 1,
            ))

        return predictions

    def predict_single(
        self,
        question: str,
        evidence: str = "",
        db_id: str = "",
    ) -> ConformalPrediction:
        """Make prediction for a single question.

        Args:
            question: Question text
            evidence: Optional evidence
            db_id: Database ID

        Returns:
            ConformalPrediction result
        """
        example = ConformalExample(
            question=question,
            original_question=question,
            db_id=db_id,
            evidence=evidence,
            sql="",
            label=-1,  # Unknown
        )
        return self.predict([example])[0]

    def evaluate(self, test_split: DatasetSplit) -> dict:
        """Evaluate conformal predictor on test set.

        Args:
            test_split: Test dataset

        Returns:
            Evaluation metrics including coverage and set sizes
        """
        print(f"\nEvaluating on {len(test_split.examples)} test examples...")

        predictions = self.predict(test_split.examples)
        y_true = [ex.label for ex in test_split.examples]

        # Compute metrics
        coverage = 0
        correct = 0
        set_sizes = []
        uncertain_count = 0

        for pred, true_label in zip(predictions, y_true):
            if true_label in pred.prediction_set:
                coverage += 1
            if pred.prediction == true_label:
                correct += 1
            set_sizes.append(len(pred.prediction_set))
            if not pred.is_certain:
                uncertain_count += 1

        n = len(predictions)
        coverage_rate = coverage / n
        accuracy = correct / n
        avg_set_size = np.mean(set_sizes)
        uncertainty_rate = uncertain_count / n

        print(f"  Coverage: {coverage_rate:.4f} (target: {1 - self.alpha:.4f})")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Average prediction set size: {avg_set_size:.4f}")
        print(f"  Uncertainty rate: {uncertainty_rate:.4f}")

        # Breakdown by class
        class_0_examples = [i for i, ex in enumerate(test_split.examples) if ex.label == 0]
        class_1_examples = [i for i, ex in enumerate(test_split.examples) if ex.label == 1]

        class_0_coverage = sum(1 for i in class_0_examples if y_true[i] in predictions[i].prediction_set) / len(class_0_examples) if class_0_examples else 0
        class_1_coverage = sum(1 for i in class_1_examples if y_true[i] in predictions[i].prediction_set) / len(class_1_examples) if class_1_examples else 0

        print(f"\n  Class 0 (needs clarification) coverage: {class_0_coverage:.4f}")
        print(f"  Class 1 (answerable) coverage: {class_1_coverage:.4f}")

        return {
            "coverage": coverage_rate,
            "target_coverage": 1 - self.alpha,
            "accuracy": accuracy,
            "avg_set_size": avg_set_size,
            "uncertainty_rate": uncertainty_rate,
            "class_0_coverage": class_0_coverage,
            "class_1_coverage": class_1_coverage,
            "n_test": n,
        }

    def save(self, path: Path) -> None:
        """Save calibrator state."""
        path.mkdir(parents=True, exist_ok=True)

        with open(path / "calibrator.pkl", "wb") as f:
            pickle.dump({
                "threshold": self.threshold,
                "alpha": self.alpha,
                "calibration_scores": self.calibration_scores,
            }, f)

        print(f"Saved calibrator to {path}")

    def load(self, path: Path) -> None:
        """Load calibrator state."""
        with open(path / "calibrator.pkl", "rb") as f:
            state = pickle.load(f)
            self.threshold = state["threshold"]
            self.alpha = state["alpha"]
            self.calibration_scores = state["calibration_scores"]

        print(f"Loaded calibrator from {path}")


class AdaptiveConformalCalibrator(ConformalCalibrator):
    """Adaptive conformal calibration with category-specific thresholds."""

    def calibrate_by_category(self, cal_split: DatasetSplit) -> dict:
        """Calibrate with separate thresholds per ambiguity category.

        Args:
            cal_split: Calibration dataset

        Returns:
            Per-category calibration statistics
        """
        # Group negative examples by category
        category_examples = {}
        positive_examples = []

        for ex in cal_split.examples:
            if ex.label == 0 and ex.category:
                if ex.category not in category_examples:
                    category_examples[ex.category] = []
                category_examples[ex.category].append(ex)
            elif ex.label == 1:
                positive_examples.append(ex)

        # Compute per-category thresholds
        self.category_thresholds = {}

        for category, examples in category_examples.items():
            probs = self.classifier.predict_proba(examples)
            # For class 0 examples, score is 1 - P(class 0)
            scores = 1 - probs[:, 0]

            n = len(scores)
            q_level = np.ceil((n + 1) * (1 - self.alpha)) / n
            threshold = np.quantile(scores, min(q_level, 1.0))

            self.category_thresholds[category] = threshold
            print(f"  {category}: threshold={threshold:.4f}, n={n}")

        # Also compute global threshold
        return self.calibrate(cal_split)


if __name__ == "__main__":
    from src.conformal.classifier import ConformalClassifier
    from src.conformal.dataset_generator import ConformalDatasetGenerator

    # Load datasets
    generator = ConformalDatasetGenerator(
        Path("data/bird/train/train.json"),
        Path("data/conformal"),
    )
    splits = generator.load_splits()

    if not splits:
        print("No dataset found. Generate it first using dataset_generator.py")
        exit(1)

    # Load trained classifier
    classifier = ConformalClassifier()
    model_path = Path("data/conformal/model")

    if model_path.exists():
        classifier.load(model_path)
    else:
        print("No trained model found. Train it first using classifier.py")
        exit(1)

    # Calibrate
    calibrator = ConformalCalibrator(classifier, alpha=0.1)
    cal_stats = calibrator.calibrate(splits["calibration"])

    print("\nCalibration Statistics:")
    for key, value in cal_stats.items():
        print(f"  {key}: {value}")

    # Evaluate on test
    if "test" in splits:
        test_stats = calibrator.evaluate(splits["test"])

        print("\nTest Statistics:")
        for key, value in test_stats.items():
            print(f"  {key}: {value}")

    # Save calibrator
    calibrator.save(Path("data/conformal/calibrator"))

    # Demo: predict on sample questions
    print("\n" + "=" * 60)
    print("Demo Predictions")
    print("=" * 60)

    demo_questions = [
        ("How many accounts have balance greater than 1000?", "balance > 1000"),
        ("What is the average transaction amount?", ""),  # Scope unclear
        ("List customers with high activity recently", ""),  # Multiple ambiguities
    ]

    for question, evidence in demo_questions:
        pred = calibrator.predict_single(question, evidence)
        print(f"\nQ: {question}")
        print(f"  Prediction: {'answerable' if pred.prediction == 1 else 'needs clarification'}")
        print(f"  Prediction set: {pred.prediction_set}")
        print(f"  Probabilities: P(needs_clarif)={pred.probabilities[0]:.3f}, P(answerable)={pred.probabilities[1]:.3f}")
        print(f"  Certain: {pred.is_certain}")
