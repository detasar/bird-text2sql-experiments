#!/usr/bin/env python3
"""Fast training with minimal hyperparameters: LogReg, RandomForest, XGBoost only."""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

# Try XGBoost
HAS_XGBOOST = False
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception as e:
    print(f"XGBoost not available: {e}")

from src.conformal.calibrator import ConformalCalibrator
from src.conformal.classifier import ConformalClassifier, EmbeddingExtractor, ClassifierMetrics
from src.conformal.dataset_generator import ConformalDatasetGenerator


def main():
    print("=" * 60)
    print("FAST Conformal Prediction Training")
    print("=" * 60)

    data_dir = Path("data/conformal")

    # Load datasets
    print("\n[1] Loading datasets...")
    generator = ConformalDatasetGenerator(
        Path("data/bird/train/train.json"),
        data_dir,
    )
    splits = generator.load_splits()

    for name, split in splits.items():
        print(f"  {name}: {len(split.examples)} examples")

    # Load embeddings
    print("\n[2] Loading embeddings...")
    X_train = np.load(data_dir / "embeddings/train_embeddings.npy")
    X_val = np.load(data_dir / "embeddings/val_embeddings.npy")

    y_train = np.array([ex.label for ex in splits["train"].examples])
    y_val = np.array([ex.label for ex in splits["calibration"].examples])

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    print(f"  Train shape: {X_train_scaled.shape}")
    print(f"  Val shape: {X_val_scaled.shape}")

    results = {}
    best_model = None
    best_f1 = 0
    best_name = None

    # 1. Logistic Regression (fast, single config)
    print("\n[3a] Training Logistic Regression...")
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_val_scaled)
    f1 = f1_score(y_val, y_pred)
    acc = accuracy_score(y_val, y_pred)
    results["logistic_regression"] = {"f1": f1, "accuracy": acc}
    print(f"  F1: {f1:.4f}, Accuracy: {acc:.4f}")
    if f1 > best_f1:
        best_f1 = f1
        best_model = lr
        best_name = "logistic_regression"

    # 2. Random Forest (fast, single config)
    print("\n[3b] Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    y_pred = rf.predict(X_val_scaled)
    f1 = f1_score(y_val, y_pred)
    acc = accuracy_score(y_val, y_pred)
    results["random_forest"] = {"f1": f1, "accuracy": acc}
    print(f"  F1: {f1:.4f}, Accuracy: {acc:.4f}")
    if f1 > best_f1:
        best_f1 = f1
        best_model = rf
        best_name = "random_forest"

    # 3. XGBoost (if available)
    if HAS_XGBOOST:
        print("\n[3c] Training XGBoost...")
        xgb = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss',
            n_jobs=-1,
        )
        xgb.fit(X_train_scaled, y_train)
        y_pred = xgb.predict(X_val_scaled)
        f1 = f1_score(y_val, y_pred)
        acc = accuracy_score(y_val, y_pred)
        results["xgboost"] = {"f1": f1, "accuracy": acc}
        print(f"  F1: {f1:.4f}, Accuracy: {acc:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_model = xgb
            best_name = "xgboost"
    else:
        print("\n[3c] XGBoost not available, skipping...")

    print(f"\nBest model: {best_name} (F1: {best_f1:.4f})")

    # Create classifier wrapper
    print("\n[4] Creating classifier wrapper...")
    classifier = ConformalClassifier(cache_dir=data_dir / "embeddings")
    classifier.best_model = best_model
    classifier.best_model_name = best_name
    classifier.best_metrics = ClassifierMetrics(
        accuracy=results[best_name]["accuracy"],
        precision=0.0,
        recall=0.0,
        f1=results[best_name]["f1"],
        cv_scores=[],
        best_params={},
    )
    classifier.scaler = scaler

    # Save model
    classifier.save(data_dir / "model")

    # Calibrate
    print("\n[5] Calibrating with conformal prediction...")
    calibrator = ConformalCalibrator(classifier, alpha=0.1)
    cal_stats = calibrator.calibrate(splits["calibration"])

    print("\nCalibration Statistics:")
    print(f"  Threshold: {cal_stats['threshold']:.4f}")
    print(f"  Empirical coverage: {cal_stats['empirical_coverage']:.4f}")

    # Evaluate on test
    print("\n[6] Evaluating on test set...")
    test_stats = calibrator.evaluate(splits["test"])

    print("\nTest Statistics:")
    print(f"  Coverage: {test_stats['coverage']:.4f} (target: 0.90)")
    print(f"  Accuracy: {test_stats['accuracy']:.4f}")
    print(f"  Uncertainty rate: {test_stats['uncertainty_rate']:.4f}")

    # Save calibrator
    calibrator.save(data_dir / "calibrator")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, metrics in results.items():
        print(f"  {name}: F1={metrics['f1']:.4f}, Acc={metrics['accuracy']:.4f}")
    print(f"\n  Best: {best_name}")
    print(f"  Conformal coverage: {test_stats['coverage']:.4f}")

    # Save summary
    summary = {
        "models": results,
        "best_model": best_name,
        "calibration": cal_stats,
        "test": test_stats,
    }
    with open(data_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"\n[DONE] Model saved to {data_dir}")


if __name__ == "__main__":
    main()
