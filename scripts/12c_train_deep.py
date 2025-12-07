#!/usr/bin/env python3
"""Deeper training with tuned hyperparameters for better F1."""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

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


def evaluate_model(model, X_train, y_train, X_val, y_val, name):
    """Train and evaluate a model."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)

    f1 = f1_score(y_val, y_pred)
    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred)
    rec = recall_score(y_val, y_pred)

    # Cross-validation for robustness
    cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='f1')

    print(f"  {name}:")
    print(f"    F1: {f1:.4f} (CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f})")
    print(f"    Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}")

    return {
        "model": model,
        "f1": f1,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
    }


def main():
    print("=" * 60)
    print("DEEP Conformal Prediction Training")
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
    best_result = None
    best_f1 = 0
    best_name = None

    # 1. Logistic Regression variants
    print("\n[3a] Training Logistic Regression variants...")

    for C in [0.1, 1.0, 10.0]:
        name = f"logreg_C{C}"
        lr = LogisticRegression(C=C, max_iter=2000, random_state=42, solver='lbfgs')
        result = evaluate_model(lr, X_train_scaled, y_train, X_val_scaled, y_val, name)
        results[name] = result
        if result["f1"] > best_f1:
            best_f1 = result["f1"]
            best_result = result
            best_name = name

    # 2. Random Forest variants
    print("\n[3b] Training Random Forest variants...")

    rf_configs = [
        {"n_estimators": 200, "max_depth": 30, "min_samples_split": 2},
        {"n_estimators": 300, "max_depth": 40, "min_samples_split": 3},
        {"n_estimators": 500, "max_depth": None, "min_samples_split": 2},
    ]

    for cfg in rf_configs:
        name = f"rf_n{cfg['n_estimators']}_d{cfg['max_depth']}"
        rf = RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_split=cfg["min_samples_split"],
            random_state=42,
            n_jobs=-1,
            class_weight='balanced',
        )
        result = evaluate_model(rf, X_train_scaled, y_train, X_val_scaled, y_val, name)
        results[name] = result
        if result["f1"] > best_f1:
            best_f1 = result["f1"]
            best_result = result
            best_name = name

    # 3. Gradient Boosting
    print("\n[3c] Training Gradient Boosting...")

    gb_configs = [
        {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.1},
        {"n_estimators": 300, "max_depth": 7, "learning_rate": 0.05},
    ]

    for cfg in gb_configs:
        name = f"gb_n{cfg['n_estimators']}_d{cfg['max_depth']}_lr{cfg['learning_rate']}"
        gb = GradientBoostingClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            random_state=42,
        )
        result = evaluate_model(gb, X_train_scaled, y_train, X_val_scaled, y_val, name)
        results[name] = result
        if result["f1"] > best_f1:
            best_f1 = result["f1"]
            best_result = result
            best_name = name

    # 4. XGBoost variants (if available)
    if HAS_XGBOOST:
        print("\n[3d] Training XGBoost variants...")

        xgb_configs = [
            {"n_estimators": 200, "max_depth": 8, "learning_rate": 0.1},
            {"n_estimators": 300, "max_depth": 10, "learning_rate": 0.05},
            {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.03},
        ]

        for cfg in xgb_configs:
            name = f"xgb_n{cfg['n_estimators']}_d{cfg['max_depth']}_lr{cfg['learning_rate']}"
            xgb = XGBClassifier(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                learning_rate=cfg["learning_rate"],
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss',
                n_jobs=-1,
                scale_pos_weight=1,
            )
            result = evaluate_model(xgb, X_train_scaled, y_train, X_val_scaled, y_val, name)
            results[name] = result
            if result["f1"] > best_f1:
                best_f1 = result["f1"]
                best_result = result
                best_name = name
    else:
        print("\n[3d] XGBoost not available, skipping...")

    # 5. Ensemble (Voting Classifier)
    print("\n[3e] Training Ensemble (Voting)...")

    # Use best of each type for ensemble
    lr_best = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    rf_best = RandomForestClassifier(n_estimators=300, max_depth=40, random_state=42, n_jobs=-1)

    estimators = [('lr', lr_best), ('rf', rf_best)]

    if HAS_XGBOOST:
        xgb_best = XGBClassifier(
            n_estimators=300, max_depth=10, learning_rate=0.05,
            random_state=42, use_label_encoder=False, eval_metric='logloss', n_jobs=-1
        )
        estimators.append(('xgb', xgb_best))

    ensemble = VotingClassifier(estimators=estimators, voting='soft')
    result = evaluate_model(ensemble, X_train_scaled, y_train, X_val_scaled, y_val, "ensemble_voting")
    results["ensemble_voting"] = result
    if result["f1"] > best_f1:
        best_f1 = result["f1"]
        best_result = result
        best_name = "ensemble_voting"

    print(f"\n{'=' * 60}")
    print(f"Best model: {best_name} (F1: {best_f1:.4f})")
    print(f"{'=' * 60}")

    # Create classifier wrapper with best model
    print("\n[4] Creating classifier wrapper...")
    classifier = ConformalClassifier(cache_dir=data_dir / "embeddings")
    classifier.best_model = best_result["model"]
    classifier.best_model_name = best_name
    classifier.best_metrics = ClassifierMetrics(
        accuracy=best_result["accuracy"],
        precision=best_result["precision"],
        recall=best_result["recall"],
        f1=best_result["f1"],
        cv_scores=[best_result["cv_mean"]],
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
    print(f"  F1: {test_stats.get('f1', 'N/A')}")
    print(f"  Uncertainty rate: {test_stats['uncertainty_rate']:.4f}")

    # Save calibrator
    calibrator.save(data_dir / "calibrator")

    # Summary
    print("\n" + "=" * 60)
    print("TOP 5 MODELS BY F1")
    print("=" * 60)

    sorted_results = sorted(results.items(), key=lambda x: x[1]["f1"], reverse=True)
    for name, metrics in sorted_results[:5]:
        print(f"  {name}: F1={metrics['f1']:.4f}, Acc={metrics['accuracy']:.4f}, CV={metrics['cv_mean']:.4f}±{metrics['cv_std']:.4f}")

    print(f"\n  Selected: {best_name}")
    print(f"  Conformal coverage: {test_stats['coverage']:.4f}")

    # Save summary
    summary = {
        "models": {k: {kk: vv for kk, vv in v.items() if kk != "model"} for k, v in results.items()},
        "best_model": best_name,
        "best_f1": best_f1,
        "calibration": cal_stats,
        "test": test_stats,
    }
    with open(data_dir / "training_summary_deep.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"\n[DONE] Model saved to {data_dir}")


if __name__ == "__main__":
    main()
