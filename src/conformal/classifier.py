"""Classifier training for conformal prediction.

Trains multiple classifier models with hyperparameter optimization.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Optional imports for XGBoost and CatBoost
HAS_XGBOOST = False
HAS_CATBOOST = False
XGBClassifier = None
CatBoostClassifier = None

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except (ImportError, Exception):
    pass

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except (ImportError, Exception):
    pass

from src.conformal.dataset_generator import ConformalExample, DatasetSplit

load_dotenv()


@dataclass
class ClassifierMetrics:
    """Evaluation metrics for a classifier."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    cv_scores: List[float]
    best_params: Dict[str, Any]


class EmbeddingExtractor:
    """Extract embeddings for conformal examples."""

    def __init__(self, model_name: str = "text-embedding-3-small"):
        from openai import OpenAI

        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model_name = model_name
        self.cache: Dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        """Embed a single text."""
        if text in self.cache:
            return self.cache[text]

        response = self.client.embeddings.create(
            model=self.model_name,
            input=text,
        )
        embedding = np.array(response.data[0].embedding)
        self.cache[text] = embedding
        return embedding

    def embed_batch(self, texts: List[str], batch_size: int = 100) -> np.ndarray:
        """Embed a batch of texts."""
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            # Check cache first
            cached = []
            to_embed = []
            to_embed_indices = []

            for j, text in enumerate(batch):
                if text in self.cache:
                    cached.append((j, self.cache[text]))
                else:
                    to_embed.append(text)
                    to_embed_indices.append(j)

            # Embed uncached texts
            if to_embed:
                response = self.client.embeddings.create(
                    model=self.model_name,
                    input=to_embed,
                )
                for idx, emb_data in zip(to_embed_indices, response.data):
                    emb = np.array(emb_data.embedding)
                    self.cache[to_embed[to_embed_indices.index(idx)]] = emb
                    cached.append((idx, emb))

            # Sort by original index and collect embeddings
            cached.sort(key=lambda x: x[0])
            embeddings.extend([emb for _, emb in cached])

            if (i + batch_size) % 500 == 0:
                print(f"  Embedded {min(i + batch_size, len(texts))}/{len(texts)} texts")

        return np.array(embeddings)

    def create_features(self, examples: List[ConformalExample]) -> np.ndarray:
        """Create feature vectors for examples."""
        texts = []
        for ex in examples:
            # Combine question and evidence for richer representation
            text = f"Question: {ex.question}"
            if ex.evidence:
                text += f"\nEvidence: {ex.evidence}"
            texts.append(text)

        print(f"Extracting embeddings for {len(texts)} examples...")
        return self.embed_batch(texts)


class ConformalClassifier:
    """Train and evaluate classifiers for conformal prediction."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        random_state: int = 42,
    ):
        """Initialize classifier.

        Args:
            cache_dir: Directory to cache embeddings
            random_state: Random seed for reproducibility
        """
        self.cache_dir = cache_dir or Path("data/conformal/embeddings")
        self.random_state = random_state
        self.embedder = EmbeddingExtractor()
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        self.best_metrics = None

    def train(
        self,
        train_split: DatasetSplit,
        val_split: Optional[DatasetSplit] = None,
    ) -> Dict[str, ClassifierMetrics]:
        """Train multiple classifiers and select best.

        Args:
            train_split: Training data
            val_split: Optional validation data (uses CV if None)

        Returns:
            Dictionary of model name to metrics
        """
        # Extract features
        X_train = self._get_or_compute_embeddings(train_split, "train")
        y_train = np.array([ex.label for ex in train_split.examples])

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Prepare validation data if provided
        X_val_scaled, y_val = None, None
        if val_split:
            X_val = self._get_or_compute_embeddings(val_split, "val")
            y_val = np.array([ex.label for ex in val_split.examples])
            X_val_scaled = self.scaler.transform(X_val)

        results = {}

        # 1. Logistic Regression
        print("\nTraining Logistic Regression...")
        lr_metrics = self._train_logistic_regression(
            X_train_scaled, y_train, X_val_scaled, y_val
        )
        results["logistic_regression"] = lr_metrics
        print(f"  F1: {lr_metrics.f1:.4f}, Accuracy: {lr_metrics.accuracy:.4f}")

        # 2. SVM
        print("\nTraining SVM...")
        svm_metrics = self._train_svm(X_train_scaled, y_train, X_val_scaled, y_val)
        results["svm"] = svm_metrics
        print(f"  F1: {svm_metrics.f1:.4f}, Accuracy: {svm_metrics.accuracy:.4f}")

        # 3. MLP
        print("\nTraining MLP...")
        mlp_metrics = self._train_mlp(X_train_scaled, y_train, X_val_scaled, y_val)
        results["mlp"] = mlp_metrics
        print(f"  F1: {mlp_metrics.f1:.4f}, Accuracy: {mlp_metrics.accuracy:.4f}")

        # 4. Random Forest
        print("\nTraining Random Forest...")
        rf_metrics = self._train_random_forest(X_train_scaled, y_train, X_val_scaled, y_val)
        results["random_forest"] = rf_metrics
        print(f"  F1: {rf_metrics.f1:.4f}, Accuracy: {rf_metrics.accuracy:.4f}")

        # 5. XGBoost (if available)
        if HAS_XGBOOST:
            print("\nTraining XGBoost...")
            xgb_metrics = self._train_xgboost(X_train_scaled, y_train, X_val_scaled, y_val)
            results["xgboost"] = xgb_metrics
            print(f"  F1: {xgb_metrics.f1:.4f}, Accuracy: {xgb_metrics.accuracy:.4f}")

        # 6. CatBoost (if available)
        if HAS_CATBOOST:
            print("\nTraining CatBoost...")
            cb_metrics = self._train_catboost(X_train_scaled, y_train, X_val_scaled, y_val)
            results["catboost"] = cb_metrics
            print(f"  F1: {cb_metrics.f1:.4f}, Accuracy: {cb_metrics.accuracy:.4f}")

        # Select best model
        best_name = max(results.keys(), key=lambda k: results[k].f1)
        self.best_model_name = best_name
        self.best_metrics = results[best_name]
        print(f"\nBest model: {best_name} (F1: {self.best_metrics.f1:.4f})")

        # Store all trained models for comparison
        self.all_results = results

        return results

    def _train_logistic_regression(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
    ) -> ClassifierMetrics:
        """Train logistic regression with grid search."""
        param_grid = {
            "C": [0.01, 0.1, 1.0, 10.0],
            "penalty": ["l2"],
            "solver": ["lbfgs"],
            "max_iter": [1000],
        }

        model = LogisticRegression(random_state=self.random_state)
        grid = GridSearchCV(model, param_grid, cv=5, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)

        self.best_model = grid.best_estimator_

        # Evaluate
        if X_val is not None:
            y_pred = grid.predict(X_val)
            return ClassifierMetrics(
                accuracy=accuracy_score(y_val, y_pred),
                precision=precision_score(y_val, y_pred),
                recall=recall_score(y_val, y_pred),
                f1=f1_score(y_val, y_pred),
                cv_scores=list(grid.cv_results_["mean_test_score"]),
                best_params=grid.best_params_,
            )
        else:
            cv_scores = cross_val_score(grid.best_estimator_, X_train, y_train, cv=5, scoring="f1")
            return ClassifierMetrics(
                accuracy=grid.score(X_train, y_train),
                precision=0.0,
                recall=0.0,
                f1=np.mean(cv_scores),
                cv_scores=list(cv_scores),
                best_params=grid.best_params_,
            )

    def _train_svm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
    ) -> ClassifierMetrics:
        """Train SVM with grid search."""
        param_grid = {
            "C": [0.1, 1.0, 10.0],
            "kernel": ["rbf"],
            "gamma": ["scale"],
            "probability": [True],
        }

        model = SVC(random_state=self.random_state)
        grid = GridSearchCV(model, param_grid, cv=5, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)

        if self.best_model is None or (self.best_metrics and grid.best_score_ > self.best_metrics.f1):
            self.best_model = grid.best_estimator_

        if X_val is not None:
            y_pred = grid.predict(X_val)
            return ClassifierMetrics(
                accuracy=accuracy_score(y_val, y_pred),
                precision=precision_score(y_val, y_pred),
                recall=recall_score(y_val, y_pred),
                f1=f1_score(y_val, y_pred),
                cv_scores=list(grid.cv_results_["mean_test_score"]),
                best_params=grid.best_params_,
            )
        else:
            cv_scores = cross_val_score(grid.best_estimator_, X_train, y_train, cv=5, scoring="f1")
            return ClassifierMetrics(
                accuracy=grid.score(X_train, y_train),
                precision=0.0,
                recall=0.0,
                f1=np.mean(cv_scores),
                cv_scores=list(cv_scores),
                best_params=grid.best_params_,
            )

    def _train_mlp(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
    ) -> ClassifierMetrics:
        """Train MLP with grid search."""
        param_grid = {
            "hidden_layer_sizes": [(256,), (256, 128), (512, 256)],
            "learning_rate_init": [0.001, 0.0001],
            "alpha": [0.0001, 0.001],
            "max_iter": [500],
        }

        model = MLPClassifier(random_state=self.random_state, early_stopping=True)
        grid = GridSearchCV(model, param_grid, cv=3, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)

        if self.best_model is None or (self.best_metrics and grid.best_score_ > self.best_metrics.f1):
            self.best_model = grid.best_estimator_

        if X_val is not None:
            y_pred = grid.predict(X_val)
            return ClassifierMetrics(
                accuracy=accuracy_score(y_val, y_pred),
                precision=precision_score(y_val, y_pred),
                recall=recall_score(y_val, y_pred),
                f1=f1_score(y_val, y_pred),
                cv_scores=list(grid.cv_results_["mean_test_score"]),
                best_params=grid.best_params_,
            )
        else:
            cv_scores = cross_val_score(grid.best_estimator_, X_train, y_train, cv=3, scoring="f1")
            return ClassifierMetrics(
                accuracy=grid.score(X_train, y_train),
                precision=0.0,
                recall=0.0,
                f1=np.mean(cv_scores),
                cv_scores=list(cv_scores),
                best_params=grid.best_params_,
            )

    def _train_random_forest(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
    ) -> ClassifierMetrics:
        """Train Random Forest with grid search."""
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [10, 20, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
        }

        model = RandomForestClassifier(random_state=self.random_state, n_jobs=-1)
        grid = GridSearchCV(model, param_grid, cv=3, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)

        if self.best_model is None or (self.best_metrics and grid.best_score_ > self.best_metrics.f1):
            self.best_model = grid.best_estimator_

        if X_val is not None:
            y_pred = grid.predict(X_val)
            return ClassifierMetrics(
                accuracy=accuracy_score(y_val, y_pred),
                precision=precision_score(y_val, y_pred),
                recall=recall_score(y_val, y_pred),
                f1=f1_score(y_val, y_pred),
                cv_scores=list(grid.cv_results_["mean_test_score"]),
                best_params=grid.best_params_,
            )
        else:
            cv_scores = cross_val_score(grid.best_estimator_, X_train, y_train, cv=3, scoring="f1")
            return ClassifierMetrics(
                accuracy=grid.score(X_train, y_train),
                precision=0.0,
                recall=0.0,
                f1=np.mean(cv_scores),
                cv_scores=list(cv_scores),
                best_params=grid.best_params_,
            )

    def _train_xgboost(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
    ) -> ClassifierMetrics:
        """Train XGBoost with grid search."""
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [3, 6, 10],
            "learning_rate": [0.01, 0.1],
            "subsample": [0.8, 1.0],
        }

        model = XGBClassifier(
            random_state=self.random_state,
            use_label_encoder=False,
            eval_metric='logloss',
            n_jobs=-1,
        )
        grid = GridSearchCV(model, param_grid, cv=3, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)

        if self.best_model is None or (self.best_metrics and grid.best_score_ > self.best_metrics.f1):
            self.best_model = grid.best_estimator_

        if X_val is not None:
            y_pred = grid.predict(X_val)
            return ClassifierMetrics(
                accuracy=accuracy_score(y_val, y_pred),
                precision=precision_score(y_val, y_pred),
                recall=recall_score(y_val, y_pred),
                f1=f1_score(y_val, y_pred),
                cv_scores=list(grid.cv_results_["mean_test_score"]),
                best_params=grid.best_params_,
            )
        else:
            cv_scores = cross_val_score(grid.best_estimator_, X_train, y_train, cv=3, scoring="f1")
            return ClassifierMetrics(
                accuracy=grid.score(X_train, y_train),
                precision=0.0,
                recall=0.0,
                f1=np.mean(cv_scores),
                cv_scores=list(cv_scores),
                best_params=grid.best_params_,
            )

    def _train_catboost(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
    ) -> ClassifierMetrics:
        """Train CatBoost with grid search."""
        param_grid = {
            "iterations": [100, 200],
            "depth": [4, 6, 8],
            "learning_rate": [0.01, 0.1],
        }

        model = CatBoostClassifier(
            random_state=self.random_state,
            verbose=False,
            thread_count=-1,
        )
        grid = GridSearchCV(model, param_grid, cv=3, scoring="f1", n_jobs=1)  # CatBoost handles parallelism internally
        grid.fit(X_train, y_train)

        if self.best_model is None or (self.best_metrics and grid.best_score_ > self.best_metrics.f1):
            self.best_model = grid.best_estimator_

        if X_val is not None:
            y_pred = grid.predict(X_val)
            return ClassifierMetrics(
                accuracy=accuracy_score(y_val, y_pred),
                precision=precision_score(y_val, y_pred),
                recall=recall_score(y_val, y_pred),
                f1=f1_score(y_val, y_pred),
                cv_scores=list(grid.cv_results_["mean_test_score"]),
                best_params=grid.best_params_,
            )
        else:
            cv_scores = cross_val_score(grid.best_estimator_, X_train, y_train, cv=3, scoring="f1")
            return ClassifierMetrics(
                accuracy=grid.score(X_train, y_train),
                precision=0.0,
                recall=0.0,
                f1=np.mean(cv_scores),
                cv_scores=list(cv_scores),
                best_params=grid.best_params_,
            )

    def _get_or_compute_embeddings(
        self,
        split: DatasetSplit,
        name: str,
    ) -> np.ndarray:
        """Get embeddings from cache or compute them."""
        cache_path = self.cache_dir / f"{name}_embeddings.npy"

        if cache_path.exists():
            print(f"Loading cached embeddings from {cache_path}")
            return np.load(cache_path)

        embeddings = self.embedder.create_features(split.examples)

        # Cache for future use
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        print(f"Saved embeddings to {cache_path}")

        return embeddings

    def evaluate(self, test_split: DatasetSplit) -> Dict[str, float]:
        """Evaluate the best model on test data.

        Args:
            test_split: Test data

        Returns:
            Dictionary of metric name to value
        """
        if self.best_model is None:
            raise ValueError("Model not trained. Call train() first.")

        X_test = self._get_or_compute_embeddings(test_split, "test")
        y_test = np.array([ex.label for ex in test_split.examples])
        X_test_scaled = self.scaler.transform(X_test)

        y_pred = self.best_model.predict(X_test_scaled)
        y_prob = self.best_model.predict_proba(X_test_scaled)

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["needs_clarification", "answerable"]))

        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        }

    def predict_proba(self, examples: List[ConformalExample]) -> np.ndarray:
        """Get probability predictions for examples.

        Args:
            examples: List of examples to predict

        Returns:
            Array of shape (n_samples, 2) with probabilities
        """
        if self.best_model is None:
            raise ValueError("Model not trained. Call train() first.")

        X = self.embedder.create_features(examples)
        X_scaled = self.scaler.transform(X)
        return self.best_model.predict_proba(X_scaled)

    def save(self, path: Path) -> None:
        """Save trained model and scaler."""
        path.mkdir(parents=True, exist_ok=True)

        with open(path / "model.pkl", "wb") as f:
            pickle.dump(self.best_model, f)

        with open(path / "scaler.pkl", "wb") as f:
            pickle.dump(self.scaler, f)

        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump({
                "best_model_name": self.best_model_name,
                "best_metrics": self.best_metrics,
            }, f)

        print(f"Saved model to {path}")

    def load(self, path: Path) -> None:
        """Load trained model and scaler."""
        with open(path / "model.pkl", "rb") as f:
            self.best_model = pickle.load(f)

        with open(path / "scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)

        with open(path / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)
            self.best_model_name = metadata["best_model_name"]
            self.best_metrics = metadata["best_metrics"]

        print(f"Loaded model from {path}")


if __name__ == "__main__":
    from src.conformal.dataset_generator import ConformalDatasetGenerator

    # Load datasets
    generator = ConformalDatasetGenerator(
        Path("data/bird/train/train.json"),
        Path("data/conformal"),
    )
    splits = generator.load_splits()

    if not splits:
        print("No dataset found. Generating...")
        splits = generator.generate_all_splits()
        generator.save_splits(splits)

    # Train classifier
    classifier = ConformalClassifier()
    results = classifier.train(
        splits["train"],
        splits.get("calibration"),
    )

    # Evaluate on test
    if "test" in splits:
        test_metrics = classifier.evaluate(splits["test"])
        print("\nTest Metrics:")
        for name, value in test_metrics.items():
            print(f"  {name}: {value:.4f}")

    # Save model
    classifier.save(Path("data/conformal/model"))
