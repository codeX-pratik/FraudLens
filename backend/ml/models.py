"""Model factories and compact hyperparameter search spaces for FraudLens."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

MODEL_KEYS: list[str] = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
    "isolation_forest",
]

SUPERVISED_MODEL_KEYS: list[str] = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
]

UNSUPERVISED_MODEL_KEYS: list[str] = ["isolation_forest"]

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "isolation_forest": "Isolation Forest",
}

ISOLATION_FOREST_CONTAMINATION: float = 0.002


def is_unsupervised(model_key: str) -> bool:
    return model_key in UNSUPERVISED_MODEL_KEYS


def build_estimator(
    model_key: str,
    imbalance: str = "class_weight",
    seed: int = 42,
    scale_pos_weight: float = 1.0,
) -> Any:
    """Create an unfitted estimator with model-native imbalance defaults."""
    use_cw = imbalance == "class_weight"

    if model_key == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced" if use_cw else None,
            random_state=seed,
        )

    if model_key == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=10,
            class_weight="balanced" if use_cw else None,
            random_state=seed,
        )

    if model_key == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced_subsample" if use_cw else None,
            n_jobs=-1,
            random_state=seed,
        )

    if model_key == "xgboost":
        return XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=float(scale_pos_weight) if use_cw else 1.0,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )

    if model_key == "isolation_forest":
        return IsolationForest(
            n_estimators=100,
            contamination=ISOLATION_FOREST_CONTAMINATION,
            max_samples="auto",
            n_jobs=-1,
            random_state=seed,
        )

    raise ValueError(f"Unsupported model_key '{model_key}'. Choose from {MODEL_KEYS}.")


def get_param_distributions(model_key: str) -> dict[str, list[Any]]:
    """Compact CPU-friendly search spaces for RandomizedSearchCV (5-10 iters)."""
    if model_key == "logistic_regression":
        return {"clf__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0]}
    if model_key == "decision_tree":
        return {
            "clf__max_depth": [4, 6, 8, 10],
            "clf__min_samples_leaf": [5, 10, 20, 40],
        }
    if model_key == "random_forest":
        return {
            "clf__n_estimators": [80, 100, 120],
            "clf__max_depth": [8, 10, 12],
            "clf__min_samples_leaf": [2, 4, 8],
        }
    if model_key == "xgboost":
        return {
            "clf__n_estimators": [100, 150, 200],
            "clf__max_depth": [3, 4, 5, 6],
            "clf__learning_rate": [0.04, 0.08, 0.12],
            "clf__min_child_weight": [1, 3, 5],
        }
    return {}
