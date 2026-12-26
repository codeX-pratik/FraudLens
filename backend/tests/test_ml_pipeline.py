"""Tests for model factories, evaluator metrics, trainer pipeline, and artifact store."""

from __future__ import annotations

import numpy as np
import pytest

from ml.artifacts import (
    get_evaluation_groups,
    list_models,
    load_model_artifact,
    package_production_bundle,
)
from ml.evaluator import (
    build_threshold_curve,
    find_optimal_thresholds,
    recompute_cost_from_curve,
)
from ml.models import MODEL_KEYS, build_estimator
from ml.trainer import TrainConfig, train_models, validate_smote_folds


def test_model_native_imbalance_defaults():
    lr = build_estimator("logistic_regression", imbalance="class_weight")
    assert lr.class_weight == "balanced"
    dt = build_estimator("decision_tree", imbalance="class_weight")
    assert dt.class_weight == "balanced"
    rf = build_estimator("random_forest", imbalance="class_weight")
    assert rf.class_weight == "balanced_subsample"
    xgb = build_estimator("xgboost", imbalance="class_weight", scale_pos_weight=50.0)
    assert xgb.scale_pos_weight == 50.0
    iso = build_estimator("isolation_forest")
    assert iso.contamination == 0.002


def test_validate_smote_folds_rejects_too_few_minority_samples():
    y = np.zeros(30, dtype=int)
    y[:5] = 1
    splits = [(np.arange(0, 25), np.arange(25, 30))]
    with pytest.raises(ValueError, match="SMOTE requires at least 6"):
        validate_smote_folds(y, splits, k_neighbors=5)


def test_unique_score_threshold_opt_and_cost_recompute():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.05, 0.12, 0.501, 0.504, 0.507, 0.90])
    amounts = np.array([10.0, 20.0, 30.0, 500.0, 600.0, 700.0])

    opt = find_optimal_thresholds(y_true, scores, amounts, fp_review_cost=10.0)
    # Exact optimal threshold separates 0.501 (neg) from 0.504 (pos) -> 0.504
    assert opt["f1_optimal_threshold"] == pytest.approx(0.504, abs=1e-6)
    assert opt["f1_optimal_score"] == 1.0

    # Overlapping case: negative at 0.55 creates a false positive if threshold <= 0.55.
    overlap_y = np.array([0, 0, 0, 1, 1, 1])
    overlap_scores = np.array([0.05, 0.12, 0.55, 0.50, 0.52, 0.90])
    overlap_amounts = np.array([10.0, 20.0, 30.0, 500.0, 600.0, 700.0])
    overlap_curve = build_threshold_curve(overlap_y, overlap_scores, overlap_amounts, n_points=101)
    recomputed = recompute_cost_from_curve(overlap_curve, fp_review_cost=1000.0, fn_cost_mode="fixed", fixed_fn_cost=5.0)
    # Huge FP cost should push optimal threshold strictly above the negative at 0.55.
    assert recomputed["cost_optimal_threshold"] > 0.55


def test_train_all_five_models_and_group_isolation(tmp_path, synthetic_df):
    cfg1 = TrainConfig(
        models=MODEL_KEYS,
        dataset_source="test_synth",
        split_strategy="stratified",
        duplicate_mode="audit_only",
        imbalance="class_weight",
        cv_folds=2,
        tune=False,
        calibrate=True,
        compute_shap=False,
        run_id="run_strat",
    )
    res = train_models(synthetic_df, cfg1, artifacts_dir=tmp_path)
    assert len(res["model_ids"]) == 5

    # Ensure both AP and trapezoidal PR-AUC exist and Isolation Forest is separated.
    groups = get_evaluation_groups(tmp_path, active_model_id="run_strat::xgboost")
    selected = groups["selected_group"]
    assert len(selected["supervised_models"]) == 4
    assert len(selected["unsupervised_models"]) == 1
    for m in selected["supervised_models"]:
        assert "average_precision" in m["evaluation"]
        assert "pr_auc_trapezoid" in m["evaluation"]
        assert m["is_calibrated"] is True
    assert selected["unsupervised_models"][0]["score_type"] == "anomaly_score"

    # Train a chronological run and verify separate group isolation.
    cfg2 = TrainConfig(
        models=["logistic_regression"],
        dataset_source="test_synth",
        split_strategy="chronological",
        duplicate_mode="remove_exact",
        imbalance="class_weight",
        cv_folds=2,
        tune=False,
        calibrate=False,
        compute_shap=False,
        run_id="run_chrono",
    )
    train_models(synthetic_df, cfg2, artifacts_dir=tmp_path)
    all_groups = get_evaluation_groups(tmp_path)
    assert len(all_groups["groups"]) == 2

    # Verify loading single artifact & compact production packager.
    loaded = load_model_artifact(tmp_path, "run_strat::xgboost")
    assert loaded["pipeline"] is not None
    assert loaded["base_pipeline"] is not loaded["pipeline"]

    bundle = package_production_bundle(tmp_path, "run_strat::xgboost")
    assert bundle["total_size_kb"] > 0
    assert (tmp_path / "production" / "pipeline.joblib").exists()
    assert len(list_models(tmp_path)) == 6
