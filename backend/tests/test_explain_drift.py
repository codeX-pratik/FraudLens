"""Tests for SHAP explainability (calibration + cycle grouping) and PSI/KS drift."""

from __future__ import annotations

import numpy as np

from ml.artifacts import load_model_artifact
from ml.drift import build_reference_profile, compute_drift_report, compute_psi
from ml.explainer import SHAP_DISCLAIMER, explain_single
from ml.schema import FEATURE_COLUMNS
from ml.trainer import TrainConfig, train_models


def test_shap_global_and_single_with_calibration_and_cycle_grouping(tmp_path, synthetic_df):
    cfg = TrainConfig(
        models=["logistic_regression", "xgboost", "isolation_forest"],
        dataset_source="test_shap",
        cv_folds=2,
        calibrate=True,
        use_log_amount=True,
        use_time_cycle=True,
        compute_shap=True,
        shap_max_rows=60,
        run_id="run_shap",
    )
    train_models(synthetic_df, cfg, artifacts_dir=tmp_path)

    sample_tx = {col: float(synthetic_df.iloc[0][col]) for col in FEATURE_COLUMNS}

    # XGBoost calibrated: explains base estimator + groups Time (elapsed cycle)
    xgb_art = load_model_artifact(tmp_path, "run_shap::xgboost")
    assert xgb_art["shap_global"] is not None
    global_names = [f["feature"] for f in xgb_art["shap_global"]["global_importance"]]
    assert "time_cycle_sin" not in global_names
    assert "time_cycle_cos" not in global_names
    assert "hour_sin" not in global_names

    xgb_exp = explain_single(xgb_art, sample_tx, calibrated_probability=0.42)
    assert xgb_exp["is_calibrated"] is True
    assert xgb_exp["calibrated_probability"] == 0.42
    assert xgb_exp["base_probability"] is not None
    assert xgb_exp["calibration_note"] is not None
    assert xgb_exp["disclaimer"] == SHAP_DISCLAIMER
    feat_labels = [c["feature"] for c in xgb_exp["contributions"]]
    assert "Time (elapsed cycle)" in feat_labels
    assert "Amount (log-scaled)" in feat_labels
    assert "hour_sin" not in feat_labels

    # Logistic Regression LinearExplainer
    lr_art = load_model_artifact(tmp_path, "run_shap::logistic_regression")
    lr_exp = explain_single(lr_art, sample_tx, calibrated_probability=0.15)
    assert len(lr_exp["contributions"]) > 0

    # Isolation Forest unsupervised path-length notice
    iso_art = load_model_artifact(tmp_path, "run_shap::isolation_forest")
    iso_exp = explain_single(iso_art, sample_tx)
    assert iso_exp["is_unsupervised"] is True
    assert iso_exp["output_units"] == "anomaly_path_length"
    assert "path-length" in iso_exp["notice"].lower()


def test_psi_and_ks_drift_detection(synthetic_df):
    q_ref, s_ref = build_reference_profile(
        synthetic_df, monitored_features=["Amount", "V14"], sample_size=250, seed=42
    )

    # Identical distribution -> PSI near 0.
    psi_same = compute_psi(
        q_ref["features"]["V14"]["edges"],
        q_ref["features"]["V14"]["proportions"],
        synthetic_df["V14"].to_numpy(),
    )
    assert psi_same < 0.02

    # Insufficient data (<25 rows) handled honestly.
    small_report = compute_drift_report(q_ref, s_ref, synthetic_df.head(10), min_samples=25)
    assert small_report["status"] == "insufficient_data"

    # Strongly shifted incoming batch -> significant drift + KS p < 0.05.
    shifted = synthetic_df.head(120).copy()
    shifted["V14"] = shifted["V14"] + 5.0
    drift_report = compute_drift_report(q_ref, s_ref, shifted, min_samples=25)
    assert drift_report["status"] == "ok"
    assert drift_report["overall_severity"] == "significant"
    v14_entry = next(f for f in drift_report["features"] if f["feature"] == "V14")
    assert v14_entry["psi"] > 0.25
    assert v14_entry["ks_pvalue"] < 0.05
