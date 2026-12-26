"""SHAP explainability (offline global summaries + live single-transaction waterfall)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from ml.schema import FEATURE_COLUMNS

SHAP_DISCLAIMER = (
    "SHAP explains how features contributed to the model's output; it does not prove causation."
)
ISOLATION_FOREST_NOTICE = (
    "Isolation Forest is unsupervised. Contributions explain tree path-length anomaly scores, "
    "not fraud probabilities."
)
CALIBRATION_NOTICE = (
    "SHAP explains the underlying base estimator output before Platt sigmoid calibration. "
    "Raw base output and calibrated probability are shown side-by-side."
)


def _extract_prep_and_clf(base_pipeline: Any) -> tuple[Any, Any]:
    """Extract preprocessing steps and estimator from a flat ImbPipeline."""
    steps = list(base_pipeline.steps)
    clf = base_pipeline.named_steps["clf"]
    prep_steps = [(name, step) for name, step in steps if name not in ("clf", "smote")]
    return prep_steps, clf


def _transform_with_names(prep_steps: list[tuple[str, Any]], X_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    arr: Any = X_df[FEATURE_COLUMNS]
    names = list(FEATURE_COLUMNS)
    for name, step in prep_steps:
        arr = step.transform(arr)
        if name == "engineer" and hasattr(step, "get_feature_names_out"):
            names = [str(c) for c in step.get_feature_names_out()]
    return np.asarray(arr, dtype=np.float64), names


def _normalize_shap_values(shap_vals: Any, expected_val: Any) -> tuple[np.ndarray, float]:
    """Normalize SHAP output across XGBoost, sklearn trees, RF, Linear, and IsolationForest."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0], dtype=np.float64)
    else:
        arr = np.asarray(shap_vals, dtype=np.float64)
        if arr.ndim == 3:
            # Binary classifiers often return (n_samples, n_features, 2).
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]

    ev = np.asarray(expected_val, dtype=np.float64).ravel()
    base_val = float(ev[1] if ev.size > 1 else ev[0]) if ev.size else 0.0
    return arr, base_val


def _display_name_for(raw_name: str) -> str:
    if raw_name == "Time":
        return "Time (elapsed sec)"
    if raw_name == "log_amount":
        return "Amount (log-scaled)"
    if raw_name in ("time_cycle_sin", "time_cycle_cos"):
        return "Time (elapsed cycle)"
    return raw_name


def _group_feature_contributions(
    feature_names: list[str],
    shap_row: np.ndarray,
    raw_row: dict[str, float],
) -> list[dict[str, Any]]:
    """Group optional time_cycle_sin + time_cycle_cos into one 'Time (elapsed cycle)' row."""
    grouped: dict[str, dict[str, Any]] = {}
    for fname, val in zip(feature_names, shap_row):
        disp = _display_name_for(fname)
        if disp not in grouped:
            if disp in ("Time (elapsed sec)", "Time (elapsed cycle)"):
                feat_val = raw_row.get("Time", 0.0)
            elif disp == "Amount (log-scaled)":
                feat_val = raw_row.get("Amount", 0.0)
            else:
                feat_val = raw_row.get(fname, 0.0)
            grouped[disp] = {
                "feature": disp,
                "raw_feature": "Time" if "Time" in disp else ("Amount" if fname == "log_amount" else fname),
                "feature_value": round(float(feat_val), 5),
                "contribution": 0.0,
            }
        grouped[disp]["contribution"] += float(val)

    items = []
    for entry in grouped.values():
        c = round(float(entry["contribution"]), 6)
        items.append(
            {
                **entry,
                "contribution": c,
                "direction": "increases_risk" if c >= 0 else "decreases_risk",
            }
        )
    items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return items


def _build_explainer(model_key: str, clf: Any, bg_transformed: np.ndarray | None = None) -> Any:
    if model_key == "logistic_regression":
        if bg_transformed is None:
            raise ValueError("LinearExplainer requires a compact background sample.")
        return shap.LinearExplainer(clf, bg_transformed)
    return shap.TreeExplainer(clf)


def compute_global_shap(
    base_pipeline: Any,
    model_key: str,
    X_sample_df: pd.DataFrame,
    is_unsupervised: bool = False,
    max_rows: int = 300,
    top_k: int = 15,
    y_sample: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute compact offline global SHAP importance + sampled beeswarm points."""
    prep, clf = _extract_prep_and_clf(base_pipeline)
    n_total = len(X_sample_df)
    take = min(max_rows, n_total)
    rng = np.random.default_rng(seed)

    if y_sample is not None and len(y_sample) == n_total and int(np.sum(y_sample)) > 0:
        # Include fraud rows up to 25% of sample for informative beeswarm plots.
        pos_idx = np.where(np.asarray(y_sample) == 1)[0]
        neg_idx = np.where(np.asarray(y_sample) == 0)[0]
        take_pos = min(len(pos_idx), max(1, take // 4))
        take_neg = min(len(neg_idx), max(0, take - take_pos))
        chosen = np.concatenate(
            [
                rng.choice(pos_idx, size=take_pos, replace=False),
                rng.choice(neg_idx, size=take_neg, replace=False) if take_neg else np.array([], dtype=int),
            ]
        )
        sample_df = X_sample_df.iloc[chosen].reset_index(drop=True)
    else:
        chosen = rng.choice(n_total, size=take, replace=False)
        sample_df = X_sample_df.iloc[chosen].reset_index(drop=True)

    X_trans, feature_names = _transform_with_names(prep, sample_df)
    bg_trans = X_trans[: min(50, len(X_trans))] if model_key == "logistic_regression" else None
    explainer = _build_explainer(model_key, clf, bg_transformed=bg_trans)
    raw_shap = explainer.shap_values(X_trans)
    shap_arr, base_val = _normalize_shap_values(raw_shap, explainer.expected_value)

    if is_unsupervised:
        # Invert sign so positive SHAP = pushes toward higher anomaly score.
        shap_arr = -shap_arr
        base_val = -base_val

    # Aggregate optional time_cycle_sin/cos into a single 'Time (elapsed cycle)' column.
    display_cols: list[str] = []
    agg_shap: dict[str, np.ndarray] = {}
    agg_vals: dict[str, np.ndarray] = {}
    for j, fname in enumerate(feature_names):
        disp = _display_name_for(fname)
        if disp not in agg_shap:
            display_cols.append(disp)
            agg_shap[disp] = np.zeros(len(sample_df), dtype=np.float64)
            if disp in ("Time (elapsed sec)", "Time (elapsed cycle)"):
                agg_vals[disp] = sample_df["Time"].fillna(0.0).to_numpy(dtype=np.float64)
            elif disp == "Amount (log-scaled)":
                agg_vals[disp] = sample_df["Amount"].fillna(0.0).to_numpy(dtype=np.float64)
            else:
                agg_vals[disp] = sample_df[fname].fillna(0.0).to_numpy(dtype=np.float64)
        agg_shap[disp] += shap_arr[:, j]

    importances = [
        {"feature": col, "mean_abs_shap": round(float(np.mean(np.abs(agg_shap[col]))), 6)}
        for col in display_cols
    ]
    importances.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
    top_features = importances[:top_k]

    # Sample up to 100 points per top feature for lightweight JSON beeswarm plots.
    beeswarm: list[dict[str, Any]] = []
    swarm_n = min(100, len(sample_df))
    swarm_idx = np.linspace(0, len(sample_df) - 1, swarm_n, dtype=int)
    for rank, item in enumerate(top_features[:12]):
        col = item["feature"]
        fvals = agg_vals[col][swarm_idx]
        svals = agg_shap[col][swarm_idx]
        f_min, f_max = float(np.min(fvals)), float(np.max(fvals))
        denom = max(f_max - f_min, 1e-9)
        for k in range(len(swarm_idx)):
            beeswarm.append(
                {
                    "feature": col,
                    "rank": rank,
                    "shap_value": round(float(svals[k]), 6),
                    "feature_value": round(float(fvals[k]), 4),
                    "normalized_value": round(float((fvals[k] - f_min) / denom), 3),
                }
            )

    return {
        "model_key": model_key,
        "is_unsupervised": is_unsupervised,
        "output_units": "anomaly_path_length" if is_unsupervised else "log_odds_margin",
        "base_value": round(base_val, 6),
        "sample_rows": int(len(sample_df)),
        "global_importance": top_features,
        "beeswarm_points": beeswarm,
        "disclaimer": SHAP_DISCLAIMER,
        "notice": ISOLATION_FOREST_NOTICE if is_unsupervised else None,
    }


def explain_single(
    artifact: dict[str, Any],
    transaction: dict[str, float],
    calibrated_probability: float | None = None,
) -> dict[str, Any]:
    """Compute real live SHAP waterfall contributions for a single transaction."""
    meta = artifact["metadata"]
    model_key = meta["model_key"]
    is_unsupervised = bool(meta.get("is_unsupervised", False))
    is_calibrated = bool(meta.get("is_calibrated", False))

    base_pipe = artifact["base_pipeline"]
    prep, clf = _extract_prep_and_clf(base_pipe)

    raw_row = {col: float(transaction[col]) for col in FEATURE_COLUMNS}
    row_df = pd.DataFrame([raw_row])[FEATURE_COLUMNS]
    X_trans, feature_names = _transform_with_names(prep, row_df)

    bg_trans = None
    if model_key == "logistic_regression":
        bg_df = artifact.get("background_sample")
        if bg_df is None:
            raise ValueError("Missing background sample for Logistic Regression SHAP explanation.")
        bg_trans, _ = _transform_with_names(prep, bg_df)

    explainer = _build_explainer(model_key, clf, bg_transformed=bg_trans)
    raw_shap = explainer.shap_values(X_trans)
    shap_arr, base_val = _normalize_shap_values(raw_shap, explainer.expected_value)
    shap_row = shap_arr[0]

    if is_unsupervised:
        shap_row = -shap_row
        base_val = -base_val
        base_output = float(-base_pipe.decision_function(row_df)[0])
        output_units = "anomaly_path_length"
    else:
        shap_sum = float(np.sum(shap_row))
        base_output = float(base_val + shap_sum)
        output_units = "log_odds_margin"

    contributions = _group_feature_contributions(feature_names, shap_row, raw_row)
    base_prob = None
    if not is_unsupervised:
        base_prob = round(float(base_pipe.predict_proba(row_df)[0, 1]), 6)

    return {
        "model_id": meta.get("model_id"),
        "model_key": model_key,
        "model_name": meta.get("model_name", model_key),
        "is_unsupervised": is_unsupervised,
        "is_calibrated": is_calibrated,
        "output_units": output_units,
        "base_value": round(base_val, 6),
        "base_model_output": round(base_output, 6),
        "base_probability": base_prob,
        "calibrated_probability": round(float(calibrated_probability), 6) if (calibrated_probability is not None and not is_unsupervised) else None,
        "contributions": contributions,
        "top_positive": [c for c in contributions if c["contribution"] > 0][:8],
        "top_negative": [c for c in contributions if c["contribution"] < 0][:8],
        "disclaimer": SHAP_DISCLAIMER,
        "calibration_note": CALIBRATION_NOTICE if is_calibrated else None,
        "notice": ISOLATION_FOREST_NOTICE if is_unsupervised else None,
    }
