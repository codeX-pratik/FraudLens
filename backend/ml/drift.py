"""Compact reference profiling, Population Stability Index (PSI), and KS-test drift."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DEFAULT_MONITORED_FEATURES: list[str] = [
    "Time",
    "Amount",
    "V14",
    "V10",
    "V12",
    "V4",
    "V17",
    "V11",
    "V3",
    "V7",
    "V16",
    "V2",
]


def build_reference_profile(
    X_train_df: pd.DataFrame,
    monitored_features: list[str] | None = None,
    sample_size: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create compact PSI decile quantiles + 1,000-row reservoir sample for exact KS-test."""
    features = [f for f in (monitored_features or DEFAULT_MONITORED_FEATURES) if f in X_train_df.columns]
    rng = np.random.default_rng(seed)
    take = min(sample_size, len(X_train_df))
    idx = rng.choice(len(X_train_df), size=take, replace=False)

    quantiles_out: dict[str, Any] = {"features": {}, "train_rows": int(len(X_train_df))}
    sample_out: dict[str, Any] = {"features": {}, "sample_size": int(take)}

    for col in features:
        vals = X_train_df[col].dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0:
            continue
        raw_edges = np.quantile(vals, np.linspace(0.0, 1.0, 11))
        edges = np.unique(raw_edges)
        if len(edges) < 2:
            edges = np.array([vals.min() - 1e-6, vals.max() + 1e-6])
        counts, _ = np.histogram(vals, bins=edges)
        props = counts / max(counts.sum(), 1)

        quantiles_out["features"][col] = {
            "edges": [round(float(e), 6) for e in edges],
            "proportions": [round(float(p), 6) for p in props],
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals)), 6),
            "min": round(float(np.min(vals)), 6),
            "max": round(float(np.max(vals)), 6),
        }

        sampled = X_train_df[col].iloc[idx].dropna().to_numpy(dtype=np.float64)
        sample_out["features"][col] = [round(float(v), 5) for v in sampled]

    return quantiles_out, sample_out


def compute_psi(
    expected_edges: list[float],
    expected_props: list[float],
    actual_values: np.ndarray,
    eps: float = 1e-4,
) -> float:
    """Calculate Population Stability Index (PSI) between reference decile bins and actual values."""
    vals = np.asarray(actual_values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0 or len(expected_edges) < 2:
        return 0.0

    edges = np.asarray(expected_edges, dtype=np.float64).copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    actual_counts, _ = np.histogram(vals, bins=edges)
    actual_props = actual_counts / max(actual_counts.sum(), 1)

    exp_p = np.clip(np.asarray(expected_props, dtype=np.float64), eps, None)
    act_p = np.clip(actual_props, eps, None)
    psi = float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))
    return round(max(psi, 0.0), 5)


def _severity(psi: float, ks_pvalue: float | None) -> str:
    if psi >= 0.25 or (ks_pvalue is not None and ks_pvalue < 0.001 and psi >= 0.10):
        return "significant"
    if psi >= 0.10 or (ks_pvalue is not None and ks_pvalue < 0.05):
        return "moderate"
    return "stable"


def compute_drift_report(
    reference_quantiles: dict[str, Any] | None,
    reference_sample: dict[str, Any] | None,
    incoming_df: pd.DataFrame | None,
    min_samples: int = 25,
) -> dict[str, Any]:
    """Compute PSI + exact two-sample KS-test drift report against training reference."""
    if not reference_quantiles or not reference_quantiles.get("features"):
        return {
            "status": "no_reference",
            "sample_count": 0,
            "min_samples_required": min_samples,
            "overall_severity": "unknown",
            "features": [],
            "note": "No training reference profile available for drift detection.",
        }

    n_incoming = 0 if incoming_df is None else len(incoming_df)
    if incoming_df is None or n_incoming < min_samples:
        return {
            "status": "insufficient_data",
            "sample_count": int(n_incoming),
            "min_samples_required": min_samples,
            "overall_severity": "unknown",
            "features": [],
            "note": (
                f"Need at least {min_samples} incoming transactions to compute statistically "
                f"meaningful PSI and KS drift checks (currently {n_incoming})."
            ),
        }

    ref_feats = reference_quantiles["features"]
    sample_feats = (reference_sample or {}).get("features", {})

    feature_reports: list[dict[str, Any]] = []
    worst = "stable"
    severity_rank = {"stable": 0, "moderate": 1, "significant": 2}

    for col, qinfo in ref_feats.items():
        if col not in incoming_df.columns:
            continue
        actual = incoming_df[col].dropna().to_numpy(dtype=np.float64)
        if len(actual) < min_samples:
            continue

        edges = qinfo["edges"]
        exp_props = qinfo["proportions"]
        psi = compute_psi(edges, exp_props, actual)

        ks_stat = None
        ks_pvalue = None
        ref_vals = sample_feats.get(col)
        if ref_vals and len(ref_vals) >= 10:
            res = ks_2samp(np.asarray(ref_vals, dtype=np.float64), actual)
            ks_stat = round(float(res.statistic), 5)
            ks_pvalue = round(float(res.pvalue), 6)

        sev = _severity(psi, ks_pvalue)
        if severity_rank[sev] > severity_rank[worst]:
            worst = sev

        # Distribution bin comparison for monitoring chart.
        clip_edges = np.asarray(edges, dtype=np.float64).copy()
        clip_edges[0] = -np.inf
        clip_edges[-1] = np.inf
        act_counts, _ = np.histogram(actual, bins=clip_edges)
        act_props = act_counts / max(act_counts.sum(), 1)
        bins = [
            {
                "label": f"B{i + 1}",
                "reference_pct": round(float(exp_props[i] * 100.0), 2),
                "incoming_pct": round(float(act_props[i] * 100.0), 2),
            }
            for i in range(len(exp_props))
        ]

        ref_mean = float(qinfo["mean"])
        ref_std = max(float(qinfo["std"]), 1e-6)
        act_mean = float(np.mean(actual))
        feature_reports.append(
            {
                "feature": col,
                "psi": psi,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_pvalue,
                "severity": sev,
                "reference_mean": round(ref_mean, 4),
                "incoming_mean": round(act_mean, 4),
                "mean_shift_z": round((act_mean - ref_mean) / ref_std, 3),
                "bins": bins,
            }
        )

    feature_reports.sort(key=lambda r: r["psi"], reverse=True)
    return {
        "status": "ok",
        "sample_count": int(n_incoming),
        "min_samples_required": min_samples,
        "overall_severity": worst,
        "features": feature_reports,
        "note": (
            "PSI < 0.10 stable, 0.10–0.25 moderate shift, >= 0.25 significant shift. "
            "Exact two-sample KS-test uses a compact 1,000-row training reservoir sample."
        ),
    }
