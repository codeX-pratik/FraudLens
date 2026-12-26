"""Model monitoring, latency, prediction distribution, and PSI/KS drift endpoint."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import APIRouter

from app.core.state import get_state
from ml.drift import compute_drift_report

router = APIRouter(prefix="/monitoring", tags=["monitoring"])


@router.get("")
def get_monitoring():
    state = get_state()
    with state.lock:
        latencies = list(state.recent_latencies_ms)
        recent = list(state.recent_predictions)
        recent_feats = list(state.recent_features)
        total_preds = state.total_predictions_count
        total_fraud = state.total_fraud_predicted
        total_legit = state.total_legit_predicted
        batch_drift = state.latest_batch_drift

    latency_stats = {
        "count": len(latencies),
        "mean_ms": round(float(np.mean(latencies)), 3) if latencies else 0.0,
        "p50_ms": round(float(np.percentile(latencies, 50)), 3) if latencies else 0.0,
        "p95_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0,
        "max_ms": round(float(np.max(latencies)), 3) if latencies else 0.0,
    }

    risk_dist: dict[str, int] = {}
    for entry in recent:
        rk = entry["risk_category"]
        risk_dist[rk] = risk_dist.get(rk, 0) + 1

    # Rolling single-prediction drift (independent of batch drift snapshot).
    ref_q = state.active_artifact.get("reference_quantiles") if state.active_artifact else None
    ref_s = state.active_artifact.get("reference_sample") if state.active_artifact else None
    incoming_df = pd.DataFrame(recent_feats) if recent_feats else None
    rolling_drift = compute_drift_report(ref_q, ref_s, incoming_df, min_samples=25)

    meta = state.active_artifact["metadata"] if state.active_artifact else None
    thr, thr_mode, override_active = state.get_effective_threshold()

    return {
        "model_loaded": meta is not None,
        "active_model": {
            "model_id": meta.get("model_id"),
            "model_key": meta.get("model_key"),
            "model_name": meta.get("model_name"),
            "trained_at": meta.get("trained_at"),
            "dataset_source": meta.get("dataset_source"),
            "split_strategy": meta.get("split_strategy"),
            "duplicate_mode": meta.get("duplicate_mode"),
            "imbalance_strategy": meta.get("imbalance_strategy"),
            "is_calibrated": meta.get("is_calibrated"),
            "is_unsupervised": meta.get("is_unsupervised"),
            "artifact_size_kb": meta.get("artifact_size_kb"),
            "threshold_used": thr,
            "threshold_mode": thr_mode,
            "manual_threshold_override_active": override_active,
        }
        if meta
        else None,
        "prediction_totals": {
            "total": total_preds,
            "fraud_or_anomalous": total_fraud,
            "legitimate_or_normal": total_legit,
            "fraud_rate_pct": round((total_fraud / total_preds) * 100.0, 4) if total_preds > 0 else 0.0,
        },
        "latency_stats": latency_stats,
        "risk_distribution_recent": risk_dist,
        "recent_predictions": recent[:50],
        "rolling_drift": rolling_drift,
        "latest_batch_drift": batch_drift,
        "ground_truth_available": False,
        "monitoring_note": (
            "Live accuracy, precision, and recall are NOT continuously monitored because "
            "ground-truth fraud labels are not available at prediction time. "
            "Monitoring tracks prediction distributions, latency, and input feature drift (PSI/KS)."
        ),
        "ephemeral_note": (
            "In-memory monitoring buffers reset on server restart (database-free architecture)."
        ),
    }
