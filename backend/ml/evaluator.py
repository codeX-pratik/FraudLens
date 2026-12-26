"""Evaluation metrics: AP vs trapezoidal PR-AUC, exact threshold opt, cost curves."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int = 120) -> list[dict[str, float]]:
    n = len(x)
    if n == 0:
        return []
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        x = x[idx]
        y = y[idx]
    return [
        {"x": round(float(xi), 5), "y": round(float(yi), 5)}
        for xi, yi in zip(x, y)
    ]


def _confusion_dict(y_true: np.ndarray, preds: np.ndarray) -> dict[str, int]:
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _compute_cost(
    fp: float | np.ndarray,
    fn: float | np.ndarray,
    fn_amount_sum: float | np.ndarray,
    fp_review_cost: float,
    fn_cost_mode: str = "transaction_amount",
    fn_loss_multiplier: float = 1.0,
    fixed_fn_cost: float = 150.0,
) -> float | np.ndarray:
    fp_cost = fp * fp_review_cost
    if fn_cost_mode == "fixed":
        fn_cost = fn * fixed_fn_cost * fn_loss_multiplier
    else:
        fn_cost = fn_amount_sum * fn_loss_multiplier
    return fp_cost + fn_cost


def find_optimal_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    fp_review_cost: float = 10.0,
    fn_cost_mode: str = "transaction_amount",
    fn_loss_multiplier: float = 1.0,
    fixed_fn_cost: float = 150.0,
) -> dict[str, Any]:
    """Find exact F1-optimal and cost-optimal thresholds over ALL unique validation scores.

    Vectorized using descending score order so even 200k rows run in milliseconds.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    amt = np.asarray(amounts, dtype=np.float64)

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    amt_sorted = amt[order]

    total_pos = float(y_sorted.sum())
    total_neg = float(len(y_sorted) - total_pos)
    total_pos_amt = float((amt_sorted * y_sorted).sum())

    if total_pos == 0 or len(s_sorted) == 0:
        return {
            "f1_optimal_threshold": 0.5,
            "f1_optimal_score": 0.0,
            "cost_optimal_threshold": 0.5,
            "cost_optimal_value": 0.0,
            "unique_scores_evaluated": int(len(np.unique(s))),
        }

    # Evaluate only at last occurrence of each unique score (threshold >= s_i).
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    candidate_idx = np.r_[distinct_idx, len(s_sorted) - 1]

    cum_tp = np.cumsum(y_sorted)[candidate_idx].astype(np.float64)
    cum_pred_pos = (candidate_idx + 1).astype(np.float64)
    cum_fp = cum_pred_pos - cum_tp
    cum_fn = total_pos - cum_tp
    cum_pos_amt = np.cumsum(amt_sorted * y_sorted)[candidate_idx]
    cum_fn_amt = total_pos_amt - cum_pos_amt
    thresholds = s_sorted[candidate_idx]

    prec = np.divide(cum_tp, cum_pred_pos, out=np.zeros_like(cum_tp), where=cum_pred_pos > 0)
    rec = np.divide(cum_tp, total_pos, out=np.zeros_like(cum_tp), where=total_pos > 0)
    f1s = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)

    best_f1_i = int(np.argmax(f1s))

    costs = _compute_cost(
        fp=cum_fp,
        fn=cum_fn,
        fn_amount_sum=cum_fn_amt,
        fp_review_cost=fp_review_cost,
        fn_cost_mode=fn_cost_mode,
        fn_loss_multiplier=fn_loss_multiplier,
        fixed_fn_cost=fixed_fn_cost,
    )
    best_cost_i = int(np.argmin(costs))

    # Also consider predicting all negative (threshold = 1.0 + eps).
    all_neg_cost = float(
        _compute_cost(
            fp=0.0,
            fn=total_pos,
            fn_amount_sum=total_pos_amt,
            fp_review_cost=fp_review_cost,
            fn_cost_mode=fn_cost_mode,
            fn_loss_multiplier=fn_loss_multiplier,
            fixed_fn_cost=fixed_fn_cost,
        )
    )
    if all_neg_cost < float(costs[best_cost_i]):
        cost_thr = 1.0
        cost_val = all_neg_cost
    else:
        cost_thr = float(thresholds[best_cost_i])
        cost_val = float(costs[best_cost_i])

    # Guard degenerate edge case where all negatives beat everything else.
    if total_neg == 0:
        cost_thr = 0.0

    return {
        "f1_optimal_threshold": round(float(thresholds[best_f1_i]), 6),
        "f1_optimal_score": round(float(f1s[best_f1_i]), 5),
        "cost_optimal_threshold": round(float(cost_thr), 6),
        "cost_optimal_value": round(float(cost_val), 2),
        "unique_scores_evaluated": int(len(thresholds)),
    }


def build_threshold_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    extra_thresholds: list[float] | None = None,
    n_points: int = 101,
) -> list[dict[str, Any]]:
    """Build compact UI threshold curve (101 points + exact optimal thresholds)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    amt = np.asarray(amounts, dtype=np.float64)

    grid = np.linspace(0.0, 1.0, n_points)
    if extra_thresholds:
        extras = np.clip(np.asarray(extra_thresholds, dtype=np.float64), 0.0, 1.0)
        grid = np.unique(np.round(np.concatenate([grid, extras]), 6))

    rows: list[dict[str, Any]] = []
    for thr in grid:
        preds = (s >= thr).astype(np.int64)
        tn = int(((y == 0) & (preds == 0)).sum())
        fp = int(((y == 0) & (preds == 1)).sum())
        fn = int(((y == 1) & (preds == 0)).sum())
        tp = int(((y == 1) & (preds == 1)).sum())
        fn_amount_sum = float(amt[(y == 1) & (preds == 0)].sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        rows.append(
            {
                "threshold": round(float(thr), 6),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "precision": round(float(prec), 5),
                "recall": round(float(rec), 5),
                "f1": round(float(f1), 5),
                "fn_amount_sum": round(fn_amount_sum, 2),
            }
        )
    return rows


def recompute_cost_from_curve(
    threshold_curve: list[dict[str, Any]],
    fp_review_cost: float = 10.0,
    fn_cost_mode: str = "transaction_amount",
    fn_loss_multiplier: float = 1.0,
    fixed_fn_cost: float = 150.0,
) -> dict[str, Any]:
    """Recompute approximate cost-optimal threshold from saved curve without retraining."""
    if not threshold_curve:
        return {"cost_optimal_threshold": 0.5, "cost_optimal_value": 0.0, "curve": []}

    best_thr = 0.5
    best_cost = float("inf")
    enriched: list[dict[str, Any]] = []
    for row in threshold_curve:
        cost = float(
            _compute_cost(
                fp=float(row["fp"]),
                fn=float(row["fn"]),
                fn_amount_sum=float(row.get("fn_amount_sum", 0.0)),
                fp_review_cost=fp_review_cost,
                fn_cost_mode=fn_cost_mode,
                fn_loss_multiplier=fn_loss_multiplier,
                fixed_fn_cost=fixed_fn_cost,
            )
        )
        if cost < best_cost:
            best_cost = cost
            best_thr = float(row["threshold"])
        enriched.append({**row, "estimated_cost": round(cost, 2)})

    return {
        "cost_optimal_threshold": round(best_thr, 6),
        "cost_optimal_value": round(best_cost, 2),
        "curve": enriched,
    }


def evaluate_supervised(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    latency_ms_per_1k: float,
    artifact_size_kb: float,
    validation_curve: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a supervised classifier on untouched test data.

    Explicitly reports both Average Precision (AP) and trapezoidal PR-AUC.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    preds = (s >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(y)) > 1
    ap = float(average_precision_score(y, s)) if has_both_classes else 0.0
    roc = float(roc_auc_score(y, s)) if has_both_classes else 0.0

    pr_prec, pr_rec, _ = precision_recall_curve(y, s) if has_both_classes else (np.array([0.0]), np.array([1.0]), np.array([]))
    # precision_recall_curve returns recall in descending order; reverse for auc().
    pr_auc_trap = float(auc(pr_rec[::-1], pr_prec[::-1])) if has_both_classes else 0.0

    fpr, tpr, _ = roc_curve(y, s) if has_both_classes else (np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([]))

    brier = float(brier_score_loss(y, s))
    reliability: list[dict[str, float]] = []
    if has_both_classes and len(np.unique(s)) > 1:
        try:
            frac_pos, mean_pred = calibration_curve(y, s, n_bins=10, strategy="quantile")
            reliability = [
                {"mean_predicted": round(float(mp), 5), "fraction_positive": round(float(fp), 5)}
                for mp, fp in zip(mean_pred, frac_pos)
            ]
        except ValueError:
            reliability = []

    return {
        "is_unsupervised": False,
        "average_precision": round(ap, 5),
        "pr_auc_trapezoid": round(pr_auc_trap, 5),
        "roc_auc": round(roc, 5),
        "precision": round(float(precision_score(y, preds, zero_division=0)), 5),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 5),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 5),
        "brier_score": round(brier, 5),
        "threshold_used": round(float(threshold), 6),
        "confusion_matrix": _confusion_dict(y, preds),
        "latency_ms_per_1k": round(float(latency_ms_per_1k), 3),
        "artifact_size_kb": round(float(artifact_size_kb), 2),
        "pr_curve": _downsample_xy(pr_rec[::-1], pr_prec[::-1], max_points=120),
        "roc_curve": _downsample_xy(fpr, tpr, max_points=120),
        "reliability_curve": reliability,
        "threshold_curve": validation_curve if validation_curve is not None else build_threshold_curve(y, s, amounts, [threshold]),
    }


def evaluate_unsupervised(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    predictions: np.ndarray,
    latency_ms_per_1k: float,
    artifact_size_kb: float,
) -> dict[str, Any]:
    """Evaluate Isolation Forest separately; labels vs. Class are reference-only."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.clip(np.asarray(anomaly_scores, dtype=np.float64), 0.0, 1.0)
    preds = np.asarray(predictions, dtype=np.int64)

    has_both_classes = len(np.unique(y)) > 1
    ap = float(average_precision_score(y, s)) if has_both_classes else 0.0
    roc = float(roc_auc_score(y, s)) if has_both_classes else 0.0
    pr_prec, pr_rec, _ = precision_recall_curve(y, s) if has_both_classes else (np.array([0.0]), np.array([1.0]), np.array([]))
    pr_auc_trap = float(auc(pr_rec[::-1], pr_prec[::-1])) if has_both_classes else 0.0
    fpr, tpr, _ = roc_curve(y, s) if has_both_classes else (np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([]))

    return {
        "is_unsupervised": True,
        "reference_only": True,
        "score_type": "anomaly_score",
        "average_precision": round(ap, 5),
        "pr_auc_trapezoid": round(pr_auc_trap, 5),
        "roc_auc": round(roc, 5),
        "precision": round(float(precision_score(y, preds, zero_division=0)), 5),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 5),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 5),
        "confusion_matrix": _confusion_dict(y, preds),
        "latency_ms_per_1k": round(float(latency_ms_per_1k), 3),
        "artifact_size_kb": round(float(artifact_size_kb), 2),
        "pr_curve": _downsample_xy(pr_rec[::-1], pr_prec[::-1], max_points=120),
        "roc_curve": _downsample_xy(fpr, tpr, max_points=120),
        "note": (
            "Isolation Forest is unsupervised and does not use Class during fitting. "
            "Metrics against held-out labels are reference-only; anomaly scores are not calibrated probabilities."
        ),
    }
