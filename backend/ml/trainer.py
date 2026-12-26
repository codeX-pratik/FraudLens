"""Leakage-free ML training pipeline with CV, optional SMOTE, calibration, and exact threshold opt."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)

from ml.artifacts import save_run
from ml.evaluator import (
    build_threshold_curve,
    evaluate_supervised,
    evaluate_unsupervised,
    find_optimal_thresholds,
)
from ml.models import (
    ISOLATION_FOREST_CONTAMINATION,
    MODEL_DISPLAY_NAMES,
    MODEL_KEYS,
    build_estimator,
    get_param_distributions,
    is_unsupervised,
)
from ml.preprocessing import (
    CreditCardFeatureEngineer,
    DuplicateMode,
    SplitStrategy,
    split_dataset,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from ml.schema import FEATURE_COLUMNS, compute_dataset_hash, validate_dataframe


@dataclass
class TrainConfig:
    models: list[str] = field(default_factory=lambda: list(MODEL_KEYS))
    dataset_source: str = "creditcard.csv"
    split_strategy: SplitStrategy = "stratified"
    duplicate_mode: DuplicateMode = "audit_only"
    imbalance: str = "class_weight"  # "class_weight" | "smote" | "none"
    test_size: float = 0.2
    cv_folds: int = 3
    tune: bool = False
    n_iter: int = 6
    calibrate: bool = True
    use_log_amount: bool = False
    use_time_cycle: bool = False
    seed: int = 42
    fp_review_cost: float = 10.0
    fn_cost_mode: str = "transaction_amount"
    fn_loss_multiplier: float = 1.0
    fixed_fn_cost: float = 150.0
    smote_k_neighbors: int = 5
    shap_max_rows: int = 300
    shap_top_k: int = 15
    compute_shap: bool = True
    max_runs: int = 5
    run_id: str | None = None


def validate_smote_folds(
    y_train: np.ndarray | pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    k_neighbors: int = 5,
) -> None:
    """Validate that EVERY training fold has enough minority samples for SMOTE."""
    y = np.asarray(y_train, dtype=int)
    min_required = k_neighbors + 1
    for fold_idx, (tr_idx, _) in enumerate(cv_splits):
        pos_count = int(y[tr_idx].sum())
        if pos_count < min_required:
            raise ValueError(
                f"SMOTE requires at least {min_required} positive (fraud) samples in every "
                f"training fold (k_neighbors={k_neighbors}), but fold {fold_idx + 1} has only {pos_count}. "
                "Use imbalance='class_weight' or provide more fraud samples."
            )


def _measure_latency_ms_per_1k(fn: Callable[[], Any], n_rows: int) -> tuple[Any, float]:
    start = time.perf_counter()
    out = fn()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    per_1k = (elapsed_ms / max(n_rows, 1)) * 1000.0
    return out, per_1k


def _make_run_id(prefix: str = "run") -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def _extract_presets(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Select real held-out examples for Legitimate, Borderline, and Fraud presets."""
    y = y_test.to_numpy(dtype=int)
    presets: dict[str, dict[str, Any]] = {}

    legit_idx = np.where(y == 0)[0]
    if len(legit_idx):
        # Lowest-risk legitimate example.
        pick = int(legit_idx[np.argmin(scores[legit_idx])])
        row = {col: round(float(X_test.iloc[pick][col]), 6) for col in FEATURE_COLUMNS}
        presets["legitimate"] = {
            "label": "Legitimate Example",
            "actual_class": 0,
            "model_score": round(float(scores[pick]), 5),
            "features": row,
        }

    # Borderline example closest to the decision threshold.
    border_pick = int(np.argmin(np.abs(scores - threshold)))
    presets["borderline"] = {
        "label": "Borderline Example",
        "actual_class": int(y[border_pick]),
        "model_score": round(float(scores[border_pick]), 5),
        "features": {col: round(float(X_test.iloc[border_pick][col]), 6) for col in FEATURE_COLUMNS},
    }

    fraud_idx = np.where(y == 1)[0]
    if len(fraud_idx):
        # Median-high fraud example (clearly fraudulent, not extreme outlier).
        sorted_f = fraud_idx[np.argsort(scores[fraud_idx])]
        pick = int(sorted_f[int(len(sorted_f) * 0.75)])
        presets["fraud"] = {
            "label": "Fraud Example",
            "actual_class": 1,
            "model_score": round(float(scores[pick]), 5),
            "features": {col: round(float(X_test.iloc[pick][col]), 6) for col in FEATURE_COLUMNS},
        }

    return presets


def _build_flat_preprocessor_steps(config: TrainConfig) -> list[tuple[str, Any]]:
    return [
        (
            "engineer",
            CreditCardFeatureEngineer(
                use_log_amount=config.use_log_amount,
                use_time_cycle=config.use_time_cycle,
            ),
        ),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ]


def _build_supervised_pipeline(
    model_key: str,
    config: TrainConfig,
    scale_pos_weight: float,
) -> ImbPipeline:
    steps: list[tuple[str, Any]] = _build_flat_preprocessor_steps(config)
    if config.imbalance == "smote":
        steps.append(
            ("smote", SMOTE(k_neighbors=config.smote_k_neighbors, random_state=config.seed))
        )
    clf = build_estimator(
        model_key=model_key,
        imbalance=config.imbalance,
        seed=config.seed,
        scale_pos_weight=scale_pos_weight,
    )
    steps.append(("clf", clf))
    return ImbPipeline(steps=steps)


def train_models(
    df: pd.DataFrame,
    config: TrainConfig,
    artifacts_dir: Path,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run full leakage-free training workflow and persist a versioned run bundle."""
    t_start = time.perf_counter()

    def report(stage: str, pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(stage, pct, msg)

    validated = validate_dataframe(df, require_target=True)
    dataset_hash = compute_dataset_hash(validated)
    run_id = config.run_id or _make_run_id()

    if config.imbalance not in ("class_weight", "smote", "none"):
        raise ValueError(f"Unsupported imbalance strategy '{config.imbalance}'.")

    report("splitting", 5, f"Splitting dataset ({config.split_strategy}, duplicates={config.duplicate_mode})")
    split = split_dataset(
        validated,
        strategy=config.split_strategy,
        test_size=config.test_size,
        seed=config.seed,
        duplicate_mode=config.duplicate_mode,
    )

    n_pos_train = int(split.y_train.sum())
    n_neg_train = int(len(split.y_train) - n_pos_train)
    if n_pos_train == 0 or n_neg_train == 0:
        raise ValueError("Training split must contain both legitimate (0) and fraud (1) rows.")

    scale_pos_weight = n_neg_train / max(n_pos_train, 1)
    cv_folds = max(2, min(config.cv_folds, n_pos_train))
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.seed)
    cv_splits = list(skf.split(split.X_train, split.y_train))

    if config.imbalance == "smote" and any(not is_unsupervised(k) for k in config.models):
        validate_smote_folds(split.y_train, cv_splits, k_neighbors=config.smote_k_neighbors)

    # Compact background sample (50 stratified rows) for LinearExplainer.
    bg_size = min(50, len(split.X_train))
    rng = np.random.default_rng(config.seed)
    bg_idx = rng.choice(len(split.X_train), size=bg_size, replace=False)
    background_sample = split.X_train.iloc[bg_idx].reset_index(drop=True)

    # Optional drift profiling hook (implemented in ml/drift.py, Task 4).
    reference_quantiles = None
    reference_sample = None
    try:
        from ml.drift import build_reference_profile

        monitored = ["Time", "Amount", "V14", "V10", "V12", "V4", "V17", "V11", "V3", "V7", "V16", "V2"]
        reference_quantiles, reference_sample = build_reference_profile(
            split.X_train, monitored_features=monitored, sample_size=1000, seed=config.seed
        )
    except ImportError:
        pass

    # Optional global SHAP hook (implemented in ml/explainer.py, Task 4).
    compute_global_shap_fn = None
    if config.compute_shap:
        try:
            from ml.explainer import compute_global_shap

            compute_global_shap_fn = compute_global_shap
        except ImportError:
            compute_global_shap_fn = None

    models_bundle: dict[str, dict[str, Any]] = {}
    sample_presets: dict[str, Any] | None = None
    total_models = max(len(config.models), 1)

    for i, model_key in enumerate(config.models):
        base_pct = int(10 + (i / total_models) * 80)
        display_name = MODEL_DISPLAY_NAMES.get(model_key, model_key)
        model_id = f"{run_id}::{model_key}"
        model_start = time.perf_counter()

        if is_unsupervised(model_key):
            report(f"training:{model_key}", base_pct, f"Training {display_name} (unsupervised, ignores Class)")
            est = build_estimator(model_key, imbalance="none", seed=config.seed)
            pipe = ImbPipeline(steps=_build_flat_preprocessor_steps(config) + [("clf", est)])
            pipe.fit(split.X_train)

            # Higher = more anomalous.
            train_raw = -pipe.decision_function(split.X_train)
            p_low = float(np.percentile(train_raw, 1.0))
            p_high = float(np.percentile(train_raw, 99.9))
            denom = max(p_high - p_low, 1e-9)
            cut_raw = float(np.quantile(train_raw, 1.0 - ISOLATION_FOREST_CONTAMINATION))
            tier_p95 = float(np.clip((np.percentile(train_raw, 95.0) - p_low) / denom, 0.0, 1.0))
            tier_p99 = float(np.clip((np.percentile(train_raw, 99.0) - p_low) / denom, 0.0, 1.0))
            tier_p997 = float(np.clip((np.percentile(train_raw, 99.7) - p_low) / denom, 0.0, 1.0))

            test_raw, latency_ms = _measure_latency_ms_per_1k(
                lambda: -pipe.decision_function(split.X_test),
                n_rows=len(split.X_test),
            )
            test_norm = np.clip((test_raw - p_low) / denom, 0.0, 1.0)
            test_preds = (test_raw >= cut_raw).astype(int)

            evaluation = evaluate_unsupervised(
                y_true=split.y_test.to_numpy(dtype=int),
                anomaly_scores=test_norm,
                predictions=test_preds,
                latency_ms_per_1k=latency_ms,
                artifact_size_kb=0.0,
            )

            shap_global = None
            if compute_global_shap_fn is not None:
                shap_global = compute_global_shap_fn(
                    base_pipeline=pipe,
                    model_key=model_key,
                    X_sample_df=split.X_test,
                    is_unsupervised=True,
                    max_rows=min(config.shap_max_rows, 150),
                    top_k=config.shap_top_k,
                )

            metadata = {
                "model_id": model_id,
                "run_id": run_id,
                "model_key": model_key,
                "model_name": display_name,
                "is_unsupervised": True,
                "is_calibrated": False,
                "score_type": "anomaly_score",
                "contamination": ISOLATION_FOREST_CONTAMINATION,
                "anomaly_normalization": {
                    "p_low": p_low,
                    "p_high": p_high,
                    "cutoff_raw": cut_raw,
                    "cutoff_normalized": float(np.clip((cut_raw - p_low) / denom, 0.0, 1.0)),
                    "tier_p95": tier_p95,
                    "tier_p99": tier_p99,
                    "tier_p997": tier_p997,
                },
                "f1_optimal_threshold": float(np.clip((cut_raw - p_low) / denom, 0.0, 1.0)),
                "cost_optimal_threshold": float(np.clip((cut_raw - p_low) / denom, 0.0, 1.0)),
                "use_log_amount": config.use_log_amount,
                "use_time_cycle": config.use_time_cycle,
                "imbalance_strategy": "unsupervised",
                "split_strategy": config.split_strategy,
                "duplicate_mode": config.duplicate_mode,
                "dataset_source": config.dataset_source,
                "dataset_hash": dataset_hash,
                "train_rows": int(len(split.X_train)),
                "test_rows": int(len(split.X_test)),
                "train_time_sec": round(time.perf_counter() - model_start, 2),
                "trained_at": datetime.now(timezone.utc).isoformat(),
            }

            models_bundle[model_key] = {
                "pipeline": pipe,
                "base_pipeline": pipe,
                "background_sample": background_sample,
                "metadata": metadata,
                "evaluation": evaluation,
                "shap_global": shap_global,
                "reference_quantiles": reference_quantiles,
                "reference_sample": reference_sample,
            }
            continue

        # --- Supervised model flow ---
        report(f"training:{model_key}", base_pct, f"Training {display_name} ({config.imbalance}, cv={cv_folds})")
        base_pipe = _build_supervised_pipeline(model_key, config, scale_pos_weight)
        best_params: dict[str, Any] = {}

        if config.tune:
            param_dist = get_param_distributions(model_key)
            if param_dist:
                search = RandomizedSearchCV(
                    estimator=base_pipe,
                    param_distributions=param_dist,
                    n_iter=config.n_iter,
                    scoring="average_precision",
                    cv=cv_splits,
                    random_state=config.seed,
                    n_jobs=1,
                    refit=True,
                )
                search.fit(split.X_train, split.y_train)
                base_pipe = search.best_estimator_
                best_params = {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v) for k, v in search.best_params_.items()}
            else:
                base_pipe.fit(split.X_train, split.y_train)
        else:
            base_pipe.fit(split.X_train, split.y_train)

        # Out-of-fold validation predictions strictly on training set for leakage-free threshold opt.
        if config.calibrate:
            serving_pipe = CalibratedClassifierCV(
                estimator=base_pipe,
                method="sigmoid",
                cv=cv_folds,
            )
            serving_pipe.fit(split.X_train, split.y_train)
            oof_scores = cross_val_predict(
                CalibratedClassifierCV(
                    estimator=_build_supervised_pipeline(model_key, config, scale_pos_weight),
                    method="sigmoid",
                    cv=cv_folds,
                ),
                split.X_train,
                split.y_train,
                cv=cv_splits,
                method="predict_proba",
                n_jobs=1,
            )[:, 1]
        else:
            serving_pipe = base_pipe
            oof_scores = cross_val_predict(
                _build_supervised_pipeline(model_key, config, scale_pos_weight),
                split.X_train,
                split.y_train,
                cv=cv_splits,
                method="predict_proba",
                n_jobs=1,
            )[:, 1]

        opt = find_optimal_thresholds(
            y_true=split.y_train.to_numpy(dtype=int),
            scores=oof_scores,
            amounts=split.amounts_train,
            fp_review_cost=config.fp_review_cost,
            fn_cost_mode=config.fn_cost_mode,
            fn_loss_multiplier=config.fn_loss_multiplier,
            fixed_fn_cost=config.fixed_fn_cost,
        )
        val_curve = build_threshold_curve(
            y_true=split.y_train.to_numpy(dtype=int),
            scores=oof_scores,
            amounts=split.amounts_train,
            extra_thresholds=[opt["f1_optimal_threshold"], opt["cost_optimal_threshold"]],
            n_points=101,
        )

        # Final untouched test-set evaluation.
        test_proba, latency_ms = _measure_latency_ms_per_1k(
            lambda: serving_pipe.predict_proba(split.X_test)[:, 1],
            n_rows=len(split.X_test),
        )
        evaluation = evaluate_supervised(
            y_true=split.y_test.to_numpy(dtype=int),
            scores=test_proba,
            amounts=split.amounts_test,
            threshold=opt["f1_optimal_threshold"],
            latency_ms_per_1k=latency_ms,
            artifact_size_kb=0.0,
            validation_curve=val_curve,
        )

        if sample_presets is None or model_key == "xgboost":
            sample_presets = _extract_presets(split.X_test, split.y_test, test_proba, opt["f1_optimal_threshold"])

        shap_global = None
        if compute_global_shap_fn is not None:
            report(f"shap:{model_key}", min(base_pct + 8, 94), f"Computing global SHAP for {display_name}")
            shap_global = compute_global_shap_fn(
                base_pipeline=base_pipe,
                model_key=model_key,
                X_sample_df=split.X_test,
                is_unsupervised=False,
                max_rows=config.shap_max_rows,
                top_k=config.shap_top_k,
                y_sample=split.y_test.to_numpy(dtype=int),
            )

        metadata = {
            "model_id": model_id,
            "run_id": run_id,
            "model_key": model_key,
            "model_name": display_name,
            "is_unsupervised": False,
            "is_calibrated": bool(config.calibrate),
            "calibration_method": "sigmoid" if config.calibrate else None,
            "score_type": "calibrated_probability" if config.calibrate else "uncalibrated_probability",
            "f1_optimal_threshold": opt["f1_optimal_threshold"],
            "f1_optimal_score_oof": opt["f1_optimal_score"],
            "cost_optimal_threshold": opt["cost_optimal_threshold"],
            "cost_optimal_value_oof": opt["cost_optimal_value"],
            "unique_validation_scores": opt["unique_scores_evaluated"],
            "best_params": best_params,
            "use_log_amount": config.use_log_amount,
            "use_time_cycle": config.use_time_cycle,
            "imbalance_strategy": config.imbalance,
            "split_strategy": config.split_strategy,
            "duplicate_mode": config.duplicate_mode,
            "duplicate_report": split.duplicate_report,
            "dataset_source": config.dataset_source,
            "dataset_hash": dataset_hash,
            "cv_folds": cv_folds,
            "tuned": bool(config.tune),
            "train_rows": int(len(split.X_train)),
            "test_rows": int(len(split.X_test)),
            "train_fraud_count": n_pos_train,
            "test_fraud_count": int(split.y_test.sum()),
            "train_time_sec": round(time.perf_counter() - model_start, 2),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }

        models_bundle[model_key] = {
            "pipeline": serving_pipe,
            "base_pipeline": base_pipe,
            "background_sample": background_sample,
            "metadata": metadata,
            "evaluation": evaluation,
            "shap_global": shap_global,
            "reference_quantiles": reference_quantiles,
            "reference_sample": reference_sample,
        }

    report("saving", 96, f"Saving versioned run {run_id}")
    manifest = {
        "dataset_source": config.dataset_source,
        "dataset_hash": dataset_hash,
        "dataset_rows": int(len(validated)),
        "split_strategy": config.split_strategy,
        "duplicate_mode": config.duplicate_mode,
        "duplicate_report": split.duplicate_report,
        "imbalance_strategy": config.imbalance,
        "calibrated": bool(config.calibrate),
        "tuned": bool(config.tune),
        "use_log_amount": config.use_log_amount,
        "use_time_cycle": config.use_time_cycle,
        "total_duration_sec": round(time.perf_counter() - t_start, 2),
    }
    run_dir = save_run(
        artifacts_dir=artifacts_dir,
        run_id=run_id,
        run_manifest=manifest,
        models_bundle=models_bundle,
        max_runs=config.max_runs,
        sample_presets=sample_presets,
    )
    report("completed", 100, f"Completed training run {run_id}")

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "manifest": manifest,
        "model_ids": [b["metadata"]["model_id"] for b in models_bundle.values()],
        "summaries": [
            {
                "model_id": b["metadata"]["model_id"],
                "model_key": k,
                "is_unsupervised": b["metadata"]["is_unsupervised"],
                "average_precision": b["evaluation"]["average_precision"],
                "pr_auc_trapezoid": b["evaluation"]["pr_auc_trapezoid"],
                "roc_auc": b["evaluation"]["roc_auc"],
                "f1": b["evaluation"].get("f1", 0.0),
            }
            for k, b in models_bundle.items()
        ],
    }
