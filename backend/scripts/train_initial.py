"""Staged local training CLI for FraudLens on dataset/creditcard.csv.

Stages:
  baselines     -> Logistic Regression & Decision Tree
  ensembles     -> Random Forest & XGBoost
  unsupervised  -> Isolation Forest (ignores Class during fit)
  finalize      -> Save dataset summary cache + held-out demo_presets.json + compute SHAP summary check
  package       -> Export compact production inference bundle (backend/artifacts/production/)
  all           -> Run baselines -> ensembles -> unsupervised -> finalize -> package
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from ml.artifacts import get_evaluation_groups, list_models, package_production_bundle
from ml.schema import compute_dataset_summary
from ml.trainer import TrainConfig, train_models


def _print_progress(stage: str, pct: int, msg: str) -> None:
    print(f"[{pct:3d}%] ({stage}) {msg}", flush=True)


def _run_stage(
    df: pd.DataFrame,
    models: list[str],
    run_id: str,
    calibrate: bool,
    compute_shap: bool,
    duplicate_mode: str,
    split_strategy: str,
    imbalance: str,
    tune: bool,
    n_iter: int,
) -> dict:
    cfg = get_settings()
    tcfg = TrainConfig(
        models=models,
        dataset_source=cfg.dataset_path.name,
        split_strategy=split_strategy,
        duplicate_mode=duplicate_mode,
        imbalance=imbalance,
        test_size=0.2,
        cv_folds=3,
        tune=tune,
        n_iter=n_iter,
        calibrate=calibrate,
        use_log_amount=False,
        use_time_cycle=False,
        seed=cfg.random_seed,
        shap_max_rows=300,
        shap_top_k=15,
        compute_shap=compute_shap,
        max_runs=cfg.max_runs,
        run_id=run_id,
    )
    res = train_models(df, tcfg, artifacts_dir=cfg.artifacts_dir, progress_cb=_print_progress)
    print(json.dumps(res["summaries"], indent=2))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Staged local training for FraudLens")
    parser.add_argument(
        "--stage",
        choices=["baselines", "ensembles", "unsupervised", "finalize", "package", "all"],
        required=True,
    )
    parser.add_argument("--run-id", default="local_v1", help="Shared run id so staged models group cleanly")
    parser.add_argument("--duplicate-mode", choices=["audit_only", "remove_exact"], default="audit_only")
    parser.add_argument("--split", choices=["stratified", "chronological"], default="stratified")
    parser.add_argument("--imbalance", choices=["class_weight", "smote", "none"], default="class_weight")
    parser.add_argument("--tune", action="store_true", help="Enable compact RandomizedSearchCV")
    parser.add_argument("--n-iter", type=int, default=6)
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--no-shap", action="store_true")
    parser.add_argument("--package-model-id", default=None)
    args = parser.parse_args()

    cfg = get_settings()
    if args.stage in ("baselines", "ensembles", "unsupervised", "finalize", "all"):
        if not cfg.dataset_path.exists():
            print(f"ERROR: Full dataset not found at {cfg.dataset_path}", file=sys.stderr)
            sys.exit(1)
        print(f"Loading dataset: {cfg.dataset_path} ...", flush=True)
        df = pd.read_csv(cfg.dataset_path)
    else:
        df = None

    calibrate = not args.no_calibrate
    compute_shap = not args.no_shap

    if args.stage in ("baselines", "all"):
        print("\n=== Stage 1: Baselines (Logistic Regression, Decision Tree) ===")
        _run_stage(
            df,
            ["logistic_regression", "decision_tree"],
            run_id=f"{args.run_id}_baselines",
            calibrate=calibrate,
            compute_shap=compute_shap,
            duplicate_mode=args.duplicate_mode,
            split_strategy=args.split,
            imbalance=args.imbalance,
            tune=args.tune,
            n_iter=args.n_iter,
        )

    if args.stage in ("ensembles", "all"):
        print("\n=== Stage 2: Ensembles (Random Forest, XGBoost) ===")
        _run_stage(
            df,
            ["random_forest", "xgboost"],
            run_id=f"{args.run_id}_ensembles",
            calibrate=calibrate,
            compute_shap=compute_shap,
            duplicate_mode=args.duplicate_mode,
            split_strategy=args.split,
            imbalance=args.imbalance,
            tune=args.tune,
            n_iter=args.n_iter,
        )

    if args.stage in ("unsupervised", "all"):
        print("\n=== Stage 3: Unsupervised (Isolation Forest) ===")
        _run_stage(
            df,
            ["isolation_forest"],
            run_id=f"{args.run_id}_unsupervised",
            calibrate=False,
            compute_shap=compute_shap,
            duplicate_mode=args.duplicate_mode,
            split_strategy=args.split,
            imbalance="none",
            tune=False,
            n_iter=args.n_iter,
        )

    if args.stage in ("finalize", "all"):
        print("\n=== Stage 4: Finalize (Dataset summary cache + held-out presets) ===")
        summary = compute_dataset_summary(
            df,
            dataset_source=cfg.dataset_path.name,
            preview_only=False,
            synthetic_prior=False,
        )
        cfg.dataset_cache_file.parent.mkdir(parents=True, exist_ok=True)
        cfg.dataset_cache_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        presets_src = cfg.artifacts_dir / "sample_presets.json"
        if presets_src.exists():
            cfg.demo_presets_path.parent.mkdir(parents=True, exist_ok=True)
            cfg.demo_presets_path.write_text(presets_src.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"Saved held-out presets to {cfg.demo_presets_path}")
        print(f"Saved dataset summary cache to {cfg.dataset_cache_file}")
        groups = get_evaluation_groups(cfg.artifacts_dir)
        print(f"Evaluation groups available: {len(groups['groups'])}")

    if args.stage in ("package", "all"):
        print("\n=== Stage 5: Package compact production inference bundle ===")
        models = list_models(cfg.artifacts_dir)
        target_id = args.package_model_id
        if not target_id:
            xgb = next((m["model_id"] for m in models if m.get("model_key") == "xgboost"), None)
            target_id = xgb or (models[0]["model_id"] if models else None)
        if not target_id:
            print("ERROR: No trained models available to package.", file=sys.stderr)
            sys.exit(1)
        report = package_production_bundle(cfg.artifacts_dir, target_id, production_dir=cfg.production_dir)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
