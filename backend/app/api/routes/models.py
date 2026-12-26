"""Model listing, active model switching, and background training job endpoints."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException

from app.core.state import get_state
from app.schemas.common import SetActiveModelRequest, TrainRequest
from ml.artifacts import list_models
from ml.trainer import TrainConfig, train_models

router = APIRouter(prefix="/models", tags=["models"])


def _run_training_job(job_id: str, req: TrainRequest, dataset_path: Path, dataset_source: str) -> None:
    state = get_state()
    t0 = time.perf_counter()
    try:
        state.update_job(job_id, status="running", stage="loading_data", progress_pct=2, log=f"Loading {dataset_source}")
        df = pd.read_csv(dataset_path)

        cfg = TrainConfig(
            models=req.models,
            dataset_source=dataset_source,
            split_strategy=req.split_strategy,
            duplicate_mode=req.duplicate_mode,
            imbalance=req.imbalance,
            cv_folds=req.cv_folds,
            tune=req.tune,
            n_iter=req.n_iter,
            calibrate=req.calibrate,
            use_log_amount=req.use_log_amount,
            use_time_cycle=req.use_time_cycle,
            seed=state.settings.random_seed,
            fp_review_cost=state.app_settings.fp_review_cost,
            fn_cost_mode=state.app_settings.fn_cost_mode,
            fn_loss_multiplier=state.app_settings.fn_loss_multiplier,
            fixed_fn_cost=state.app_settings.fixed_fn_cost,
            max_runs=state.settings.max_runs,
        )

        def on_progress(stage: str, pct: int, msg: str) -> None:
            state.update_job(
                job_id,
                stage=stage,
                progress_pct=pct,
                message=msg,
                elapsed_sec=round(time.perf_counter() - t0, 2),
                log=msg,
            )

        result = train_models(df, cfg, artifacts_dir=state.settings.artifacts_dir, progress_cb=on_progress)

        if req.auto_promote and result["summaries"]:
            supervised = [s for s in result["summaries"] if not s["is_unsupervised"]]
            best = (
                max(supervised, key=lambda s: s["average_precision"])
                if supervised
                else result["summaries"][0]
            )
            state.set_active_model(best["model_id"])

        state.update_job(
            job_id,
            status="completed",
            stage="completed",
            progress_pct=100,
            message="Training completed successfully.",
            result=result,
            elapsed_sec=round(time.perf_counter() - t0, 2),
            log=f"Completed run {result['run_id']}",
        )
    except Exception as exc:
        state.update_job(
            job_id,
            status="failed",
            stage="failed",
            message=str(exc),
            error=str(exc),
            elapsed_sec=round(time.perf_counter() - t0, 2),
            log=f"ERROR: {exc}",
        )


@router.get("")
def get_models():
    state = get_state()
    items = list_models(state.settings.artifacts_dir)
    for item in items:
        item["is_active"] = item.get("model_id") == state.active_model_id
    return {
        "active_model_id": state.active_model_id,
        "count": len(items),
        "models": items,
    }


@router.post("/active")
def set_active_model(req: SetActiveModelRequest):
    state = get_state()
    try:
        meta = state.set_active_model(req.model_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error": str(exc), "code": "MODEL_NOT_FOUND"},
        ) from exc
    return {"active_model_id": meta["model_id"], "model": meta}


@router.post("/train", status_code=202)
def start_training(req: TrainRequest):
    state = get_state()
    if req.dataset_source == "uploaded":
        uploaded = state.settings.uploads_dir / "active_uploaded.csv"
        if not uploaded.exists():
            raise HTTPException(
                status_code=400,
                detail={"error": "No uploaded dataset available. Upload a CSV first.", "code": "NO_UPLOADED_DATASET"},
            )
        ds_path = uploaded
        ds_source = state.active_dataset_source or "uploaded.csv"
    else:
        if state.settings.dataset_path.exists():
            ds_path = state.settings.dataset_path
            ds_source = ds_path.name
        elif state.active_dataset_path and state.active_dataset_path.exists() and not state.active_dataset_preview_only:
            ds_path = state.active_dataset_path
            ds_source = state.active_dataset_source or ds_path.name
        else:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Full dataset (creditcard.csv) not found on server. Upload a labeled CSV to train.",
                    "code": "DATASET_NOT_FOUND",
                },
            )

    try:
        job_id = state.create_job(req.model_dump())
    except RuntimeError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error": str(exc), "code": "TRAINING_ALREADY_RUNNING", "running_job_id": state.running_job_id},
        ) from exc

    state.executor.submit(_run_training_job, job_id, req, ds_path, ds_source)
    return {"job_id": job_id, "status": "queued"}


@router.get("/train/{job_id}")
def get_training_status(job_id: str):
    state = get_state()
    with state.lock:
        job = state.jobs.get(job_id)
        if not job:
            raise HTTPException(
                status_code=404,
                detail={"error": f"Training job '{job_id}' not found.", "code": "JOB_NOT_FOUND"},
            )
        return dict(job)
