"""Single and batch CSV fraud prediction endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from app.core.state import get_state
from app.schemas.common import PredictRequest, PredictResponse
from ml.drift import compute_drift_report
from ml.schema import FEATURE_COLUMNS, SchemaValidationError, validate_csv_file, validate_dataframe

router = APIRouter(prefix="/predict", tags=["predict"])


def _require_model():
    state = get_state()
    if state.active_artifact is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "No trained model artifact is currently loaded. Train or load a model first.",
                "code": "MODEL_NOT_LOADED",
            },
        )
    return state


@router.post("", response_model=PredictResponse)
def predict_single(req: PredictRequest) -> PredictResponse:
    state = _require_model()
    features = req.transaction.to_feature_dict()
    df = pd.DataFrame([features])

    scores, preds, latency_ms = state.score_dataframe(df)
    score = float(scores[0])
    pred = int(preds[0])

    meta = state.active_artifact["metadata"]
    is_unsup = bool(meta.get("is_unsupervised", False))
    is_cal = bool(meta.get("is_calibrated", False))
    score_type = str(meta.get("score_type", "uncalibrated_probability"))
    risk_category = state.classify_risk(score, is_unsupervised=is_unsup)
    thr, thr_mode, override_active = state.get_effective_threshold()

    entry = state.record_prediction(
        features=features,
        score=score,
        prediction=pred,
        risk_category=risk_category,
        latency_ms=latency_ms,
        model_id=meta["model_id"],
        score_type=score_type,
    )

    if is_unsup:
        pred_label = "anomalous" if pred == 1 else "normal"
        notice = "Unsupervised Isolation Forest anomaly score (not a calibrated fraud probability)."
    else:
        pred_label = "fraud" if pred == 1 else "legitimate"
        notice = (
            "Platt-calibrated probability." if is_cal else "Uncalibrated model probability score."
        )

    return PredictResponse(
        prediction_id=entry["prediction_id"],
        score=round(score, 6),
        fraud_probability=None if is_unsup else round(score, 6),
        anomaly_score=round(score, 6) if is_unsup else None,
        score_type=score_type,
        is_calibrated=is_cal,
        is_unsupervised=is_unsup,
        prediction=pred,
        prediction_label=pred_label,
        risk_category=risk_category,
        threshold_used=round(thr, 6),
        threshold_mode=thr_mode,
        manual_threshold_override_active=override_active,
        model_id=meta["model_id"],
        model_key=meta["model_key"],
        model_name=meta["model_name"],
        latency_ms=round(latency_ms, 3),
        timestamp=datetime.now(timezone.utc).isoformat(),
        notice=notice,
    )


@router.post("/batch")
async def predict_batch(file: UploadFile = File(...)):
    """Validate uploaded CSV, run batch inference, compute drift snapshot, and create downloadable CSV."""
    state = _require_model()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail={"error": "Only .csv files are supported.", "code": "INVALID_FILE_TYPE"},
        )

    max_bytes = state.settings.max_upload_bytes
    tmp_in: Path = state.settings.uploads_dir / f"batch_in_{uuid.uuid4().hex[:10]}.csv"
    total_written = 0

    try:
        with tmp_in.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail={
                            "error": f"Uploaded CSV exceeds MAX_UPLOAD_MB ({state.settings.max_upload_mb} MB).",
                            "code": "FILE_TOO_LARGE",
                        },
                    )
                out.write(chunk)

        if total_written == 0:
            raise HTTPException(
                status_code=400,
                detail={"error": "Uploaded CSV file is empty.", "code": "EMPTY_DATASET"},
            )

        validate_csv_file(tmp_in, require_target=False)
        raw_df = pd.read_csv(tmp_in)
        df = validate_dataframe(raw_df, require_target=False)

        scores, preds, latency_ms = state.score_dataframe(df)
        meta = state.active_artifact["metadata"]
        is_unsup = bool(meta.get("is_unsupervised", False))
        thr, thr_mode, override_active = state.get_effective_threshold()
        risk_labels = [state.classify_risk(float(s), is_unsupervised=is_unsup) for s in scores]

        out_df = df.copy()
        if is_unsup:
            out_df["anomaly_score"] = [round(float(s), 6) for s in scores]
            out_df["prediction_label"] = ["anomalous" if int(p) == 1 else "normal" for p in preds]
        else:
            out_df["fraud_probability"] = [round(float(s), 6) for s in scores]
            out_df["prediction_label"] = ["fraud" if int(p) == 1 else "legitimate" for p in preds]
        out_df["prediction"] = [int(p) for p in preds]
        out_df["risk_category"] = risk_labels

        export_path = state.settings.exports_dir / f"fraudlens_batch_{uuid.uuid4().hex[:10]}.csv"
        out_df.to_csv(export_path, index=False)
        download_id = state.register_batch_export(export_path)

        # Update rolling totals without polluting single-prediction feature ring buffer.
        fraud_count = int((preds == 1).sum())
        legit_count = int(len(preds) - fraud_count)
        with state.lock:
            state.total_predictions_count += int(len(preds))
            state.total_fraud_predicted += fraud_count
            state.total_legit_predicted += legit_count

        # Standalone drift snapshot for this batch against training reference profile.
        drift_snapshot = compute_drift_report(
            state.active_artifact.get("reference_quantiles"),
            state.active_artifact.get("reference_sample"),
            df,
            min_samples=25,
        )
        with state.lock:
            state.latest_batch_drift = {
                **drift_snapshot,
                "source_file": file.filename,
                "computed_at": datetime.now(timezone.utc).isoformat(),
            }

        risk_dist: dict[str, int] = {}
        for r in risk_labels:
            risk_dist[r] = risk_dist.get(r, 0) + 1

        preview_cols = ["Time", "Amount", "prediction", "prediction_label", "risk_category"]
        score_col = "anomaly_score" if is_unsup else "fraud_probability"
        preview_cols.insert(2, score_col)
        preview = out_df[preview_cols].head(100).to_dict(orient="records")
        for idx, row in enumerate(preview):
            row["row_index"] = idx + 1

        return {
            "download_id": download_id,
            "download_url": f"/api/predict/batch/{download_id}/download",
            "filename": file.filename,
            "total_processed": int(len(out_df)),
            "predicted_fraud": fraud_count,
            "predicted_legitimate": legit_count,
            "fraud_rate_pct": round((fraud_count / max(len(out_df), 1)) * 100.0, 4),
            "risk_distribution": risk_dist,
            "score_type": meta.get("score_type", "uncalibrated_probability"),
            "is_unsupervised": is_unsup,
            "is_calibrated": bool(meta.get("is_calibrated", False)),
            "threshold_used": round(thr, 6),
            "threshold_mode": thr_mode,
            "manual_threshold_override_active": override_active,
            "model_id": meta["model_id"],
            "model_name": meta["model_name"],
            "latency_ms": round(latency_ms, 3),
            "drift_snapshot": drift_snapshot,
            "preview_rows": preview,
            "preview_truncated": len(out_df) > 100,
            "ephemeral_notice": (
                "Batch exports are stored temporarily and may be cleared on server restart. Download immediately."
            ),
        }

    except HTTPException:
        raise
    except SchemaValidationError as exc:
        status = 400 if exc.code in ("EMPTY_DATASET", "PARSE_ERROR") else 422
        raise HTTPException(
            status_code=status,
            detail={"error": exc.message, "code": exc.code, "details": exc.details},
        ) from exc
    finally:
        tmp_in.unlink(missing_ok=True)


@router.get("/batch/sample-csv")
def download_sample_batch_csv():
    """Return a compact 60-row unlabeled CSV so visitors can test batch scoring & drift in one click."""
    state = get_state()
    src = state.settings.demo_sample_path
    if not src.exists():
        raise HTTPException(
            status_code=404,
            detail={"error": "Sample preview CSV is not available.", "code": "SAMPLE_NOT_FOUND"},
        )
    df = pd.read_csv(src, nrows=60)
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    csv_bytes = df[cols].to_csv(index=False).encode("utf-8")
    return StreamingResponse(
        iter([csv_bytes]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="fraudlens_sample_batch_60rows.csv"'},
    )


@router.get("/batch/{download_id}/download")
def download_batch_csv(download_id: str):
    state = get_state()
    export_path = state.get_batch_export(download_id)
    if export_path is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "Batch export not found or expired. Re-run batch prediction.",
                "code": "EXPORT_NOT_FOUND",
            },
        )
    return FileResponse(
        path=export_path,
        media_type="text/csv",
        filename=f"fraudlens_predictions_{download_id}.csv",
    )
