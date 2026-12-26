"""Dataset upload, summary, and held-out sample preset endpoints."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.state import get_state
from ml.schema import (
    SchemaValidationError,
    compute_dataset_summary,
    validate_csv_file,
)

router = APIRouter(prefix="/dataset", tags=["dataset"])


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Stream-validate an uploaded CSV up to MAX_UPLOAD_MB and update Dataset Explorer cache."""
    state = get_state()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail={"error": "Only .csv files are supported.", "code": "INVALID_FILE_TYPE"},
        )

    max_bytes = state.settings.max_upload_bytes
    upload_path: Path = state.settings.uploads_dir / f"upload_{uuid.uuid4().hex[:10]}.csv"
    total_written = 0

    try:
        with upload_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail={
                            "error": f"Uploaded file exceeds MAX_UPLOAD_MB ({state.settings.max_upload_mb} MB).",
                            "code": "FILE_TOO_LARGE",
                        },
                    )
                out.write(chunk)

        if total_written == 0:
            raise HTTPException(
                status_code=400,
                detail={"error": "Uploaded CSV file is empty.", "code": "EMPTY_DATASET"},
            )

        validate_csv_file(upload_path, require_target=True)
        df = pd.read_csv(upload_path)
        summary = compute_dataset_summary(
            df,
            dataset_source=file.filename,
            preview_only=False,
            synthetic_prior=False,
        )

        # Keep latest uploaded file only (ephemeral disk discipline).
        prev_upload = state.settings.uploads_dir / "active_uploaded.csv"
        if prev_upload.exists():
            prev_upload.unlink(missing_ok=True)
        upload_path.replace(prev_upload)
        state.active_dataset_path = prev_upload
        state.set_dataset_summary(summary)
        return summary

    except HTTPException:
        upload_path.unlink(missing_ok=True)
        raise
    except SchemaValidationError as exc:
        upload_path.unlink(missing_ok=True)
        status = 400 if exc.code in ("EMPTY_DATASET", "PARSE_ERROR") else 422
        raise HTTPException(
            status_code=status,
            detail={"error": exc.message, "code": exc.code, "details": exc.details},
        ) from exc
    except Exception as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail={"error": f"Failed to process CSV: {exc}", "code": "PARSE_ERROR"},
        ) from exc


@router.get("/summary")
def get_dataset_summary():
    state = get_state()
    summary = state.get_dataset_summary_or_compute()
    if summary is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "No dataset loaded yet.", "code": "DATASET_NOT_FOUND"},
        )
    return summary


@router.get("/samples")
def get_sample_presets():
    """Return real held-out transaction examples for Legitimate, Borderline, and Fraud presets."""
    state = get_state()
    candidates = [
        state.settings.artifacts_dir / "sample_presets.json",
        state.settings.demo_presets_path,
    ]
    for path in candidates:
        if path.exists():
            return {
                "source": path.name,
                "presets": json.loads(path.read_text(encoding="utf-8")),
            }

    raise HTTPException(
        status_code=404,
        detail={
            "error": "No sample presets found. Train a model or generate demo_presets.json first.",
            "code": "SAMPLES_NOT_FOUND",
        },
    )
