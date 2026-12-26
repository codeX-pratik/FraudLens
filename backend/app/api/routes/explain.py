"""SHAP explainability endpoints (global pre-computed summary + live single waterfall)."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException

from app.core.state import get_state
from app.schemas.common import PredictRequest
from ml.explainer import explain_single

router = APIRouter(prefix="/explain", tags=["explain"])


@router.get("/global")
def get_global_explanation():
    state = get_state()
    if state.active_artifact is None:
        raise HTTPException(
            status_code=503,
            detail={"error": "No trained model artifact loaded.", "code": "MODEL_NOT_LOADED"},
        )
    shap_global = state.active_artifact.get("shap_global")
    if not shap_global:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "Global SHAP summary is not available for the active model. Re-run finalize stage.",
                "code": "SHAP_NOT_AVAILABLE",
            },
        )
    return {
        "model_id": state.active_artifact["metadata"].get("model_id"),
        "model_name": state.active_artifact["metadata"].get("model_name"),
        **shap_global,
    }


@router.post("")
def explain_transaction(req: PredictRequest):
    state = get_state()
    if state.active_artifact is None:
        raise HTTPException(
            status_code=503,
            detail={"error": "No trained model artifact loaded.", "code": "MODEL_NOT_LOADED"},
        )
    features = req.transaction.to_feature_dict()
    df = pd.DataFrame([features])
    scores, _, _ = state.score_dataframe(df)
    cal_prob = None if state.active_artifact["metadata"].get("is_unsupervised") else float(scores[0])

    try:
        return explain_single(state.active_artifact, features, calibrated_probability=cal_prob)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={"error": f"SHAP explanation failed: {exc}", "code": "EXPLAIN_FAILED"},
        ) from exc
