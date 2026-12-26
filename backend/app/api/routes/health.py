"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.state import get_state
from app.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    state = get_state()
    meta = state.active_artifact["metadata"] if state.active_artifact else None
    return HealthResponse(
        status="ok",
        model_loaded=meta is not None,
        active_model_id=meta.get("model_id") if meta else None,
        active_model_name=meta.get("model_name") if meta else None,
        is_unsupervised=meta.get("is_unsupervised") if meta else None,
        dataset_source=state.active_dataset_source,
        dataset_preview_only=state.active_dataset_preview_only,
        uptime_sec=state.uptime_sec(),
    )
