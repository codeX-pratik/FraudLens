"""Settings endpoints with live cost-optimal threshold recomputation."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.state import get_state
from app.schemas.common import AppSettingsPayload
from ml.evaluator import recompute_cost_from_curve

router = APIRouter(prefix="/settings", tags=["settings"])


def _enrich_settings_response(payload: AppSettingsPayload) -> dict:
    state = get_state()
    thr, mode, override_active = state.get_effective_threshold()
    live_cost_thr = None
    live_cost_val = None
    if state.active_artifact and not state.active_artifact["metadata"].get("is_unsupervised"):
        curve = state.active_artifact.get("evaluation", {}).get("threshold_curve") or []
        if curve:
            recomp = recompute_cost_from_curve(
                curve,
                fp_review_cost=payload.fp_review_cost,
                fn_cost_mode=payload.fn_cost_mode,
                fn_loss_multiplier=payload.fn_loss_multiplier,
                fixed_fn_cost=payload.fixed_fn_cost,
            )
            live_cost_thr = recomp["cost_optimal_threshold"]
            live_cost_val = recomp["cost_optimal_value"]

    return {
        **payload.model_dump(),
        "effective_threshold": thr,
        "effective_threshold_mode": mode,
        "manual_threshold_override_active": override_active,
        "live_cost_optimal_threshold": live_cost_thr,
        "live_cost_optimal_value": live_cost_val,
        "cost_disclaimer": (
            "Transaction Amount is used as a configurable proxy for fraud loss, not confirmed loss or USD."
        ),
    }


@router.get("")
def get_app_settings():
    state = get_state()
    return _enrich_settings_response(state.app_settings)


@router.put("")
def update_app_settings(payload: AppSettingsPayload):
    state = get_state()
    # Keep current active_model_id if caller omitted it.
    if payload.active_model_id is None and state.active_model_id is not None:
        payload = payload.model_copy(update={"active_model_id": state.active_model_id})
    saved = state.save_app_settings(payload)
    return _enrich_settings_response(saved)
