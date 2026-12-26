"""Model evaluation and compatible-group comparison endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.core.state import get_state
from ml.artifacts import get_evaluation_groups
from ml.evaluator import recompute_cost_from_curve

router = APIRouter(prefix="/evaluate", tags=["evaluate"])


@router.get("")
def get_evaluations(group_id: str | None = Query(default=None)):
    state = get_state()
    data = get_evaluation_groups(
        state.settings.artifacts_dir,
        active_model_id=state.active_model_id,
        group_id=group_id,
    )
    selected = data.get("selected_group")
    if not selected:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "No trained model evaluations found yet.",
                "code": "NO_EVALUATIONS",
            },
        )

    # Recompute cost-optimal thresholds live from current unit-neutral Settings assumptions.
    s = state.app_settings
    for model in selected["supervised_models"]:
        ev = model.get("evaluation", {})
        curve = ev.get("threshold_curve") or []
        if curve:
            recomp = recompute_cost_from_curve(
                curve,
                fp_review_cost=s.fp_review_cost,
                fn_cost_mode=s.fn_cost_mode,
                fn_loss_multiplier=s.fn_loss_multiplier,
                fixed_fn_cost=s.fixed_fn_cost,
            )
            ev["threshold_curve"] = recomp["curve"]
            ev["live_cost_optimal_threshold"] = recomp["cost_optimal_threshold"]
            ev["live_cost_optimal_value"] = recomp["cost_optimal_value"]

    return {
        **data,
        "cost_assumptions": {
            "amount_unit_label": s.amount_unit_label,
            "fp_review_cost": s.fp_review_cost,
            "fn_cost_mode": s.fn_cost_mode,
            "fn_loss_multiplier": s.fn_loss_multiplier,
            "fixed_fn_cost": s.fixed_fn_cost,
            "note": (
                "Transaction Amount is used as a configurable proxy for fraud loss "
                "and is not confirmed loss or USD."
            ),
        },
        "metric_note": (
            "Average Precision (AP) uses step-function precision integration; "
            "trapezoidal PR-AUC uses linear interpolation between PR points."
        ),
    }
