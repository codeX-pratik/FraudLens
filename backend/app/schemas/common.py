"""Pydantic v2 request and response schemas for the FraudLens API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ml.models import MODEL_KEYS


class TransactionFeatures(BaseModel):
    """Canonical 30-feature credit card transaction schema."""

    model_config = ConfigDict(extra="ignore")

    Time: float = Field(..., description="Elapsed seconds from first transaction (not clock time)")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0, description="Transaction amount in dataset currency units")

    def to_feature_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.model_dump().items()}


class PredictRequest(BaseModel):
    transaction: TransactionFeatures


class PredictResponse(BaseModel):
    prediction_id: str
    score: float
    fraud_probability: float | None = None
    anomaly_score: float | None = None
    score_type: Literal["calibrated_probability", "uncalibrated_probability", "anomaly_score"]
    is_calibrated: bool
    is_unsupervised: bool
    prediction: int
    prediction_label: Literal["legitimate", "fraud", "anomalous", "normal"]
    risk_category: str
    threshold_used: float
    threshold_mode: str
    manual_threshold_override_active: bool = False
    model_id: str
    model_key: str
    model_name: str
    latency_ms: float
    timestamp: str
    notice: str | None = None


class TrainRequest(BaseModel):
    models: list[str] = Field(default_factory=lambda: list(MODEL_KEYS), min_length=1)
    dataset_source: Literal["default", "uploaded"] = "default"
    split_strategy: Literal["stratified", "chronological"] = "stratified"
    duplicate_mode: Literal["audit_only", "remove_exact"] = "audit_only"
    imbalance: Literal["class_weight", "smote", "none"] = "class_weight"
    cv_folds: int = Field(default=3, ge=2, le=5)
    tune: bool = False
    n_iter: int = Field(default=6, ge=2, le=20)
    calibrate: bool = True
    use_log_amount: bool = False
    use_time_cycle: bool = False
    auto_promote: bool = False

    @model_validator(mode="after")
    def validate_model_keys(self) -> "TrainRequest":
        invalid = [m for m in self.models if m not in MODEL_KEYS]
        if invalid:
            raise ValueError(f"Invalid model keys: {invalid}. Allowed: {MODEL_KEYS}")
        return self


class SetActiveModelRequest(BaseModel):
    model_id: str


class AppSettingsPayload(BaseModel):
    """Persisted JSON settings (unit-neutral cost assumptions & thresholds)."""

    threshold_mode: Literal["f1_optimal", "cost_optimal", "manual"] = "f1_optimal"
    decision_threshold_override: float | None = Field(default=None, ge=0.0, le=1.0)
    risk_low_max: float = Field(default=0.20, ge=0.0, le=1.0)
    risk_medium_max: float = Field(default=0.50, ge=0.0, le=1.0)
    risk_high_max: float = Field(default=0.80, ge=0.0, le=1.0)
    amount_unit_label: str = Field(default="units", min_length=1, max_length=16)
    fp_review_cost: float = Field(default=10.0, ge=0.0)
    fn_cost_mode: Literal["transaction_amount", "fixed"] = "transaction_amount"
    fn_loss_multiplier: float = Field(default=1.0, ge=0.0)
    fixed_fn_cost: float = Field(default=150.0, ge=0.0)
    active_model_id: str | None = None

    @model_validator(mode="after")
    def validate_cutoffs(self) -> "AppSettingsPayload":
        if not (self.risk_low_max < self.risk_medium_max < self.risk_high_max):
            raise ValueError("Risk cutoffs must satisfy risk_low_max < risk_medium_max < risk_high_max.")
        if self.threshold_mode == "manual" and self.decision_threshold_override is None:
            raise ValueError("decision_threshold_override is required when threshold_mode='manual'.")
        return self


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    active_model_id: str | None
    active_model_name: str | None
    is_unsupervised: bool | None
    dataset_source: str | None
    dataset_preview_only: bool
    uptime_sec: float
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    error: str
    code: str
    details: dict[str, Any] = Field(default_factory=dict)
