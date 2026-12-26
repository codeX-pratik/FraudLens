"""Thread-safe in-memory application state for database-free FraudLens serving."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
import uuid
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import Settings, get_settings
from app.schemas.common import AppSettingsPayload
from ml.artifacts import list_models, load_model_artifact
from ml.evaluator import recompute_cost_from_curve
from ml.schema import FEATURE_COLUMNS, compute_dataset_summary


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AppState:
    """Holds the single active model in RAM, job registry, ring buffers, and JSON settings."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.lock = threading.RLock()
        self.started_at = time.monotonic()

        # Single active model in RAM for 512 MB cloud safety.
        self.active_artifact: dict[str, Any] | None = None
        self.active_model_id: str | None = None

        # Runtime settings (persisted to artifacts/settings.json).
        self.app_settings = self._load_app_settings()

        # Dataset cache & upload tracking.
        self.active_dataset_path: Path | None = None
        self.active_dataset_source: str | None = None
        self.active_dataset_preview_only: bool = False
        self.dataset_summary: dict[str, Any] | None = None

        # Rolling in-memory prediction activity & latency ring buffers (max 500).
        self.recent_predictions: deque[dict[str, Any]] = deque(maxlen=500)
        self.recent_features: deque[dict[str, float]] = deque(maxlen=500)
        self.recent_latencies_ms: deque[float] = deque(maxlen=500)
        self.total_predictions_count: int = 0
        self.total_fraud_predicted: int = 0
        self.total_legit_predicted: int = 0
        self.latest_batch_drift: dict[str, Any] | None = None

        # Single concurrent background training job executor.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fraudlens-train")
        self.jobs: dict[str, dict[str, Any]] = {}
        self.running_job_id: str | None = None

        # Ephemeral batch CSV export metadata.
        self.batch_exports: dict[str, Path] = {}

        # Ensure artifact folders exist.
        for d in [
            self.settings.artifacts_dir,
            self.settings.runs_dir,
            self.settings.uploads_dir,
            self.settings.exports_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    def _load_app_settings(self) -> AppSettingsPayload:
        path = self.settings.settings_file
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                return AppSettingsPayload.model_validate(raw)
            except Exception:
                pass
        return AppSettingsPayload()

    def save_app_settings(self, payload: AppSettingsPayload) -> AppSettingsPayload:
        with self.lock:
            self.app_settings = payload
            self.settings.settings_file.parent.mkdir(parents=True, exist_ok=True)
            self.settings.settings_file.write_text(
                json.dumps(payload.model_dump(), indent=2), encoding="utf-8"
            )
            return self.app_settings

    def _maybe_download_production_bundle(self) -> None:
        """Download a compact production bundle zip if MODEL_ARTIFACT_URL is set and no artifact exists."""
        url = self.settings.model_artifact_url
        prod_meta = self.settings.production_dir / "metadata.json"
        if not url or prod_meta.exists():
            return
        try:
            self.settings.production_dir.mkdir(parents=True, exist_ok=True)
            tmp_zip = self.settings.artifacts_dir / "production_bundle.zip"
            urllib.request.urlretrieve(url, tmp_zip)
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                zf.extractall(self.settings.production_dir)
            tmp_zip.unlink(missing_ok=True)
        except Exception:
            pass

    def startup_load(self) -> None:
        """Load dataset summary cache and a single trained model artifact on startup."""
        self._maybe_download_production_bundle()

        # Load cached dataset summary if present; else detect full CSV or natural-prevalence preview CSV.
        if self.settings.dataset_cache_file.exists():
            try:
                self.dataset_summary = json.loads(
                    self.settings.dataset_cache_file.read_text(encoding="utf-8")
                )
                self.active_dataset_source = self.dataset_summary.get("dataset_source")
                self.active_dataset_preview_only = bool(self.dataset_summary.get("preview_only", False))
            except Exception:
                self.dataset_summary = None

        if self.settings.dataset_path.exists():
            self.active_dataset_path = self.settings.dataset_path
            if self.dataset_summary is None:
                self.active_dataset_source = self.settings.dataset_path.name
                self.active_dataset_preview_only = False
        elif self.settings.demo_sample_path.exists():
            self.active_dataset_path = self.settings.demo_sample_path
            if self.dataset_summary is None:
                df = pd.read_csv(self.settings.demo_sample_path)
                self.dataset_summary = compute_dataset_summary(
                    df,
                    dataset_source="demo_sample.csv",
                    preview_only=True,
                    synthetic_prior=False,
                )
                self.active_dataset_source = "demo_sample.csv"
                self.active_dataset_preview_only = True

        # Pick active model: saved setting -> default_model_key -> production bundle -> newest available.
        models = list_models(self.settings.artifacts_dir)
        target_id = self.app_settings.active_model_id
        available_ids = [m["model_id"] for m in models]

        if target_id not in available_ids:
            # Prefer xgboost in newest run.
            preferred = next(
                (m["model_id"] for m in models if m.get("model_key") == self.settings.default_model_key),
                None,
            )
            target_id = preferred or (available_ids[0] if available_ids else None)

        if target_id:
            try:
                self.set_active_model(target_id)
            except Exception:
                self.active_artifact = None
                self.active_model_id = None

    def set_active_model(self, model_id: str) -> dict[str, Any]:
        artifact = load_model_artifact(self.settings.artifacts_dir, model_id)
        with self.lock:
            self.active_artifact = artifact
            self.active_model_id = artifact["metadata"].get("model_id", model_id)
            updated = self.app_settings.model_copy(update={"active_model_id": self.active_model_id})
            self.save_app_settings(updated)
            return artifact["metadata"]

    def get_effective_threshold(self) -> tuple[float, str, bool]:
        """Resolve active decision threshold using Settings precedence."""
        if self.active_artifact is None:
            return 0.5, "default", False
        meta = self.active_artifact["metadata"]
        ev = self.active_artifact.get("evaluation", {})
        if meta.get("is_unsupervised"):
            norm = meta.get("anomaly_normalization", {})
            return float(norm.get("cutoff_normalized", 0.99)), "contamination", False

        mode = self.app_settings.threshold_mode
        if mode == "manual" and self.app_settings.decision_threshold_override is not None:
            return float(self.app_settings.decision_threshold_override), "manual", True

        if mode == "cost_optimal":
            curve = ev.get("threshold_curve") or []
            if curve:
                recomp = recompute_cost_from_curve(
                    curve,
                    fp_review_cost=self.app_settings.fp_review_cost,
                    fn_cost_mode=self.app_settings.fn_cost_mode,
                    fn_loss_multiplier=self.app_settings.fn_loss_multiplier,
                    fixed_fn_cost=self.app_settings.fixed_fn_cost,
                )
                return float(recomp["cost_optimal_threshold"]), "cost_optimal", False
            return float(meta.get("cost_optimal_threshold", 0.5)), "cost_optimal", False

        return float(meta.get("f1_optimal_threshold", 0.5)), "f1_optimal", False

    def classify_risk(self, score: float, is_unsupervised: bool) -> str:
        if is_unsupervised and self.active_artifact:
            norm = self.active_artifact["metadata"].get("anomaly_normalization", {})
            if score >= float(norm.get("tier_p997", 0.99)):
                return "SEVERE"
            if score >= float(norm.get("tier_p99", 0.95)):
                return "ANOMALOUS"
            if score >= float(norm.get("tier_p95", 0.80)):
                return "ELEVATED"
            return "NORMAL"

        if score >= self.app_settings.risk_high_max:
            return "CRITICAL"
        if score >= self.app_settings.risk_medium_max:
            return "HIGH"
        if score >= self.app_settings.risk_low_max:
            return "MEDIUM"
        return "LOW"

    def score_dataframe(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
        """Score a validated dataframe with the single active model. Returns (scores, preds, latency_ms)."""
        if self.active_artifact is None:
            raise RuntimeError("No trained model artifact is currently loaded.")
        artifact = self.active_artifact
        pipe = artifact["pipeline"]
        meta = artifact["metadata"]
        X_in = df[FEATURE_COLUMNS]

        t0 = time.perf_counter()
        if meta.get("is_unsupervised"):
            raw = -pipe.decision_function(X_in)
            norm = meta["anomaly_normalization"]
            denom = max(float(norm["p_high"]) - float(norm["p_low"]), 1e-9)
            scores = np.clip((raw - float(norm["p_low"])) / denom, 0.0, 1.0)
            preds = (raw >= float(norm["cutoff_raw"])).astype(int)
        else:
            scores = np.clip(pipe.predict_proba(X_in)[:, 1], 0.0, 1.0)
            thr, _, _ = self.get_effective_threshold()
            preds = (scores >= thr).astype(int)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return scores, preds, latency_ms

    def record_prediction(
        self,
        features: dict[str, float],
        score: float,
        prediction: int,
        risk_category: str,
        latency_ms: float,
        model_id: str,
        score_type: str,
    ) -> dict[str, Any]:
        with self.lock:
            self.total_predictions_count += 1
            if prediction == 1:
                self.total_fraud_predicted += 1
            else:
                self.total_legit_predicted += 1
            self.recent_latencies_ms.append(float(latency_ms))
            self.recent_features.append(features)
            entry = {
                "prediction_id": uuid.uuid4().hex[:12],
                "timestamp": _now_iso(),
                "amount": round(float(features.get("Amount", 0.0)), 4),
                "time_sec": round(float(features.get("Time", 0.0)), 1),
                "score": round(float(score), 5),
                "score_type": score_type,
                "prediction": int(prediction),
                "risk_category": risk_category,
                "model_id": model_id,
                "latency_ms": round(float(latency_ms), 3),
            }
            self.recent_predictions.appendleft(entry)
            return entry

    def register_batch_export(self, path: Path) -> str:
        with self.lock:
            download_id = uuid.uuid4().hex[:16]
            self.batch_exports[download_id] = path
            # Enforce MAX_BATCH_FILES retention.
            while len(self.batch_exports) > self.settings.max_batch_files:
                oldest_id = next(iter(self.batch_exports))
                old_path = self.batch_exports.pop(oldest_id)
                old_path.unlink(missing_ok=True)
            return download_id

    def get_batch_export(self, download_id: str) -> Path | None:
        with self.lock:
            p = self.batch_exports.get(download_id)
            if p and p.exists():
                return p
            return None

    def get_dataset_summary_or_compute(self) -> dict[str, Any] | None:
        if self.dataset_summary is not None:
            return self.dataset_summary
        if self.active_dataset_path and self.active_dataset_path.exists():
            df = pd.read_csv(self.active_dataset_path)
            is_preview = self.active_dataset_path == self.settings.demo_sample_path
            summary = compute_dataset_summary(
                df,
                dataset_source=self.active_dataset_path.name,
                preview_only=is_preview,
                synthetic_prior=False,
            )
            self.set_dataset_summary(summary)
            return summary
        return None

    def set_dataset_summary(self, summary: dict[str, Any]) -> None:
        with self.lock:
            self.dataset_summary = summary
            self.active_dataset_source = summary.get("dataset_source")
            self.active_dataset_preview_only = bool(summary.get("preview_only", False))
            self.settings.dataset_cache_file.write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )

    def create_job(self, req_dict: dict[str, Any]) -> str:
        with self.lock:
            if self.running_job_id is not None:
                raise RuntimeError("A training job is already running.")
            job_id = f"job_{uuid.uuid4().hex[:10]}"
            self.jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "stage": "queued",
                "progress_pct": 0,
                "message": "Queued training job",
                "request": req_dict,
                "logs": [],
                "result": None,
                "error": None,
                "created_at": _now_iso(),
                "finished_at": None,
                "elapsed_sec": 0.0,
            }
            self.running_job_id = job_id
            return job_id

    def update_job(self, job_id: str, **updates: Any) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return
            if "log" in updates:
                job["logs"].append({"ts": _now_iso(), "msg": updates.pop("log")})
                if len(job["logs"]) > 50:
                    job["logs"] = job["logs"][-50:]
            job.update(updates)
            if updates.get("status") in ("completed", "failed"):
                job["finished_at"] = _now_iso()
                if self.running_job_id == job_id:
                    self.running_job_id = None

    def uptime_sec(self) -> float:
        return round(time.monotonic() - self.started_at, 2)


_STATE: AppState | None = None


def get_state() -> AppState:
    global _STATE
    if _STATE is None:
        _STATE = AppState()
    return _STATE


def reset_state(settings: Settings | None = None) -> AppState:
    global _STATE
    _STATE = AppState(settings=settings)
    return _STATE
