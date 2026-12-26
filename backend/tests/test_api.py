"""End-to-end FastAPI route tests covering cold start, uploads, training, predict, explain, eval, monitoring."""

from __future__ import annotations

import io
import time

import pandas as pd
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.state import reset_state
from app.main import create_app
from ml.schema import FEATURE_COLUMNS


def _make_test_settings(tmp_path) -> Settings:
    return Settings(
        backend_dir=tmp_path,
        project_root=tmp_path,
        dataset_path=tmp_path / "missing_full.csv",
        demo_sample_path=tmp_path / "missing_demo.csv",
        demo_presets_path=tmp_path / "demo_presets.json",
        artifacts_dir=tmp_path / "artifacts",
        runs_dir=tmp_path / "artifacts" / "runs",
        production_dir=tmp_path / "artifacts" / "production",
        uploads_dir=tmp_path / "artifacts" / "uploads",
        exports_dir=tmp_path / "artifacts" / "exports",
        settings_file=tmp_path / "artifacts" / "settings.json",
        dataset_cache_file=tmp_path / "artifacts" / "dataset_summary.json",
        max_upload_mb=1,
        max_runs=5,
        max_batch_files=3,
        cors_origins=["http://localhost:3000"],
        random_seed=42,
        default_model_key="xgboost",
        model_artifact_url=None,
    )


def test_full_api_lifecycle(tmp_path, synthetic_df: pd.DataFrame):
    cfg = _make_test_settings(tmp_path)
    reset_state(cfg)
    app = create_app()

    sample_tx = {col: float(synthetic_df.iloc[0][col]) for col in FEATURE_COLUMNS}

    with TestClient(app) as client:
        # 1. Health & cold-start 503 when no model loaded.
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is False

        r = client.post("/api/predict", json={"transaction": sample_tx})
        assert r.status_code == 503
        r = client.post("/api/explain", json={"transaction": sample_tx})
        assert r.status_code == 503

        # 2. Upload validation errors (empty 400, missing col 422, oversized 413).
        r = client.post(
            "/api/dataset/upload",
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        assert r.status_code == 400

        bad_buf = io.BytesIO()
        synthetic_df.drop(columns=["V14"]).to_csv(bad_buf, index=False)
        r = client.post(
            "/api/dataset/upload",
            files={"file": ("bad.csv", bad_buf.getvalue(), "text/csv")},
        )
        assert r.status_code == 422

        big_bytes = b"a" * (cfg.max_upload_bytes + 1024)
        r = client.post(
            "/api/dataset/upload",
            files={"file": ("big.csv", big_bytes, "text/csv")},
        )
        assert r.status_code == 413

        # 3. Valid CSV upload & summary.
        good_buf = io.BytesIO()
        synthetic_df.to_csv(good_buf, index=False)
        r = client.post(
            "/api/dataset/upload",
            files={"file": ("synth.csv", good_buf.getvalue(), "text/csv")},
        )
        assert r.status_code == 200
        assert r.json()["total_rows"] == len(synthetic_df)

        r = client.get("/api/dataset/summary")
        assert r.status_code == 200
        assert r.json()["fraud_count"] == 40

        # 4. Background training job (202 -> poll -> completed, auto_promote).
        r = client.post(
            "/api/models/train",
            json={
                "models": ["logistic_regression", "xgboost", "isolation_forest"],
                "dataset_source": "uploaded",
                "cv_folds": 2,
                "calibrate": True,
                "auto_promote": True,
            },
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]

        for _ in range(120):
            jr = client.get(f"/api/models/train/{job_id}")
            assert jr.status_code == 200
            status = jr.json()["status"]
            if status in ("completed", "failed"):
                break
            time.sleep(0.1)
        assert status == "completed", jr.json()

        # 5. Models, health, samples.
        assert client.get("/api/health").json()["model_loaded"] is True
        models_resp = client.get("/api/models").json()
        assert models_resp["count"] == 3
        samples_resp = client.get("/api/dataset/samples")
        assert samples_resp.status_code == 200
        assert "fraud" in samples_resp.json()["presets"]

        # 6. Single prediction + SHAP explanation.
        pred_resp = client.post("/api/predict", json={"transaction": sample_tx})
        assert pred_resp.status_code == 200
        pdata = pred_resp.json()
        assert "fraud_probability" in pdata
        assert pdata["is_calibrated"] is True
        assert pdata["latency_ms"] >= 0

        exp_resp = client.post("/api/explain", json={"transaction": sample_tx})
        assert exp_resp.status_code == 200
        edata = exp_resp.json()
        assert len(edata["contributions"]) > 0
        assert edata["calibrated_probability"] is not None
        assert "does not prove causation" in edata["disclaimer"].lower()

        assert client.get("/api/explain/global").status_code == 200

        # 7. Batch prediction + downloadable CSV.
        batch_buf = io.BytesIO()
        synthetic_df[FEATURE_COLUMNS].head(40).to_csv(batch_buf, index=False)
        br = client.post(
            "/api/predict/batch",
            files={"file": ("batch.csv", batch_buf.getvalue(), "text/csv")},
        )
        assert br.status_code == 200
        bdata = br.json()
        assert bdata["total_processed"] == 40
        assert bdata["drift_snapshot"]["status"] == "ok"

        dl = client.get(bdata["download_url"])
        assert dl.status_code == 200
        dl_df = pd.read_csv(io.BytesIO(dl.content))
        assert "fraud_probability" in dl_df.columns
        assert "risk_category" in dl_df.columns

        # 8. Evaluate (AP + trapezoidal PR-AUC + separate unsupervised section).
        ev = client.get("/api/evaluate")
        assert ev.status_code == 200
        sel = ev.json()["selected_group"]
        assert len(sel["supervised_models"]) == 2
        assert len(sel["unsupervised_models"]) == 1
        assert "average_precision" in sel["supervised_models"][0]["evaluation"]
        assert "pr_auc_trapezoid" in sel["supervised_models"][0]["evaluation"]

        # 9. Monitoring (honest ground_truth_available: false).
        mon = client.get("/api/monitoring")
        assert mon.status_code == 200
        mdata = mon.json()
        assert mdata["ground_truth_available"] is False
        assert mdata["prediction_totals"]["total"] == 41

        # 10. Settings update with unit-neutral cost assumptions & live threshold recomputation.
        sr = client.put(
            "/api/settings",
            json={
                "threshold_mode": "cost_optimal",
                "amount_unit_label": "EUR",
                "fp_review_cost": 25.0,
                "fn_cost_mode": "fixed",
                "fixed_fn_cost": 200.0,
            },
        )
        assert sr.status_code == 200
        assert sr.json()["amount_unit_label"] == "EUR"
        assert sr.json()["effective_threshold_mode"] == "cost_optimal"
