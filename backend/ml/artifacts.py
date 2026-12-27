"""Versioned Joblib/JSON artifact persistence and production packager."""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        json.dump(data, tmp, indent=2)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def _atomic_write_joblib(path: Path, obj: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
    joblib.dump(obj, tmp_path, compress=3)
    tmp_path.replace(path)
    return int(path.stat().st_size)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_run(
    artifacts_dir: Path,
    run_id: str,
    run_manifest: dict[str, Any],
    models_bundle: dict[str, dict[str, Any]],
    max_runs: int = 5,
    sample_presets: dict[str, Any] | None = None,
) -> Path:
    """Persist a complete versioned training run atomically and prune old runs."""
    runs_dir = artifacts_dir / "runs"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    saved_models: list[str] = []
    for model_key, bundle in models_bundle.items():
        model_dir = run_dir / model_key
        model_dir.mkdir(parents=True, exist_ok=True)

        pipe_bytes = _atomic_write_joblib(model_dir / "pipeline.joblib", bundle["pipeline"])
        base_pipe_bytes = 0
        if bundle.get("base_pipeline") is not None and bundle["base_pipeline"] is not bundle["pipeline"]:
            base_pipe_bytes = _atomic_write_joblib(model_dir / "base_pipeline.joblib", bundle["base_pipeline"])

        meta = {**bundle["metadata"], "artifact_size_kb": round((pipe_bytes + base_pipe_bytes) / 1024.0, 2)}
        eval_data = {**bundle["evaluation"], "artifact_size_kb": meta["artifact_size_kb"]}

        _atomic_write_json(model_dir / "metadata.json", meta)
        _atomic_write_json(model_dir / "evaluation.json", eval_data)

        if bundle.get("shap_global") is not None:
            _atomic_write_json(model_dir / "shap_global.json", bundle["shap_global"])
        if bundle.get("background_sample") is not None:
            _atomic_write_joblib(model_dir / "background_sample.joblib", bundle["background_sample"])
        if bundle.get("reference_quantiles") is not None:
            _atomic_write_json(model_dir / "reference_quantiles.json", bundle["reference_quantiles"])
        if bundle.get("reference_sample") is not None:
            _atomic_write_json(model_dir / "reference_sample.json", bundle["reference_sample"])

        saved_models.append(meta["model_id"])

    manifest = {
        **run_manifest,
        "run_id": run_id,
        "saved_models": saved_models,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(run_dir / "run_manifest.json", manifest)

    if sample_presets is not None:
        _atomic_write_json(artifacts_dir / "sample_presets.json", sample_presets)

    prune_old_runs(runs_dir, max_runs=max_runs)
    return run_dir


def prune_old_runs(runs_dir: Path, max_runs: int = 5) -> list[str]:
    """Delete oldest run directories beyond max_runs, returning deleted run IDs."""
    if not runs_dir.exists():
        return []
    run_dirs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir() and (d / "run_manifest.json").exists()],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    removed: list[str] = []
    for old_dir in run_dirs[max_runs:]:
        shutil.rmtree(old_dir, ignore_errors=True)
        removed.append(old_dir.name)
    return removed


def _find_model_dir(artifacts_dir: Path, model_id: str) -> Path | None:
    """Locate model dir from model_id formatted as '<run_id>::<model_key>' or 'production::<model_key>'."""
    if "::" in model_id:
        run_id, model_key = model_id.split("::", 1)
        if run_id == "production":
            prod_dir = artifacts_dir / "production"
            if (prod_dir / "metadata.json").exists():
                return prod_dir
            return None
        candidate = artifacts_dir / "runs" / run_id / model_key
        if (candidate / "metadata.json").exists():
            return candidate
        # Fallback to production bundle when runs/ is absent (e.g. Render deployment).
        prod_dir = artifacts_dir / "production"
        prod_meta = _read_json(prod_dir / "metadata.json")
        if prod_meta and prod_meta.get("model_id") == model_id:
            return prod_dir
        return None

    # Fallback: check production bundle first, then newest run containing model_key.
    prod_meta = _read_json(artifacts_dir / "production" / "metadata.json")
    if prod_meta and prod_meta.get("model_id") == model_id:
        return artifacts_dir / "production"
    for item in list_models(artifacts_dir):
        if item["model_id"] == model_id:
            return _find_model_dir(artifacts_dir, item["model_id"])
    return None


def list_models(artifacts_dir: Path) -> list[dict[str, Any]]:
    """List metadata for all retained models across runs (plus production bundle if present)."""
    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    runs_dir = artifacts_dir / "runs"
    if runs_dir.exists():
        run_dirs = sorted(
            [d for d in runs_dir.iterdir() if d.is_dir() and (d / "run_manifest.json").exists()],
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        for run_dir in run_dirs:
            for model_dir in sorted(run_dir.iterdir()):
                meta_path = model_dir / "metadata.json"
                if model_dir.is_dir() and meta_path.exists():
                    meta = _read_json(meta_path)
                    if meta and meta.get("model_id") not in seen_ids:
                        seen_ids.add(meta["model_id"])
                        results.append(meta)

    prod_meta = _read_json(artifacts_dir / "production" / "metadata.json")
    if prod_meta and prod_meta.get("model_id") not in seen_ids:
        results.append(prod_meta)

    return results


def load_model_artifact(artifacts_dir: Path, model_id: str) -> dict[str, Any]:
    """Load a single model artifact bundle into RAM for serving and explanations."""
    model_dir = _find_model_dir(artifacts_dir, model_id)
    if model_dir is None:
        raise FileNotFoundError(f"Model artifact '{model_id}' not found.")

    pipeline = joblib.load(model_dir / "pipeline.joblib")
    base_path = model_dir / "base_pipeline.joblib"
    base_pipeline = joblib.load(base_path) if base_path.exists() else pipeline
    bg_path = model_dir / "background_sample.joblib"
    background_sample = joblib.load(bg_path) if bg_path.exists() else None

    return {
        "model_dir": str(model_dir),
        "pipeline": pipeline,
        "base_pipeline": base_pipeline,
        "background_sample": background_sample,
        "metadata": _read_json(model_dir / "metadata.json", {}),
        "evaluation": _read_json(model_dir / "evaluation.json", {}),
        "shap_global": _read_json(model_dir / "shap_global.json"),
        "reference_quantiles": _read_json(model_dir / "reference_quantiles.json"),
        "reference_sample": _read_json(model_dir / "reference_sample.json"),
    }


def get_evaluation_groups(
    artifacts_dir: Path,
    active_model_id: str | None = None,
    group_id: str | None = None,
) -> dict[str, Any]:
    """Group evaluations by (dataset_hash, split_strategy, duplicate_mode) so comparisons stay honest."""
    groups: dict[str, dict[str, Any]] = {}

    runs_dir = artifacts_dir / "runs"
    if runs_dir.exists():
        run_dirs = sorted(
            [d for d in runs_dir.iterdir() if d.is_dir() and (d / "run_manifest.json").exists()],
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        for run_dir in run_dirs:
            manifest = _read_json(run_dir / "run_manifest.json", {})
            gid = f"{manifest.get('dataset_hash', 'unknown')}|{manifest.get('split_strategy', 'stratified')}|{manifest.get('duplicate_mode', 'audit_only')}"
            if gid not in groups:
                groups[gid] = {
                    "group_id": gid,
                    "dataset_source": manifest.get("dataset_source", "unknown"),
                    "dataset_hash": manifest.get("dataset_hash", "unknown"),
                    "split_strategy": manifest.get("split_strategy", "stratified"),
                    "duplicate_mode": manifest.get("duplicate_mode", "audit_only"),
                    "dataset_rows": manifest.get("dataset_rows", 0),
                    "supervised_models": [],
                    "unsupervised_models": [],
                }
            for model_dir in sorted(run_dir.iterdir()):
                meta_path = model_dir / "metadata.json"
                eval_path = model_dir / "evaluation.json"
                if not (model_dir.is_dir() and meta_path.exists() and eval_path.exists()):
                    continue
                meta = _read_json(meta_path, {})
                eval_data = _read_json(eval_path, {})
                entry = {
                    **meta,
                    "evaluation": eval_data,
                    "is_active": meta.get("model_id") == active_model_id,
                }
                if meta.get("is_unsupervised"):
                    groups[gid]["unsupervised_models"].append(entry)
                else:
                    groups[gid]["supervised_models"].append(entry)

    # Fallback to compact benchmarks.json inside production bundle (for Render with no runs/).
    if not groups:
        bench_path = artifacts_dir / "production" / "benchmarks.json"
        bench = _read_json(bench_path)
        if bench and bench.get("group"):
            g = bench["group"]
            for entry in g.get("supervised_models", []) + g.get("unsupervised_models", []):
                entry["is_active"] = entry.get("model_id") == active_model_id
            groups[g["group_id"]] = g

    # Sort supervised models inside each group by Average Precision (AP) descending.
    for g in groups.values():
        g["supervised_models"].sort(
            key=lambda m: m["evaluation"].get("average_precision", 0.0),
            reverse=True,
        )

    group_list = list(groups.values())
    if not group_list:
        return {"groups": [], "selected_group": None}

    selected = None
    if group_id:
        selected = next((g for g in group_list if g["group_id"] == group_id), None)
    if selected is None and active_model_id:
        selected = next(
            (
                g
                for g in group_list
                if any(
                    m["model_id"] == active_model_id
                    for m in g["supervised_models"] + g["unsupervised_models"]
                )
            ),
            None,
        )
    if selected is None:
        selected = group_list[0]

    summary_groups = [
        {
            "group_id": g["group_id"],
            "dataset_source": g["dataset_source"],
            "dataset_hash": g["dataset_hash"],
            "split_strategy": g["split_strategy"],
            "duplicate_mode": g["duplicate_mode"],
            "dataset_rows": g["dataset_rows"],
            "model_count": len(g["supervised_models"]) + len(g["unsupervised_models"]),
        }
        for g in group_list
    ]
    return {"groups": summary_groups, "selected_group": selected}


def package_production_bundle(
    artifacts_dir: Path,
    model_id: str,
    production_dir: Path | None = None,
) -> dict[str, Any]:
    """Export a compact inference-only bundle for Render deployment."""
    src_dir = _find_model_dir(artifacts_dir, model_id)
    if src_dir is None:
        raise FileNotFoundError(f"Model artifact '{model_id}' not found.")

    dest = production_dir or (artifacts_dir / "production")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    keep_files = [
        "pipeline.joblib",
        "base_pipeline.joblib",
        "background_sample.joblib",
        "metadata.json",
        "evaluation.json",
        "shap_global.json",
        "reference_quantiles.json",
        "reference_sample.json",
    ]
    copied: dict[str, int] = {}
    total_bytes = 0
    for name in keep_files:
        src = src_dir / name
        if src.exists():
            shutil.copy2(src, dest / name)
            sz = int((dest / name).stat().st_size)
            copied[name] = sz
            total_bytes += sz

    # Record canonical production id separately while retaining original metadata fields.
    meta = _read_json(dest / "metadata.json", {})
    meta["production_packaged_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(dest / "metadata.json", meta)

    # Also save JSON-only benchmark comparison for all compatible models (no extra .joblib binaries)
    # so Landing Page & Model Laboratory stay populated on Render without artifacts/runs/.
    eval_groups = get_evaluation_groups(artifacts_dir, active_model_id=model_id)
    selected_group = eval_groups.get("selected_group")
    if selected_group is not None:
        bench_path = dest / "benchmarks.json"
        _atomic_write_json(bench_path, {"group": selected_group})
        sz = int(bench_path.stat().st_size)
        copied["benchmarks.json"] = sz
        total_bytes += sz

    report = {
        "model_id": model_id,
        "production_dir": str(dest),
        "files": {k: round(v / 1024.0, 2) for k, v in copied.items()},
        "total_size_kb": round(total_bytes / 1024.0, 2),
        "total_size_mb": round(total_bytes / (1024.0 * 1024.0), 3),
    }
    _atomic_write_json(dest / "bundle_report.json", report)
    return report
