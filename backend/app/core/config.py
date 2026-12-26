"""Environment-driven configuration for the FraudLens backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent

try:
    from dotenv import load_dotenv

    _env_file = BACKEND_DIR / ".env"
    if _env_file.exists():
        load_dotenv(_env_file, override=False)
except ImportError:
    pass


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw:
        return ["http://localhost:3000", "http://127.0.0.1:3000"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    backend_dir: Path
    project_root: Path
    dataset_path: Path
    demo_sample_path: Path
    demo_presets_path: Path
    artifacts_dir: Path
    runs_dir: Path
    production_dir: Path
    uploads_dir: Path
    exports_dir: Path
    settings_file: Path
    dataset_cache_file: Path
    max_upload_mb: int
    max_runs: int
    max_batch_files: int
    cors_origins: list[str]
    random_seed: int
    default_model_key: str
    model_artifact_url: str | None

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime Settings resolved relative to backend/."""
    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", str(BACKEND_DIR / "artifacts"))).resolve()
    dataset_default = PROJECT_ROOT / "dataset" / "creditcard.csv"
    dataset_path = Path(os.getenv("DATASET_PATH", str(dataset_default))).resolve()
    data_dir = BACKEND_DIR / "data"

    return Settings(
        backend_dir=BACKEND_DIR,
        project_root=PROJECT_ROOT,
        dataset_path=dataset_path,
        demo_sample_path=data_dir / "demo_sample.csv",
        demo_presets_path=data_dir / "demo_presets.json",
        artifacts_dir=artifacts_dir,
        runs_dir=artifacts_dir / "runs",
        production_dir=artifacts_dir / "production",
        uploads_dir=artifacts_dir / "uploads",
        exports_dir=artifacts_dir / "exports",
        settings_file=artifacts_dir / "settings.json",
        dataset_cache_file=artifacts_dir / "dataset_summary.json",
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "50")),
        max_runs=int(os.getenv("MAX_RUNS", "5")),
        max_batch_files=int(os.getenv("MAX_BATCH_FILES", "10")),
        cors_origins=_parse_cors_origins(os.getenv("CORS_ORIGINS")),
        random_seed=int(os.getenv("RANDOM_SEED", "42")),
        default_model_key=os.getenv("DEFAULT_MODEL_KEY", "xgboost"),
        model_artifact_url=os.getenv("MODEL_ARTIFACT_URL") or None,
    )
