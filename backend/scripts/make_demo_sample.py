"""Generate a natural-prevalence preview CSV from dataset/creditcard.csv.

Strictly for Dataset Explorer previews when the full CSV is absent.
Never used to report full-dataset model evaluation metrics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "dataset" / "creditcard.csv"
DEFAULT_OUTPUT = BACKEND_DIR / "data" / "demo_sample.csv"
DEFAULT_META = BACKEND_DIR / "data" / "demo_sample_meta.json"


def generate_demo_sample(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    meta_path: Path = DEFAULT_META,
    n_rows: int = 2000,
    seed: int = 42,
) -> dict:
    if not input_path.exists():
        raise FileNotFoundError(f"Full dataset not found at {input_path}")

    df = pd.read_csv(input_path)
    df["Class"] = df["Class"].astype(str).str.strip('"').astype(int)

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_rows, random_state=seed)
    idx, _ = next(splitter.split(df, df["Class"]))
    sample = df.iloc[idx].sort_values("Time").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_path, index=False)

    fraud_count = int(sample["Class"].sum())
    meta = {
        "source_file": input_path.name,
        "rows": int(len(sample)),
        "legitimate_count": int(len(sample) - fraud_count),
        "fraud_count": fraud_count,
        "fraud_rate": round(fraud_count / len(sample), 6),
        "full_dataset_rows": int(len(df)),
        "full_dataset_fraud_count": int(df["Class"].sum()),
        "full_dataset_fraud_rate": round(float(df["Class"].mean()), 6),
        "synthetic_prior": False,
        "preview_only": True,
        "note": (
            "Natural-prevalence stratified preview sample strictly for UI preview "
            "when the full dataset is absent. Do not use for full-dataset evaluation."
        ),
        "random_seed": seed,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    result = generate_demo_sample()
    print(json.dumps(result, indent=2))
    sys.exit(0)
