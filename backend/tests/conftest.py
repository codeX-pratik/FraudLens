"""Shared pytest fixtures using a clearly labeled synthetic/rebalanced test dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.schema import FEATURE_COLUMNS, TARGET_COLUMN


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Rebalanced synthetic dataset (400 rows, 40 fraud) strictly for unit tests."""
    rng = np.random.default_rng(42)
    n_legit = 360
    n_fraud = 40
    n_total = n_legit + n_fraud

    times = np.sort(rng.uniform(0, 172800, size=n_total))
    data: dict[str, np.ndarray] = {"Time": times}

    # Inject a realistic fraud signal on V14, V10, V12, V4 for meaningful model tests.
    y = np.zeros(n_total, dtype=int)
    fraud_idx = rng.choice(n_total, size=n_fraud, replace=False)
    y[fraud_idx] = 1

    for i in range(1, 29):
        vals = rng.normal(0.0, 1.0, size=n_total)
        if i == 14:
            vals[fraud_idx] -= 4.5
        elif i == 10:
            vals[fraud_idx] -= 3.2
        elif i == 12:
            vals[fraud_idx] -= 2.8
        elif i == 4:
            vals[fraud_idx] += 2.6
        data[f"V{i}"] = vals

    amounts = rng.lognormal(mean=3.5, sigma=1.1, size=n_total).round(2)
    amounts[fraud_idx] = (amounts[fraud_idx] * 1.4).round(2)
    data["Amount"] = amounts
    data[TARGET_COLUMN] = y

    df = pd.DataFrame(data)[FEATURE_COLUMNS + [TARGET_COLUMN]]
    return df


@pytest.fixture
def synthetic_df_with_issues(synthetic_df: pd.DataFrame) -> pd.DataFrame:
    """Synthetic dataset with quoted Class values, NaN, and exact legit + fraud duplicates."""
    df = synthetic_df.copy()
    legit_row = df[df[TARGET_COLUMN] == 0].iloc[[0]].copy()
    fraud_row = df[df[TARGET_COLUMN] == 1].iloc[[0]].copy()
    df = pd.concat([df, legit_row, fraud_row], ignore_index=True)
    df.loc[5, "V3"] = np.nan
    df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(lambda v: f'"{int(v)}"')
    return df
