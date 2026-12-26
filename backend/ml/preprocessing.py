"""Leakage-free preprocessing, duplicate handling modes, and dataset splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from ml.schema import FEATURE_COLUMNS, TARGET_COLUMN

DuplicateMode = Literal["audit_only", "remove_exact"]
SplitStrategy = Literal["stratified", "chronological"]
ELAPSED_CYCLE_SECONDS = 86400.0


@dataclass
class SplitData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    amounts_train: np.ndarray
    amounts_test: np.ndarray
    strategy: SplitStrategy
    duplicate_report: dict


class CreditCardFeatureEngineer(BaseEstimator, TransformerMixin):
    """Optional conservative feature engineering for credit card transactions.

    Defaults to raw Time, V1-V28, and Amount.
    - use_log_amount: appends log_amount = log1p(clip(Amount, 0)).
    - use_time_cycle: appends time_cycle_sin / time_cycle_cos computed over an
      86,400-second elapsed-time cycle (NOT clock time or hour-of-day).
    """

    def __init__(self, use_log_amount: bool = False, use_time_cycle: bool = False):
        self.use_log_amount = use_log_amount
        self.use_time_cycle = use_time_cycle
        self.feature_names_out_: list[str] = []

    def _compute_feature_names(self) -> list[str]:
        cols = list(FEATURE_COLUMNS)
        if self.use_log_amount:
            cols.append("log_amount")
        if self.use_time_cycle:
            cols.extend(["time_cycle_sin", "time_cycle_cos"])
        return cols

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_out_ = self._compute_feature_names()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            out = X[FEATURE_COLUMNS].copy()
        else:
            out = pd.DataFrame(X, columns=FEATURE_COLUMNS)

        if self.use_log_amount:
            amt = out["Amount"].fillna(0.0).clip(lower=0.0)
            out["log_amount"] = np.log1p(amt)

        if self.use_time_cycle:
            t = out["Time"].fillna(0.0)
            angle = 2.0 * np.pi * (np.mod(t, ELAPSED_CYCLE_SECONDS) / ELAPSED_CYCLE_SECONDS)
            out["time_cycle_sin"] = np.sin(angle)
            out["time_cycle_cos"] = np.cos(angle)

        return out[self._compute_feature_names()]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_out_ or self._compute_feature_names(), dtype=object)


def handle_duplicates(
    df: pd.DataFrame,
    mode: DuplicateMode = "audit_only",
) -> tuple[pd.DataFrame, dict]:
    """Audit or remove exact duplicates before train/test splitting.

    - audit_only: preserve every row and report duplicate counts.
    - remove_exact: drop exact duplicate rows and report legit & fraud counts removed.
    """
    if mode not in ("audit_only", "remove_exact"):
        raise ValueError(f"Unsupported duplicate_mode '{mode}'. Expected 'audit_only' or 'remove_exact'.")

    dup_mask = df.duplicated(keep="first")
    total_dups = int(dup_mask.sum())
    has_target = TARGET_COLUMN in df.columns
    fraud_dups = int(df.loc[dup_mask, TARGET_COLUMN].sum()) if has_target else 0
    legit_dups = total_dups - fraud_dups

    if mode == "remove_exact" and total_dups > 0:
        cleaned = df.loc[~dup_mask].reset_index(drop=True)
        removed_total = total_dups
        removed_fraud = fraud_dups
        removed_legit = legit_dups
    else:
        cleaned = df.reset_index(drop=True)
        removed_total = 0
        removed_fraud = 0
        removed_legit = 0

    report = {
        "mode": mode,
        "rows_before": int(len(df)),
        "rows_after": int(len(cleaned)),
        "duplicates_found": total_dups,
        "fraud_duplicates_found": fraud_dups,
        "legitimate_duplicates_found": legit_dups,
        "duplicates_removed": removed_total,
        "fraud_duplicates_removed": removed_fraud,
        "legitimate_duplicates_removed": removed_legit,
    }
    return cleaned, report


def split_dataset(
    df: pd.DataFrame,
    strategy: SplitStrategy = "stratified",
    test_size: float = 0.2,
    seed: int = 42,
    duplicate_mode: DuplicateMode = "audit_only",
) -> SplitData:
    """Apply duplicate handling then split into untouched train/test sets."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Cannot split dataset without target column '{TARGET_COLUMN}'.")

    prepared, dup_report = handle_duplicates(df, mode=duplicate_mode)
    X = prepared[FEATURE_COLUMNS].copy()
    y = prepared[TARGET_COLUMN].astype(int).copy()

    if strategy == "stratified":
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(X, y))
    elif strategy == "chronological":
        order = prepared["Time"].argsort(kind="mergesort").to_numpy()
        cut = int(len(order) * (1.0 - test_size))
        train_idx, test_idx = order[:cut], order[cut:]
    else:
        raise ValueError(f"Unsupported split strategy '{strategy}'. Expected 'stratified' or 'chronological'.")

    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    return SplitData(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        amounts_train=X_train["Amount"].fillna(0.0).to_numpy(dtype=float),
        amounts_test=X_test["Amount"].fillna(0.0).to_numpy(dtype=float),
        strategy=strategy,
        duplicate_report=dup_report,
    )


def build_preprocessor(
    use_log_amount: bool = False,
    use_time_cycle: bool = False,
) -> Pipeline:
    """Construct an unfitted preprocessing pipeline (safe inside CV folds)."""
    return Pipeline(
        steps=[
            (
                "engineer",
                CreditCardFeatureEngineer(
                    use_log_amount=use_log_amount,
                    use_time_cycle=use_time_cycle,
                ),
            ),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )


def get_engineered_feature_names(
    use_log_amount: bool = False,
    use_time_cycle: bool = False,
) -> list[str]:
    """Return ordered column names produced by CreditCardFeatureEngineer."""
    cols = list(FEATURE_COLUMNS)
    if use_log_amount:
        cols.append("log_amount")
    if use_time_cycle:
        cols.extend(["time_cycle_sin", "time_cycle_cos"])
    return cols
