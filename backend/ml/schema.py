"""Canonical 30-feature schema validation and dataset summary computation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = (
    ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
)
TARGET_COLUMN: str = "Class"
CANONICAL_COLUMNS: list[str] = FEATURE_COLUMNS + [TARGET_COLUMN]


class SchemaValidationError(ValueError):
    """Raised when an uploaded CSV or dataframe violates the FraudLens schema."""

    def __init__(self, message: str, code: str = "SCHEMA_ERROR", details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}


def _clean_target_series(series: pd.Series) -> pd.Series:
    """Safely cast Class column values from quoted strings ('\"0\"'/'\"1\"') or numerics to int."""
    if series.isna().any():
        raise SchemaValidationError(
            "Target column 'Class' contains missing values.",
            code="INVALID_TARGET",
            details={"missing_count": int(series.isna().sum())},
        )
    cleaned = series.astype(str).str.strip().str.strip('"').str.strip("'")
    try:
        numeric = pd.to_numeric(cleaned, errors="raise")
    except Exception as exc:
        raise SchemaValidationError(
            "Target column 'Class' must contain only 0 or 1 values.",
            code="INVALID_TARGET",
        ) from exc

    if not np.all(np.isfinite(numeric.to_numpy(dtype=float))):
        raise SchemaValidationError(
            "Target column 'Class' contains non-finite values.",
            code="INVALID_TARGET",
        )
    ints = numeric.astype(int)
    if not ((ints == numeric).all() and set(ints.unique()).issubset({0, 1})):
        raise SchemaValidationError(
            "Target column 'Class' must contain strictly binary values {0, 1}.",
            code="INVALID_TARGET",
            details={"found_values": sorted(str(v) for v in numeric.unique()[:10])},
        )
    return ints


def validate_dataframe(df: pd.DataFrame, require_target: bool = False) -> pd.DataFrame:
    """Validate and normalize a transaction dataframe against the canonical schema.

    Raises SchemaValidationError for empty dataframes, missing columns,
    non-numeric features, or invalid target values.
    """
    if df is None or df.empty:
        raise SchemaValidationError("CSV file contains no data rows.", code="EMPTY_DATASET")

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise SchemaValidationError(
            f"Missing required feature columns: {', '.join(missing_features)}",
            code="MISSING_COLUMNS",
            details={"missing_columns": missing_features},
        )

    if require_target and TARGET_COLUMN not in df.columns:
        raise SchemaValidationError(
            f"Missing required target column: '{TARGET_COLUMN}'.",
            code="MISSING_TARGET",
            details={"missing_columns": [TARGET_COLUMN]},
        )

    non_numeric_cols: list[str] = []
    for col in FEATURE_COLUMNS:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            df[col] = pd.to_numeric(series, errors="coerce").astype(float)
            continue
        cleaned = series.astype(str).str.strip().str.strip('"').str.strip("'")
        # Preserve genuine blanks / NaNs while rejecting arbitrary text.
        is_blank = series.isna() | cleaned.isin(["", "nan", "NaN", "None", "null"])
        converted = pd.to_numeric(cleaned.mask(is_blank, np.nan), errors="coerce")
        invalid_mask = (~is_blank) & converted.isna()
        if invalid_mask.any():
            non_numeric_cols.append(col)
        else:
            df[col] = converted.astype(float)

    if non_numeric_cols:
        raise SchemaValidationError(
            f"Non-numeric values found in feature columns: {', '.join(non_numeric_cols)}",
            code="NON_NUMERIC_COLUMNS",
            details={"non_numeric_columns": non_numeric_cols},
        )

    # Replace inf/-inf in numeric columns with NaN so SimpleImputer handles them cleanly.
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    keep_cols = list(FEATURE_COLUMNS)
    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = _clean_target_series(df[TARGET_COLUMN])
        keep_cols.append(TARGET_COLUMN)

    return df[keep_cols]


def validate_csv_file(
    path: Path,
    require_target: bool = False,
    chunksize: int = 50000,
) -> dict[str, Any]:
    """Stream-validate a CSV file in chunks without loading it all into memory."""
    if not path.exists() or path.stat().st_size == 0:
        raise SchemaValidationError("Uploaded CSV file is empty.", code="EMPTY_DATASET")

    row_count = 0
    has_target = False
    columns: list[str] = []

    try:
        with pd.read_csv(path, chunksize=chunksize) as reader:
            for chunk in reader:
                validated = validate_dataframe(chunk, require_target=require_target)
                if not columns:
                    columns = list(validated.columns)
                    has_target = TARGET_COLUMN in validated.columns
                row_count += len(validated)
    except SchemaValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise SchemaValidationError("Uploaded CSV file is empty.", code="EMPTY_DATASET") from exc
    except Exception as exc:
        raise SchemaValidationError(
            f"Unable to parse CSV file: {exc}",
            code="PARSE_ERROR",
        ) from exc

    if row_count == 0:
        raise SchemaValidationError("CSV file contains no data rows.", code="EMPTY_DATASET")

    return {"row_count": row_count, "columns": columns, "has_target": has_target}


def compute_dataset_hash(df: pd.DataFrame) -> str:
    """Compute a stable short SHA-256 fingerprint for dataset compatibility grouping."""
    hasher = hashlib.sha256()
    hasher.update(",".join(df.columns).encode("utf-8"))
    hasher.update(str(len(df)).encode("utf-8"))
    # Hash summary bytes + head/tail rows for speed on 284k rows.
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            col_vals = df[col].fillna(0.0).to_numpy(dtype=np.float64)
            hasher.update(f"{col}:{col_vals.sum():.4f}:{col_vals.mean():.6f}".encode("utf-8"))
    if TARGET_COLUMN in df.columns:
        hasher.update(f"Class:{int(df[TARGET_COLUMN].sum())}".encode("utf-8"))
    return hasher.hexdigest()[:12]


def _histogram(series: pd.Series, bins: int = 20) -> list[dict[str, Any]]:
    clean = series.dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return []
    counts, edges = np.histogram(clean, bins=bins)
    return [
        {
            "bin_start": round(float(edges[i]), 4),
            "bin_end": round(float(edges[i + 1]), 4),
            "label": f"{edges[i]:.1f}–{edges[i + 1]:.1f}",
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]


def compute_dataset_summary(
    df: pd.DataFrame,
    dataset_source: str,
    preview_only: bool = False,
    synthetic_prior: bool = False,
) -> dict[str, Any]:
    """Compute comprehensive exploratory summary statistics from validated dataframe."""
    validated = validate_dataframe(df, require_target=False)
    has_target = TARGET_COLUMN in validated.columns
    total_rows = int(len(validated))

    missing_by_col = {
        col: int(cnt) for col, cnt in validated.isna().sum().items() if int(cnt) > 0
    }
    total_missing = int(sum(missing_by_col.values()))

    dup_mask = validated.duplicated(keep="first")
    duplicate_rows = int(dup_mask.sum())
    fraud_duplicates = int(validated.loc[dup_mask, TARGET_COLUMN].sum()) if has_target else 0

    fraud_count = int(validated[TARGET_COLUMN].sum()) if has_target else None
    legit_count = int(total_rows - fraud_count) if fraud_count is not None else None
    fraud_pct = round((fraud_count / total_rows) * 100.0, 4) if fraud_count is not None else None

    amount = validated["Amount"].dropna()
    amount_stats = {
        "min": round(float(amount.min()), 4) if len(amount) else 0.0,
        "max": round(float(amount.max()), 4) if len(amount) else 0.0,
        "mean": round(float(amount.mean()), 4) if len(amount) else 0.0,
        "median": round(float(amount.median()), 4) if len(amount) else 0.0,
        "std": round(float(amount.std(ddof=0)), 4) if len(amount) else 0.0,
        "p95": round(float(np.percentile(amount, 95)), 4) if len(amount) else 0.0,
        "p99": round(float(np.percentile(amount, 99)), 4) if len(amount) else 0.0,
    }

    amount_stats_by_class: dict[str, dict[str, float]] = {}
    if has_target:
        for label, key in [(0, "legitimate"), (1, "fraud")]:
            sub = validated.loc[validated[TARGET_COLUMN] == label, "Amount"].dropna()
            amount_stats_by_class[key] = {
                "mean": round(float(sub.mean()), 4) if len(sub) else 0.0,
                "median": round(float(sub.median()), 4) if len(sub) else 0.0,
                "max": round(float(sub.max()), 4) if len(sub) else 0.0,
                "sum": round(float(sub.sum()), 2) if len(sub) else 0.0,
            }

    # Log-clipped histogram for visual clarity on skewed amounts (<= p99).
    p99 = amount_stats["p99"] if amount_stats["p99"] > 0 else amount_stats["max"]
    amount_hist = _histogram(amount.clip(upper=p99), bins=20) if len(amount) else []

    # Elapsed-time distribution binned evenly across observed Time range.
    time_series = validated["Time"].dropna()
    time_bins: list[dict[str, Any]] = []
    if len(time_series):
        counts, edges = np.histogram(time_series.to_numpy(dtype=float), bins=24)
        fraud_counts = np.zeros(len(counts), dtype=int)
        if has_target:
            fraud_times = validated.loc[validated[TARGET_COLUMN] == 1, "Time"].dropna().to_numpy(dtype=float)
            if len(fraud_times):
                fraud_counts, _ = np.histogram(fraud_times, bins=edges)
        for i in range(len(counts)):
            start_h = edges[i] / 3600.0
            end_h = edges[i + 1] / 3600.0
            time_bins.append(
                {
                    "bin_start_sec": round(float(edges[i]), 1),
                    "bin_end_sec": round(float(edges[i + 1]), 1),
                    "label": f"{start_h:.0f}–{end_h:.0f}h",
                    "total_count": int(counts[i]),
                    "fraud_count": int(fraud_counts[i]),
                }
            )

    correlations: list[dict[str, Any]] = []
    if has_target and validated[TARGET_COLUMN].nunique() > 1:
        corr_series = validated[FEATURE_COLUMNS].corrwith(validated[TARGET_COLUMN]).dropna()
        top_corr = corr_series.reindex(corr_series.abs().sort_values(ascending=False).index).head(15)
        correlations = [
            {"feature": str(feat), "correlation": round(float(val), 5)}
            for feat, val in top_corr.items()
        ]

    preview_rows = (
        validated.head(25)
        .replace({np.nan: None})
        .to_dict(orient="records")
    )

    return {
        "dataset_source": dataset_source,
        "dataset_hash": compute_dataset_hash(validated),
        "preview_only": preview_only,
        "synthetic_prior": synthetic_prior,
        "has_target": has_target,
        "total_rows": total_rows,
        "feature_count": len(FEATURE_COLUMNS),
        "fraud_count": fraud_count,
        "legitimate_count": legit_count,
        "fraud_percentage": fraud_pct,
        "missing_values_total": total_missing,
        "missing_by_column": missing_by_col,
        "duplicate_rows": duplicate_rows,
        "fraud_duplicates": fraud_duplicates,
        "amount_stats": amount_stats,
        "amount_stats_by_class": amount_stats_by_class,
        "amount_histogram": amount_hist,
        "time_distribution": time_bins,
        "time_note": (
            "Time represents elapsed seconds from the first transaction in the dataset, "
            "not clock time or hour of day."
        ),
        "top_correlations": correlations,
        "sample_rows": preview_rows,
    }
