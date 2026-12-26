"""Tests for schema validation, dataset summaries, duplicate modes, and splitting."""

from __future__ import annotations

import pandas as pd
import pytest

from ml.preprocessing import (
    CreditCardFeatureEngineer,
    handle_duplicates,
    split_dataset,
)
from ml.schema import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    SchemaValidationError,
    compute_dataset_summary,
    validate_csv_file,
    validate_dataframe,
)


def test_validate_dataframe_casts_quoted_class(synthetic_df_with_issues: pd.DataFrame):
    validated = validate_dataframe(synthetic_df_with_issues, require_target=True)
    assert list(validated.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert validated[TARGET_COLUMN].dtype.kind in ("i", "u")
    assert set(validated[TARGET_COLUMN].unique()) == {0, 1}
    assert validated["V3"].isna().sum() == 1


def test_validate_dataframe_rejects_missing_columns(synthetic_df: pd.DataFrame):
    broken = synthetic_df.drop(columns=["V14", "Amount"])
    with pytest.raises(SchemaValidationError) as exc:
        validate_dataframe(broken, require_target=False)
    assert exc.value.code == "MISSING_COLUMNS"
    assert "V14" in exc.value.details["missing_columns"]
    assert "Amount" in exc.value.details["missing_columns"]


def test_validate_dataframe_rejects_non_numeric_feature(synthetic_df: pd.DataFrame):
    broken = synthetic_df.copy()
    broken["V5"] = broken["V5"].astype(str)
    broken.loc[2, "V5"] = "not_a_number"
    with pytest.raises(SchemaValidationError) as exc:
        validate_dataframe(broken, require_target=False)
    assert exc.value.code == "NON_NUMERIC_COLUMNS"
    assert "V5" in exc.value.details["non_numeric_columns"]


def test_validate_csv_file_chunked_and_empty(tmp_path, synthetic_df: pd.DataFrame):
    csv_path = tmp_path / "valid.csv"
    synthetic_df.to_csv(csv_path, index=False)
    meta = validate_csv_file(csv_path, require_target=True, chunksize=100)
    assert meta["row_count"] == len(synthetic_df)
    assert meta["has_target"] is True

    empty_path = tmp_path / "empty.csv"
    empty_path.write_text("", encoding="utf-8")
    with pytest.raises(SchemaValidationError) as exc:
        validate_csv_file(empty_path)
    assert exc.value.code == "EMPTY_DATASET"


def test_duplicate_modes_audit_only_vs_remove_exact(synthetic_df_with_issues: pd.DataFrame):
    validated = validate_dataframe(synthetic_df_with_issues, require_target=True)

    kept, audit_report = handle_duplicates(validated, mode="audit_only")
    assert len(kept) == len(validated)
    assert audit_report["duplicates_found"] == 2
    assert audit_report["fraud_duplicates_found"] == 1
    assert audit_report["duplicates_removed"] == 0

    deduped, remove_report = handle_duplicates(validated, mode="remove_exact")
    assert len(deduped) == len(validated) - 2
    assert remove_report["duplicates_removed"] == 2
    assert remove_report["fraud_duplicates_removed"] == 1
    assert remove_report["legitimate_duplicates_removed"] == 1


def test_split_remove_exact_has_no_overlap(synthetic_df_with_issues: pd.DataFrame):
    validated = validate_dataframe(synthetic_df_with_issues, require_target=True)
    split = split_dataset(
        validated, strategy="stratified", test_size=0.2, seed=42, duplicate_mode="remove_exact"
    )
    train_tuples = set(map(tuple, split.X_train.fillna(-999999).round(10).to_numpy()))
    test_tuples = set(map(tuple, split.X_test.fillna(-999999).round(10).to_numpy()))
    assert train_tuples.isdisjoint(test_tuples)
    assert split.duplicate_report["duplicates_removed"] == 2


def test_chronological_split_preserves_time_order(synthetic_df: pd.DataFrame):
    split = split_dataset(synthetic_df, strategy="chronological", test_size=0.2, seed=42)
    assert split.X_train["Time"].max() <= split.X_test["Time"].min()


def test_feature_engineer_conservative_defaults_and_cycle_names(synthetic_df: pd.DataFrame):
    X = synthetic_df[FEATURE_COLUMNS]

    default_eng = CreditCardFeatureEngineer()
    transformed_default = default_eng.fit_transform(X)
    assert list(transformed_default.columns) == FEATURE_COLUMNS
    assert "hour_sin" not in transformed_default.columns
    assert "hour_cos" not in transformed_default.columns

    opt_eng = CreditCardFeatureEngineer(use_log_amount=True, use_time_cycle=True)
    transformed_opt = opt_eng.fit_transform(X)
    assert "log_amount" in transformed_opt.columns
    assert "time_cycle_sin" in transformed_opt.columns
    assert "time_cycle_cos" in transformed_opt.columns
    assert "hour_sin" not in transformed_opt.columns
    assert "hour_cos" not in transformed_opt.columns


def test_compute_dataset_summary_reports_real_counts(synthetic_df_with_issues: pd.DataFrame):
    summary = compute_dataset_summary(synthetic_df_with_issues, dataset_source="test")
    assert summary["total_rows"] == 402
    assert summary["fraud_count"] == 41
    assert summary["legitimate_count"] == 361
    assert summary["duplicate_rows"] == 2
    assert summary["fraud_duplicates"] == 1
    assert summary["missing_values_total"] == 1
    assert "not clock time" in summary["time_note"].lower()
