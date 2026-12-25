"""Automated tests for the Sprint 3 preprocessing module.

Run from the repository root:

    python -m pytest tests -q

Covers the edge cases named in the Sprint 3 evaluation report: introduced
missing values, unseen categories at inference time, missing files, missing
columns, duplicate columns, wrong dtypes, no NaN in transformed output, and
reproducibility of the split and the transform.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    EXPECTED_COLUMNS,
    NUMERIC_FEATURES,
    RANGE_CHECKS,
    SchemaError,
    build_pipeline,
    load_and_split,
    load_raw,
    treat_outliers,
    validate_schema,
)

CSV = "synthetic_data_281.csv"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def df() -> pd.DataFrame:
    return load_raw(CSV)


@pytest.fixture(scope="session")
def fitted(df):
    """A train-fitted preprocessor plus its held-out split."""
    pre, X_train, X_test, y_train, y_test, _ = load_and_split(CSV)
    return pre, X_train, X_test, y_train, y_test


def _dirty(frame: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Punch a missing value into every column (target excepted)."""
    rng = np.random.default_rng(seed)
    out = frame.copy().reset_index(drop=True)
    for col in out.columns:
        if col != "diabetes_diagnosis":
            out.loc[rng.integers(0, len(out)), col] = np.nan
    return out


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------
class TestSchema:
    def test_valid_frame_passes(self, df):
        assert list(validate_schema(df).columns) == list(EXPECTED_COLUMNS)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_raw(tmp_path / "nope.csv")

    def test_missing_feature_column_raises(self, df):
        broken = df.drop(columns=["bmi"])
        with pytest.raises(SchemaError, match="bmi"):
            validate_schema(broken)

    def test_missing_target_column_raises(self, df):
        with pytest.raises(SchemaError, match="diabetes_diagnosis"):
            validate_schema(df.drop(columns=["diabetes_diagnosis"]))

    def test_duplicate_column_raises(self, df):
        duped = pd.concat([df, df[["age"]]], axis=1)
        with pytest.raises(SchemaError, match="duplicate"):
            validate_schema(duped)

    def test_non_numeric_in_numeric_column_raises(self, df):
        broken = df.copy()
        broken["bmi"] = broken["bmi"].astype(object)
        broken.loc[0, "bmi"] = "not-a-number"
        with pytest.raises(SchemaError, match="non-numeric"):
            validate_schema(broken)

    def test_numeric_stored_as_text_is_coerced(self, df):
        texty = df.copy()
        texty["age"] = texty["age"].astype(str)
        out = validate_schema(texty)
        assert out["age"].dtype == float
        assert np.array_equal(out["age"].to_numpy(), df["age"].to_numpy(dtype=float))

    def test_unknown_target_label_raises(self, df):
        broken = df.copy()
        broken.loc[0, "diabetes_diagnosis"] = "Maybe"
        with pytest.raises(SchemaError, match="Maybe"):
            validate_schema(broken)

    def test_missing_target_value_raises(self, df):
        broken = df.copy()
        broken.loc[0, "diabetes_diagnosis"] = np.nan
        with pytest.raises(SchemaError, match="missing"):
            validate_schema(broken)

    def test_empty_frame_raises(self, df):
        with pytest.raises(SchemaError, match="empty"):
            validate_schema(df.iloc[0:0])

    def test_extra_columns_are_dropped(self, df):
        padded = df.copy()
        padded["patient_id"] = range(len(padded))
        assert "patient_id" not in validate_schema(padded).columns

    def test_inference_frame_without_target(self, df):
        features = df.drop(columns=["diabetes_diagnosis"])
        out = validate_schema(features, require_target=False)
        assert list(out.columns) == list(EXPECTED_COLUMNS[:-1])

    def test_inference_frame_must_still_carry_target_when_required(self, df):
        with pytest.raises(SchemaError, match="diabetes_diagnosis"):
            validate_schema(df.drop(columns=["diabetes_diagnosis"]))

    def test_allow_missing_false_rejects_gaps(self, df):
        broken = df.copy()
        broken.loc[0, "bmi"] = np.nan
        with pytest.raises(SchemaError, match="missing"):
            validate_schema(broken, allow_missing=False)

    def test_not_a_dataframe_raises(self):
        with pytest.raises(SchemaError, match="DataFrame"):
            validate_schema([1, 2, 3])

    # parametrised over every feature, so a typo in any one of them is caught
    @pytest.mark.parametrize("col", [c for c in EXPECTED_COLUMNS])
    def test_each_column_is_required(self, df, col):
        with pytest.raises(SchemaError):
            validate_schema(df.drop(columns=[col]))


# ---------------------------------------------------------------------------
# Missing values and unseen categories
# ---------------------------------------------------------------------------
class TestRobustness:
    def test_missing_values_are_imputed_no_nan(self, df):
        dirty = _dirty(df)
        pre, *_ = build_pipeline(dirty)
        out = pre.fit_transform(dirty.drop(columns=["diabetes_diagnosis"]))
        assert not np.isnan(out).any()
        assert out.shape == (len(dirty), 7)

    def test_unseen_category_is_encoded_as_all_zero(self, fitted, df):
        pre, X_train, *_ = fitted
        assert pre.fit_transform(X_train).shape[1] == 7
        serving = X_train.head(3).copy()
        serving["family_history_of_diabetes"] = "Unknown"
        with pytest.warns(UserWarning, match="Unknown"):
            validated = validate_schema(serving, require_target=False)
        out = pre.transform(validated)
        assert not np.isnan(out).any()
        assert (out[:, -1] == 0).all(), "unseen level must not become the positive class"

    def test_all_missing_categorical_column(self, fitted):
        pre, X_train, *_ = fitted
        serving = X_train.head(5).copy()
        serving["family_history_of_diabetes"] = np.nan
        out = pre.transform(validate_schema(serving, require_target=False))
        assert not np.isnan(out).any()

    def test_missing_categorical_imputed_with_train_mode(self, fitted):
        pre, X_train, *_ = fitted
        serving = X_train.head(5).copy()
        serving["family_history_of_diabetes"] = np.nan
        out = pre.transform(validate_schema(serving, require_target=False))
        train_mode = X_train["family_history_of_diabetes"].mode()[0]
        expected = 1.0 if train_mode == "Present" else 0.0
        assert (out[:, -1] == expected).all()

    def test_single_row_inference(self, fitted):
        pre, X_train, *_ = fitted
        row = validate_schema(X_train.head(1), require_target=False)
        assert pre.transform(row).shape == (1, 7)

    def test_no_nan_on_clean_data(self, fitted):
        pre, X_train, X_test, *_ = fitted
        assert not np.isnan(pre.transform(X_test)).any()


# ---------------------------------------------------------------------------
# Outlier treatment
# ---------------------------------------------------------------------------
class TestOutliers:
    def _report(self):
        from src.preprocessing import PreprocessingReport

        return PreprocessingReport()

    def test_keep_is_default_and_changes_nothing(self, df):
        rep = self._report()
        out = treat_outliers(df, rep, mode="keep")
        pd.testing.assert_frame_equal(out, df)
        assert rep.outlier_mode == "keep"

    def test_clip_bounds_every_value(self, df):
        rep = self._report()
        out = treat_outliers(df, rep, mode="clip")
        assert rep.outliers_clipped > 0
        for col, (lo, hi) in RANGE_CHECKS.items():
            assert out[col].between(lo, hi).all(), col
        assert len(out) == len(df)

    def test_clip_is_deterministic(self, df):
        a = treat_outliers(df, self._report(), mode="clip")
        b = treat_outliers(df, self._report(), mode="clip")
        pd.testing.assert_frame_equal(a, b)

    def test_drop_removes_only_offending_rows(self, df):
        rep = self._report()
        out = treat_outliers(df, rep, mode="drop")
        assert rep.rows_dropped > 0
        assert len(out) == len(df) - rep.rows_dropped
        for col, (lo, hi) in RANGE_CHECKS.items():
            assert out[col].between(lo, hi).all(), col

    def test_invalid_mode_raises(self, df):
        with pytest.raises(ValueError, match="outlier_mode"):
            treat_outliers(df, self._report(), mode="winsorise")


# ---------------------------------------------------------------------------
# Split, leakage and reproducibility
# ---------------------------------------------------------------------------
class TestSplit:
    def test_shapes_and_prevalence(self, fitted):
        pre, X_train, X_test, y_train, y_test = fitted
        assert len(X_train) + len(X_test) == 1000
        assert abs(y_train.mean() - y_test.mean()) < 0.01
        assert abs(y_train.mean() - 0.15) < 0.01

    def test_split_is_reproducible(self):
        a = load_and_split(CSV)
        b = load_and_split(CSV)
        pd.testing.assert_frame_equal(a[1], b[1])
        pd.testing.assert_frame_equal(a[2], b[2])
        pd.testing.assert_series_equal(a[3], b[3])

    def test_transform_is_reproducible(self, fitted):
        pre, X_train, X_test, *_ = fitted
        pre.fit(X_train)
        first = pre.transform(X_test)
        second = pre.transform(X_test)
        np.testing.assert_array_equal(first, second)

    def test_test_set_is_never_fitted(self, fitted):
        """Scaler statistics must come from the train split only."""
        pre, X_train, X_test, *_ = fitted
        pre.fit(X_train)
        scaler = pre.named_transformers_["num"].named_steps["scale"]
        num = list(NUMERIC_FEATURES)
        np.testing.assert_allclose(scaler.mean_, X_train[num].mean().to_numpy())
        assert not np.allclose(scaler.mean_, X_test[num].mean().to_numpy())

    def test_feature_names_are_stable(self, fitted):
        pre, X_train, *_ = fitted
        pre.fit(X_train)
        assert pre.get_feature_names_out().tolist() == [
            *(f"num__{c}" for c in NUMERIC_FEATURES),
            "cat__family_history_of_diabetes_Present",
        ]

    def test_train_and_test_share_column_count(self, fitted):
        pre, X_train, X_test, *_ = fitted
        pre.fit(X_train)
        assert pre.transform(X_train).shape[1] == pre.transform(X_test).shape[1] == 7

    def test_outlier_mode_flows_through_load_and_split(self):
        pre, X_train, X_test, y_train, y_test, report = load_and_split(CSV, outlier_mode="clip")
        assert report.outliers_clipped > 0
        for col, (lo, hi) in RANGE_CHECKS.items():
            assert X_train[col].between(lo, hi).all()
            assert X_test[col].between(lo, hi).all()

    def test_drop_mode_keeps_split_stratified(self):
        *_, y_train, y_test, report = load_and_split(CSV, outlier_mode="drop")
        assert report.rows_dropped > 0
        assert abs(y_train.mean() - y_test.mean()) < 0.01
