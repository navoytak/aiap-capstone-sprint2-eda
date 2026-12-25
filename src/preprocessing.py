"""Data preprocessing pipeline for the diabetes diagnosis classification project.

Capstone Project - Sprint 3 - AIAP Foundation (Lumino course 25)

Design notes (carried over from the Sprint 2 EDA, repo history has the details):

- The dataset is complete (0 missing, 0 duplicates), so imputation is defensive
  only: the pipeline must survive messier data without code changes.
- ``family_history_of_diabetes`` is binary (Present/Absent) -> encoded 0/1.
- Six numeric features; tree models don't care about scale, but LR/kNN do, so
  standardisation is a pipeline flag, not a hardcoded step.
- ``physical_activity_frequency`` is a standardised latent score (EDA finding),
  not a raw count - it is scaled like the other numerics, nothing special.
- Mild range artefacts exist (9 values outside clinical bounds). The pipeline
  *warns and keeps* them by default (EDA decision); an optional ``outlier_mode``
  gives a reproducible treatment path (clip or drop) for sensitivity analysis.
- The split is stratified: positive prevalence is ~15%, and with ~150 positives
  total an unstratified split could leave the test set badly unrepresentative.
- The input schema is explicit (``EXPECTED_SCHEMA``) and enforced right after
  loading, so a missing, misnamed, duplicated or mistyped column fails with a
  precise message instead of silently producing a different feature matrix.
  Training and inference go through the same ``validate_schema`` call.

Usage:
    from src.preprocessing import build_pipeline, load_and_split
    preprocessor, X_train, X_test, y_train, y_test, report = load_and_split("synthetic_data_281.csv")
    X_train_t = preprocessor.fit_transform(X_train)   # fit on train ONLY
    X_test_t = preprocessor.transform(X_test)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "diabetes_diagnosis"
TARGET_LABELS = ("Negative", "Positive")
POSITIVE_LABEL = "Positive"

# ---------------------------------------------------------------------------
# Explicit input schema. This is the contract the pipeline enforces on every
# frame it receives, at training time and at inference time alike.
# ---------------------------------------------------------------------------
NUMERIC_FEATURES: tuple[str, ...] = (
    "age",
    "bmi",
    "blood_pressure",
    "fasting_glucose_level",
    "cholesterol_level",
    "physical_activity_frequency",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("family_history_of_diabetes",)
CATEGORICAL_LEVELS: dict[str, tuple[str, ...]] = {
    "family_history_of_diabetes": ("Absent", "Present"),
}
EXPECTED_COLUMNS: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES + (TARGET_COL,)

# Clinical plausibility bounds from the project scoping constraints.
RANGE_CHECKS: dict[str, tuple[float, float]] = {
    "age": (18, 100),
    "bmi": (10, 60),
    "blood_pressure": (60, 200),
    "fasting_glucose_level": (50, 300),
    "cholesterol_level": (100, 400),
    "physical_activity_frequency": (-5, 5),
}

OUTLIER_MODES = ("keep", "clip", "drop")


class SchemaError(ValueError):
    """Raised when an input frame does not match ``EXPECTED_COLUMNS``."""


@dataclass
class PreprocessingReport:
    """What the pipeline did, for auditability. main.py prints it."""

    n_rows: int = 0
    n_columns: int = 0
    missing_before: dict[str, int] = field(default_factory=dict)
    range_warnings: list[str] = field(default_factory=list)
    outlier_mode: str = "keep"
    outliers_clipped: int = 0
    rows_dropped: int = 0
    encoded_columns: list[str] = field(default_factory=list)
    scaled_columns: list[str] = field(default_factory=list)
    dropped_columns: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"rows={self.n_rows} columns={self.n_columns}",
            f"missing before imputation: {self.missing_before or 'none'}",
            f"range warnings: {len(self.range_warnings)} (outlier_mode={self.outlier_mode})",
        ]
        lines += [f"  - {w}" for w in self.range_warnings]
        if self.outlier_mode == "clip":
            lines.append(f"values clipped to bounds: {self.outliers_clipped}")
        if self.outlier_mode == "drop":
            lines.append(f"rows dropped as outliers: {self.rows_dropped}")
        lines += [
            f"encoded: {self.encoded_columns or 'none'}",
            f"scaled: {self.scaled_columns or 'none'}",
            f"dropped: {self.dropped_columns or 'none'}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------
def _to_numeric(series: pd.Series, col: str, allow_missing: bool) -> pd.Series:
    """Coerce a column to float, raising ``SchemaError`` on non-numeric junk."""
    converted = pd.to_numeric(series, errors="coerce")
    bad = converted.isna() & series.notna()
    if bad.any():
        sample = series[bad].iloc[0]
        raise SchemaError(
            f"column {col!r} must be numeric, found non-numeric value {sample!r} "
            f"in {int(bad.sum())} row(s)"
        )
    if not allow_missing and converted.isna().any():
        raise SchemaError(f"column {col!r} contains missing values")
    return converted.astype(float)


def validate_schema(
    df: pd.DataFrame,
    require_target: bool = True,
    allow_missing: bool = True,
) -> pd.DataFrame:
    """Validate ``df`` against the expected schema and return a typed copy.

    Checks, in order: frame not empty -> no duplicate column names -> required
    columns present (all features, plus the target when ``require_target``) ->
    numeric columns parse as numbers -> categorical columns hold known levels
    (an unknown level is reported, not rejected: the encoder handles it) ->
    target holds only the two expected labels.

    ``allow_missing=False`` rejects any missing value; the default tolerates
    them because the imputers are there for exactly that.

    Extra columns are dropped so train and inference produce the same matrix.
    """
    if not isinstance(df, pd.DataFrame):
        raise SchemaError(f"expected a pandas DataFrame, got {type(df).__name__}")
    if df.shape[0] == 0:
        raise SchemaError("input frame is empty")
    if df.columns.duplicated().any():
        dupes = df.columns[df.columns.duplicated()].tolist()
        raise SchemaError(f"duplicate column name(s): {dupes}")

    required = list(EXPECTED_COLUMNS) if require_target else list(EXPECTED_COLUMNS[:-1])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(
            f"required column(s) missing: {missing}. expected columns: {list(EXPECTED_COLUMNS)}"
        )

    out = df.loc[:, ~df.columns.duplicated()].copy()

    for col in NUMERIC_FEATURES:
        out[col] = _to_numeric(out[col], col, allow_missing)

    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("object")
        known = CATEGORICAL_LEVELS[col]
        unseen = sorted(set(out[col].dropna().unique()) - set(known))
        if unseen:
            warnings.warn(
                f"column {col!r} has level(s) outside the training schema {unseen}; "
                "they will be encoded as all-zero (handle_unknown='ignore')",
                stacklevel=2,
            )
        if not allow_missing and out[col].isna().any():
            raise SchemaError(f"column {col!r} contains missing values")

    if require_target:
        labels = set(out[TARGET_COL].dropna().unique())
        if not labels <= set(TARGET_LABELS):
            raise SchemaError(
                f"target {TARGET_COL!r} must be one of {list(TARGET_LABELS)}, got {sorted(map(str, labels))}"
            )
        if out[TARGET_COL].isna().any():
            raise SchemaError(f"target {TARGET_COL!r} contains missing values")

    return out.loc[:, list(EXPECTED_COLUMNS)] if require_target else out.loc[:, list(EXPECTED_COLUMNS[:-1])]


# ---------------------------------------------------------------------------
# Loading and target encoding
# ---------------------------------------------------------------------------
def load_raw(path: str | Path, validate: bool = True) -> pd.DataFrame:
    """Read the dataset, failing loudly if the file is absent or off-schema."""
    path = Path(path)
    if not path.exists():
        # Allow running from a sibling sprint folder with the CSV one level up.
        parent = Path(__file__).resolve().parent.parent / path.name
        if parent.exists():
            path = parent
        else:
            raise FileNotFoundError(f"dataset not found at {path}")
    df = pd.read_csv(path)
    return validate_schema(df) if validate else df


def encode_target(y: pd.Series) -> pd.Series:
    """Positive -> 1, Negative -> 0."""
    return (y == POSITIVE_LABEL).astype(int)


# ---------------------------------------------------------------------------
# Outliers
# ---------------------------------------------------------------------------
def range_check(df: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
    """Flag rows outside clinical plausibility bounds.

    Returns the frame unchanged; the report records every offending value.
    """
    for col, (lo, hi) in RANGE_CHECKS.items():
        if col not in df.columns:
            continue
        out = df[(df[col] < lo) | (df[col] > hi)]
        for idx, row in out.iterrows():
            report.range_warnings.append(
                f"row {idx}: {col}={row[col]:.2f} outside [{lo}, {hi}]"
            )
    return df


def treat_outliers(
    df: pd.DataFrame,
    report: PreprocessingReport,
    mode: str = "keep",
) -> pd.DataFrame:
    """Apply the configured outlier treatment after ``range_check``.

    keep (default): values pass through untouched, warnings only.
    clip:           values are clamped to the bound they violate - reproducible
                    because the bounds are fixed constants, not fitted stats.
    drop:           rows with any out-of-range value are removed and counted.
    """
    if mode not in OUTLIER_MODES:
        raise ValueError(f"outlier_mode must be one of {OUTLIER_MODES}, got {mode!r}")
    report.outlier_mode = mode

    if mode == "clip":
        clipped = df.copy()
        n = 0
        for col, (lo, hi) in RANGE_CHECKS.items():
            if col not in clipped.columns:
                continue
            before = clipped[col]
            clipped[col] = before.clip(lower=lo, upper=hi)
            n += int((before != clipped[col]).sum())
        report.outliers_clipped = n
        return clipped

    if mode == "drop":
        mask = pd.Series(False, index=df.index)
        for col, (lo, hi) in RANGE_CHECKS.items():
            if col in df.columns:
                mask |= (df[col] < lo) | (df[col] > hi)
        report.rows_dropped = int(mask.sum())
        return df.loc[~mask]

    return df


# ---------------------------------------------------------------------------
# Pipeline assembly
# ---------------------------------------------------------------------------
def build_pipeline(
    df: pd.DataFrame,
    scale_numeric: bool = True,
) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Assemble the sklearn pipeline that maps raw features -> model-ready matrix.

    Returns (pipeline, numeric_columns, categorical_columns) so callers can
    inspect or reuse the column lists (e.g. for feature-importance plots).
    Column roles are fixed by the schema, not inferred from dtypes, so the
    transformed matrix has the same shape whichever frame is passed in.
    """
    validate_schema(df, require_target=False)

    numeric_steps: list = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    numeric_branch = Pipeline(numeric_steps)
    categorical_branch = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("num", numeric_branch, list(NUMERIC_FEATURES)),
            ("cat", categorical_branch, list(CATEGORICAL_FEATURES)),
        ]
    )
    return preprocessor, list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)


def load_and_split(
    path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
    scale_numeric: bool = True,
    outlier_mode: str = "keep",
):
    """Convenience wrapper: load -> range check -> outlier treatment -> stratified split.

    Returns (preprocessor, X_train, X_test, y_train, y_test, report).
    The preprocessor is NOT fitted - fit it on X_train only (leakage rule from
    the Sprint 1 literature review; Kaufman et al. 2012).
    """
    from sklearn.model_selection import train_test_split

    df = load_raw(path)
    report = PreprocessingReport(n_rows=len(df), n_columns=df.shape[1])
    report.missing_before = df.isna().sum().to_dict()
    report.missing_before = {k: int(v) for k, v in report.missing_before.items() if v > 0}

    range_check(df, report)
    df = treat_outliers(df, report, mode=outlier_mode)

    X = df.drop(columns=[TARGET_COL])
    y = encode_target(df[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    preprocessor, num_cols, cat_cols = build_pipeline(X_train, scale_numeric=scale_numeric)
    report.encoded_columns = cat_cols
    report.scaled_columns = num_cols if scale_numeric else []

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        if report.range_warnings:
            warnings.warn(
                f"{len(report.range_warnings)} value(s) outside clinical ranges "
                f"(outlier_mode={outlier_mode}, see report)",
                stacklevel=2,
            )

    return preprocessor, X_train, X_test, y_train, y_test, report


if __name__ == "__main__":
    # Smoke run: python src/preprocessing.py [path-to-csv] [outlier_mode]
    import sys

    csv = sys.argv[1] if len(sys.argv) > 1 else "synthetic_data_281.csv"
    mode = sys.argv[2] if len(sys.argv) > 2 else "keep"
    pre, Xtr, Xte, ytr, yte, rep = load_and_split(csv, outlier_mode=mode)
    Xtr_t = pre.fit_transform(Xtr)
    Xte_t = pre.transform(Xte)
    print(rep.summary())
    print(f"train matrix: {Xtr_t.shape}, test matrix: {Xte_t.shape}")
    print(f"train positive rate: {ytr.mean():.3f} | test positive rate: {yte.mean():.3f}")
