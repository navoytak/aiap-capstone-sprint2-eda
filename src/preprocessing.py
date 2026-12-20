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
- Mild range artefacts exist (3 records age > 100, 2 glucose < the advertised
  floor). They are plausible values, so the pipeline *warns and keeps* them
  instead of dropping rows - the range check doubles as a data-quality audit.
- The split is stratified: positive prevalence is ~15%, and with ~150 positives
  total an unstratified split could leave the test set badly unrepresentative.

Usage:
    from src.preprocessing import build_pipeline, load_and_split
    X_train, X_test, y_train, y_test = load_and_split("synthetic_data_281.csv")
    pipe = build_pipeline(scale_numeric=True)
    X_train_t = pipe.fit_transform(X_train)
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
POSITIVE_LABEL = "Positive"

# Clinical plausibility bounds from the project scoping constraints.
# Rows outside these ranges are *reported*, not removed (EDA decision).
RANGE_CHECKS: dict[str, tuple[float, float]] = {
    "age": (18, 100),
    "bmi": (10, 60),
    "blood_pressure": (60, 200),
    "fasting_glucose_level": (50, 300),
    "cholesterol_level": (100, 400),
    "physical_activity_frequency": (-5, 5),
}


@dataclass
class PreprocessingReport:
    """What the pipeline did, for auditability. main.py prints it."""

    n_rows: int = 0
    n_columns: int = 0
    missing_before: dict[str, int] = field(default_factory=dict)
    range_warnings: list[str] = field(default_factory=list)
    encoded_columns: list[str] = field(default_factory=list)
    scaled_columns: list[str] = field(default_factory=list)
    dropped_columns: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"rows={self.n_rows} columns={self.n_columns}",
            f"missing before imputation: {self.missing_before or 'none'}",
            f"range warnings: {len(self.range_warnings)}",
        ]
        lines += [f"  - {w}" for w in self.range_warnings]
        lines += [
            f"encoded: {self.encoded_columns or 'none'}",
            f"scaled: {self.scaled_columns or 'none'}",
            f"dropped: {self.dropped_columns or 'none'}",
        ]
        return "\n".join(lines)


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the synthetic dataset, failing loudly if the file is absent."""
    path = Path(path)
    if not path.exists():
        # Allow running from a sibling sprint folder with the CSV one level up.
        parent = Path(__file__).resolve().parent.parent / path.name
        if parent.exists():
            path = parent
        else:
            raise FileNotFoundError(f"dataset not found at {path}")
    df = pd.read_csv(path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"target column {TARGET_COL!r} missing from {path}")
    return df


def encode_target(y: pd.Series) -> pd.Series:
    """Positive -> 1, Negative -> 0."""
    return (y == POSITIVE_LABEL).astype(int)


def range_check(df: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
    """Flag rows outside clinical plausibility bounds; keep them (EDA ruling)."""
    for col, (lo, hi) in RANGE_CHECKS.items():
        if col not in df.columns:
            continue
        out = df[(df[col] < lo) | (df[col] > hi)]
        for idx, row in out.iterrows():
            report.range_warnings.append(
                f"row {idx}: {col}={row[col]:.2f} outside [{lo}, {hi}] (kept)"
            )
    return df


def build_pipeline(df: pd.DataFrame, scale_numeric: bool = True) -> tuple[Pipeline, list[str], list[str]]:
    """Assemble the sklearn Pipeline that maps raw features -> model-ready matrix.

    Returns (pipeline, numeric_columns, categorical_columns) so callers can
    inspect or reuse the column lists (e.g. for feature-importance plots).
    """
    feature_df = df.drop(columns=[TARGET_COL], errors="ignore")
    numeric_cols = feature_df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = feature_df.select_dtypes(exclude=np.number).columns.tolist()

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
            ("num", numeric_branch, numeric_cols),
            ("cat", categorical_branch, categorical_cols),
        ]
    )
    return preprocessor, numeric_cols, categorical_cols


def load_and_split(
    path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
    scale_numeric: bool = True,
):
    """Convenience wrapper: load -> range check -> stratified split.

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
        if not report.range_warnings:
            pass
        else:
            warnings.warn(
                f"{len(report.range_warnings)} value(s) outside clinical ranges (kept, see report)",
                stacklevel=2,
            )

    return preprocessor, X_train, X_test, y_train, y_test, report


if __name__ == "__main__":
    # Smoke run: python src/preprocessing.py [path-to-csv]
    import sys

    csv = sys.argv[1] if len(sys.argv) > 1 else "synthetic_data_281.csv"
    pre, Xtr, Xte, ytr, yte, rep = load_and_split(csv)
    Xtr_t = pre.fit_transform(Xtr)
    Xte_t = pre.transform(Xte)
    print(rep.summary())
    print(f"train matrix: {Xtr_t.shape}, test matrix: {Xte_t.shape}")
    print(f"train positive rate: {ytr.mean():.3f} | test positive rate: {yte.mean():.3f}")
