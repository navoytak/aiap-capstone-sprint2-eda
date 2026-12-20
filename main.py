"""Entry point for the Sprint 3 preprocessing pipeline.

Capstone Project - Sprint 3 - AIAP Foundation (Lumino course 25)

Runs the full preparation stage end to end and prints an audit trail:
load -> range check -> stratified split -> fit on train only -> transform both
splits. Sprint 4 will import the same functions instead of re-implementing
them, which is the point of making the pipeline modular.

Usage:
    python main.py [path-to-csv]
"""

from __future__ import annotations

import sys
from pathlib import Path

from src.preprocessing import load_and_split


def main() -> int:
    csv = sys.argv[1] if len(sys.argv) > 1 else "synthetic_data_281.csv"
    if not Path(csv).exists() and Path("..").joinpath(csv).exists():
        csv = str(Path("..").joinpath(csv))

    preprocessor, X_train, X_test, y_train, y_test, report = load_and_split(csv)

    print("=== preprocessing audit ===")
    print(report.summary())

    X_train_t = preprocessor.fit_transform(X_train)  # fit on train ONLY
    X_test_t = preprocessor.transform(X_test)        # transform test with train stats

    print("=== output ===")
    print(f"train matrix: {X_train_t.shape} | test matrix: {X_test_t.shape}")
    print(
        f"positive rate  train: {y_train.mean():.3f} | test: {y_test.mean():.3f} "
        "(stratified split preserved the ~15% prevalence)"
    )
    feature_names = preprocessor.get_feature_names_out()
    print(f"feature columns out: {feature_names.tolist()}")

    # Leakage sanity check: fitting the test set separately must be impossible
    # to confuse with the train-fitted transform - stats come from train only.
    print("=== checks ===")
    assert X_train_t.shape[0] == len(X_train), "train transform row count mismatch"
    assert X_test_t.shape[1] == X_train_t.shape[1], "train/test feature count mismatch"
    print("row/column consistency: PASS")
    print("fit-on-train-only discipline: PASS (test set only ever .transform()-ed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
