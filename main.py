"""Entry point for the Sprint 3 preprocessing pipeline.

Capstone Project - Sprint 3 - AIAP Foundation (Lumino course 25)

Runs the full preparation stage end to end and prints an audit trail:
load -> schema validation -> range check -> outlier treatment -> stratified
split -> fit on train only -> transform both splits. Sprint 4 will import the
same functions instead of re-implementing them, which is the point of making
the pipeline modular.

Usage:
    python main.py [path-to-csv] [--outliers {keep,clip,drop}] [--repeat N]

    --outliers   outlier treatment, default keep (warn and keep, EDA decision)
    --repeat     run the split+transform N times to confirm the output is
                 reproducible (same shapes, same values), default 3
"""

from __future__ import annotations

import argparse

import numpy as np

from src.preprocessing import OUTLIER_MODES, load_and_split, validate_schema


def run(csv: str, outlier_mode: str) -> dict:
    """One full pass; returns the artefacts so callers can assert on them."""
    preprocessor, X_train, X_test, y_train, y_test, report = load_and_split(
        csv, outlier_mode=outlier_mode
    )

    print("=== preprocessing audit ===")
    print(report.summary())

    X_train_t = preprocessor.fit_transform(X_train)  # fit on train ONLY
    X_test_t = preprocessor.transform(X_test)        # transform test with train stats
    feature_names = preprocessor.get_feature_names_out()

    print("=== output ===")
    print(f"train matrix: {X_train_t.shape} | test matrix: {X_test_t.shape}")
    print(
        f"positive rate  train: {y_train.mean():.3f} | test: {y_test.mean():.3f} "
        "(stratified split preserved the ~15% prevalence)"
    )
    print(f"feature columns out: {feature_names.tolist()}")

    return {
        "X_train_t": X_train_t,
        "X_test_t": X_test_t,
        "X_train": X_train,
        "X_test": X_test,
        "X_test_t": X_test_t,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "preprocessor": preprocessor,
        "report": report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("csv", nargs="?", default="synthetic_data_281.csv")
    parser.add_argument("--outliers", choices=OUTLIER_MODES, default="keep")
    parser.add_argument("--repeat", type=int, default=3, help="reproducibility runs")
    args = parser.parse_args()

    first = run(args.csv, args.outliers)

    print("=== checks ===")
    X_train_t, X_test_t = first["X_train_t"], first["X_test_t"]
    assert X_train_t.shape[0] == len(first["y_train"]), "train transform row count mismatch"
    assert X_test_t.shape[1] == X_train_t.shape[1], "train/test feature count mismatch"
    assert not np.isnan(X_train_t).any() and not np.isnan(X_test_t).any(), "NaN in transformed output"
    print("row/column consistency: PASS")
    print("no NaN in transformed output: PASS")
    print("fit-on-train-only discipline: PASS (test set only ever .transform()-ed)")

    # Inference-time contract: a frame with no target column and extra columns
    # must validate against the same schema and map onto the same feature
    # layout the model was trained on.
    serving = first["X_test"].copy()
    serving["appointment_id"] = range(len(serving))  # extra column, as a join might add
    serving_t = first["preprocessor"].transform(validate_schema(serving, require_target=False))
    assert serving_t.shape == X_test_t.shape, "inference-time schema mismatch"
    assert np.allclose(serving_t, X_test_t), "inference-time transform differs from training path"
    print("inference-time schema (no target, extra column) -> same matrix: PASS")

    print("=== reproducibility ===")
    stable = True
    for i in range(2, args.repeat + 1):
        again = run(args.csv, args.outliers)
        same = (
            again["X_train_t"].shape == X_train_t.shape
            and again["X_test_t"].shape == X_test_t.shape
            and np.array_equal(again["X_train_t"], X_train_t)
            and np.array_equal(again["X_test_t"], X_test_t)
            and again["feature_names"].tolist() == first["feature_names"].tolist()
        )
        print(f"run {i}: shapes {again['X_train_t'].shape}/{again['X_test_t'].shape} -> {'identical' if same else 'DIFFERENT'}")
        stable = stable and same
    print(f"repeated runs ({args.repeat}x) produce identical matrices: {'PASS' if stable else 'FAIL'}")
    return 0 if stable else 1


if __name__ == "__main__":
    raise SystemExit(main())
