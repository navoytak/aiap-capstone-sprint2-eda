"""Baseline model development for the diabetes classification task.

Capstone Project - Sprint 4 (pre-work) - AIAP Foundation (Lumino course 25)

Imports the Sprint 3 pipeline instead of re-implementing it, so the train/test
contract is identical across sprints. Every estimator is wrapped together with
the unfitted preprocessor in a single ``Pipeline``; cross-validation therefore
re-fits the preprocessor inside each fold and no test-set statistics leak into
training.

Metric choice follows from the Sprint 2 EDA: the target is 15% positive, so
accuracy is rejected as a headline (85% by predicting the majority alone).
PR-AUC is primary; positive-class recall and F2 are secondary gates because a
missed diabetic (false negative) costs more than a false alarm.

Usage:
    python -m src.model_training [path-to-csv] [--outliers {keep,clip,drop}] [--folds N]

Writes a markdown report of the cross-validation table, the hold-out scores and
the PR/ROC curves to ``reports/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_pipeline, load_and_split

RANDOM_STATE = 42
FOLDS = 5
# Scoring passed to cross_validate. "pr_auc" maps to average precision, the
# trapezoid-free estimator of the area under the precision-recall curve.
SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "accuracy": "accuracy",
}
PRIMARY_METRIC = "pr_auc"


@dataclass(frozen=True)
class ModelSpec:
    """One candidate: a factory for the estimator plus whether it needs scaling."""

    name: str
    make: callable
    scale_numeric: bool = True
    notes: str = ""


def baseline_models() -> list[ModelSpec]:
    """The course's three classifiers (M4 §2.2) plus a chance-level reference.

    Defaults are deliberately untouched: Sprint 5 is the tuning sprint, this
    one establishes what the out-of-box models do.
    """
    return [
        ModelSpec(
            "dummy",
            lambda: DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
            notes="chance reference - the PR-AUC floor equals the prevalence",
        ),
        ModelSpec(
            "logreg",
            lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            notes="linear decision boundary, coefficients readable",
        ),
        ModelSpec(
            "knn",
            lambda: KNeighborsClassifier(),
            notes="distance-based, needs standardised features",
        ),
        ModelSpec(
            "dtree",
            lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
            scale_numeric=False,
            notes="splits are scale-invariant, no standardisation",
        ),
    ]


def make_pipeline(preprocessor, estimator) -> Pipeline:
    """Preprocessor + estimator as one object, as in M4 §2.2."""
    return Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])


@dataclass
class CVResult:
    name: str
    notes: str
    n_features: int
    mean: dict[str, float]
    std: dict[str, float]

    def summary(self) -> str:
        parts = [f"{k}={self.mean[k]:.3f}±{self.std[k]:.3f}" for k in SCORING]
        return f"{self.name:<6} " + "  ".join(parts)


@dataclass
class HoldOutResult:
    name: str
    threshold: float
    metrics: dict[str, float]
    confusion: list[list[int]]


def cross_validate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    specs: list[ModelSpec] | None = None,
    folds: int = FOLDS,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Pipeline], list[CVResult]]:
    """Stratified k-fold CV for every spec. Returns the fitted pipelines (on the
    full training set) and one CVResult per model, sorted by primary metric."""
    specs = specs or baseline_models()
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    fitted, results = {}, []

    for spec in specs:
        preprocessor, _, _ = build_pipeline(X_train, scale_numeric=spec.scale_numeric)
        pipe = make_pipeline(preprocessor, spec.make())
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)
        mean = {k: float(np.mean(scores[f"test_{k}"])) for k in SCORING}
        std = {k: float(np.std(scores[f"test_{k}"])) for k in SCORING}
        results.append(
            CVResult(spec.name, spec.notes, X_train.shape[1], mean, std)
        )
        pipe.fit(X_train, y_train)
        fitted[spec.name] = pipe

    results.sort(key=lambda r: r.mean[PRIMARY_METRIC], reverse=True)
    return fitted, results


def out_of_fold_probs(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    spec: ModelSpec,
    folds: int = FOLDS,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Positive-class probabilities predicted for each training row by a model
    that never saw that row. Used to pick a threshold without touching the test set."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    preprocessor, _, _ = build_pipeline(X_train, scale_numeric=spec.scale_numeric)
    pipe = make_pipeline(preprocessor, spec.make())
    return cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]


def threshold_metrics(y_true, y_proba, threshold: float) -> dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": fbeta_score(y_true, y_pred, beta=1, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_proba),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def best_f2_threshold(y_true, y_proba, default: float = 0.5) -> float:
    """Threshold maximising F2 (recall weighted over precision) on the given
    probabilities, or ``default`` when the maximiser is degenerate.

    Degenerate means the chosen cut-off labels more than half the rows positive
    or none at all - useless as a 15%-prevalence screen even if its F2 is the
    highest. That is the usual outcome for a fully grown tree, whose
    out-of-fold probabilities are almost all exactly 0 or 1, so the tree simply
    keeps 0.5 and the threshold search is left to the models with a continuous
    score (logistic regression, kNN).
    """
    candidates = np.unique(np.round(y_proba, 6))
    grid = np.concatenate([[0.0], (candidates[:-1] + candidates[1:]) / 2, [1.0]])
    positive_rate = np.array([(y_proba >= t).mean() for t in grid])
    scores = np.array(
        [fbeta_score(y_true, (y_proba >= t).astype(int), beta=2, zero_division=0) for t in grid]
    )
    usable = (positive_rate > 0) & (positive_rate <= 0.5)
    if not usable.any() or scores[usable].max() <= fbeta_score(
        y_true, (y_proba >= default).astype(int), beta=2, zero_division=0
    ):
        return default
    usable_idx = np.flatnonzero(usable)
    return float(grid[usable_idx[np.argmax(scores[usable])]])


def evaluate_on_test(
    fitted: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    thresholds: dict[str, float] | None = None,
) -> list[HoldOutResult]:
    thresholds = thresholds or {}
    out = []
    for name, pipe in fitted.items():
        t = thresholds.get(name, 0.5)
        proba = pipe.predict_proba(X_test)[:, 1]
        m = threshold_metrics(y_test, proba, t)
        out.append(
            HoldOutResult(
                name=name,
                threshold=t,
                metrics=m,
                confusion=confusion_matrix(y_test, (proba >= t).astype(int)).tolist(),
            )
        )
    out.sort(key=lambda r: r.metrics[PRIMARY_METRIC], reverse=True)
    return out


def coefficient_table(pipe: Pipeline, feature_names: list[str]) -> pd.DataFrame:
    """Logistic-regression coefficients in odds-ratio form.

    ⚠ Read with the Sprint 2 caveat in mind: five of seven features point the
    clinically wrong way in this synthetic dataset. A coefficient describes the
    generator, not a risk factor.
    """
    coefs = pipe.named_steps["classifier"].coef_[0]
    return pd.DataFrame(
        {"feature": feature_names, "coef": coefs, "odds_ratio": np.exp(coefs)}
    ).sort_values("coef", key=np.abs, ascending=False)


def permutation_table(
    pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Permutation importance on PR-AUC: drop in score when one feature is shuffled.
    Computed on the hold-out set, so it is descriptive rather than a training signal."""
    result = permutation_importance(
        pipe, X_test, y_test, scoring="average_precision",
        n_repeats=20, random_state=random_state,
    )
    names = pipe.named_steps["preprocessor"].get_feature_names_out()
    return (
        pd.DataFrame({"feature": names, "importance_mean": result.importances_mean,
                      "importance_std": result.importances_std})
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def cv_table(results: list[CVResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"model": r.name, **{f"{k}_mean": r.mean[k] for k in SCORING},
          **{f"{k}_std": r.std[k] for k in SCORING}, "notes": r.notes} for r in results]
    )


def test_table(results: list[HoldOutResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        tn, fp, fn, tp = (v for row in r.confusion for v in row)
        rows.append({"model": r.name, "threshold": r.threshold, **r.metrics,
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    return pd.DataFrame(rows)


def plot_curves(
    fitted: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_dir: str | Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prevalence = float(np.mean(y_test))
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(12, 5))
    wrote = []
    for name, pipe in fitted.items():
        proba = pipe.predict_proba(X_test)[:, 1]
        if name == "dummy":
            continue
        p, r, _ = precision_recall_curve(y_test, proba)
        ax_pr.plot(r, p, label=f"{name} (AP={average_precision_score(y_test, proba):.3f})")
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
    ax_pr.axhline(prevalence, ls="--", c="grey", label=f"no-skill = {prevalence:.2f}")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (hold-out)")
    ax_roc.plot([0, 1], [0, 1], ls="--", c="grey", label="chance")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate",
               title="ROC (hold-out)")
    for ax in (ax_pr, ax_roc):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Sprint 4 baseline models - synthetic data, directions inverted vs clinical")
    fig.tight_layout()
    path = out_dir / "baseline_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    wrote.append(path)
    return wrote


def run(
    csv: str = "synthetic_data_281.csv",
    outlier_mode: str = "keep",
    folds: int = FOLDS,
    out_dir: str | Path = "reports",
) -> dict:
    """Full modelling pass. Returns every artefact so callers can assert on them."""
    preprocessor, X_train, X_test, y_train, y_test, report = load_and_split(
        csv, outlier_mode=outlier_mode
    )
    print("=== data ===")
    print(f"rows train/test: {len(X_train)}/{len(X_test)} | positive rate "
          f"{y_train.mean():.3f}/{y_test.mean():.3f} | outlier_mode={outlier_mode}")

    specs = baseline_models()
    fitted, cv_results = cross_validate_models(X_train, y_train, specs, folds=folds)

    print(f"=== {folds}-fold stratified CV (train) ===")
    for r in cv_results:
        print(r.summary())

    # Threshold: default 0.5, plus an F2-optimal one chosen on out-of-fold
    # probabilities so the hold-out set stays untouched by the decision.
    thresholds, oof = {}, {}
    for spec in specs[1:]:  # skip the dummy
        probs = out_of_fold_probs(X_train, y_train, spec, folds=folds)
        oof[spec.name] = probs
        thresholds[spec.name] = best_f2_threshold(y_train, probs)
    print("=== thresholds (F2-optimal on out-of-fold train predictions) ===")
    print("recall / precision / F2 on the out-of-fold train predictions")
    for k, v in thresholds.items():
        m05 = threshold_metrics(y_train, oof[k], 0.5)
        mt = threshold_metrics(y_train, oof[k], v)
        fmt = "recall {:.3f} precision {:.3f} F2 {:.3f}"
        print(f"{k:<6} {v:.3f}   at 0.5: {fmt.format(m05['recall'], m05['precision'], m05['f2'])}"
              f"   at chosen: {fmt.format(mt['recall'], mt['precision'], mt['f2'])}")
    default = evaluate_on_test(fitted, X_test, y_test)
    tuned = evaluate_on_test(fitted, X_test, y_test, thresholds)
    print("=== hold-out (threshold 0.5) ===")
    print(test_table(default).to_string(index=False))
    print("=== hold-out (F2-optimal threshold) ===")
    print(test_table(tuned).to_string(index=False))

    coef = coefficient_table(
        fitted["logreg"], fitted["logreg"].named_steps["preprocessor"].get_feature_names_out().tolist()
    )
    perm = permutation_table(fitted["logreg"], X_test, y_test)
    print("=== logistic regression coefficients (synthetic data - not clinical) ===")
    print(coef.to_string(index=False))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cv_table(cv_results).to_csv(out / "cv_results.csv", index=False)
    test_table(default).to_csv(out / "holdout_default.csv", index=False)
    test_table(tuned).to_csv(out / "holdout_f2_threshold.csv", index=False)
    coef.to_csv(out / "logreg_coefficients.csv", index=False)
    perm.to_csv(out / "logreg_permutation_importance.csv", index=False)
    figures = plot_curves(fitted, X_test, y_test, out)
    print(f"=== artefacts written to {out}/ ===")

    return {
        "fitted": fitted,
        "cv_results": cv_results,
        "holdout_default": default,
        "holdout_tuned": tuned,
        "thresholds": thresholds,
        "coefficients": coef,
        "permutation": perm,
        "figures": figures,
        "report": report,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sprint 4 baseline model run")
    parser.add_argument("csv", nargs="?", default="synthetic_data_281.csv")
    parser.add_argument("--outliers", choices=("keep", "clip", "drop"), default="keep")
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    run(args.csv, outlier_mode=args.outliers, folds=args.folds, out_dir=args.out)
