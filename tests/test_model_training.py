"""Automated tests for the Sprint 4 baseline modelling module.

Run from the repository root:

    python -m pytest tests -q

Checks the things a modelling stage can get silently wrong: leakage through
the preprocessor, a model that cannot beat chance, a threshold search that
returns a degenerate screen, metrics that disagree with a hand-counted
confusion matrix, and reproducibility of the whole run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.model_training import (
    PRIMARY_METRIC,
    SCORING,
    baseline_models,
    best_f2_threshold,
    coefficient_table,
    cross_validate_models,
    evaluate_on_test,
    make_pipeline,
    out_of_fold_probs,
    permutation_table,
    threshold_metrics,
)
from src.preprocessing import build_pipeline, load_and_split

CSV = "synthetic_data_281.csv"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def splits():
    _, X_train, X_test, y_train, y_test, _ = load_and_split(CSV)
    return X_train, X_test, y_train, y_test


@pytest.fixture(scope="session")
def fitted(splits):
    X_train, _, y_train, _ = splits
    pipes, results = cross_validate_models(X_train, y_train, folds=3)
    return pipes, results


@pytest.fixture(scope="session")
def logreg_spec():
    return next(s for s in baseline_models() if s.name == "logreg")


# ---------------------------------------------------------------------------
# Model set
# ---------------------------------------------------------------------------
class TestModelSet:
    def test_three_course_models_plus_chance_reference(self):
        assert [s.name for s in baseline_models()] == ["dummy", "logreg", "knn", "dtree"]

    def test_tree_does_not_scale_but_others_do(self):
        by_name = {s.name: s.scale_numeric for s in baseline_models()}
        assert by_name == {"dummy": True, "logreg": True, "knn": True, "dtree": False}

    def test_pipeline_pairs_preprocessor_with_classifier(self):
        X = pd.DataFrame(
            {c: [0.0] * 4 for c in
             ("age", "bmi", "blood_pressure", "fasting_glucose_level",
              "cholesterol_level", "physical_activity_frequency")}
        )
        X["family_history_of_diabetes"] = ["Absent"] * 4
        pre, _, _ = build_pipeline(X)
        pipe = make_pipeline(pre, LogisticRegression())
        assert isinstance(pipe, Pipeline)
        assert list(pipe.named_steps) == ["preprocessor", "classifier"]


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
class TestCrossValidation:
    def test_every_model_scores_on_every_metric(self, fitted):
        _, results = fitted
        assert {r.name for r in results} == {"dummy", "logreg", "knn", "dtree"}
        for r in results:
            assert set(r.mean) == set(SCORING)
            assert all(0.0 <= v <= 1.0 for v in r.mean.values())

    def test_results_sorted_by_primary_metric(self, fitted):
        _, results = fitted
        scores = [r.mean[PRIMARY_METRIC] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_dummy_pr_auc_equals_prevalence(self, fitted, splits):
        # The no-skill line for PR-AUC is the positive rate: a chance model
        # cannot beat it, and the dummy should land right on it.
        _, results = fitted
        _, _, y_train, _ = splits
        dummy = next(r for r in results if r.name == "dummy")
        assert dummy.mean["pr_auc"] == pytest.approx(y_train.mean(), abs=0.02)

    def test_logreg_beats_chance_on_primary_metric(self, fitted):
        _, results = fitted
        by_name = {r.name: r.mean[PRIMARY_METRIC] for r in results}
        assert by_name["logreg"] > by_name["dummy"] + 0.2

    def test_no_model_is_below_chance(self, fitted):
        _, results = fitted
        for r in results:
            assert r.mean["roc_auc"] > 0.45

    def test_fitted_pipelines_accept_raw_frames(self, fitted, splits):
        # The pipeline owns its preprocessing, so raw (string-valued) rows go in.
        pipes, _ = fitted
        _, X_test, _, _ = splits
        for pipe in pipes.values():
            proba = pipe.predict_proba(X_test)[:, 1]
            assert proba.shape == (len(X_test),)
            assert ((proba >= 0) & (proba <= 1)).all()


# ---------------------------------------------------------------------------
# Leakage
# ---------------------------------------------------------------------------
class TestLeakage:
    def test_preprocessor_is_fitted_on_train_only(self, splits):
        # A pipeline fitted on the training rows must carry the train scaler
        # statistics. Fitting the same recipe on train+test moves them, which
        # is exactly what the fit-on-train-only rule prevents.
        X_train, X_test, y_train, y_test = splits
        pre, _, _ = build_pipeline(X_train)
        pipe = make_pipeline(pre, LogisticRegression(max_iter=1000)).fit(X_train, y_train)
        means = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["scale"].mean_

        pre2, _, _ = build_pipeline(X_train)
        pipe2 = make_pipeline(pre2, LogisticRegression(max_iter=1000)).fit(
            pd.concat([X_train, X_test], ignore_index=True),
            pd.concat([y_train, y_test], ignore_index=True),
        )
        means_mixed = pipe2.named_steps["preprocessor"].named_transformers_["num"].named_steps["scale"].mean_
        assert not np.allclose(means, means_mixed), "fitting on train+test did not move the scaler"

    def test_oof_probabilities_match_a_fold_by_fold_refit(self, splits, logreg_spec):
        # Each out-of-fold probability must come from a model that never saw the
        # row. Replaying the same folds by hand must reproduce them exactly.
        X_train, _, y_train, _ = splits
        probs = out_of_fold_probs(X_train, y_train, logreg_spec, folds=3)

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        replay = np.zeros(len(X_train))
        for train_idx, val_idx in cv.split(X_train, y_train):
            pre, _, _ = build_pipeline(X_train.iloc[train_idx])
            pipe = make_pipeline(pre, logreg_spec.make()).fit(
                X_train.iloc[train_idx], y_train.iloc[train_idx]
            )
            replay[val_idx] = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
        assert np.allclose(probs, replay)

    def test_cv_result_reproducible(self, splits):
        X_train, _, y_train, _ = splits
        _, a = cross_validate_models(X_train, y_train, folds=3)
        _, b = cross_validate_models(X_train, y_train, folds=3)
        for ra, rb in zip(a, b):
            assert ra.mean == rb.mean


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------
class TestThreshold:
    def test_chosen_threshold_beats_default_on_f2(self, splits, logreg_spec):
        X_train, _, y_train, _ = splits
        probs = out_of_fold_probs(X_train, y_train, logreg_spec)
        t = best_f2_threshold(y_train, probs)
        f2_at_default = threshold_metrics(y_train, probs, 0.5)["f2"]
        assert threshold_metrics(y_train, probs, t)["f2"] >= f2_at_default

    def test_threshold_is_usable_not_degenerate(self, splits, logreg_spec):
        X_train, _, y_train, _ = splits
        probs = out_of_fold_probs(X_train, y_train, logreg_spec)
        t = best_f2_threshold(y_train, probs)
        rate = (probs >= t).mean()
        assert 0.0 < rate <= 0.5

    def test_two_point_probabilities_fall_back_to_default(self):
        # A fully grown tree emits only 0s and 1s. The only interior cut-off
        # then reproduces the model's own labels, so there is nothing to tune.
        y = np.array([0] * 85 + [1] * 15)
        p = np.array([0.0] * 85 + [1.0] * 15)
        assert best_f2_threshold(y, p) == 0.5

    def test_all_positive_is_never_returned(self):
        y = np.array([0] * 85 + [1] * 15)
        p = np.linspace(0.05, 0.95, 100)
        rng = np.random.default_rng(0)
        p = rng.permutation(p)
        t = best_f2_threshold(y, p)
        assert (p >= t).mean() <= 0.5

    def test_threshold_metrics_match_hand_count(self):
        y = np.array([1, 1, 0, 0])
        p = np.array([0.9, 0.2, 0.8, 0.1])
        m = threshold_metrics(y, p, 0.5)
        # predictions: 1, 0, 1, 0 -> TP=1 FP=1 FN=1 TN=1
        assert m["recall"] == pytest.approx(0.5)
        assert m["precision"] == pytest.approx(0.5)
        assert m["accuracy"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Hold-out evaluation
# ---------------------------------------------------------------------------
class TestHoldOut:
    def test_confusion_matrix_totals_match(self, fitted, splits):
        pipes, _ = fitted
        _, X_test, _, y_test = splits
        for r in evaluate_on_test(pipes, X_test, y_test):
            tn, fp, fn, tp = (v for row in r.confusion for v in row)
            assert tn + fp + fn + tp == len(X_test)
            assert tp + fn == int(y_test.sum())
            assert r.metrics["recall"] == pytest.approx(tp / (tp + fn))

    def test_holding_out_unseen_category_does_not_crash(self, fitted, splits):
        _, X_test, _, y_test = splits
        pipes, _ = fitted
        X = X_test.copy()
        X.iloc[0, X.columns.get_loc("family_history_of_diabetes")] = "Unknown"
        proba = pipes["logreg"].predict_proba(X)[:, 1]
        assert np.isfinite(proba).all()


# ---------------------------------------------------------------------------
# Interpretability
# ---------------------------------------------------------------------------
class TestInterpretability:
    def test_coefficient_table_rows_equal_features(self, fitted):
        pipes, _ = fitted
        names = pipes["logreg"].named_steps["preprocessor"].get_feature_names_out()
        table = coefficient_table(pipes["logreg"], list(names))
        assert len(table) == len(names)
        assert (table["odds_ratio"] > 0).all()
        assert set(table.columns) == {"feature", "coef", "odds_ratio"}

    def test_permutation_table_is_sorted_and_finite(self, fitted, splits):
        pipes, _ = fitted
        _, X_test, _, y_test = splits
        table = permutation_table(pipes["logreg"], X_test, y_test)
        assert np.isfinite(table["importance_mean"]).all()
        assert table["importance_mean"].is_monotonic_decreasing
