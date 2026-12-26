# EDA — Diabetes Diagnosis Prediction

> Capstone Project · Sprint 2 · AIAP Foundation (Lumino course 25)
> Dataset: `synthetic_data_281.csv` — n = 1,000, 7 features + `diabetes_diagnosis`, positive class 15%.
> Companion notebook: [`eda.ipynb`](eda.ipynb). Sprint 1 literature review: see repo history.

## What was done

Full profiling pass over the generated dataset — structure and quality checks, target
analysis, per-feature distributions split by diagnosis, correlation structure, and
range-sanity checks. The one thing I did not expect to find was finding 3 below; everything
else mostly confirms the Sprint 1 assumptions. Every number here is reproducible from the
notebook.

## Key findings

### 1. The data is clean — no cleaning debt

Zero missing values across all 8 columns, zero duplicate rows. Sprint 3 preprocessing
therefore reduces to: encode `family_history_of_diabetes` as 0/1, standardise the six
numeric features where the model needs it (LR, kNN), and use stratified splits. No
imputation, no outlier surgery — 3 records with `age` > 100 and 2 rows with glucose
slightly under the advertised 50 mg/dL floor are mild generator artefacts with plausible
values, so they are kept and the pipeline logs a range-check warning instead of dropping.

### 2. Class balance is exactly as scoped

850 Negative / 150 Positive = **15% prevalence**. This locks in the Sprint 1 decisions:
stratified 5-fold CV for every comparison, accuracy rejected as a headline (85% from
predicting the majority alone), PR-AUC as primary metric with a 0.15 random baseline.

### 3. ⚠ The signal directions contradict clinical expectation

This is the most important finding of the EDA. Group means by diagnosis:

| Feature | Expected direction | This dataset (Positive vs Negative mean) |
|---|---|---|
| fasting_glucose_level | ↑ risk | **79.3 vs 112.6 — inverted** |
| bmi | ↑ risk | 24.8 vs 29.7 — inverted |
| age | ↑ risk | 48.5 vs 55.7 — inverted |
| blood_pressure | ↑ risk | 121.3 vs 131.2 — inverted |
| cholesterol_level | ↑ risk | 195.0 vs 205.5 — inverted |
| physical_activity_frequency | ↓ risk | +0.63 vs −0.15 — **as expected** |
| family_history = Present | ↑ risk | 27.5% vs 6.7% positive — **as expected** |

Glucose bands make it stark: positivity is 30.6% below 100 mg/dL, 4.1% at 100–125, and
0.4% at ≥ 126 — the opposite of WHO screening logic. Five of seven features point the
wrong way clinically.

**Interpretation:** a synthetic-generator artefact, not a data error. The risk signal is
real but sign-flipped on the continuous metabolic features. Consequences:

- Models will still learn and score well — nothing to fix for predictive performance.
- No coefficient or feature-importance output may be presented as a clinical risk factor;
  every interpretability artefact from Sprint 4 onwards carries an explicit
  "in this synthetic dataset" caveat.
- Flagged here so evaluators see it was noticed rather than silently absorbed.

### 4. `physical_activity_frequency` is a standardised latent score

Mean ≈ 0, std ≈ 1, range ≈ −3.0 to +2.8 — not a literal count of weekly sessions. It is
treated as ordinal-continuous (higher = more active) and documented as such; it should not
be rescaled as if it were a raw frequency.

### 5. Correlation structure is benign

All pairwise correlations are moderate (max |r| = 0.44, age × blood pressure). No
multicollinearity concern, no redundant feature. The BMI–glucose correlation (r = 0.43)
supports the interaction term shortlisted in Sprint 1, but with 7 features the tree models
capture it natively.

## What carries into Sprint 3–4

1. Preprocessing = encode + scale + stratified split; defensive imputer kept in the
   pipeline, nothing more.
2. Metrics: PR-AUC primary, F2 and positive-class recall as secondary gates.
3. Interpretability outputs (coefficients, SHAP) get the synthetic-data inversion caveat.
4. Activity score documented as a latent standardised variable.

## Sprint 3 — preprocessing pipeline ([src/preprocessing.py](src/preprocessing.py), [main.py](main.py))

The EDA conclusions above map one-to-one onto pipeline decisions:

| EDA finding | Pipeline decision |
|---|---|
| 0 missing, 0 duplicates | Median/mode `SimpleImputer` kept anyway — defensive, so messier data won't crash the pipeline |
| `family_history` binary Present/Absent | `OneHotEncoder(drop="if_binary")` — generalises if categories ever grow |
| LR/kNN need scale; trees don't | `StandardScaler` behind a `scale_numeric` flag, default on |
| 3 age > 100, 2 glucose < 50 floor | `range_check` **warns and keeps** — plausible artefacts, doubling as a data-quality audit |
| 15% prevalence | `train_test_split(stratify=y, test_size=0.2, random_state=42)` — every split keeps the ratio |
| Leakage rule (Sprint 1, Kaufman 2012) | Preprocessor fitted on train only; test is `.transform()`-ed, never re-fitted |

`main.py` runs the whole stage and prints an audit trail (rows/columns, missing counts
before imputation, each range warning with the offending value, encoded/scaled column
lists, output matrix shapes, and both splits' positive rates to prove stratification).

```bash
python main.py synthetic_data_281.csv
```

Sprint 4 will `from src.preprocessing import load_and_split` — same functions, no
re-implementation, so the train/test contract stays identical across sprints.

### Sprint 3 revision — making the pipeline defensive

The first evaluation asked for four things: an explicit input schema, a configurable
outlier treatment, an automated test suite, and reproducibility checks. All four are in.

**1. Explicit schema (`EXPECTED_COLUMNS`, `validate_schema`).** The contract is a
declared list of six numeric features, one categorical feature and the target — no longer
inferred from whatever dtypes arrive. `build_pipeline` selects columns by role, so a
renamed or reordered frame can no longer silently produce a different matrix. Checks, in
order: non-empty frame → no duplicate column names → every required column present →
numeric columns actually parse as numbers → categorical levels reported if outside the
training set → target holds only `Negative`/`Positive`. Every failure raises `SchemaError`
with the offending column named. Extra columns are dropped. Training and inference go
through the same call (`require_target=False` for serving frames), which is what keeps
the feature layout identical at both times.

**2. Configurable outliers (`outlier_mode`).** The range check still records every
out-of-bounds value. What happens next is now a choice rather than a hard-coded `keep`:

| mode | behaviour | rows | reproducible because |
|---|---|---|---|
| `keep` (default) | values pass through, warning only — the EDA decision | 1000 | nothing is modified |
| `clip` | values clamped to the fixed clinical bound they violate | 1000 | bounds are constants, not fitted statistics |
| `drop` | rows with any out-of-bounds value removed | 991 | deterministic mask over fixed bounds |

The default is unchanged so Sprint 4 can treat `clip`/`drop` as a sensitivity axis
without touching training code.

**3. Automated tests ([tests/test_preprocessing.py](tests/test_preprocessing.py), 42 tests).**
The edge cases named in the report, each as its own test: missing values introduced into
every column (output has no NaN), an unseen category at inference time (encoded all-zero,
never as the positive class), an all-`NaN` categorical column, a single-row inference
frame, missing file, each of the 8 columns dropped one at a time, a duplicated column,
a non-numeric value in a numeric column, numeric values arriving as text, an unknown
target label, a missing target value, an empty frame, and a non-DataFrame. Plus leakage
and reproducibility: the scaler's fitted means equal the *train* means and differ from
the *test* means; two independent `load_and_split` calls return identical splits;
`transform` is idempotent; all three outlier modes obey their bounds.

**4. Reproducibility checks (`--repeat`).** `main.py` runs split + transform N times and
fails (exit 1) if any shape, feature name or matrix value differs between runs.

```bash
python -m pytest tests -q                             # 42 passed
python main.py synthetic_data_281.csv                 # keep, 3 reproducibility runs
python main.py synthetic_data_281.csv --outliers clip --repeat 5
python main.py --outliers drop
```

The audit trail now also reports the outlier mode, how many values were clipped or rows
dropped, a no-NaN assertion on the transformed output, and an inference-time check
(a frame with no target column plus an extra column must map onto the same matrix as
the training path).

## Sprint 4 — baseline models ([src/model_training.py](src/model_training.py))

The same `load_and_split` and `build_pipeline` from Sprint 3 feed the models, so the
train/test contract did not change between sprints. Each estimator sits behind the
unfitted preprocessor inside one `Pipeline`, which means cross-validation refits the
preprocessor in every fold and no test-set statistic reaches training.

```bash
python -m src.model_training synthetic_data_281.csv     # writes reports/
python -m src.model_training --outliers clip --folds 10
```

### What was compared

The course's three classifiers (M4 §2.2) with their defaults untouched — tuning is
Sprint 5's job, this pass establishes the starting point — plus a stratified dummy as
the chance reference. Logistic regression and kNN get standardised features; the tree
does not, because splits are scale-invariant.

### Results

**5-fold stratified CV on the 800 training rows** (mean ± std):

| Model | PR-AUC | ROC-AUC | Recall | Precision | Accuracy |
|---|---|---|---|---|---|
| **Logistic regression** | **0.704 ± 0.079** | 0.914 ± 0.023 | 0.508 | 0.767 | 0.901 |
| kNN (k=5) | 0.484 ± 0.086 | 0.808 ± 0.035 | 0.317 | 0.673 | 0.874 |
| Decision tree (fully grown) | 0.291 ± 0.043 | 0.680 ± 0.042 | 0.458 | 0.454 | 0.835 |
| Dummy (stratified chance) | 0.148 ± 0.004 | 0.475 ± 0.029 | 0.108 | 0.108 | 0.733 |

**Hold-out (200 rows, 30 positive), threshold 0.5:**

| Model | PR-AUC | ROC-AUC | TP | FP | FN | TN |
|---|---|---|---|---|---|---|
| Logistic regression | 0.728 | 0.949 | 13 | 6 | 17 | 164 |
| kNN | 0.495 | 0.806 | 9 | 5 | 21 | 165 |
| Decision tree | 0.364 | 0.728 | 16 | 13 | 14 | 157 |
| Dummy | 0.152 | 0.507 | 5 | 26 | 25 | 144 |

### What the numbers say

1. **Logistic regression is the baseline to beat.** PR-AUC 0.70 against a 0.15
   no-skill line. It beats kNN in all five folds, by at least 0.14 each time (fold
   scores 0.61–0.79 vs 0.40–0.62); the mean gap is 0.22 against a pooled standard
   deviation of 0.12, so the ranking is solid but the size of the lead is not
   pinned down tightly. The data is largely linearly separable — expected, since a
   synthetic generator produced it from smooth feature relationships.

2. **The dummy sits exactly on prevalence (0.148 ≈ 0.150).** That is the check that
   the primary metric is wired correctly: PR-AUC for a random scorer equals the
   positive rate, nothing more.

3. **The fully grown tree overfits badly.** Its hold-out ROC-AUC of 0.73 is far
   below logistic regression's 0.95 even though it has the highest recall at 0.5.
   That is the classic signature of a high-variance model on 800 rows — and a
   clear target for Sprint 5: pruning, a minimum leaf size, or an ensemble.

4. **Accuracy hides the problem.** The dummy scores 0.733 and logistic regression
   0.885; the gap looks small, while PR-AUC goes 0.15 → 0.73. This is why PR-AUC is
   the headline and accuracy is reported only as context.

5. **The threshold matters as much as the model.** At 0.5, logistic regression
   catches 13 of 30 diabetics. The F2-optimal cut-off (0.141, chosen on out-of-fold
   training predictions so the test set stayed untouched) catches 29 of 30, at the
   cost of 26 false alarms among 170 non-diabetics. For a screening task that trade
   is the one the EDA called for (recall weighted over precision); for a
   confirmatory test it would be the wrong one. The cut-off is a deployment
   decision, not a modelling result.

6. **Interpretability carries the synthetic-data caveat.** Fasting glucose is by far
   the most important feature (permutation importance 0.43 on PR-AUC, the next
   feature 0.09) — with a *negative* coefficient: lower glucose, higher predicted
   risk. Family history is second, positive, and clinically the right direction.
   This reproduces the direction inversion found in the EDA, so the coefficients
   describe the generator, not a risk factor. Age has no measurable importance
   (−0.0002 ± 0.004). Note the ranking agrees with the coefficients: glucose first
   by a wide margin in both, family history second.

### Tests ([tests/test_model_training.py](tests/test_model_training.py), 21 tests)

Leakage gets the most attention: the scaler's fitted means must differ between a
train-only fit and a train+test fit (if they did not, the test would be passing
vacuously), and replaying the CV folds by hand must reproduce every out-of-fold
probability. Then the checks that keep the report honest: the dummy lands on
prevalence, logistic regression beats chance by a wide margin, results sort by the
primary metric, confusion-matrix counts reconcile with the labelled totals and the
recall value, an unseen category at prediction time does not crash, and the whole
run is reproducible. The threshold search is tested against its two failure modes —
two-point probabilities and an all-positive answer — both of which fell back to 0.5
while the function was being written.

```bash
python -m pytest tests -q        # 63 passed (42 preprocessing + 21 modelling)
```

Artefacts land in `reports/`: `cv_results.csv`, `holdout_default.csv`,
`holdout_f2_threshold.csv`, `logreg_coefficients.csv`,
`logreg_permutation_importance.csv`, `baseline_curves.png`.

### Open items for Sprint 5

- Class imbalance is untouched so far (no resampling, no `class_weight`). The
  threshold move above already recovers recall without resynthesising minority
  rows; whether `class_weight="balanced"` or SMOTE adds anything on top is an
  experiment for the tuning sprint.
- The single hold-out set is thin: 30 positives, so every recall figure moves by
  about 3 percentage points per row. Re-splitting with five other random seeds puts
  logistic regression's hold-out PR-AUC anywhere from 0.68 to 0.81 (recall at 0.5
  from 0.33 to 0.60). The 5-fold CV figure is the steadier number to quote; Sprint 5
  should move to repeated stratified CV for the same reason.
- One comparison is missing that the course teaches: a *pruned* tree.

```bash
python -m venv .venv && .venv/Scripts/activate   # Python 3.11
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace eda.ipynb
python -m pytest tests -q
python main.py synthetic_data_281.csv
python -m src.model_training synthetic_data_281.csv
```
