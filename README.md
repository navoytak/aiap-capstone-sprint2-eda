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

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate   # Python 3.11
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace eda.ipynb
python main.py synthetic_data_281.csv
```
