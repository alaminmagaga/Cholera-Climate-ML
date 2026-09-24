# Reviewer Response And Action Plan

Date: 2026-07-20

This note checks the attached peer review against the actual repository state and identifies what must be fixed before resubmission.

## Overall Assessment

The review is directionally correct. The manuscript, as currently written, overstates operational readiness and underdocuments the data timeline, sample accounting, alert logic, and validation details.

The strongest reviewer points are:

- non-contiguous month coverage is real and currently underexplained
- sample accounting is confusing in the manuscript, even though the underlying splits reconcile
- the outcome is closer to `reported cholera activity` than a rigorously justified outbreak definition
- thresholded performance is operationally weak despite modest ranking signal
- calibration exists in code for one workflow but is not properly reported in the manuscript
- the alert system is not operationally useful in its current form

Some reviewer complaints are partly about stale manuscript wording rather than absent analysis. For example, the code and outputs already contain:

- exact search, calibration, and test periods
- the held-out test confusion matrix for the selected operational model
- isotonic calibration in the optimized workflow
- a saved champion threshold used in the January 2026 forecast

But these are not documented clearly enough in the paper.

## Verified Facts From The Repo

### Full Panel

Source:
- [cholera_modeling_dataset_primary_2018_2025_temporal_features.csv](/C:/Users/USER/Cholera%20Climate%20ML/data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_temporal_features.csv)
- [dataset_profile.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/dataset_profile.csv)

Verified counts:

- total panel rows: `1,591`
- states: `37`
- observed periods: `43`
- outbreak months in descriptive panel: `426`
- total cholera cases: `41,898`

### Exact Included Months

The descriptive panel is non-contiguous. The 43 included periods are:

- `2018-07`
- `2018-09`
- `2018-10`
- `2021-06`
- `2021-07`
- `2021-08`
- `2021-09`
- `2021-10`
- `2021-11`
- `2021-12`
- `2022-01`
- `2022-02`
- `2022-04`
- `2022-05`
- `2022-06`
- `2022-07`
- `2022-08`
- `2022-09`
- `2022-10`
- `2022-11`
- `2022-12`
- `2023-01`
- `2023-02`
- `2023-03`
- `2023-04`
- `2023-05`
- `2023-06`
- `2023-07`
- `2023-08`
- `2023-09`
- `2023-11`
- `2023-12`
- `2024-01`
- `2024-02`
- `2024-03`
- `2024-04`
- `2024-05`
- `2024-06`
- `2024-07`
- `2024-08`
- `2024-09`
- `2025-02`
- `2025-03`

This confirms that the reviewer is correct: the study period is not a continuous January 2018 to early 2025 sequence.

### Sample Accounting Reconciliation

The reviewer’s arithmetic criticism is valid against the current manuscript wording, but the underlying data do reconcile.

Verified accounting:

| Dataset stage | Positive rows | Negative rows | Total rows |
| --- | ---: | ---: | ---: |
| Full descriptive panel | 426 | 1165 | 1591 |
| Forecast-ready panel (`target_t_plus_1_available = 1`) | 377 | 992 | 1369 |
| Search periods | 234 | 691 | 925 |
| Calibration periods | 33 | 115 | 148 |
| Held-out temporal test set | 110 | 186 | 296 |

Key clarification:

- `1,369` is the full forecast-ready modeling set
- `296` is the held-out temporal test subset of that `1,369`
- so the correct relationship is:
  - `925 + 148 + 296 = 1,369`
  - not `1,369 + 296`

### Optimized Operational Model Summary

Source:
- [accuracy_optimized_summary.json](/C:/Users/USER/Cholera%20Climate%20ML/modeling/primary_2018_2025_accuracy_optimized/accuracy_optimized_summary.json)

Verified:

- model: `extra_depth8_leaf2`
- calibration method: `isotonic`
- calibration Brier: `0.16096`
- threshold: `0.13`
- held-out test accuracy: `0.4696`
- held-out balanced accuracy: `0.5557`
- held-out recall: `0.8909`
- held-out precision: `0.4033`
- held-out F1: `0.5552`
- held-out ROC-AUC: `0.6678`
- held-out average precision: `0.5437`
- confusion counts:
  - `TP = 98`
  - `FP = 145`
  - `FN = 12`
  - `TN = 41`

This means the reviewer is right that the current alert-oriented operating point remains false-positive heavy, but the manuscript should report these exact numbers rather than rely on approximate inference.

## Comment-By-Comment Triage

### 1. Study period is internally inconsistent

Assessment: `Valid`

The manuscript should stop saying continuous coverage from January 2018 to early 2025. It should either:

- describe the study as a `state-month panel compiled from 43 non-contiguous surveillance periods between July 2018 and March 2025`, or
- explicitly list included months in the methods and supplementary appendix.

### 2. Sample accounting does not reconcile

Assessment: `Valid in the manuscript, fixable from existing outputs`

No new data are required. The paper just needs the accounting table above and consistent terminology:

- `full descriptive panel`
- `forecast-ready modeling panel`
- `search set`
- `calibration set`
- `held-out temporal test set`
- `latest forecast-only set`

### 3. Outcome definition is weak as an outbreak

Assessment: `Valid`

The current binary target is closer to:

- `reported cholera activity in month t+1`

than to a formal outbreak declaration.

Best fix:

- rename the main outcome throughout the paper
- keep `outbreak` only where you truly mean the derived binary label
- add sensitivity analyses later for:
  - `>= 5 cases`
  - `>= 10 cases`
  - moderate/high-severity activity
  - onset after case-free months

### 4. Possible target/temporal leakage

Assessment: `Partly valid and must be audited carefully`

What is already true in the repo:

- the modeling table contains predictors at month `t`
- the target is `outbreak_binary_t_plus_1`
- the code uses lagged features and rolling windows built from prior rows

But the reviewer is correct that the manuscript must document this using explicit notation:

- `X_(state, t) -> Y_(state, t+1)`

Also valid:

- static or later-published poverty/WASH variables are used retrospectively across earlier periods
- that is acceptable for retrospective risk modeling, but not as a strict real-time historical forecast emulation

### 5. Models approximate an always-positive baseline

Assessment: `Substantively valid`

For some earlier recall-optimized models, yes. For the selected operational model, the situation is less extreme than the reviewer’s Random Forest example, but the operational burden is still poor.

This must be addressed by adding baseline comparisons:

- always-positive
- previous-month-status
- state historical rate
- simple seasonal baseline

### 6. No probability calibration

Assessment: `Valid for the manuscript, partly addressed in code`

The repo already includes:

- isotonic calibration
- calibration Brier score for the selected operational model

But the paper does not report calibration properly. The title should avoid claiming `Probabilistic` unless you add:

- Brier score
- calibration plot
- calibration slope/intercept if feasible

### 7. Alert system is not currently actionable

Assessment: `Valid`

`30/37` states in `CRITICAL` is not a credible operational triage tool. The current alert output is a prototype, not a deployable product.

Best fix:

- reposition it as a proof-of-concept alert translation
- remove strong operational claims
- consider top-k prioritization instead of nominal alert tiers

### 8. Cross-validation and tuning underreported

Assessment: `Valid`

The repo already stores:

- search periods
- calibration periods
- test periods
- threshold policy
- selected threshold

But these need to move into the methods.

### 9. Uncertainty not quantified

Assessment: `Valid`

No robust confidence intervals are currently reported in the paper outputs. This remains a real gap.

### 10. Feature importance overinterpreted

Assessment: `Valid`

The manuscript should not say outbreaks are `explained by` a feature block. It should say:

- `contributed predictive signal`
- `was associated with model discrimination`

### 11. High-risk vs low-risk comparison partly circular

Assessment: `Valid`

If groups are defined by outbreak rate, do not re-report outbreak rate as a discovery. Keep those sections strictly descriptive.

## What Can Be Fixed Immediately Without Reanalysis

These are manuscript-level fixes that should be done before any further modeling:

1. Correct the study-period description.
2. Add the exact month list to the supplement.
3. Add the sample-accounting table.
4. Rename the outcome from `outbreak` to `reported cholera activity` unless a stronger threshold is adopted.
5. Replace causal language in feature-importance and descriptive sections.
6. Report the selected operational confusion matrix and baseline prevalence.
7. Add calibration reporting already available from the optimized workflow.
8. Downgrade the alert system framing from operational tool to prototype demonstration.
9. Clean up citations flagged by the reviewer.
10. Add reproducibility statements:
   - code availability
   - data dictionary
   - software environment
   - package versions

## What Requires Real Reanalysis

These are not just writing fixes:

1. Baseline comparison study:
   - always-positive
   - previous-month label
   - seasonal baseline
   - state historical rate baseline
2. Alternative outcome definitions.
3. Onset-only target.
4. Calibration plots and possibly recalibration across candidate models.
5. Confidence intervals via block or cluster bootstrap.
6. Year-wise and zone-wise performance.
7. 2021 exclusion sensitivity analysis.
8. Strict forecast-availability audit for static predictors.

## Recommended Manuscript Reframing

The paper should be reframed as:

`Development and temporal evaluation of machine-learning models for one-month-ahead reported cholera activity in Nigerian states`

Avoid claiming:

- operational readiness
- validated outbreak forecasting
- calibrated population risk probabilities

Until the reanalysis is done.

## Recommended Next Steps

### Immediate

1. Revise title, abstract, methods, and discussion to align with the true data structure.
2. Add sample-accounting and month-coverage appendix tables.
3. Add confusion-matrix and calibration metrics for the selected model.
4. Remove overstated alert claims.

### Short Reanalysis Round

1. Build baseline comparison outputs.
2. Build alternative target definitions.
3. Build uncertainty estimates.
4. Build onset-only analysis.

### Submission Strategy

After revision, position the manuscript as:

- a retrospective prediction-model development and temporal evaluation study
- with prototype alert translation
- not an operational surveillance deployment paper
