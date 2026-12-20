# Modeling experiments

This directory contains training programs, model-selection utilities, forecasts/policy analyses, and immutable experiment outputs. Experiments are separated by cohort and research task so results remain auditable.

## Primary task

Predict `outbreak_binary` for a Nigerian state-month. The primary comparison is retrospective and chronological. It is not an operational outbreak declaration system.

## Programs

| Program | Role |
|---|---|
| `model_components.py` | Shared model/preprocessing components |
| `train_primary_baselines.py` | Logistic regression and random forest baselines |
| `train_primary_advanced_models.py` | Elastic-net logistic, Extra Trees, balanced RF, histogram boosting |
| `train_primary_optimized_models.py` | Candidate tuning, calibration, and threshold policy comparison |
| `select_accuracy_optimized_model.py` | Alternative accuracy-oriented selection |
| `train_primary_ensemble_models.py` | Logistic, RF, XGBoost, LightGBM, CatBoost, blend, and stack candidates |
| `analyze_early_warning_policy.py` | Alert thresholds, monthly budgets, and locked policy audit |
| `generate_2026_forecast.py` | Scenario/forecast export; not prospective validation evidence by itself |
| `train_severity_models.py` | Active-month severity modeling |
| `train_severity_class_models.py` | Severity-class modeling |
| `search_high_burden_severity_formula.py` | High-burden target/threshold study |
| `train_high_burden_severity_models*.py` | High-burden models |
| `train_transition_challengers.py` | Separate emergence and persistence challengers |
| `train_weekly_v5.py` | Weekly emergence/persistence baseline and locked 2024 evaluation |
| `train_weekly_v6_nested.py` | Paired nested comparison of V5 and experimental V6 existing-data features |
| `evaluate_weekly_baselines.py` | Simple baselines, leave-one-group-out ablations and week-cluster bootstrap on the V5 nested folds |
| `evaluate_monthly_last_month_baseline.py` | Monthly ensemble models vs the "next month = this month" rule on the held-out period |

## Experiment directories

| Directory pattern | Cohort/task | Notes |
|---|---|---|
| `primary_2021_2025/` | Restricted primary baseline | Default pipeline output |
| `primary_2021_2025_advanced/` | Restricted advanced candidates | Separate threshold selection |
| `primary_2021_2025_optimized/` | Restricted tuning/calibration | Do not compare without policy context |
| `primary_2021_2025_accuracy_optimized/` | Restricted accuracy alternative | Different objective |
| `primary_2018_2025_advanced/` | Broad advanced candidates | Main advanced evidence source |
| `primary_2018_2025_optimized/` | Broad tuned candidates | Calibration/threshold artifacts |
| `primary_2018_2025_accuracy_optimized/` | Broad accuracy alternative | Different objective |
| `primary_2018_2025_ensemble/` | Broad boosting and ensembles | Main paper comparison source |
| `early_warning_policy_study/` | Alert-budget/policy audit | Research-only; failed locked operational criterion |
| `severity_active_2018_2025/` | Continuous/count severity | Active state-months only |
| `severity_class_active_2018_2025/` | Severity classes | Active state-months only |
| `high_burden_severity_*` | High-burden binary task | Threshold-dependent secondary task |
| `transition_challengers/` | Emergence/persistence | Exact consecutive-month risk sets |
| `weekly_v5/` | Weekly emergence/persistence | Current research baseline; not deployment approved |
| `weekly_v6_existing_nested/` | Weekly feature experiment | Experimental comparison; not the official baseline |
| `weekly_baselines_ablation/` | Weekly baselines and ablations | Same rows, folds and threshold rule as V5; paired bootstrap CIs |

The weekly model-selection decision and complete metric interpretation are recorded in
`../docs/research_outputs/WEEKLY_MODEL_SELECTION.md`. Preserve both versions: V5 is the
official comparison baseline, while V6 remains an auditable experiment.

## Standard evaluation contract

Every new primary experiment must state:

1. source dataset and checksum;
2. target and forecast horizon;
3. feature list and availability timing;
4. chronological fold definitions;
5. imputation, scaling, encoding, weighting, and resampling;
6. hyperparameter search space and selection metric;
7. calibration method and calibration period;
8. threshold-selection method and period;
9. untouched evaluation period;
10. random seed and software versions.

Report TP, FP, TN, FN, accuracy, balanced accuracy, recall, specificity, precision, NPV, F1/F-beta, ROC-AUC, average precision, Brier score, calibration, alerts per month, and row-level probabilities.

## Main paper comparison

The authoritative table is `../docs/research_outputs/paper_2018_2025/model_performance_comparison_table.csv`. It contains CatBoost, XGBoost, LightGBM, stacking, blending, logistic regression, and random forest variants evaluated on the same held-out periods under recall-oriented thresholds.

The highest reported F1 in that table is CatBoost (0.556), while random forest has the highest ROC-AUC (0.677). These differences are small, and precision remains below 0.39. A model should not be selected from one metric alone.

## Threshold warning

Several thresholds are extremely low because they were chosen to recover events. This makes default-threshold intuition invalid: high recall may simply reflect alerting on most state-months. Always report threshold, specificity, false positives, and monthly alert burden.

## Adding an experiment

Create a new directory instead of modifying an existing one. Recommended name:

```text
<task>_<cohort>_<method>_<YYYYMMDD>/
```

Include configuration, environment, fold assignments, fold metrics, row-level predictions, summary JSON, model artifacts, and diagnostic figures. External work belongs under `external_contributions/` following the root README protocol.

## Leakage prohibitions

- No random row split as primary evidence.
- No future climate, future outcome, or contemporaneous target-derived predictors.
- No preprocessing fitted to all rows before cross-validation.
- No resampling before the train/validation split.
- No threshold selection on locked test outcomes.
- No repeated inspection of the locked test set followed by model redesign and a claim of untouched validation.

If the existing test months have already informed a new design, label them development evidence and create a genuinely later prospective or newly locked evaluation.
