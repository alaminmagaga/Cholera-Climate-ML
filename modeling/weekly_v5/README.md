# Weekly V5 Early-Warning Evaluation

This directory contains the first leakage-controlled evaluation of the weekly
V5 feature dataset. Emergence and persistence are modeled separately.

## Validation design

- Development data: 2018 and 2021 exact consecutive-week pairs.
- Locked test data: all eligible 2024 consecutive-week pairs.
- Candidate algorithms: class-weighted logistic regression, balanced random
  forest and balanced Extra Trees.
- Model selection: highest development out-of-fold average precision, followed
  by ROC-AUC and Brier score.
- Threshold selection: maximum development F1 among thresholds attaining at
  least 0.75 recall when feasible.
- No 2024 labels are used for fitting, model selection or threshold selection.
- Confidence intervals use week-cluster bootstrap resampling.

## Locked 2024 results

| Task | Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Specificity | Brier | Alert rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Emergence | Balanced Extra Trees | 0.617 | 0.134 | 0.107 | 0.922 | 0.191 | 0.199 | 0.194 | 0.812 |
| Persistence | Balanced random forest | 0.719 | 0.681 | 0.451 | 0.974 | 0.617 | 0.063 | 0.215 | 0.953 |

These thresholds prioritize sensitivity but create an unacceptable false-alert
burden: 0.801 for emergence and 0.938 for persistence. The emergence model in
particular does not yet have adequate discrimination or precision for dashboard
deployment. The persistence model is more informative as a ranking model, but
its current operational threshold is also unsuitable.

The saved model files are fitted on pre-2024 development data and correspond to
the locked evaluation. They are research artifacts, not approved production
models.

## Files

- `summary.json`: complete methodology, metrics and cluster-bootstrap intervals.
- `test_metrics.csv`: concise locked-test metric table.
- `*_development_model_comparison.csv`: development out-of-fold comparison.
- `*_threshold_sweep.csv`: development-only threshold analysis.
- `*_test_predictions.csv`: untouched 2024 predictions and labels.

## Reproduce

```powershell
.\.venv\Scripts\python.exe modeling\train_weekly_v5.py
```

Do not select a replacement model or threshold using the 2024 test results.
Further development requires new predictors or additional surveillance periods,
followed by a newly reserved future test set.
