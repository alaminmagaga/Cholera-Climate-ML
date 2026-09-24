# Weekly Early-Warning Model-Selection Decision

## Decision status

**Decision:** retain Weekly V5 as the official research baseline for both cholera
emergence and persistence. Preserve Weekly V6 as an experimental feature study; do
not delete or rewrite its results. Neither version is approved for operational public-
health deployment.

This decision concerns a screening and prioritization system, not an automated
outbreak declaration system. For early warning, missed events are particularly costly,
so recall must be interpreted together with precision, specificity, calibration, and
alert workload. Accuracy alone is not an adequate selection criterion under class
imbalance.

## Evidence used

The comparison uses four paired expanding chronological outer folds. Model family and
threshold selection occur only within each outer training period using a later inner-
validation block. Every outer test block occurs after the observations used for model
and threshold selection. V5 and V6 are evaluated on the same rows and folds.

| Task and version | Accuracy | Balanced accuracy | ROC-AUC | Average precision | Precision | Recall | Specificity | F1 | Brier score | False-alert rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Emergence V5 | 0.548 | 0.608 | 0.651 | 0.181 | 0.150 | 0.684 | 0.532 | 0.246 | 0.143 | 0.468 |
| Emergence V6 | 0.568 | 0.577 | 0.663 | 0.200 | 0.140 | 0.588 | 0.566 | 0.227 | 0.135 | 0.434 |
| Persistence V5 | 0.577 | 0.543 | 0.693 | 0.775 | 0.602 | 0.771 | 0.316 | 0.676 | 0.221 | 0.684 |
| Persistence V6 | 0.566 | 0.542 | 0.620 | 0.641 | 0.603 | 0.707 | 0.376 | 0.651 | 0.260 | 0.624 |

Source artifacts:

- `modeling/weekly_v6_existing_nested/nested_metrics.csv`
- `modeling/weekly_v6_existing_nested/v5_v6_metric_deltas.csv`
- `modeling/weekly_v6_existing_nested/*_nested_predictions.csv`
- `modeling/weekly_v6_existing_nested/*_fold_selections.csv`
- `modeling/weekly_v6_existing_nested/summary.json`

## Interpretation

### Emergence

V6 improves ranking and calibration modestly: ROC-AUC increases from 0.651 to 0.663,
average precision from 0.181 to 0.200, Brier score decreases from 0.143 to 0.135, and
the false-alert rate decreases from 0.468 to 0.434. At the nested-selected operating
thresholds, however, recall decreases from 0.684 to 0.588 and F1 decreases from 0.246
to 0.227. Because emergence warning prioritizes sensitivity to newly emerging events,
these threshold-level losses prevent V6 from replacing V5.

The V6 emergence model remains scientifically useful as an experimental candidate.
Its improved ranking may support a better operating point after threshold retuning,
but that hypothesis must be tested without using the final evaluation outcomes to
choose the threshold.

### Persistence

V6 does not improve persistence prediction. ROC-AUC decreases from 0.693 to 0.620,
average precision from 0.775 to 0.641, F1 from 0.676 to 0.651, and the Brier score
worsens from 0.221 to 0.260. The reduction in false alerts does not compensate for
the loss of discrimination, calibration, and recall. V5 remains the persistence
baseline; V6 is not a persistence candidate.

## Repository policy

1. Treat `modeling/weekly_v5/` and the V5 model artifacts as the official weekly
   research baseline.
2. Treat `modeling/weekly_v6_existing_nested/` and the V6 feature dataset as an
   immutable experimental result.
3. Do not describe either model as validated for deployment, diagnosis, clinical
   decision-making, or automatic outbreak declaration.
4. Do not tune a new threshold on the same outer-fold outcomes and then report those
   outcomes as independent confirmation.
5. Record every future candidate against the same V5 baseline using chronological,
   leakage-safe evaluation and row-level predictions.

## Promotion criteria for a future candidate

A future model may replace V5 only after it demonstrates a practically meaningful and
stable benefit on newly arriving or genuinely untouched weeks. The evaluation must:

- predefine the warning horizon, target, alert threshold, and acceptable alert budget;
- prioritize recall while reporting precision, specificity, F1, ROC-AUC, average
  precision, calibration/Brier score, confusion counts, and false-alert workload;
- report uncertainty intervals and performance by time period and state or region;
- document missingness, reporting delays, and data availability at prediction time;
- compare against V5 and simple seasonal/persistence baselines on identical rows; and
- undergo prospective shadow validation and public-health expert review before use.

An aspirational score such as 0.85 is not a universal release threshold. Required
performance must be tied to the intended alert workload, event prevalence, cost of
missed outbreaks, and prospective evidence. A model with high accuracy but poor event
recall or excessive false alerts is not suitable for early warning.

## Reproduction

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\data\build_weekly_v5_dataset.py
.\.venv\Scripts\python.exe modeling\train_weekly_v5.py
.\.venv\Scripts\python.exe scripts\data\build_weekly_v6_existing.py
.\.venv\Scripts\python.exe modeling\train_weekly_v6_nested.py
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q
```

The prospective model artifacts are convenience outputs fitted on all currently
available observations. They are not independent validation evidence and must not be
presented as deployment-ready models.
