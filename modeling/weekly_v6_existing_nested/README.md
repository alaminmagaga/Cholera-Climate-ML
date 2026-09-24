# V6 Existing-Data Nested Evaluation

This experiment tests whether additional features derived exclusively from the
existing repository improve weekly early warning. No external dataset was added.
V5 and its locked 2024 evaluation remain unchanged.

## Added features

- Exact two-, three- and four-week case and outbreak lags
- Explicit lag-availability indicators
- Current outbreak run length
- Weeks since the last observed outbreak
- Surveillance gap before the forecast origin
- Cyclical epidemiological-week encoding
- Rainfall and temperature changes
- Climate interactions with water, sanitation, poverty and surface water

Exact dates are used for every case-history join. An absent week remains missing;
the pipeline never substitutes the previous available row.

## Evaluation

V5 and V6 use the same four expanding chronological outer folds. Within each
outer training period, a later inner-validation block selects the algorithm and
threshold. Each outer test block is later than every observation used to select
its model and threshold.

This is an exploratory nested estimate across available data, not a replacement
for an untouched prospective test set.

## Results

| Task and dataset | ROC-AUC | PR-AUC | Precision | Recall | F1 | Specificity | Brier | False-alert rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Emergence V5 | 0.651 | 0.181 | 0.150 | 0.684 | 0.246 | 0.532 | 0.143 | 0.468 |
| Emergence V6 | 0.663 | 0.200 | 0.140 | 0.588 | 0.227 | 0.566 | 0.135 | 0.434 |
| Persistence V5 | 0.693 | 0.775 | 0.602 | 0.771 | 0.676 | 0.316 | 0.221 | 0.684 |
| Persistence V6 | 0.620 | 0.641 | 0.603 | 0.707 | 0.651 | 0.376 | 0.260 | 0.624 |

V6 modestly improves emergence ranking, calibration, specificity and false-alert
rate, but reduces recall and F1. V6 materially worsens persistence discrimination
and calibration. V5 therefore remains the official weekly baseline for both tasks.
The V6 emergence artifact may be retained as a prospective experimental candidate,
but it does not replace the baseline and must be threshold-retuned and evaluated on
newly arriving weeks before any operational consideration. V6 is not selected for
persistence.

Neither candidate is approved for deployment. They are fitted on all currently
available observations and require evaluation on newly arriving weeks.

See `../../docs/research_outputs/WEEKLY_MODEL_SELECTION.md` for the formal decision,
operating-priority rationale, and promotion criteria.

## Artifacts

- `nested_metrics.csv`: aggregate paired rolling metrics.
- `v5_v6_metric_deltas.csv`: direct V6-minus-V5 differences.
- `*_nested_predictions.csv`: outer-fold predictions.
- `*_fold_selections.csv`: inner-selected algorithms and thresholds.
- `summary.json`: complete evaluation and prospective-candidate metadata.

Reproduce with:

```powershell
.\.venv\Scripts\python.exe scripts\data\build_weekly_v6_existing.py
.\.venv\Scripts\python.exe modeling\train_weekly_v6_nested.py
```
