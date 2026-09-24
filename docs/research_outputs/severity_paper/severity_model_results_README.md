# Severity Model Results

- Main cohort: `active state-months only`
- Train rows: `202`
- Validation rows: `76`
- Test rows: `148`
- Feature count: `50`
- Best validation model: `lightgbm`
- Test MAE on log target: `1.165853`
- Test RMSE on log target: `1.488979`
- Test MAE in case counts: `39.217069`
- Test RMSE in case counts: `143.355164`
- Test Spearman correlation on case counts: `0.103154`
- Test top-decile burden capture: `0.466667`

## Notes

- The active-month cohort is the primary severity cohort.
- The target is `log1p(cholera_cases)` to stabilize heavy-tailed burden values.
- Current-month case-derived leakage features were excluded from the predictor set.