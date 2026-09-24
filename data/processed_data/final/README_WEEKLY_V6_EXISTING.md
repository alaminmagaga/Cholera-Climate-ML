# Weekly V6 Existing-Data Dataset

`cholera_weekly_early_warning_v6_existing.csv` extends V5 without downloading or
incorporating external data. It retains the same 1,776 state-week rows and 48
exact consecutive-week pairs while expanding the approved predictor manifest
from 38 to 63 columns.

Lag coverage is incomplete by design: exact lag-2 history is available for
89.6% of rows, lag 3 for 85.4%, and lag 4 for 81.2%. Availability indicators must
remain in the model, and missing values must be imputed within training folds.

This table is exploratory. Consult
`cholera_weekly_early_warning_v6_existing_qa.json` for the predictor allow-list
and leakage controls. Do not use target-prefixed fields, `emergence_target`, or
`persistence_target` as predictors.
