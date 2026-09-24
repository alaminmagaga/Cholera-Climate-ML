# Feature engineering

`build_primary_temporal_features.py` constructs temporal, lagged, rolling, seasonality, interaction, and outbreak-history variables for the primary panel.

## Rules

- Sort by state and period before creating lags.
- Group every lag/rolling operation by state.
- Outcome-history variables must be shifted so month `t` never sees its own or a future outcome.
- Record the earliest month lost to each lag/window.
- Features used for forecasting must have a defensible availability date.
- Do not compute normalization statistics across locked future months.

Outputs are stored in `data/processed_data/final/` with `_temporal_features` in the name and an accompanying QA JSON. Downstream forecast-ready exports may select from these features.
