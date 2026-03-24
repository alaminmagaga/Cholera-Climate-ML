# Implementation Plan Summary

## Scope

- Geography: Nigeria
- Unit of analysis: state-month
- Task: binary cholera outbreak prediction
- Target: `outbreak_binary`

## Core Workflow

1. Compile NCDC cholera outcomes into a state-month table.
2. Standardize Nigeria state boundaries.
3. Aggregate CHIRPS rainfall features by state-month.
4. Aggregate ERA5 temperature and humidity features by state-month.
5. Prepare static vulnerability indicators from JMP, WorldPop, and poverty data.
6. Summarize JRC Global Surface Water layers by state.
7. Merge all predictors into a single final modeling dataset.
8. Run QA checks for duplicates, missingness, invalid months, and state-name mismatches.
9. Train Logistic Regression and Random Forest models.
10. Evaluate with a time-aware split and prioritize recall.
11. Export the final dataset, one trained model, one importance chart, one risk map, and one short report.

## Minimal Variable Set

- Target: `outbreak_binary`
- Climate: `rainfall_total`, `rainfall_anomaly`, `rainfall_lag1`, `temp_mean`, `temp_max`, `humidity_proxy`
- WASH: `improved_water_access`, `improved_sanitation_access`
- Population and vulnerability: `population_total`, `population_density`, `poverty_rate`
- Water environment: `surface_water_occurrence_mean`, `seasonal_water_fraction`, `maximum_water_extent_fraction`
