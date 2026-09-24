# Severity Paper Implementation Plan

## Objective

Build a paper on the **severity of monthly reported cholera burden** across Nigerian states, focusing on burden magnitude rather than binary activity or transition forecasting.

## Implementation Sequence

### Phase 1: Define the analytic cohort

1. Start from the cleaned primary 2018-2025 state-month panel.
2. Restrict the main severity analysis to **active state-months**:
   - `cholera_cases > 0`
3. Build alternative cohorts for sensitivity analysis:
   - all state-months
   - active months only
   - high-burden active months only

### Phase 2: Define the outcome

Primary candidate outcomes:

1. `cholera_cases`
2. `log1p(cholera_cases)`
3. `incidence_per_100k`

Secondary candidate outcome:

4. burden severity class such as:
   - low
   - moderate
   - high

Recommended default:

- main outcome: `log1p(cholera_cases)` among active state-months
- secondary outcome: `incidence_per_100k`

### Phase 3: Build severity features

Use predictors already available or derivable from the current panel:

- rainfall
- rainfall anomaly
- rainfall lag
- temperature
- humidity proxy
- water access
- sanitation access
- poverty rate
- population
- population density
- surface-water indicators
- month and season
- prior cholera burden history

Add burden-history features:

- previous-month cases
- previous-month incidence
- rolling 3-month average burden
- rolling 6-month average burden
- prior active-month count
- previous severe-month indicator

### Phase 4: Audit the target distribution

Produce descriptive outputs:

- histogram of case counts
- histogram of incidence per 100,000
- share of zero months in the all-month cohort
- by-state burden summary
- by-zone burden summary
- heavy-tail diagnostics

This phase determines whether the paper should rely on:

- regression on transformed burden
- count models
- two-stage models

### Phase 5: Build baseline models

Baselines:

1. state historical mean burden
2. seasonal historical mean burden
3. previous-month burden baseline
4. simple linear regression baseline

### Phase 6: Build candidate models

Candidate models:

- Linear Regression on `log1p(cases)`
- Elastic Net Regression
- Random Forest Regressor
- XGBoost Regressor
- LightGBM Regressor
- CatBoost Regressor

Count-model candidates if needed:

- Poisson regression
- Negative Binomial regression

### Phase 7: Validation design

Use strict temporal testing:

- development on earlier periods
- final test on later unseen periods

Secondary checks:

- performance by zone
- performance by high-burden vs low-burden states
- active-only versus all-month cohort comparison

### Phase 8: Evaluation metrics

For regression:

- RMSE
- MAE
- R-squared
- Spearman correlation

For count/health interpretation:

- error by burden decile
- underprediction rate among severe months
- top-burden capture analysis

### Phase 9: Interpretation outputs

- feature importance
- SHAP analysis for best tree-based model
- partial dependence or ALE for top predictors
- state burden ranking
- zone-level severity comparison

## Required Outputs

1. severity cohort dataset
2. burden target audit
3. baseline comparison table
4. regression/count model comparison
5. subgroup error analysis
6. severity paper results pack

## Immediate Next Technical Task

Build a **severity cohort audit** from the primary panel:

- active-month count
- target distributions
- burden by year
- burden by zone
- burden by state

That audit should come before model selection.
