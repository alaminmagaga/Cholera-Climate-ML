# Emergence And Persistence Paper Implementation Plan

## Objective

Build the transition-forecasting paper:

**Spatiotemporal Forecasting of Cholera Emergence and Persistence Across Nigerian States Using Climate, Spatial Spillover, and Structural Vulnerability Indicators**

## Current Status

The transition feasibility audit is complete.

Current verified counts from the existing panel:

- valid consecutive state-month pairs: `1369`
- emergence events (`inactive -> active`): `165`
- persistence events (`active -> active`): `212`
- inactive controls (`inactive -> inactive`): `833`
- active resolution events (`active -> inactive`): `159`

This is sufficient to proceed with model-building.

## Implementation Sequence

### Phase 1: Lock the transition dataset

Use exact consecutive month pairs only.

Tasks:

1. finalize the transition-pair dataset
2. preserve:
   - state
   - zone
   - predictor month
   - forecast month
   - current activity
   - next-month activity
   - transition label

Deliverable:

- final transition dataset for modeling

### Phase 2: Create task-specific datasets

Build two separate modeling datasets.

#### Emergence dataset

Restrict to states inactive at month `t`.

- target `1`: inactive -> active
- target `0`: inactive -> inactive

#### Persistence dataset

Restrict to states active at month `t`.

- target `1`: active -> active
- target `0`: active -> inactive

Deliverables:

- emergence_modeling_dataset.csv
- persistence_modeling_dataset.csv

### Phase 3: Add task-relevant features

Local epidemiological features:

- months since previous activity
- current inactive-spell length
- current active-spell length
- recent burden history
- historical activity frequency

Climate features:

- rainfall
- rainfall anomaly
- recent rainfall totals
- temperature
- humidity proxy
- surface-water exposure

Structural features:

- water access
- sanitation access
- poverty
- population density

Spatial spillover features:

- neighboring active-state count
- neighboring active-state proportion
- neighboring-state mean burden
- neighboring-state maximum burden
- recent neighboring-state growth

### Phase 4: Build baseline models

Baselines:

1. historical state emergence rate
2. historical state persistence rate
3. seasonal emergence baseline
4. seasonal persistence baseline
5. neighboring-state warning rule
6. Logistic Regression

These baselines are mandatory because the paper’s value depends on whether spillover-aware ML actually beats simpler forecasting rules.

### Phase 5: Build non-spatial ML models

Candidate models:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost

Run emergence and persistence separately.

### Phase 6: Build spatial models

Spatial candidates:

- spatial-lag Logistic Regression
- ML models with explicit spillover features
- graph-informed model only if justified by data and performance

The graph model is optional and should only be kept if it offers real improvement beyond simpler spillover features.

### Phase 7: Validation

Primary evaluation:

- chronological train/development/test split

Secondary evaluation:

- rolling time-aware validation
- by-zone performance
- high-burden-state robustness

### Phase 8: Metrics

Report separately for emergence and persistence:

- PR-AUC
- recall
- precision
- F1
- ROC-AUC
- balanced accuracy
- false-negative rate
- false alerts
- event capture percentage

If probabilities are used operationally, add:

- Brier score
- calibration curve

### Phase 9: Interpretation

Required outputs:

- feature importance
- spillover ablation
- emergence vs persistence predictor comparison
- zone-level performance comparison
- state-level transition-risk summaries

## Required Outputs

1. locked transition modeling datasets
2. baseline results
3. non-spatial model results
4. spatial spillover comparison
5. emergence results pack
6. persistence results pack
7. manuscript evidence tables and figures

## Immediate Next Technical Task

Build the **task-specific emergence and persistence modeling datasets with spillover features**.
