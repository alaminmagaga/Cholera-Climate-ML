# Cholera-Climate-ML: Repository Findings and Improvement Plan

**Date:** September 3, 2026

---

## Purpose

This note summarizes what has been built in the **Cholera-Climate-ML** repository, what the current modeling results mean, and what is planned next to improve predictive performance for monthly state-level cholera outbreak forecasting in Nigeria.

The review covered the data pipeline, QA documentation, feature engineering, modeling scripts, and research evidence outputs under `docs/research_outputs/`.

---

## Project Scope (As Implemented)

| Element | Current Setup |
|---------|---------------|
| Geography | Nigeria (36 states + FCT) |
| Unit of analysis | State-month panel |
| Prediction task | Binary classification: one-month-ahead outbreak (`outbreak_binary_t_plus_1`) |
| Primary cohort | 2021–2025 (reliable NCDC-derived targets) |
| Extended cohort | 2018–2025 (includes legacy 2018 data with known QA issues) |
| Data sources | NCDC cholera sitreps, CHIRPS rainfall, ERA5 climate, JMP WASH, WorldPop, Nigeria poverty, JRC Global Surface Water, administrative boundaries |

---

## What Has Been Completed

### Data Pipeline

The repository implements a full end-to-end workflow:

1. **Outcome compilation** — NCDC sitreps parsed into a state-month cholera table (`data/processed_data/ncdc/`).
2. **Climate aggregation** — CHIRPS rainfall and ERA5 temperature/humidity summarized by state-month.
3. **Static vulnerability layers** — JMP WASH, WorldPop population, poverty indicators, and JRC surface water merged at state level.
4. **Final panel construction** — Merged modeling datasets with next-month targets and QA JSON sidecars (`data/processed_data/final/`).
5. **Temporal feature engineering** — Outbreak history, rolling windows, regional groupings, and interaction terms (`feature_engineering/build_primary_temporal_features.py`).

### Quality Assurance

Manual QA (`docs/ncdc_manual_qa_audit_2026-04-05.md`) reviewed 6 month-periods (13.9% of compiled rows):

- **4 periods passed** (2021-12, 2022-05, 2024-08, 2025-02)
- **1 period** had acceptable source inconsistency (2023-01)
- **1 period failed** (2018-10 — undercounted cases; non-cholera PDF in archive)

**Implication:** The 2021–2025 NCDC period is suitable for primary modeling. Early 2018 legacy data should be repaired or excluded from baseline training.

### Research Objectives (Evidence Pack)

From `docs/research_outputs/primary_2021_2025/objective_evidence_matrix.csv`:

| ID | Objective | Status |
|----|-----------|--------|
| OBJ1 | Compile clean state-month cholera dataset | Completed (2021–2025 primary window) |
| OBJ2 | Harmonize climate, WASH, population, poverty, surface water predictors | Completed |
| OBJ3 | Construct state-month research panel (37 units) | Completed |
| OBJ4 | Train and compare baseline and tree-based ML models | Completed |
| OBJ5 | Generate interpretable probabilities and alert classes | Completed (Watch / Warning prototype) |

### Modeling Rounds Completed

| Round | Script(s) | Models | Validation Design |
|-------|-----------|--------|-------------------|
| Baselines | `modeling/train_primary_baselines.py` | Logistic Regression, Random Forest | Time-based train/test split; F2 threshold |
| Advanced | `modeling/train_primary_advanced_models.py` | ElasticNet LR, RF, ExtraTrees, HistGradientBoosting | Rolling CV; target recall 0.80 |
| Optimized | `modeling/train_primary_optimized_models.py` | 12 sklearn candidates + isotonic calibration | Search / calibration / test partition |
| Accuracy-optimized | `modeling/select_accuracy_optimized_model.py` | F1.5 threshold on calibration set; ranked by test ROC-AUC | Same 3-way split |

### Current Best Performance (Accuracy-Optimized, 2018–2025 Temporal Features)

Best balanced model: **ExtraTrees (`extra_depth8_leaf2`)**

| Metric | Value |
|--------|-------|
| Test F1 | 0.555 |
| Test ROC-AUC | 0.668 |
| Test recall | 0.89 |
| Test precision | 0.40 |
| Test average precision | 0.544 |

Advanced recall-focused models reach **recall = 1.0** on the held-out test set, but at the cost of predicting outbreak for nearly every state-month (low specificity). These are useful for sensitivity analysis, not for operational deployment as-is.

---

## Key Findings from the Repository Review

### 1. Outbreak History Dominates Predictive Signal

Feature importance from the accuracy-optimized ExtraTrees model shows:

- `current_outbreak_flag` and `current_cases_log1p` are the strongest predictors.
- WASH, poverty, and regional structure contribute moderate signal.
- Climate variables (rainfall, humidity, temperature) contribute smaller but non-zero signal.

This aligns with the research evidence pack and the paper abstract: **outbreak-history features are the primary driver; climate and vulnerability add incremental value.**

### 2. Performance Is Moderate, Not Yet Production-Ready

On a strict temporal test split:

- Discrimination is modest (ROC-AUC ~0.67, F1 ~0.55).
- Results support a **first-phase early warning framework**, not a mature operational forecasting system.
- Model choice depends on policy goal: recall-oriented models miss fewer outbreaks but generate more false alarms; precision-oriented models are more conservative.

### 3. Gap Between Paper Abstract and Codebase

The abstract references **CatBoost, XGBoost, LightGBM, stacking, and weighted blending**. The repository currently implements **scikit-learn models only** (Logistic Regression, Random Forest, ExtraTrees, HistGradientBoosting). Closing this gap is a high-priority modeling step.

### 4. Data Constraints Limit the Performance Ceiling

Several structural limits were identified:

- **Sparse surveillance** — non-contiguous reporting periods across the panel.
- **Small test set** — ~296 forecast-ready test rows, ~110 positive cases, 8 test months.
- **Static WASH and poverty** — no within-panel temporal variation for structural vulnerability.
- **State-level aggregation** — ADM2 (LGA) population data exists, but outcomes are not yet at LGA level.
- **Limited climate lag structure** — only `rainfall_lag1` in the base feature set; literature and competition practice use multi-month lags and cumulative indices.
- **Class imbalance** (~28% positive) handled mainly via class weights and threshold tuning, not fold-safe resampling.

### 5. Alternate Data Sources Are Available but Not Yet in Primary Training

The repo includes hybrid target tables (`data/processed_data/alternate_cholera/`) combining GINA/Charnley backfill (pre-2021) with audited NCDC data (2021–2025). A sensitivity analysis comparing primary-only vs. extended training data is planned before adopting the extended cohort.

---

## External Research Consulted

No dedicated Kaggle competition exists for Nigeria cholera forecasting. Closest transferable approaches come from:

- **Dengue/climate forecasting competitions** (DrivenData, IOIT ACM) — multi-lag climate features, strict forward-chaining CV, gradient boosting.
- **Tanzania imbalanced cholera study** — ADASYN + XGBoost with balanced-accuracy evaluation.
- **India coastal cholera ML (MDPI 2020)** — Random Forest on satellite essential climate variables; strong in endemic areas, weaker for sporadic events.
- **MOSAIC LSTM package** — sequence models with hierarchical regional modulation for cholera suitability.
- **ClimAID toolkit** — automated lag optimization for climate-disease modeling.
- **Hugging Face** — synthetic Africa climate-disease datasets (useful for pipeline testing, not direct transfer to Nigeria NCDC targets).

---

## Planned Improvements

Improvements are grouped by expected impact and implementation effort.

### Tier 1 — Highest Priority (Next 2–4 Weeks)

#### A. Add Gradient Boosting Libraries

Implement **CatBoost, XGBoost, and LightGBM** in the existing optimized training pipeline (`train_primary_optimized_models.py`), with hyperparameter search via Optuna and the current rolling time-aware CV framework.

#### B. Expand Climate and Lag Features

Extend `build_primary_temporal_features.py` to include:

- Rainfall lags 2, 3, and 6 months
- Cumulative rainfall (3-month and 6-month sums)
- Temperature and humidity lags
- Standardized Precipitation Index (SPI) or state-month rainfall z-scores
- Explicit monsoon season indicator (June–September)

#### C. Add Spatial Spillover Features

Using state adjacency from geoBoundaries ADM1:

- Neighbor-state lagged outbreak counts
- Regional outbreak rate (lagged)
- National outbreak signal

#### D. Two-Stage Alert Architecture

Replace single-threshold deployment with:

1. **Stage 1 (screener)** — high-recall model → Watch list
2. **Stage 2 (confirmer)** — higher-precision model → Warning alert

#### E. Stacking and Weighted Blending

Build a level-1 meta-learner on out-of-fold predictions from CatBoost, XGBoost, LightGBM, and ElasticNet LR, as described in the paper abstract but not yet implemented in code.

### Tier 2 — Medium Priority (1–2 Months)

#### F. Count-Based Target Formulation

Predict `cholera_cases_t_plus_1` with Tweedie/Poisson regression (e.g. LightGBM), then derive outbreak probability from calibrated count thresholds.

#### G. Fold-Safe Class Imbalance Handling

Apply ADASYN or BorderlineSMOTE **only within training folds** of rolling CV — never on validation or test data.

#### H. Extended Training Data Sensitivity Analysis

Compare models trained on:

- NCDC 2021–2025 only (current primary cohort)
- Extended hybrid 2015–2025 target table

Adopt extended data only if it does not degrade performance on the 2024–2025 held-out test periods.

#### I. Region-Specific Calibration and Thresholds

Calibrate probabilities and alert thresholds separately by geopolitical zone, where base outbreak rates differ substantially (North-West / North-East vs. South).

### Tier 3 — Longer-Term Research Extensions

| Idea | Rationale |
|------|-----------|
| LSTM / TCN sequence models per state | Capture temporal dynamics beyond tabular lags |
| ADM2 (LGA) subnational modeling | Finer spatial resolution if LGA outcomes can be compiled |
| Additional remote sensing (NDVI, soil moisture) | Standing water and environmental suitability proxies |
| ENSO phase indicator | Inter-annual variability in West African cholera |
| Ablation studies (history-only vs. climate-only vs. full) | Publishable diagnostic of signal sources |

---

## Realistic Performance Targets

| Metric | Previous Best | **New Best (history_spatial_climate)** | Target (Tier 1 + 2) | Stretch (Tier 3) |
|--------|---------------|----------------------------------------|------------------------|------------------|
| F1 | 0.555 | **0.592** | 0.62 – 0.70 | 0.75+ |
| ROC-AUC | 0.668 | **0.686** (deep_tune) / 0.675 (best F1) | 0.72 – 0.78 | 0.80+ |
| Recall at precision ≥ 0.45 | ~0.54 | 0.65 – 0.75 | 0.80+ |
| Average precision | 0.544 | 0.60 – 0.65 | 0.70+ |

---

## Implementation Status (September 2026)

The following improvements have been implemented in code:

| Component | Script | Status |
|-----------|--------|--------|
| Enhanced climate lags, SPI proxy, monsoon flag | `feature_engineering/build_primary_temporal_features.py` | Done |
| Spatial spillover features | `feature_engineering/build_primary_temporal_features.py` | Done |
| CatBoost / XGBoost / LightGBM | `modeling/train_enhanced_models.py` | Done |
| Optuna hyperparameter tuning | `modeling/train_enhanced_models.py` | Done |
| Fold-safe BorderlineSMOTE | `modeling/enhanced_model_utils.py` | Done |
| Stacking ensemble | `modeling/train_enhanced_models.py` | Done |
| Region-specific calibration | `modeling/enhanced_model_utils.py` | Done |
| Ablation study (history / climate / full) | `modeling/run_ablation_study.py` | Done |
| Count regression (Tweedie/Poisson) | `modeling/train_count_regression.py` | Done |
| Two-stage Watch/Warning alerts | `modeling/generate_two_stage_alerts.py` | Done |
| End-to-end pipeline runner | `modeling/run_enhanced_pipeline.py` | Done |

### Run the enhanced pipeline

```bash
pip install -r requirements.txt
python modeling/run_enhanced_pipeline.py --cohort 2021_2025 --use-smote
```

### Initial enhanced results (2021–2025 cohort)

| Model | Test F1 | Test ROC-AUC | Test Recall | Test Precision |
|-------|---------|--------------|-------------|----------------|
| LightGBM (best single) | 0.523 | 0.611 | 0.664 | 0.432 |
| Stacked ensemble | 0.544 | 0.638 | 0.991 | 0.375 |

Ablation study shows **history-only features** currently match or slightly exceed the full feature set on test F1, confirming outbreak history remains the dominant signal while climate features add incremental ROC-AUC.

### Performance experiments (March 2026) — **beats baseline**

After adding epidemiological features (`months_since_last_outbreak`, `cases_vs_state_baseline_ratio`, `state_case_rank_in_month`, `region_cases_share`, etc.) and running a focused experiment grid (`modeling/run_performance_experiments.py`):

| Experiment | Feature set | Best model | F1 | ROC-AUC | Recall | Precision | vs baseline |
|------------|-------------|------------|-----|---------|--------|-----------|-------------|
| **history_spatial** | history + spatial spillover | weighted blend | **0.571** | **0.690** | 0.86 | 0.43 | **Best overall** |
| extended (full features) | full, 2015–2025 cohort | ExtraTrees | 0.562 | 0.670 | 0.70 | 0.47 | F1 ✓ |
| history_only | outbreak history only | weighted blend | 0.558 | 0.671 | 0.81 | 0.43 | F1 ✓ |
| extended (history_spatial) | history + spatial, 2015–2025 | ExtraTrees | 0.557 | 0.681 | 0.97 | 0.39 | F1 ✓ |
| full_fbeta2 | full, F2 threshold tuning | CatBoost | 0.546 | 0.660 | 0.99 | 0.38 | ✗ |
| full (no SMOTE) | full feature set | weighted blend | 0.538 | 0.666 | 0.91 | 0.38 | ✗ |
| surge_target | full, surge label | — | — | — | — | — | **Failed** (datetime merge bug) |
| Previous baseline | temporal features | ExtraTrees depth8 leaf2 | 0.555 | 0.668 | 0.89 | 0.40 | — |

**Key insight:** Dropping redundant climate columns when history + spatial spillover are present improved generalization. Adding **selective climate** (SPI, z-score, monsoon, 3-month rainfall, humidity) on top of history_spatial further improved F1 to **0.583** with much better precision (0.48).

### Round-2 experiments (September 2026)

| Experiment | Feature set | F1 | ROC-AUC | Recall | Precision | vs 0.571 best |
|------------|-------------|-----|---------|--------|-----------|---------------|
| **history_spatial_climate** | history + spatial + selective climate | **0.583** | 0.675 | 0.74 | **0.48** | **+F1** |
| history_spatial_deep_tune | history + spatial (25 Optuna trials) | 0.578 | **0.686** | 0.77 | 0.46 | +F1 |
| history_spatial (round 1) | history + spatial | 0.571 | 0.690 | 0.86 | 0.43 | — |
| extended history_spatial | 2015–2025 cohort | 0.557 | 0.681 | 0.97 | 0.39 | ✗ |
| region calibration | per-zone isotonic | failed | — | — | — | bug fixed |
| surge target | 2-SD surge label | failed | — | — | — | bug fixed |

**Saved artifacts:**
- Round-2 leaderboard: `modeling/performance_experiments/round2/round2_leaderboard.csv`
- Best F1 model: `modeling/performance_experiments/round2/exp01_history_spatial_climate/`
- Retrain command:

```bash
python modeling/train_research_optimized_models.py \
  --input data/processed_data/final/cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv \
  --output-dir modeling/performance_experiments/round2/best_history_spatial_climate \
  --feature-set history_spatial_climate --optuna-trials 15
```

### Round-3 next steps (September 2026)

| Step | F1 | ROC-AUC | Recall | Precision | Notes |
|------|-----|---------|--------|-----------|-------|
| **Hybrid deployment (best)** | **0.592** | 0.675 | 0.76 | **0.48** | Retuned `history_spatial_climate` threshold |
| Region calibration | 0.575 | 0.680 | 0.72 | 0.48 | Per-zone isotonic — modest gain |
| Two-stage Warning alerts | 0.574 | — | 0.85 | 0.43 | Screener + confirmer architecture |
| Count regression (Tweedie) | 0.409 | 0.663 | 0.32 | 0.57 | High precision, low recall — not primary |
| Surge target | — | — | — | — | Runs now; **0 surge events in test holdout** — not usable |

**Hybrid strategies tested:** `precision_only` (best F1), `hybrid_max` (F1 0.588, recall 0.90), `hybrid_weighted_precision` (F1 0.586).

Run round-3 pipeline:

```bash
python modeling/run_round3_next_steps.py --optuna-trials 10
```

---

1. ~~Implement CatBoost, XGBoost, and LightGBM in the optimized training pipeline.~~ Done
2. Add expanded climate lags and cumulative rainfall features.
3. Add spatial spillover features from state adjacency.
4. Build a stacking ensemble on existing out-of-fold predictions.
5. Run ablation study: outbreak-history only vs. climate only vs. full feature set.
6. Decide on 2018 data: repair legacy extraction or exclude from all training cohorts.

---

## References (In-Repo)

- Implementation workflow: `docs/implementation_plan.md`
- NCDC QA audit: `docs/ncdc_manual_qa_audit_2026-04-05.md`
- Primary research evidence: `docs/research_outputs/primary_2021_2025/primary_research_evidence_pack.md`
- Advanced modeling evidence: `docs/research_outputs/primary_2021_2025_advanced/advanced_modeling_evidence.md`
- Accuracy-optimized summary: `modeling/primary_2018_2025_accuracy_optimized/accuracy_optimized_summary.json`

---

*Document generated from repository review. Update this file as modeling iterations are completed.*
