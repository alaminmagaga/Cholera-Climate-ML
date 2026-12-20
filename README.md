# Nigeria Cholera Climate–Vulnerability Machine Learning Research

## Research status

This repository contains a retrospective, state-month machine-learning study of reported cholera activity in Nigeria. It integrates surveillance outcomes with climate, water and sanitation, poverty, population, and surface-water indicators to study spatial-temporal patterns and estimate outbreak risk.

**Current status: research-grade retrospective prototype. It is not approved for autonomous outbreak declaration, clinical decisions, or public-health deployment.** Model output should be treated as a prioritization signal for epidemiologists and surveillance teams. Prospective shadow validation is required before operational use.

## Quick orientation

| Item | Current definition |
|---|---|
| Geography | Nigeria: 36 states and the Federal Capital Territory (37 units) |
| Unit of analysis | State-month |
| Main period | 2018–2025 |
| Main binary target | `outbreak_binary` |
| Main panel size | 1,591 state-month rows |
| Observed state-months with activity | 426 (26.78%) |
| Primary task | Retrospective binary outbreak classification |
| Secondary tasks | Active-month severity; high burden; emergence and persistence transitions |
| Locked evaluation months | 2024-02 through 2024-08, plus 2025-02 |
| Main result | Moderate discrimination with high recall but substantial false-alert burden |

Start with these files:

- Research evidence: [`docs/research_outputs/paper_2018_2025/paper_research_evidence_pack.md`](docs/research_outputs/paper_2018_2025/paper_research_evidence_pack.md)
- Model comparison: [`docs/research_outputs/paper_2018_2025/model_performance_comparison_table.csv`](docs/research_outputs/paper_2018_2025/model_performance_comparison_table.csv)
- Earlier manuscript drafts (**superseded; reference lists contain unverified and fabricated citations, so do not cite or reuse them**): [`docs/research_outputs/paper_2018_2025/`](docs/research_outputs/paper_2018_2025/). Use [`CITATION_CORRECTIONS.md`](docs/research_outputs/paper_2018_2025/CITATION_CORRECTIONS.md) and [`references_verified.bib`](docs/research_outputs/paper_2018_2025/references_verified.bib) instead.
- Operational-policy audit: [`modeling/early_warning_policy_study/study_summary.json`](modeling/early_warning_policy_study/study_summary.json)
- Weekly model-selection decision: [`docs/research_outputs/WEEKLY_MODEL_SELECTION.md`](docs/research_outputs/WEEKLY_MODEL_SELECTION.md)
- Data guide: [`data/README.md`](data/README.md)
- Modeling guide: [`modeling/README.md`](modeling/README.md)
- External collaboration protocol: [External model-improvement challenge](#external-model-improvement-challenge)
- **Latest result and how to replicate it: [Weekly emergence/persistence benchmark](#weekly-emergencepersistence-benchmark-latest-result)**

## Weekly emergence/persistence benchmark (latest result)

This is the most rigorous evaluation in the repository and the recommended starting point for anyone continuing the work.

**Task.** Forecast, one week ahead and for each of the 37 units, whether a state will report cholera. The task is split into two separate problems:

- *emergence*: next-week activity in a state with no reported cases this week;
- *persistence*: next-week activity in a state with cases this week.

Rows are built only from weeks exactly seven days apart: 48 week pairs and 1,776 state-rows, from 2018, 2021 and 2024.

**Protocol.** Nested rolling-origin evaluation: 12 initial weeks, then four chronological outer test blocks. Inside each outer training set, the last 25% of weeks are used to choose the model family (logistic regression, balanced random forest or balanced Extra Trees) and the alert threshold (maximum F1 with recall ≥ 0.75). Test weeks are never used for fitting, selection or thresholding. Seven simple baselines and five leave-one-feature-group-out ablations are run through exactly the same folds and threshold rule. Uncertainty comes from a 2,000-sample bootstrap that resamples whole weeks, paired across methods.

**Main findings** (pooled outer-fold test sets: 1,058 emergence rows with 114 events, 274 persistence rows with 157 events):

| Task | Full 38-feature ensemble | Best simple baseline | Paired difference (95% CI) |
|---|---|---|---|
| Emergence | ROC-AUC 0.651, AP 0.181, Brier 0.143 | State history rate: ROC-AUC 0.625. 3-feature logistic: AP 0.227, Brier 0.093 | ROC-AUC vs state history +0.027 [−0.014, 0.067]; Brier significantly worse than every baseline |
| Persistence | ROC-AUC 0.693, F1 0.676 | Current-cases logistic: ROC-AUC 0.731, F1 0.732 | ROC-AUC −0.039 [−0.119, 0.055]; F1 −0.057 [−0.115, −0.008] |

- At a one-week horizon the full ensemble is **not significantly better at ranking** than one- to three-variable surveillance baselines, and for persistence it is significantly worse on F1.
- Removing **climate** features does not significantly change ROC-AUC for either task. For emergence it does worsen calibration and F1.
- For persistence, only **outbreak history** matters significantly. For emergence, structural vulnerability and reporting/season features matter.
- The earlier **monthly** models (`primary_2018_2025_ensemble/`) reach F1 0.536–0.556 only by alerting on 93–100% of state-months. The rule "next month equals this month" achieves F1 0.552 at a 38% alert rate.

**Replicate it** (from the repository root, Python 3.14; about 15 minutes on a laptop):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt

# Optional: rebuild the weekly dataset from the processed NCDC/climate tables (already committed)
python scripts\data\build_weekly_v5_dataset.py

# Full-model nested evaluation (reproduces modeling/weekly_v6_existing_nested/)
python modeling\train_weekly_v6_nested.py

# Baselines, ablations and week-cluster bootstrap (writes modeling/weekly_baselines_ablation/)
python modeling\evaluate_weekly_baselines.py

# Monthly models vs the last-month rule
python modeling\evaluate_monthly_last_month_baseline.py

# Tests, including temporal-leakage checks
python -m pytest -p no:cacheprovider -q tests
```

Outputs in `modeling/weekly_baselines_ablation/`:

| File | Contents |
|---|---|
| `baseline_ablation_metrics.csv` | Every method: confusion counts, ROC-AUC, AP, F1, Brier, alert rate, bootstrap CIs |
| `paired_bootstrap_vs_v5.csv` | Paired differences (full model minus comparator) with 95% CIs |
| `per_fold_ranking_metrics.csv` | ROC-AUC/AP per outer fold, for checking temporal stability |
| `{emergence,persistence}_aligned_predictions.csv` | Row-level probabilities and alerts for every method on identical rows |
| `monthly_last_month_baseline.csv` | Monthly models vs the last-month rule on the 296-row held-out period |

Re-running the full-model evaluation reproduces the stored V5 predictions to within 1e-15 (seed 42).

**Ways to continue the work:** collect more consecutive weekly reports, especially the gaps in 2019–2020 and 2022–2023; distinguish explicit zero reports from states simply not listed (80% of state-weeks are currently such inferred zeros); test longer horizons (2–4 weeks); add sub-state data or flood and displacement indicators; and try sequence or graph models. Always compare against the baselines above, on the same rows.

## Publication and reporting framework

This repository is organized to support a peer-reviewed prediction-model manuscript. Reporting should follow the [TRIPOD+AI statement](https://www.bmj.com/content/385/bmj-2023-078378), which covers transparent reporting of prediction-model development and evaluation using regression or machine-learning methods. Risk of bias, methodological quality, and applicability should be assessed with [PROBAST+AI](https://www.bmj.com/content/388/bmj-2024-082505). Because the outcome data derive from routine public-health surveillance, the manuscript should also consider the [RECORD reporting guidance](https://www.record-statement.org/).

The presence of this documentation does **not** constitute a claim of full checklist compliance. Before submission, the authors must complete the current TRIPOD+AI checklist item by item, conduct and archive a PROBAST+AI assessment, and map applicable RECORD items to manuscript pages or supplementary material.

### Study classification

| Reporting field | Description |
|---|---|
| Study type | Retrospective observational prediction-model development and temporal evaluation study |
| Intended use | Research prioritization of Nigerian state-months for surveillance review |
| Target population | Nigerian states and FCT observed through the available NCDC reporting process |
| Index time | End of the predictor month, subject to source-specific data availability |
| Prediction horizon | Must be stated per experiment; the legacy primary binary task includes nowcasting-like and forecasting-oriented variants |
| Outcome | Reported cholera activity/outbreak status derived from NCDC situation reports |
| Model-development setting | State-month panel with temporally ordered development folds |
| Evaluation setting | Later held-out months from the same national surveillance system; not independent geographic external validation |
| Deployment status | Not deployed; candidate for prospective shadow validation only |

The distinction between contemporaneous classification, nowcasting, and true prospective forecasting must be explicit in every manuscript table and model claim. A model may be described as forecasting only when every predictor was available before the outcome window began.

### Publication metadata still requiring author confirmation

Before journal submission, add the final author list and affiliations, corresponding author, ORCID identifiers, funding statement, role of funders, conflict-of-interest declarations, ethics-review determination or waiver, data-use permissions, repository version/DOI, code license, data license, contributor roles using CRediT, acknowledgements, and a completed data/code availability statement. These cannot be inferred safely from the repository.

## Research question and objectives

The main question is:

> Can climate, vulnerability, environmental, and prior-outbreak information identify Nigerian state-months with reported cholera activity and support a defensible early-warning research framework?

The objectives are to:

1. construct a clean, harmonized state-month outcome dataset from NCDC situation reports;
2. preprocess rainfall, temperature, humidity, WASH, poverty, population, and surface-water predictors;
3. describe spatial, temporal, seasonal, and severity patterns;
4. assess same-month and lagged climate evidence;
5. compare climate-only, vulnerability, interaction, and temporal-history feature blocks;
6. train and compare interpretable, tree-based, boosting, and ensemble classifiers;
7. generate probabilities and research alert categories;
8. audit whether a fixed alert budget could support surveillance triage;
9. study severity among active state-months; and
10. separate new emergence from persistence using exact consecutive-month pairs.

## Main findings

- Higher-risk and recurrent states include Katsina, Zamfara, Bayelsa, Bauchi, and Kano.
- Reported activity peaks in July–September; July has the highest observed outbreak rate (approximately 41.1%).
- Outbreak-history features provide the largest measurable feature-group signal in the strongest tree-based evidence.
- Lagged climate information adds modest discrimination over same-month climate alone.
- Adding vulnerability blocks mechanically does not guarantee better out-of-sample performance; their contribution is mixed and model-dependent.
- Algorithms have similar recall-oriented F1 scores (roughly 0.53–0.56), while precision remains roughly 0.37–0.39.
- Low thresholds recover many events but produce too many false alerts.
- A top-10 emergence watch policy achieved 47.8% recall and 32.8% precision in development, but only 33.3% recall and 10.0% precision in the locked audit. It must not be promoted to operational use.

## Repository map

| Path | Purpose | Status |
|---|---|---|
| `data/` | Raw sources, boundaries, intermediate tables, final panels | Inputs and generated datasets |
| `scripts/download/` | Acquisition scripts | Reproducible where source services remain available |
| `scripts/data/` | Extraction, aggregation, merging, and export | Data preparation |
| `preprocessing/` | Reserved preprocessing module area | See folder guide |
| `feature_engineering/` | Temporal and history feature construction | Data-derived features |
| `exploration/` | EDA script, tables, and plots | Generated evidence |
| `modeling/` | Training programs and experiment outputs | Main experimental area |
| `Models/` | Serialized fitted estimators | Generated binary artifacts |
| `pipeline/` | Workflow and evidence-pack orchestration | Reproducibility entry points |
| `notebooks/` | Ordered, review-friendly workflow notebooks | Narrative reproduction |
| `visualizations/` | Paper figures and duplicated objective/RQ views | Generated figures |
| `docs/` | Plans, QA, evidence packs, manuscripts, protocols | Research documentation |
| `platform/` | Research dashboard/API prototype | Demonstration software |
| `Research document/` | Original proposal material | Historical source document |
| `tools/` | Locally bundled utilities | Supporting software; not research evidence |

Every major research folder now has a local README explaining authority, inputs, outputs, and execution order.

## Data provenance

| Domain | Source | Stored under | Main role |
|---|---|---|---|
| Cholera surveillance | Nigeria Centre for Disease Control situation reports | `data/ncdc/cholera_sitreps/` and `data/processed_data/ncdc/` | Cases, deaths, activity/outbreak target |
| Rainfall | CHIRPS v2 monthly precipitation | `data/climate/chirps/`, `data/processed_data/chirps/` | Rainfall totals, anomalies, lags |
| Temperature/humidity | ERA5/Copernicus reanalysis | `data/Raw data/era5/`, `data/processed_data/era5/` | Mean/max temperature and humidity proxy |
| WASH | WHO/UNICEF Joint Monitoring Programme | `data/Raw data/jmp/`, `data/processed_data/jmp/` | Improved water and sanitation access |
| Population | WorldPop | `data/Raw data/worldpop/`, `data/processed_data/worldpop/` | Population and density |
| Poverty | Nigeria poverty/inequality tables | `data/Raw data/poverty/`, `data/processed_data/poverty/` | Structural vulnerability |
| Surface water | JRC Global Surface Water | `data/Raw data/jrc_gsw*`, `data/processed_data/jrc_gsw/` | Occurrence, seasonality, maximum extent |
| Administrative boundaries | geoBoundaries Nigeria ADM1/ADM2 | `data/boundaries/` | Zonal aggregation and mapping |

Source files retain their original formats where practical. Processed tables must never be mistaken for raw observations. See [`data/README.md`](data/README.md) for authority and regeneration rules.

## Outcome construction

NCDC situation reports are compiled into state-period observations. State names are standardized to the 36 states plus FCT, reporting periods are converted to state-month keys, and cases/deaths are aggregated or aligned according to the extraction logic. The main binary outcome is `outbreak_binary`; active state-months are those used in severity analyses.

Important cautions:

- NCDC situation reports are not a perfectly regular monthly surveillance series.
- Missing state-month reports cannot automatically be interpreted as confirmed zero incidence.
- Publication and reporting delays may shift apparent timing.
- Case definitions and reporting intensity may vary over time and between states.
- The target measures *reported* cholera activity, not latent community transmission.

The extraction program is `scripts/data/extract_ncdc_state_month_outcomes.py`. Manual QA is tracked in `docs/ncdc_manual_qa_audit_2026-04-05.md` and the repository QA checklist.

## Predictor processing

### Rainfall

`scripts/data/aggregate_chirps_state_month.py` aggregates CHIRPS rasters to Nigerian administrative units. Downstream feature construction creates totals, anomalies, and lagged values where supported by the panel.

### ERA5 climate

`scripts/data/aggregate_era5_state_month.py` aggregates ERA5 temperature and related variables. Units and temporal aggregation must be verified from the processed metadata JSON before reuse.

### WASH, poverty, population, and surface water

- `extract_jmp_state_features.py` prepares water and sanitation indicators.
- `extract_nigeria_state_poverty.py` prepares poverty indicators.
- `aggregate_worldpop_population.py` aggregates gridded population.
- `summarize_jrc_surface_water.py` summarizes long-term surface-water rasters.

Many vulnerability variables are static or slowly varying. They must not be interpreted as contemporaneous monthly measurements.

## Panel construction and authoritative datasets

`scripts/data/build_final_modeling_dataset.py` creates the integrated panel. `prepare_primary_modeling_dataset.py`, `make_forecast_ready.py`, and `export_reliable_modeling_subset.py` produce analysis-specific derivatives.

| File | Intended use |
|---|---|
| `cholera_modeling_dataset_primary_2018_2025.csv` | Broad primary panel |
| `cholera_modeling_dataset_primary_2018_2025_temporal_features.csv` | Broad panel with temporal/history features |
| `cholera_modeling_dataset_primary_2018_2025_forecast_ready.csv` | Modeling-ready broad cohort |
| `cholera_modeling_dataset_primary_2021_2025_forecast_ready.csv` | Modeling-ready restricted cohort used by the baseline pipeline default |
| `cholera_modeling_dataset_reliable_2021_2025.csv` | Reliability-restricted sensitivity cohort |
| `cholera_severity_active_2018_2025.csv` | Active-only severity cohort |

Each corresponding `_qa.json` file records machine-readable checks. A filename does not by itself prove fitness for a new task; collaborators must state which cohort they use and why.

## Feature engineering

Feature groups include:

- same-month climate;
- lagged climate;
- static/slow-moving WASH and poverty;
- population and density;
- surface-water environment;
- climate–vulnerability interactions;
- calendar and seasonality indicators; and
- lagged outbreak/activity history.

Temporal features are built by `feature_engineering/build_primary_temporal_features.py`. All lags must be constructed within state after chronological sorting. A feature for month `t` may use only information that would have been available at the forecast origin. Rolling features must be shifted before aggregation if they include the outcome.

## Data-quality and leakage controls

Minimum checks are:

1. unique state-year-month key;
2. state membership in the canonical 37-unit list;
3. valid month values and chronological ordering;
4. no impossible cases, population, rainfall, or percentage values;
5. documented missingness and imputation;
6. unit and CRS verification before zonal aggregation;
7. no target-derived feature using month `t` or a future month;
8. transformers fitted only on training folds;
9. resampling performed only inside training folds;
10. calibration and threshold selection isolated from the locked test months; and
11. no random row-level split that allows later months to inform earlier ones.

See `docs/qa_checklist.md` and the `_qa.json` files beside final panels.

## Modeling design

The main task is binary classification. The repository includes:

- logistic and elastic-net logistic regression;
- random forest and balanced random forest variants;
- Extra Trees;
- histogram gradient boosting;
- XGBoost;
- LightGBM;
- CatBoost;
- weighted probability blending; and
- logistic meta-model stacking.

Chronological evaluation is used. The main paper comparison uses eight held-out periods: 2024-02 to 2024-08 and 2025-02. Thresholds were chosen for recall-oriented objectives on pre-test evidence, so they are often far below 0.50. Scores at those thresholds should not be described as ordinary default-threshold performance.

### Main held-out comparison

| Algorithm/variant | Accuracy | Balanced accuracy | Recall | Precision | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost | 0.412 | 0.530 | 0.991 | 0.387 | 0.556 | 0.668 |
| XGBoost | 0.389 | 0.513 | 1.000 | 0.378 | 0.549 | 0.652 |
| LightGBM with undersampling | 0.392 | 0.514 | 0.991 | 0.378 | 0.548 | 0.646 |
| Logistic meta-stack | 0.375 | 0.503 | 1.000 | 0.373 | 0.543 | 0.659 |
| Weighted blend | 0.375 | 0.503 | 1.000 | 0.373 | 0.543 | 0.652 |
| Logistic regression | 0.402 | 0.515 | 0.955 | 0.379 | 0.543 | 0.655 |
| Random forest | 0.372 | 0.500 | 1.000 | 0.372 | 0.542 | 0.677 |

The advanced experiment also evaluated balanced Extra Trees, balanced random forest, elastic-net logistic regression, and histogram gradient boosting. Its results are in `docs/research_outputs/paper_2018_2025/advanced_model_comparison.csv`. Do not combine rows across experiments without identifying cohort, folds, calibration, and threshold policy.

### Metric definitions

- **Accuracy:** `(TP + TN) / N`; can be misleading under class imbalance and aggressive alert thresholds.
- **Balanced accuracy:** mean of sensitivity and specificity.
- **Recall/sensitivity:** `TP / (TP + FN)`; proportion of observed events detected.
- **Precision/positive predictive value:** `TP / (TP + FP)`; proportion of alerts corresponding to observed events.
- **F1:** harmonic mean of precision and recall.
- **F-beta:** recall-weighted or precision-weighted balance depending on beta.
- **ROC-AUC:** ranking discrimination across thresholds.
- **Average precision/PR-AUC summary:** more informative than ROC-AUC when positives are uncommon.
- **Brier score:** mean squared error of predicted probabilities; lower is better.
- **Calibration:** agreement between predicted probability and observed frequency.
- **Alert burden:** number or fraction of states flagged per month.

Every report should include a confusion matrix and the threshold used. A metric without its evaluation period, cohort, and threshold is incomplete.

## Statistical analysis and robustness requirements

### Analysis populations

The manuscript must report the number of states, observed periods, total rows, positive outcomes, exclusions, missing records, and class prevalence for every cohort. A flow diagram should trace source reports through extraction, harmonization, exclusions, feature availability, and final development/evaluation populations. The primary binary, severity, high-burden, emergence, and persistence populations must be reported separately.

### Missing data

For each predictor, report the amount and pattern of missingness before and after source harmonization. Distinguish an unreported surveillance value from a confirmed zero. State whether missingness was handled through deterministic source rules, complete-case restriction, indicator variables, or learned imputation. Any learned imputer must be estimated within the training fold and then applied to validation/test data.

### Sample size and model complexity

Report the number of outcome events and non-events available for development and evaluation, effective sample size after temporal dependence, number of candidate parameters/features, and rationale for model complexity. Hyperparameter search breadth must be proportional to the limited number of independent months. Apparent state-month row count should not be used to imply that all rows are independent.

### Internal and temporal validation

Use rolling-origin or forward-chaining validation. Report exact fold boundaries and outcome counts. All preprocessing, feature selection, class balancing, calibration, and threshold selection must occur within development data. The held-out months constitute temporal evaluation within the same data system, not external validation in a new country, surveillance system, or future prospective cohort.

### Uncertainty

Point estimates should be accompanied by confidence intervals where defensible. Resampling must respect clustering and time; naive row-wise bootstrap intervals are inappropriate. Prefer block, month-level, state-clustered, or two-way resampling justified by the estimand and data-generating structure. With only eight primary test periods, clearly acknowledge imprecision and avoid overinterpreting small differences between algorithms.

### Calibration and clinical/public-health utility

Report calibration-in-the-large, calibration slope, calibration plots, and Brier score where estimable. Discrimination alone is insufficient. Decision-curve analysis or net benefit may be exploratory only if the consequences of false positives and false negatives and the decision thresholds are defined with public-health experts. For operational triage, report recall at fixed monthly alert budgets and the resulting workload.

### Prespecified robustness and sensitivity analyses

At minimum, evaluate or transparently report why it was not possible to evaluate:

- 2018–2025 versus reliability-restricted 2021–2025 cohorts;
- models with and without outbreak-history features;
- same-month versus lagged-only climate inputs;
- vulnerability-feature block ablation;
- default versus calibrated probabilities;
- fixed thresholds versus fixed alert budgets;
- recent rolling-window versus expanding-window training;
- performance by month, year, geopolitical zone, and states with different reporting density;
- exclusion or explicit handling of irregular/gap months;
- simple seasonal and persistence baselines; and
- emergence and persistence as separate forecast tasks.

Sensitivity analyses must be labeled as prespecified or post hoc. Multiplicity, repeated model searching, and repeated examination of the test set must be disclosed.

### Model interpretation

Feature importance is associational and model-specific. Impurity importance, permutation importance, coefficients, and SHAP-type explanations answer different questions and must be identified precisely. Correlated predictors can divide or transfer importance. No feature-importance plot in this repository establishes causality or a valid intervention effect.

## Improvement approaches already attempted

Before proposing a new model, review the existing experiment outputs. The project has already tested:

| Approach | Evidence location | Conclusion |
|---|---|---|
| 2021–2025 baseline logistic/RF | `modeling/primary_2021_2025/` | Baseline reference |
| Advanced classical models | `modeling/primary_*_advanced/` | Similar moderate discrimination |
| Hyperparameter/threshold optimization | `modeling/primary_*_optimized/` | Recall gains create false-alert burden |
| Accuracy-oriented selection | `modeling/primary_*_accuracy_optimized/` | Different operating trade-off; not a general solution |
| Wider 2018–2025 cohort | `modeling/primary_2018_2025_*` | More data, but reporting heterogeneity remains |
| XGBoost, LightGBM, CatBoost | `modeling/primary_2018_2025_ensemble/` | No decisive discrimination breakthrough |
| Weighted blending and stacking | same directory | Did not materially outperform strong single models |
| Class weighting/undersampling | advanced and ensemble runs | High recall, low precision |
| Feature-block ablation | paper evidence pack | history strongest; vulnerability addition mixed |
| Calibrated alert thresholds | optimized experiment outputs | Threshold choice changes workload substantially |
| Fixed alert-budget policy | `modeling/early_warning_policy_study/` | Temporally unstable; shadow validation only |
| Severity regression/classification | `modeling/severity_*` | Separate active-month research task |
| High-burden target search | `modeling/high_burden_*` | Separate threshold-sensitive task |
| Emergence/persistence split | `modeling/transition_challengers/` | More defensible target design; still weak for emergence |
| Weekly V5 baseline | `modeling/weekly_v5/` | Current weekly research baseline; not deployment approved |
| Weekly V6 existing-data features | `modeling/weekly_v6_existing_nested/` | Experimental: small emergence ranking gains, but lower recall/F1 and worse persistence discrimination |
| Simple baselines, feature-group ablations, week-cluster bootstrap | `modeling/weekly_baselines_ablation/` | Full ensemble not significantly better at ranking than 1–3-variable baselines; climate adds no significant ranking skill |

Naive SMOTE/GAN-generated state-months are not recommended as primary evidence. If synthetic data are tested, generation must occur inside training folds, obey epidemiological constraints, and be evaluated on untouched real months.

## Reproduction

### Environment

The project was developed with Python and a local virtual environment. From PowerShell at repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python --version
```

Install dependencies with `pip install -r requirements-lock.txt`, which lists the exact versions used for the weekly benchmark (Python 3.14.0). `requirements.txt` gives looser minimum versions for the wider project, and `platform/backend/requirements.txt` covers the API only.

### Recommended execution order

Raw downloads can be large and source services can change. Do not re-download if verified raw files already exist.

```powershell
# 1. Data acquisition, when required
python scripts/download/download_ncdc_cholera_sitreps.py
python scripts/download/download_era5_project_data.py
& scripts/download/download_chirps_2015_2025.ps1

# 2. Source-specific processing
python scripts/data/extract_ncdc_state_month_outcomes.py
python scripts/data/aggregate_chirps_state_month.py
python scripts/data/aggregate_era5_state_month.py
python scripts/data/extract_jmp_state_features.py
python scripts/data/extract_nigeria_state_poverty.py
python scripts/data/aggregate_worldpop_population.py
python scripts/data/summarize_jrc_surface_water.py

# 3. Integrated panel and temporal features
python scripts/data/build_final_modeling_dataset.py
python scripts/data/prepare_primary_modeling_dataset.py
python feature_engineering/build_primary_temporal_features.py
python scripts/data/make_forecast_ready.py

# 4. Baseline EDA and modeling (default restricted cohort)
python pipeline/run_primary_ml_pipeline.py

# 5. Paper evidence (requires completed upstream model artifacts)
python pipeline/build_paper_research_evidence.py
python pipeline/build_paper_model_comparison_table.py
```

Run `python <script> --help` before execution. Some acquisition programs require credentials, network access, or service-specific configuration. Scripts should be executed from the repository root so default paths resolve consistently.

### Notebooks

The numbered notebooks provide a narrative route from setup through paper outputs. See [`notebooks/README.md`](notebooks/README.md). Scripts are authoritative for automated regeneration; notebooks are useful for review and communication.

## Generated artifacts and authority

- CSV/JSON results under `modeling/` are the numeric evidence for experiments.
- `.joblib` files under `Models/` are fitted artifacts, not proof of performance.
- Figures under `visualizations/` and `exploration/` are generated views.
- Manuscript tables should trace to CSV/JSON evidence, not be manually retyped.
- Files containing `final`, `optimized`, or `best` are names from an experiment; they do not imply operational approval.
- Never overwrite locked predictions when testing a challenger. Use a new, clearly named experiment directory.

### Result traceability

Every number in an abstract, manuscript table, figure, supplement, press summary, or presentation should trace to a machine-readable CSV/JSON artifact and a generating script. Recommended traceability fields are experiment ID, repository commit, dataset filename and checksum, configuration filename, random seed, evaluation periods, threshold policy, and generation timestamp. Manually transcribed or recalculated values must be marked and independently checked.

## External model-improvement challenge

We welcome independent experts who can improve temporal generalization, calibration, precision at useful recall, or recall under a fixed monthly alert budget.

### Non-negotiable evaluation rules

1. Register the cohort, target, forecast horizon, feature availability date, and evaluation periods before training.
2. Preserve chronological order. Do not use a random row-level split as primary evidence.
3. Treat the current locked months as evaluation-only. Do not tune model, features, imputation, calibration, or threshold on them.
4. Fit every learned preprocessing operation inside each training fold.
5. Construct target/history features without using concurrent or future outcomes.
6. Apply resampling or synthetic generation only to training folds.
7. Keep calibration data and final evaluation months real and untouched.
8. Compare with persistence, seasonal, logistic, and current tree-based baselines.
9. Report uncertainty and performance by month, state/zone, event type, and alert budget where sample size allows.
10. Provide row-level probabilities for independent verification.

### Required metrics

At minimum report:

- sample and event counts;
- TP, FP, TN, FN;
- accuracy and balanced accuracy;
- recall, specificity, precision, negative predictive value;
- F1 and a declared F-beta;
- ROC-AUC and average precision;
- Brier score and calibration assessment;
- threshold and method used to select it;
- alerts per month and recall at fixed budgets (for example top 5 and top 10);
- monthly performance and bootstrap confidence intervals where defensible; and
- missingness, runtime, random seed, and software versions.

### Submission layout

Create a new directory under `modeling/external_contributions/<contributor>_<experiment>_<YYYYMMDD>/`:

```text
README.md
environment.yml or requirements.txt
config.json
train.py
predict.py
fold_assignments.csv
fold_metrics.csv
locked_test_predictions.csv
metrics.json
feature_dictionary.csv
model/                  # serialized artifacts
figures/                # calibration, PR, ROC, temporal stability
```

The contribution README must explain the hypothesis, data used, exclusions, leakage controls, hyperparameter search space, compute requirements, deviations from the reference protocol, and a fair comparison with existing models. Do not modify existing result folders.

### High-value research directions

- Separate emergence and persistence targets.
- Add adjacency and distance-weighted neighboring activity using only information available at forecast time.
- Add flood exposure, displacement, mobility, border activity, laboratory confirmation, and reporting-delay indicators.
- Model counts/severity with hurdle, negative-binomial, or hierarchical approaches where appropriate.
- Evaluate recent rolling windows to address temporal drift.
- Use nested rolling-origin evaluation for feature/model selection.
- Improve calibration, uncertainty, abstention, and data-quality flags.
- Collect truly prospective predictions and outcomes.

## Secondary research outputs

### Severity

The active-only cohort contains 426 rows across all 37 states. Median reported active-month cases are 11, mean cases 98.35, and the 95th percentile 316.25. See `docs/research_outputs/severity_paper/` and `modeling/severity_*`.

### Emergence and persistence

The transition audit contains 1,369 exact consecutive state-month pairs: 165 inactive-to-active emergence events and 212 active-to-active persistence events. See `docs/research_outputs/emergence_persistence_paper/` and `modeling/transition_challengers/`.

These tasks use different risk sets and must not be evaluated as if they were the primary binary classification task.

## Platform prototype

`platform/` contains a local API, database, generated forecast artifacts, tests, and a static frontend with dashboard, risk map, alerts, preparedness, state profile, reports, and model-monitoring views. It demonstrates presentation and workflow concepts; it does not convert the model into a validated operational system. See [`platform/README.md`](platform/README.md).

## Limitations

- Retrospective surveillance data are incomplete, irregular, and affected by reporting processes.
- State-level aggregation masks local-government and community heterogeneity.
- The number of observed months is small for complex machine learning.
- Many vulnerability predictors are static or temporally coarse.
- Climate associations are predictive, not necessarily causal.
- Outbreak history may dominate because it proxies persistence and surveillance intensity.
- Low thresholds inflate recall by flagging many negatives.
- Performance varies across months and degrades on new-emergence audits.
- The latest forecast files may be scenario/demo outputs and must not be treated as verified future outcomes.

## Ethics and responsible use

This repository uses aggregated geographic surveillance and environmental information. Contributors must not add personally identifiable information. State risk estimates can stigmatize places or communities if communicated without uncertainty and surveillance context. Results should be reviewed by Nigerian public-health authorities and domain experts before any external operational communication.

Publication requires a documented determination from the relevant institution about ethics review, consent waiver, and use of routine public-health surveillance data. The README does not make that determination. Authors should also document stakeholder or public involvement, or state explicitly that none occurred and identify this as a limitation.

## Data and code availability

The repository contains code, processed tables, source files, model artifacts, and manuscripts, but it does not yet establish that every third-party dataset may be redistributed publicly. A publication-grade release should:

1. separate redistributable project-generated artifacts from licensed third-party data;
2. provide stable source URLs, access dates, versions, and citations;
3. publish checksums or a machine-readable manifest for analysis inputs;
4. archive code and permitted artifacts in a versioned repository with a DOI;
5. provide a locked computational environment and exact reproduction command;
6. identify any data available only by application or direct download; and
7. document whether trained model binaries may be redistributed.

A manuscript must not claim “all data are available” until these permissions and manifests are verified.

## Citation and source acknowledgement

Any publication or derivative analysis should cite this repository (see [`CITATION.cff`](CITATION.cff)) and the original data providers (NCDC, CHIRPS, Copernicus/ERA5, WHO/UNICEF JMP, WorldPop, the poverty-data publisher, JRC Global Surface Water, and geoBoundaries) according to their current terms.

### Licences

- **Code and project documentation:** [MIT License](LICENSE). You may reuse, modify and build on the code, provided you keep the copyright notice.
- **Third-party data** under `data/` keep their original terms. Check each provider's current terms before redistributing:

| Source | Terms (check the current version) |
|---|---|
| NCDC cholera situation reports | Public reports from the Nigeria Centre for Disease Control; cite NCDC |
| CHIRPS v2 | Public domain; cite Funk et al. (2015) |
| ERA5 (Copernicus Climate Data Store) | Copernicus licence; acknowledge Copernicus/ECMWF |
| WHO/UNICEF JMP | WHO/UNICEF terms of use; cite the JMP |
| WorldPop | CC BY 4.0 |
| JRC Global Surface Water | Free use with attribution; cite Pekel et al. (2016) |
| geoBoundaries | CC BY 4.0; see `data/boundaries/*/CITATION-AND-USE-geoBoundaries.txt` |
| Nigerian poverty statistics | National Bureau of Statistics publication terms |

## Pre-submission publication checklist

- [ ] Final title and abstract identify the work as retrospective prediction-model research.
- [ ] Intended use, target population, index time, prediction horizon, and outcome are unambiguous.
- [ ] Study flow diagram and complete cohort counts are included.
- [ ] Data sources, access dates, geographic resolution, units, and licenses are cited.
- [ ] Outcome definition and handling of unreported versus zero activity are explicit.
- [ ] Predictor availability is demonstrated for the claimed forecast origin.
- [ ] Missingness and imputation are reported by cohort and fold.
- [ ] Full model specification or executable model artifact is available.
- [ ] Hyperparameter search, feature selection, resampling, calibration, and threshold selection are reproducible.
- [ ] Exact temporal splits and locked evaluation status are reported.
- [ ] Discrimination, calibration, classification, uncertainty, and alert burden are reported.
- [ ] Simple seasonal/persistence baselines are included.
- [ ] Subgroup, temporal stability, and sensitivity analyses are presented.
- [ ] Results avoid causal language and operational-readiness claims.
- [ ] TRIPOD+AI checklist is complete with page references.
- [ ] PROBAST+AI assessment is archived and addressed.
- [ ] Applicable RECORD items are mapped to the manuscript.
- [ ] Ethics determination, funding, conflicts, CRediT roles, and stakeholder involvement are declared.
- [ ] Data/code availability, licenses, environment lockfile, repository version, and DOI are finalized.
- [ ] Every manuscript number has been independently traced to a generated artifact.

## Documentation index

- [`data/README.md`](data/README.md)
- [`scripts/README.md`](scripts/README.md)
- [`preprocessing/README.md`](preprocessing/README.md)
- [`feature_engineering/README.md`](feature_engineering/README.md)
- [`exploration/README.md`](exploration/README.md)
- [`modeling/README.md`](modeling/README.md)
- [`Models/README.md`](Models/README.md)
- [`pipeline/README.md`](pipeline/README.md)
- [`notebooks/README.md`](notebooks/README.md)
- [`visualizations/README.md`](visualizations/README.md)
- [`docs/research_outputs/README.md`](docs/research_outputs/README.md)
- [`Research document/README.md`](Research document/README.md)
- [`platform/README.md`](platform/README.md)

## Maintenance rule

When adding an experiment, create a new output directory, save its configuration and row-level predictions, update `modeling/README.md`, and regenerate evidence tables. Do not silently replace historical metrics, fitted models, or locked test predictions.
