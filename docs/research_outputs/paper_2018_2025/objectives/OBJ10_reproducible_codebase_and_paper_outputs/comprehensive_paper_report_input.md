# Comprehensive Paper Report Input

## Title

Probabilistic Machine Learning for Climate-Sensitive Cholera Outbreak Risk Prediction in Nigeria

## Document Purpose

This markdown is a comprehensive evidence-and-writing source for drafting the full research paper. It consolidates the study design, cleaned dataset scope, exploratory data analysis, descriptive epidemiology, comparative findings, feature-discovery findings, model-comparison results, alert outputs, limitations, and writing guidance. Any AI paper generator should treat this file as the main narrative source, together with the linked tables and figures.

## Executive Summary

This study developed a reproducible state-month analytical pipeline for cholera outbreak risk prediction across Nigeria’s 36 states and the Federal Capital Territory. The dataset integrates cholera surveillance outcomes with rainfall, temperature, humidity proxy, WASH indicators, population, poverty, and surface-water features. The evidence shows that cholera burden in the panel is spatially concentrated in a subset of recurrent high-risk states and strongly seasonal, peaking in July, August, and September. Predictive performance is moderate rather than high, but the models achieve very high recall, indicating practical value for high-sensitivity early warning. Among the final tested models, CatBoost produced the best balanced F1 performance, Random Forest produced the strongest ROC-AUC, and Logistic Regression produced the strongest average precision.

## Study Scope

- Country: Nigeria
- Administrative units: 36 states plus the Federal Capital Territory
- Unit of analysis: state-month
- Outcome: one-month-ahead outbreak binary
- Total rows in paper evidence pack: `1,591`
- States: `37`
- Regions: `6`
- Year range: `2018` to `2025`
- Observed month-periods: `43`
- Outbreak months: `426`
- Overall outbreak rate: `0.2678`
- Total cholera cases: `41,898`
- Forecast-ready rows: `1,369`
- Advanced test rows: `296`
- Advanced test positives: `110`

Source: [dataset_profile.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/dataset_profile.csv)

## Data Sources Used In The Merged Panel

- NCDC cholera reports for outbreak labels and cholera case burden
- CHIRPS rainfall for rainfall totals, anomalies, and lagged rainfall
- ERA5 for temperature and humidity proxy variables
- WHO/UNICEF JMP for improved water and sanitation access
- WorldPop for population and population density
- state-level poverty indicators with explicit missingness handling
- JRC Global Surface Water for occurrence, seasonality, and maximum extent

## Data Processing And Modeling Pipeline

### Data Processing Steps Already Implemented

- compilation of monthly cholera outcome series from public reports
- harmonization of state names and monthly periods
- state-level aggregation of climate and environmental predictors
- repetition of static or slowly varying structural variables across month rows where appropriate
- merged state-month panel construction
- temporal feature engineering for outbreak history and lag structure
- creation of one-month-ahead outbreak target

### Feature Engineering Implemented

Temporal and epidemiologic features:

- lagged outbreak flags
- lagged cholera case counts
- rolling 3-month and 6-month outbreak sums
- rolling 3-month and 6-month case burden
- prior state outbreak rate
- lagged case rates per 100,000
- outbreak streak indicators
- month sine and cosine seasonality terms

Interaction and derived features:

- rainfall-poverty interaction
- humidity-surface water interaction
- rainfall-surface water interaction
- temperature-rainfall interaction
- poor WASH composite index
- temperature range
- absolute rainfall anomaly
- recent outbreak pressure
- recent case pressure
- lagged case momentum
- seasonal surface-water interaction

### Preprocessing And Optimization Steps Implemented

- rolling time-aware cross-validation
- constrained hyperparameter search across model families
- threshold calibration with F1.5-oriented selection
- missing-value imputation
- one-hot encoding for categorical geography features
- robust scaling on the logistic-regression path
- leakage-safe quantile clipping for numeric outliers
- class weighting
- controlled majority undersampling candidates on training folds only
- stacking and weighted blending of final family-best models

## Specific Objectives: Implementation Status

- OBJ1: compiled a clean and harmonized state-month cholera outcome dataset
- OBJ2: collected and processed rainfall, temperature, humidity proxy, WASH, population, poverty, and surface-water predictors
- OBJ3: constructed the merged state-month panel for all 36 states and the FCT
- OBJ4: described spatial, temporal, seasonal, and severity-related outbreak patterns
- OBJ5: compared outbreak and non-outbreak months, high-risk and low-risk states, and earlier versus later periods
- OBJ6: examined climate, vulnerability, and interaction contributions
- OBJ7: assessed lagged climate and temporal feature structures
- OBJ8: trained and compared baseline and advanced machine learning models
- OBJ9: generated risk probabilities and alert categories
- OBJ10: reproducible codebase and evidence package completed; full manuscript still to be written

Source: [objective_evidence_matrix.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/objective_evidence_matrix.csv)

## Exploratory Data Analysis And Descriptive Epidemiology

### 1. Yearly Pattern Discovery

Year-level summary shows sharp heterogeneity across the panel.

- `2021` had the largest total burden with `20,668` cases and `106` outbreak months.
- `2022` remained substantial with `12,863` cases.
- `2024` had `110` outbreak months, which is the highest observed yearly outbreak-month count in the available table.
- `2025` has the highest outbreak rate in the available rows at `0.514`, but this is based on a shorter partial year (`74` state-month rows), so it should be interpreted cautiously.
- `2018` is the lowest-burden year in the panel, with `229` total cases and outbreak rate `0.108`.

Interpretation:

The cholera burden is not stable across years. The panel includes both major outbreak periods and quieter periods, which supports the use of time-aware modeling rather than random cross-validation.

Source: [year_burden_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/year_burden_summary.csv)

### 2. Monthly And Seasonal Pattern Discovery

Monthly seasonality is clear.

- Peak outbreak month by outbreak rate: `July` with outbreak rate `0.411`
- Other high-burden months: `August` and `September`
- Highest total monthly case count: `September` with `10,799` cases
- `October` has lower outbreak frequency than July-September but very high mean outbreak-month burden: `280.68` cases
- `June` marks a transition into the seasonal outbreak period with rising burden and severity

Severity also varies seasonally.

- Highest-severity share appears in `September` (`0.168`)
- Elevated high-severity shares also appear in `August`, `October`, and `July`

Interpretation:

The seasonal signal is strong and consistent with the rainy-season cholera ecology expected in climate-sensitive transmission. However, the most frequent outbreak months are not always the same as the months with the most severe average burden.

Source: [month_seasonality_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/month_seasonality_summary.csv)

### 3. Regional Pattern Discovery

Regional concentration is substantial.

- `North-West`: outbreak rate `0.412`, total cases `9,080`
- `North-East`: outbreak rate `0.407`, total cases `25,400`
- `South-South`: outbreak rate `0.213`
- `North-Central`: outbreak rate `0.203`
- `South-West`: outbreak rate `0.182`
- `South-East`: outbreak rate `0.158`

The North-East has the greatest total case burden and the highest mean cases per outbreak month (`241.9`), while the North-West has the highest outbreak rate.

Interpretation:

Nigeria’s cholera burden is not geographically uniform. The northern regions, especially North-West and North-East, dominate recurrent burden and should be emphasized in the paper’s descriptive findings and preparedness implications.

Source: [region_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/region_summary.csv)

### 4. State-Level High-Risk Discovery

Top states by outbreak rate in the panel:

- Katsina: `0.605`
- Zamfara: `0.535`
- Bayelsa: `0.535`
- Bauchi: `0.512`
- Kano: `0.512`
- Borno: `0.488`

High-burden states by total cholera cases include:

- Borno: `10,267`
- Bauchi: `9,859`
- Katsina: `2,621`
- Yobe: `2,402`
- Zamfara: `2,035`

Interpretation:

Risk is concentrated in a recurring subset of states, but there are multiple high-risk state types. Some states are outbreak-prone with moderate burden, while others carry very large outbreak severity and total case load.

Source: [state_burden_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/state_burden_summary.csv)

### 5. Severity Pattern Discovery

Among outbreak rows:

- low severity: `223` rows, `967` cases, mean `4.34` cases
- medium severity: `96` rows, `2,248` cases, mean `23.42` cases
- high severity: `107` rows, `38,683` cases, mean `361.52` cases

Interpretation:

A minority of outbreak rows account for the vast majority of cholera burden. High-severity months are not the majority class, but they dominate total case volume.

Source: [severity_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/severity_summary.csv)

## Comparative Findings

### 1. Outbreak Months Versus Non-Outbreak Months

The strongest standardized differences are dominated by recent burden and outbreak-history variables.

Top outbreak-vs-non-outbreak contrasts:

- `current_cases_log1p`: standardized difference `2.359`
- `lag1_outbreak`: `0.893`
- `rolling_3m_outbreak_sum`: `0.826`
- `state_prior_outbreak_rate`: `0.599`
- `improved_water_access`: `-0.455`
- `poor_wash_index`: `0.406`
- `poverty_rate_model`: `0.392`
- `rainfall_x_poverty`: `0.349`
- `improved_sanitation_access`: `-0.336`

Interpretation:

Outbreak months are distinguished most strongly by temporal outbreak persistence and recent burden, but they also show worse WASH conditions, higher poverty, and some climate-vulnerability interaction signal.

Source: [outbreak_vs_non_outbreak_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/outbreak_vs_non_outbreak_comparison.csv)

### 2. High-Risk States Versus Low-Risk States

High-risk states differ sharply from low-risk states.

Selected contrasts:

- outbreak rate difference: `+0.344`
- cholera cases difference: `+70.322`
- improved water access difference: `-16.224`
- improved sanitation access difference: `-10.343`
- poverty rate difference: `+36.634`
- poor WASH index difference: `+13.284`
- population density difference: `-536.502`
- surface-water occurrence difference: `-1.510`

Interpretation:

High-risk states are generally poorer and have worse WASH access than low-risk states. They are not simply the most densely populated states, which means persistent outbreak risk in this panel is more closely associated with structural vulnerability than with density alone.

Source: [high_vs_low_risk_state_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/high_vs_low_risk_state_comparison.csv)

### 3. Earlier Versus Later Periods

Later periods differ from earlier periods in both climatic and burden structure.

Selected contrasts:

- outbreak rate difference: `+0.015`
- cholera cases difference: `-33.452`
- rainfall total difference: `-40.772`
- rainfall lag1 difference: `-65.100`
- temp mean difference: `+1.420`

Interpretation:

The later period shows warmer conditions but lower average monthly case counts than the earlier period, indicating that the panel mixes multiple transmission regimes and outbreak contexts rather than a single monotonic trend.

Source: [early_vs_late_period_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/early_vs_late_period_comparison.csv)

## Feature Discovery And Analytical Interpretation

### 1. Which Feature Groups Matter Most?

In the tree-based grouped importance evidence, the largest contribution comes from outbreak-history features.

For `extra_trees_balanced`, importance shares are:

- outbreak_history: `0.465`
- structural_vulnerability: `0.181`
- geography: `0.111`
- short_term_climate: `0.105`
- seasonality: `0.054`
- interaction_terms: `0.054`
- surface_water: `0.030`

Interpretation:

Outbreak persistence and recent burden dominate predictive signal. Structural vulnerability contributes meaningfully. Climate contributes, but it is not the dominant signal once temporal outbreak history is included.

Source: [feature_group_importance_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/feature_group_importance_summary.csv)

### 2. Do Lagged Climate Features Help?

Yes, but only modestly.

Ablation results:

- logistic regression, lagged climate vs same month: `+0.006` ROC-AUC, `+0.009` average precision
- extra trees, lagged climate vs same month: `-0.007` ROC-AUC, `+0.008` average precision

Interpretation:

Lagged climate alone is not a major breakthrough. It adds limited incremental value and behaves inconsistently across model families.

### 3. Do Vulnerability Variables Add Value?

The answer is mixed.

Ablation results:

- logistic regression, vulnerability vs climate-plus-lag: `-0.020` ROC-AUC, `+0.003` average precision
- extra trees, vulnerability vs climate-plus-lag: `-0.023` ROC-AUC, `+0.022` average precision

Interpretation:

Vulnerability variables matter descriptively and substantively, but simple block addition does not guarantee better predictive discrimination. Their strongest value appears when combined with richer temporal context.

### 4. What Gives The Strongest Predictive Lift?

The strongest gain comes from full temporal outbreak-history features.

Ablation results:

- logistic regression, full temporal vs interaction: `+0.080` ROC-AUC, `+0.098` average precision
- extra trees, full temporal vs interaction: `+0.074` ROC-AUC, `+0.062` average precision

Interpretation:

The main predictive discovery is that outbreak history is more useful than climate-only enrichment for one-month-ahead cholera outbreak prediction in this panel.

Source: [ablation_gain_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/ablation_gain_summary.csv)

## Machine Learning Results

### Final Across-Model Comparison

Held-out time-based test results:

| Rank | Model | Variant | Undersampling | Accuracy | Balanced Accuracy | Recall | Precision | F1 | ROC-AUC | Average Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CatBoost | cat_depth8_lr0_03 | No | 0.412 | 0.530 | 0.991 | 0.387 | 0.556 | 0.668 | 0.546 |
| 2 | XGBoost | xgb_depth4_lr0_05 | No | 0.395 | 0.519 | 1.000 | 0.381 | 0.551 | 0.654 | 0.541 |
| 3 | LightGBM | lgbm_depth6_lr0_05_us | Yes | 0.392 | 0.514 | 0.991 | 0.378 | 0.548 | 0.646 | 0.526 |
| 4 | Stacked Ensemble | logistic_meta_stack | No | 0.375 | 0.503 | 1.000 | 0.373 | 0.543 | 0.658 | 0.584 |
| 5 | Weighted Blend | weighted_probability_blend | No | 0.375 | 0.503 | 1.000 | 0.373 | 0.543 | 0.653 | 0.556 |
| 6 | Logistic Regression | logit_c0_6_l1_0_2 | No | 0.402 | 0.515 | 0.955 | 0.379 | 0.543 | 0.655 | 0.611 |
| 7 | Random Forest | rf_depth12_leaf1 | No | 0.372 | 0.500 | 1.000 | 0.372 | 0.542 | 0.677 | 0.567 |

### Across-Model Mean Performance

- mean accuracy: `0.389`
- mean balanced accuracy: `0.512`
- mean recall: `0.991`
- mean precision: `0.377`
- mean F1: `0.547`
- mean ROC-AUC: `0.659`
- mean average precision: `0.562`

### Best-By-Metric Summary

- best balanced model by F1: `CatBoost`, F1 `0.556`
- best ROC-AUC: `Random Forest`, ROC-AUC `0.677`
- best average precision: `Logistic Regression`, AP `0.611`
- highest recall: `1.000`, achieved by multiple models

### Interpretation Of Model Results

The final model family is best described as high-sensitivity and moderate-discrimination. Precision remains modest, so the models are better suited to early warning and preparedness support than to conservative or deployment-ready operational triage. CatBoost provides the best balanced final result, but no model demonstrates high accuracy or strong false-alarm control.

Primary sources:

- [model_performance_comparison_table.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/model_performance_comparison_table.md)
- [ensemble_model_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/modeling/primary_2018_2025_ensemble/ensemble_model_comparison.csv)
- [ensemble_model_summary.json](/C:/Users/USER/Cholera%20Climate%20ML/modeling/primary_2018_2025_ensemble/ensemble_model_summary.json)

## Answers To Main Research Questions

### RQ1. What are the major spatial and temporal patterns of cholera outbreaks in Nigeria?

Answer:

Cholera outbreaks in the panel are spatially concentrated in recurrent high-risk states such as Katsina, Zamfara, Bayelsa, Bauchi, Kano, and Borno. Temporally, outbreak activity is strongly seasonal, with the highest outbreak rates in July, August, and September. Regionally, the North-West and North-East carry the most consistent burden.

### RQ2. To what extent are cholera outbreaks explained by climatic factors, structural vulnerability, or their interaction?

Answer:

All three matter, but outbreak-history features dominate the predictive structure. Structural vulnerability contributes meaningful secondary signal, while interaction terms add smaller but non-zero value. Climate contributes, but less strongly than outbreak persistence when temporal features are available.

### RQ3. Do lagged climate indicators improve the prediction of cholera outbreaks compared with same-month indicators?

Answer:

Yes, but only modestly. Lagged climate indicators improve some models slightly, but they are not the main driver of predictive improvement.

### RQ4. How much does prediction performance improve when WASH, poverty, population, and surface-water variables are added to climate predictors?

Answer:

The effect is mixed. These variables are substantively relevant and descriptively informative, but their direct marginal contribution to predictive performance is inconsistent in simple ablation blocks. The strongest gains emerge when these features are combined with outbreak-history structure.

### RQ5. Can a probabilistic machine learning model generate interpretable and operationally useful early-warning estimates for cholera outbreak risk in Nigeria?

Answer:

Yes. The models produce interpretable state-level outbreak probabilities and alert categories, but their practical use is best framed as high-sensitivity early warning rather than high-precision operational prediction.

Supporting source files:

- [main_research_question_answers.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/main_research_question_answers.csv)
- [subquestion_answers.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/subquestion_answers.csv)

## Alert Outputs And Operational Interpretation

Latest alert summary:

- CRITICAL: `30` states
- ELEVATED: `6` states
- LOW: `1` state

Examples of CRITICAL states in the latest report include:

- Bayelsa
- Delta
- Rivers
- Akwa Ibom
- Abia
- Kogi
- Nasarawa
- Zamfara
- Benue
- Borno
- Kano

Interpretation:

The alert system is operationally interpretable, but its high-sensitivity design implies frequent high-alert classification. The paper should describe this as preparedness-oriented rather than precision-optimized.

Sources:

- [alert_category_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/alert_category_summary.csv)
- [latest_alert_report.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/latest_alert_report.csv)

## Figures Available For The Paper

- [state_outbreak_rate_top20.png](/C:/Users/USER/Cholera%20Climate%20ML/visualizations/paper_2018_2025/state_outbreak_rate_top20.png)
- [year_burden_and_outbreak_rate.png](/C:/Users/USER/Cholera%20Climate%20ML/visualizations/paper_2018_2025/year_burden_and_outbreak_rate.png)
- [seasonality_outbreak_rate_and_severity.png](/C:/Users/USER/Cholera%20Climate%20ML/visualizations/paper_2018_2025/seasonality_outbreak_rate_and_severity.png)
- [region_month_outbreak_heatmap.png](/C:/Users/USER/Cholera%20Climate%20ML/visualizations/paper_2018_2025/region_month_outbreak_heatmap.png)
- [year_month_outbreak_heatmap.png](/C:/Users/USER/Cholera%20Climate%20ML/visualizations/paper_2018_2025/year_month_outbreak_heatmap.png)
- [outbreak_vs_non_outbreak_differences.png](/C:/Users/USER/Cholera%20Climate%20ML/visualizations/paper_2018_2025/outbreak_vs_non_outbreak_differences.png)
- [high_vs_low_risk_profiles.png](/C:/Users/USER/Cholera%20Climate%20ML/visualizations/paper_2018_2025/high_vs_low_risk_profiles.png)
- [grouped_feature_importance.png](/C:/Users/USER/Cholera%20Climate%20ML/visualizations/paper_2018_2025/grouped_feature_importance.png)
- [feature_block_ablation_performance.png](/C:/Users/USER/Cholera%20Climate%20ML/visualizations/paper_2018_2025/feature_block_ablation_performance.png)
- [latest_alerts_top20.png](/C:/Users/USER/Cholera%20Climate%20ML/visualizations/paper_2018_2025/latest_alerts_top20.png)

## Recommended Paper Results Structure

1. Dataset scope and analytical panel characteristics
2. Spatial outbreak concentration by state and region
3. Seasonal and yearly burden patterns
4. Outbreak severity concentration
5. Outbreak versus non-outbreak contrasts
6. High-risk versus low-risk state contrasts
7. Climate, vulnerability, lag, and temporal-feature ablation results
8. Full model comparison and metric-based interpretation
9. Alert output and operational implications

## Limitations That Must Be Reported Honestly

- The model family shows moderate, not high, predictive performance.
- Precision remains modest, so false alarms are common in recall-oriented settings.
- Vulnerability features are substantively meaningful but do not always yield strong isolated predictive gains.
- The paper should not claim immediate deployment readiness.
- The system is more defensible as a reproducible early-warning framework than as a high-accuracy forecasting system.

## Writing Constraints For Any AI Paper Generator

- Do not overstate accuracy.
- Do not say the model is deployment-ready.
- Do not replace the final model results with stale older numbers.
- Use the final ensemble comparison as the authoritative model-evidence source.
- Emphasize high recall, moderate F1, and moderate ROC-AUC.
- Describe the framework as practical, interpretable, and policy-relevant, but not final or definitive.

## Priority Files For Drafting The Full Paper

- [comprehensive_paper_report_input.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/comprehensive_paper_report_input.md)
- [paper_generator_input.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/paper_generator_input.md)
- [prompt_for_ai_paper_generator.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/prompt_for_ai_paper_generator.md)
- [model_performance_comparison_table.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/model_performance_comparison_table.md)

## Final Instruction

This file is intended to be comprehensive enough for a paper generator to produce a full manuscript draft, including EDA, descriptive epidemiology, comparative findings, modeling results, and interpretation, without needing to infer missing results.
