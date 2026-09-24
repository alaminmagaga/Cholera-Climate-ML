# Paper Generator Input

## Working Title

Probabilistic Machine Learning for Climate-Sensitive Cholera Outbreak Risk Prediction in Nigeria

## Purpose Of This File

Use this document as the primary source for rewriting the research paper. It consolidates the implemented study design, cleaned analytical scope, current findings, model results, answered research questions, figure inventory, and reporting cautions. Rewrite faithfully from this evidence. Do not invent stronger claims than the results support.

## One-Sentence Study Summary

This study builds a state-month panel for Nigeria and evaluates probabilistic machine learning models for predicting one-month-ahead cholera outbreak risk using climate, WASH, poverty, population, surface-water, and temporal outbreak-history features.

## Final Study Scope

- Country: Nigeria
- Administrative units: 36 states plus the Federal Capital Territory
- Unit of analysis: state-month
- Outcome: one-month-ahead cholera outbreak binary
- Primary analytical period: 2018-2025 panel coverage, with forecast-ready modeling rows derived from the cleaned temporal-feature dataset
- Total analytical rows in paper evidence pack: `1,591`
- States: `37`
- Regions: `6`
- Observed month-periods: `43`
- Outbreak months: `426`
- Overall outbreak rate: `0.2678`
- Total cholera cases in compiled panel: `41,898`
- Forecast-ready rows: `1,369`
- Advanced test rows: `296`
- Advanced test positives: `110`

Source: [dataset_profile.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/dataset_profile.csv)

## Data Sources Used In The Merged Panel

- NCDC cholera reports: outbreak labels and monthly cholera burden
- CHIRPS: rainfall totals, anomalies, lagged rainfall
- ERA5: temperature and humidity proxy variables
- WHO/UNICEF JMP: improved water and sanitation indicators
- WorldPop: population and density
- Poverty indicators: state-level poverty rate with explicit missingness flag
- JRC Global Surface Water: occurrence, seasonality, and extent metrics

## Main Research Objectives Status

- OBJ1: implemented
- OBJ2: implemented
- OBJ3: implemented
- OBJ4: implemented
- OBJ5: implemented
- OBJ6: implemented
- OBJ7: implemented
- OBJ8: implemented
- OBJ9: implemented
- OBJ10: partially implemented

Important note: the reproducible codebase and evidence pack are in place, but a full manuscript draft is still pending.

Source: [objective_evidence_matrix.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/objective_evidence_matrix.csv)

## Modeling Pipeline Implemented

Models evaluated in the final ensemble comparison:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost
- Weighted probability blend
- Logistic meta-stacking ensemble

Training and preprocessing procedures already implemented:

- rolling time-aware cross-validation
- constrained hyperparameter search across model families
- threshold calibration using F1.5-oriented selection
- advanced temporal feature engineering
- interaction features
- missing-value imputation
- one-hot encoding for state and region
- robust scaling on the linear-model path
- leakage-safe quantile clipping for numeric outliers
- class weighting
- controlled majority undersampling candidates on training folds only

## Final Model Results To Report

Held-out time-based test-set comparison:

| Rank | Model | Variant | Undersampling | Accuracy | Balanced Accuracy | Recall | Precision | F1 | ROC-AUC | Average Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CatBoost | cat_depth8_lr0_03 | No | 0.412 | 0.530 | 0.991 | 0.387 | 0.556 | 0.668 | 0.546 |
| 2 | XGBoost | xgb_depth4_lr0_05 | No | 0.395 | 0.519 | 1.000 | 0.381 | 0.551 | 0.654 | 0.541 |
| 3 | LightGBM | lgbm_depth6_lr0_05_us | Yes | 0.392 | 0.514 | 0.991 | 0.378 | 0.548 | 0.646 | 0.526 |
| 4 | Stacked Ensemble | logistic_meta_stack | No | 0.375 | 0.503 | 1.000 | 0.373 | 0.543 | 0.658 | 0.584 |
| 5 | Weighted Blend | weighted_probability_blend | No | 0.375 | 0.503 | 1.000 | 0.373 | 0.543 | 0.653 | 0.556 |
| 6 | Logistic Regression | logit_c0_6_l1_0_2 | No | 0.402 | 0.515 | 0.955 | 0.379 | 0.543 | 0.655 | 0.611 |
| 7 | Random Forest | rf_depth12_leaf1 | No | 0.372 | 0.500 | 1.000 | 0.372 | 0.542 | 0.677 | 0.567 |

Interpretation:

- Best overall balanced model by F1: CatBoost
- Best ranking/discrimination by ROC-AUC: Random Forest
- Best average precision: Logistic Regression
- Across the model family, recall is consistently very high but precision remains modest
- The system is therefore better framed as a high-sensitivity early warning tool than as a high-specificity classifier

Across-model mean performance:

- Mean accuracy: `0.389`
- Mean balanced accuracy: `0.512`
- Mean recall: `0.991`
- Mean precision: `0.377`
- Mean F1: `0.547`
- Mean ROC-AUC: `0.659`
- Mean average precision: `0.562`

Primary result files:

- [model_performance_comparison_table.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/model_performance_comparison_table.md)
- [model_performance_comparison_table.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/model_performance_comparison_table.csv)
- [ensemble_model_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/modeling/primary_2018_2025_ensemble/ensemble_model_comparison.csv)
- [ensemble_model_summary.json](/C:/Users/USER/Cholera%20Climate%20ML/modeling/primary_2018_2025_ensemble/ensemble_model_summary.json)

## Main Research Questions And Evidence-Based Answers

### RQ1. What are the major spatial and temporal patterns of cholera outbreaks in Nigeria?

Answer:

Outbreak burden is spatially concentrated in recurrent states such as Katsina, Zamfara, Bayelsa, Bauchi, and Kano. The strongest seasonal peak occurs in July, with peak months concentrated in July, August, and September. The North-West and North-East contribute substantial recurrent burden.

Evidence files:

- [state_burden_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/state_burden_summary.csv)
- [year_burden_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/year_burden_summary.csv)
- [month_seasonality_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/month_seasonality_summary.csv)

### RQ2. To what extent are cholera outbreaks explained by climatic factors, structural vulnerability, or their interaction?

Answer:

Climatic variables matter, but outbreak-history features are the strongest contributors in the tree-based evidence. Structural vulnerability and interaction terms add signal, but their marginal gain is weaker and less consistent than temporal outbreak-history features.

Evidence files:

- [feature_group_importance_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/feature_group_importance_summary.csv)
- [ablation_gain_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/ablation_gain_summary.csv)

### RQ3. Do lagged climate indicators improve the prediction of cholera outbreaks compared with same-month indicators?

Answer:

Yes, but only modestly. Lagged climate improves prediction slightly, rather than dramatically. The clearest improvements occur when lagged climate is combined with temporal outbreak-history features rather than used alone.

Evidence files:

- [ablation_model_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/ablation_model_comparison.csv)
- [ablation_gain_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/ablation_gain_summary.csv)

### RQ4. How much does prediction performance improve when WASH, poverty, population, and surface-water variables are added to climate predictors?

Answer:

The gain is mixed. Simple addition of vulnerability variables alone does not guarantee improvement and may slightly reduce logistic ROC-AUC in some ablation settings. The stronger gains appear when vulnerability indicators are combined with temporal outbreak-history and richer feature structures.

Evidence files:

- [ablation_gain_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/ablation_gain_summary.csv)
- [outbreak_vs_non_outbreak_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/outbreak_vs_non_outbreak_comparison.csv)

### RQ5. Can a probabilistic machine learning model generate interpretable and operationally useful early-warning estimates for cholera outbreak risk in Nigeria?

Answer:

Yes, with moderate predictive strength. The final model family achieves very high recall, moderate F1, and moderate ROC-AUC, indicating practical value for early warning when the priority is not to miss outbreaks. Alert outputs can be translated into operational categories such as LOW, ELEVATED, and CRITICAL.

Evidence files:

- [alert_category_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/alert_category_summary.csv)
- [latest_alert_report.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/latest_alert_report.csv)
- [model_performance_comparison_table.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/model_performance_comparison_table.md)

## Sub-Question Findings To Preserve

- Highest burden year in the panel: 2021
- Peak outbreak month: July
- Highest-risk state by outbreak rate: Katsina
- High-risk states are not uniform; they combine different structural and environmental profiles
- Outbreak months differ from non-outbreak months most strongly on recent burden and outbreak-history features
- Surface-water exposure contributes as a secondary factor
- Logistic regression remains the most interpretable model family
- CatBoost currently offers the strongest balanced predictive performance

Source files:

- [subquestion_answers.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/subquestion_answers.csv)
- [high_vs_low_risk_state_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/high_vs_low_risk_state_comparison.csv)
- [outbreak_vs_non_outbreak_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/outbreak_vs_non_outbreak_comparison.csv)

## Descriptive Results To Mention

Top high-risk states by outbreak rate:

- Katsina: outbreak rate `0.605`
- Zamfara: outbreak rate `0.535`
- Bayelsa: outbreak rate `0.535`
- Bauchi: outbreak rate `0.512`
- Kano: outbreak rate `0.512`
- Borno: outbreak rate `0.488`

Examples of heavy burden states by total cases:

- Borno: `10,267`
- Bauchi: `9,859`
- Katsina: `2,621`
- Yobe: `2,402`
- Zamfara: `2,035`

Source:

- [state_burden_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/state_burden_summary.csv)

## Alert Output To Mention

Latest forecast summary:

- CRITICAL: `30` states
- ELEVATED: `6` states
- LOW: `1` state

Examples of CRITICAL states in the latest alert table:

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

Source files:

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

## Recommended Results Narrative

Use this logic when rewriting the Results section:

1. Start with dataset construction and descriptive scope.
2. Present spatial and seasonal outbreak patterns.
3. Compare outbreak and non-outbreak months and high-risk versus low-risk states.
4. Present ablation evidence for climate, lagged climate, vulnerability, and outbreak-history features.
5. Present the full model comparison table.
6. State clearly that CatBoost gave the best balanced F1 result, Random Forest the best ROC-AUC, and Logistic Regression the best average precision.
7. End with the alert-category output and operational interpretation.

## Required Cautions For The Paper Generator

- Do not claim high accuracy.
- Do not describe the model as deployment-ready.
- Do not say vulnerability variables alone strongly improved prediction; the evidence is mixed.
- Do not replace the final model results with the older stale evidence-pack metrics.
- Do emphasize that recall is very high and precision is modest.
- Do frame the system as a moderate-performance, high-sensitivity early warning framework.

## Recommended Conclusion Language

The study demonstrates the feasibility of climate-sensitive cholera outbreak prediction in Nigeria using a reproducible state-month pipeline that integrates surveillance, climate, WASH, population, poverty, and surface-water data. Predictive performance is moderate rather than high, but the models consistently achieve very high recall, supporting their value for preparedness-oriented early warning. The results also suggest that outbreak-history features contribute more predictive signal than climate variables alone, while structural vulnerability indicators provide additional but mixed marginal gains.

## Files The Paper Generator Should Prioritize

- [paper_generator_input.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/paper_generator_input.md)
- [model_performance_comparison_table.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/model_performance_comparison_table.md)
- [main_research_question_answers.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/main_research_question_answers.csv)
- [subquestion_answers.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/subquestion_answers.csv)
- [paper_research_evidence_pack.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/paper_research_evidence_pack.md)

## Important Final Note

The older evidence pack still contains stale model language that predates the final ensemble run. When generating the paper, use the updated model comparison table and the results in this document as the authoritative final model evidence.
