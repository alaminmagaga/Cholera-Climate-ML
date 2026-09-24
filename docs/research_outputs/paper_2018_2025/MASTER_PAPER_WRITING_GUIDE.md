# Master Paper Writing Guide: Cholera Study

This document consolidates the final cholera study into one writing file. It includes the final title, aim, objectives, research questions, working hypotheses, headline results, interpretation rules, and the exact tables, figures, notebooks, and output files to use when drafting the paper.

## 1. Final Study Identity

### Title

Probabilistic Machine Learning for Climate-Sensitive Cholera Outbreak Risk Prediction in Nigeria

### Aim

To develop and evaluate a probabilistic machine learning framework for predicting state-month cholera outbreak risk in Nigeria using climate, WASH, poverty, population, surface-water, and temporal outbreak-history data.

### General Objective

To assess the spatial and temporal burden of cholera outbreaks in Nigeria, distinguish the relative roles of short-term climate, structural vulnerability, and outbreak history, and translate the results into an interpretable early-warning framework.

### Specific Objectives

1. To compile a clean and harmonized state-month cholera outbreak dataset for Nigeria from publicly available reports.
2. To collect and preprocess core predictor datasets on rainfall, temperature, humidity proxies, WASH access, population, poverty, and surface-water exposure.
3. To construct a state-month panel dataset covering Nigeria's 36 states and the Federal Capital Territory.
4. To describe the spatial, temporal, seasonal, and severity-related patterns of cholera outbreaks in Nigeria.
5. To compare outbreak dynamics across outbreak and non-outbreak months, high-risk and low-risk states, and earlier and later periods.
6. To examine whether cholera outbreaks are explained more strongly by short-term climatic triggers, persistent structural vulnerability, or their interaction.
7. To assess the role of lagged climate indicators and other feature structures in improving outbreak prediction.
8. To train and compare baseline and advanced machine learning models for state-month cholera outbreak prediction.
9. To generate interpretable outbreak probabilities and translate them into simple public-health alert categories.
10. To produce a reproducible codebase, cleaned dataset, and research paper draft suitable for publication and policy use.

### Research Questions

1. What are the major spatial and temporal patterns of cholera outbreaks in Nigeria?
2. To what extent are cholera outbreaks explained by climatic factors, structural vulnerability, or their interaction?
3. Do lagged climate indicators improve the prediction of cholera outbreaks compared with same-month indicators?
4. How much does prediction performance improve when WASH, poverty, population, and surface-water variables are added to climate predictors?
5. Can a probabilistic machine learning model generate interpretable and operationally useful early-warning estimates for cholera outbreak risk in Nigeria?

### Working Hypotheses

1. Cholera outbreak burden differs across states, regions, months, and years in Nigeria.
2. Climatic conditions, structural vulnerability, and outbreak history contribute jointly to outbreak prediction, but outbreak history contributes the strongest predictive signal.
3. Lagged climate indicators improve predictive performance relative to same-month climate indicators alone, but the gain is modest.
4. Adding vulnerability features to climate-only models does not guarantee large performance gains unless they are combined with temporal outbreak-history features.
5. Probabilistic machine learning can generate useful high-sensitivity early-warning estimates even if precision and plain accuracy remain moderate.

## 2. Study Scope and Core Analytical Design

### Final Scope

- Country: Nigeria
- Administrative units: 36 states plus the Federal Capital Territory
- Unit of analysis: state-month
- Outcome: cholera outbreak binary and one-month-ahead outbreak binary
- Core analytical period in the final panel: 2018 to 2025
- Forecast-ready modeling rows: 1,369
- Total compiled panel rows: 1,591

### Core Design Layers

- outcome data construction
- multi-source predictor preprocessing
- merged panel construction
- descriptive epidemiology
- comparative analysis
- feature engineering
- predictive machine learning
- model comparison
- alert translation
- paper evidence packaging

### Main Output Folders

- `docs/research_outputs/paper_2018_2025/`
- `visualizations/paper_2018_2025/`
- `notebooks/`
- `modeling/primary_2018_2025_advanced/`
- `modeling/primary_2018_2025_optimized/`
- `modeling/primary_2018_2025_ensemble/`
- `data/processed_data/final/`

### Final Notebook Workflow

The whole study is now runnable as a notebook-first workflow. The main validated execution path is:

```powershell
.\.venv\Scripts\python.exe scripts\notebooks\run_notebooks.py
```

The core implementation notebooks are:

- `00_project_setup.ipynb`
- `01_data_collection_and_inventory.ipynb`
- `02_outcome_data_construction.ipynb`
- `03_predictor_preprocessing.ipynb`
- `04_panel_construction.ipynb`
- `05_eda_and_descriptive_results.ipynb`
- `06_feature_engineering.ipynb`
- `07_model_training_and_tuning.ipynb`
- `08_model_evaluation_and_alerts.ipynb`
- `09_paper_outputs.ipynb`

## 3. Final Dataset and Data Sources

### Final Dataset Profile

- Rows: 1,591
- States: 37
- Regions: 6
- Year range: 2018 to 2025
- Observed periods: 43
- Outbreak months: 426
- Outbreak rate: 0.2678
- Total cholera cases: 41,898
- Forecast-ready rows: 1,369
- Advanced held-out test rows: 296
- Advanced held-out test positives: 110

Source file:

- `docs/research_outputs/paper_2018_2025/dataset_profile.csv`

### Data Sources Used in the Merged Panel

- NCDC cholera reports for outbreak labels and case burden
- CHIRPS rainfall for rainfall totals, anomalies, and lagged rainfall
- ERA5 for temperature and humidity proxy variables
- WHO/UNICEF JMP for improved water and sanitation access
- WorldPop for population totals and density
- state-level poverty indicators with explicit missingness handling
- JRC Global Surface Water for occurrence, seasonality, and maximum extent

### Important Data Limitation to State Clearly

The Gina/Charnley historical source is not the primary source for the final main panel. It was used only as a secondary historical extension workflow. In the current workspace, the external Gina raw source folder is absent, but the already processed extension outputs remain available.

## 4. Results by Research Question and Objective

### RQ1 / Objectives 1, 3, 4, and part of 5

#### Question

What are the major spatial and temporal patterns of cholera outbreaks in Nigeria?

#### Direct Answer

Cholera outbreaks in the compiled Nigeria state-month panel are spatially concentrated in a subset of recurrent high-risk states, especially in the North-West and North-East, and they are strongly seasonal, with the highest outbreak activity occurring in July, August, and September.

#### Headline Results

- Total compiled panel rows: 1,591
- Total outbreak months: 426
- Overall outbreak rate: 26.78%
- Total cholera cases: 41,898

Top states by outbreak rate:

- Katsina: 60.47%
- Zamfara: 53.49%
- Bayelsa: 53.49%
- Bauchi: 51.16%
- Kano: 51.16%
- Borno: 48.84%

Top states by total cases:

- Borno: 10,267
- Bauchi: 9,859
- Katsina: 2,621
- Yobe: 2,402
- Zamfara: 2,035

Regional outbreak rate:

- North-West: 41.20%
- North-East: 40.70%
- South-South: 21.32%
- North-Central: 20.27%
- South-West: 18.22%
- South-East: 15.81%

Seasonal outbreak rate by month:

- July: 41.08%
- August: 38.51%
- September: 32.43%
- February: 29.73%
- December: 28.83%

Severity profile among outbreak rows:

- low severity rows: 223
- medium severity rows: 96
- high severity rows: 107
- mean cases in high severity rows: 361.52
- states affected by at least one high severity month: 25

Highest total burden year:

- 2021

#### Recommended Figures to Include

- `state_outbreak_rate_top20.png`
- `year_burden_and_outbreak_rate.png`
- `seasonality_outbreak_rate_and_severity.png`
- `region_month_outbreak_heatmap.png`
- `year_month_outbreak_heatmap.png`

#### Recommended Tables to Include

- `dataset_profile.csv`
- `state_burden_summary.csv`
- `year_burden_summary.csv`
- `month_seasonality_summary.csv`
- `region_summary.csv`
- `severity_summary.csv`

#### Best Writing Use

Use this section to establish that cholera burden is both high and unevenly distributed across geography and time. Emphasize recurrence, northern concentration, and monsoon-season clustering.

### RQ2 / Objective 6

#### Question

To what extent are cholera outbreaks explained by climatic factors, structural vulnerability, or their interaction?

#### Direct Answer

The evidence indicates that outbreak history contributes the largest share of predictive signal, while structural vulnerability contributes meaningful secondary signal and interaction terms contribute smaller but non-zero signal. Short-term climate matters, but it does not dominate the prediction layer by itself.

#### Headline Results

Grouped feature importance in the best tree-based interpretation layer, Extra Trees:

- outbreak history: 54.99%
- structural vulnerability: 16.18%
- short-term climate: 12.22%
- seasonality: 6.34%
- interaction terms: 5.84%
- surface water: 4.42%

Grouped feature importance in Logistic Regression:

- outbreak history: 44.47%
- short-term climate: 21.18%
- structural vulnerability: 16.01%
- surface water: 14.09%
- interaction terms: 3.97%
- seasonality: 0.28%

#### Recommended Figures to Include

- `grouped_feature_importance.png`

#### Recommended Tables to Include

- `feature_group_importance_summary.csv`

#### Best Writing Use

Use this section to argue that cholera prediction in this panel is multi-causal in structure, but most strongly tied to temporal outbreak continuity and accumulated local risk conditions rather than climate-only shocks.

### RQ3 / Objective 7

#### Question

Do lagged climate indicators improve the prediction of cholera outbreaks compared with same-month indicators?

#### Direct Answer

Yes, but only modestly. Lagged climate improves performance slightly over same-month climate-only predictors, while the largest performance gains occur when temporal outbreak-history features are added.

#### Headline Results

Logistic Regression ablation:

- lagged climate vs same-month climate:
  - delta ROC-AUC: +0.006
  - delta average precision: +0.009

Extra Trees ablation:

- lagged climate vs same-month climate:
  - delta ROC-AUC: -0.007
  - delta average precision: +0.008

Largest gain came from adding the full temporal feature block:

Logistic Regression:

- full temporal vs interaction:
  - delta ROC-AUC: +0.080
  - delta average precision: +0.098

Extra Trees:

- full temporal vs interaction:
  - delta ROC-AUC: +0.074
  - delta average precision: +0.062

#### Recommended Figures to Include

- `feature_block_ablation_performance.png`

#### Recommended Tables to Include

- `ablation_model_comparison.csv`
- `ablation_gain_summary.csv`

#### Best Writing Use

State clearly that lagged climate helps, but not dramatically. The central insight is that temporal outbreak structure contributes more than lagged climate alone.

### RQ4 / Objectives 2, 5, and 6

#### Question

How much does prediction performance improve when WASH, poverty, population, and surface-water variables are added to climate predictors?

#### Direct Answer

The evidence is mixed when vulnerability variables are added as a simple block. In the ablation results, climate-plus-vulnerability did not consistently improve ROC-AUC over climate-plus-lag, but the combined model became more informative when vulnerability indicators were integrated with outbreak-history and interaction features.

#### Headline Results

Logistic Regression:

- vulnerability vs climate-plus-lag:
  - delta ROC-AUC: -0.020
  - delta average precision: +0.003

Extra Trees:

- vulnerability vs climate-plus-lag:
  - delta ROC-AUC: -0.023
  - delta average precision: +0.022

Outbreak vs non-outbreak standardized differences showed meaningful vulnerability contrasts, including:

- improved water access: 0.455
- poor WASH index: 0.406
- poverty rate model: 0.392
- improved sanitation access: 0.336

High-risk vs low-risk state contrasts showed:

- poverty rate model difference: +36.63
- poor WASH index difference: +13.28
- improved water access difference: -16.22
- improved sanitation access difference: -10.34

#### Recommended Figures to Include

- `outbreak_vs_non_outbreak_differences.png`
- `high_vs_low_risk_profiles.png`
- `feature_block_ablation_performance.png`

#### Recommended Tables to Include

- `outbreak_vs_non_outbreak_comparison.csv`
- `high_vs_low_risk_state_comparison.csv`
- `ablation_model_comparison.csv`
- `ablation_gain_summary.csv`

#### Best Writing Use

Do not oversell the simple additive gain from vulnerability features alone. The defensible point is that vulnerability variables help explain persistent risk structure, but they perform best in combination with temporal outbreak history rather than as a standalone boost over climate-only models.

### RQ5 / Objectives 8 and 9

#### Question

Can a probabilistic machine learning model generate interpretable and operationally useful early-warning estimates for cholera outbreak risk in Nigeria?

#### Direct Answer

Yes, with moderate predictive strength and very high sensitivity. The models are useful as high-recall early-warning tools, but they are not high-precision or high-accuracy systems.

#### Headline Results

Final ensemble comparison on held-out test data:

Best F1:

- CatBoost (`cat_depth8_lr0_03`)
- Accuracy: 0.412
- Balanced Accuracy: 0.530
- Recall: 0.991
- Precision: 0.387
- F1: 0.556
- ROC-AUC: 0.668
- Average Precision: 0.546

Best ROC-AUC:

- Random Forest (`rf_depth12_leaf1`)
- ROC-AUC: 0.677

Best Average Precision:

- Logistic Regression (`logit_c0_6_l1_0_2`)
- Average Precision: 0.611

Strongest advanced non-ensemble result:

- Extra Trees Balanced
- Recall: 0.909
- Precision: 0.389
- F1: 0.545
- ROC-AUC: 0.671
- Average Precision: 0.577

Average performance across the final ensemble comparison:

- mean accuracy: 0.388
- mean balanced accuracy: 0.511
- mean recall: 0.991
- mean precision: 0.377
- mean F1: 0.546
- mean ROC-AUC: 0.658
- mean average precision: 0.560

Latest alert output:

- CRITICAL: 30 states
- ELEVATED: 6 states
- LOW: 1 state

Highest latest modeled probability:

- 0.500

#### Recommended Figures to Include

- `model_performance_comparison_table.md`
- `latest_alerts_top20.png`

#### Recommended Tables to Include

- `model_performance_comparison_table.csv`
- `advanced_model_comparison.csv`
- `optimized_threshold_policy_test_metrics.csv`
- `alert_category_summary.csv`
- `latest_alert_report.csv`

#### Best Writing Use

Write this section as a high-sensitivity early-warning result. Do not claim high accuracy. The strongest defensible wording is that the model family shows moderate discrimination and operational promise for outbreak-sensitive surveillance.

## 5. Results by Sub-Question

### Highest burden, recurrence, and severity

- Highest total burden year: 2021
- Peak month: July
- Highest-risk state by outbreak rate: Katsina

### Seasonal patterns

- Outbreak rates peak in July, August, and September
- North-West is the highest-burden region by outbreak rate

### Climate and lag associations

- Strongest outbreak-vs-non-outbreak contrasts include:
  - current cases log1p
  - lag1 outbreak
  - rolling 3-month outbreak sum
- lagged rainfall adds measurable but modest predictive value

### WASH, poverty, and population pressure

- High-risk states differ strongly from low-risk states on poverty, WASH, and outbreak burden
- structural vulnerability is a meaningful predictor block

### Surface water contribution

- surface-water variables contribute secondary but non-zero signal
- their role is smaller than outbreak history and structural vulnerability

### High-risk vs low-risk state types

- high-risk states combine high outbreak rates with poorer structural profiles
- outbreak-prone states are not uniform and differ by region and environmental setting

### Outbreak vs non-outbreak conditions

- outbreak months show stronger recent-burden indicators and several vulnerability contrasts

### Added value of vulnerability with climate

- gains are mixed when vulnerability variables are added as a single block
- clearer gains appear once temporal outbreak-history features are included

### Best and most interpretable model

- best balanced final model: CatBoost
- strongest advanced non-ensemble model: Extra Trees Balanced
- most interpretable model family: Logistic Regression

### Alert category translation

- the model outputs can be translated into CRITICAL, ELEVATED, and LOW categories
- the latest forecast is dominated by CRITICAL classifications

## 6. Recommended Figure List for the Main Paper

If you want a focused main paper, these are the strongest figure candidates:

1. `state_outbreak_rate_top20.png`
2. `year_burden_and_outbreak_rate.png`
3. `seasonality_outbreak_rate_and_severity.png`
4. `region_month_outbreak_heatmap.png`
5. `outbreak_vs_non_outbreak_differences.png`
6. `high_vs_low_risk_profiles.png`
7. `grouped_feature_importance.png`
8. `feature_block_ablation_performance.png`
9. `latest_alerts_top20.png`

Optional supporting figure:

10. `year_month_outbreak_heatmap.png`

## 7. Recommended Table List for the Main Paper

1. Dataset profile table
2. State burden summary
3. Year burden summary
4. Month seasonality summary
5. Outbreak vs non-outbreak comparison
6. High-risk vs low-risk comparison
7. Feature-group importance summary
8. Ablation model comparison
9. Final model performance comparison table
10. Alert category summary

## 8. Best Section-by-Section Paper Writing Order

1. Introduction
2. Background and justification
3. Problem statement
4. Aim, objectives, and research questions
5. Methods
6. Data sources and study design
7. Outcome construction and predictor preprocessing
8. Feature engineering and modeling strategy
9. Results
10. Spatial and temporal burden
11. Comparative outbreak dynamics
12. Climate, vulnerability, and lag findings
13. Model performance and alert outputs
14. Discussion
15. Policy relevance
16. Limitations
17. Conclusion

## 9. Key Interpretation Rules While Writing

1. Treat feature importance and ablation as predictive interpretation, not causal proof.
2. Treat outbreak-history dominance as a substantive empirical finding, not as a flaw.
3. Treat lagged climate as useful but modest.
4. Treat vulnerability variables as structurally informative even where simple ROC-AUC gains are small.
5. Treat the alert system as an early-warning prototype, not a production deployment.
6. Do not describe the models as high-accuracy models.
7. Use recall, F1, ROC-AUC, and average precision as the main performance language, not plain accuracy alone.
8. If discussing older Gina/Charnley data, frame it as a secondary extension workflow rather than the main outcome source.

## 10. Writing Cautions for AI Paper Generators

Do not let the AI writer do any of the following:

1. Do not claim nationwide operational readiness.
2. Do not claim causal effects from the predictive models.
3. Do not claim that vulnerability-only predictors strongly improved performance in all settings.
4. Do not claim that lagged climate created large predictive gains.
5. Do not replace the final ensemble results with older baseline results.
6. Do not report a higher accuracy, ROC-AUC, F1, or precision than the values listed here.

## 11. Core Files to Keep Open While Writing

Primary master file:

- `docs/research_outputs/paper_2018_2025/MASTER_PAPER_WRITING_GUIDE.md`

Core evidence files:

- `docs/research_outputs/paper_2018_2025/comprehensive_paper_report_input.md`
- `docs/research_outputs/paper_2018_2025/paper_generator_input.md`
- `docs/research_outputs/paper_2018_2025/model_performance_comparison_table.md`
- `docs/research_outputs/paper_2018_2025/main_research_question_answers.csv`
- `docs/research_outputs/paper_2018_2025/subquestion_answers.csv`
- `docs/research_outputs/paper_2018_2025/objective_evidence_matrix.csv`

Core data summary files:

- `docs/research_outputs/paper_2018_2025/dataset_profile.csv`
- `docs/research_outputs/paper_2018_2025/state_burden_summary.csv`
- `docs/research_outputs/paper_2018_2025/year_burden_summary.csv`
- `docs/research_outputs/paper_2018_2025/month_seasonality_summary.csv`
- `docs/research_outputs/paper_2018_2025/region_summary.csv`
- `docs/research_outputs/paper_2018_2025/severity_summary.csv`

Comparative and explanatory files:

- `docs/research_outputs/paper_2018_2025/outbreak_vs_non_outbreak_comparison.csv`
- `docs/research_outputs/paper_2018_2025/high_vs_low_risk_state_comparison.csv`
- `docs/research_outputs/paper_2018_2025/early_vs_late_period_comparison.csv`
- `docs/research_outputs/paper_2018_2025/feature_group_importance_summary.csv`
- `docs/research_outputs/paper_2018_2025/ablation_model_comparison.csv`
- `docs/research_outputs/paper_2018_2025/ablation_gain_summary.csv`

Model and alert files:

- `docs/research_outputs/paper_2018_2025/model_performance_comparison_table.csv`
- `docs/research_outputs/paper_2018_2025/advanced_model_comparison.csv`
- `docs/research_outputs/paper_2018_2025/optimized_threshold_policy_test_metrics.csv`
- `docs/research_outputs/paper_2018_2025/alert_category_summary.csv`
- `docs/research_outputs/paper_2018_2025/latest_alert_report.csv`

Notebook execution files:

- `notebooks/README.md`
- `scripts/notebooks/run_notebooks.py`
- `scripts/notebooks/generate_notebook_suite.py`

## 12. Final Bottom-Line Summary for the Writer

The final paper should present this study as a reproducible, state-month cholera early-warning framework for Nigeria that combines climate, vulnerability, and outbreak-history signals. The descriptive evidence shows strong northern concentration and clear seasonality. The predictive evidence shows moderate discrimination, high recall, and useful alert translation, with CatBoost giving the best balanced final F1 result, Random Forest the strongest ROC-AUC, and Logistic Regression the strongest average precision. The study is strong enough for a defensible research paper, but it must be written honestly as a high-sensitivity early-warning study rather than a high-accuracy operational forecasting system.
