# Prompt For AI Paper Generator

Use the attached project evidence to write a complete academic research paper based strictly on the implemented study and current results.

## Primary Instruction

Write a full research paper in clear academic prose using the evidence in the attached files. The paper must be faithful to the actual results and must not invent stronger performance, additional datasets, or unsupported conclusions.

## Working Title

Probabilistic Machine Learning for Climate-Sensitive Cholera Outbreak Risk Prediction in Nigeria

## Core Source Files To Use

Use these files as the authoritative evidence base:

- [paper_generator_input.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/paper_generator_input.md)
- [model_performance_comparison_table.md](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/model_performance_comparison_table.md)
- [main_research_question_answers.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/main_research_question_answers.csv)
- [subquestion_answers.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/subquestion_answers.csv)
- [dataset_profile.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/dataset_profile.csv)
- [state_burden_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/state_burden_summary.csv)
- [year_burden_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/year_burden_summary.csv)
- [month_seasonality_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/month_seasonality_summary.csv)
- [outbreak_vs_non_outbreak_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/outbreak_vs_non_outbreak_comparison.csv)
- [high_vs_low_risk_state_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/high_vs_low_risk_state_comparison.csv)
- [ablation_gain_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/ablation_gain_summary.csv)
- [ablation_model_comparison.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/ablation_model_comparison.csv)
- [feature_group_importance_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/feature_group_importance_summary.csv)
- [alert_category_summary.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/alert_category_summary.csv)
- [latest_alert_report.csv](/C:/Users/USER/Cholera%20Climate%20ML/docs/research_outputs/paper_2018_2025/latest_alert_report.csv)

## Important Authority Rule

If there is any conflict between older notes and newer model summaries, treat `paper_generator_input.md` and `model_performance_comparison_table.md` as the final authority for the paper.

## Required Paper Structure

Write the paper with these sections:

1. Title
2. Abstract
3. Keywords
4. Introduction
5. Background and Justification
6. Problem Statement
7. Aim and Specific Objectives
8. Research Questions
9. Materials and Methods
10. Study Area
11. Data Sources and Variables
12. Data Processing and Feature Engineering
13. Modeling Strategy
14. Results
15. Discussion
16. Policy and Public Health Relevance
17. Limitations
18. Conclusion
19. References placeholder section
20. Appendix or Supplementary Note placeholder if useful

## Results Section Requirements

In the Results section, you must explicitly cover:

- dataset size and analytical scope
- spatial outbreak patterns
- temporal and seasonal outbreak patterns
- high-risk state patterns
- outbreak vs non-outbreak comparisons
- high-risk vs low-risk state comparisons
- lagged climate and feature-block ablation findings
- final model comparison across all models
- alert-category results and operational interpretation

## Exact Final Model Results To Preserve

Use these exact model results in the paper:

| Model | Accuracy | Balanced Accuracy | Recall | Precision | F1 | ROC-AUC | Average Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 0.412 | 0.530 | 0.991 | 0.387 | 0.556 | 0.668 | 0.546 |
| XGBoost | 0.395 | 0.519 | 1.000 | 0.381 | 0.551 | 0.654 | 0.541 |
| LightGBM | 0.392 | 0.514 | 0.991 | 0.378 | 0.548 | 0.646 | 0.526 |
| Logistic Regression | 0.402 | 0.515 | 0.955 | 0.379 | 0.543 | 0.655 | 0.611 |
| Random Forest | 0.372 | 0.500 | 1.000 | 0.372 | 0.542 | 0.677 | 0.567 |
| Stacked Ensemble | 0.375 | 0.503 | 1.000 | 0.373 | 0.543 | 0.658 | 0.584 |
| Weighted Blend | 0.375 | 0.503 | 1.000 | 0.373 | 0.543 | 0.653 | 0.556 |

Across-model mean performance:

- Accuracy: 0.389
- Balanced Accuracy: 0.512
- Recall: 0.991
- Precision: 0.377
- F1: 0.547
- ROC-AUC: 0.659
- Average Precision: 0.562

Interpretation to preserve:

- CatBoost is the best balanced model by F1.
- Random Forest has the highest ROC-AUC.
- Logistic Regression has the highest Average Precision.
- The model family is high-sensitivity and moderate-performance, not high-precision.

## Exact Descriptive Results To Preserve

Use these results where relevant:

- States: 37
- Observed month-periods: 43
- Total rows: 1,591
- Outbreak months: 426
- Outbreak rate: 0.2678
- Total cholera cases: 41,898
- Highest-risk states include Katsina, Zamfara, Bayelsa, Bauchi, Kano, and Borno.
- Peak outbreak months are July, August, and September.
- Highest burden year is 2021.
- Latest alert summary: 30 CRITICAL, 6 ELEVATED, 1 LOW.

## Writing Constraints

You must follow these rules:

- Do not claim the model is highly accurate.
- Do not describe the system as deployment-ready.
- Do not say vulnerability variables alone strongly improved prediction; the evidence is mixed.
- Do not replace the final model scores with older stale values.
- Do emphasize that recall is very high and precision is modest.
- Do frame the work as a moderate-performance, high-sensitivity early warning framework.
- Do state that outbreak-history features contribute more predictive signal than climate variables alone.
- Do present the study as policy-relevant and methodologically useful even though performance is moderate.

## Tone And Style

- Write in formal academic style.
- Use clear transitions and precise scientific language.
- Avoid exaggeration.
- Keep claims proportional to the evidence.
- Make the Discussion critical and realistic.

## Output Request

Generate:

1. A complete paper draft.
2. A concise abstract.
3. A strong Results section grounded in the exact metrics above.
4. A limitations section that is honest but not self-defeating.
5. Suggested figure placement points based on the available visualizations.

## Final Reminder

This is a real evidence-based draft request, not a brainstorming prompt. Use only the implemented study outputs and preserve the exact current model results.
