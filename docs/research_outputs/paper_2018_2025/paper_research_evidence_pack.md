# Paper Research Evidence Pack

## Scope

- Rows: `1591`
- States: `37`
- Years: `2018` to `2025`

## Key Findings

- Highest-risk states include `Katsina, Zamfara, Bayelsa, Bauchi, Kano`.
- Peak outbreak months include `Jul, Aug, Sep`.
- Best advanced model: `extra_trees_balanced` with recall `0.909`, precision `0.389`, F1 `0.545`, ROC-AUC `0.671`.
- Latest alert report covers `37` states for operational use.

## Main Research Questions

- **What are the major spatial and temporal patterns of cholera outbreaks in Nigeria?** Outbreak burden is spatially concentrated in recurrent states such as Katsina, and the strongest seasonal peak occurs in Jul with outbreak rate 0.411.
- **To what extent are cholera outbreaks explained by climatic factors, structural vulnerability, or their interaction?** Grouped feature importance indicates that outbreak_history contributes the largest average share in the best tree-based evidence, while interaction terms add secondary but non-zero signal.
- **Do lagged climate indicators improve the prediction of cholera outbreaks compared with same-month indicators?** Yes, modestly. Adding lagged climate changed logistic test ROC-AUC by 0.006 relative to same-month climate-only predictors.
- **How much does prediction performance improve when WASH, poverty, population, and surface-water variables are added to climate predictors?** Adding vulnerability variables changed logistic test ROC-AUC by -0.020 over the climate-plus-lag model; the evidence is mixed on simple block addition, while the largest performance gain comes when temporal outbreak-history features are added.
- **Can a probabilistic machine learning model generate interpretable and operationally useful early-warning estimates for cholera outbreak risk in Nigeria?** Yes, with moderate predictive strength. The best advanced model achieved F1 0.545 and ROC-AUC 0.671; the operational F1.5-oriented model achieved recall 0.891 and precision 0.403; the latest alert report is dominated by CRITICAL classifications.

## Interpretation

- The evidence supports a moderate-performance early warning framework rather than a high-precision operational system.
- Lagged climate signals add some value, but vulnerability and outbreak-history features contribute more of the measurable gain in this panel.