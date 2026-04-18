# Primary Research Evidence Pack

## Scope

- Analysis window: `2021-2025`
- Geography: Nigeria `36 states + FCT`
- Unit of analysis: `state-month`
- Primary target: `one-month-ahead outbreak_binary`
- Best recall model: `logistic_regression`

## Core Evidence Files

- Dataset profile: `dataset_profile.csv`
- Objective matrix: `objective_evidence_matrix.csv`
- Research question matrix: `research_question_evidence_matrix.csv`
- Predictor evidence table: `predictor_evidence_table.csv`
- Latest alert table: `latest_forecast_alert_table.csv`

## Main Findings

- The primary forecast-ready dataset supports a real `one-month-ahead` cholera prediction exercise rather than only same-month classification.
- On the held-out time-based test set, `logistic_regression` achieved recall `0.536`, precision `0.431`, F1 `0.478`, and ROC-AUC `0.599`.
- Random Forest traded recall for precision, with recall `0.355` and precision `0.609`.
- Predictor evidence points most consistently toward rainfall, humidity, water and sanitation access, poverty, and population-related structure as relevant outbreak signals.
- A first operational alert prototype is now available for `2025-04`.

## Interpretation Against Research Questions

The evidence indicates that monthly state-level cholera risk can be predicted from open climate and vulnerability data, but current baseline performance is moderate rather than strong. This is enough to support a defensible first-phase early warning framework, not a mature production forecasting system.

The current results also show that model choice depends on the policy goal. If the priority is to miss fewer outbreaks, the recall-oriented logistic model is preferable. If the priority is fewer false alarms, the random forest is more conservative.

## Next Research Step

The most important next improvement is to add temporal outbreak-history features such as prior-month outbreak, prior-month cases, and short rolling windows. That is the clearest path to stronger predictive evidence in the next model iteration.
