# High-Burden Severity Results

- Main task: `high-burden severity detection among active state-months`
- High-burden threshold: `100` reported cases
- Best validation model: `catboost`
- Selected decision threshold: `0.07363`
- Test balanced accuracy: `0.697042`
- Test precision: `0.363636`
- Test recall: `0.444444`
- Test F1: `0.4`
- Test average precision: `0.464628`
- Test ROC-AUC: `0.63709`

## Interpretation

- This is the strongest severity formulation currently implemented.
- It is more stable than exact burden regression and more operationally interpretable than weak count prediction on held-out future periods.
- If this formulation remains the strongest after further tuning, the severity paper should emphasize severe-burden detection as the primary predictive task and retain burden regression as secondary.