# Severity Class Results

- Main task: `severity class classification among active state-months`
- Best validation model: `xgboost`
- Test accuracy: `0.52027`
- Test balanced accuracy: `0.440879`
- Test macro F1: `0.467912`
- Test weighted F1: `0.517653`

## Interpretation

- This is a coarser but more stable severity target than exact case-count regression.
- If these class-based results are materially stronger than the regression results, the paper should emphasize severity classes as the main modeling task and retain burden regression as secondary.