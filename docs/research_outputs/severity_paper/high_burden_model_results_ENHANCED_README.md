# Enhanced High-Burden Severity Results

- Main task: `enhanced high-burden severity detection among active state-months`
- High-burden threshold: `100` cases
- Positive class weight in training: `2.740741`
- Best validation model: `catboost_deeper`
- Selected threshold: `0.220061`
- Test balanced accuracy: `0.655875`
- Test precision: `0.5`
- Test recall: `0.333333`
- Test F1: `0.4`
- Test average precision: `0.310713`
- Test ROC-AUC: `0.649081`

## Notes

- This run adds engineered lag/climate/context features, stronger class-imbalance handling, tuned tree models, and a validation-weighted model blend.
- Use these results, not plain accuracy alone, to judge severity detection performance.