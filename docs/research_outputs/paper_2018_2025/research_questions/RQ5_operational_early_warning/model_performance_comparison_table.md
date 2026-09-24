# Model Performance Comparison Table

Table prepared from the final `2018-2025` ensemble evaluation on the held-out time-based test set.

## Summary

- Mean accuracy across models: `0.389`
- Mean balanced accuracy across models: `0.512`
- Mean recall across models: `0.991`
- Mean precision across models: `0.377`
- Mean F1 across models: `0.547`
- Mean ROC-AUC across models: `0.659`
- Mean average precision across models: `0.562`
- Best F1: `0.556` from `CatBoost (cat_depth8_lr0_03)`
- Best ROC-AUC: `0.677` from `Random Forest (rf_depth12_leaf1)`
- Best average precision: `0.611` from `Logistic Regression (logit_c0_6_l1_0_2)`

## Table

| Rank | Model | Variant | Undersampling | Accuracy | Balanced Accuracy | Recall | Precision | F1 | ROC-AUC | Average Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CatBoost | cat_depth8_lr0_03 | No | 0.412 | 0.530 | 0.991 | 0.387 | 0.556 | 0.668 | 0.546 |
| 2 | XGBoost | xgb_depth4_lr0_05 | No | 0.395 | 0.519 | 1.000 | 0.381 | 0.551 | 0.654 | 0.541 |
| 3 | LightGBM | lgbm_depth6_lr0_05_us | Yes | 0.392 | 0.514 | 0.991 | 0.378 | 0.548 | 0.646 | 0.526 |
| 4 | Stacked Ensemble | logistic_meta_stack | No | 0.375 | 0.503 | 1.000 | 0.373 | 0.543 | 0.658 | 0.584 |
| 5 | Weighted Blend | weighted_probability_blend | No | 0.375 | 0.503 | 1.000 | 0.373 | 0.543 | 0.653 | 0.556 |
| 6 | Logistic Regression | logit_c0_6_l1_0_2 | No | 0.402 | 0.515 | 0.955 | 0.379 | 0.543 | 0.655 | 0.611 |
| 7 | Random Forest | rf_depth12_leaf1 | No | 0.372 | 0.500 | 1.000 | 0.372 | 0.542 | 0.677 | 0.567 |
