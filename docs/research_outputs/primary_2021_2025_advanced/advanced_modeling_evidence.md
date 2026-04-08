# Advanced Modeling Evidence

## Result

The advanced modeling round achieved the target if the target metric is recall.

- Best model: `random_forest_balanced`
- Test recall: `1.000`
- Test precision: `0.372`
- Test F1: `0.542`
- Test ROC-AUC: `0.674`

## Important Interpretation

The `0.80+` target was reached by optimizing recall, not by achieving `0.80` on every metric.
Some models reached perfect recall by labeling nearly every test row as an outbreak, which is useful for sensitivity but weak for operational specificity.

A more balanced advanced option is `extra_trees_balanced`, which achieved:
- recall `0.909`
- precision `0.382`
- F1 `0.538`
- ROC-AUC `0.669`

A more interpretable advanced option is `logistic_regression_elasticnet`, which achieved:
- recall `0.864`
- precision `0.386`
- F1 `0.534`
- ROC-AUC `0.632`

## Recommendation

If the policy goal is to miss as few outbreaks as possible, use the top-recall model with clear documentation of its false-alarm burden.
If the policy goal is a more defensible research model with better balance, `extra_trees_balanced` is the stronger choice from this round.
