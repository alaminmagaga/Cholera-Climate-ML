# Transition Challenger Retraining

This experiment trains separate one-month-ahead models for:

- **Emergence:** currently inactive state-months that become active next month.
- **Persistence:** currently active state-months that remain active next month.

Run from the repository root:

```powershell
$env:LOKY_MAX_CPU_COUNT='4'
.venv\Scripts\python.exe -m modeling.train_transition_challengers
```

## Temporal design

- Expanding historical folds generate out-of-fold probabilities for sigmoid calibration and threshold selection.
- February–August 2024 are development months.
- February 2025 is untouched until the final audit.
- Resampling is not applied outside training. Class imbalance is addressed with estimator weights.
- Thresholds optimize F2; emergence signals are constrained to approximately ten per month in threshold development.

## Result

The development-selected emergence model was a balanced random forest at threshold `0.17`. Development recall was `56.5%`, but locked-audit recall was only `33.3%` with `12.5%` precision. This is insufficient for promotion.

The development-selected persistence model was balanced CatBoost at threshold `0.28`. Locked-audit recall was `84.6%`, but monitoring every currently active state achieved `100%` recall and slightly higher precision. The model must not be used to remove active states from surveillance.

Artifacts are retained as research challengers under `Models/transition_challengers/`. They are serializable and loadable, but the application does not use them for public or operational alerts.

The correct next improvement is data enrichment—especially adjacency, mobility/displacement, flood exposure, laboratory confirmation, and reporting-delay features—followed by prospective evaluation.
