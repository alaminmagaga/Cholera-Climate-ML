# Serialized models

This directory stores fitted `.joblib` artifacts for baseline, optimized, ensemble, severity, and transition experiments.

A serialized model is not a self-contained scientific result. It is usable only with the exact feature schema, preprocessing pipeline, software versions, cohort definition, and threshold policy used during training. Performance evidence belongs in `modeling/<experiment>/`, especially summary JSON/CSV and row-level predictions.

## Rules

- Do not overwrite an existing model when testing a challenger.
- Use descriptive names containing family, important configuration, cohort, and experiment type.
- Never load untrusted pickle/joblib files; deserialization can execute code.
- Validate required feature names and order before prediction.
- Store thresholds/calibration information with the experiment configuration, not only in memory.
- Operational approval cannot be inferred from a filename such as `best`, `primary`, or `champion`.

Transition challengers are grouped under `transition_challengers/`; their targets differ from primary outbreak classification.
