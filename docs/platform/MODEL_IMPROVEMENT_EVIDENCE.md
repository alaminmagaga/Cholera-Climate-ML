# Evidence-Based Model Improvement Strategy

## Decision

The current model must remain research-only. A universal `0.50` threshold misses most events in the locked retrospective month, but lowering the threshold far enough to recover high recall alerts most of Nigeria. That is not a useful operational solution.

The defensible candidate is a two-track workflow:

1. **Persistence surveillance:** states already reporting activity remain under active surveillance and response review. This is epidemiological surveillance, not a novel machine-learning warning.
2. **Emergence ranking:** among currently inactive states, rank risk and review a fixed monthly watch budget. This controls workload and separates new-emergence detection from persistence.

The candidate policy is not operationally adequate yet. On development months, the selected top-10 emergence policy detected 47.8% of emergence events with 32.8% precision. On the untouched February 2025 predictor month, it detected 33.3% with 10.0% precision. These results demonstrate temporal instability and justify prospective shadow validation.

## Why this structure

WHO's climate-informed early-warning criteria describe a system that combines environmental monitoring, forecasting, active surveillance, alerts, and an early-response mechanism—not a model acting alone. WHO cholera guidance also warns that overly non-specific detection can overwhelm surveillance capacity. The platform therefore treats model output as triage for human verification rather than an automatic outbreak declaration.

## Highest-value improvements

1. Create separate emergence and persistence targets using exact consecutive state-month pairs.
2. Add spatial spillover features: active adjacent states, distance-weighted neighbouring cases, cross-border activity, displacement, flood exposure, and mobility proxies.
3. Correct reporting-delay and missingness processes. A model cannot recover events absent or delayed in the target data.
4. Use rolling-origin validation with all feature construction, resampling, calibration, threshold selection, and model selection confined to past folds.
5. Compare calibrated logistic regression, CatBoost, LightGBM/XGBoost, count or hurdle models, and a simple persistence/seasonal baseline.
6. Report precision-recall AUC, Brier score, calibration, lead time, recall at a fixed alert budget, false negatives, and subgroup stability—not accuracy alone.
7. Use a recent rolling training window as a challenger because disease and reporting dynamics change over time.
8. Add uncertainty and abstention: low-quality or shifted inputs should produce “insufficient evidence,” not confident low risk.

## Synthetic data policy

Synthetic data is not recommended as the primary fix. Reviews of infectious-disease and healthcare synthetic data identify potential value for scarcity and simulation but also difficulty preserving multivariable dependencies and biological plausibility. For this state-month panel, naive SMOTE or GAN generation can create impossible climate–WASH–surveillance combinations and leak temporal structure.

Synthetic or simulated data may be tested only when:

- generation occurs inside each training fold;
- calibration and test months remain entirely real and untouched;
- generated records obey epidemiological and temporal constraints;
- the method beats class weighting and simple resampling on locked real months;
- calibration, alert burden, and state/zone performance do not degrade.

A more defensible synthetic-data use is mechanistic simulation for stress testing and sensitivity analysis, not substitution for observed validation outcomes.

## Sources

- [WHO quality criteria for climate-informed infectious-disease early-warning systems](https://www.who.int/publications/i/item/9789240036147)
- [WHO expert meeting on climate and weather information for predicting cholera](https://www.who.int/publications/m/item/expert-meeting-on-using-climate-and-weather-information-for-predicting-and-preparing-for-cholera-and-vector-borne-diseases--25-26-june-2019)
- [WHO Cholera Outbreak Toolbox and surveillance definitions](https://www.who.int/emergencies/outbreak-toolkit/disease-outbreak-toolboxes/cholera-outbreak-toolbox)
- [Prospective real-time outbreak early warning with strict temporal validation](https://www.nature.com/articles/s41467-026-72655-7)
- [Scikit-learn cost-sensitive decision-threshold guidance](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html)
- [Synthetic data in infectious-disease research](https://pmc.ncbi.nlm.nih.gov/articles/PMC11492709/)
- [Review of AI–mechanistic infectious-disease modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC11724045/)

## Reproducibility

Run:

```powershell
.venv\Scripts\python.exe modeling\analyze_early_warning_policy.py
```

Outputs are written to `modeling/early_warning_policy_study/`.
