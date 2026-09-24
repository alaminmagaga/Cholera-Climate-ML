# Pipelines and evidence builders

This directory orchestrates repeatable analyses and converts model artifacts into research evidence.

| Program | Purpose |
|---|---|
| `run_primary_ml_pipeline.py` | Run EDA and baseline logistic/RF training on the default 2021–2025 forecast-ready cohort |
| `build_primary_research_evidence.py` | Assemble baseline research evidence |
| `build_advanced_model_evidence.py` | Assemble advanced-model evidence |
| `build_paper_research_evidence.py` | Generate paper tables, summaries, and figures from completed experiments |
| `build_paper_model_comparison_table.py` | Build the consolidated paper model-comparison table |
| `build_severity_cohort_audit.py` | Audit the active-only severity cohort |
| `build_emergence_persistence_transition_audit.py` | Build exact consecutive-month transition risk sets and summaries |

Evidence builders depend on upstream datasets and experiment files; they do not train every model automatically. Run training programs first. Generated paper evidence belongs under `docs/research_outputs/` and `visualizations/`.

Do not edit generated evidence tables by hand. Correct the source artifact or builder and regenerate.
