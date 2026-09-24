# Exploratory analysis

`run_primary_eda.py` creates descriptive tables and figures from a selected modeling cohort. Existing experiment folders, such as `primary_2021_2025/`, contain CSV, JSON, and PNG outputs.

EDA covers case burden, outbreak rates by time and state, and feature-target associations. These are descriptive associations and must not be interpreted as causal effects. When EDA informs feature selection, that selection must be confined to development data or declared exploratory; locked test outcomes must not guide model design.

Run from repository root and specify input/output paths when departing from defaults. Never mix EDA generated from different cohorts without labeling the period and row count.
