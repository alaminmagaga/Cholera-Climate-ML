# Notebook Suite

This folder contains a notebook-first version of the research workflow.

## Recommended Run Order

1. `00_project_setup.ipynb`
2. `01_data_collection_and_inventory.ipynb`
3. `02_outcome_data_construction.ipynb`
4. `03_predictor_preprocessing.ipynb`
5. `04_panel_construction.ipynb`
6. `05_eda_and_descriptive_results.ipynb`
7. `06_feature_engineering.ipynb`
8. `07_model_training_and_tuning.ipynb`
9. `08_model_evaluation_and_alerts.ipynb`
10. `09_paper_outputs.ipynb`

## Design Choice

The notebooks are a notebook-first interface over the existing research pipeline. They are intentionally split by stage so the work stays reproducible and easier to debug than a single giant notebook.
