# Scripts

This directory contains acquisition, data-preparation, notebook-management, and manuscript-maintenance utilities. Run scripts from the repository root and inspect `--help` before execution.

## Subdirectories

| Directory | Role |
|---|---|
| `download/` | Acquire NCDC reports, CHIRPS rainfall, and ERA5 climate data |
| `data/` | Extract outcomes, aggregate rasters, prepare vulnerability variables, merge cohorts |
| `notebooks/` | Generate and execute the ordered notebook suite |
| `documents/` | Revise manuscript text and embed figures |

## Data-preparation sequence

1. `extract_ncdc_state_month_outcomes.py`
2. `aggregate_chirps_state_month.py`
3. `aggregate_era5_state_month.py`
4. `extract_jmp_state_features.py`
5. `extract_nigeria_state_poverty.py`
6. `aggregate_worldpop_population.py`
7. `summarize_jrc_surface_water.py`
8. `build_final_modeling_dataset.py`
9. `prepare_primary_modeling_dataset.py`
10. `export_reliable_modeling_subset.py` when required
11. `make_forecast_ready.py`

`build_extended_cholera_target.py` and `assess_charnley_nigeria_cholera.py` are specialized/sensitivity utilities and should not silently replace the primary target.

## Safety and reproducibility

- Acquisition scripts may require network access, credentials, or substantial disk space.
- Do not rerun downloads merely to reproduce modeling if verified sources are already present.
- Do not edit generated CSVs manually; fix the generating program and rebuild.
- Manuscript utilities change documents and should be run only on a versioned copy.
- Record command-line arguments, source versions, environment, and execution date.
