# Data directory

This directory contains source files, geographic boundaries, processed source-specific tables, and integrated analysis datasets. The layers are intentionally separated so the provenance of every modeling variable can be audited.

## Directory layout

| Directory | Contents | May be regenerated? |
|---|---|---|
| `ncdc/cholera_sitreps/` | Downloaded NCDC situation-report PDFs, manifest, failures | Yes, but source availability may change |
| `climate/chirps/` | CHIRPS monthly rainfall archives | Yes; large download |
| `Raw data/` | ERA5, JMP, JRC, poverty, and WorldPop source files | Yes when licensing/services permit |
| `boundaries/` | Nigeria ADM1 and ADM2 geographic files | Yes; preserve version metadata |
| `processed_data/<source>/` | Source-specific cleaned/aggregated tables and metadata | Yes from raw inputs |
| `processed_data/final/` | Integrated cohorts and QA summaries | Yes from processed inputs |

## Authority hierarchy

1. Raw files are evidence of acquired source material and must not be manually edited.
2. Source-specific processed tables are generated derivatives.
3. Final panels are analysis inputs, not raw data.
4. QA JSON files describe checks; they do not replace manual epidemiological review.

## Principal final datasets

- `cholera_modeling_dataset_primary_2018_2025_forecast_ready.csv`: broad main cohort.
- `cholera_modeling_dataset_primary_2021_2025_forecast_ready.csv`: restricted cohort used by the default baseline pipeline.
- `cholera_modeling_dataset_reliable_2021_2025.csv`: reliability sensitivity subset.
- `cholera_severity_active_2018_2025.csv`: active-only severity cohort.

The similarly named base and temporal-feature files are upstream variants. Record the exact filename and checksum in any external experiment.

## Processing order

1. Download/acquire sources with `scripts/download/`.
2. Extract and aggregate each source with `scripts/data/`.
3. Check metadata, units, CRS, missingness, state names, and date coverage.
4. Build the integrated panel.
5. Create temporal features within state and in chronological order.
6. Produce forecast-ready cohorts and QA JSON.

## Data handling rules

- Never overwrite raw files with cleaned versions.
- Never treat missing surveillance as a confirmed zero without documented justification.
- Preserve original filenames and source metadata.
- Do not commit credentials, access tokens, or personally identifiable information.
- Do not redistribute source data until its license permits it.
- Static WASH, poverty, surface-water, and selected population layers must not be described as monthly measurements.
- Fit statistical imputers on training folds only; deterministic source cleaning may occur before splitting if it does not use outcome information.

## Minimum QA

Verify unique state-month keys, 37 canonical geographic units, valid periods, sensible numeric ranges, source coverage, missingness, and temporal availability. Review the `_qa.json` files and `docs/qa_checklist.md` before modeling.
