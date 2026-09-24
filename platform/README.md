# Nigeria Cholera Early-Warning Platform

This directory contains the integrated research platform: a FastAPI/SQLite service and a responsive HTML/CSS/JavaScript interface. It loads one canonical forecast run and persists alert reviews, preparedness authorization, report status, and audit events.

## Quick start

From the repository root:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir platform/backend --host 127.0.0.1 --port 8018 --reload
```

Open `http://127.0.0.1:8018/`. API documentation is at `http://127.0.0.1:8018/docs`. Port 8018 avoids conflicts with standalone static servers commonly run on port 8000.

Model evaluation and policy evidence are available at `http://127.0.0.1:8018/model-monitoring.html`. Rebuild the evidence package with:

```powershell
.venv\Scripts\python.exe modeling\analyze_early_warning_policy.py
```

The page distinguishes overall two-track surveillance recall from the harder and more important new-emergence recall. It must remain labelled research-only.

Dedicated transition challengers can be retrained with:

```powershell
$env:LOKY_MAX_CPU_COUNT='4'
.venv\Scripts\python.exe -m modeling.train_transition_challengers
```

The generated emergence and persistence artifacts remain challengers until locked and prospective results satisfy an approved public-health acceptance policy.

## Current evidence boundary

The installed run is a retrospective March 2025 one-month-ahead forecast for Nigeria's 36 states and FCT, based on February 2025 predictors and stored CatBoost out-of-sample predictions. Every forecast response carries the run ID, versions, issue date, data cutoff, target month, and `research_mode` flag. It must not be presented as a current NCDC alert.

## Data and model flow

1. `seed.py` validates the versioned prediction and temporal-feature files.
2. Exactly 37 canonical state forecasts are stored in SQLite.
3. Versioned risk bands generate reviewable alerts and linked preparedness actions.
4. FastAPI provides dashboard, map, state, workflow, report, readiness, and monitoring contracts.
5. The browser consumes these API records and submits workflow changes to the service.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest platform/backend/tests -q
```

## Monthly forecast pipeline

First validate and score a 37-state temporal-feature dataset without changing the database:

```powershell
.venv\Scripts\python.exe platform/backend/run_pipeline.py `
  --input data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_temporal_features.csv `
  --source-period 2025-02 --target-month 2025-03 `
  --run-id validation-only-2025-03 `
  --output platform/backend/artifacts/forecast-2025-03.csv `
  --manifest platform/backend/artifacts/forecast-2025-03.json
```

The command verifies file/model checksums, the 37-state contract, unique state rows, required model features, and reproducible probabilities. Review the CSV and JSON manifest, then rerun with a new immutable run ID and `--publish` to persist the run and generate its linked alerts, actions, report, and audit record.

Before operational deployment, ingest fresh prospective data, validate calibration and alert burden in shadow mode, add authentication and role authorization, migrate SQLite to PostgreSQL, vendor browser dependencies and the Nigeria boundary file, configure backups, and obtain public-health governance approval.
