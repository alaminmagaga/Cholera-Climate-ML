# Platform Backend

FastAPI backend for the Nigeria Cholera Early-Warning Platform.

The initial database is seeded from the stored CatBoost out-of-sample predictions for predictor month February 2025, producing a retrospective March 2025 one-month-ahead forecast for all 37 administrative units. It is explicitly marked research mode and is not a current public-health alert.

## Run

From the repository root:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir platform/backend --host 127.0.0.1 --port 8018 --reload
```

Open `http://127.0.0.1:8018/` and API documentation at `http://127.0.0.1:8018/docs`.

## Test

```powershell
.venv\Scripts\python.exe -m pytest platform/backend/tests -q
```

## Validate and score a monthly dataset

From the repository root, use `platform/backend/run_pipeline.py`. The default behavior is a dry run: it validates all 37 administrative units, checks required model features, writes a forecast CSV and provenance manifest, and does not mutate the database. Add `--publish` only after reviewing both artifacts. See `platform/README.md` for the complete command.

Delete `platform/backend/cholera_platform.db` only when intentionally rebuilding the local demonstration database.
