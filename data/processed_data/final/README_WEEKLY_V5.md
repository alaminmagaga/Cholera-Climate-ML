# Weekly Early-Warning V5 Dataset

`cholera_weekly_early_warning_v5.csv` is the leakage-controlled modeling table
for predicting state-level cholera activity one exact calendar week ahead.

## Unit of analysis

Each row represents one state and one forecast origin week. The target week
starts exactly seven days after `origin_week_start`. Weeks separated by longer
gaps are never treated as consecutive observations.

## Outcomes

- `target_outbreak_binary`: any reported cholera cases in the next week.
- `target_cases`: reported cases in the next week.
- `emergence_target`: next-week activity when the current week is inactive.
- `persistence_target`: next-week activity when the current week is active.
- `target_incidence_per_100k`: next-week cases normalized by population.

Columns beginning with `target_`, plus `emergence_target` and
`persistence_target`, are outcomes or target-quality descriptors and must never
be supplied to a model as predictors. The authoritative predictor allow-list is
stored in `cholera_weekly_early_warning_v5_qa.json`.

## Predictor timing

- Cholera history and spatial pressure use the forecast-origin week.
- Neighbour pressure is calculated only from neighbouring states in that same
  origin week.
- Climate lag 1 is the most recently completed calendar month before the origin
  week ends. Lags 2 and 3 are the two preceding completed months.
- WASH, poverty and surface-water fields are static vulnerability indicators.
- Population uses the latest available state estimate no later than the origin
  year, falling back to the earliest estimate only when no earlier estimate is
  available.

## Coverage and limitations

The current build contains 1,776 rows from 48 exact week pairs across all 37
states. Consecutive pairs occur in 2018, 2021 and 2024 and are concentrated in
2021 and 2024. This limits temporal representativeness and prevents the table
from being interpreted as continuous national surveillance.

An unmentioned state can be an assumed zero rather than an explicitly reported
zero. The relevant current- and target-week flags are retained. Poverty is
missing for one administrative unit and must be imputed inside each training
fold rather than before temporal splitting.

## Rebuild

```powershell
.\.venv\Scripts\python.exe scripts\data\build_weekly_v5_dataset.py
```

Run the leakage and construction tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider tests\test_build_weekly_v5_dataset.py -q
```
