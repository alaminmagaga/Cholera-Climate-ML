from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "data"))

from build_weekly_v5_dataset import build_v5_dataset  # noqa: E402


def _weekly() -> pd.DataFrame:
    rows = []
    values = {
        ("Alpha", "2024-07-01"): (0, 0),
        ("Beta", "2024-07-01"): (3, 1),
        ("Alpha", "2024-07-08"): (5, 1),
        ("Beta", "2024-07-08"): (2, 1),
        # A non-consecutive week must not be paired with July 8.
        ("Alpha", "2024-07-22"): (0, 0),
        ("Beta", "2024-07-22"): (0, 0),
    }
    for (state, start), (cases, outbreak) in values.items():
        start_ts = pd.Timestamp(start)
        rows.append(
            {
                "state": state,
                "state_code": f"NG-{state[0]}",
                "state_id": state.lower(),
                "epi_year": start_ts.isocalendar().year,
                "epi_week": start_ts.isocalendar().week,
                "week_start": start_ts,
                "week_end": start_ts + pd.Timedelta(days=6),
                "report_date": start_ts + pd.Timedelta(days=7),
                "cholera_cases_reported": cases,
                "outbreak_binary": outbreak,
                "unmentioned_state_assumed_zero": int(cases == 0),
                "parsed_state_count_in_report": 1,
                "source_recovered_from_web_summary": 0,
                "weekly_parse_type": "state_counts",
                "national_total_check_status": "exact_match",
            }
        )
    return pd.DataFrame(rows)


def _climate() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows_rain = []
    rows_era = []
    for state in ["Alpha", "Beta"]:
        for month, rain in [(5, 50.0), (6, 60.0), (7, 9999.0)]:
            rows_rain.append(
                {
                    "state": state,
                    "year": 2024,
                    "month": month,
                    "rainfall_total": rain,
                    "rainfall_anomaly": rain - 55.0,
                }
            )
            rows_era.append(
                {
                    "state": state,
                    "year": 2024,
                    "month": month,
                    "temp_mean": 25.0 + month,
                    "temp_max": 30.0 + month,
                    "humidity_proxy": 10.0 + month,
                }
            )
    return pd.DataFrame(rows_rain), pd.DataFrame(rows_era)


def _static_tables() -> dict[str, pd.DataFrame]:
    states = ["Alpha", "Beta"]
    return {
        "water": pd.DataFrame(
            {"state": states, "surface_water_occurrence_mean": [0.1, 0.2]}
        ),
        "wash": pd.DataFrame(
            {
                "state": states,
                "improved_water_access": [70.0, 60.0],
                "improved_sanitation_access": [50.0, 40.0],
            }
        ),
        "poverty": pd.DataFrame(
            {"state": states, "poverty_rate": [20.0, 30.0]}
        ),
        "population": pd.DataFrame(
            {
                "boundary_name": states,
                "population_year": [2024, 2024],
                "population_total": [1_000_000, 2_000_000],
                "population_density": [100.0, 200.0],
            }
        ),
    }


def test_builds_only_exact_next_week_forecasts_without_future_climate() -> None:
    rainfall, era5 = _climate()
    result, qa = build_v5_dataset(
        weekly=_weekly(),
        rainfall=rainfall,
        era5=era5,
        adjacency=pd.DataFrame(
            {"state": ["Alpha", "Beta"], "neighbor": ["Beta", "Alpha"]}
        ),
        **_static_tables(),
    )

    assert len(result) == 2
    assert set(result["target_week_start"]) == {pd.Timestamp("2024-07-08")}
    assert set(result["climate_reference_period"]) == {"2024-06"}
    assert set(result["rainfall_total_lag1_month"]) == {60.0}
    assert 9999.0 not in set(result["rainfall_total_lag1_month"])
    assert qa["exact_consecutive_week_pairs"] == 1


def test_creates_transition_targets_and_current_week_spatial_pressure() -> None:
    rainfall, era5 = _climate()
    result, _ = build_v5_dataset(
        weekly=_weekly(),
        rainfall=rainfall,
        era5=era5,
        adjacency=pd.DataFrame(
            {"state": ["Alpha", "Beta"], "neighbor": ["Beta", "Alpha"]}
        ),
        **_static_tables(),
    )
    alpha = result.loc[result.state.eq("Alpha")].iloc[0]
    beta = result.loc[result.state.eq("Beta")].iloc[0]

    assert alpha["emergence_target"] == 1
    assert alpha["persistence_target"] == 0
    assert alpha["neighbor_outbreak_fraction_current"] == 1.0
    assert beta["emergence_target"] == 0
    assert beta["persistence_target"] == 1
    assert beta["neighbor_outbreak_fraction_current"] == 0.0


def test_uses_population_from_origin_year_and_preserves_quality_flags() -> None:
    rainfall, era5 = _climate()
    result, _ = build_v5_dataset(
        weekly=_weekly(),
        rainfall=rainfall,
        era5=era5,
        adjacency=pd.DataFrame(
            {"state": ["Alpha", "Beta"], "neighbor": ["Beta", "Alpha"]}
        ),
        **_static_tables(),
    )
    alpha = result.loc[result.state.eq("Alpha")].iloc[0]

    assert alpha["population_total"] == 1_000_000
    assert alpha["current_week_assumed_zero"] == 1
    assert alpha["target_week_assumed_zero"] == 0
    assert alpha["target_outbreak_binary"] == 1


def test_qa_manifest_excludes_all_target_week_information_from_predictors() -> None:
    rainfall, era5 = _climate()
    _, qa = build_v5_dataset(
        weekly=_weekly(),
        rainfall=rainfall,
        era5=era5,
        adjacency=pd.DataFrame(
            {"state": ["Alpha", "Beta"], "neighbor": ["Beta", "Alpha"]}
        ),
        **_static_tables(),
    )

    predictors = qa["recommended_predictor_columns"]
    assert "current_cases" in predictors
    assert "rainfall_total_lag1_month" in predictors
    assert not any(column.startswith("target_") for column in predictors)
    assert "emergence_target" not in predictors
    assert "persistence_target" not in predictors
