from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "data"))

from build_weekly_v6_existing import build_v6_existing_features  # noqa: E402


def _v5() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "state": ["Alpha"],
            "origin_week_start": pd.to_datetime(["2024-01-22"]),
            "origin_week_end": pd.to_datetime(["2024-01-28"]),
            "target_week_start": pd.to_datetime(["2024-01-29"]),
            "origin_epi_week": [4],
            "current_cases": [4],
            "current_outbreak_binary": [1],
            "rainfall_total_lag1_month": [100.0],
            "rainfall_total_lag2_month": [80.0],
            "rainfall_anomaly_lag1_month": [20.0],
            "temp_mean_lag1_month": [30.0],
            "temp_mean_lag2_month": [28.0],
            "improved_water_access": [60.0],
            "improved_sanitation_access": [50.0],
            "poverty_rate": [40.0],
            "surface_water_occurrence_mean": [0.2],
            "target_outbreak_binary": [1],
            "emergence_target": [0],
            "persistence_target": [1],
        }
    )


def _weekly() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "state": ["Alpha", "Alpha", "Alpha"],
            "week_start": pd.to_datetime(
                ["2024-01-01", "2024-01-08", "2024-01-22"]
            ),
            "cholera_cases_reported": [2, 3, 4],
            "outbreak_binary": [1, 1, 1],
        }
    )


def test_exact_week_lags_do_not_row_shift_across_surveillance_gap() -> None:
    result, _ = build_v6_existing_features(_v5(), _weekly(), ["current_cases"])
    row = result.iloc[0]

    assert row["case_lag2_weeks_available"] == 0
    assert np.isnan(row["case_lag2_weeks"])
    assert row["case_lag3_weeks_available"] == 1
    assert row["case_lag3_weeks"] == 3
    assert row["case_lag4_weeks"] == 2


def test_adds_seasonal_change_and_vulnerability_interaction_features() -> None:
    result, qa = build_v6_existing_features(_v5(), _weekly(), ["current_cases"])
    row = result.iloc[0]

    assert np.isclose(row["rainfall_change_lag1_vs_lag2"], 20.0)
    assert np.isclose(row["temperature_change_lag1_vs_lag2"], 2.0)
    assert np.isclose(row["water_access_deficit"], 40.0)
    assert np.isclose(row["rainfall_x_water_deficit"], 4000.0)
    assert -1 <= row["epi_week_sin"] <= 1
    assert -1 <= row["epi_week_cos"] <= 1
    assert "rainfall_x_water_deficit" in qa["recommended_predictor_columns"]


def test_predictor_manifest_never_includes_targets() -> None:
    _, qa = build_v6_existing_features(_v5(), _weekly(), ["current_cases"])
    predictors = qa["recommended_predictor_columns"]

    assert not any(column.startswith("target_") for column in predictors)
    assert "emergence_target" not in predictors
    assert "persistence_target" not in predictors
