from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V5 = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "final"
    / "cholera_weekly_early_warning_v5.csv"
)
DEFAULT_V5_QA = DEFAULT_V5.with_name(f"{DEFAULT_V5.stem}_qa.json")
DEFAULT_WEEKLY = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "ncdc_weekly"
    / "ncdc_cholera_state_week_surveillance.csv"
)
DEFAULT_OUTPUT = DEFAULT_V5.with_name("cholera_weekly_early_warning_v6_existing.csv")


def _attach_exact_history(frame: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    history = weekly[
        ["state", "week_start", "cholera_cases_reported", "outbreak_binary"]
    ].copy()
    history["week_start"] = pd.to_datetime(history["week_start"])

    # Relative to the target, the origin week is lag 1. Therefore origin-7,
    # origin-14 and origin-21 days are target lags 2, 3 and 4.
    for target_lag, days_back in ((2, 7), (3, 14), (4, 21)):
        date_key = f"_lag{target_lag}_week_start"
        result[date_key] = result["origin_week_start"] - pd.Timedelta(days=days_back)
        lagged = history.rename(
            columns={
                "week_start": date_key,
                "cholera_cases_reported": f"case_lag{target_lag}_weeks",
                "outbreak_binary": f"outbreak_lag{target_lag}_weeks",
            }
        )
        result = result.merge(lagged, on=["state", date_key], how="left")
        result[f"case_lag{target_lag}_weeks_available"] = result[
            f"case_lag{target_lag}_weeks"
        ].notna().astype(int)
        result = result.drop(columns=[date_key])
    return result


def _history_summaries(frame: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    weekly = weekly.copy()
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    lookup = {
        state: group.set_index("week_start").sort_index()
        for state, group in weekly.groupby("state")
    }
    run_lengths: list[int] = []
    weeks_since: list[float] = []
    prior_gap: list[float] = []
    for row in result[["state", "origin_week_start"]].itertuples(index=False):
        group = lookup.get(row.state)
        if group is None:
            run_lengths.append(0)
            weeks_since.append(np.nan)
            prior_gap.append(np.nan)
            continue
        origin = pd.Timestamp(row.origin_week_start)
        run = 0
        cursor = origin
        while cursor in group.index and int(group.loc[cursor, "outbreak_binary"]) == 1:
            run += 1
            cursor -= pd.Timedelta(days=7)
        run_lengths.append(run)

        prior = group[group.index < origin]
        if prior.empty:
            prior_gap.append(np.nan)
            weeks_since.append(np.nan)
        else:
            prior_gap.append(float((origin - prior.index.max()).days / 7))
            prior_positive = prior[prior["outbreak_binary"].eq(1)]
            weeks_since.append(
                float((origin - prior_positive.index.max()).days / 7)
                if not prior_positive.empty
                else np.nan
            )
    result["current_outbreak_run_length_weeks"] = run_lengths
    result["weeks_since_last_observed_outbreak"] = weeks_since
    result["surveillance_gap_before_origin_weeks"] = prior_gap
    return result


def build_v6_existing_features(
    v5: pd.DataFrame,
    weekly: pd.DataFrame,
    v5_predictors: list[str],
) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = v5.copy()
    for column in ("origin_week_start", "origin_week_end", "target_week_start"):
        frame[column] = pd.to_datetime(frame[column])
    frame = _attach_exact_history(frame, weekly)
    frame = _history_summaries(frame, weekly)

    angle = 2 * np.pi * frame["origin_epi_week"].astype(float) / 52.0
    frame["epi_week_sin"] = np.sin(angle)
    frame["epi_week_cos"] = np.cos(angle)
    frame["rainfall_change_lag1_vs_lag2"] = (
        frame["rainfall_total_lag1_month"] - frame["rainfall_total_lag2_month"]
    )
    frame["temperature_change_lag1_vs_lag2"] = (
        frame["temp_mean_lag1_month"] - frame["temp_mean_lag2_month"]
    )
    frame["rainfall_anomaly_absolute_lag1"] = frame[
        "rainfall_anomaly_lag1_month"
    ].abs()
    frame["water_access_deficit"] = 100.0 - frame["improved_water_access"]
    frame["sanitation_access_deficit"] = 100.0 - frame[
        "improved_sanitation_access"
    ]
    frame["rainfall_x_water_deficit"] = (
        frame["rainfall_total_lag1_month"] * frame["water_access_deficit"]
    )
    frame["rainfall_x_sanitation_deficit"] = (
        frame["rainfall_total_lag1_month"] * frame["sanitation_access_deficit"]
    )
    frame["rainfall_x_surface_water"] = (
        frame["rainfall_total_lag1_month"]
        * frame["surface_water_occurrence_mean"]
    )
    frame["rainfall_x_poverty"] = (
        frame["rainfall_total_lag1_month"] * frame["poverty_rate"]
    )
    frame["case_change_current_vs_lag2"] = (
        frame["current_cases"] - frame["case_lag2_weeks"]
    )
    frame["outbreak_history_observed_4_weeks"] = (
        1
        + frame["case_lag2_weeks_available"]
        + frame["case_lag3_weeks_available"]
        + frame["case_lag4_weeks_available"]
    )
    lag_columns = [
        f"{kind}_lag{lag}_weeks"
        for lag in (2, 3, 4)
        for kind in ("case", "outbreak")
    ]
    new_predictors = [
        *lag_columns,
        "case_lag2_weeks_available",
        "case_lag3_weeks_available",
        "case_lag4_weeks_available",
        "current_outbreak_run_length_weeks",
        "weeks_since_last_observed_outbreak",
        "surveillance_gap_before_origin_weeks",
        "epi_week_sin",
        "epi_week_cos",
        "rainfall_change_lag1_vs_lag2",
        "temperature_change_lag1_vs_lag2",
        "rainfall_anomaly_absolute_lag1",
        "water_access_deficit",
        "sanitation_access_deficit",
        "rainfall_x_water_deficit",
        "rainfall_x_sanitation_deficit",
        "rainfall_x_surface_water",
        "rainfall_x_poverty",
        "case_change_current_vs_lag2",
        "outbreak_history_observed_4_weeks",
    ]
    predictor_manifest = list(dict.fromkeys([*v5_predictors, *new_predictors]))
    forbidden = {
        "target_outbreak_binary",
        "target_cases",
        "target_incidence_per_100k",
        "emergence_target",
        "persistence_target",
    }
    predictor_manifest = [
        column
        for column in predictor_manifest
        if column in frame.columns
        and not column.startswith("target_")
        and column not in forbidden
    ]
    qa = {
        "row_count": int(len(frame)),
        "state_count": int(frame["state"].nunique()),
        "exact_consecutive_week_pairs": int(
            frame[["origin_week_start", "target_week_start"]]
            .drop_duplicates()
            .shape[0]
        ),
        "base_dataset": "cholera_weekly_early_warning_v5.csv",
        "external_data_added": False,
        "recommended_predictor_columns": predictor_manifest,
        "new_predictor_columns": new_predictors,
        "leakage_controls": [
            "All added case lags use exact calendar-week joins; missing weeks remain missing and are never row-shifted.",
            "History summaries use only observations dated on or before the forecast-origin week.",
            "Climate change and interaction features are derived only from V5 lagged climate predictors.",
            "No target-week field is included in the predictor manifest.",
        ],
    }
    return frame.sort_values(["target_week_start", "state"]).reset_index(drop=True), qa


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build V6 exploratory features using only data already in the repository."
    )
    parser.add_argument("--v5", type=Path, default=DEFAULT_V5)
    parser.add_argument("--v5-qa", type=Path, default=DEFAULT_V5_QA)
    parser.add_argument("--weekly", type=Path, default=DEFAULT_WEEKLY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    v5 = pd.read_csv(args.v5)
    weekly = pd.read_csv(args.weekly)
    v5_qa = json.loads(args.v5_qa.read_text(encoding="utf-8"))
    frame, qa = build_v6_existing_features(
        v5, weekly, v5_qa["recommended_predictor_columns"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    qa_path = args.output.with_name(f"{args.output.stem}_qa.json")
    qa_path.write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(f"Wrote {len(frame)} rows to {args.output}")
    print(f"Wrote QA metadata to {qa_path}")


if __name__ == "__main__":
    main()
