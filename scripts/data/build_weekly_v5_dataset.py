from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "final"
    / "cholera_weekly_early_warning_v5.csv"
)


def _previous_month(period: pd.Series, months_back: int) -> pd.Series:
    return period.dt.to_period("M") - months_back


def _attach_monthly_features(
    frame: pd.DataFrame,
    monthly: pd.DataFrame,
    value_columns: list[str],
    prefix: str,
) -> pd.DataFrame:
    result = frame
    source = monthly[["state", "year", "month", *value_columns]].copy()
    source["period"] = pd.to_datetime(
        {
            "year": source["year"].astype(int),
            "month": source["month"].astype(int),
            "day": 1,
        }
    ).dt.to_period("M")
    source = source.drop(columns=["year", "month"])

    for lag in (1, 2, 3):
        key = f"_{prefix}_period_lag{lag}"
        result[key] = _previous_month(result["origin_week_end"], lag)
        renamed = {
            column: f"{column}_lag{lag}_month" for column in value_columns
        }
        lagged = source.rename(columns={"period": key, **renamed})
        result = result.merge(lagged, on=["state", key], how="left")
        result = result.drop(columns=[key])
    return result


def _attach_population(frame: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    pop = population.rename(columns={"boundary_name": "state"}).copy()
    keep = [
        "state",
        "population_year",
        "population_total",
        "area_sq_km",
        "population_density",
    ]
    pop = pop[[column for column in keep if column in pop.columns]]
    pop["population_year"] = pop["population_year"].astype(int)
    pop = pop.sort_values(["state", "population_year"])

    lookup: dict[tuple[str, int], pd.Series] = {}
    for state, group in pop.groupby("state"):
        for year in frame.loc[frame.state.eq(state), "origin_year"].unique():
            eligible = group[group.population_year.le(int(year))]
            chosen = eligible.iloc[-1] if not eligible.empty else group.iloc[0]
            lookup[(state, int(year))] = chosen

    rows = []
    for item in frame[["state", "origin_year"]].itertuples(index=False):
        chosen = lookup.get((item.state, int(item.origin_year)))
        rows.append(
            {
                "population_year": chosen.get("population_year", np.nan)
                if chosen is not None
                else np.nan,
                "population_total": chosen.get("population_total", np.nan)
                if chosen is not None
                else np.nan,
                "area_sq_km": chosen.get("area_sq_km", np.nan)
                if chosen is not None
                else np.nan,
                "population_density": chosen.get("population_density", np.nan)
                if chosen is not None
                else np.nan,
            }
        )
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _attach_neighbor_pressure(
    frame: pd.DataFrame, weekly: pd.DataFrame, adjacency: pd.DataFrame
) -> pd.DataFrame:
    neighbor_status = weekly[["state", "week_start", "outbreak_binary", "cholera_cases_reported"]].rename(
        columns={
            "state": "neighbor",
            "week_start": "origin_week_start",
            "outbreak_binary": "neighbor_outbreak",
            "cholera_cases_reported": "neighbor_cases",
        }
    )
    expanded = frame[["state", "origin_week_start"]].drop_duplicates().merge(
        adjacency[["state", "neighbor"]].drop_duplicates(), on="state", how="left"
    )
    expanded = expanded.merge(
        neighbor_status, on=["neighbor", "origin_week_start"], how="left"
    )
    pressure = (
        expanded.groupby(["state", "origin_week_start"], as_index=False)
        .agg(
            neighbor_count=("neighbor", "count"),
            neighbor_observed_count=("neighbor_outbreak", "count"),
            neighbor_outbreak_count_current=("neighbor_outbreak", "sum"),
            neighbor_cases_sum_current=("neighbor_cases", "sum"),
        )
    )
    pressure["neighbor_outbreak_fraction_current"] = np.where(
        pressure["neighbor_observed_count"].gt(0),
        pressure["neighbor_outbreak_count_current"]
        / pressure["neighbor_observed_count"],
        np.nan,
    )
    return frame.merge(pressure, on=["state", "origin_week_start"], how="left")


def build_v5_dataset(
    *,
    weekly: pd.DataFrame,
    rainfall: pd.DataFrame,
    era5: pd.DataFrame,
    adjacency: pd.DataFrame,
    water: pd.DataFrame,
    wash: pd.DataFrame,
    poverty: pd.DataFrame,
    population: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    weekly = weekly.copy()
    for column in ("week_start", "week_end", "report_date"):
        weekly[column] = pd.to_datetime(weekly[column])
    weekly = weekly.sort_values(["week_start", "state"]).reset_index(drop=True)

    origin = weekly.rename(
        columns={
            "week_start": "origin_week_start",
            "week_end": "origin_week_end",
            "epi_year": "origin_epi_year",
            "epi_week": "origin_epi_week",
            "cholera_cases_reported": "current_cases",
            "outbreak_binary": "current_outbreak_binary",
            "unmentioned_state_assumed_zero": "current_week_assumed_zero",
            "source_recovered_from_web_summary": "current_source_recovered",
            "weekly_parse_type": "current_week_parse_type",
            "national_total_check_status": "current_total_check_status",
        }
    )
    origin["target_week_start"] = origin["origin_week_start"] + pd.Timedelta(days=7)

    target_columns = weekly[
        [
            "state",
            "week_start",
            "week_end",
            "epi_year",
            "epi_week",
            "cholera_cases_reported",
            "outbreak_binary",
            "unmentioned_state_assumed_zero",
            "weekly_parse_type",
            "national_total_check_status",
        ]
    ].rename(
        columns={
            "week_start": "target_week_start",
            "week_end": "target_week_end",
            "epi_year": "target_epi_year",
            "epi_week": "target_epi_week",
            "cholera_cases_reported": "target_cases",
            "outbreak_binary": "target_outbreak_binary",
            "unmentioned_state_assumed_zero": "target_week_assumed_zero",
            "weekly_parse_type": "target_week_parse_type",
            "national_total_check_status": "target_total_check_status",
        }
    )
    frame = origin.merge(target_columns, on=["state", "target_week_start"], how="inner")
    frame["origin_year"] = frame["origin_week_end"].dt.year
    frame["climate_reference_period"] = _previous_month(
        frame["origin_week_end"], 1
    ).astype(str)

    frame["emergence_target"] = (
        frame["current_outbreak_binary"].eq(0)
        & frame["target_outbreak_binary"].eq(1)
    ).astype(int)
    frame["persistence_target"] = (
        frame["current_outbreak_binary"].eq(1)
        & frame["target_outbreak_binary"].eq(1)
    ).astype(int)
    frame["emergence_cohort"] = frame["current_outbreak_binary"].eq(0).astype(int)
    frame["persistence_cohort"] = frame["current_outbreak_binary"].eq(1).astype(int)

    frame = _attach_neighbor_pressure(frame, weekly, adjacency)
    frame = _attach_monthly_features(
        frame,
        rainfall,
        ["rainfall_total", "rainfall_anomaly"],
        "rainfall",
    )
    frame = _attach_monthly_features(
        frame,
        era5,
        ["temp_mean", "temp_max", "humidity_proxy"],
        "era5",
    )

    for static, columns in (
        (water, ["surface_water_occurrence_mean", "seasonal_water_fraction", "maximum_water_extent_fraction"]),
        (wash, ["geopolitical_zone", "improved_water_access", "improved_sanitation_access"]),
        (poverty, ["poverty_rate", "poverty_gap", "poverty_severity"]),
    ):
        available = [column for column in columns if column in static.columns]
        frame = frame.merge(
            static[["state", *available]].drop_duplicates("state"),
            on="state",
            how="left",
        )
    frame = _attach_population(frame, population)

    frame["current_incidence_per_100k"] = np.where(
        frame["population_total"].gt(0),
        frame["current_cases"] / frame["population_total"] * 100_000,
        np.nan,
    )
    frame["target_incidence_per_100k"] = np.where(
        frame["population_total"].gt(0),
        frame["target_cases"] / frame["population_total"] * 100_000,
        np.nan,
    )

    predictor_candidates = [
        "origin_epi_week",
        "current_cases",
        "current_outbreak_binary",
        "current_incidence_per_100k",
        "current_week_assumed_zero",
        "parsed_state_count_in_report",
        "current_source_recovered",
        "neighbor_count",
        "neighbor_observed_count",
        "neighbor_outbreak_count_current",
        "neighbor_outbreak_fraction_current",
        "neighbor_cases_sum_current",
        "rainfall_total_lag1_month",
        "rainfall_anomaly_lag1_month",
        "rainfall_total_lag2_month",
        "rainfall_anomaly_lag2_month",
        "rainfall_total_lag3_month",
        "rainfall_anomaly_lag3_month",
        "temp_mean_lag1_month",
        "temp_max_lag1_month",
        "humidity_proxy_lag1_month",
        "temp_mean_lag2_month",
        "temp_max_lag2_month",
        "humidity_proxy_lag2_month",
        "temp_mean_lag3_month",
        "temp_max_lag3_month",
        "humidity_proxy_lag3_month",
        "surface_water_occurrence_mean",
        "seasonal_water_fraction",
        "maximum_water_extent_fraction",
        "improved_water_access",
        "improved_sanitation_access",
        "poverty_rate",
        "poverty_gap",
        "poverty_severity",
        "population_total",
        "area_sq_km",
        "population_density",
    ]
    recommended_predictors = [
        column for column in predictor_candidates if column in frame.columns
    ]

    pair_count = frame[["origin_week_start", "target_week_start"]].drop_duplicates().shape[0]
    qa = {
        "row_count": int(len(frame)),
        "state_count": int(frame["state"].nunique()),
        "exact_consecutive_week_pairs": int(pair_count),
        "origin_week_count": int(frame["origin_week_start"].nunique()),
        "target_week_count": int(frame["target_week_start"].nunique()),
        "emergence_positive_count": int(frame["emergence_target"].sum()),
        "persistence_positive_count": int(frame["persistence_target"].sum()),
        "year_pair_counts": {
            str(year): int(count)
            for year, count in frame[["origin_week_start", "target_week_start"]]
            .drop_duplicates()["origin_week_start"]
            .dt.year.value_counts().sort_index().items()
        },
        "recommended_predictor_columns": recommended_predictors,
        "outcome_columns": [
            "target_outbreak_binary",
            "target_cases",
            "target_incidence_per_100k",
            "emergence_target",
            "persistence_target",
        ],
        "leakage_controls": [
            "Targets are joined only when the next calendar week begins exactly seven days after the origin week.",
            "Monthly climate predictors use only months completed before the origin week ends.",
            "Spatial pressure uses neighboring states' origin-week outcomes, never target-week outcomes.",
            "Target cases and incidence are outcomes and must not be included as model predictors.",
        ],
    }
    return frame.sort_values(["target_week_start", "state"]).reset_index(drop=True), qa


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the leakage-safe weekly V5 early-warning dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    processed = PROJECT_ROOT / "data" / "processed_data"
    frame, qa = build_v5_dataset(
        weekly=pd.read_csv(processed / "ncdc_weekly" / "ncdc_cholera_state_week_surveillance.csv"),
        rainfall=pd.read_csv(processed / "chirps" / "chirps_state_month_features.csv"),
        era5=pd.read_csv(processed / "era5" / "era5_state_month_features.csv"),
        adjacency=pd.read_csv(processed / "final" / "nigeria_adm1_adjacency.csv"),
        water=pd.read_csv(processed / "jrc_gsw" / "jrc_surface_water_state_features.csv"),
        wash=pd.read_csv(processed / "jmp" / "nigeria_state_jmp_wash_features.csv"),
        poverty=pd.read_csv(processed / "poverty" / "nigeria_state_poverty_indicators.csv"),
        population=pd.read_csv(processed / "worldpop" / "worldpop_population_2025_adm1.csv"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    metadata_path = args.output.with_name(f"{args.output.stem}_qa.json")
    metadata_path.write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(f"Wrote {len(frame)} forecast rows to {args.output}")
    print(f"Wrote QA metadata to {metadata_path}")


if __name__ == "__main__":
    main()
