from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from rasterio.features import geometry_mask
from rasterio.transform import from_origin

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MONTHLY_TEMP = PROJECT_ROOT / "data" / "Raw data" / "era5" / "monthly_means" / "era5_monthly_nigeria_2m_temperature_2015_2025.nc"
DEFAULT_MONTHLY_DEWPOINT = PROJECT_ROOT / "data" / "Raw data" / "era5" / "monthly_means" / "era5_monthly_nigeria_2m_dewpoint_temperature_2015_2025.nc"
DEFAULT_MONTHLY_PRESSURE = PROJECT_ROOT / "data" / "Raw data" / "era5" / "monthly_means" / "era5_monthly_nigeria_surface_pressure_2015_2025.nc"
DEFAULT_DAILY_DIR = PROJECT_ROOT / "data" / "Raw data" / "era5" / "daily_max"
DEFAULT_BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "geoBoundaries-NGA-ADM1" / "geoBoundaries-NGA-ADM1.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_data" / "era5"


def load_geojson_features(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["features"]


def build_state_masks(features: list[dict], latitudes: np.ndarray, longitudes: np.ndarray) -> tuple[list[dict], np.ndarray]:
    dlat = abs(float(latitudes[1] - latitudes[0]))
    dlon = abs(float(longitudes[1] - longitudes[0]))
    transform = from_origin(float(longitudes.min() - dlon / 2), float(latitudes.max() + dlat / 2), dlon, dlat)
    lat_weights = np.cos(np.deg2rad(latitudes))[:, None]

    states: list[dict] = []
    weights: list[np.ndarray] = []
    for feature in features:
        mask = geometry_mask(
            [feature["geometry"]],
            out_shape=(len(latitudes), len(longitudes)),
            transform=transform,
            invert=True,
            all_touched=False,
        )
        state_weight = mask.astype(np.float64) * lat_weights
        if state_weight.sum() == 0:
            raise RuntimeError(f"No ERA5 grid cells selected for {feature['properties']['shapeName']}")
        states.append(
            {
                "state": feature["properties"]["shapeName"],
                "state_code": feature["properties"].get("shapeISO", ""),
                "state_id": feature["properties"]["shapeID"],
                "grid_cell_count": int(mask.sum()),
            }
        )
        weights.append(state_weight.reshape(-1))

    return states, np.vstack(weights)


def weighted_state_means(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    time_count = values.shape[0]
    flat_values = values.reshape(time_count, -1).astype(np.float64)
    valid = np.isfinite(flat_values)
    numerator = np.nan_to_num(flat_values, nan=0.0) @ weights.T
    denominator = valid.astype(np.float64) @ weights.T
    result = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    return result


def dewpoint_to_specific_humidity_g_per_kg(dewpoint_c: np.ndarray, pressure_pa: np.ndarray) -> np.ndarray:
    vapor_pressure_pa = 6.112 * np.exp((17.67 * dewpoint_c) / (dewpoint_c + 243.5)) * 100.0
    specific_humidity = 0.622 * vapor_pressure_pa / (pressure_pa - 0.378 * vapor_pressure_pa)
    return specific_humidity * 1000.0


def monthly_state_dataframe(times: np.ndarray, states: list[dict], values: np.ndarray, value_name: str) -> pd.DataFrame:
    period = pd.to_datetime(times)
    rows: list[dict] = []
    for state_index, state in enumerate(states):
        for time_index, timestamp in enumerate(period):
            rows.append(
                {
                    "state": state["state"],
                    "state_code": state["state_code"],
                    "state_id": state["state_id"],
                    "grid_cell_count": state["grid_cell_count"],
                    "year": int(timestamp.year),
                    "month": int(timestamp.month),
                    value_name: round(float(values[time_index, state_index]), 4),
                }
            )
    return pd.DataFrame(rows)


def aggregate_monthly_features(
    temp_path: Path,
    dewpoint_path: Path,
    pressure_path: Path,
    states: list[dict],
    weights: np.ndarray,
) -> pd.DataFrame:
    temp_ds = xr.open_dataset(temp_path)
    dewpoint_ds = xr.open_dataset(dewpoint_path)
    pressure_ds = xr.open_dataset(pressure_path)

    temp_c = temp_ds["t2m"].values - 273.15
    dewpoint_c = dewpoint_ds["d2m"].values - 273.15
    pressure_pa = pressure_ds["sp"].values
    humidity_g_per_kg = dewpoint_to_specific_humidity_g_per_kg(dewpoint_c, pressure_pa)

    temp_mean = weighted_state_means(temp_c, weights)
    humidity_proxy = weighted_state_means(humidity_g_per_kg, weights)

    temp_df = monthly_state_dataframe(temp_ds["valid_time"].values, states, temp_mean, "temp_mean")
    humidity_df = monthly_state_dataframe(temp_ds["valid_time"].values, states, humidity_proxy, "humidity_proxy")
    return temp_df.merge(humidity_df, on=["state", "state_code", "state_id", "grid_cell_count", "year", "month"], how="inner")


def daily_file_paths(directory: Path) -> list[Path]:
    return sorted(directory.glob("era5_dailymax_nigeria_2m_temperature_*.nc"))


def aggregate_daily_max_features(directory: Path, states: list[dict], weights: np.ndarray) -> pd.DataFrame:
    monthly_frames: list[pd.DataFrame] = []
    for path in daily_file_paths(directory):
        dataset = xr.open_dataset(path)
        temp_c = dataset["t2m"].values - 273.15
        daily_state_mean = weighted_state_means(temp_c, weights)
        times = pd.to_datetime(dataset["valid_time"].values)

        frame = pd.DataFrame(daily_state_mean, columns=[state["state"] for state in states])
        frame.insert(0, "valid_time", times)
        melted = frame.melt(id_vars="valid_time", var_name="state", value_name="daily_state_mean_max_temp")
        melted["year"] = melted["valid_time"].dt.year
        melted["month"] = melted["valid_time"].dt.month
        monthly = (
            melted.groupby(["state", "year", "month"], as_index=False)["daily_state_mean_max_temp"]
            .max()
            .rename(columns={"daily_state_mean_max_temp": "temp_max"})
        )
        monthly_frames.append(monthly)

    temp_max_df = pd.concat(monthly_frames, ignore_index=True)
    state_lookup = pd.DataFrame(states)
    return state_lookup.merge(temp_max_df, on="state", how="inner")


def write_metadata(path: Path, states: list[dict], temp_path: Path, dewpoint_path: Path, pressure_path: Path, daily_dir: Path) -> None:
    metadata = {
        "monthly_temperature_path": str(temp_path),
        "monthly_dewpoint_path": str(dewpoint_path),
        "monthly_pressure_path": str(pressure_path),
        "daily_max_directory": str(daily_dir),
        "state_count": len(states),
        "grid_cell_min": min(state["grid_cell_count"] for state in states),
        "grid_cell_max": max(state["grid_cell_count"] for state in states),
        "temp_mean_units": "C",
        "temp_max_units": "C",
        "humidity_proxy_units": "g/kg",
        "humidity_proxy_definition": "Specific humidity derived from monthly dewpoint temperature and surface pressure, then averaged to ADM1 with cosine-latitude weights",
        "temp_max_definition": "Monthly maximum of state-mean daily maximum 2m temperature",
        "spatial_aggregation": "Cosine-latitude weighted mean across ERA5 grid cells whose centers fall inside each ADM1 polygon",
    }
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate ERA5 temperature and humidity features to Nigeria state-month level.")
    parser.add_argument("--monthly-temp", type=Path, default=DEFAULT_MONTHLY_TEMP)
    parser.add_argument("--monthly-dewpoint", type=Path, default=DEFAULT_MONTHLY_DEWPOINT)
    parser.add_argument("--monthly-pressure", type=Path, default=DEFAULT_MONTHLY_PRESSURE)
    parser.add_argument("--daily-dir", type=Path, default=DEFAULT_DAILY_DIR)
    parser.add_argument("--boundaries", type=Path, default=DEFAULT_BOUNDARIES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    features = load_geojson_features(args.boundaries)

    template_ds = xr.open_dataset(args.monthly_temp)
    states, weights = build_state_masks(features, template_ds["latitude"].values, template_ds["longitude"].values)

    monthly_df = aggregate_monthly_features(args.monthly_temp, args.monthly_dewpoint, args.monthly_pressure, states, weights)
    temp_max_df = aggregate_daily_max_features(args.daily_dir, states, weights)

    merged = monthly_df.merge(temp_max_df, on=["state", "state_code", "state_id", "grid_cell_count", "year", "month"], how="inner")
    merged = merged[["state", "state_code", "state_id", "year", "month", "temp_mean", "temp_max", "humidity_proxy", "grid_cell_count"]]
    merged = merged.sort_values(["year", "month", "state"]).reset_index(drop=True)
    merged[["temp_mean", "temp_max", "humidity_proxy"]] = merged[["temp_mean", "temp_max", "humidity_proxy"]].round(4)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = args.output_dir / "era5_state_month_features.csv"
    metadata_json = args.output_dir / "era5_state_month_features_metadata.json"
    merged.to_csv(output_csv, index=False)
    write_metadata(metadata_json, states, args.monthly_temp, args.monthly_dewpoint, args.monthly_pressure, args.daily_dir)

    print(f"Wrote {len(merged)} state-month rows to {output_csv}")
    print(f"Wrote metadata to {metadata_json}")


if __name__ == "__main__":
    main()


