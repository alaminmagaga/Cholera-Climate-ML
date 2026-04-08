from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import rasterio
from rasterio.mask import mask

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "climate" / "chirps"
DEFAULT_BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "geoBoundaries-NGA-ADM1" / "geoBoundaries-NGA-ADM1.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_data" / "chirps"
CHIRPS_FILE_PATTERN = re.compile(r"chirps-v2\.0\.(?P<year>\d{4})\.(?P<month>\d{2})\.tif(?:\.gz)?$")


def load_geojson_features(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["features"]


def chirps_open_path(path: Path) -> str:
    if "".join(path.suffixes[-2:]).lower() == ".tif.gz":
        return f"/vsigzip/{path.resolve()}"
    return str(path.resolve())


def parse_period(path: Path) -> tuple[int, int]:
    match = CHIRPS_FILE_PATTERN.match(path.name)
    if not match:
        raise ValueError(f"Unexpected CHIRPS filename: {path.name}")
    return int(match.group("year")), int(match.group("month"))


def list_chirps_files(input_dir: Path) -> list[Path]:
    files = [path for path in input_dir.iterdir() if path.is_file() and CHIRPS_FILE_PATTERN.match(path.name)]
    return sorted(files, key=parse_period)


def state_features(features: list[dict]) -> list[dict]:
    return [
        {
            "state": feature["properties"]["shapeName"],
            "state_code": feature["properties"].get("shapeISO", ""),
            "state_id": feature["properties"]["shapeID"],
            "geometry": feature["geometry"],
        }
        for feature in features
    ]


def rainfall_mean_for_geometry(dataset: rasterio.io.DatasetReader, geometry: dict) -> tuple[float | None, int]:
    clipped, _ = mask(dataset, [geometry], crop=True, filled=False)
    values = clipped[0].compressed()
    if values.size == 0:
        return None, 0

    valid_values = values[values >= 0]
    if valid_values.size == 0:
        return None, 0

    return round(float(valid_values.mean()), 4), int(valid_values.size)


def aggregate_month(dataset_path: Path, states: list[dict]) -> list[dict]:
    year, month = parse_period(dataset_path)
    rows: list[dict] = []
    with rasterio.open(chirps_open_path(dataset_path)) as dataset:
        for state in states:
            rainfall_total, valid_pixel_count = rainfall_mean_for_geometry(dataset, state["geometry"])
            rows.append(
                {
                    "state": state["state"],
                    "state_code": state["state_code"],
                    "state_id": state["state_id"],
                    "year": year,
                    "month": month,
                    "rainfall_total": rainfall_total,
                    "valid_pixel_count": valid_pixel_count,
                    "source_file": dataset_path.name,
                }
            )
    return rows


def add_time_features(rows: list[dict]) -> list[dict]:
    monthly_groups: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        rainfall_total = row["rainfall_total"]
        if rainfall_total is not None:
            monthly_groups[(row["state"], row["month"])].append(rainfall_total)

    climatology = {
        key: sum(values) / len(values)
        for key, values in monthly_groups.items()
        if values
    }

    lag_by_state: dict[str, float | None] = {}
    enriched_rows: list[dict] = []
    for row in sorted(rows, key=lambda item: (item["state"], item["year"], item["month"])):
        rainfall_total = row["rainfall_total"]
        lag1 = lag_by_state.get(row["state"])
        anomaly = None
        climatology_value = climatology.get((row["state"], row["month"]))
        if rainfall_total is not None and climatology_value is not None:
            anomaly = round(rainfall_total - climatology_value, 4)

        enriched_rows.append(
            {
                **row,
                "rainfall_anomaly": anomaly,
                "rainfall_lag1": lag1,
            }
        )
        lag_by_state[row["state"]] = rainfall_total

    return sorted(enriched_rows, key=lambda item: (item["year"], item["month"], item["state"]))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "state",
        "state_code",
        "state_id",
        "year",
        "month",
        "rainfall_total",
        "rainfall_anomaly",
        "rainfall_lag1",
        "valid_pixel_count",
        "source_file",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(path: Path, input_dir: Path, boundaries_path: Path, source_files: list[Path], state_count: int) -> None:
    metadata = {
        "input_dir": str(input_dir),
        "boundaries_path": str(boundaries_path),
        "source_file_count": len(source_files),
        "state_count": state_count,
        "aggregation_method": "Mean monthly precipitation across valid CHIRPS pixels inside each ADM1 polygon",
        "anomaly_method": "State-specific monthly anomaly relative to the 2015-2025 mean for the same calendar month",
        "lag_method": "Previous available month rainfall_total within each state time series",
    }
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate CHIRPS monthly rainfall rasters to Nigeria state-month features.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--boundaries", type=Path, default=DEFAULT_BOUNDARIES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    source_files = list_chirps_files(args.input_dir)
    if not source_files:
        raise RuntimeError(f"No CHIRPS rasters found in {args.input_dir}")

    features = load_geojson_features(args.boundaries)
    states = state_features(features)

    rows: list[dict] = []
    for dataset_path in source_files:
        rows.extend(aggregate_month(dataset_path, states))

    enriched_rows = add_time_features(rows)

    output_csv = args.output_dir / "chirps_state_month_features.csv"
    metadata_json = args.output_dir / "chirps_state_month_features_metadata.json"
    write_csv(output_csv, enriched_rows)
    write_metadata(metadata_json, args.input_dir, args.boundaries, source_files, len(states))

    print(f"Wrote {len(enriched_rows)} state-month rows to {output_csv}")
    print(f"Wrote metadata to {metadata_json}")


if __name__ == "__main__":
    main()
