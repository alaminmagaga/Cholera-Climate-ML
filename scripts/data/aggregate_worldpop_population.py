from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import rasterio
from pyproj import Geod
from rasterio.mask import mask
from shapely.geometry import shape

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RASTER = PROJECT_ROOT / "data" / "Raw data" / "worldpop" / "nga_pop_2025_CN_100m_R2025A_v1.tif"
DEFAULT_STATE_BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "geoBoundaries-NGA-ADM1" / "geoBoundaries-NGA-ADM1.geojson"
DEFAULT_LGA_BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "geoBoundaries-NGA-ADM2" / "geoBoundaries-NGA-ADM2.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_data" / "worldpop"


def load_geojson_features(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["features"]


def geodesic_area_sq_km(geometry: dict, geod: Geod) -> float:
    area_sq_m, _ = geod.geometry_area_perimeter(shape(geometry))
    return abs(area_sq_m) / 1_000_000


def raster_sum_for_geometry(dataset: rasterio.io.DatasetReader, geometry: dict) -> float:
    clipped, _ = mask(dataset, [geometry], crop=True, filled=False)
    values = clipped[0].compressed()
    if values.size == 0:
        return 0.0
    return float(values.sum())


def assign_parent_state(lga_geometry: dict, state_shapes: list[dict]) -> tuple[str, str]:
    rep_point = shape(lga_geometry).representative_point()
    for state in state_shapes:
        if state["geometry"].contains(rep_point):
            return state["name"], state["code"]

    best_match_name = ""
    best_match_code = ""
    best_overlap = -1.0
    lga_shape = shape(lga_geometry)
    for state in state_shapes:
        overlap_area = lga_shape.intersection(state["geometry"]).area
        if overlap_area > best_overlap:
            best_overlap = overlap_area
            best_match_name = state["name"]
            best_match_code = state["code"]
    return best_match_name, best_match_code


def summarize_boundaries(
    dataset: rasterio.io.DatasetReader,
    features: list[dict],
    population_year: int,
    level: str,
    geod: Geod,
    state_lookup: list[dict] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    for feature in features:
        properties = feature["properties"]
        geometry = feature["geometry"]
        population_total = raster_sum_for_geometry(dataset, geometry)
        area_sq_km = geodesic_area_sq_km(geometry, geod)
        population_density = population_total / area_sq_km if area_sq_km else 0.0

        row = {
            "population_year": population_year,
            "boundary_level": level,
            "boundary_name": properties["shapeName"],
            "boundary_code": properties.get("shapeISO", ""),
            "boundary_id": properties["shapeID"],
            "population_total": round(population_total, 2),
            "area_sq_km": round(area_sq_km, 4),
            "population_density": round(population_density, 4),
        }

        if level == "ADM2" and state_lookup is not None:
            state_name, state_code = assign_parent_state(geometry, state_lookup)
            row["state_name"] = state_name
            row["state_code"] = state_code

        rows.append(row)

    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(path: Path, raster_path: Path, state_path: Path, lga_path: Path, state_count: int, lga_count: int) -> None:
    metadata = {
        "raster_path": str(raster_path),
        "state_boundaries_path": str(state_path),
        "lga_boundaries_path": str(lga_path),
        "state_feature_count": state_count,
        "lga_feature_count": lga_count,
    }
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate WorldPop population to ADM1 and ADM2 summaries.")
    parser.add_argument("--raster", type=Path, default=DEFAULT_RASTER)
    parser.add_argument("--state-boundaries", type=Path, default=DEFAULT_STATE_BOUNDARIES)
    parser.add_argument("--lga-boundaries", type=Path, default=DEFAULT_LGA_BOUNDARIES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--population-year", type=int, default=2025)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    state_features = load_geojson_features(args.state_boundaries)
    lga_features = load_geojson_features(args.lga_boundaries)
    geod = Geod(ellps="WGS84")
    state_lookup = [
        {
            "name": feature["properties"]["shapeName"],
            "code": feature["properties"].get("shapeISO", ""),
            "geometry": shape(feature["geometry"]),
        }
        for feature in state_features
    ]

    with rasterio.open(args.raster) as dataset:
        state_rows = summarize_boundaries(dataset, state_features, args.population_year, "ADM1", geod)
        lga_rows = summarize_boundaries(dataset, lga_features, args.population_year, "ADM2", geod, state_lookup=state_lookup)

    state_output = args.output_dir / f"worldpop_population_{args.population_year}_adm1.csv"
    lga_output = args.output_dir / f"worldpop_population_{args.population_year}_adm2.csv"
    metadata_output = args.output_dir / f"worldpop_population_{args.population_year}_metadata.json"

    write_csv(
        state_output,
        state_rows,
        [
            "population_year",
            "boundary_level",
            "boundary_name",
            "boundary_code",
            "boundary_id",
            "population_total",
            "area_sq_km",
            "population_density",
        ],
    )
    write_csv(
        lga_output,
        lga_rows,
        [
            "population_year",
            "boundary_level",
            "state_name",
            "state_code",
            "boundary_name",
            "boundary_code",
            "boundary_id",
            "population_total",
            "area_sq_km",
            "population_density",
        ],
    )
    write_metadata(metadata_output, args.raster, args.state_boundaries, args.lga_boundaries, len(state_rows), len(lga_rows))

    print(f"Wrote {len(state_rows)} state rows to {state_output}")
    print(f"Wrote {len(lga_rows)} LGA rows to {lga_output}")
    print(f"Wrote metadata to {metadata_output}")


if __name__ == "__main__":
    main()
