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
DEFAULT_RASTER = PROJECT_ROOT / "data" / "Raw data" / "worldpop" / "nga_pop_2025_CN_1km_R2024B_UA_v1.tif"
DEFAULT_STATE_BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "geoBoundaries-NGA-ADM1" / "geoBoundaries-NGA-ADM1.geojson"
DEFAULT_LGA_BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "geoBoundaries-NGA-ADM2" / "geoBoundaries-NGA-ADM2.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_data" / "worldpop"


NIGERIA_GROWTH_RATE = 0.025  # Official estimated annual growth rate
RASTER_BASELINE_YEAR = 2025  # The year the WorldPop raster models

# Years to back-project from the raster baseline.
# Change or extend this list if your study period changes.
BACKPROJECT_YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024]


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


# Back-projection: derives historical rows from a baseline year's rows.
#
# For each target year, every row from the baseline is copied and three
# fields are recomputed:
#   - population_year  → the target year
#   - population_total → P_baseline / (1 + r)^t   where t = baseline - target
#   - population_density → back-projected population_total / area_sq_km
#
# area_sq_km is a physical constant (geodesic boundary area) so it does
# not change across years and is copied unchanged.

def backproject_rows(
    baseline_rows: list[dict],
    baseline_year: int,
    target_years: list[int],
    growth_rate: float,
) -> list[dict]:
    projected: list[dict] = []
    for target_year in target_years:
        if target_year >= baseline_year:
            raise ValueError(
                f"Back-projection target {target_year} must be earlier than "
                f"baseline year {baseline_year}."
            )
        t = baseline_year - target_year
        divisor = (1 + growth_rate) ** t
        for row in baseline_rows:
            new_row = row.copy()
            new_row["population_year"] = target_year
            back_pop = row["population_total"] / divisor
            new_row["population_total"] = round(back_pop, 2)
            area = row["area_sq_km"]
            new_row["population_density"] = round(back_pop / area, 4) if area else 0.0
            projected.append(new_row)
    return projected


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(
    path: Path,
    raster_path: Path,
    state_path: Path,
    lga_path: Path,
    state_count: int,
    lga_count: int,
    baseline_year: int,
    backprojected_years: list[int],
    growth_rate: float,
) -> None:
    metadata = {
        "raster_path": str(raster_path),
        "state_boundaries_path": str(state_path),
        "lga_boundaries_path": str(lga_path),
        "state_feature_count": state_count,
        "lga_feature_count": lga_count,
        "baseline_year": baseline_year,
        "backprojected_years": backprojected_years,
        "growth_rate_used": growth_rate,
        "backprojection_formula": "P_past = P_baseline / (1 + r)^t",
        "backprojection_note": (
            "National uniform growth rate applied to all states. "
            "Known limitation: does not capture state-level variation. "
            "Lagos (high in-migration) and Borno (displacement) are most "
            "likely to diverge from this estimate. Flag in methods section."
        ),
    }
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate WorldPop population raster to ADM1 and ADM2 summaries "
            "and back-project to historical years using a fixed growth rate."
        )
    )
    parser.add_argument("--raster", type=Path, default=DEFAULT_RASTER)
    parser.add_argument("--state-boundaries", type=Path, default=DEFAULT_STATE_BOUNDARIES)
    parser.add_argument("--lga-boundaries", type=Path, default=DEFAULT_LGA_BOUNDARIES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--population-year", type=int, default=RASTER_BASELINE_YEAR)
    parser.add_argument(
        "--backproject-years",
        type=int,
        nargs="*",
        default=BACKPROJECT_YEARS,
        metavar="YEAR",
        help=(
            "Years to back-project from the baseline raster year using the "
            f"national growth rate ({NIGERIA_GROWTH_RATE}). "
            "Default: %(default)s. Pass an empty list to skip back-projection."
        ),
    )
    parser.add_argument(
        "--growth-rate",
        type=float,
        default=NIGERIA_GROWTH_RATE,
        help="Annual population growth rate for back-projection. Default: %(default)s",
    )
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

    # Extract baseline year values directly from the raster
    with rasterio.open(args.raster) as dataset:
        baseline_state_rows = summarize_boundaries(
            dataset, state_features, args.population_year, "ADM1", geod
        )
        baseline_lga_rows = summarize_boundaries(
            dataset, lga_features, args.population_year, "ADM2", geod, state_lookup=state_lookup
        )

    # Back-project to historical years if requested

    if args.backproject_years:
        projected_state_rows = backproject_rows(
            baseline_state_rows, args.population_year, args.backproject_years, args.growth_rate
        )
        projected_lga_rows = backproject_rows(
            baseline_lga_rows, args.population_year, args.backproject_years, args.growth_rate
        )
        all_state_rows = baseline_state_rows + projected_state_rows
        all_lga_rows = baseline_lga_rows + projected_lga_rows

        # Sort by year then boundary name for clean output
        all_state_rows.sort(key=lambda r: (r["population_year"], r["boundary_name"]))
        all_lga_rows.sort(key=lambda r: (r["population_year"], r["boundary_name"]))
    else:
        all_state_rows = baseline_state_rows
        all_lga_rows = baseline_lga_rows

     # Write outputs
    state_output = args.output_dir / f"worldpop_population_{args.population_year}_adm1.csv"
    lga_output = args.output_dir / f"worldpop_population_{args.population_year}_adm2.csv"
    metadata_output = args.output_dir / f"worldpop_population_{args.population_year}_metadata.json"

    write_csv(
        state_output,
        all_state_rows,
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
        all_lga_rows,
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
    write_metadata(
        metadata_output,
        args.raster,
        args.state_boundaries,
        args.lga_boundaries,
        len(baseline_state_rows),
        len(baseline_lga_rows),
        baseline_year=args.population_year,
        backprojected_years=args.backproject_years or [],
        growth_rate=args.growth_rate,
    )

    years_written = sorted({r["population_year"] for r in all_state_rows})
    print(f"Baseline raster year : {args.population_year}")
    print(f"Back-projected years : {args.backproject_years or 'none'}")
    print(f"Growth rate used     : {args.growth_rate}")
    print(f"Years in output      : {years_written}")
    print(f"State rows written   : {len(all_state_rows)} → {state_output}")
    print(f"LGA rows written     : {len(all_lga_rows)} → {lga_output}")
    print(f"Metadata written     : {metadata_output}")


if __name__ == "__main__":
    main()