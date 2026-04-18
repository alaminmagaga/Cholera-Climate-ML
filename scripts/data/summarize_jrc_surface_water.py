from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from shapely.geometry import box, shape

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_ROOT = PROJECT_ROOT / "data" / "Raw data" / "jrc_gsw_nigeria"
DEFAULT_BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "geoBoundaries-NGA-ADM1" / "geoBoundaries-NGA-ADM1.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_data" / "jrc_gsw"
LAYER_NAMES = ["occurrence", "seasonality", "extent"]


def load_geojson_features(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["features"]


def layer_file_map(input_root: Path) -> dict[str, list[Path]]:
    mapping: dict[str, list[Path]] = {}
    for layer in LAYER_NAMES:
        files = sorted((input_root / layer).glob("*.tif"))
        if not files:
            raise RuntimeError(f"No files found for JRC layer '{layer}' in {input_root / layer}")
        mapping[layer] = files
    return mapping


def intersects_bounds(geometry_bounds: tuple[float, float, float, float], raster_bounds) -> bool:
    return not (
        geometry_bounds[2] <= raster_bounds.left
        or geometry_bounds[0] >= raster_bounds.right
        or geometry_bounds[3] <= raster_bounds.bottom
        or geometry_bounds[1] >= raster_bounds.top
    )


def clipped_values(dataset: rasterio.io.DatasetReader, geometry: dict) -> np.ndarray:
    try:
        clipped, _ = mask(dataset, [geometry], crop=True, filled=False)
    except ValueError:
        return np.array([], dtype=np.uint8)
    values = clipped[0].compressed()
    return values.astype(np.float64, copy=False)


def summarize_state(features: list[dict], datasets_by_layer: dict[str, list[rasterio.io.DatasetReader]]) -> pd.DataFrame:
    rows: list[dict] = []
    for feature in features:
        props = feature["properties"]
        geometry = feature["geometry"]
        geometry_shape = shape(geometry)
        geometry_bounds = geometry_shape.bounds

        layer_values: dict[str, np.ndarray] = {}
        for layer, datasets in datasets_by_layer.items():
            parts: list[np.ndarray] = []
            for dataset in datasets:
                if not intersects_bounds(geometry_bounds, dataset.bounds):
                    continue
                values = clipped_values(dataset, geometry)
                if values.size:
                    parts.append(values)
            if not parts:
                raise RuntimeError(f"No overlapping pixels found for {props['shapeName']} in layer {layer}")
            layer_values[layer] = np.concatenate(parts)

        occurrence_values = layer_values["occurrence"]
        seasonality_values = layer_values["seasonality"]
        extent_values = layer_values["extent"]

        rows.append(
            {
                "state": props["shapeName"],
                "state_code": props.get("shapeISO", ""),
                "state_id": props["shapeID"],
                "surface_water_occurrence_mean": round(float(occurrence_values.mean()), 4),
                "seasonal_water_fraction": round(float(((seasonality_values > 0) & (seasonality_values < 12)).mean()), 6),
                "maximum_water_extent_fraction": round(float((extent_values > 0).mean()), 6),
                "pixel_count_occurrence": int(occurrence_values.size),
                "pixel_count_seasonality": int(seasonality_values.size),
                "pixel_count_extent": int(extent_values.size),
            }
        )

    return pd.DataFrame(rows).sort_values("state").reset_index(drop=True)


def write_metadata(path: Path, input_root: Path, boundaries: Path, file_map: dict[str, list[Path]], row_count: int) -> None:
    metadata = {
        "input_root": str(input_root),
        "boundaries_path": str(boundaries),
        "row_count": row_count,
        "source_files": {layer: [str(path) for path in paths] for layer, paths in file_map.items()},
        "surface_water_occurrence_mean_definition": "Mean JRC occurrence value (0-100 percent) across all pixels inside each ADM1 polygon",
        "seasonal_water_fraction_definition": "Fraction of pixels with seasonality between 1 and 11 months inclusive",
        "maximum_water_extent_fraction_definition": "Fraction of pixels flagged as water in the JRC maximum extent layer",
        "note": "Processed from corrected Nigeria-covering tiles after discovering the originally downloaded JRC tiles were from the wrong geographic region",
    }
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize JRC Global Surface Water layers to Nigeria ADM1 features.")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--boundaries", type=Path, default=DEFAULT_BOUNDARIES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    features = load_geojson_features(args.boundaries)
    file_map = layer_file_map(args.input_root)

    with ExitStack() as stack:
        datasets_by_layer = {
            layer: [stack.enter_context(rasterio.open(path)) for path in paths]
            for layer, paths in file_map.items()
        }
        output = summarize_state(features, datasets_by_layer)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "jrc_surface_water_state_features.csv"
    metadata_path = args.output_dir / "jrc_surface_water_state_features_metadata.json"
    output.to_csv(csv_path, index=False)
    write_metadata(metadata_path, args.input_root, args.boundaries, file_map, len(output))

    print(f"Wrote {len(output)} state rows to {csv_path}")
    print(f"Wrote metadata to {metadata_path}")


if __name__ == "__main__":
    main()
