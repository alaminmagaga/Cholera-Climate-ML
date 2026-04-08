from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKBOOK = PROJECT_ROOT / "data" / "Raw data" / "jmp" / "nigeria_jmp_inequalities.xlsx"
DEFAULT_BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "geoBoundaries-NGA-ADM1" / "geoBoundaries-NGA-ADM1.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_data" / "jmp"
DATA_SHEET = "data_summary"
ZONE_COLUMNS = [
    ("region_1_name", "region_1"),
    ("region_2_name", "region_2"),
    ("region_3_name", "region_3"),
    ("region_4_name", "region_4"),
    ("region_5_name", "region_5"),
    ("region_6_name", "region_6"),
]
STATE_TO_ZONE = {
    "Abia": "South East",
    "Abuja Federal Capital Territory": "North Central",
    "Adamawa": "North East",
    "Akwa Ibom": "South South",
    "Anambra": "South East",
    "Bauchi": "North East",
    "Bayelsa": "South South",
    "Benue": "North Central",
    "Borno": "North East",
    "Cross River": "South South",
    "Delta": "South South",
    "Ebonyi": "South East",
    "Edo": "South South",
    "Ekiti": "South West",
    "Enugu": "South East",
    "Gombe": "North East",
    "Imo": "South East",
    "Jigawa": "North West",
    "Kaduna": "North West",
    "Kano": "North West",
    "Katsina": "North West",
    "Kebbi": "North West",
    "Kogi": "North Central",
    "Kwara": "North Central",
    "Lagos": "South West",
    "Nasarawa": "North Central",
    "Niger": "North Central",
    "Ogun": "South West",
    "Ondo": "South West",
    "Osun": "South West",
    "Oyo": "South West",
    "Plateau": "North Central",
    "Rivers": "South South",
    "Sokoto": "North West",
    "Taraba": "North East",
    "Yobe": "North East",
    "Zamfara": "North West",
}


def load_boundary_lookup(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    rows = [
        {
            "state": feature["properties"]["shapeName"],
            "state_code": feature["properties"].get("shapeISO", ""),
            "state_id": feature["properties"]["shapeID"],
        }
        for feature in features
    ]
    lookup = pd.DataFrame(rows)
    missing_zones = sorted(set(lookup["state"]) - set(STATE_TO_ZONE))
    if missing_zones:
        raise RuntimeError(f"Missing geopolitical zone mapping for states: {missing_zones}")
    lookup["geopolitical_zone"] = lookup["state"].map(STATE_TO_ZONE)
    return lookup


def normalize_zone_name(name: str) -> str:
    return " ".join(str(name).strip().split()).title()


def select_latest_indicator_row(data: pd.DataFrame, varname: str) -> pd.Series:
    subset = data.loc[data["varname"] == varname].copy()
    if subset.empty:
        raise RuntimeError(f"No JMP rows found for indicator {varname}")
    subset["year"] = pd.to_numeric(subset["year"], errors="coerce")
    subset = subset.dropna(subset=["year"]).sort_values(["year", "data_source", "row"])
    return subset.iloc[-1]


def expand_indicator_row(row: pd.Series, value_name: str) -> tuple[pd.DataFrame, dict[str, str]]:
    records: list[dict[str, object]] = []
    region_labels: dict[str, str] = {}
    for name_column, value_column in ZONE_COLUMNS:
        region_name = normalize_zone_name(row[name_column])
        value = pd.to_numeric(pd.Series([row[value_column]]), errors="coerce").iloc[0]
        records.append({
            "geopolitical_zone": region_name,
            value_name: round(float(value), 6),
        })
        region_labels[value_column] = region_name
    return pd.DataFrame(records), region_labels


def build_output(workbook: Path, boundaries: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    data = pd.read_excel(workbook, sheet_name=DATA_SHEET)
    water_row = select_latest_indicator_row(data, "w_imp")
    sanitation_row = select_latest_indicator_row(data, "s_imp")
    water_by_zone, water_regions = expand_indicator_row(water_row, "improved_water_access")
    sanitation_by_zone, sanitation_regions = expand_indicator_row(sanitation_row, "improved_sanitation_access")

    boundary_lookup = load_boundary_lookup(boundaries)
    output = boundary_lookup.merge(water_by_zone, on="geopolitical_zone", how="left")
    output = output.merge(sanitation_by_zone, on="geopolitical_zone", how="left")
    if output["improved_water_access"].isna().any() or output["improved_sanitation_access"].isna().any():
        missing = output.loc[
            output["improved_water_access"].isna() | output["improved_sanitation_access"].isna(),
            "state",
        ].tolist()
        raise RuntimeError(f"Missing JMP feature values after zone join: {missing}")

    output["estimate_year"] = int(water_row["year"])
    output["water_source"] = str(water_row["data_source"])
    output["sanitation_source"] = str(sanitation_row["data_source"])
    output["water_indicator"] = "w_imp"
    output["sanitation_indicator"] = "s_imp"
    output["aggregation_level"] = "geopolitical_zone"

    metadata = {
        "workbook_path": str(workbook),
        "boundaries_path": str(boundaries),
        "sheet_name": DATA_SHEET,
        "estimate_year": int(water_row["year"]),
        "water_source": str(water_row["data_source"]),
        "sanitation_source": str(sanitation_row["data_source"]),
        "water_indicator": "w_imp",
        "sanitation_indicator": "s_imp",
        "row_count": int(len(output)),
        "zone_labels_from_water_row": water_regions,
        "zone_labels_from_sanitation_row": sanitation_regions,
        "state_to_zone": STATE_TO_ZONE,
        "note": "JMP inequalities workbook provides subnational values by geopolitical zone rather than ADM1 state; zone-level estimates are repeated to each state within the corresponding zone.",
    }
    ordered = output[[
        "state",
        "state_code",
        "state_id",
        "geopolitical_zone",
        "aggregation_level",
        "estimate_year",
        "water_source",
        "sanitation_source",
        "water_indicator",
        "sanitation_indicator",
        "improved_water_access",
        "improved_sanitation_access",
    ]].sort_values("state").reset_index(drop=True)
    return ordered, metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract state-level JMP water and sanitation features from Nigeria zone summaries.")
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--boundaries", type=Path, default=DEFAULT_BOUNDARIES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output, metadata = build_output(args.workbook, args.boundaries)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "nigeria_state_jmp_wash_features.csv"
    metadata_path = args.output_dir / "nigeria_state_jmp_wash_features_metadata.json"
    output.to_csv(csv_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Wrote {len(output)} state rows to {csv_path}")
    print(f"Wrote metadata to {metadata_path}")


if __name__ == "__main__":
    main()
