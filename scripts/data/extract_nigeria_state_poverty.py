from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKBOOK = PROJECT_ROOT / "data" / "Raw data" / "poverty" / "nigeria_poverty_inequality_tables_2019_2020.xlsx"
DEFAULT_BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "geoBoundaries-NGA-ADM1" / "geoBoundaries-NGA-ADM1.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_data" / "poverty"
SHEET_NAME = "Poverty Headcount Rate"
STATE_ALIASES = {
    "FCT": "Abuja Federal Capital Territory",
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
    return pd.DataFrame(rows)


def extract_poverty_table(workbook: Path) -> pd.DataFrame:
    raw = pd.read_excel(workbook, sheet_name=SHEET_NAME, header=None)
    table = raw.iloc[6:43, :4].copy()
    table.columns = ["state_source", "poverty_rate", "poverty_gap", "poverty_severity"]
    table["state"] = table["state_source"].replace(STATE_ALIASES)
    return table[["state_source", "state", "poverty_rate", "poverty_gap", "poverty_severity"]]


def build_output(workbook: Path, boundaries: Path) -> pd.DataFrame:
    poverty = extract_poverty_table(workbook)
    lookup = load_boundary_lookup(boundaries)
    merged = lookup.merge(poverty, on="state", how="left")
    missing_states = merged.loc[merged["poverty_rate"].isna(), "state"].tolist()
    unexpected_missing = [state for state in missing_states if state != "Borno"]
    if unexpected_missing:
        raise RuntimeError(f"Unexpected missing poverty rows after boundary join: {unexpected_missing}")

    for column in ["poverty_rate", "poverty_gap", "poverty_severity"]:
        merged[column] = pd.to_numeric(merged[column], errors="coerce").round(6)
    merged["survey_period"] = "2019/2020"
    merged["source_sheet"] = SHEET_NAME
    return merged[[
        "state",
        "state_code",
        "state_id",
        "state_source",
        "survey_period",
        "poverty_rate",
        "poverty_gap",
        "poverty_severity",
        "source_sheet",
    ]].sort_values("state").reset_index(drop=True)


def write_metadata(path: Path, workbook: Path, boundaries: Path, row_count: int, missing_states: list[str]) -> None:
    metadata = {
        "workbook_path": str(workbook),
        "boundaries_path": str(boundaries),
        "sheet_name": SHEET_NAME,
        "row_count": row_count,
        "poverty_rate_units": "percent",
        "missing_source_states": missing_states,
        "state_aliases": STATE_ALIASES,
    }
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract Nigeria state-level poverty indicators from the NBS workbook.")
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--boundaries", type=Path, default=DEFAULT_BOUNDARIES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output = build_output(args.workbook, args.boundaries)
    missing_states = output.loc[output["poverty_rate"].isna(), "state"].tolist()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "nigeria_state_poverty_indicators.csv"
    metadata_path = args.output_dir / "nigeria_state_poverty_indicators_metadata.json"
    output.to_csv(csv_path, index=False)
    write_metadata(metadata_path, args.workbook, args.boundaries, len(output), missing_states)

    print(f"Wrote {len(output)} state rows to {csv_path}")
    print(f"Wrote metadata to {metadata_path}")


if __name__ == "__main__":
    main()
