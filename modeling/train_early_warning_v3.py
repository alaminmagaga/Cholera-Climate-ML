"""Early Warning V3: V2 rolling evaluation with true ADM1 neighbor pressure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_early_warning_v2 as v2


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_temporal_features.csv"
DEFAULT_ADJACENCY = ROOT / "data/processed_data/final/nigeria_adm1_adjacency.csv"
DEFAULT_NCDC = ROOT / "data/processed_data/ncdc/ncdc_cholera_state_month_outcomes.csv"
DEFAULT_OUTPUT = ROOT / "modeling/early_warning_v3"
SPATIAL_FEATURES = [
    "neighbor_count", "neighbor_active_count", "neighbor_active_fraction",
    "neighbor_cases_log1p", "neighbor_max_cases_log1p", "months_since_previous_observation",
    "ncdc_source_file_count",
]


def add_neighbor_features(frame: pd.DataFrame, adjacency_path: Path, ncdc_path: Path) -> pd.DataFrame:
    adjacency = pd.read_csv(adjacency_path)
    aliases = {"Abuja Federal Capital Territory": "Federal Capital Territory"}
    adjacency["state"] = adjacency["state"].replace(aliases)
    adjacency["neighbor"] = adjacency["neighbor"].replace(aliases)
    neighbors = adjacency.groupby("state")["neighbor"].apply(list).to_dict()
    lookup = frame.set_index(["period_start", "state"])[["current_outbreak_flag", "cholera_cases"]]

    values = []
    for row in frame.itertuples():
        names = neighbors.get(row.state, [])
        observed = []
        for name in names:
            key = (row.period_start, name)
            if key in lookup.index:
                record = lookup.loc[key]
                observed.append((float(record["current_outbreak_flag"]), float(record["cholera_cases"])))
        active = sum(x[0] for x in observed)
        cases = [max(x[1], 0.0) for x in observed]
        values.append({
            "neighbor_count": len(observed), "neighbor_active_count": active,
            "neighbor_active_fraction": active / len(observed) if observed else 0.0,
            "neighbor_cases_log1p": np.log1p(sum(cases)),
            "neighbor_max_cases_log1p": np.log1p(max(cases) if cases else 0.0),
        })
    frame = pd.concat([frame.reset_index(drop=True), pd.DataFrame(values)], axis=1)

    frame = frame.sort_values(["state", "period_start"])
    previous = frame.groupby("state")["period_start"].shift(1)
    frame["months_since_previous_observation"] = (
        (frame["period_start"].dt.year - previous.dt.year) * 12 + frame["period_start"].dt.month - previous.dt.month
    ).fillna(120).clip(upper=120)

    ncdc = pd.read_csv(ncdc_path, usecols=["state", "year", "month", "ncdc_source_file_count"])
    ncdc["state"] = ncdc["state"].replace({"Abuja Federal Capital Territory": "Federal Capital Territory"})
    ncdc = ncdc.drop_duplicates(["state", "year", "month"])
    frame = frame.merge(ncdc, on=["state", "year", "month"], how="left", validate="one_to_one")
    frame["ncdc_source_file_count"] = frame["ncdc_source_file_count"].fillna(0)
    return frame.sort_values(["period_start", "state"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--adjacency", type=Path, default=DEFAULT_ADJACENCY)
    parser.add_argument("--ncdc", type=Path, default=DEFAULT_NCDC)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-train-periods", type=int, default=24)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame = add_neighbor_features(v2.load_frame(args.input), args.adjacency, args.ncdc)
    original = list(v2.BASE_NUMERIC)
    v2.BASE_NUMERIC[:] = original + [name for name in SPATIAL_FEATURES if name not in original]
    summary = {
        "version": "early-warning-v3", "source": str(args.input), "adjacency": str(args.adjacency),
        "rows": len(frame), "periods": frame["period_start"].nunique(), "exact_consecutive_only": True,
        "evaluation": "retrospective rolling-origin; thresholds use prior predictions only", "tasks": {},
    }
    for task in ["emergence", "persistence"]:
        metrics, predictions, task_summary = v2.rolling_task(frame, task, args.min_train_periods)
        metrics.to_csv(args.output_dir / f"{task}_monthly_metrics.csv", index=False)
        predictions.to_csv(args.output_dir / f"{task}_rolling_predictions.csv", index=False)
        pd.DataFrame(task_summary["aggregate"]).to_csv(args.output_dir / f"{task}_aggregate_metrics.csv", index=False)
        summary["tasks"][task] = task_summary
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
