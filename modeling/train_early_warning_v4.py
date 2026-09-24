"""Early Warning V4: V3 plus leakage-safe climate lags and prior seasonality."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_early_warning_v2 as v2
import train_early_warning_v3 as v3


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "modeling/early_warning_v4"
DYNAMIC_FEATURES = [
    "rainfall_lag2", "rainfall_lag3", "rainfall_lag6", "rainfall_3m_mean", "rainfall_6m_mean",
    "rainfall_change_1m", "temp_lag1", "temp_lag2", "humidity_lag1", "humidity_lag2",
    "state_month_prior_rate", "region_month_prior_rate", "national_activity_change",
]


def add_dynamic_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.sort_values(["state", "period_start"]).copy()
    lookups = {
        column: df.set_index(["state", "period_start"])[column].to_dict()
        for column in ["rainfall_total", "temp_mean", "humidity_proxy"]
    }
    def exact_lag(column: str, lag: int) -> pd.Series:
        return pd.Series([
            lookups[column].get((row.state, row.period_start - pd.DateOffset(months=lag)), np.nan)
            for row in df.itertuples()
        ], index=df.index)

    for lag in [2, 3, 6]:
        df[f"rainfall_lag{lag}"] = exact_lag("rainfall_total", lag)
    for lag in [1, 2]:
        df[f"temp_lag{lag}"] = exact_lag("temp_mean", lag)
        df[f"humidity_lag{lag}"] = exact_lag("humidity_proxy", lag)
    rainfall_lag1_exact = exact_lag("rainfall_total", 1)
    rain3 = pd.concat([df["rainfall_total"], rainfall_lag1_exact, df["rainfall_lag2"]], axis=1)
    rain6 = pd.concat([df["rainfall_total"], rainfall_lag1_exact, df["rainfall_lag2"], df["rainfall_lag3"], exact_lag("rainfall_total", 4), exact_lag("rainfall_total", 5)], axis=1)
    df["rainfall_3m_mean"] = rain3.mean(axis=1, skipna=False)
    df["rainfall_6m_mean"] = rain6.mean(axis=1, skipna=False)
    df["rainfall_change_1m"] = df["rainfall_total"] - rainfall_lag1_exact

    # Expanding historical rates are shifted: the current/future target never contributes.
    df["state_month_prior_rate"] = df.groupby(["state", "month"])["outbreak_binary"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    df["region_month_prior_rate"] = df.groupby(["region", "month"])["outbreak_binary"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    national = df.groupby("period_start")["current_outbreak_flag"].sum().sort_index()
    prior_national = {period + pd.offsets.MonthBegin(1): value for period, value in national.items()}
    df["national_activity_change"] = df["current_outbreak_flag"].groupby(df["period_start"]).transform("sum") - df["period_start"].map(prior_national)
    return df.sort_values(["period_start", "state"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=v3.DEFAULT_INPUT)
    parser.add_argument("--adjacency", type=Path, default=v3.DEFAULT_ADJACENCY)
    parser.add_argument("--ncdc", type=Path, default=v3.DEFAULT_NCDC)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-train-periods", type=int, default=24)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = add_dynamic_features(v3.add_neighbor_features(v2.load_frame(args.input), args.adjacency, args.ncdc))
    original = list(v2.BASE_NUMERIC)
    additions = v3.SPATIAL_FEATURES + DYNAMIC_FEATURES
    v2.BASE_NUMERIC[:] = original + [x for x in additions if x not in original]
    summary = {"version": "early-warning-v4", "rows": len(frame), "periods": frame.period_start.nunique(), "exact_consecutive_only": True, "evaluation": "retrospective rolling-origin; thresholds use prior predictions only", "tasks": {}}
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
