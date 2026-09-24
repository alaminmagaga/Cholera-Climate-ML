from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed_data" / "final" / "cholera_modeling_dataset_primary_2018_2025.csv"
ZONE_PATH = PROJECT_ROOT / "data" / "processed_data" / "jmp" / "nigeria_state_jmp_wash_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "research_outputs" / "emergence_persistence_paper" / "transition_audit"


def load_zone_lookup(path: Path) -> pd.DataFrame:
    zone_df = pd.read_csv(path, usecols=["state", "geopolitical_zone"])
    zone_df = zone_df.dropna().drop_duplicates(subset=["state"]).rename(columns={"geopolitical_zone": "zone"})
    return zone_df


def build_transition_pairs(panel: pd.DataFrame, zone_lookup: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    df["period_start"] = pd.to_datetime(df["period_start"])
    df["state"] = df["state"].astype(str)
    df["activity_t"] = (df["cholera_cases"].fillna(0) > 0).astype(int)

    next_df = df[
        [
            "state",
            "period_start",
            "cholera_cases",
            "outbreak_binary",
            "activity_t",
        ]
    ].copy()
    next_df = next_df.rename(
        columns={
            "period_start": "period_start_t_plus_1",
            "cholera_cases": "cholera_cases_t_plus_1_actual",
            "outbreak_binary": "outbreak_binary_t_plus_1_actual",
            "activity_t": "activity_t_plus_1",
        }
    )

    df["period_start_t_plus_1"] = df["period_start"] + pd.offsets.MonthBegin(1)

    merged = df.merge(
        next_df,
        on=["state", "period_start_t_plus_1"],
        how="inner",
        validate="one_to_one",
    )
    merged = merged.merge(zone_lookup, on="state", how="left", validate="many_to_one")

    merged["transition"] = merged["activity_t"].map({0: "inactive", 1: "active"}) + "->" + merged[
        "activity_t_plus_1"
    ].map({0: "inactive", 1: "active"})
    merged["predictor_year"] = merged["year"]
    merged["predictor_month"] = merged["month"]
    merged["forecast_year"] = merged["period_start_t_plus_1"].dt.year
    merged["forecast_month"] = merged["period_start_t_plus_1"].dt.month

    spell_group = (merged.groupby("state")["activity_t"].diff().fillna(0) != 0).cumsum()
    merged["activity_spell_index"] = spell_group
    merged["activity_spell_length_so_far"] = merged.groupby(["state", "activity_spell_index"]).cumcount() + 1

    return merged.sort_values(["state", "period_start"]).reset_index(drop=True)


def summarize_transition_pairs(pairs: pd.DataFrame, source_rows: int, source_states: int, source_periods: int) -> dict:
    transition_counts = pairs["transition"].value_counts().to_dict()
    emergence_pairs = pairs[pairs["activity_t"] == 0]
    persistence_pairs = pairs[pairs["activity_t"] == 1]

    summary = {
        "source_panel_rows": int(source_rows),
        "source_panel_states": int(source_states),
        "source_panel_observed_periods": int(source_periods),
        "valid_consecutive_pairs": int(len(pairs)),
        "states_with_valid_pairs": int(pairs["state"].nunique()),
        "predictor_period_start_min": pairs["period_start"].min().strftime("%Y-%m-%d") if not pairs.empty else None,
        "predictor_period_start_max": pairs["period_start"].max().strftime("%Y-%m-%d") if not pairs.empty else None,
        "forecast_period_start_min": pairs["period_start_t_plus_1"].min().strftime("%Y-%m-%d") if not pairs.empty else None,
        "forecast_period_start_max": pairs["period_start_t_plus_1"].max().strftime("%Y-%m-%d") if not pairs.empty else None,
        "inactive_to_inactive": int(transition_counts.get("inactive->inactive", 0)),
        "inactive_to_active": int(transition_counts.get("inactive->active", 0)),
        "active_to_active": int(transition_counts.get("active->active", 0)),
        "active_to_inactive": int(transition_counts.get("active->inactive", 0)),
        "emergence_risk_set_rows": int(len(emergence_pairs)),
        "emergence_events": int((emergence_pairs["activity_t_plus_1"] == 1).sum()),
        "persistence_risk_set_rows": int(len(persistence_pairs)),
        "persistence_events": int((persistence_pairs["activity_t_plus_1"] == 1).sum()),
    }
    return summary


def write_outputs(pairs: pd.DataFrame, summary: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs_out = pairs[
        [
            "state",
            "zone",
            "period_start",
            "period_start_t_plus_1",
            "predictor_year",
            "predictor_month",
            "forecast_year",
            "forecast_month",
            "cholera_cases",
            "cholera_cases_t_plus_1_actual",
            "outbreak_binary",
            "outbreak_binary_t_plus_1_actual",
            "activity_t",
            "activity_t_plus_1",
            "transition",
            "activity_spell_length_so_far",
        ]
    ].copy()
    pairs_out.to_csv(output_dir / "transition_pairs.csv", index=False)

    pd.DataFrame([{"metric": key, "value": value} for key, value in summary.items()]).to_csv(
        output_dir / "transition_summary.csv", index=False
    )

    (
        pairs.groupby("transition")
        .size()
        .reset_index(name="rows")
        .sort_values("transition")
        .to_csv(output_dir / "transition_counts.csv", index=False)
    )

    (
        pairs.groupby(["forecast_year", "transition"])
        .size()
        .reset_index(name="rows")
        .sort_values(["forecast_year", "transition"])
        .to_csv(output_dir / "transition_by_forecast_year.csv", index=False)
    )

    (
        pairs.groupby(["zone", "transition"])
        .size()
        .reset_index(name="rows")
        .sort_values(["zone", "transition"])
        .to_csv(output_dir / "transition_by_zone.csv", index=False)
    )

    (
        pairs.groupby(["state", "zone", "transition"])
        .size()
        .reset_index(name="rows")
        .sort_values(["state", "transition"])
        .to_csv(output_dir / "transition_by_state.csv", index=False)
    )

    emergence_state = (
        pairs[pairs["activity_t"] == 0]
        .groupby(["state", "zone"])
        .agg(
            emergence_risk_set_rows=("state", "size"),
            emergence_events=("activity_t_plus_1", "sum"),
        )
        .reset_index()
    )
    emergence_state["emergence_event_rate"] = (
        emergence_state["emergence_events"] / emergence_state["emergence_risk_set_rows"]
    ).round(4)
    emergence_state.sort_values(["emergence_events", "emergence_event_rate"], ascending=[False, False]).to_csv(
        output_dir / "emergence_risk_set_by_state.csv", index=False
    )

    persistence_state = (
        pairs[pairs["activity_t"] == 1]
        .groupby(["state", "zone"])
        .agg(
            persistence_risk_set_rows=("state", "size"),
            persistence_events=("activity_t_plus_1", "sum"),
        )
        .reset_index()
    )
    persistence_state["persistence_event_rate"] = (
        persistence_state["persistence_events"] / persistence_state["persistence_risk_set_rows"]
    ).round(4)
    persistence_state.sort_values(
        ["persistence_events", "persistence_event_rate"], ascending=[False, False]
    ).to_csv(output_dir / "persistence_risk_set_by_state.csv", index=False)

    feasibility_lines = [
        "# Transition Audit",
        "",
        "## Summary",
        "",
        f"- Source panel rows: `{summary['source_panel_rows']}`",
        f"- Source states: `{summary['source_panel_states']}`",
        f"- Source observed periods: `{summary['source_panel_observed_periods']}`",
        f"- Valid consecutive state-month pairs: `{summary['valid_consecutive_pairs']}`",
        f"- States with valid pairs: `{summary['states_with_valid_pairs']}`",
        f"- Inactive -> inactive: `{summary['inactive_to_inactive']}`",
        f"- Inactive -> active (emergence): `{summary['inactive_to_active']}`",
        f"- Active -> active (persistence): `{summary['active_to_active']}`",
        f"- Active -> inactive: `{summary['active_to_inactive']}`",
        f"- Emergence risk-set rows: `{summary['emergence_risk_set_rows']}`",
        f"- Emergence events: `{summary['emergence_events']}`",
        f"- Persistence risk-set rows: `{summary['persistence_risk_set_rows']}`",
        f"- Persistence events: `{summary['persistence_events']}`",
        "",
        "## Interpretation",
        "",
        "- Use `inactive->active` rows for the emergence model.",
        "- Use `active->active` and `active->inactive` rows for the persistence model risk set.",
        "- If emergence or persistence event counts are too sparse by year or zone, simplify validation before modeling.",
    ]
    (output_dir / "README.md").write_text("\n".join(feasibility_lines), encoding="utf-8")

    (output_dir / "transition_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    panel = pd.read_csv(INPUT_PATH)
    zone_lookup = load_zone_lookup(ZONE_PATH)
    pairs = build_transition_pairs(panel, zone_lookup)
    summary = summarize_transition_pairs(
        pairs=pairs,
        source_rows=len(panel),
        source_states=panel["state"].nunique(),
        source_periods=panel["period_start"].nunique(),
    )
    write_outputs(pairs, summary, OUTPUT_DIR)
    print(OUTPUT_DIR)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
