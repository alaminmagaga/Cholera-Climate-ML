from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed_data" / "final" / "cholera_modeling_dataset_primary_2018_2025_temporal_features.csv"
OUTPUT_DATASET = PROJECT_ROOT / "data" / "processed_data" / "final" / "cholera_severity_active_2018_2025.csv"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "research_outputs" / "severity_paper" / "severity_cohort_audit"


def assign_burden_class(cases: pd.Series) -> pd.Series:
    conditions = [
        cases < 10,
        (cases >= 10) & (cases < 100),
        cases >= 100,
    ]
    labels = ["low", "moderate", "high"]
    return pd.Series(np.select(conditions, labels, default="unknown"), index=cases.index)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)
    df["period_start"] = pd.to_datetime(df["period_start"])
    df["incidence_per_100k"] = df["cholera_cases"] / df["population_total"] * 100_000
    df["log1p_cases"] = np.log1p(df["cholera_cases"])
    df["burden_class"] = assign_burden_class(df["cholera_cases"])

    active = df[df["cholera_cases"] > 0].copy()
    active["incidence_per_100k_log1p"] = np.log1p(active["incidence_per_100k"])
    active = active.sort_values(["period_start", "state"]).reset_index(drop=True)
    active.to_csv(OUTPUT_DATASET, index=False)

    summary = {
        "all_rows": int(len(df)),
        "active_rows": int(len(active)),
        "active_rate": round(float(len(active) / len(df)), 4),
        "active_states": int(active["state"].nunique()),
        "active_periods": int(active["period_start"].nunique()),
        "min_period": active["period_start"].min().strftime("%Y-%m-%d"),
        "max_period": active["period_start"].max().strftime("%Y-%m-%d"),
        "median_cases_active": round(float(active["cholera_cases"].median()), 4),
        "mean_cases_active": round(float(active["cholera_cases"].mean()), 4),
        "p90_cases_active": round(float(active["cholera_cases"].quantile(0.90)), 4),
        "p95_cases_active": round(float(active["cholera_cases"].quantile(0.95)), 4),
        "p99_cases_active": round(float(active["cholera_cases"].quantile(0.99)), 4),
        "median_incidence_per_100k": round(float(active["incidence_per_100k"].median()), 4),
        "p95_incidence_per_100k": round(float(active["incidence_per_100k"].quantile(0.95)), 4),
    }

    pd.DataFrame([{"metric": key, "value": value} for key, value in summary.items()]).to_csv(
        OUTPUT_DIR / "severity_summary.csv", index=False
    )

    (
        active.groupby("year")
        .agg(active_rows=("state", "size"), total_cases=("cholera_cases", "sum"), mean_cases=("cholera_cases", "mean"))
        .reset_index()
        .to_csv(OUTPUT_DIR / "severity_by_year.csv", index=False)
    )

    (
        active.groupby("region")
        .agg(active_rows=("state", "size"), total_cases=("cholera_cases", "sum"), mean_cases=("cholera_cases", "mean"))
        .reset_index()
        .sort_values("total_cases", ascending=False)
        .to_csv(OUTPUT_DIR / "severity_by_region.csv", index=False)
    )

    (
        active.groupby(["state", "region"])
        .agg(
            active_rows=("state", "size"),
            total_cases=("cholera_cases", "sum"),
            mean_cases=("cholera_cases", "mean"),
            median_cases=("cholera_cases", "median"),
            mean_incidence_per_100k=("incidence_per_100k", "mean"),
        )
        .reset_index()
        .sort_values(["total_cases", "mean_cases"], ascending=False)
        .to_csv(OUTPUT_DIR / "severity_by_state.csv", index=False)
    )

    (
        active["burden_class"]
        .value_counts()
        .rename_axis("burden_class")
        .reset_index(name="rows")
        .to_csv(OUTPUT_DIR / "severity_class_counts.csv", index=False)
    )

    active[["cholera_cases", "log1p_cases", "incidence_per_100k", "incidence_per_100k_log1p"]].describe(
        percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]
    ).to_csv(OUTPUT_DIR / "target_distribution_summary.csv")

    plt.figure(figsize=(8, 5))
    plt.hist(active["cholera_cases"], bins=40, color="#2a9d8f", edgecolor="white")
    plt.xlabel("Reported cholera cases")
    plt.ylabel("Active state-months")
    plt.title("Active-Month Reported Cholera Case Distribution")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hist_active_cases.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(active["log1p_cases"], bins=40, color="#457b9d", edgecolor="white")
    plt.xlabel("log1p(reported cholera cases)")
    plt.ylabel("Active state-months")
    plt.title("Transformed Active-Month Burden Distribution")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hist_active_log1p_cases.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(active["incidence_per_100k"], bins=40, color="#e76f51", edgecolor="white")
    plt.xlabel("Incidence per 100,000")
    plt.ylabel("Active state-months")
    plt.title("Active-Month Incidence Distribution")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hist_active_incidence_per_100k.png", dpi=160)
    plt.close()

    readme_lines = [
        "# Severity Cohort Audit",
        "",
        "## Summary",
        "",
        f"- All state-month rows: `{summary['all_rows']}`",
        f"- Active state-month rows: `{summary['active_rows']}`",
        f"- Active-row share: `{summary['active_rate']}`",
        f"- States represented in active cohort: `{summary['active_states']}`",
        f"- Active periods: `{summary['active_periods']}`",
        f"- Active period range: `{summary['min_period']}` to `{summary['max_period']}`",
        f"- Median active-month cases: `{summary['median_cases_active']}`",
        f"- Mean active-month cases: `{summary['mean_cases_active']}`",
        f"- 95th percentile active-month cases: `{summary['p95_cases_active']}`",
        f"- Median incidence per 100k: `{summary['median_incidence_per_100k']}`",
        "",
        "## Interpretation",
        "",
        "- The severity paper should model burden among active state-months as the main cohort.",
        "- `log1p(cases)` is likely to be more stable than raw case counts because the burden distribution is heavy-tailed.",
        "- Incidence per 100,000 should remain a secondary target or sensitivity target.",
    ]
    (OUTPUT_DIR / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    (OUTPUT_DIR / "severity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(OUTPUT_DIR)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
