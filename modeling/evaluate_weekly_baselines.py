"""Simple baselines, feature-group ablations and week-cluster bootstrap intervals
for the weekly V5 emergence/persistence evaluation.

Every method is evaluated on exactly the same outer folds, cohorts and rows as
``train_weekly_v6_nested.py``. Thresholds for every method are chosen with the
same inner-validation rule (last 25% of outer-training weeks, max F1 subject to
recall >= 0.75), so no outer-test label is ever used for fitting or thresholding.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_weekly_v5 import RANDOM_STATE, choose_recall_constrained_threshold
from train_weekly_v6_nested import (
    compute_fold_policy_metrics,
    make_outer_date_folds,
    nested_predictions,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = PROJECT_ROOT / "data" / "processed_data" / "final"
DEFAULT_V5 = FINAL_DIR / "cholera_weekly_early_warning_v5.csv"
DEFAULT_V5_QA = DEFAULT_V5.with_name(f"{DEFAULT_V5.stem}_qa.json")
DEFAULT_OUTPUT = PROJECT_ROOT / "modeling" / "weekly_baselines_ablation"

FEATURE_GROUPS: dict[str, list[str]] = {
    "outbreak_history": [
        "current_cases",
        "current_outbreak_binary",
        "current_incidence_per_100k",
    ],
    "reporting_and_season": [
        "origin_epi_week",
        "current_week_assumed_zero",
        "parsed_state_count_in_report",
        "current_source_recovered",
    ],
    "spatial_spillover": [
        "neighbor_count",
        "neighbor_observed_count",
        "neighbor_outbreak_count_current",
        "neighbor_outbreak_fraction_current",
        "neighbor_cases_sum_current",
    ],
    "climate": [
        f"{name}_lag{lag}_month"
        for lag in (1, 2, 3)
        for name in (
            "rainfall_total",
            "rainfall_anomaly",
            "temp_mean",
            "temp_max",
            "humidity_proxy",
        )
    ],
    "structural_vulnerability": [
        "surface_water_occurrence_mean",
        "seasonal_water_fraction",
        "maximum_water_extent_fraction",
        "improved_water_access",
        "improved_sanitation_access",
        "poverty_rate",
        "poverty_gap",
        "poverty_severity",
        "population_total",
        "area_sq_km",
        "population_density",
    ],
}

Scorer = Callable[[pd.DataFrame], np.ndarray]
Factory = Callable[[pd.DataFrame, str], Scorer]


# --------------------------------------------------------------------------- #
# Baseline factories: fit on a training frame, return a probability scorer.
# --------------------------------------------------------------------------- #
def prevalence_factory(train: pd.DataFrame, target: str) -> Scorer:
    rate = float(train[target].mean())
    return lambda frame: np.full(len(frame), rate)


def state_history_factory(train: pd.DataFrame, target: str, prior_weight: float = 2.0) -> Scorer:
    """Smoothed per-state event rate from training rows only."""
    global_rate = float(train[target].mean())
    grouped = train.groupby("state")[target].agg(["sum", "count"])
    rates = (grouped["sum"] + prior_weight * global_rate) / (grouped["count"] + prior_weight)
    lookup = rates.to_dict()
    return lambda frame: frame["state"].map(lookup).fillna(global_rate).to_numpy(dtype=float)


def logistic_factory(columns: list[str], log_columns: tuple[str, ...] = ()) -> Factory:
    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[columns].astype(float).copy()
        for column in log_columns:
            out[column] = np.log1p(out[column].clip(lower=0))
        return out

    def factory(train: pd.DataFrame, target: str) -> Scorer:
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
            ]
        ).fit(transform(train), train[target])
        return lambda frame: model.predict_proba(transform(frame))[:, 1]

    return factory


def baseline_factories(task: str) -> dict[str, Factory]:
    common: dict[str, Factory] = {
        "prevalence_constant": prevalence_factory,
        "state_history_rate": state_history_factory,
        "neighbour_fraction_logit": logistic_factory(["neighbor_outbreak_fraction_current"]),
        "season_logit": logistic_factory(["origin_epi_week"]),
        "rainfall_anomaly_logit": logistic_factory(["rainfall_anomaly_lag1_month"]),
    }
    if task == "persistence":
        common["current_cases_logit"] = logistic_factory(["current_cases"], ("current_cases",))
        common["simple_logit_3feat"] = logistic_factory(
            ["current_cases", "neighbor_outbreak_fraction_current", "rainfall_anomaly_lag1_month"],
            ("current_cases",),
        )
    else:
        common["simple_logit_3feat"] = logistic_factory(
            ["neighbor_outbreak_fraction_current", "neighbor_cases_sum_current", "rainfall_anomaly_lag1_month"],
            ("neighbor_cases_sum_current",),
        )
    return common


def nested_baseline_predictions(frame: pd.DataFrame, task: str, factory: Factory) -> pd.DataFrame:
    """Mirror of ``nested_predictions`` for a fixed (non-searched) baseline."""
    cohort, target = f"{task}_cohort", f"{task}_target"
    local = frame.reset_index(drop=True)
    parts = []
    for fold, (train_idx, test_idx) in enumerate(make_outer_date_folds(local), start=1):
        outer_train = local.iloc[train_idx]
        outer_test = local.iloc[test_idx]
        outer_train = outer_train[outer_train[cohort].eq(1)].copy()
        outer_test = outer_test[outer_test[cohort].eq(1)].copy()
        if outer_train[target].nunique() < 2 or outer_test.empty:
            continue
        dates = np.array(sorted(pd.to_datetime(outer_train["target_week_start"]).unique()))
        inner_size = max(2, int(np.ceil(len(dates) * 0.25)))
        week = pd.to_datetime(outer_train["target_week_start"])
        inner_train = outer_train[week.isin(dates[:-inner_size])]
        inner_val = outer_train[week.isin(dates[-inner_size:])]
        inner_prob = factory(inner_train, target)(inner_val)
        threshold, _ = choose_recall_constrained_threshold(
            inner_val[target].to_numpy(), inner_prob, recall_floor=0.75
        )
        probability = factory(outer_train, target)(outer_test)
        part = outer_test[["state", "target_week_start", target]].copy()
        part["fold"] = fold
        part["selected_threshold"] = threshold
        part["probability"] = probability
        part["prediction"] = probability >= threshold
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# Week-cluster bootstrap
# --------------------------------------------------------------------------- #
def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if y.sum() else np.nan


METRIC_FUNCS = {
    "roc_auc": lambda y, p, d: _safe_auc(y, p),
    "average_precision": lambda y, p, d: _safe_ap(y, p),
    "f1": lambda y, p, d: float(f1_score(y, d, zero_division=0)),
    "brier_score": lambda y, p, d: float(brier_score_loss(y, p)),
}


def cluster_bootstrap(
    aligned: pd.DataFrame,
    target: str,
    methods: list[str],
    reference: str,
    n_boot: int = 2000,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    weeks = aligned["target_week_start"].unique()
    index_by_week = {w: np.flatnonzero(aligned["target_week_start"].eq(w).to_numpy()) for w in weeks}
    y_all = aligned[target].to_numpy(dtype=int)
    samples: dict[tuple[str, str], list[float]] = {}
    for _ in range(n_boot):
        chosen = rng.choice(weeks, size=len(weeks), replace=True)
        idx = np.concatenate([index_by_week[w] for w in chosen])
        y = y_all[idx]
        for method in methods:
            p = aligned[f"{method}__prob"].to_numpy()[idx]
            d = aligned[f"{method}__pred"].to_numpy()[idx]
            for metric, func in METRIC_FUNCS.items():
                samples.setdefault((method, metric), []).append(func(y, p, d))
    ci_rows, diff_rows = [], []
    for method in methods:
        for metric in METRIC_FUNCS:
            values = np.array(samples[(method, metric)], dtype=float)
            lo, hi = np.nanpercentile(values, [2.5, 97.5])
            ci_rows.append({"method": method, "metric": metric, "ci_low": lo, "ci_high": hi})
            if method != reference:
                delta = np.array(samples[(reference, metric)], dtype=float) - values
                dlo, dhi = np.nanpercentile(delta, [2.5, 97.5])
                diff_rows.append(
                    {
                        "reference": reference,
                        "comparator": method,
                        "metric": metric,
                        "mean_delta_reference_minus_comparator": float(np.nanmean(delta)),
                        "ci_low": dlo,
                        "ci_high": dhi,
                        "share_reference_better": float(
                            np.nanmean(delta < 0 if metric == "brier_score" else delta > 0)
                        ),
                    }
                )
    return pd.DataFrame(ci_rows), pd.DataFrame(diff_rows)


# --------------------------------------------------------------------------- #
def run(frame: pd.DataFrame, predictors: list[str], output: Path, n_boot: int) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    known = {c for cols in FEATURE_GROUPS.values() for c in cols}
    unassigned = sorted(set(predictors) - known)
    if unassigned:
        raise ValueError(f"Predictors missing a feature group: {unassigned}")

    summary: dict[str, object] = {"n_bootstrap": n_boot, "feature_groups": FEATURE_GROUPS}
    all_metrics, all_ci, all_diff, all_fold = [], [], [], []
    for task in ("emergence", "persistence"):
        target = f"{task}_target"
        keys = ["state", "target_week_start", target]
        method_preds: dict[str, pd.DataFrame] = {}

        v5, _ = nested_predictions(frame, predictors, task)
        method_preds["V5_full"] = v5
        for name, factory in baseline_factories(task).items():
            method_preds[f"baseline:{name}"] = nested_baseline_predictions(frame, task, factory)
        for group, columns in FEATURE_GROUPS.items():
            kept = [c for c in predictors if c not in columns]
            ablated, _ = nested_predictions(frame, kept, task)
            method_preds[f"ablation:-{group}"] = ablated

        aligned = method_preds["V5_full"][keys].copy()
        for method, pred in method_preds.items():
            merged = aligned[keys].merge(pred, on=keys, how="left", validate="one_to_one")
            if merged["probability"].isna().any():
                raise RuntimeError(f"{task}/{method}: rows do not align with V5")
            aligned[f"{method}__prob"] = merged["probability"].to_numpy()
            aligned[f"{method}__pred"] = merged["prediction"].astype(int).to_numpy()
            metrics = compute_fold_policy_metrics(pred, target)
            all_metrics.append({"task": task, "method": method, **metrics})
            for fold, fold_frame in pred.groupby("fold"):
                y = fold_frame[target].to_numpy(dtype=int)
                all_fold.append(
                    {
                        "task": task,
                        "method": method,
                        "fold": fold,
                        "n": len(y),
                        "positives": int(y.sum()),
                        "roc_auc": _safe_auc(y, fold_frame["probability"].to_numpy()),
                        "average_precision": _safe_ap(y, fold_frame["probability"].to_numpy()),
                    }
                )
        aligned.to_csv(output / f"{task}_aligned_predictions.csv", index=False)
        ci, diff = cluster_bootstrap(aligned, target, list(method_preds), "V5_full", n_boot=n_boot)
        ci.insert(0, "task", task)
        diff.insert(0, "task", task)
        all_ci.append(ci)
        all_diff.append(diff)

    metrics = pd.DataFrame(all_metrics)
    ci = pd.concat(all_ci, ignore_index=True)
    wide_ci = ci.pivot_table(index=["task", "method"], columns="metric", values=["ci_low", "ci_high"])
    wide_ci.columns = [f"{metric}_{bound}" for bound, metric in wide_ci.columns]
    metrics = metrics.merge(wide_ci.reset_index(), on=["task", "method"], how="left")
    metrics.to_csv(output / "baseline_ablation_metrics.csv", index=False)
    pd.concat(all_diff, ignore_index=True).to_csv(output / "paired_bootstrap_vs_v5.csv", index=False)
    pd.DataFrame(all_fold).to_csv(output / "per_fold_ranking_metrics.csv", index=False)
    summary["metrics"] = metrics.to_dict(orient="records")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_V5)
    parser.add_argument("--qa", type=Path, default=DEFAULT_V5_QA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    frame = pd.read_csv(args.data, parse_dates=["target_week_start"])
    predictors = json.loads(args.qa.read_text(encoding="utf-8"))["recommended_predictor_columns"]
    run(frame, predictors, args.output_dir, args.n_boot)
    table = pd.read_csv(args.output_dir / "baseline_ablation_metrics.csv")
    cols = ["task", "method", "roc_auc", "average_precision", "precision", "recall", "f1", "brier_score", "alert_rate"]
    print(table[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
