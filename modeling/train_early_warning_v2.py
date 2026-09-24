"""Leakage-aware rolling evaluation for cholera emergence and persistence.

This experiment is deliberately isolated from the legacy model outputs.  For each
evaluation month, models and alert thresholds are learned using earlier months
only.  Results are retrospective rolling-origin estimates, not prospective proof.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_temporal_features.csv"
DEFAULT_OUTPUT = ROOT / "modeling/early_warning_v2"
TARGET = "outbreak_binary_t_plus_1"
RANDOM_STATE = 42

BASE_NUMERIC = [
    "rainfall_total", "rainfall_anomaly", "rainfall_lag1", "temp_mean", "temp_max", "humidity_proxy",
    "improved_water_access", "improved_sanitation_access", "population_total", "population_density",
    "poverty_rate_model", "poverty_rate_missing_flag", "surface_water_occurrence_mean",
    "seasonal_water_fraction", "maximum_water_extent_fraction", "month_sin", "month_cos",
    "current_cases_log1p", "current_outbreak_flag", "lag1_outbreak", "lag2_outbreak", "lag3_outbreak",
    "lag1_cases_log1p", "lag2_cases_log1p", "lag3_cases_log1p", "rolling_3m_cases_log1p",
    "rolling_6m_cases_log1p", "rolling_3m_outbreak_sum", "rolling_6m_outbreak_sum",
    "state_prior_outbreak_rate", "state_prior_cases_log1p", "rainfall_x_poverty",
    "humidity_x_surface_water", "temp_x_rainfall", "poor_wash_index",
    "region_active_other_count", "region_cases_other_log1p", "national_active_other_count",
    "national_cases_other_log1p", "months_since_state_activity", "case_change_log1p",
]
CATEGORICAL = ["region", "state"]


@dataclass(frozen=True)
class Candidate:
    name: str
    estimator: object


def candidates() -> list[Candidate]:
    return [
        Candidate("logistic", LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000, solver="liblinear", random_state=RANDOM_STATE)),
        Candidate("extra_trees", ExtraTreesClassifier(n_estimators=140, max_depth=8, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample", n_jobs=1, random_state=RANDOM_STATE)),
        Candidate("random_forest", RandomForestClassifier(n_estimators=140, max_depth=10, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample", n_jobs=1, random_state=RANDOM_STATE)),
        Candidate("hist_gradient", HistGradientBoostingClassifier(max_iter=140, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=12, l2_regularization=2.0, class_weight="balanced", random_state=RANDOM_STATE)),
    ]


def load_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["period_start"] = pd.to_datetime(df["period_start"])
    df["target_period_start"] = pd.to_datetime(df["target_period_start"])
    exact = df["target_period_start"].eq(df["period_start"] + pd.offsets.MonthBegin(1))
    available = df["target_t_plus_1_available"].eq(1) & df[TARGET].notna()
    df = df.loc[exact & available].copy()
    df[TARGET] = df[TARGET].astype(int)
    df["period_label"] = df["period_start"].dt.strftime("%Y-%m")

    # Same-origin spatial signals exclude the focal state and use month-t reports only.
    region_active = df.groupby(["period_start", "region"])["current_outbreak_flag"].transform("sum")
    region_cases = df.groupby(["period_start", "region"])["cholera_cases"].transform("sum")
    national_active = df.groupby("period_start")["current_outbreak_flag"].transform("sum")
    national_cases = df.groupby("period_start")["cholera_cases"].transform("sum")
    df["region_active_other_count"] = region_active - df["current_outbreak_flag"]
    df["region_cases_other_log1p"] = np.log1p((region_cases - df["cholera_cases"]).clip(lower=0))
    df["national_active_other_count"] = national_active - df["current_outbreak_flag"]
    df["national_cases_other_log1p"] = np.log1p((national_cases - df["cholera_cases"]).clip(lower=0))

    df = df.sort_values(["state", "period_start"]).reset_index(drop=True)
    df["case_change_log1p"] = df["current_cases_log1p"] - df["lag1_cases_log1p"]
    last_active = {}
    months_since = []
    for row in df.itertuples():
        previous = last_active.get(row.state)
        months_since.append(120.0 if previous is None else float((row.period_start.year - previous.year) * 12 + row.period_start.month - previous.month))
        if int(row.current_outbreak_flag) == 1:
            last_active[row.state] = row.period_start
    df["months_since_state_activity"] = np.minimum(months_since, 120.0)
    return df.sort_values(["period_start", "state"]).reset_index(drop=True)


def make_pipeline(estimator: object, numeric: list[str], categorical: list[str]) -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", RobustScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def select_threshold(y: np.ndarray, probability: np.ndarray, task: str, periods: int) -> float:
    best = None
    for threshold in np.linspace(0.05, 0.80, 151):
        pred = probability >= threshold
        recall = recall_score(y, pred, zero_division=0)
        precision = precision_score(y, pred, zero_division=0)
        f1 = f1_score(y, pred, zero_division=0)
        alerts_per_month = float(pred.sum()) / max(periods, 1)
        permitted = alerts_per_month <= (10 if task == "emergence" else 37)
        score = (permitted, recall >= 0.75, f1, precision, recall)
        if best is None or score > best[0]:
            best = (score, float(threshold))
    return best[1]


def metric_row(y: np.ndarray, probability: np.ndarray, threshold: float, task: str, model: str, period: str) -> dict:
    pred = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "task": task, "model": model, "period": period, "rows": len(y), "events": int(y.sum()), "threshold": threshold,
        "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
        "recall": recall_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, probability) if len(np.unique(y)) == 2 else np.nan,
        "average_precision": average_precision_score(y, probability) if y.sum() else np.nan,
        "brier": brier_score_loss(y, probability), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def rolling_task(frame: pd.DataFrame, task: str, min_train_periods: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    current = 0 if task == "emergence" else 1
    cohort = frame.loc[frame["current_outbreak_flag"].eq(current)].copy()
    numeric = [c for c in BASE_NUMERIC if c in cohort.columns and c != "current_outbreak_flag"]
    categorical = [c for c in CATEGORICAL if c in cohort.columns]
    features = numeric + categorical
    periods = sorted(cohort["period_start"].unique())
    rows, prediction_parts = [], []

    for candidate in candidates():
        history_y, history_p = [], []
        for index in range(min_train_periods, len(periods)):
            test_period = periods[index]
            train = cohort.loc[cohort["period_start"].isin(periods[:index])]
            test = cohort.loc[cohort["period_start"].eq(test_period)]
            if train[TARGET].nunique() < 2 or test.empty:
                continue
            pipeline = make_pipeline(candidate.estimator, numeric, categorical)
            pipeline.fit(train[features], train[TARGET])
            probability = pipeline.predict_proba(test[features])[:, 1]
            if len(history_y) >= 3:
                y_prior = np.concatenate(history_y)
                p_prior = np.concatenate(history_p)
                threshold = select_threshold(y_prior, p_prior, task, len(history_y))
                rows.append(metric_row(test[TARGET].to_numpy(), probability, threshold, task, candidate.name, pd.Timestamp(test_period).strftime("%Y-%m")))
                part = test[["state", "period_start", "target_period_start", TARGET]].copy()
                part["task"] = task; part["model"] = candidate.name; part["probability"] = probability
                part["threshold"] = threshold; part["prediction"] = (probability >= threshold).astype(int)
                prediction_parts.append(part)
            history_y.append(test[TARGET].to_numpy())
            history_p.append(probability)

    metrics = pd.DataFrame(rows)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    aggregate = []
    for model, group in predictions.groupby("model"):
        aggregate.append(metric_row(group[TARGET].to_numpy(), group["probability"].to_numpy(), 0.5, task, model, "pooled-ranking-only") | {
            "classification_note": "Pooled accuracy/F1 recomputed below from period-specific frozen thresholds",
        })
        idx = len(aggregate) - 1
        y = group[TARGET].to_numpy(); pred = group["prediction"].to_numpy()
        aggregate[idx].update({
            "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "recall": recall_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
        })
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        aggregate[idx].update({"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)})
    aggregate_df = pd.DataFrame(aggregate).sort_values(["f1", "average_precision"], ascending=False)
    champion = aggregate_df.iloc[0].to_dict()
    return metrics, predictions, {"features": features, "aggregate": aggregate_df.to_dict("records"), "champion": champion}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-train-periods", type=int, default=18)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_frame(args.input)
    summary = {"source": str(args.input), "rows": len(frame), "periods": frame["period_start"].nunique(), "exact_consecutive_only": True, "evaluation": "retrospective rolling-origin; thresholds use prior predictions only", "tasks": {}}
    for task in ["emergence", "persistence"]:
        metrics, predictions, task_summary = rolling_task(frame, task, args.min_train_periods)
        metrics.to_csv(args.output_dir / f"{task}_monthly_metrics.csv", index=False)
        predictions.to_csv(args.output_dir / f"{task}_rolling_predictions.csv", index=False)
        pd.DataFrame(task_summary["aggregate"]).to_csv(args.output_dir / f"{task}_aggregate_metrics.csv", index=False)
        summary["tasks"][task] = task_summary
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
