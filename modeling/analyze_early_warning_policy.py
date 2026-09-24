from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
PREDICTION_DIR = ROOT / "modeling/primary_2018_2025_ensemble"
FEATURES = ROOT / "data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_temporal_features.csv"
OUTPUT_DIR = ROOT / "modeling/early_warning_policy_study"
FINAL_AUDIT_PERIOD = "2025-02"
THRESHOLDS = np.round(np.arange(0.005, 0.505, 0.005), 3)
ALERT_BUDGETS = [3, 5, 8, 10, 12, 15]


def safe_metric(function, y, prediction, **kwargs):
    return float(function(y, prediction, **kwargs)) if len(y) else None


def load_predictions() -> tuple[pd.DataFrame, list[str]]:
    merged = None
    models = []
    for path in sorted(PREDICTION_DIR.glob("*test_predictions.csv")):
        name = path.name.replace("_test_predictions.csv", "")
        frame = pd.read_csv(path)[["state", "period_label", "outbreak_binary_t_plus_1", "predicted_probability"]]
        frame = frame.rename(columns={"predicted_probability": name})
        merged = frame if merged is None else merged.merge(frame.drop(columns="outbreak_binary_t_plus_1"), on=["state", "period_label"], validate="one_to_one")
        models.append(name)
    features = pd.read_csv(FEATURES)
    features["period_label"] = features["year"].astype(str) + "-" + features["month"].astype(str).str.zfill(2)
    merged = merged.merge(features[["state", "period_label", "current_outbreak_flag", "region"]], on=["state", "period_label"], validate="one_to_one")
    merged["mean_probability_ensemble"] = merged[models].mean(axis=1)
    models.append("mean_probability_ensemble")
    merged["outbreak_binary_t_plus_1"] = merged["outbreak_binary_t_plus_1"].astype(int)
    return merged, models


def probability_metrics(frame: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for split, subset in [("development", frame[frame.period_label != FINAL_AUDIT_PERIOD]), ("locked_audit", frame[frame.period_label == FINAL_AUDIT_PERIOD]), ("all_oos", frame)]:
        y = subset["outbreak_binary_t_plus_1"]
        for model in models:
            p = subset[model]
            rows.append({
                "split": split, "model": model, "rows": len(subset), "events": int(y.sum()),
                "roc_auc": safe_metric(roc_auc_score, y, p), "average_precision": safe_metric(average_precision_score, y, p),
                "brier_score": safe_metric(brier_score_loss, y, p),
            })
    return pd.DataFrame(rows)


def threshold_study(frame: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for split, subset in [("development", frame[frame.period_label != FINAL_AUDIT_PERIOD]), ("locked_audit", frame[frame.period_label == FINAL_AUDIT_PERIOD])]:
        y = subset["outbreak_binary_t_plus_1"]
        months = subset["period_label"].nunique()
        for model in models:
            for threshold in THRESHOLDS:
                predicted = subset[model] >= threshold
                tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
                rows.append({
                    "split": split, "model": model, "threshold": float(threshold), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                    "recall": safe_metric(recall_score, y, predicted, zero_division=0),
                    "precision": safe_metric(precision_score, y, predicted, zero_division=0),
                    "f1": safe_metric(f1_score, y, predicted, zero_division=0),
                    "f2": safe_metric(fbeta_score, y, predicted, beta=2, zero_division=0),
                    "alerts_per_month": float(predicted.sum() / months), "alert_fraction": float(predicted.mean()),
                })
    return pd.DataFrame(rows)


def budget_study(frame: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    inactive = frame[frame["current_outbreak_flag"] == 0].copy()
    rows = []
    for split, subset in [("development", inactive[inactive.period_label != FINAL_AUDIT_PERIOD]), ("locked_audit", inactive[inactive.period_label == FINAL_AUDIT_PERIOD])]:
        for model in models:
            for budget in ALERT_BUDGETS:
                selected_parts = []
                for _, month in subset.groupby("period_label"):
                    selected_parts.append(month.nlargest(min(budget, len(month)), model))
                selected = pd.concat(selected_parts)
                events = int(subset["outbreak_binary_t_plus_1"].sum())
                detected = int(selected["outbreak_binary_t_plus_1"].sum())
                rows.append({
                    "split": split, "model": model, "monthly_watch_budget": budget,
                    "emergence_events": events, "emergence_detected": detected,
                    "emergence_recall": detected / events if events else None,
                    "watch_precision": detected / len(selected) if len(selected) else None,
                    "watches_per_month": len(selected) / subset["period_label"].nunique(),
                })
    return pd.DataFrame(rows)


def subgroup_metrics(frame: pd.DataFrame, model: str, budget: int) -> pd.DataFrame:
    rows = []
    for period, month in frame.groupby("period_label"):
        inactive = month[month.current_outbreak_flag == 0]
        selected_states = set(inactive.nlargest(min(budget, len(inactive)), model)["state"])
        predicted = month["state"].isin(selected_states) | month["current_outbreak_flag"].eq(1)
        y = month["outbreak_binary_t_plus_1"]
        rows.append({
            "period": period, "events": int(y.sum()), "signals": int(predicted.sum()),
            "recall": safe_metric(recall_score, y, predicted, zero_division=0),
            "precision": safe_metric(precision_score, y, predicted, zero_division=0),
            "false_negatives": int(((y == 1) & ~predicted).sum()), "false_positives": int(((y == 0) & predicted).sum()),
        })
    return pd.DataFrame(rows)


def select_policy(probability: pd.DataFrame, budgets: pd.DataFrame) -> dict:
    development = budgets[(budgets.split == "development") & (budgets.monthly_watch_budget == 10)].copy()
    development = development.sort_values(["emergence_recall", "watch_precision"], ascending=False)
    chosen = development.iloc[0]
    audit = budgets[(budgets.split == "locked_audit") & (budgets.model == chosen.model) & (budgets.monthly_watch_budget == 10)].iloc[0]
    probability_row = probability[(probability.split == "locked_audit") & (probability.model == chosen.model)].iloc[0]
    return {
        "version": "research-two-track-policy-v2",
        "status": "candidate-for-shadow-validation",
        "persistence_track": "States with current reported activity remain under active surveillance; this is not counted as a novel model warning.",
        "emergence_track": {"model": chosen.model, "monthly_watch_budget": 10, "selection": "Top-ranked inactive states per month"},
        "development": {"emergence_recall": chosen.emergence_recall, "watch_precision": chosen.watch_precision},
        "locked_audit": {"emergence_recall": audit.emergence_recall, "watch_precision": audit.watch_precision, "roc_auc": probability_row.roc_auc, "average_precision": probability_row.average_precision},
        "decision": "Do not promote to operational use. Discrimination for new emergence is weak and requires improved surveillance, spatial spillover features, and prospective validation.",
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame, models = load_predictions()
    probabilities = probability_metrics(frame, models)
    thresholds = threshold_study(frame, models)
    budgets = budget_study(frame, models)
    policy = select_policy(probabilities, budgets)
    monthly = subgroup_metrics(frame, policy["emergence_track"]["model"], policy["emergence_track"]["monthly_watch_budget"])

    probabilities.to_csv(OUTPUT_DIR / "probability_metrics.csv", index=False)
    thresholds.to_csv(OUTPUT_DIR / "threshold_sweep.csv", index=False)
    budgets.to_csv(OUTPUT_DIR / "alert_budget_study.csv", index=False)
    monthly.to_csv(OUTPUT_DIR / "monthly_policy_metrics.csv", index=False)
    summary = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(), "final_audit_period": FINAL_AUDIT_PERIOD,
        "candidate_models": len(models), "out_of_sample_rows": len(frame), "out_of_sample_months": frame.period_label.nunique(),
        "policy": policy,
        "current_0_5_cutoff": thresholds[(thresholds.split == "locked_audit") & (thresholds.model == "cat_depth8_lr0_03") & (thresholds.threshold == 0.5)].iloc[0].to_dict(),
        "monthly_metrics": monthly.to_dict(orient="records"),
        "recommendations": [
            "Separate persistence surveillance from emergence prediction.",
            "Use alert-budgeted ranking for research triage instead of an uncalibrated universal cutoff.",
            "Add spatial-neighbour activity, displacement/flood exposure, reporting-delay and laboratory-confirmation features.",
            "Evaluate probability calibration only on pre-test temporal folds.",
            "Do not use GAN/SMOTE synthetic state-months as primary evidence; if tested, generate within training folds only and require improvement on untouched real months.",
            "Collect prospective forecasts and outcomes before operational promotion.",
        ],
    }
    (OUTPUT_DIR / "study_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(OUTPUT_DIR), "policy": policy}, indent=2))


if __name__ == "__main__":
    main()
