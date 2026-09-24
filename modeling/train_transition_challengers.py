from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, fbeta_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from modeling.model_components import SigmoidCalibrator


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_temporal_features.csv"
OUTPUT_DIR = ROOT / "modeling/transition_challengers"
MODEL_DIR = ROOT / "Models/transition_challengers"
TARGET = "outbreak_binary_t_plus_1"
DEVELOPMENT_START = "2024-02"
AUDIT_PERIOD = "2025-02"
RANDOM_STATE = 42

BASE_NUMERIC = [
    "rainfall_total", "rainfall_anomaly", "rainfall_lag1", "temp_mean", "temp_max", "humidity_proxy",
    "improved_water_access", "improved_sanitation_access", "population_total", "population_density",
    "poverty_rate_model", "poverty_rate_missing_flag", "surface_water_occurrence_mean",
    "seasonal_water_fraction", "maximum_water_extent_fraction", "month_sin", "month_cos",
    "current_cases_log1p", "lag1_outbreak", "lag2_outbreak", "lag3_outbreak", "lag1_cases_log1p",
    "lag2_cases_log1p", "lag3_cases_log1p", "rolling_3m_cases_log1p", "rolling_6m_cases_log1p",
    "rolling_3m_outbreak_sum", "rolling_6m_outbreak_sum", "state_prior_outbreak_rate",
    "state_prior_cases_log1p", "rainfall_x_poverty", "humidity_x_surface_water", "temp_x_rainfall",
    "poor_wash_index", "lag1_cases_per_100k_log1p", "lag1_consecutive_outbreak_months",
    "region_active_other_count", "region_cases_other_log1p", "national_active_other_count",
    "national_cases_other_log1p", "dynamic_missing_fraction",
]
CATEGORICAL = ["region", "state"]


@dataclass(frozen=True)
class Candidate:
    name: str
    estimator: object


def load_data() -> pd.DataFrame:
    frame = pd.read_csv(INPUT)
    frame = frame[(frame["target_t_plus_1_available"] == 1) & frame[TARGET].notna()].copy()
    frame["period_start"] = pd.to_datetime(frame["period_start"])
    frame["period_label"] = frame["period_start"].dt.strftime("%Y-%m")
    frame[TARGET] = frame[TARGET].astype(int)

    region_active = frame.groupby(["period_label", "region"])["current_outbreak_flag"].transform("sum")
    region_cases = frame.groupby(["period_label", "region"])["cholera_cases"].transform("sum")
    national_active = frame.groupby("period_label")["current_outbreak_flag"].transform("sum")
    national_cases = frame.groupby("period_label")["cholera_cases"].transform("sum")
    frame["region_active_other_count"] = region_active - frame["current_outbreak_flag"]
    frame["region_cases_other_log1p"] = np.log1p((region_cases - frame["cholera_cases"]).clip(lower=0))
    frame["national_active_other_count"] = national_active - frame["current_outbreak_flag"]
    frame["national_cases_other_log1p"] = np.log1p((national_cases - frame["cholera_cases"]).clip(lower=0))
    dynamic = ["rainfall_total", "rainfall_anomaly", "temp_mean", "humidity_proxy", "cholera_cases"]
    frame["dynamic_missing_fraction"] = frame[dynamic].isna().mean(axis=1)
    return frame.sort_values(["period_start", "state"]).reset_index(drop=True)


def build_pipeline(estimator, numeric, categorical) -> Pipeline:
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", RobustScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ], remainder="drop")
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def candidates() -> list[Candidate]:
    return [
        Candidate("weighted_logistic", LogisticRegression(class_weight="balanced", C=0.5, max_iter=2500, solver="liblinear", random_state=RANDOM_STATE)),
        Candidate("balanced_random_forest", RandomForestClassifier(n_estimators=220, max_depth=10, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=1, random_state=RANDOM_STATE)),
        Candidate("weighted_hist_gradient", HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=2.0, class_weight="balanced", random_state=RANDOM_STATE)),
        Candidate("balanced_catboost", CatBoostClassifier(iterations=180, depth=6, learning_rate=0.05, l2_leaf_reg=5.0, auto_class_weights="Balanced", loss_function="Logloss", verbose=False, allow_writing_files=False, random_seed=RANDOM_STATE, thread_count=1)),
    ]


def expanding_oof(frame: pd.DataFrame, candidate: Candidate, features: list[str], numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    periods = sorted(frame["period_label"].unique())
    start = max(6, len(periods) - 8)
    parts = []
    for index in range(start, len(periods)):
        validation_period = periods[index]
        train = frame[frame.period_label.isin(periods[:index])]
        validation = frame[frame.period_label == validation_period]
        if train[TARGET].nunique() < 2 or validation.empty:
            continue
        pipeline = build_pipeline(candidate.estimator, numeric, categorical)
        pipeline.fit(train[features], train[TARGET])
        part = validation[["state", "region", "period_label", TARGET]].copy()
        part["raw_probability"] = pipeline.predict_proba(validation[features])[:, 1]
        parts.append(part)
    if not parts:
        raise RuntimeError(f"No OOF predictions for {candidate.name}")
    return pd.concat(parts, ignore_index=True)


def choose_threshold(oof: pd.DataFrame, task: str) -> tuple[float, pd.DataFrame]:
    rows = []
    months = oof.period_label.nunique()
    for threshold in np.round(np.arange(0.02, 0.82, 0.01), 2):
        predicted = oof.calibrated_probability >= threshold
        recall = recall_score(oof[TARGET], predicted, zero_division=0)
        precision = precision_score(oof[TARGET], predicted, zero_division=0)
        alerts = predicted.sum() / months
        f2 = fbeta_score(oof[TARGET], predicted, beta=2, zero_division=0)
        permitted = alerts <= 10 if task == "emergence" else True
        rows.append({"threshold": threshold, "recall": recall, "precision": precision, "f2": f2, "alerts_per_month": alerts, "permitted": permitted})
    sweep = pd.DataFrame(rows)
    eligible = sweep[sweep.permitted]
    chosen = (eligible if not eligible.empty else sweep).sort_values(["f2", "recall", "precision"], ascending=False).iloc[0]
    return float(chosen.threshold), sweep


def metrics(frame: pd.DataFrame, probability: np.ndarray, threshold: float, split: str, task: str, model: str) -> dict:
    y = frame[TARGET].to_numpy(dtype=int)
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "task": task, "model": model, "split": split, "rows": len(frame), "events": int(y.sum()), "threshold": threshold,
        "recall": recall_score(y, predicted, zero_division=0), "precision": precision_score(y, predicted, zero_division=0),
        "f2": fbeta_score(y, predicted, beta=2, zero_division=0), "roc_auc": roc_auc_score(y, probability) if len(np.unique(y)) == 2 else None,
        "average_precision": average_precision_score(y, probability), "brier_score": brier_score_loss(y, probability),
        "alerts": int(predicted.sum()), "alerts_per_month": predicted.sum() / frame.period_label.nunique(),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def train_task(all_data: pd.DataFrame, task: str) -> tuple[dict, list[dict]]:
    cohort_value = 0 if task == "emergence" else 1
    cohort = all_data[all_data.current_outbreak_flag == cohort_value].copy()
    train = cohort[cohort.period_label < DEVELOPMENT_START]
    development = cohort[(cohort.period_label >= DEVELOPMENT_START) & (cohort.period_label < AUDIT_PERIOD)]
    audit = cohort[cohort.period_label == AUDIT_PERIOD]
    numeric = [column for column in BASE_NUMERIC if column in cohort.columns]
    categorical = [column for column in CATEGORICAL if column in cohort.columns]
    features = numeric + categorical
    results, fitted = [], {}

    task_dir = OUTPUT_DIR / task
    task_dir.mkdir(parents=True, exist_ok=True)
    for candidate in candidates():
        oof = expanding_oof(train, candidate, features, numeric, categorical)
        calibrator = SigmoidCalibrator().fit(oof.raw_probability, oof[TARGET])
        oof["calibrated_probability"] = calibrator.predict(oof.raw_probability)
        threshold, sweep = choose_threshold(oof, task)
        pipeline = build_pipeline(candidate.estimator, numeric, categorical)
        pipeline.fit(train[features], train[TARGET])
        development_probability = calibrator.predict(pipeline.predict_proba(development[features])[:, 1])
        result = metrics(development, development_probability, threshold, "development", task, candidate.name)
        result["oof_rows"] = len(oof); result["oof_periods"] = oof.period_label.nunique()
        results.append(result)
        sweep.to_csv(task_dir / f"{candidate.name}_threshold_sweep.csv", index=False)
        fitted[candidate.name] = (pipeline, calibrator, threshold)

    result_frame = pd.DataFrame(results)
    feasible = result_frame[result_frame.alerts_per_month <= (10 if task == "emergence" else 37)]
    eligible = feasible if not feasible.empty else result_frame
    near_best = eligible[eligible.f2 >= eligible.f2.max() - 0.02]
    champion_row = near_best.sort_values(["average_precision", "f2", "recall"], ascending=False).iloc[0]
    champion_name = champion_row.model

    final_train = cohort[cohort.period_label < AUDIT_PERIOD]
    audit_comparison = []
    champion_bundle = None
    audit_probability = None
    audit_metrics = None
    for final_spec in candidates():
        final_pipeline = build_pipeline(final_spec.estimator, numeric, categorical)
        final_pipeline.fit(final_train[features], final_train[TARGET])
        _, calibrator, threshold = fitted[final_spec.name]
        probability = calibrator.predict(final_pipeline.predict_proba(audit[features])[:, 1])
        candidate_audit = metrics(audit, probability, threshold, "locked_audit", task, final_spec.name)
        audit_comparison.append(candidate_audit)
        if final_spec.name == champion_name:
            champion_bundle = (final_pipeline, calibrator, threshold)
            audit_probability = probability
            audit_metrics = candidate_audit
    pd.DataFrame(audit_comparison).to_csv(task_dir / "locked_audit_model_comparison.csv", index=False)
    final_pipeline, calibrator, threshold = champion_bundle
    predictions = audit[["state", "region", "period_label", TARGET, "current_outbreak_flag"]].copy()
    predictions["probability"] = audit_probability
    predictions["predicted"] = (audit_probability >= threshold).astype(int)
    predictions.to_csv(task_dir / "locked_audit_predictions.csv", index=False)
    result_frame.to_csv(task_dir / "development_model_comparison.csv", index=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {"task": task, "model_name": champion_name, "pipeline": final_pipeline, "calibrator": calibrator, "threshold": threshold, "features": features, "training_period_end": final_train.period_label.max(), "audit_period": AUDIT_PERIOD}
    artifact_path = MODEL_DIR / f"{task}_champion.joblib"
    joblib.dump(artifact, artifact_path)
    baseline_probability = np.ones(len(audit)) if task == "persistence" else np.zeros(len(audit))
    baseline_threshold = 0.5
    baseline = metrics(audit, baseline_probability, baseline_threshold, "locked_audit_baseline", task, "monitor_all_active" if task == "persistence" else "no_emergence_warning")
    summary = {"task": task, "champion": champion_name, "threshold": threshold, "artifact": str(artifact_path), "development": champion_row.to_dict(), "locked_audit": audit_metrics, "locked_audit_baseline": baseline, "audit_all_challengers": audit_comparison, "cohort_rows": len(cohort), "cohort_events": int(cohort[TARGET].sum())}
    return summary, results + audit_comparison + [baseline]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    summaries, all_metrics = {}, []
    for task in ["emergence", "persistence"]:
        summary, task_metrics = train_task(data, task)
        summaries[task] = summary
        all_metrics.extend(task_metrics)
    pd.DataFrame(all_metrics).to_csv(OUTPUT_DIR / "all_metrics.csv", index=False)
    manifest = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(), "source": str(INPUT), "development_start": DEVELOPMENT_START,
        "locked_audit_period": AUDIT_PERIOD, "temporal_integrity": "All model selection and threshold tuning precede the locked audit month.",
        "summaries": summaries,
    }
    (OUTPUT_DIR / "training_summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
