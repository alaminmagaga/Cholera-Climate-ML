from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed_data" / "final" / "cholera_severity_active_2018_2025.csv"
OUTPUT_DIR = PROJECT_ROOT / "modeling" / "high_burden_severity_active_2018_2025"
DOCS_DIR = PROJECT_ROOT / "docs" / "research_outputs" / "severity_paper"

TRAIN_END = pd.Timestamp("2022-12-01")
VALID_END = pd.Timestamp("2023-12-01")
HIGH_BURDEN_THRESHOLD = 100

LEAKAGE_COLUMNS = {
    "cholera_cases",
    "log1p_cases",
    "incidence_per_100k",
    "incidence_per_100k_log1p",
    "current_cases_log1p",
    "current_outbreak_flag",
    "outbreak_binary",
    "target_period_start",
    "outbreak_binary_t_plus_1",
    "cholera_cases_t_plus_1",
    "target_t_plus_1_available",
    "forecast_horizon_months",
    "period_label",
    "target_period_label",
    "modeling_cohort",
    "poverty_imputation_strategy",
    "burden_class",
    "period_start",
    "high_burden",
}


@dataclass
class Candidate:
    name: str
    model: Any


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["period_start"] = pd.to_datetime(df["period_start"])
    df["high_burden"] = (df["cholera_cases"] >= HIGH_BURDEN_THRESHOLD).astype(int)
    return df


def assign_split(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["split"] = np.where(
        out["period_start"] <= TRAIN_END,
        "train",
        np.where(out["period_start"] <= VALID_END, "validation", "test"),
    )
    return out


def choose_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    categorical = ["state", "region"]
    numeric = [
        c
        for c in df.columns
        if c not in LEAKAGE_COLUMNS and c not in categorical and pd.api.types.is_numeric_dtype(df[c])
    ]
    return categorical + numeric, categorical, numeric


def build_preprocessor(categorical: list[str], numeric: list[str], scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
            ("numeric", Pipeline(steps=numeric_steps), numeric),
        ]
    )


def make_candidates(categorical: list[str], numeric: list[str]) -> list[Candidate]:
    linear_pre = build_preprocessor(categorical, numeric, scale_numeric=True)
    tree_pre = build_preprocessor(categorical, numeric, scale_numeric=False)
    return [
        Candidate("month_majority_baseline", None),
        Candidate(
            "logistic_regression",
            Pipeline(
                [
                    ("pre", linear_pre),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=8000,
                            class_weight="balanced",
                            C=0.8,
                            solver="lbfgs",
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
        Candidate(
            "xgboost",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=500,
                            max_depth=4,
                            learning_rate=0.05,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            min_child_weight=2.0,
                            reg_lambda=1.5,
                            objective="binary:logistic",
                            random_state=42,
                            n_jobs=4,
                            eval_metric="logloss",
                        ),
                    ),
                ]
            ),
        ),
        Candidate(
            "lightgbm",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        LGBMClassifier(
                            n_estimators=450,
                            max_depth=5,
                            num_leaves=24,
                            learning_rate=0.05,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            class_weight="balanced",
                            random_state=42,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
        ),
        Candidate(
            "catboost",
            CatBoostClassifier(
                iterations=700,
                depth=6,
                learning_rate=0.04,
                l2_leaf_reg=4.0,
                loss_function="Logloss",
                eval_metric="Logloss",
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
            ),
        ),
    ]


def baseline_proba(train: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
    month_rate = train.groupby("month")["high_burden"].mean()
    global_rate = float(train["high_burden"].mean())
    return eval_df["month"].map(month_rate).fillna(global_rate).to_numpy()


def fit_predict_proba(candidate: Candidate, train: pd.DataFrame, eval_df: pd.DataFrame, features: list[str], categorical: list[str]) -> np.ndarray:
    if candidate.model is None:
        return baseline_proba(train, eval_df)

    if candidate.name == "catboost":
        train_x = train[features].copy()
        eval_x = eval_df[features].copy()
        for col in categorical:
            train_x[col] = train_x[col].astype(str)
            eval_x[col] = eval_x[col].astype(str)
        cat_idx = [train_x.columns.get_loc(col) for col in categorical]
        candidate.model.fit(train_x, train["high_burden"], cat_features=cat_idx)
        return candidate.model.predict_proba(eval_x)[:, 1]

    candidate.model.fit(train[features], train["high_burden"])
    return candidate.model.predict_proba(eval_df[features])[:, 1]


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.unique(np.clip(scores, 0, 1)):
        pred = (scores >= threshold).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_threshold = float(threshold)
            best_f1 = float(f1)
    return best_threshold, best_f1


def metric_dict(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = assign_split(load_data(INPUT_PATH))
    features, categorical, numeric = choose_feature_columns(df)

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()

    split_counts = (
        df.groupby(["split", "high_burden"]).size().reset_index(name="rows").sort_values(["split", "high_burden"])
    )
    split_counts.to_csv(OUTPUT_DIR / "high_burden_split_counts.csv", index=False)

    validation_rows = []
    candidate_scores: dict[str, tuple[np.ndarray, float]] = {}
    for candidate in make_candidates(categorical, numeric):
        val_scores = fit_predict_proba(candidate, train, validation, features, categorical)
        threshold, best_val_f1 = choose_threshold(validation["high_burden"].to_numpy(), val_scores)
        metrics = metric_dict(validation["high_burden"].to_numpy(), val_scores, threshold)
        metrics["best_validation_f1_at_threshold"] = best_val_f1
        validation_rows.append({"model_name": candidate.name, "stage": "validation", **metrics})
        candidate_scores[candidate.name] = (val_scores, threshold)

    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["average_precision", "balanced_accuracy", "f1"], ascending=False
    )
    validation_results.to_csv(OUTPUT_DIR / "high_burden_validation_results.csv", index=False)
    best_model_name = validation_results.iloc[0]["model_name"]
    best_threshold = float(validation_results.iloc[0]["threshold"])

    train_val = pd.concat([train, validation], ignore_index=True)
    candidate_lookup = {c.name: c for c in make_candidates(categorical, numeric)}
    best_candidate = candidate_lookup[best_model_name]
    test_scores = fit_predict_proba(best_candidate, train_val, test, features, categorical)
    test_metrics = metric_dict(test["high_burden"].to_numpy(), test_scores, best_threshold)

    test_results = pd.DataFrame([{"model_name": best_model_name, "stage": "test", **test_metrics}])
    test_results.to_csv(OUTPUT_DIR / "high_burden_test_results.csv", index=False)

    comparison_rows = []
    test_prediction_df = test[
        ["state", "region", "year", "month", "period_start", "cholera_cases", "incidence_per_100k", "high_burden"]
    ].copy()

    for candidate in make_candidates(categorical, numeric):
        scores = fit_predict_proba(candidate, train_val, test, features, categorical)
        threshold = best_threshold if candidate.name == best_model_name else 0.5
        metrics = metric_dict(test["high_burden"].to_numpy(), scores, threshold)
        comparison_rows.append({"model_name": candidate.name, "stage": "test_refit", **metrics})
        if candidate.name == best_model_name:
            test_prediction_df["predicted_probability"] = scores
            test_prediction_df["predicted_high_burden"] = (scores >= best_threshold).astype(int)

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["average_precision", "balanced_accuracy", "f1"], ascending=False
    )
    comparison.to_csv(OUTPUT_DIR / "high_burden_model_comparison.csv", index=False)
    test_prediction_df.to_csv(OUTPUT_DIR / "high_burden_best_model_test_predictions.csv", index=False)

    precision, recall, _ = precision_recall_curve(test["high_burden"], test_scores)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color="#2a9d8f", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve: {best_model_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "high_burden_precision_recall_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    plot_df = comparison.sort_values("average_precision", ascending=True)
    plt.barh(plot_df["model_name"], plot_df["average_precision"], color="#457b9d")
    plt.xlabel("Test Average Precision")
    plt.ylabel("Model")
    plt.title("High-Burden Severity Detection Model Comparison")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "high_burden_model_comparison_ap.png", dpi=160)
    plt.close()

    summary = {
        "main_task": "high-burden severity detection among active state-months",
        "high_burden_threshold_cases": HIGH_BURDEN_THRESHOLD,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "feature_count": int(len(features)),
        "best_validation_model": best_model_name,
        "selected_threshold": round(best_threshold, 6),
        "validation_average_precision": round(float(validation_results.iloc[0]["average_precision"]), 6),
        "test_accuracy": round(float(test_metrics["accuracy"]), 6),
        "test_balanced_accuracy": round(float(test_metrics["balanced_accuracy"]), 6),
        "test_precision": round(float(test_metrics["precision"]), 6),
        "test_recall": round(float(test_metrics["recall"]), 6),
        "test_f1": round(float(test_metrics["f1"]), 6),
        "test_average_precision": round(float(test_metrics["average_precision"]), 6),
        "test_roc_auc": round(float(test_metrics["roc_auc"]), 6),
    }
    (OUTPUT_DIR / "high_burden_model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    readme_lines = [
        "# High-Burden Severity Results",
        "",
        f"- Main task: `{summary['main_task']}`",
        f"- High-burden threshold: `{summary['high_burden_threshold_cases']}` reported cases",
        f"- Best validation model: `{summary['best_validation_model']}`",
        f"- Selected decision threshold: `{summary['selected_threshold']}`",
        f"- Test balanced accuracy: `{summary['test_balanced_accuracy']}`",
        f"- Test precision: `{summary['test_precision']}`",
        f"- Test recall: `{summary['test_recall']}`",
        f"- Test F1: `{summary['test_f1']}`",
        f"- Test average precision: `{summary['test_average_precision']}`",
        f"- Test ROC-AUC: `{summary['test_roc_auc']}`",
        "",
        "## Interpretation",
        "",
        "- This is the strongest severity formulation currently implemented.",
        "- It is more stable than exact burden regression and more operationally interpretable than weak count prediction on held-out future periods.",
        "- If this formulation remains the strongest after further tuning, the severity paper should emphasize severe-burden detection as the primary predictive task and retain burden regression as secondary.",
    ]
    (DOCS_DIR / "high_burden_model_results_README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    print(OUTPUT_DIR)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
