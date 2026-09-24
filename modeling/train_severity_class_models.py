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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed_data" / "final" / "cholera_severity_active_2018_2025.csv"
OUTPUT_DIR = PROJECT_ROOT / "modeling" / "severity_class_active_2018_2025"
DOCS_DIR = PROJECT_ROOT / "docs" / "research_outputs" / "severity_paper"

TRAIN_END = pd.Timestamp("2022-12-01")
VALID_END = pd.Timestamp("2023-12-01")
TARGET = "burden_class"
TARGET_ORDER = ["low", "moderate", "high"]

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
}


@dataclass
class Candidate:
    name: str
    model: Any


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["period_start"] = pd.to_datetime(df["period_start"])
    return df[df[TARGET].isin(TARGET_ORDER)].copy()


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


def make_candidates(categorical: list[str], numeric: list[str], n_classes: int) -> list[Candidate]:
    linear_pre = build_preprocessor(categorical, numeric, scale_numeric=True)
    tree_pre = build_preprocessor(categorical, numeric, scale_numeric=False)

    return [
        Candidate("state_majority_class_baseline", None),
        Candidate("month_majority_class_baseline", None),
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
            "random_forest",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=500,
                            max_depth=10,
                            min_samples_leaf=2,
                            class_weight="balanced_subsample",
                            random_state=42,
                            n_jobs=-1,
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
                            objective="multi:softprob",
                            num_class=n_classes,
                            random_state=42,
                            n_jobs=4,
                            eval_metric="mlogloss",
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
                loss_function="MultiClass",
                eval_metric="MultiClass",
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
            ),
        ),
    ]


def fit_predict_baseline(name: str, train: pd.DataFrame, eval_df: pd.DataFrame, encoder: LabelEncoder) -> np.ndarray:
    if name == "state_majority_class_baseline":
        state_majority = (
            train.groupby("state")[TARGET]
            .agg(lambda s: s.value_counts().index[0])
            .to_dict()
        )
        global_majority = train[TARGET].value_counts().index[0]
        pred = eval_df["state"].map(state_majority).fillna(global_majority)
        return encoder.transform(pred)
    if name == "month_majority_class_baseline":
        month_majority = (
            train.groupby("month")[TARGET]
            .agg(lambda s: s.value_counts().index[0])
            .to_dict()
        )
        global_majority = train[TARGET].value_counts().index[0]
        pred = eval_df["month"].map(month_majority).fillna(global_majority)
        return encoder.transform(pred)
    raise ValueError(name)


def fit_predict(candidate: Candidate, train: pd.DataFrame, eval_df: pd.DataFrame, features: list[str], categorical: list[str], encoder: LabelEncoder) -> np.ndarray:
    if candidate.model is None:
        return fit_predict_baseline(candidate.name, train, eval_df, encoder)

    y_train = encoder.transform(train[TARGET])
    if candidate.name == "catboost":
        train_x = train[features].copy()
        eval_x = eval_df[features].copy()
        for col in categorical:
            train_x[col] = train_x[col].astype(str)
            eval_x[col] = eval_x[col].astype(str)
        cat_idx = [train_x.columns.get_loc(col) for col in categorical]
        candidate.model.fit(train_x, y_train, cat_features=cat_idx)
        return candidate.model.predict(eval_x).astype(int).reshape(-1)

    candidate.model.fit(train[features], y_train)
    return candidate.model.predict(eval_df[features])


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = assign_split(load_data(INPUT_PATH))
    features, categorical, numeric = choose_feature_columns(df)

    encoder = LabelEncoder()
    encoder.fit(TARGET_ORDER)

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()

    split_counts = (
        df.groupby(["split", TARGET]).size().reset_index(name="rows").sort_values(["split", TARGET])
    )
    split_counts.to_csv(OUTPUT_DIR / "severity_class_split_counts.csv", index=False)

    validation_rows = []
    candidates = make_candidates(categorical, numeric, len(TARGET_ORDER))
    candidate_map = {c.name: c for c in candidates}
    for candidate in candidates:
        preds = fit_predict(candidate, train, validation, features, categorical, encoder)
        metrics = score_predictions(encoder.transform(validation[TARGET]), preds)
        validation_rows.append({"model_name": candidate.name, "stage": "validation", **metrics})

    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["macro_f1", "balanced_accuracy", "weighted_f1"], ascending=False
    )
    validation_results.to_csv(OUTPUT_DIR / "severity_class_validation_results.csv", index=False)
    best_model_name = validation_results.iloc[0]["model_name"]

    best_candidate = candidate_map[best_model_name]
    train_val = pd.concat([train, validation], ignore_index=True)
    test_preds = fit_predict(best_candidate, train_val, test, features, categorical, encoder)
    y_test = encoder.transform(test[TARGET])
    test_metrics = score_predictions(y_test, test_preds)

    test_summary = pd.DataFrame([{"model_name": best_model_name, "stage": "test", **test_metrics}])
    test_summary.to_csv(OUTPUT_DIR / "severity_class_test_results.csv", index=False)

    comparison_rows = []
    for candidate in make_candidates(categorical, numeric, len(TARGET_ORDER)):
        preds = fit_predict(candidate, train_val, test, features, categorical, encoder)
        metrics = score_predictions(y_test, preds)
        comparison_rows.append({"model_name": candidate.name, "stage": "test_refit", **metrics})
    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["macro_f1", "balanced_accuracy", "weighted_f1"], ascending=False
    )
    comparison.to_csv(OUTPUT_DIR / "severity_class_model_comparison.csv", index=False)

    predicted_labels = encoder.inverse_transform(test_preds)
    prediction_frame = test[
        ["state", "region", "year", "month", "period_start", "cholera_cases", "incidence_per_100k", TARGET]
    ].copy()
    prediction_frame["predicted_burden_class"] = predicted_labels
    prediction_frame.to_csv(OUTPUT_DIR / "severity_class_best_model_test_predictions.csv", index=False)

    cm = confusion_matrix(test[TARGET], predicted_labels, labels=TARGET_ORDER)
    cm_df = pd.DataFrame(cm, index=[f"actual_{c}" for c in TARGET_ORDER], columns=[f"pred_{c}" for c in TARGET_ORDER])
    cm_df.to_csv(OUTPUT_DIR / "severity_class_confusion_matrix.csv")

    report = classification_report(test[TARGET], predicted_labels, labels=TARGET_ORDER, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(OUTPUT_DIR / "severity_class_classification_report.csv")

    plt.figure(figsize=(7, 5))
    plot_df = comparison.sort_values("macro_f1", ascending=True)
    plt.barh(plot_df["model_name"], plot_df["macro_f1"], color="#2a9d8f")
    plt.xlabel("Test macro F1")
    plt.ylabel("Model")
    plt.title("Severity Class Model Comparison")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "severity_class_model_comparison_macro_f1.png", dpi=160)
    plt.close()

    summary = {
        "main_task": "severity class classification among active state-months",
        "classes": TARGET_ORDER,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "feature_count": int(len(features)),
        "best_validation_model": best_model_name,
        "best_validation_macro_f1": round(float(validation_results.iloc[0]["macro_f1"]), 6),
        "test_accuracy": round(float(test_metrics["accuracy"]), 6),
        "test_balanced_accuracy": round(float(test_metrics["balanced_accuracy"]), 6),
        "test_macro_f1": round(float(test_metrics["macro_f1"]), 6),
        "test_weighted_f1": round(float(test_metrics["weighted_f1"]), 6),
    }
    (OUTPUT_DIR / "severity_class_model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    readme_lines = [
        "# Severity Class Results",
        "",
        f"- Main task: `{summary['main_task']}`",
        f"- Best validation model: `{summary['best_validation_model']}`",
        f"- Test accuracy: `{summary['test_accuracy']}`",
        f"- Test balanced accuracy: `{summary['test_balanced_accuracy']}`",
        f"- Test macro F1: `{summary['test_macro_f1']}`",
        f"- Test weighted F1: `{summary['test_weighted_f1']}`",
        "",
        "## Interpretation",
        "",
        "- This is a coarser but more stable severity target than exact case-count regression.",
        "- If these class-based results are materially stronger than the regression results, the paper should emphasize severity classes as the main modeling task and retain burden regression as secondary.",
    ]
    (DOCS_DIR / "severity_class_model_results_README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    print(OUTPUT_DIR)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
