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
OUTPUT_DIR = PROJECT_ROOT / "modeling" / "high_burden_severity_active_2018_2025_enhanced"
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
    is_baseline: bool = False
    is_catboost: bool = False


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["period_start"] = pd.to_datetime(df["period_start"])
    df["high_burden"] = (df["cholera_cases"] >= HIGH_BURDEN_THRESHOLD).astype(int)

    # Safe engineered features: use only historical and contextual values, not current burden.
    df["log_population_density"] = np.log1p(df["population_density"].clip(lower=0))
    df["log_population_total"] = np.log1p(df["population_total"].clip(lower=0))
    df["temp_range_proxy"] = df["temp_max"] - df["temp_mean"]
    df["rainfall_recent_combo"] = df["rainfall_total"] + df["rainfall_lag1"]
    df["lag_case_momentum"] = df["lag1_cases_log1p"] - df["lag3_cases_log1p"]
    df["recent_outbreak_pressure"] = (
        df["lag1_outbreak"].fillna(0)
        + df["lag2_outbreak"].fillna(0)
        + df["lag3_outbreak"].fillna(0)
        + df["lag1_consecutive_outbreak_months"].fillna(0)
    )
    df["recent_burden_pressure"] = (
        df["rolling_3m_cases_log1p"].fillna(0)
        + 0.5 * df["rolling_6m_cases_log1p"].fillna(0)
        + df["state_prior_cases_log1p"].fillna(0)
    )
    df["prior_burden_x_poverty"] = df["state_prior_cases_log1p"].fillna(0) * df["poverty_rate_model"].fillna(0)
    df["wash_x_density"] = df["poor_wash_index"].fillna(0) * df["log_population_density"].fillna(0)
    df["rainfall_surface_combo"] = df["rainfall_total"].fillna(0) * df["surface_water_occurrence_mean"].fillna(0)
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
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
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
            ("numeric", Pipeline(steps=num_steps), numeric),
        ]
    )


def make_candidates(categorical: list[str], numeric: list[str], positive_weight: float) -> list[Candidate]:
    linear_pre = build_preprocessor(categorical, numeric, scale_numeric=True)
    tree_pre = build_preprocessor(categorical, numeric, scale_numeric=False)

    return [
        Candidate("month_majority_baseline", None, is_baseline=True),
        Candidate(
            "logistic_regression_balanced",
            Pipeline(
                [
                    ("pre", linear_pre),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=10000,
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
            "logistic_regression_weighted",
            Pipeline(
                [
                    ("pre", linear_pre),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=10000,
                            class_weight={0: 1.0, 1: positive_weight},
                            C=1.2,
                            solver="lbfgs",
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
        Candidate(
            "xgboost_weighted",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=700,
                            max_depth=4,
                            learning_rate=0.04,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            min_child_weight=1.5,
                            reg_lambda=2.0,
                            reg_alpha=0.25,
                            gamma=0.0,
                            scale_pos_weight=positive_weight,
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
            "xgboost_deeper",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=900,
                            max_depth=5,
                            learning_rate=0.03,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            min_child_weight=1.0,
                            reg_lambda=2.5,
                            reg_alpha=0.4,
                            gamma=0.05,
                            scale_pos_weight=positive_weight,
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
            "lightgbm_balanced",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        LGBMClassifier(
                            n_estimators=650,
                            max_depth=5,
                            num_leaves=24,
                            learning_rate=0.04,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            class_weight="balanced",
                            min_child_samples=10,
                            reg_lambda=1.5,
                            random_state=42,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
        ),
        Candidate(
            "lightgbm_weighted",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        LGBMClassifier(
                            n_estimators=800,
                            max_depth=6,
                            num_leaves=32,
                            learning_rate=0.035,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            class_weight={0: 1.0, 1: positive_weight},
                            min_child_samples=8,
                            reg_lambda=2.0,
                            random_state=42,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
        ),
        Candidate(
            "catboost_balanced",
            CatBoostClassifier(
                iterations=900,
                depth=6,
                learning_rate=0.035,
                l2_leaf_reg=4.0,
                loss_function="Logloss",
                eval_metric="Logloss",
                class_weights=[1.0, positive_weight],
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
            ),
            is_catboost=True,
        ),
        Candidate(
            "catboost_deeper",
            CatBoostClassifier(
                iterations=1100,
                depth=8,
                learning_rate=0.03,
                l2_leaf_reg=5.0,
                loss_function="Logloss",
                eval_metric="Logloss",
                class_weights=[1.0, positive_weight],
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
            ),
            is_catboost=True,
        ),
    ]


def baseline_proba(train: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
    month_rate = train.groupby("month")["high_burden"].mean()
    global_rate = float(train["high_burden"].mean())
    return eval_df["month"].map(month_rate).fillna(global_rate).to_numpy()


def fit_predict_proba(candidate: Candidate, train: pd.DataFrame, eval_df: pd.DataFrame, features: list[str], categorical: list[str]) -> np.ndarray:
    if candidate.is_baseline:
        return baseline_proba(train, eval_df)

    if candidate.is_catboost:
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


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    best = {"threshold": 0.5, "f1": -1.0}
    thresholds = np.unique(np.clip(scores, 0, 1))
    for threshold in thresholds:
        pred = (scores >= threshold).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best["f1"]:
            best = {"threshold": float(threshold), "f1": float(f1)}
    return best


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


def blend_probabilities(frames: list[np.ndarray], weights: list[float]) -> np.ndarray:
    stacked = np.vstack(frames)
    return np.average(stacked, axis=0, weights=weights)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = assign_split(load_data(INPUT_PATH))
    features, categorical, numeric = choose_feature_columns(df)

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()
    positive_weight = float((train["high_burden"] == 0).sum() / max((train["high_burden"] == 1).sum(), 1))

    split_counts = (
        df.groupby(["split", "high_burden"]).size().reset_index(name="rows").sort_values(["split", "high_burden"])
    )
    split_counts.to_csv(OUTPUT_DIR / "split_counts.csv", index=False)

    validation_rows = []
    val_score_map: dict[str, np.ndarray] = {}
    candidate_lookup = {c.name: c for c in make_candidates(categorical, numeric, positive_weight)}
    for candidate in candidate_lookup.values():
        val_scores = fit_predict_proba(candidate, train, validation, features, categorical)
        threshold_result = choose_threshold(validation["high_burden"].to_numpy(), val_scores)
        metrics = metric_dict(validation["high_burden"].to_numpy(), val_scores, threshold_result["threshold"])
        metrics["best_validation_f1_at_threshold"] = threshold_result["f1"]
        validation_rows.append({"model_name": candidate.name, "stage": "validation", **metrics})
        val_score_map[candidate.name] = val_scores

    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["average_precision", "balanced_accuracy", "f1"], ascending=False
    )

    # Weighted blend of top 3 validation models by average precision.
    top3 = validation_results.head(3).copy()
    top3_weights = top3["average_precision"].to_numpy()
    if top3_weights.sum() <= 0:
        top3_weights = np.ones(len(top3))
    blended_val = blend_probabilities([val_score_map[name] for name in top3["model_name"]], top3_weights)
    blended_threshold = choose_threshold(validation["high_burden"].to_numpy(), blended_val)
    blended_metrics = metric_dict(validation["high_burden"].to_numpy(), blended_val, blended_threshold["threshold"])
    blended_metrics["best_validation_f1_at_threshold"] = blended_threshold["f1"]
    validation_results = pd.concat(
        [
            validation_results,
            pd.DataFrame(
                [
                    {
                        "model_name": "weighted_top3_blend",
                        "stage": "validation",
                        **blended_metrics,
                    }
                ]
            ),
        ],
        ignore_index=True,
    ).sort_values(["average_precision", "balanced_accuracy", "f1"], ascending=False)
    validation_results.to_csv(OUTPUT_DIR / "validation_results.csv", index=False)

    best_model_name = validation_results.iloc[0]["model_name"]
    best_threshold = float(validation_results.iloc[0]["threshold"])

    train_val = pd.concat([train, validation], ignore_index=True)

    def fit_refit_scores(model_name: str, eval_df: pd.DataFrame) -> np.ndarray:
        if model_name == "weighted_top3_blend":
            frames = []
            weights = top3_weights
            for name in top3["model_name"]:
                refit_scores = fit_predict_proba(candidate_lookup[name], train_val, eval_df, features, categorical)
                frames.append(refit_scores)
            return blend_probabilities(frames, list(weights))
        return fit_predict_proba(candidate_lookup[model_name], train_val, eval_df, features, categorical)

    test_scores = fit_refit_scores(best_model_name, test)
    test_metrics = metric_dict(test["high_burden"].to_numpy(), test_scores, best_threshold)
    test_results = pd.DataFrame([{"model_name": best_model_name, "stage": "test", **test_metrics}])
    test_results.to_csv(OUTPUT_DIR / "test_results.csv", index=False)

    comparison_rows = []
    test_prediction_df = test[
        ["state", "region", "year", "month", "period_start", "cholera_cases", "incidence_per_100k", "high_burden"]
    ].copy()
    for model_name in list(candidate_lookup.keys()) + ["weighted_top3_blend"]:
        scores = fit_refit_scores(model_name, test)
        threshold = best_threshold if model_name == best_model_name else 0.5
        metrics = metric_dict(test["high_burden"].to_numpy(), scores, threshold)
        comparison_rows.append({"model_name": model_name, "stage": "test_refit", **metrics})
        if model_name == best_model_name:
            test_prediction_df["predicted_probability"] = scores
            test_prediction_df["predicted_high_burden"] = (scores >= best_threshold).astype(int)

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["average_precision", "balanced_accuracy", "f1"], ascending=False
    )
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    test_prediction_df.to_csv(OUTPUT_DIR / "best_model_test_predictions.csv", index=False)

    precision, recall, _ = precision_recall_curve(test["high_burden"], test_scores)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color="#2a9d8f", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Enhanced PR Curve: {best_model_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "precision_recall_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    plot_df = comparison.sort_values("average_precision", ascending=True)
    plt.barh(plot_df["model_name"], plot_df["average_precision"], color="#457b9d")
    plt.xlabel("Test Average Precision")
    plt.ylabel("Model")
    plt.title("Enhanced High-Burden Model Comparison")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison_average_precision.png", dpi=160)
    plt.close()

    summary = {
        "main_task": "enhanced high-burden severity detection among active state-months",
        "high_burden_threshold_cases": HIGH_BURDEN_THRESHOLD,
        "positive_weight_train": round(positive_weight, 6),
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
    (OUTPUT_DIR / "model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    readme_lines = [
        "# Enhanced High-Burden Severity Results",
        "",
        f"- Main task: `{summary['main_task']}`",
        f"- High-burden threshold: `{summary['high_burden_threshold_cases']}` cases",
        f"- Positive class weight in training: `{summary['positive_weight_train']}`",
        f"- Best validation model: `{summary['best_validation_model']}`",
        f"- Selected threshold: `{summary['selected_threshold']}`",
        f"- Test balanced accuracy: `{summary['test_balanced_accuracy']}`",
        f"- Test precision: `{summary['test_precision']}`",
        f"- Test recall: `{summary['test_recall']}`",
        f"- Test F1: `{summary['test_f1']}`",
        f"- Test average precision: `{summary['test_average_precision']}`",
        f"- Test ROC-AUC: `{summary['test_roc_auc']}`",
        "",
        "## Notes",
        "",
        "- This run adds engineered lag/climate/context features, stronger class-imbalance handling, tuned tree models, and a validation-weighted model blend.",
        "- Use these results, not plain accuracy alone, to judge severity detection performance.",
    ]
    (DOCS_DIR / "high_burden_model_results_ENHANCED_README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    print(OUTPUT_DIR)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
