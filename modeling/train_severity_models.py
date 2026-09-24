from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed_data" / "final" / "cholera_severity_active_2018_2025.csv"
OUTPUT_DIR = PROJECT_ROOT / "modeling" / "severity_active_2018_2025"
DOCS_DIR = PROJECT_ROOT / "docs" / "research_outputs" / "severity_paper"

TRAIN_END = pd.Timestamp("2022-12-01")
VALID_END = pd.Timestamp("2023-12-01")

TARGET = "log1p_cases"
ORIGINAL_TARGET = "cholera_cases"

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
    exclude = set(LEAKAGE_COLUMNS)
    categorical = ["state", "region"]
    numeric = [
        c
        for c in df.columns
        if c not in exclude and c not in categorical and pd.api.types.is_numeric_dtype(df[c])
    ]
    features = categorical + numeric
    return features, categorical, numeric


def build_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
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
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
        ]
    )


def build_tree_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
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
            ("numeric", SimpleImputer(strategy="median"), numeric),
        ]
    )


def metric_dict(y_true_log: np.ndarray, y_pred_log: np.ndarray, y_true_cases: np.ndarray, y_pred_cases: np.ndarray) -> dict[str, float]:
    rmse_log = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    mae_log = float(mean_absolute_error(y_true_log, y_pred_log))
    r2_log = float(r2_score(y_true_log, y_pred_log))
    rmse_cases = float(np.sqrt(mean_squared_error(y_true_cases, y_pred_cases)))
    mae_cases = float(mean_absolute_error(y_true_cases, y_pred_cases))
    spearman = float(spearmanr(y_true_cases, y_pred_cases).statistic)

    severe_mask = y_true_cases >= 100
    if severe_mask.any():
        severe_underprediction_rate = float((y_pred_cases[severe_mask] < y_true_cases[severe_mask]).mean())
    else:
        severe_underprediction_rate = float("nan")

    actual_top_decile_threshold = np.quantile(y_true_cases, 0.90)
    predicted_top_decile_threshold = np.quantile(y_pred_cases, 0.90)
    top_actual = y_true_cases >= actual_top_decile_threshold
    top_pred = y_pred_cases >= predicted_top_decile_threshold
    top_decile_capture = float((top_actual & top_pred).sum() / max(int(top_actual.sum()), 1))

    return {
        "rmse_log": rmse_log,
        "mae_log": mae_log,
        "r2_log": r2_log,
        "rmse_cases": rmse_cases,
        "mae_cases": mae_cases,
        "spearman_cases": spearman,
        "severe_underprediction_rate": severe_underprediction_rate,
        "top_decile_capture": top_decile_capture,
    }


def make_candidates(categorical: list[str], numeric: list[str]) -> list[Candidate]:
    linear_pre = build_preprocessor(categorical, numeric)
    tree_pre = build_tree_preprocessor(categorical, numeric)

    return [
        Candidate(
            "state_historical_mean_baseline",
            None,
        ),
        Candidate(
            "seasonal_month_mean_baseline",
            None,
        ),
        Candidate(
            "lag1_burden_baseline",
            None,
        ),
        Candidate(
            "linear_regression",
            Pipeline([("pre", linear_pre), ("model", LinearRegression())]),
        ),
        Candidate(
            "elastic_net",
            Pipeline([("pre", linear_pre), ("model", ElasticNet(alpha=0.02, l1_ratio=0.2, max_iter=20000, random_state=42))]),
        ),
        Candidate(
            "random_forest",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=600,
                            max_depth=10,
                            min_samples_leaf=2,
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
                        XGBRegressor(
                            n_estimators=500,
                            max_depth=4,
                            learning_rate=0.04,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            reg_alpha=0.0,
                            reg_lambda=1.5,
                            min_child_weight=2.0,
                            objective="reg:squarederror",
                            random_state=42,
                            n_jobs=4,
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
                        LGBMRegressor(
                            n_estimators=450,
                            max_depth=5,
                            learning_rate=0.05,
                            num_leaves=24,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            random_state=42,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
        ),
        Candidate(
            "catboost",
            CatBoostRegressor(
                iterations=700,
                depth=6,
                learning_rate=0.04,
                l2_leaf_reg=4.0,
                loss_function="RMSE",
                eval_metric="RMSE",
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
            ),
        ),
    ]


def fit_predict_baseline(name: str, train: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
    if name == "state_historical_mean_baseline":
        state_means = train.groupby("state")[TARGET].mean()
        global_mean = float(train[TARGET].mean())
        return eval_df["state"].map(state_means).fillna(global_mean).to_numpy()
    if name == "seasonal_month_mean_baseline":
        month_means = train.groupby("month")[TARGET].mean()
        global_mean = float(train[TARGET].mean())
        return eval_df["month"].map(month_means).fillna(global_mean).to_numpy()
    if name == "lag1_burden_baseline":
        return eval_df["lag1_cases_log1p"].fillna(float(train[TARGET].mean())).to_numpy()
    raise ValueError(f"Unknown baseline: {name}")


def fit_predict(candidate: Candidate, train: pd.DataFrame, eval_df: pd.DataFrame, features: list[str], categorical: list[str]) -> np.ndarray:
    if candidate.model is None:
        return fit_predict_baseline(candidate.name, train, eval_df)

    if candidate.name == "catboost":
        train_x = train[features].copy()
        eval_x = eval_df[features].copy()
        for col in categorical:
            train_x[col] = train_x[col].astype(str)
            eval_x[col] = eval_x[col].astype(str)
        cat_idx = [train_x.columns.get_loc(col) for col in categorical]
        candidate.model.fit(train_x, train[TARGET], cat_features=cat_idx)
        return candidate.model.predict(eval_x)

    candidate.model.fit(train[features], train[TARGET])
    return candidate.model.predict(eval_df[features])


def evaluate_candidate(candidate: Candidate, train: pd.DataFrame, eval_df: pd.DataFrame, features: list[str], categorical: list[str]) -> tuple[np.ndarray, dict[str, float]]:
    pred_log = fit_predict(candidate, train, eval_df, features, categorical)
    pred_cases = np.clip(np.expm1(pred_log), 0, None)
    metrics = metric_dict(
        y_true_log=eval_df[TARGET].to_numpy(),
        y_pred_log=pred_log,
        y_true_cases=eval_df[ORIGINAL_TARGET].to_numpy(),
        y_pred_cases=pred_cases,
    )
    return pred_log, metrics


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    df = assign_split(load_data(INPUT_PATH))
    features, categorical, numeric = choose_feature_columns(df)

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()

    split_summary = pd.DataFrame(
        [
            {"split": "train", "rows": len(train), "period_min": train["period_start"].min(), "period_max": train["period_start"].max()},
            {"split": "validation", "rows": len(validation), "period_min": validation["period_start"].min(), "period_max": validation["period_start"].max()},
            {"split": "test", "rows": len(test), "period_min": test["period_start"].min(), "period_max": test["period_start"].max()},
        ]
    )
    split_summary.to_csv(OUTPUT_DIR / "severity_split_summary.csv", index=False)

    validation_rows = []
    validation_predictions: dict[str, np.ndarray] = {}
    for candidate in make_candidates(categorical, numeric):
        pred_log, metrics = evaluate_candidate(candidate, train, validation, features, categorical)
        validation_predictions[candidate.name] = pred_log
        validation_rows.append({"model_name": candidate.name, "stage": "validation", **metrics})

    validation_results = pd.DataFrame(validation_rows).sort_values(["mae_log", "rmse_log", "mae_cases"])
    validation_results.to_csv(OUTPUT_DIR / "severity_validation_results.csv", index=False)

    best_model_name = validation_results.iloc[0]["model_name"]
    candidates = {candidate.name: candidate for candidate in make_candidates(categorical, numeric)}
    best_candidate = candidates[best_model_name]

    train_val = pd.concat([train, validation], ignore_index=True)
    test_pred_log, test_metrics = evaluate_candidate(best_candidate, train_val, test, features, categorical)
    test_pred_cases = np.clip(np.expm1(test_pred_log), 0, None)

    test_results = pd.DataFrame([{"model_name": best_model_name, "stage": "test", **test_metrics}])
    test_results.to_csv(OUTPUT_DIR / "severity_test_results.csv", index=False)

    comparison_rows = []
    for candidate_name, candidate in candidates.items():
        pred_log, metrics = evaluate_candidate(candidate, train_val, test, features, categorical)
        comparison_rows.append({"model_name": candidate_name, "stage": "test_refit", **metrics})
    model_comparison = pd.DataFrame(comparison_rows).sort_values(["mae_log", "rmse_log", "mae_cases"])
    model_comparison.to_csv(OUTPUT_DIR / "severity_model_comparison.csv", index=False)

    predictions = test[
        ["state", "region", "year", "month", "period_start", ORIGINAL_TARGET, TARGET, "incidence_per_100k"]
    ].copy()
    predictions["predicted_log1p_cases"] = test_pred_log
    predictions["predicted_cases"] = test_pred_cases
    predictions["absolute_error_cases"] = (predictions["predicted_cases"] - predictions[ORIGINAL_TARGET]).abs()
    predictions["squared_error_cases"] = (predictions["predicted_cases"] - predictions[ORIGINAL_TARGET]) ** 2
    predictions.to_csv(OUTPUT_DIR / "severity_best_model_test_predictions.csv", index=False)

    error_by_region = (
        predictions.groupby("region")
        .agg(
            rows=("state", "size"),
            mae_cases=("absolute_error_cases", "mean"),
            rmse_cases=("squared_error_cases", lambda s: float(np.sqrt(np.mean(s)))),
        )
        .reset_index()
        .sort_values("mae_cases")
    )
    error_by_region.to_csv(OUTPUT_DIR / "severity_error_by_region.csv", index=False)

    predictions["actual_decile"] = pd.qcut(predictions[ORIGINAL_TARGET], q=min(10, predictions[ORIGINAL_TARGET].nunique()), duplicates="drop")
    error_by_decile = (
        predictions.groupby("actual_decile")
        .agg(
            rows=("state", "size"),
            mean_actual_cases=(ORIGINAL_TARGET, "mean"),
            mean_predicted_cases=("predicted_cases", "mean"),
            mae_cases=("absolute_error_cases", "mean"),
        )
        .reset_index()
    )
    error_by_decile.to_csv(OUTPUT_DIR / "severity_error_by_decile.csv", index=False)

    plt.figure(figsize=(9, 5))
    plot_df = model_comparison.sort_values("mae_cases")
    plt.barh(plot_df["model_name"], plot_df["mae_cases"], color="#457b9d")
    plt.xlabel("Test MAE (cases)")
    plt.ylabel("Model")
    plt.title("Severity Model Comparison on Held-Out Future Periods")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "severity_model_comparison_mae_cases.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.scatter(predictions[ORIGINAL_TARGET], predictions["predicted_cases"], alpha=0.75, color="#2a9d8f")
    max_val = float(max(predictions[ORIGINAL_TARGET].max(), predictions["predicted_cases"].max()))
    plt.plot([0, max_val], [0, max_val], linestyle="--", color="black", linewidth=1)
    plt.xlabel("Observed cases")
    plt.ylabel("Predicted cases")
    plt.title(f"Observed vs Predicted Severity: {best_model_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "severity_best_model_observed_vs_predicted_cases.png", dpi=160)
    plt.close()

    summary = {
        "target": TARGET,
        "main_cohort": "active state-months only",
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "feature_count": int(len(features)),
        "best_validation_model": best_model_name,
        "best_validation_mae_log": round(float(validation_results.iloc[0]["mae_log"]), 6),
        "best_validation_rmse_log": round(float(validation_results.iloc[0]["rmse_log"]), 6),
        "test_mae_log": round(float(test_metrics["mae_log"]), 6),
        "test_rmse_log": round(float(test_metrics["rmse_log"]), 6),
        "test_mae_cases": round(float(test_metrics["mae_cases"]), 6),
        "test_rmse_cases": round(float(test_metrics["rmse_cases"]), 6),
        "test_r2_log": round(float(test_metrics["r2_log"]), 6),
        "test_spearman_cases": round(float(test_metrics["spearman_cases"]), 6),
        "test_top_decile_capture": round(float(test_metrics["top_decile_capture"]), 6),
        "test_severe_underprediction_rate": round(float(test_metrics["severe_underprediction_rate"]), 6)
        if not np.isnan(test_metrics["severe_underprediction_rate"])
        else None,
    }
    (OUTPUT_DIR / "severity_model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    readme_lines = [
        "# Severity Model Results",
        "",
        f"- Main cohort: `{summary['main_cohort']}`",
        f"- Train rows: `{summary['train_rows']}`",
        f"- Validation rows: `{summary['validation_rows']}`",
        f"- Test rows: `{summary['test_rows']}`",
        f"- Feature count: `{summary['feature_count']}`",
        f"- Best validation model: `{summary['best_validation_model']}`",
        f"- Test MAE on log target: `{summary['test_mae_log']}`",
        f"- Test RMSE on log target: `{summary['test_rmse_log']}`",
        f"- Test MAE in case counts: `{summary['test_mae_cases']}`",
        f"- Test RMSE in case counts: `{summary['test_rmse_cases']}`",
        f"- Test Spearman correlation on case counts: `{summary['test_spearman_cases']}`",
        f"- Test top-decile burden capture: `{summary['test_top_decile_capture']}`",
        "",
        "## Notes",
        "",
        "- The active-month cohort is the primary severity cohort.",
        "- The target is `log1p(cholera_cases)` to stabilize heavy-tailed burden values.",
        "- Current-month case-derived leakage features were excluded from the predictor set.",
    ]
    (DOCS_DIR / "severity_model_results_README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    print(OUTPUT_DIR)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
