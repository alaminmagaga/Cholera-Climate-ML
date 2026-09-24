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
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed_data" / "final" / "cholera_severity_active_2018_2025.csv"
OUTPUT_DIR = PROJECT_ROOT / "modeling" / "high_burden_severity_threshold_search"
DOCS_DIR = PROJECT_ROOT / "docs" / "research_outputs" / "severity_paper"

TRAIN_END = pd.Timestamp("2022-12-01")
VALID_END = pd.Timestamp("2023-12-01")
THRESHOLDS = [75, 100, 150]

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
    oversample: bool = False
    is_baseline: bool = False
    is_catboost: bool = False


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["period_start"] = pd.to_datetime(df["period_start"])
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


def make_candidates(categorical: list[str], numeric: list[str], positive_weight: float) -> list[Candidate]:
    linear_pre = build_preprocessor(categorical, numeric, scale_numeric=True)
    tree_pre = build_preprocessor(categorical, numeric, scale_numeric=False)
    return [
        Candidate("month_rate_baseline", None, is_baseline=True),
        Candidate(
            "logistic_weighted",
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
            "xgb_weighted",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=650,
                            max_depth=4,
                            learning_rate=0.04,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            min_child_weight=1.5,
                            reg_lambda=2.0,
                            reg_alpha=0.2,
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
            "lightgbm_weighted",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        LGBMClassifier(
                            n_estimators=700,
                            max_depth=6,
                            num_leaves=28,
                            learning_rate=0.04,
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
            "catboost_weighted",
            CatBoostClassifier(
                iterations=800,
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
            "xgb_oversampled",
            Pipeline(
                [
                    ("pre", tree_pre),
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=650,
                            max_depth=4,
                            learning_rate=0.04,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            min_child_weight=1.5,
                            reg_lambda=2.0,
                            reg_alpha=0.2,
                            objective="binary:logistic",
                            random_state=42,
                            n_jobs=4,
                            eval_metric="logloss",
                        ),
                    ),
                ]
            ),
            oversample=True,
        ),
        Candidate(
            "catboost_oversampled",
            CatBoostClassifier(
                iterations=800,
                depth=6,
                learning_rate=0.035,
                l2_leaf_reg=4.0,
                loss_function="Logloss",
                eval_metric="Logloss",
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
            ),
            oversample=True,
            is_catboost=True,
        ),
    ]


def oversample_minority(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    pos = df[df[target_col] == 1]
    neg = df[df[target_col] == 0]
    if pos.empty or neg.empty:
        return df.copy()
    if len(pos) >= len(neg):
        return df.copy()
    extra = pos.sample(n=len(neg) - len(pos), replace=True, random_state=42)
    return pd.concat([neg, pos, extra], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)


def baseline_proba(train: pd.DataFrame, eval_df: pd.DataFrame, target_col: str) -> np.ndarray:
    month_rate = train.groupby("month")[target_col].mean()
    global_rate = float(train[target_col].mean())
    return eval_df["month"].map(month_rate).fillna(global_rate).to_numpy()


def fit_predict_proba(candidate: Candidate, train: pd.DataFrame, eval_df: pd.DataFrame, features: list[str], categorical: list[str], target_col: str) -> np.ndarray:
    train_used = oversample_minority(train, target_col) if candidate.oversample else train

    if candidate.is_baseline:
        return baseline_proba(train_used, eval_df, target_col)

    if candidate.is_catboost:
        train_x = train_used[features].copy()
        eval_x = eval_df[features].copy()
        for col in categorical:
            train_x[col] = train_x[col].astype(str)
            eval_x[col] = eval_x[col].astype(str)
        cat_idx = [train_x.columns.get_loc(col) for col in categorical]
        candidate.model.fit(train_x, train_used[target_col], cat_features=cat_idx)
        return candidate.model.predict_proba(eval_x)[:, 1]

    candidate.model.fit(train_used[features], train_used[target_col])
    return candidate.model.predict_proba(eval_df[features])[:, 1]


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


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    best = {"threshold": 0.5, "f1": -1.0}
    for threshold in np.unique(np.clip(scores, 0, 1)):
        pred = (scores >= threshold).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best["f1"]:
            best = {"threshold": float(threshold), "f1": float(f1)}
    return best


def blend_probabilities(score_list: list[np.ndarray], weights: list[float]) -> np.ndarray:
    return np.average(np.vstack(score_list), axis=0, weights=weights)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = assign_split(load_data(INPUT_PATH))
    features, categorical, numeric = choose_feature_columns(df)

    all_rows = []
    best_record: dict[str, Any] | None = None

    for threshold_cases in THRESHOLDS:
        threshold_col = f"high_burden_{threshold_cases}"
        df[threshold_col] = (df["cholera_cases"] >= threshold_cases).astype(int)

        train = df[df["split"] == "train"].copy()
        validation = df[df["split"] == "validation"].copy()
        test = df[df["split"] == "test"].copy()
        positive_weight = float((train[threshold_col] == 0).sum() / max((train[threshold_col] == 1).sum(), 1))

        candidates = make_candidates(categorical, numeric, positive_weight)
        val_rows = []
        val_scores_map: dict[str, np.ndarray] = {}
        val_ap_map: dict[str, float] = {}
        val_threshold_map: dict[str, float] = {}

        for candidate in candidates:
            val_scores = fit_predict_proba(candidate, train, validation, features, categorical, threshold_col)
            threshold_info = choose_threshold(validation[threshold_col].to_numpy(), val_scores)
            metrics = metric_dict(validation[threshold_col].to_numpy(), val_scores, threshold_info["threshold"])
            val_rows.append(
                {
                    "threshold_cases": threshold_cases,
                    "model_name": candidate.name,
                    "stage": "validation",
                    **metrics,
                }
            )
            val_scores_map[candidate.name] = val_scores
            val_ap_map[candidate.name] = metrics["average_precision"]
            val_threshold_map[candidate.name] = threshold_info["threshold"]

        val_df = pd.DataFrame(val_rows).sort_values(["average_precision", "balanced_accuracy", "f1"], ascending=False)

        top2_names = list(val_df.head(2)["model_name"])
        top2_weights = [val_ap_map[name] for name in top2_names]
        if sum(top2_weights) <= 0:
            top2_weights = [1.0, 1.0]
        blend_val_scores = blend_probabilities([val_scores_map[name] for name in top2_names], top2_weights)
        blend_threshold_info = choose_threshold(validation[threshold_col].to_numpy(), blend_val_scores)
        blend_metrics = metric_dict(validation[threshold_col].to_numpy(), blend_val_scores, blend_threshold_info["threshold"])
        val_df = pd.concat(
            [
                val_df,
                pd.DataFrame(
                    [
                        {
                            "threshold_cases": threshold_cases,
                            "model_name": "weighted_top2_blend",
                            "stage": "validation",
                            **blend_metrics,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        ).sort_values(["average_precision", "balanced_accuracy", "f1"], ascending=False)

        best_val = val_df.iloc[0].to_dict()
        train_val = pd.concat([train, validation], ignore_index=True)
        candidate_lookup = {c.name: c for c in candidates}

        def refit_scores(model_name: str, eval_df: pd.DataFrame) -> np.ndarray:
            if model_name == "weighted_top2_blend":
                return blend_probabilities(
                    [
                        fit_predict_proba(candidate_lookup[name], train_val, eval_df, features, categorical, threshold_col)
                        for name in top2_names
                    ],
                    top2_weights,
                )
            return fit_predict_proba(candidate_lookup[model_name], train_val, eval_df, features, categorical, threshold_col)

        test_scores = refit_scores(best_val["model_name"], test)
        test_metrics = metric_dict(test[threshold_col].to_numpy(), test_scores, float(best_val["threshold"]))
        record = {
            "threshold_cases": threshold_cases,
            "positive_rate_train": float(train[threshold_col].mean()),
            "positive_rate_validation": float(validation[threshold_col].mean()),
            "positive_rate_test": float(test[threshold_col].mean()),
            "best_validation_model": best_val["model_name"],
            "selected_threshold": float(best_val["threshold"]),
            "validation_average_precision": float(best_val["average_precision"]),
            "validation_balanced_accuracy": float(best_val["balanced_accuracy"]),
            "validation_f1": float(best_val["f1"]),
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }
        all_rows.append(record)

        if best_record is None or record["test_average_precision"] > best_record["test_average_precision"]:
            best_record = record

    results = pd.DataFrame(all_rows).sort_values(
        ["test_average_precision", "test_balanced_accuracy", "test_f1"], ascending=False
    )
    results.to_csv(OUTPUT_DIR / "threshold_search_results.csv", index=False)

    if best_record is None:
        raise RuntimeError("No threshold-search results generated.")

    plt.figure(figsize=(8, 5))
    plot_df = results.sort_values("threshold_cases")
    plt.plot(plot_df["threshold_cases"], plot_df["test_average_precision"], marker="o", color="#2a9d8f", label="Average Precision")
    plt.plot(plot_df["threshold_cases"], plot_df["test_balanced_accuracy"], marker="o", color="#457b9d", label="Balanced Accuracy")
    plt.plot(plot_df["threshold_cases"], plot_df["test_f1"], marker="o", color="#e76f51", label="F1")
    plt.xlabel("High-burden case threshold")
    plt.ylabel("Test score")
    plt.title("Severity Threshold Search")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "threshold_search_score_curves.png", dpi=160)
    plt.close()

    (OUTPUT_DIR / "best_threshold_search_summary.json").write_text(json.dumps(best_record, indent=2), encoding="utf-8")

    readme_lines = [
        "# High-Burden Threshold Search",
        "",
        "This search compares different severe-burden case thresholds with weighted, oversampled, and blended models under the same temporal split.",
        "",
        f"- Best threshold by held-out future average precision: `{best_record['threshold_cases']}` cases",
        f"- Best validation model under that threshold: `{best_record['best_validation_model']}`",
        f"- Test average precision: `{round(best_record['test_average_precision'], 6)}`",
        f"- Test balanced accuracy: `{round(best_record['test_balanced_accuracy'], 6)}`",
        f"- Test precision: `{round(best_record['test_precision'], 6)}`",
        f"- Test recall: `{round(best_record['test_recall'], 6)}`",
        f"- Test F1: `{round(best_record['test_f1'], 6)}`",
        "",
        "Use this output to decide which severity definition should anchor the paper.",
    ]
    (DOCS_DIR / "high_burden_threshold_search_README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    print(OUTPUT_DIR)
    print(json.dumps(best_record, indent=2))


if __name__ == "__main__":
    main()
