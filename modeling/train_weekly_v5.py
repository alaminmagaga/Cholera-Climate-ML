from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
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
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "final"
    / "cholera_weekly_early_warning_v5.csv"
)
DEFAULT_QA = DEFAULT_DATA.with_name(f"{DEFAULT_DATA.stem}_qa.json")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "modeling" / "weekly_v5"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "Models"
RANDOM_STATE = 42


def make_development_test_split(
    frame: pd.DataFrame, test_year: int = 2024
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(frame["target_week_start"])
    development = frame.loc[dates.dt.year.lt(test_year)].copy()
    test = frame.loc[dates.dt.year.eq(test_year)].copy()
    if development.empty or test.empty:
        raise ValueError(f"Both pre-{test_year} development and {test_year} test rows are required")
    if pd.to_datetime(development["target_week_start"]).max() >= pd.to_datetime(
        test["target_week_start"]
    ).min():
        raise ValueError("Development observations must precede every final-test observation")
    return development, test


def compute_binary_metrics(
    y_true: np.ndarray, probability: np.ndarray, threshold: float
) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    prediction = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    negatives = tn + fp
    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "specificity": float(tn / negatives) if negatives else float("nan"),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability))
        if np.unique(y_true).size == 2
        else float("nan"),
        "average_precision": float(average_precision_score(y_true, probability))
        if y_true.sum() > 0
        else float("nan"),
        "brier_score": float(brier_score_loss(y_true, probability)),
        "alert_rate": float(prediction.mean()),
        "false_alert_rate": float(fp / negatives) if negatives else float("nan"),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def choose_recall_constrained_threshold(
    y_true: np.ndarray,
    probability: np.ndarray,
    recall_floor: float = 0.75,
) -> tuple[float, pd.DataFrame]:
    rows = [
        compute_binary_metrics(y_true, probability, float(threshold))
        for threshold in np.round(np.arange(0.05, 0.951, 0.01), 2)
    ]
    table = pd.DataFrame(rows)
    eligible = table[table["recall"].ge(recall_floor)]
    if eligible.empty:
        eligible = table[table["recall"].eq(table["recall"].max())]
    chosen = eligible.sort_values(
        ["f1", "precision", "false_alert_rate", "threshold"],
        ascending=[False, False, True, False],
    ).iloc[0]
    return float(chosen["threshold"]), table


def candidate_models() -> dict[str, Pipeline]:
    return {
        "weighted_logistic": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        C=0.5,
                        max_iter=3000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "balanced_random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        max_depth=8,
                        min_samples_leaf=4,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "balanced_extra_trees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=500,
                        max_depth=8,
                        min_samples_leaf=4,
                        max_features="sqrt",
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def expanding_date_folds(frame: pd.DataFrame, n_splits: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    dates = np.array(sorted(pd.to_datetime(frame["target_week_start"]).unique()))
    if len(dates) < 8:
        raise ValueError("At least eight distinct development weeks are required")
    initial = max(4, int(np.floor(len(dates) * 0.4)))
    blocks = [block for block in np.array_split(dates[initial:], n_splits) if len(block)]
    folds = []
    for block in blocks:
        train_dates = dates[dates < block[0]]
        train_idx = frame.index[pd.to_datetime(frame["target_week_start"]).isin(train_dates)].to_numpy()
        validation_idx = frame.index[pd.to_datetime(frame["target_week_start"]).isin(block)].to_numpy()
        folds.append((train_idx, validation_idx))
    return folds


def development_oof_predictions(
    frame: pd.DataFrame,
    predictors: list[str],
    target: str,
    models: dict[str, Pipeline],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    local = frame.reset_index(drop=True)
    folds = expanding_date_folds(local)
    prediction_rows: list[pd.DataFrame] = []
    score_rows: list[dict[str, object]] = []
    for model_name, estimator in models.items():
        model_parts = []
        for fold_number, (train_idx, validation_idx) in enumerate(folds, start=1):
            train = local.iloc[train_idx]
            validation = local.iloc[validation_idx]
            if train[target].nunique() < 2 or validation.empty:
                continue
            fitted = clone(estimator).fit(train[predictors], train[target])
            probability = fitted.predict_proba(validation[predictors])[:, 1]
            part = validation[["state", "target_week_start", target]].copy()
            part["model"] = model_name
            part["fold"] = fold_number
            part["probability"] = probability
            model_parts.append(part)
        if not model_parts:
            continue
        model_oof = pd.concat(model_parts, ignore_index=True)
        metrics = compute_binary_metrics(
            model_oof[target].to_numpy(), model_oof["probability"].to_numpy(), 0.5
        )
        score_rows.append({"model": model_name, **metrics})
        prediction_rows.append(model_oof)
    if not prediction_rows:
        raise RuntimeError(f"No valid temporal development folds for {target}")
    return pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(score_rows)


def cluster_bootstrap_intervals(
    predictions: pd.DataFrame,
    target: str,
    threshold: float,
    iterations: int = 500,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(RANDOM_STATE)
    weeks = predictions["target_week_start"].drop_duplicates().to_numpy()
    tracked = ["roc_auc", "average_precision", "precision", "recall", "f1", "brier_score"]
    values = {metric: [] for metric in tracked}
    for _ in range(iterations):
        sampled = rng.choice(weeks, size=len(weeks), replace=True)
        parts = [predictions[predictions.target_week_start.eq(week)] for week in sampled]
        sample = pd.concat(parts, ignore_index=True)
        metrics = compute_binary_metrics(
            sample[target].to_numpy(), sample["probability"].to_numpy(), threshold
        )
        for metric in tracked:
            if np.isfinite(metrics[metric]):
                values[metric].append(metrics[metric])
    return {
        metric: {
            "lower_95": float(np.quantile(scores, 0.025)),
            "upper_95": float(np.quantile(scores, 0.975)),
        }
        for metric, scores in values.items()
        if scores
    }


def run_task(
    task_name: str,
    development: pd.DataFrame,
    test: pd.DataFrame,
    predictors: list[str],
    output_dir: Path,
    model_dir: Path,
    recall_floor: float,
) -> dict[str, object]:
    if task_name == "emergence":
        cohort, target = "emergence_cohort", "emergence_target"
    else:
        cohort, target = "persistence_cohort", "persistence_target"
    dev = development[development[cohort].eq(1)].copy()
    held_out = test[test[cohort].eq(1)].copy()

    oof, comparison = development_oof_predictions(
        dev, predictors, target, candidate_models()
    )
    selected_name = comparison.sort_values(
        ["average_precision", "roc_auc", "brier_score"],
        ascending=[False, False, True],
    ).iloc[0]["model"]
    selected_oof = oof[oof.model.eq(selected_name)].copy()
    threshold, sweep = choose_recall_constrained_threshold(
        selected_oof[target].to_numpy(),
        selected_oof["probability"].to_numpy(),
        recall_floor=recall_floor,
    )

    final_model = clone(candidate_models()[selected_name]).fit(dev[predictors], dev[target])
    held_out["probability"] = final_model.predict_proba(held_out[predictors])[:, 1]
    held_out["prediction"] = held_out["probability"].ge(threshold).astype(int)
    test_metrics = compute_binary_metrics(
        held_out[target].to_numpy(), held_out["probability"].to_numpy(), threshold
    )
    intervals = cluster_bootstrap_intervals(held_out, target, threshold)

    comparison.to_csv(output_dir / f"{task_name}_development_model_comparison.csv", index=False)
    sweep.to_csv(output_dir / f"{task_name}_threshold_sweep.csv", index=False)
    held_out[
        [
            "state",
            "target_week_start",
            target,
            "probability",
            "prediction",
            "target_week_assumed_zero",
        ]
    ].to_csv(output_dir / f"{task_name}_test_predictions.csv", index=False)
    joblib.dump(final_model, model_dir / f"weekly_v5_{task_name}.joblib")

    return {
        "task": task_name,
        "target": target,
        "selected_model": selected_name,
        "selected_threshold": threshold,
        "recall_floor_used_for_development_selection": recall_floor,
        "development_rows": int(len(dev)),
        "development_oof_rows": int(len(selected_oof)),
        "test_rows": int(len(held_out)),
        "test_week_count": int(held_out["target_week_start"].nunique()),
        "test_metrics": test_metrics,
        "cluster_bootstrap_95_intervals": intervals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate weekly V5 early-warning models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qa", type=Path, default=DEFAULT_QA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--test-year", type=int, default=2024)
    args = parser.parse_args()

    frame = pd.read_csv(args.data, parse_dates=["target_week_start", "origin_week_start"])
    qa = json.loads(args.qa.read_text(encoding="utf-8"))
    predictors = qa["recommended_predictor_columns"]
    missing = sorted(set(predictors) - set(frame.columns))
    if missing:
        raise ValueError(f"Predictor manifest columns missing from dataset: {missing}")

    development, test = make_development_test_split(frame, test_year=args.test_year)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    results = [
        run_task("emergence", development, test, predictors, args.output_dir, args.model_dir, 0.75),
        run_task("persistence", development, test, predictors, args.output_dir, args.model_dir, 0.75),
    ]
    pd.DataFrame(
        [{"task": item["task"], **item["test_metrics"]} for item in results]
    ).to_csv(args.output_dir / "test_metrics.csv", index=False)
    summary = {
        "dataset": str(args.data),
        "test_year": args.test_year,
        "predictor_count": len(predictors),
        "predictors": predictors,
        "development_years": sorted(
            pd.to_datetime(development["target_week_start"]).dt.year.unique().tolist()
        ),
        "test_years": sorted(pd.to_datetime(test["target_week_start"]).dt.year.unique().tolist()),
        "selection_rule": "Highest development OOF average precision; threshold maximizes F1 subject to recall >= 0.75 when feasible.",
        "tasks": results,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({item["task"]: item["test_metrics"] for item in results}, indent=2))


if __name__ == "__main__":
    main()
