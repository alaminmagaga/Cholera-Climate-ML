from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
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

from train_weekly_v5 import candidate_models, choose_recall_constrained_threshold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = PROJECT_ROOT / "data" / "processed_data" / "final"
DEFAULT_V5 = FINAL_DIR / "cholera_weekly_early_warning_v5.csv"
DEFAULT_V6 = FINAL_DIR / "cholera_weekly_early_warning_v6_existing.csv"
DEFAULT_V5_QA = DEFAULT_V5.with_name(f"{DEFAULT_V5.stem}_qa.json")
DEFAULT_V6_QA = DEFAULT_V6.with_name(f"{DEFAULT_V6.stem}_qa.json")
DEFAULT_OUTPUT = PROJECT_ROOT / "modeling" / "weekly_v6_existing_nested"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "Models"


def make_outer_date_folds(
    frame: pd.DataFrame, initial_weeks: int = 12, n_splits: int = 4
) -> list[tuple[np.ndarray, np.ndarray]]:
    dates = np.array(sorted(pd.to_datetime(frame["target_week_start"]).unique()))
    if len(dates) <= initial_weeks:
        raise ValueError("Not enough weeks after the initial training window")
    blocks = [block for block in np.array_split(dates[initial_weeks:], n_splits) if len(block)]
    folds = []
    all_dates = pd.to_datetime(frame["target_week_start"])
    for block in blocks:
        train_dates = dates[dates < block[0]]
        train_idx = frame.index[all_dates.isin(train_dates)].to_numpy()
        test_idx = frame.index[all_dates.isin(block)].to_numpy()
        folds.append((train_idx, test_idx))
    return folds


def compute_fold_policy_metrics(
    predictions: pd.DataFrame, target: str
) -> dict[str, float | int]:
    y = predictions[target].to_numpy(dtype=int)
    probability = predictions["probability"].to_numpy(dtype=float)
    prediction = predictions["prediction"].to_numpy(dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    negatives = tn + fp
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "specificity": float(tn / negatives) if negatives else float("nan"),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability))
        if np.unique(y).size == 2
        else float("nan"),
        "average_precision": float(average_precision_score(y, probability))
        if y.sum()
        else float("nan"),
        "brier_score": float(brier_score_loss(y, probability)),
        "alert_rate": float(prediction.mean()),
        "false_alert_rate": float(fp / negatives) if negatives else float("nan"),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def select_dataset_version(metrics_table: pd.DataFrame, task: str) -> str:
    eligible = metrics_table[metrics_table["task"].eq(task)]
    if eligible.empty:
        raise ValueError(f"No nested metrics available for {task}")
    return str(
        eligible.sort_values(
            ["average_precision", "brier_score"], ascending=[False, True]
        ).iloc[0]["dataset"]
    )


def _select_model_and_threshold(
    outer_train: pd.DataFrame,
    predictors: list[str],
    target: str,
    recall_floor: float,
) -> tuple[str, float, float]:
    dates = np.array(sorted(pd.to_datetime(outer_train["target_week_start"]).unique()))
    inner_size = max(2, int(np.ceil(len(dates) * 0.25)))
    inner_validation_dates = dates[-inner_size:]
    inner_train_dates = dates[:-inner_size]
    inner_train = outer_train[
        pd.to_datetime(outer_train["target_week_start"]).isin(inner_train_dates)
    ]
    inner_validation = outer_train[
        pd.to_datetime(outer_train["target_week_start"]).isin(inner_validation_dates)
    ]
    if inner_train[target].nunique() < 2:
        raise ValueError("Inner training data contains only one target class")

    candidates = []
    for name, estimator in candidate_models().items():
        fitted = clone(estimator).fit(inner_train[predictors], inner_train[target])
        probability = fitted.predict_proba(inner_validation[predictors])[:, 1]
        ap = (
            float(average_precision_score(inner_validation[target], probability))
            if inner_validation[target].sum()
            else 0.0
        )
        auc = (
            float(roc_auc_score(inner_validation[target], probability))
            if inner_validation[target].nunique() == 2
            else 0.5
        )
        candidates.append((name, ap, auc, probability))
    selected_name, selected_ap, _, probability = sorted(
        candidates, key=lambda item: (item[1], item[2]), reverse=True
    )[0]
    threshold, _ = choose_recall_constrained_threshold(
        inner_validation[target].to_numpy(), probability, recall_floor=recall_floor
    )
    return selected_name, threshold, selected_ap


def nested_predictions(
    frame: pd.DataFrame,
    predictors: list[str],
    task: str,
    recall_floor: float = 0.75,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohort = f"{task}_cohort"
    target = f"{task}_target"
    outer_folds = make_outer_date_folds(frame.reset_index(drop=True))
    local = frame.reset_index(drop=True)
    outputs = []
    selections = []
    for fold_number, (train_idx, test_idx) in enumerate(outer_folds, start=1):
        outer_train = local.iloc[train_idx]
        outer_test = local.iloc[test_idx]
        outer_train = outer_train[outer_train[cohort].eq(1)].copy()
        outer_test = outer_test[outer_test[cohort].eq(1)].copy()
        if outer_train[target].nunique() < 2 or outer_test.empty:
            continue
        model_name, threshold, inner_ap = _select_model_and_threshold(
            outer_train, predictors, target, recall_floor
        )
        fitted = clone(candidate_models()[model_name]).fit(
            outer_train[predictors], outer_train[target]
        )
        probability = fitted.predict_proba(outer_test[predictors])[:, 1]
        part = outer_test[["state", "target_week_start", target]].copy()
        part["fold"] = fold_number
        part["selected_model"] = model_name
        part["selected_threshold"] = threshold
        part["probability"] = probability
        part["prediction"] = probability >= threshold
        outputs.append(part)
        selections.append(
            {
                "fold": fold_number,
                "selected_model": model_name,
                "selected_threshold": threshold,
                "inner_average_precision": inner_ap,
                "outer_train_rows": len(outer_train),
                "outer_test_rows": len(outer_test),
                "outer_test_start": str(part["target_week_start"].min().date()),
                "outer_test_end": str(part["target_week_start"].max().date()),
            }
        )
    if not outputs:
        raise RuntimeError(f"No valid nested folds for {task}")
    return pd.concat(outputs, ignore_index=True), pd.DataFrame(selections)


def _fit_prospective_candidate(
    frame: pd.DataFrame,
    predictors: list[str],
    task: str,
    dataset_version: str,
    selections: pd.DataFrame,
    model_dir: Path,
) -> dict[str, object]:
    cohort = f"{task}_cohort"
    target = f"{task}_target"
    data = frame[frame[cohort].eq(1)]
    counts = Counter(selections["selected_model"])
    selected_model = counts.most_common(1)[0][0]
    threshold = float(selections["selected_threshold"].median())
    fitted = clone(candidate_models()[selected_model]).fit(data[predictors], data[target])
    path = model_dir / f"weekly_best_existing_{task}_prospective.joblib"
    joblib.dump(fitted, path)
    return {
        "model": selected_model,
        "dataset_version": dataset_version,
        "threshold": threshold,
        "training_rows": int(len(data)),
        "artifact": str(path),
        "status": "prospective_candidate_not_independently_validated",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare V5 and current-data V6 with paired nested rolling-origin evaluation."
    )
    parser.add_argument("--v5", type=Path, default=DEFAULT_V5)
    parser.add_argument("--v6", type=Path, default=DEFAULT_V6)
    parser.add_argument("--v5-qa", type=Path, default=DEFAULT_V5_QA)
    parser.add_argument("--v6-qa", type=Path, default=DEFAULT_V6_QA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()

    datasets = {
        "v5": (
            pd.read_csv(args.v5, parse_dates=["target_week_start"]),
            json.loads(args.v5_qa.read_text(encoding="utf-8"))["recommended_predictor_columns"],
        ),
        "v6_existing": (
            pd.read_csv(args.v6, parse_dates=["target_week_start"]),
            json.loads(args.v6_qa.read_text(encoding="utf-8"))["recommended_predictor_columns"],
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    task_payload: dict[str, object] = {}
    selection_tables: dict[tuple[str, str], pd.DataFrame] = {}
    for task in ("emergence", "persistence"):
        task_payload[task] = {}
        for version, (frame, predictors) in datasets.items():
            predictions, selections = nested_predictions(frame, predictors, task)
            metrics = compute_fold_policy_metrics(predictions, f"{task}_target")
            predictions.to_csv(
                args.output_dir / f"{task}_{version}_nested_predictions.csv", index=False
            )
            selections.to_csv(
                args.output_dir / f"{task}_{version}_fold_selections.csv", index=False
            )
            metric_rows.append({"task": task, "dataset": version, **metrics})
            selection_tables[(task, version)] = selections
            task_payload[task][version] = {
                "predictor_count": len(predictors),
                "metrics": metrics,
                "fold_selections": selections.to_dict(orient="records"),
            }
    metrics_table = pd.DataFrame(metric_rows)
    for task in ("emergence", "persistence"):
        selected_version = select_dataset_version(metrics_table, task)
        selected_frame, selected_predictors = datasets[selected_version]
        task_payload[task]["prospective_candidate"] = _fit_prospective_candidate(
            selected_frame,
            selected_predictors,
            task,
            selected_version,
            selection_tables[(task, selected_version)],
            args.model_dir,
        )
    comparisons = []
    for task in ("emergence", "persistence"):
        base = metrics_table[(metrics_table.task.eq(task)) & (metrics_table.dataset.eq("v5"))].iloc[0]
        enhanced = metrics_table[
            (metrics_table.task.eq(task)) & (metrics_table.dataset.eq("v6_existing"))
        ].iloc[0]
        for metric in (
            "roc_auc",
            "average_precision",
            "precision",
            "recall",
            "f1",
            "specificity",
            "brier_score",
            "false_alert_rate",
        ):
            comparisons.append(
                {
                    "task": task,
                    "metric": metric,
                    "v5": base[metric],
                    "v6_existing": enhanced[metric],
                    "delta_v6_minus_v5": enhanced[metric] - base[metric],
                }
            )
    metrics_table.to_csv(args.output_dir / "nested_metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(
        args.output_dir / "v5_v6_metric_deltas.csv", index=False
    )
    summary = {
        "evaluation": "paired_nested_rolling_origin_exploratory",
        "external_data_added": False,
        "outer_initial_training_weeks": 12,
        "outer_fold_count": 4,
        "threshold_rule": "Inner-validation maximum F1 subject to recall >= 0.75 when feasible.",
        "warning": "This analysis uses all available years in rolling folds and does not create a new untouched external test set.",
        "tasks": task_payload,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(metrics_table.to_string(index=False))


if __name__ == "__main__":
    main()
