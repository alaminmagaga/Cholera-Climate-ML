from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "modeling"))

from train_weekly_v5 import (  # noqa: E402
    choose_recall_constrained_threshold,
    compute_binary_metrics,
    make_development_test_split,
)


def test_final_test_split_is_strictly_later_and_uses_2024_only() -> None:
    frame = pd.DataFrame(
        {
            "target_week_start": pd.to_datetime(
                ["2018-07-01", "2021-08-01", "2024-06-01", "2024-07-01"]
            )
        }
    )
    development, test = make_development_test_split(frame, test_year=2024)

    assert set(development.target_week_start.dt.year) == {2018, 2021}
    assert set(test.target_week_start.dt.year) == {2024}
    assert development.target_week_start.max() < test.target_week_start.min()


def test_threshold_selection_meets_recall_floor_and_maximizes_f1() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0])
    probability = np.array([0.9, 0.7, 0.4, 0.6, 0.3, 0.1])

    selected, table = choose_recall_constrained_threshold(
        y_true, probability, recall_floor=0.75
    )

    chosen = table.loc[table.threshold.eq(selected)].iloc[0]
    assert chosen.recall >= 0.75
    assert chosen.f1 == table.loc[table.recall.ge(0.75), "f1"].max()


def test_metrics_report_discrimination_calibration_and_alert_burden() -> None:
    metrics = compute_binary_metrics(
        y_true=np.array([0, 0, 1, 1]),
        probability=np.array([0.1, 0.4, 0.6, 0.9]),
        threshold=0.5,
    )

    expected = {
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
        "alert_rate",
        "false_alert_rate",
    }
    assert expected.issubset(metrics)
    assert metrics["accuracy"] == 1.0
    assert metrics["brier_score"] < 0.2
