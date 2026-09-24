from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "modeling"))

from train_weekly_v6_nested import (  # noqa: E402
    compute_fold_policy_metrics,
    make_outer_date_folds,
    select_dataset_version,
)


def test_outer_folds_are_expanding_and_strictly_chronological() -> None:
    dates = pd.date_range("2021-01-04", periods=20, freq="7D")
    frame = pd.DataFrame(
        {
            "target_week_start": np.repeat(dates, 2),
            "state": ["A", "B"] * len(dates),
        }
    )
    folds = make_outer_date_folds(frame, initial_weeks=8, n_splits=3)

    assert len(folds) == 3
    previous_test_end = None
    for train_idx, test_idx in folds:
        train_dates = pd.to_datetime(frame.iloc[train_idx].target_week_start)
        test_dates = pd.to_datetime(frame.iloc[test_idx].target_week_start)
        assert train_dates.max() < test_dates.min()
        if previous_test_end is not None:
            assert test_dates.min() > previous_test_end
        previous_test_end = test_dates.max()


def test_policy_metrics_use_fold_specific_predictions() -> None:
    predictions = pd.DataFrame(
        {
            "target": [0, 0, 1, 1],
            "probability": [0.2, 0.6, 0.4, 0.9],
            "prediction": [0, 1, 1, 1],
        }
    )
    metrics = compute_fold_policy_metrics(predictions, "target")

    assert metrics["true_positive"] == 2
    assert metrics["false_positive"] == 1
    assert metrics["recall"] == 1.0
    assert np.isclose(metrics["precision"], 2 / 3)


def test_prospective_version_selection_uses_nested_average_precision() -> None:
    metrics = pd.DataFrame(
        {
            "task": ["emergence", "emergence", "persistence", "persistence"],
            "dataset": ["v5", "v6_existing", "v5", "v6_existing"],
            "average_precision": [0.18, 0.20, 0.77, 0.64],
            "brier_score": [0.14, 0.13, 0.22, 0.26],
        }
    )

    assert select_dataset_version(metrics, "emergence") == "v6_existing"
    assert select_dataset_version(metrics, "persistence") == "v5"
