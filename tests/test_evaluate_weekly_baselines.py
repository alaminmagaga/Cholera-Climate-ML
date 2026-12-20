from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "modeling"))

from evaluate_weekly_baselines import (  # noqa: E402
    FEATURE_GROUPS,
    nested_baseline_predictions,
    prevalence_factory,
    state_history_factory,
)


def _panel(weeks: int = 24, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=weeks, freq="7D")
    states = ["A", "B", "C", "D"]
    frame = pd.DataFrame(
        [(d, s) for d in dates for s in states], columns=["target_week_start", "state"]
    )
    frame["emergence_cohort"] = 1
    frame["emergence_target"] = rng.integers(0, 2, len(frame))
    return frame


def test_state_history_uses_only_training_rows() -> None:
    train = pd.DataFrame({"state": ["A", "A", "B", "B"], "y": [1, 1, 0, 0]})
    scorer = state_history_factory(train, "y", prior_weight=0.0)
    test = pd.DataFrame({"state": ["A", "B", "Z"]})
    np.testing.assert_allclose(scorer(test), [1.0, 0.0, 0.5])


def test_prevalence_is_constant_training_rate() -> None:
    train = pd.DataFrame({"y": [1, 0, 0, 0]})
    np.testing.assert_allclose(prevalence_factory(train, "y")(pd.DataFrame(index=range(3))), 0.25)


def test_nested_baseline_never_trains_on_future_weeks() -> None:
    frame = _panel()
    seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def spy_factory(train: pd.DataFrame, target: str):
        train_max = pd.to_datetime(train["target_week_start"]).max()

        def score(test: pd.DataFrame) -> np.ndarray:
            seen.append((train_max, pd.to_datetime(test["target_week_start"]).min()))
            return np.full(len(test), 0.5)

        return score

    out = nested_baseline_predictions(frame, "emergence", spy_factory)
    assert not out.empty
    assert all(train_max < test_min for train_max, test_min in seen)


def test_feature_groups_are_disjoint() -> None:
    columns = [c for group in FEATURE_GROUPS.values() for c in group]
    assert len(columns) == len(set(columns))
