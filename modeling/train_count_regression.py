"""Train count-regression models for next-month cholera cases."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'modeling') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'modeling'))

from cholera_model_config import ABLATION_FEATURE_SETS, COUNT_TARGET_COLUMN, FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN
from enhanced_model_utils import (
    CandidateSpec,
    add_time_columns,
    available_feature_columns,
    build_pipeline,
    classification_metrics,
    regression_metrics,
    time_partition,
)

DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'modeling' / 'performance_experiments' / 'round3' / 'count_regression'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Train count regression models and derive outbreak probabilities.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--models-dir', type=Path, default=PROJECT_ROOT / 'Models')
    parser.add_argument('--test-periods', type=int, default=8)
    parser.add_argument('--calibration-periods', type=int, default=4)
    parser.add_argument('--outbreak-case-threshold', type=float, default=1.0)
    parser.add_argument('--feature-set', type=str, default='history_spatial_climate', choices=list(ABLATION_FEATURE_SETS.keys()))
    parser.add_argument('--f-beta', type=float, default=1.5)
    return parser


def make_regressor():
    try:
        from lightgbm import LGBMRegressor
        return LGBMRegressor(
            objective='tweedie',
            tweedie_variance_power=1.5,
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(
            loss='poisson',
            max_depth=6,
            learning_rate=0.05,
            max_iter=400,
            random_state=RANDOM_STATE,
        )


def probability_from_counts(predicted_counts: np.ndarray, threshold: float) -> np.ndarray:
    scaled = np.clip(predicted_counts / max(threshold, 1.0), 0, None)
    return 1.0 - np.exp(-scaled)


def select_fbeta_threshold(y_true: pd.Series, probs: np.ndarray, beta: float) -> tuple[float, dict]:
    best_threshold = 0.5
    best_row: dict = {}
    best_score = -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        metrics = classification_metrics(y_true, probs, float(threshold))
        p, r = metrics['precision'], metrics['recall']
        denom = (beta ** 2) * p + r
        score = (1 + beta ** 2) * p * r / denom if denom else 0.0
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_row = metrics
    return best_threshold, best_row


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    df = add_time_columns(pd.read_csv(args.input))
    feature_columns = available_feature_columns(df, ABLATION_FEATURE_SETS.get(args.feature_set, FEATURE_COLUMNS))
    search_df, calibration_df, test_df, _, _, _ = time_partition(df, args.test_periods, args.calibration_periods)

    spec = CandidateSpec('count_regressor', 'tree', make_regressor())
    pipeline = build_pipeline(spec, feature_columns)
    pipeline.fit(search_df[feature_columns], np.log1p(search_df[COUNT_TARGET_COLUMN].astype(float)))

    calibration_pred = np.expm1(np.clip(pipeline.predict(calibration_df[feature_columns]), 0, None))
    test_pred = np.expm1(np.clip(pipeline.predict(test_df[feature_columns]), 0, None))

    calibration_probs = probability_from_counts(calibration_pred, args.outbreak_case_threshold)
    test_probs = probability_from_counts(test_pred, args.outbreak_case_threshold)

    threshold, cal_metrics = select_fbeta_threshold(calibration_df[TARGET_COLUMN].astype(int), calibration_probs, args.f_beta)
    test_metrics = classification_metrics(test_df[TARGET_COLUMN].astype(int), test_probs, threshold)
    test_reg_metrics = regression_metrics(test_df[COUNT_TARGET_COLUMN].astype(float), test_pred)

    predictions = test_df[['state', 'year', 'month', 'period_label', TARGET_COLUMN, COUNT_TARGET_COLUMN]].copy()
    predictions['predicted_cases'] = test_pred
    predictions['predicted_outbreak_probability'] = test_probs
    predictions['predicted_outbreak'] = (predictions['predicted_outbreak_probability'] >= threshold).astype(int)
    predictions.to_csv(args.output_dir / 'count_regression_test_predictions.csv', index=False)

    model_path = args.models_dir / f'count_regressor_{args.feature_set}_primary_2021_2025.joblib'
    dump(
        {
            'pipeline': pipeline,
            'feature_columns': feature_columns,
            'feature_set': args.feature_set,
            'case_threshold': args.outbreak_case_threshold,
            'outbreak_probability_threshold': threshold,
        },
        model_path,
    )

    summary = {
        'source_dataset': str(args.input),
        'feature_set': args.feature_set,
        'model_path': str(model_path),
        'outbreak_probability_threshold': threshold,
        'calibration_classification_metrics': cal_metrics,
        'test_classification_metrics': test_metrics,
        'test_regression_metrics': test_reg_metrics,
        'previous_baseline_reference': {'f1': 0.555, 'roc_auc': 0.668},
        'improved_over_baseline': {
            'f1': float(test_metrics['f1']) > 0.555 if test_metrics['f1'] is not None else False,
            'roc_auc': float(test_metrics['roc_auc']) > 0.668 if test_metrics['roc_auc'] is not None else False,
        },
    }
    (args.output_dir / 'count_regression_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    print(json.dumps(summary, indent=2, default=str))


if __name__ == '__main__':
    main()
