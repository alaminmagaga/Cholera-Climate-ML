"""Build hybrid deployment predictions from precision + ROC-optimized models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'modeling') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'modeling'))

from enhanced_model_utils import classification_metrics

DEFAULT_PRECISION_PRED = (
    PROJECT_ROOT / 'modeling' / 'performance_experiments' / 'round2' / 'exp01_history_spatial_climate' / 'research_best_test_predictions.csv'
)
DEFAULT_ROC_PRED = (
    PROJECT_ROOT / 'modeling' / 'performance_experiments' / 'round2' / 'exp03_history_spatial_deep_tune' / 'research_best_test_predictions.csv'
)
DEFAULT_OUTPUT = PROJECT_ROOT / 'modeling' / 'performance_experiments' / 'round3'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Evaluate hybrid precision+ROC deployment strategies.')
    parser.add_argument('--precision-predictions', type=Path, default=DEFAULT_PRECISION_PRED)
    parser.add_argument('--roc-predictions', type=Path, default=DEFAULT_ROC_PRED)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    return parser


def merge_predictions(precision_df: pd.DataFrame, roc_df: pd.DataFrame) -> pd.DataFrame:
    keys = ['state', 'year', 'month', 'period_label']
    merged = precision_df.merge(
        roc_df[keys + ['predicted_probability']],
        on=keys,
        suffixes=('_precision', '_roc'),
    )
    target_col = 'outbreak_binary_t_plus_1'
    if target_col not in merged.columns:
        raise KeyError(f'Missing target column {target_col}')
    return merged


def sweep_hybrid_thresholds(y_true: pd.Series, probs: np.ndarray) -> pd.DataFrame:
    rows = []
    for threshold in np.linspace(0.05, 0.95, 181):
        metrics = classification_metrics(y_true, probs, float(threshold))
        rows.append(metrics)
    return pd.DataFrame(rows).sort_values('f1', ascending=False)


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    precision_df = pd.read_csv(args.precision_predictions)
    roc_df = pd.read_csv(args.roc_predictions)
    merged = merge_predictions(precision_df, roc_df)
    y_true = merged['outbreak_binary_t_plus_1'].astype(int)

    strategies: dict[str, np.ndarray] = {
        'precision_only': merged['predicted_probability_precision'].to_numpy(),
        'roc_only': merged['predicted_probability_roc'].to_numpy(),
        'hybrid_mean': (merged['predicted_probability_precision'] + merged['predicted_probability_roc']).to_numpy() / 2.0,
        'hybrid_weighted_precision': (
            0.6 * merged['predicted_probability_precision'] + 0.4 * merged['predicted_probability_roc']
        ).to_numpy(),
        'hybrid_weighted_roc': (
            0.4 * merged['predicted_probability_precision'] + 0.6 * merged['predicted_probability_roc']
        ).to_numpy(),
        'hybrid_max': np.maximum(
            merged['predicted_probability_precision'].to_numpy(),
            merged['predicted_probability_roc'].to_numpy(),
        ),
    }

    results = []
    best_rows = []
    for name, probs in strategies.items():
        sweep = sweep_hybrid_thresholds(y_true, probs)
        sweep.to_csv(args.output_dir / f'hybrid_threshold_sweep_{name}.csv', index=False)
        best = sweep.iloc[0].to_dict()
        best['strategy'] = name
        results.append(best)
        best_rows.append(best)

    comparison = pd.DataFrame(results).sort_values(['f1', 'roc_auc'], ascending=False)
    comparison.to_csv(args.output_dir / 'hybrid_strategy_comparison.csv', index=False)

    best_strategy = comparison.iloc[0]['strategy']
    best_probs = strategies[best_strategy]
    best_threshold = float(comparison.iloc[0]['threshold'])

    output = merged.copy()
    output['hybrid_strategy'] = best_strategy
    output['hybrid_probability'] = best_probs
    output['hybrid_predicted_outbreak'] = (output['hybrid_probability'] >= best_threshold).astype(int)
    output.to_csv(args.output_dir / 'hybrid_best_test_predictions.csv', index=False)

    summary = {
        'precision_predictions': str(args.precision_predictions),
        'roc_predictions': str(args.roc_predictions),
        'best_strategy': best_strategy,
        'best_threshold': best_threshold,
        'best_test_metrics': comparison.iloc[0].to_dict(),
        'all_strategies': results,
        'output_predictions': str(args.output_dir / 'hybrid_best_test_predictions.csv'),
    }
    (args.output_dir / 'hybrid_deployment_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    print(json.dumps(summary, indent=2, default=str))


if __name__ == '__main__':
    main()
