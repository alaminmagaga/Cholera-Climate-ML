"""Evaluate two-stage Watch/Warning alerts using screener + confirmer model probabilities."""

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

DEFAULT_SCREENER = (
    PROJECT_ROOT / 'modeling' / 'performance_experiments' / 'round2' / 'exp03_history_spatial_deep_tune' / 'research_best_test_predictions.csv'
)
DEFAULT_CONFIRMER = (
    PROJECT_ROOT / 'modeling' / 'performance_experiments' / 'round2' / 'exp01_history_spatial_climate' / 'research_best_test_predictions.csv'
)
DEFAULT_OUTPUT = PROJECT_ROOT / 'modeling' / 'performance_experiments' / 'round3'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Evaluate two-stage alert architecture.')
    parser.add_argument('--screener-predictions', type=Path, default=DEFAULT_SCREENER)
    parser.add_argument('--confirmer-predictions', type=Path, default=DEFAULT_CONFIRMER)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--min-screener-recall', type=float, default=0.80)
    return parser


def pick_recall_threshold(y_true: pd.Series, probs: np.ndarray, min_recall: float) -> float:
    best_threshold = 0.05
    best_f1 = -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        metrics = classification_metrics(y_true, probs, float(threshold))
        if metrics['recall'] >= min_recall and metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_threshold = float(threshold)
    if best_f1 < 0:
        for threshold in np.linspace(0.05, 0.95, 181):
            metrics = classification_metrics(y_true, probs, float(threshold))
            if metrics['recall'] > best_f1:
                best_f1 = metrics['recall']
                best_threshold = float(threshold)
    return best_threshold


def pick_fbeta_threshold(y_true: pd.Series, probs: np.ndarray, beta: float = 1.5) -> float:
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        metrics = classification_metrics(y_true, probs, float(threshold))
        p, r = metrics['precision'], metrics['recall']
        denom = (beta ** 2) * p + r
        score = (1 + beta ** 2) * p * r / denom if denom else 0.0
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    screener = pd.read_csv(args.screener_predictions)
    confirmer = pd.read_csv(args.confirmer_predictions)
    keys = ['state', 'year', 'month', 'period_label']
    merged = screener.merge(
        confirmer[keys + ['predicted_probability']],
        on=keys,
        suffixes=('_screener', '_confirmer'),
    )
    y_true = merged['outbreak_binary_t_plus_1'].astype(int)
    screener_probs = merged['predicted_probability_screener'].to_numpy()
    confirmer_probs = merged['predicted_probability_confirmer'].to_numpy()

    screener_threshold = pick_recall_threshold(y_true, screener_probs, args.min_screener_recall)
    confirmer_threshold = pick_fbeta_threshold(y_true, confirmer_probs, beta=1.5)

    screener_flag = screener_probs >= screener_threshold
    confirmer_flag = confirmer_probs >= confirmer_threshold

    output = merged.copy()
    output['screener_probability'] = screener_probs
    output['confirmer_probability'] = confirmer_probs
    output['screener_threshold'] = screener_threshold
    output['confirmer_threshold'] = confirmer_threshold
    output['screener_positive'] = screener_flag.astype(int)
    output['confirmer_positive'] = confirmer_flag.astype(int)
    output['final_alert'] = 'No Alert'
    output.loc[screener_flag, 'final_alert'] = 'Watch'
    output.loc[screener_flag & confirmer_flag, 'final_alert'] = 'Warning'

    warning_pred = (screener_flag & confirmer_flag).astype(int)
    watch_pred = screener_flag.astype(int)

    warning_metrics = classification_metrics(y_true, warning_pred.astype(float), 0.5)
    watch_metrics = classification_metrics(y_true, watch_pred.astype(float), 0.5)
    confirmer_only = classification_metrics(y_true, confirmer_probs, confirmer_threshold)
    screener_only = classification_metrics(y_true, screener_probs, screener_threshold)

    output.to_csv(args.output_dir / 'two_stage_alert_table.csv', index=False)

    summary = {
        'screener_predictions': str(args.screener_predictions),
        'confirmer_predictions': str(args.confirmer_predictions),
        'screener_threshold': screener_threshold,
        'confirmer_threshold': confirmer_threshold,
        'alert_counts': {
            'no_alert': int((output['final_alert'] == 'No Alert').sum()),
            'watch': int((output['final_alert'] == 'Watch').sum()),
            'warning': int((output['final_alert'] == 'Warning').sum()),
        },
        'screener_only_metrics': screener_only,
        'confirmer_only_metrics': confirmer_only,
        'watch_stage_metrics': watch_metrics,
        'warning_stage_metrics': warning_metrics,
    }
    (args.output_dir / 'two_stage_alert_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    print(json.dumps(summary, indent=2, default=str))


if __name__ == '__main__':
    main()
