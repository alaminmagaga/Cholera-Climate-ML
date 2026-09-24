"""Generate two-stage cholera alert tables from screener and confirmer models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from joblib import load

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'modeling') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'modeling'))

from enhanced_model_utils import apply_calibrator, apply_region_calibrators

DEFAULT_ENHANCED_MODEL = PROJECT_ROOT / 'Models' / 'stacked_ensemble_primary_2021_2025_enhanced.joblib'
DEFAULT_SINGLE_MODEL = PROJECT_ROOT / 'Models' / 'extra_depth8_leaf2_primary_2018_2025_accuracy_optimized.joblib'
DEFAULT_PREDICTIONS = PROJECT_ROOT / 'modeling' / 'primary_2021_2025_enhanced' / 'enhanced_best_model_test_predictions.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'docs' / 'research_outputs' / 'primary_2021_2025_enhanced'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Build two-stage Watch/Warning alert tables.')
    parser.add_argument('--predictions', type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--watch-quantile', type=float, default=0.70)
    parser.add_argument('--warning-quantile', type=float, default=0.85)
    return parser


def assign_alerts(probabilities: pd.Series, watch_q: float, warning_q: float) -> pd.Series:
    watch_threshold = float(probabilities.quantile(watch_q))
    warning_threshold = float(probabilities.quantile(warning_q))
    alerts = pd.Series('No Alert', index=probabilities.index)
    alerts[probabilities >= watch_threshold] = 'Watch'
    alerts[probabilities >= warning_threshold] = 'Warning'
    return alerts


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(args.predictions)
    screener_probs = predictions['stack_probability'] if 'stack_probability' in predictions.columns else predictions['calibrated_probability']
    confirmer_probs = predictions['calibrated_probability']

    output = predictions.copy()
    output['screener_probability'] = screener_probs
    output['confirmer_probability'] = confirmer_probs
    output['stage1_alert'] = assign_alerts(screener_probs, args.watch_quantile, 1.0)
    output['stage2_alert'] = assign_alerts(confirmer_probs, args.watch_quantile, args.warning_quantile)
    output['final_alert'] = output['stage1_alert']
    output.loc[output['stage2_alert'] == 'Warning', 'final_alert'] = 'Warning'
    output.loc[(output['stage1_alert'] == 'Watch') & (output['stage2_alert'] == 'Watch'), 'final_alert'] = 'Watch'

    alert_path = args.output_dir / 'two_stage_alert_table.csv'
    output.to_csv(alert_path, index=False)

    summary = {
        'predictions_path': str(args.predictions),
        'alert_table_path': str(alert_path),
        'watch_count': int((output['final_alert'] == 'Watch').sum()),
        'warning_count': int((output['final_alert'] == 'Warning').sum()),
        'no_alert_count': int((output['final_alert'] == 'No Alert').sum()),
    }
    (args.output_dir / 'two_stage_alert_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
