"""Round-2 performance experiments building on history_spatial best config."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
BASELINE = {'f1': 0.555, 'roc_auc': 0.668}
CURRENT_BEST = {'f1': 0.571, 'roc_auc': 0.690, 'experiment': 'history_spatial_no_smote'}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run round-2 improvement experiments.')
    parser.add_argument('--optuna-trials', type=int, default=15)
    return parser


def run_experiment(name: str, input_path: Path, output_dir: Path, extra_args: list[str]) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        PYTHON,
        str(PROJECT_ROOT / 'modeling' / 'train_research_optimized_models.py'),
        '--input', str(input_path),
        '--output-dir', str(output_dir),
        *extra_args,
    ]
    print(f'\n>>> Round-2 experiment: {name}')
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        return {'experiment': name, 'status': 'failed'}
    summary_path = output_dir / 'research_model_summary.json'
    if not summary_path.exists():
        return {'experiment': name, 'status': 'missing_summary'}
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    metrics = summary.get('best_test_metrics', {})
    f1 = float(metrics.get('f1', 0) or 0)
    roc = float(metrics.get('roc_auc', 0) or 0)
    return {
        'experiment': name,
        'status': 'ok',
        'best_model': summary.get('best_model'),
        'feature_set': summary.get('feature_set'),
        'target_column': summary.get('target_column'),
        'f1': f1,
        'roc_auc': roc,
        'recall': metrics.get('recall'),
        'precision': metrics.get('precision'),
        'beats_baseline_f1': f1 > BASELINE['f1'],
        'beats_baseline_roc_auc': roc > BASELINE['roc_auc'],
        'beats_current_best_f1': f1 > CURRENT_BEST['f1'],
        'beats_current_best_roc_auc': roc > CURRENT_BEST['roc_auc'],
    }


def main() -> None:
    args = build_parser().parse_args()
    trials = ['--optuna-trials', str(args.optuna_trials)]

    input_2021 = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv'
    input_ext = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_extended_2015_2025_enhanced_temporal_features.csv'
    out_root = PROJECT_ROOT / 'modeling' / 'performance_experiments' / 'round2'

    experiments = [
        (
            'history_spatial_climate',
            input_2021,
            out_root / 'exp01_history_spatial_climate',
            ['--feature-set', 'history_spatial_climate', *trials],
        ),
        (
            'history_spatial_region_cal',
            input_2021,
            out_root / 'exp02_history_spatial_region_cal',
            ['--feature-set', 'history_spatial', '--region-calibration', *trials],
        ),
        (
            'history_spatial_deep_tune',
            input_2021,
            out_root / 'exp03_history_spatial_deep_tune',
            ['--feature-set', 'history_spatial', '--optuna-trials', str(max(args.optuna_trials, 25))],
        ),
        (
            'surge_target_history_spatial',
            input_2021,
            out_root / 'exp04_surge_target_history_spatial',
            ['--use-surge-target', '--feature-set', 'history_spatial', *trials],
        ),
        (
            'extended_history_spatial',
            input_ext,
            out_root / 'exp05_extended_history_spatial',
            ['--feature-set', 'history_spatial', *trials],
        ),
    ]

    rows = []
    for name, inp, out_dir, extra in experiments:
        if not inp.exists():
            rows.append({'experiment': name, 'status': 'skipped_missing_input'})
            continue
        rows.append(run_experiment(name, inp, out_dir, extra))

    leaderboard = pd.DataFrame(rows)
    ok = leaderboard[leaderboard['status'] == 'ok'].copy()
    if not ok.empty:
        ok = ok.sort_values(['f1', 'roc_auc'], ascending=False).reset_index(drop=True)

    out_root.mkdir(parents=True, exist_ok=True)
    leaderboard_path = out_root / 'round2_leaderboard.csv'
    leaderboard.to_csv(leaderboard_path, index=False)

    summary = {
        'baseline_reference': BASELINE,
        'current_best_reference': CURRENT_BEST,
        'leaderboard_path': str(leaderboard_path),
        'best_experiment': ok.iloc[0].to_dict() if not ok.empty else None,
        'any_beat_current_best': bool(
            ok['beats_current_best_f1'].any() or ok['beats_current_best_roc_auc'].any()
        ) if not ok.empty else False,
        'results': rows,
    }
    (out_root / 'round2_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')

    print('\n=== ROUND-2 LEADERBOARD ===')
    print(ok.to_string(index=False) if not ok.empty else leaderboard.to_string(index=False))
    print(f'\nSaved to {leaderboard_path}')


if __name__ == '__main__':
    main()
