"""Run a grid of performance experiments and rank by test F1 / ROC-AUC."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
BASELINE = {'f1': 0.555, 'roc_auc': 0.668, 'model': 'extra_depth8_leaf2'}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run performance experiment grid.')
    parser.add_argument('--optuna-trials', type=int, default=12)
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
    print(f'\n>>> Experiment: {name}')
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        return {'experiment': name, 'status': 'failed'}
    summary_path = output_dir / 'research_model_summary.json'
    if not summary_path.exists():
        return {'experiment': name, 'status': 'missing_summary'}
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    metrics = summary.get('best_test_metrics', {})
    return {
        'experiment': name,
        'status': 'ok',
        'best_model': summary.get('best_model'),
        'target_column': summary.get('target_column'),
        'f1': metrics.get('f1'),
        'roc_auc': metrics.get('roc_auc'),
        'recall': metrics.get('recall'),
        'precision': metrics.get('precision'),
        'beats_baseline_f1': bool(metrics.get('f1', 0) > BASELINE['f1']),
        'beats_baseline_roc_auc': bool(metrics.get('roc_auc', 0) > BASELINE['roc_auc']),
    }


def main() -> None:
    args = build_parser().parse_args()
    trials_flag = ['--optuna-trials', str(args.optuna_trials)]

    # Rebuild features with new epidemiological columns
    for base, out in [
        ('cholera_modeling_dataset_primary_2021_2025.csv', 'cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv'),
        ('cholera_modeling_dataset_extended_2015_2025.csv', 'cholera_modeling_dataset_extended_2015_2025_enhanced_temporal_features.csv'),
    ]:
        base_path = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / base
        if base_path.exists():
            subprocess.run(
                [PYTHON, str(PROJECT_ROOT / 'feature_engineering' / 'build_primary_temporal_features.py'), '--input', str(base_path), '--output-name', out],
                cwd=PROJECT_ROOT,
                check=True,
            )

    extended_build = PROJECT_ROOT / 'scripts' / 'data' / 'build_extended_modeling_dataset.py'
    extended_csv = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_extended_2015_2025.csv'
    if not extended_csv.exists() and extended_build.exists():
        subprocess.run([PYTHON, str(extended_build)], cwd=PROJECT_ROOT, check=True)

    input_2021 = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv'
    input_ext = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_extended_2015_2025_enhanced_temporal_features.csv'
    out_root = PROJECT_ROOT / 'modeling' / 'performance_experiments'

    experiments = [
        ('full_no_smote', input_2021, out_root / 'exp01_full_no_smote', ['--feature-set', 'full', *trials_flag]),
        ('history_spatial_no_smote', input_2021, out_root / 'exp02_history_spatial', ['--feature-set', 'history_spatial', *trials_flag]),
        ('history_only_no_smote', input_2021, out_root / 'exp03_history_only', ['--feature-set', 'history_only', *trials_flag]),
        ('surge_target_no_smote', input_2021, out_root / 'exp04_surge_target', ['--use-surge-target', '--feature-set', 'full', *trials_flag]),
        ('full_fbeta2_no_smote', input_2021, out_root / 'exp05_fbeta2', ['--feature-set', 'full', '--f-beta', '2.0', *trials_flag]),
        ('extended_full_no_smote', input_ext, out_root / 'exp06_extended_full', ['--feature-set', 'full', *trials_flag]),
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
    leaderboard_path = out_root / 'performance_experiment_leaderboard.csv'
    out_root.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(leaderboard_path, index=False)

    summary = {
        'baseline_reference': BASELINE,
        'leaderboard_path': str(leaderboard_path),
        'best_experiment': ok.iloc[0].to_dict() if not ok.empty else None,
        'any_beat_baseline': bool(ok['beats_baseline_f1'].any() or ok['beats_baseline_roc_auc'].any()) if not ok.empty else False,
        'results': rows,
    }
    (out_root / 'performance_experiment_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    print('\n=== LEADERBOARD ===')
    print(ok.to_string(index=False) if not ok.empty else leaderboard.to_string(index=False))
    print(f'\nSaved to {leaderboard_path}')


if __name__ == '__main__':
    main()
