"""Run the full enhanced modeling pipeline end-to-end."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run_step(label: str, command: list[str]) -> None:
    print(f'\n=== {label} ===')
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if result.returncode != 0:
        raise RuntimeError(f'Step failed: {label}')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run enhanced cholera modeling pipeline.')
    parser.add_argument('--cohort', choices=['2021_2025', '2018_2025'], default='2021_2025')
    parser.add_argument('--use-smote', action='store_true')
    parser.add_argument('--skip-optuna', action='store_true')
    parser.add_argument('--optuna-trials', type=int, default=15)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.cohort == '2021_2025':
        base_input = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025.csv'
        enhanced_output = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv'
        modeling_output = PROJECT_ROOT / 'modeling' / 'primary_2021_2025_enhanced'
    else:
        base_input = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2018_2025.csv'
        enhanced_output = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2018_2025_enhanced_temporal_features.csv'
        modeling_output = PROJECT_ROOT / 'modeling' / 'primary_2018_2025_enhanced'

    run_step(
        'Build enhanced temporal features',
        [
            PYTHON,
            str(PROJECT_ROOT / 'feature_engineering' / 'build_primary_temporal_features.py'),
            '--input', str(base_input),
            '--output-name', enhanced_output.name,
        ],
    )

    train_cmd = [
        PYTHON,
        str(PROJECT_ROOT / 'modeling' / 'train_enhanced_models.py'),
        '--input', str(enhanced_output),
        '--output-dir', str(modeling_output),
    ]
    if args.use_smote:
        train_cmd.append('--use-smote')
    if args.skip_optuna:
        train_cmd.append('--skip-optuna')
    train_cmd.extend(['--optuna-trials', str(args.optuna_trials)])
    run_step('Train enhanced models', train_cmd)

    run_step(
        'Run ablation study',
        [
            PYTHON,
            str(PROJECT_ROOT / 'modeling' / 'run_ablation_study.py'),
            '--input', str(enhanced_output),
            '--output-dir', str(modeling_output),
        ],
    )

    run_step(
        'Train count regression model',
        [
            PYTHON,
            str(PROJECT_ROOT / 'modeling' / 'train_count_regression.py'),
            '--input', str(enhanced_output),
            '--output-dir', str(modeling_output),
        ],
    )

    run_step(
        'Generate two-stage alerts',
        [
            PYTHON,
            str(PROJECT_ROOT / 'modeling' / 'generate_two_stage_alerts.py'),
            '--predictions', str(modeling_output / 'enhanced_best_model_test_predictions.csv'),
            '--output-dir', str(PROJECT_ROOT / 'docs' / 'research_outputs' / modeling_output.name),
        ],
    )

    print(f'\nEnhanced pipeline complete. Outputs in {modeling_output}')


if __name__ == '__main__':
    main()
