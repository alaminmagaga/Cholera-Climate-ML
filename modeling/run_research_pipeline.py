"""Run research-backed pipeline: extended data + enhanced features + tuned boosting + weighted blend."""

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
    parser = argparse.ArgumentParser(description='Run research-backed cholera modeling pipeline.')
    parser.add_argument('--cohort', choices=['2021_2025', 'extended_2015_2025'], default='2021_2025')
    parser.add_argument('--use-smote', action='store_true')
    parser.add_argument('--use-surge-target', action='store_true')
    parser.add_argument('--optuna-trials', type=int, default=25)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.cohort == 'extended_2015_2025':
        run_step('Build extended modeling dataset', [PYTHON, str(PROJECT_ROOT / 'scripts' / 'data' / 'build_extended_modeling_dataset.py')])
        base_input = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_extended_2015_2025.csv'
        enhanced_name = 'cholera_modeling_dataset_extended_2015_2025_enhanced_temporal_features.csv'
        output_dir = PROJECT_ROOT / 'modeling' / 'extended_2015_2025_research'
    else:
        base_input = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025.csv'
        enhanced_name = 'cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv'
        output_dir = PROJECT_ROOT / 'modeling' / 'primary_2021_2025_research'

    run_step(
        'Build enhanced temporal features',
        [PYTHON, str(PROJECT_ROOT / 'feature_engineering' / 'build_primary_temporal_features.py'), '--input', str(base_input), '--output-name', enhanced_name],
    )

    enhanced_input = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / enhanced_name
    train_cmd = [
        PYTHON, str(PROJECT_ROOT / 'modeling' / 'train_research_optimized_models.py'),
        '--input', str(enhanced_input), '--output-dir', str(output_dir), '--optuna-trials', str(args.optuna_trials),
    ]
    if args.use_smote:
        train_cmd.append('--use-smote')
    if args.use_surge_target:
        train_cmd.append('--use-surge-target')
    run_step('Train research-optimized models', train_cmd)
    print(f'\nResearch pipeline complete. Results in {output_dir}')


if __name__ == '__main__':
    main()
