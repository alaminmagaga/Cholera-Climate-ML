from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_forecast_ready.csv'
DEFAULT_EDA_OUTPUT = PROJECT_ROOT / 'exploration' / 'primary_2021_2025'
DEFAULT_MODEL_OUTPUT = PROJECT_ROOT / 'modeling' / 'primary_2021_2025'
DEFAULT_MODELS_DIR = PROJECT_ROOT / 'Models'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run the primary cholera ML workflow: EDA then baseline model training.')
    parser.add_argument('--input', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--eda-output-dir', type=Path, default=DEFAULT_EDA_OUTPUT)
    parser.add_argument('--model-output-dir', type=Path, default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--test-periods', type=int, default=8)
    return parser


def run_step(command: list[str]) -> None:
    subprocess.run(command, check=True)


def main() -> None:
    args = build_parser().parse_args()
    eda_script = PROJECT_ROOT / 'exploration' / 'run_primary_eda.py'
    modeling_script = PROJECT_ROOT / 'modeling' / 'train_primary_baselines.py'

    run_step([
        sys.executable,
        str(eda_script),
        '--input',
        str(args.input),
        '--output-dir',
        str(args.eda_output_dir),
    ])
    run_step([
        sys.executable,
        str(modeling_script),
        '--input',
        str(args.input),
        '--output-dir',
        str(args.model_output_dir),
        '--models-dir',
        str(args.models_dir),
        '--test-periods',
        str(args.test_periods),
    ])

    print('Primary cholera ML pipeline completed successfully.')


if __name__ == '__main__':
    main()
