"""Build extended 2015-2025 modeling dataset by merging hybrid cholera targets with predictors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'data'))

from build_final_modeling_dataset import (  # noqa: E402
    DEFAULT_CHIRPS,
    DEFAULT_ERA5,
    DEFAULT_JMP,
    DEFAULT_JRC,
    DEFAULT_POVERTY,
    DEFAULT_WORLDPOP,
    build_dataset,
)

DEFAULT_EXTENDED_TARGET = PROJECT_ROOT / 'data' / 'processed_data' / 'alternate_cholera' / 'extended_cholera_state_month_target_2015_2025.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'processed_data' / 'final'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Merge extended 2015-2025 cholera targets with climate and vulnerability predictors.')
    parser.add_argument('--extended-target', type=Path, default=DEFAULT_EXTENDED_TARGET)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    extended = __import__('pandas').read_csv(args.extended_target)
    temp_target = args.output_dir / '_temp_extended_ncdc.csv'
    extended[['state', 'year', 'month', 'outbreak_binary', 'cholera_cases']].to_csv(temp_target, index=False)

    dataset, qa = build_dataset(
        ncdc_path=temp_target,
        chirps_path=DEFAULT_CHIRPS,
        era5_path=DEFAULT_ERA5,
        jmp_path=DEFAULT_JMP,
        worldpop_path=DEFAULT_WORLDPOP,
        poverty_path=DEFAULT_POVERTY,
        jrc_path=DEFAULT_JRC,
    )
    temp_target.unlink(missing_ok=True)

    import pandas as pd
    dataset['period_start'] = pd.to_datetime(dict(year=dataset['year'], month=dataset['month'], day=1))
    dataset['target_period_start'] = dataset['period_start'] + pd.DateOffset(months=1)
    future = dataset[['state', 'period_start', 'outbreak_binary', 'cholera_cases']].rename(
        columns={
            'period_start': 'target_period_start',
            'outbreak_binary': 'outbreak_binary_t_plus_1',
            'cholera_cases': 'cholera_cases_t_plus_1',
        }
    )
    dataset = dataset.merge(future, on=['state', 'target_period_start'], how='left')
    dataset['target_t_plus_1_available'] = dataset['outbreak_binary_t_plus_1'].notna().astype(int)
    poverty_median = float(dataset['poverty_rate'].dropna().median())
    dataset['poverty_rate_missing_flag'] = dataset['poverty_rate'].isna().astype(int)
    dataset['poverty_rate_model'] = dataset['poverty_rate'].fillna(poverty_median)
    dataset['forecast_horizon_months'] = 1
    dataset['modeling_cohort'] = 'extended_2015_2025_hybrid'

    qa['source_target'] = str(args.extended_target)
    qa['cohort'] = 'extended_2015_2025_hybrid'

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / 'cholera_modeling_dataset_extended_2015_2025.csv'
    qa_path = args.output_dir / 'cholera_modeling_dataset_extended_2015_2025_qa.json'
    dataset.to_csv(csv_path, index=False)
    qa_path.write_text(json.dumps(qa, indent=2), encoding='utf-8')
    print(f'Wrote {len(dataset)} rows to {csv_path}')


if __name__ == '__main__':
    main()
