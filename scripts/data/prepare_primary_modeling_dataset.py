from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_reliable_2021_2025.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'processed_data' / 'final'
PRIMARY_TAG = 'primary_2021_2025'
FORECAST_TAG = 'primary_2021_2025_forecast_ready'
FEATURE_COLUMNS = [
    'rainfall_total',
    'rainfall_anomaly',
    'rainfall_lag1',
    'temp_mean',
    'temp_max',
    'humidity_proxy',
    'improved_water_access',
    'improved_sanitation_access',
    'population_total',
    'population_density',
    'poverty_rate_model',
    'surface_water_occurrence_mean',
    'seasonal_water_fraction',
    'maximum_water_extent_fraction',
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Prepare the paper-ready primary cholera modeling dataset with next-month targets and explicit poverty imputation.'
    )
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def ensure_unique(df: pd.DataFrame, keys: list[str], label: str) -> None:
    duplicates = df[df.duplicated(keys, keep=False)]
    if not duplicates.empty:
        raise RuntimeError(f'{label} has duplicate rows for keys {keys}')


def add_next_month_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['period_start'] = pd.to_datetime(dict(year=df['year'], month=df['month'], day=1))
    df['target_period_start'] = df['period_start'] + pd.DateOffset(months=1)

    future = df[['state', 'period_start', 'outbreak_binary', 'cholera_cases']].rename(
        columns={
            'period_start': 'target_period_start',
            'outbreak_binary': 'outbreak_binary_t_plus_1',
            'cholera_cases': 'cholera_cases_t_plus_1',
        }
    )
    merged = df.merge(future, on=['state', 'target_period_start'], how='left', validate='one_to_one')
    merged['target_t_plus_1_available'] = merged['outbreak_binary_t_plus_1'].notna().astype(int)
    return merged


def prepare_primary_dataset(df: pd.DataFrame, source_path: Path) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame, dict[str, object]]:
    ensure_unique(df, ['state', 'year', 'month'], 'Reliable modeling dataset')

    state_poverty = df[['state', 'poverty_rate']].drop_duplicates().reset_index(drop=True)
    poverty_median = float(state_poverty['poverty_rate'].dropna().median())

    primary = df.sort_values(['state', 'year', 'month']).reset_index(drop=True).copy()
    primary['poverty_rate_missing_flag'] = primary['poverty_rate'].isna().astype(int)
    primary['poverty_rate_model'] = primary['poverty_rate'].fillna(poverty_median)
    primary = add_next_month_targets(primary)

    primary['forecast_horizon_months'] = 1
    primary['modeling_cohort'] = PRIMARY_TAG
    primary['poverty_imputation_strategy'] = 'national_state_median_with_missingness_flag'
    primary['poverty_imputation_value'] = poverty_median
    primary = primary.sort_values(['year', 'month', 'state']).reset_index(drop=True)

    forecast_ready = primary.loc[primary['target_t_plus_1_available'] == 1].copy()
    forecast_ready['modeling_cohort'] = FORECAST_TAG

    primary_qa = {
        'source_dataset': str(source_path),
        'row_count': int(len(primary)),
        'year_range': [int(primary['year'].min()), int(primary['year'].max())],
        'month_period_count': int(primary[['year', 'month']].drop_duplicates().shape[0]),
        'duplicate_state_year_month_rows': int(primary.duplicated(['state', 'year', 'month']).sum()),
        'missing_counts': {column: int(primary[column].isna().sum()) for column in primary.columns},
        'states_with_original_missing_poverty_rate': sorted(primary.loc[primary['poverty_rate_missing_flag'] == 1, 'state'].drop_duplicates().tolist()),
        'target_t_plus_1_available_rows': int(primary['target_t_plus_1_available'].sum()),
        'target_t_plus_1_missing_rows': int((primary['target_t_plus_1_available'] == 0).sum()),
        'poverty_imputation_strategy': 'national_state_median_with_missingness_flag',
        'poverty_imputation_value': poverty_median,
    }

    forecast_qa = {
        'source_dataset': str(source_path),
        'derived_from': f'cholera_modeling_dataset_{PRIMARY_TAG}.csv',
        'row_count': int(len(forecast_ready)),
        'year_range': [int(forecast_ready['year'].min()), int(forecast_ready['year'].max())],
        'month_period_count': int(forecast_ready[['year', 'month']].drop_duplicates().shape[0]),
        'duplicate_state_year_month_rows': int(forecast_ready.duplicated(['state', 'year', 'month']).sum()),
        'missing_counts': {column: int(forecast_ready[column].isna().sum()) for column in forecast_ready.columns},
        'feature_missing_counts_for_model_use': {column: int(forecast_ready[column].isna().sum()) for column in FEATURE_COLUMNS},
        'states_with_original_missing_poverty_rate': sorted(forecast_ready.loc[forecast_ready['poverty_rate_missing_flag'] == 1, 'state'].drop_duplicates().tolist()),
        'target_column': 'outbreak_binary_t_plus_1',
        'poverty_imputation_strategy': 'national_state_median_with_missingness_flag',
        'poverty_imputation_value': poverty_median,
    }
    return primary, primary_qa, forecast_ready, forecast_qa


def main() -> None:
    args = build_parser().parse_args()
    df = pd.read_csv(args.input)
    primary, primary_qa, forecast_ready, forecast_qa = prepare_primary_dataset(df, args.input)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    primary_path = args.output_dir / f'cholera_modeling_dataset_{PRIMARY_TAG}.csv'
    primary_qa_path = args.output_dir / f'cholera_modeling_dataset_{PRIMARY_TAG}_qa.json'
    forecast_path = args.output_dir / f'cholera_modeling_dataset_{FORECAST_TAG}.csv'
    forecast_qa_path = args.output_dir / f'cholera_modeling_dataset_{FORECAST_TAG}_qa.json'

    primary.to_csv(primary_path, index=False)
    primary_qa_path.write_text(json.dumps(primary_qa, indent=2), encoding='utf-8')
    forecast_ready.to_csv(forecast_path, index=False)
    forecast_qa_path.write_text(json.dumps(forecast_qa, indent=2), encoding='utf-8')

    print(f'Wrote {len(primary)} rows to {primary_path}')
    print(f'Wrote QA summary to {primary_qa_path}')
    print(f'Wrote {len(forecast_ready)} rows to {forecast_path}')
    print(f'Wrote QA summary to {forecast_qa_path}')


if __name__ == '__main__':
    main()
