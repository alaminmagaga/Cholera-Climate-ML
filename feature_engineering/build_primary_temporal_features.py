from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2018_2025.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'processed_data' / 'final'
OUTPUT_NAME = 'cholera_modeling_dataset_primary_2018_2025_temporal_features.csv'
QA_NAME = 'cholera_modeling_dataset_primary_2018_2025_temporal_features_qa.json'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Add temporal outbreak-history features to the primary cholera dataset.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output['period_start'] = pd.to_datetime(output['period_start'])
    output['target_period_start'] = pd.to_datetime(output['target_period_start'])
    output = output.sort_values(['state', 'period_start']).reset_index(drop=True)

    state_group = output.groupby('state', group_keys=False)

    output['current_cases_log1p'] = np.log1p(output['cholera_cases'])
    output['current_outbreak_flag'] = output['outbreak_binary'].astype(int)
    output['lag1_outbreak'] = state_group['outbreak_binary'].shift(1).fillna(0).astype(int)
    output['lag2_outbreak'] = state_group['outbreak_binary'].shift(2).fillna(0).astype(int)
    output['lag3_outbreak'] = state_group['outbreak_binary'].shift(3).fillna(0).astype(int)
    output['lag1_cases'] = state_group['cholera_cases'].shift(1).fillna(0)
    output['lag2_cases'] = state_group['cholera_cases'].shift(2).fillna(0)
    output['lag3_cases'] = state_group['cholera_cases'].shift(3).fillna(0)
    output['lag1_cases_log1p'] = np.log1p(output['lag1_cases'])
    output['lag2_cases_log1p'] = np.log1p(output['lag2_cases'])
    output['lag3_cases_log1p'] = np.log1p(output['lag3_cases'])

    # --- NEW EXPERT FEATURES ---
    # Population Normalized Case Rate
    output['lag1_cases_per_100k'] = (output['lag1_cases'] / output['population_total']) * 100000.0
    output['lag1_cases_per_100k_log1p'] = np.log1p(output['lag1_cases_per_100k'])

    # Consecutive Outbreak Streak (Lagged to prevent leakage)
    m = output['outbreak_binary'].astype(int)
    blocks = m.groupby((m != m.shift()).cumsum())
    current_streak = (blocks.cumcount() + 1) * m
    output['lag1_consecutive_outbreak_months'] = current_streak.groupby(output['state']).shift(1).fillna(0)

    # Regional Groupings
    regional_map = {
        'North-West': ['Sokoto', 'Zamfara', 'Katsina', 'Kaduna', 'Kano', 'Jigawa', 'Kebbi'],
        'North-East': ['Borno', 'Yobe', 'Adamawa', 'Bauchi', 'Gombe', 'Taraba'],
        'North-Central': ['Niger', 'Kwara', 'Kogi', 'Abuja Federal Capital Territory', 'Plateau', 'Nasarawa', 'Benue'],
        'South-West': ['Oyo', 'Ogun', 'Osun', 'Ondo', 'Ekiti', 'Lagos'],
        'South-East': ['Enugu', 'Anambra', 'Ebonyi', 'Imo', 'Abia'],
        'South-South': ['Edo', 'Delta', 'Bayelsa', 'Rivers', 'Akwa Ibom', 'Cross River']
    }
    state_to_region = {state: region for region, states in regional_map.items() for state in states}
    output['region'] = output['state'].map(state_to_region)

    output['rolling_3m_cases_sum'] = (
        state_group['cholera_cases']
        .transform(lambda series: series.shift(1).rolling(window=3, min_periods=1).sum())
        .fillna(0)
    )
    output['rolling_6m_cases_sum'] = (
        state_group['cholera_cases']
        .transform(lambda series: series.shift(1).rolling(window=6, min_periods=1).sum())
        .fillna(0)
    )
    output['rolling_3m_outbreak_sum'] = (
        state_group['outbreak_binary']
        .transform(lambda series: series.shift(1).rolling(window=3, min_periods=1).sum())
        .fillna(0)
    )
    output['rolling_6m_outbreak_sum'] = (
        state_group['outbreak_binary']
        .transform(lambda series: series.shift(1).rolling(window=6, min_periods=1).sum())
        .fillna(0)
    )
    output['rolling_3m_cases_mean'] = output['rolling_3m_cases_sum'] / 3.0
    output['rolling_6m_cases_mean'] = output['rolling_6m_cases_sum'] / 6.0
    output['rolling_3m_cases_log1p'] = np.log1p(output['rolling_3m_cases_sum'])
    output['rolling_6m_cases_log1p'] = np.log1p(output['rolling_6m_cases_sum'])

    cumulative_cases_prior = state_group['cholera_cases'].cumsum() - output['cholera_cases']
    cumulative_outbreaks_prior = state_group['outbreak_binary'].cumsum() - output['outbreak_binary']
    state_sequence = state_group.cumcount()
    denominator = state_sequence.replace(0, np.nan)
    output['state_prior_cases_mean'] = (cumulative_cases_prior / denominator).fillna(0)
    output['state_prior_outbreak_rate'] = (cumulative_outbreaks_prior / denominator).fillna(0)
    output['state_prior_cases_log1p'] = np.log1p(output['state_prior_cases_mean'])

    output['rainfall_x_poverty'] = output['rainfall_total'] * output['poverty_rate_model']
    output['humidity_x_surface_water'] = output['humidity_proxy'] * output['surface_water_occurrence_mean']
    output['temp_x_rainfall'] = output['temp_mean'] * output['rainfall_total']
    output['poor_wash_index'] = 100.0 - ((output['improved_water_access'] + output['improved_sanitation_access']) / 2.0)

    output['month_sin'] = output['month'].map(lambda month: np.sin((2.0 * np.pi * month) / 12.0))
    output['month_cos'] = output['month'].map(lambda month: np.cos((2.0 * np.pi * month) / 12.0))
    output['period_label'] = output['period_start'].dt.strftime('%Y-%m')
    output['target_period_label'] = output['target_period_start'].dt.strftime('%Y-%m')

    return output


def main() -> None:
    args = build_parser().parse_args()
    df = pd.read_csv(args.input)
    enriched = add_temporal_features(df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / OUTPUT_NAME
    qa_path = args.output_dir / QA_NAME
    enriched.to_csv(output_path, index=False)

    temporal_columns = [
        'current_cases_log1p',
        'current_outbreak_flag',
        'lag1_outbreak',
        'lag2_outbreak',
        'lag3_outbreak',
        'lag1_cases',
        'lag2_cases',
        'lag3_cases',
        'lag1_cases_log1p',
        'lag2_cases_log1p',
        'lag3_cases_log1p',
        'rolling_3m_cases_sum',
        'rolling_6m_cases_sum',
        'rolling_3m_outbreak_sum',
        'rolling_6m_outbreak_sum',
        'rolling_3m_cases_mean',
        'rolling_6m_cases_mean',
        'rolling_3m_cases_log1p',
        'rolling_6m_cases_log1p',
        'state_prior_cases_mean',
        'state_prior_outbreak_rate',
        'state_prior_cases_log1p',
        'rainfall_x_poverty',
        'humidity_x_surface_water',
        'temp_x_rainfall',
        'poor_wash_index',
        'month_sin',
        'month_cos',
        'lag1_cases_per_100k',
        'lag1_cases_per_100k_log1p',
        'lag1_consecutive_outbreak_months',
        'region',
    ]
    qa = {
        'source_dataset': str(args.input),
        'output_dataset': str(output_path),
        'row_count': int(len(enriched)),
        'temporal_feature_count': len(temporal_columns),
        'temporal_missing_counts': {column: int(enriched[column].isna().sum()) for column in temporal_columns},
        'year_range': [int(enriched['year'].min()), int(enriched['year'].max())],
        'period_count': int(enriched['period_label'].nunique()),
    }
    qa_path.write_text(json.dumps(qa, indent=2), encoding='utf-8')

    print(f'Wrote {len(enriched)} rows to {output_path}')
    print(f'Wrote QA summary to {qa_path}')


if __name__ == '__main__':
    main()
