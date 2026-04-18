from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_forecast_ready.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'exploration' / 'primary_2021_2025'
TARGET_COLUMN = 'outbreak_binary_t_plus_1'
NUMERIC_FEATURES = [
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
    parser = argparse.ArgumentParser(description='Run EDA for the primary cholera forecasting dataset.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def add_period_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output['period_start'] = pd.to_datetime(dict(year=output['year'], month=output['month'], day=1))
    output['period_label'] = output['period_start'].dt.strftime('%Y-%m')
    return output


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style='whitegrid')
    df = pd.read_csv(args.input)
    df = add_period_columns(df)

    by_period = (
        df.groupby(['period_start', 'period_label'], as_index=False)
        .agg(
            state_rows=('state', 'size'),
            outbreaks_next_month=(TARGET_COLUMN, 'sum'),
            outbreak_rate_next_month=(TARGET_COLUMN, 'mean'),
            cholera_cases_next_month=('cholera_cases_t_plus_1', 'sum'),
            current_month_cases=('cholera_cases', 'sum'),
        )
        .sort_values('period_start')
    )
    by_state = (
        df.groupby('state', as_index=False)
        .agg(
            observations=('state', 'size'),
            outbreaks_next_month=(TARGET_COLUMN, 'sum'),
            outbreak_rate_next_month=(TARGET_COLUMN, 'mean'),
            current_month_cases=('cholera_cases', 'sum'),
            next_month_cases=('cholera_cases_t_plus_1', 'sum'),
        )
        .sort_values(['outbreak_rate_next_month', 'outbreaks_next_month', 'state'], ascending=[False, False, True])
    )
    missing_periods = (
        df[['target_period_start']]
        .assign(target_period=lambda data: pd.to_datetime(data['target_period_start']).dt.strftime('%Y-%m'))
    )
    numeric_correlation = (
        df[NUMERIC_FEATURES + [TARGET_COLUMN]]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .drop(labels=[TARGET_COLUMN])
        .sort_values(ascending=False)
        .rename_axis('feature')
        .reset_index(name='correlation_with_target')
    )

    summary = {
        'source_dataset': str(args.input),
        'row_count': int(len(df)),
        'state_count': int(df['state'].nunique()),
        'month_period_count': int(df['period_label'].nunique()),
        'year_range': [int(df['year'].min()), int(df['year'].max())],
        'period_range': [str(by_period['period_label'].min()), str(by_period['period_label'].max())],
        'target_positive_count': int(df[TARGET_COLUMN].sum()),
        'target_positive_rate': float(df[TARGET_COLUMN].mean()),
        'states_with_original_missing_poverty_rate': sorted(df.loc[df['poverty_rate_missing_flag'] == 1, 'state'].drop_duplicates().tolist()),
        'top_states_by_next_month_outbreak_rate': by_state.head(10).to_dict(orient='records'),
        'top_positive_correlations': numeric_correlation.head(5).to_dict(orient='records'),
        'top_negative_correlations': numeric_correlation.tail(5).to_dict(orient='records'),
    }

    summary_path = args.output_dir / 'eda_summary.json'
    by_period_path = args.output_dir / 'eda_by_period.csv'
    by_state_path = args.output_dir / 'eda_by_state.csv'
    correlation_path = args.output_dir / 'eda_feature_correlations.csv'

    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    by_period.to_csv(by_period_path, index=False)
    by_state.to_csv(by_state_path, index=False)
    numeric_correlation.to_csv(correlation_path, index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=by_period, x='period_label', y='outbreak_rate_next_month', marker='o', ax=ax, color='#0b6e4f')
    ax.set_title('Next-Month Outbreak Rate by Period')
    ax.set_xlabel('Period')
    ax.set_ylabel('Outbreak Rate')
    ax.tick_params(axis='x', rotation=60)
    save_plot(fig, args.output_dir / 'outbreak_rate_by_period.png')

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=by_period, x='period_label', y='cholera_cases_next_month', marker='o', ax=ax, color='#c1121f')
    ax.set_title('Next-Month Cholera Cases by Period')
    ax.set_xlabel('Period')
    ax.set_ylabel('Cases')
    ax.tick_params(axis='x', rotation=60)
    save_plot(fig, args.output_dir / 'cholera_cases_by_period.png')

    top_states = by_state.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=top_states, x='outbreak_rate_next_month', y='state', ax=ax, color='#1d3557')
    ax.set_title('Top 15 States by Next-Month Outbreak Rate')
    ax.set_xlabel('Outbreak Rate')
    ax.set_ylabel('State')
    save_plot(fig, args.output_dir / 'top_states_outbreak_rate.png')

    corr_plot = pd.concat([numeric_correlation.head(7), numeric_correlation.tail(7)]).drop_duplicates(subset=['feature'])
    corr_plot = corr_plot.sort_values('correlation_with_target')
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#c1121f' if value < 0 else '#0b6e4f' for value in corr_plot['correlation_with_target']]
    ax.barh(corr_plot['feature'], corr_plot['correlation_with_target'], color=colors)
    ax.set_title('Feature Correlation with Next-Month Outbreak Target')
    ax.set_xlabel('Pearson Correlation')
    ax.set_ylabel('Feature')
    save_plot(fig, args.output_dir / 'feature_target_correlations.png')

    print(f'Wrote summary to {summary_path}')
    print(f'Wrote period table to {by_period_path}')
    print(f'Wrote state table to {by_state_path}')
    print(f'Wrote correlation table to {correlation_path}')
    print(f'Wrote plots to {args.output_dir}')


if __name__ == '__main__':
    main()
