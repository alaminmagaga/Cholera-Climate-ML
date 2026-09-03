from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2018_2025.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'processed_data' / 'final'
DEFAULT_OUTPUT_NAME = 'cholera_modeling_dataset_primary_2018_2025_temporal_features.csv'

REGIONAL_MAP = {
    'North-West': ['Sokoto', 'Zamfara', 'Katsina', 'Kaduna', 'Kano', 'Jigawa', 'Kebbi'],
    'North-East': ['Borno', 'Yobe', 'Adamawa', 'Bauchi', 'Gombe', 'Taraba'],
    'North-Central': ['Niger', 'Kwara', 'Kogi', 'Abuja Federal Capital Territory', 'Plateau', 'Nasarawa', 'Benue'],
    'South-West': ['Oyo', 'Ogun', 'Osun', 'Ondo', 'Ekiti', 'Lagos'],
    'South-East': ['Enugu', 'Anambra', 'Ebonyi', 'Imo', 'Abia'],
    'South-South': ['Edo', 'Delta', 'Bayelsa', 'Rivers', 'Akwa Ibom', 'Cross River'],
}

# Fallback adjacency if geospatial computation is unavailable.
STATE_NEIGHBORS = {
    'Abia': ['Akwa Ibom', 'Cross River', 'Ebonyi', 'Enugu', 'Imo', 'Rivers'],
    'Adamawa': ['Borno', 'Gombe', 'Taraba', 'Benue', 'Nasarawa'],
    'Akwa Ibom': ['Abia', 'Cross River', 'Ebonyi', 'Rivers'],
    'Anambra': ['Delta', 'Enugu', 'Imo', 'Kogi', 'Rivers'],
    'Bauchi': ['Gombe', 'Jigawa', 'Kano', 'Kaduna', 'Niger', 'Plateau', 'Taraba', 'Yobe'],
    'Bayelsa': ['Delta', 'Edo', 'Rivers'],
    'Benue': ['Adamawa', 'Cross River', 'Enugu', 'Kogi', 'Nasarawa', 'Niger', 'Taraba'],
    'Borno': ['Adamawa', 'Gombe', 'Yobe'],
    'Cross River': ['Abia', 'Akwa Ibom', 'Benue', 'Ebonyi'],
    'Delta': ['Anambra', 'Bayelsa', 'Edo', 'Imo', 'Kogi', 'Ondo', 'Rivers'],
    'Ebonyi': ['Abia', 'Akwa Ibom', 'Benue', 'Cross River', 'Enugu'],
    'Edo': ['Delta', 'Ekiti', 'Kogi', 'Ondo', 'Ogun'],
    'Ekiti': ['Edo', 'Kogi', 'Kwara', 'Ondo', 'Osun'],
    'Enugu': ['Abia', 'Anambra', 'Benue', 'Ebonyi', 'Imo', 'Kogi'],
    'Gombe': ['Adamawa', 'Bauchi', 'Borno', 'Taraba', 'Yobe'],
    'Imo': ['Abia', 'Anambra', 'Delta', 'Enugu', 'Rivers'],
    'Jigawa': ['Bauchi', 'Kano', 'Katsina', 'Yobe', 'Zamfara'],
    'Kaduna': ['Kano', 'Katsina', 'Kebbi', 'Kogi', 'Nasarawa', 'Niger', 'Plateau', 'Zamfara'],
    'Kano': ['Bauchi', 'Jigawa', 'Kaduna', 'Katsina'],
    'Katsina': ['Jigawa', 'Kaduna', 'Kano', 'Kebbi', 'Zamfara'],
    'Kebbi': ['Kaduna', 'Katsina', 'Niger', 'Sokoto', 'Zamfara'],
    'Kogi': ['Anambra', 'Benue', 'Delta', 'Edo', 'Ekiti', 'Enugu', 'Kwara', 'Nasarawa', 'Niger', 'Ondo', 'Plateau', 'Abuja Federal Capital Territory'],
    'Kwara': ['Ekiti', 'Kogi', 'Niger', 'Oyo', 'Osun'],
    'Lagos': ['Ogun'],
    'Nasarawa': ['Abuja Federal Capital Territory', 'Adamawa', 'Benue', 'Kaduna', 'Kogi', 'Niger', 'Plateau'],
    'Niger': ['Abuja Federal Capital Territory', 'Bauchi', 'Benue', 'Kaduna', 'Kebbi', 'Kogi', 'Kwara', 'Nasarawa', 'Plateau'],
    'Ogun': ['Lagos', 'Ondo', 'Osun', 'Oyo'],
    'Ondo': ['Delta', 'Edo', 'Ekiti', 'Kogi', 'Ogun', 'Osun'],
    'Osun': ['Ekiti', 'Kwara', 'Ogun', 'Ondo', 'Oyo'],
    'Oyo': ['Kwara', 'Ogun', 'Osun'],
    'Plateau': ['Bauchi', 'Kaduna', 'Kogi', 'Nasarawa', 'Niger', 'Taraba'],
    'Rivers': ['Abia', 'Akwa Ibom', 'Anambra', 'Bayelsa', 'Delta', 'Imo'],
    'Sokoto': ['Kebbi', 'Zamfara'],
    'Taraba': ['Adamawa', 'Bauchi', 'Benue', 'Gombe', 'Plateau'],
    'Yobe': ['Borno', 'Gombe', 'Jigawa'],
    'Zamfara': ['Jigawa', 'Kaduna', 'Katsina', 'Kebbi', 'Sokoto'],
    'Abuja Federal Capital Territory': ['Kaduna', 'Kogi', 'Nasarawa', 'Niger'],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Add temporal, climate-lag, and spatial spillover features to the cholera dataset.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--output-name', type=str, default=DEFAULT_OUTPUT_NAME)
    return parser


def build_state_neighbors(states: list[str]) -> dict[str, list[str]]:
    try:
        import geopandas as gpd

        boundary_path = PROJECT_ROOT / 'data' / 'boundaries' / 'geoBoundaries-NGA-ADM1' / 'geoBoundaries-NGA-ADM1_simplified.geojson'
        if boundary_path.exists():
            gdf = gpd.read_file(boundary_path)
            name_col = 'shapeName' if 'shapeName' in gdf.columns else gdf.columns[0]
            gdf = gdf[[name_col, 'geometry']].rename(columns={name_col: 'state'})
            gdf = gdf[gdf['state'].isin(states)].copy()
            neighbors: dict[str, list[str]] = {state: [] for state in states}
            for _, row in gdf.iterrows():
                touches = gdf[gdf.geometry.touches(row.geometry)]['state'].tolist()
                neighbors[row['state']] = [state for state in touches if state in states]
            if any(neighbors.values()):
                return neighbors
    except Exception:
        pass

    return {state: [neighbor for neighbor in STATE_NEIGHBORS.get(state, []) if neighbor in states] for state in states}


def add_climate_lag_features(output: pd.DataFrame, state_group) -> pd.DataFrame:
    for lag in [2, 3, 6]:
        output[f'rainfall_lag{lag}'] = state_group['rainfall_total'].shift(lag)
    for lag in [1, 2, 3]:
        output[f'temp_lag{lag}'] = state_group['temp_mean'].shift(lag)
        output[f'humidity_lag{lag}'] = state_group['humidity_proxy'].shift(lag)

    output['rainfall_cumsum_3m'] = (
        state_group['rainfall_total']
        .transform(lambda series: series.shift(1).rolling(window=3, min_periods=1).sum())
        .fillna(0)
    )
    output['rainfall_cumsum_6m'] = (
        state_group['rainfall_total']
        .transform(lambda series: series.shift(1).rolling(window=6, min_periods=1).sum())
        .fillna(0)
    )

    climatology = (
        output.groupby(['state', 'month'])['rainfall_total']
        .agg(['mean', 'std'])
        .rename(columns={'mean': 'rainfall_clim_mean', 'std': 'rainfall_clim_std'})
        .reset_index()
    )
    output = output.merge(climatology, on=['state', 'month'], how='left')
    output['rainfall_clim_std'] = output['rainfall_clim_std'].replace(0, np.nan).fillna(1.0)
    output['rainfall_zscore'] = (output['rainfall_total'] - output['rainfall_clim_mean']) / output['rainfall_clim_std']
    output['rainfall_spi_proxy'] = output['rainfall_zscore']
    output['monsoon_season_flag'] = output['month'].between(6, 9).astype(int)
    return output


def add_spatial_spillover_features(output: pd.DataFrame) -> pd.DataFrame:
    states = sorted(output['state'].unique().tolist())
    neighbors = build_state_neighbors(states)
    state_to_region = {state: region for region, region_states in REGIONAL_MAP.items() for state in region_states}

    period_lookup = output.set_index(['state', 'period_start'])
    spillover_rows = []
    for _, row in output.iterrows():
        state = row['state']
        period = row['period_start']
        neighbor_states = neighbors.get(state, [])
        neighbor_outbreaks = 0.0
        neighbor_cases = 0.0
        for neighbor in neighbor_states:
            key = (neighbor, period)
            if key in period_lookup.index:
                prior = period_lookup.loc[key]
                if isinstance(prior, pd.DataFrame):
                    prior = prior.iloc[0]
                neighbor_outbreaks += float(prior.get('lag1_outbreak', 0))
                neighbor_cases += float(prior.get('lag1_cases', 0))

        region = state_to_region.get(state)
        if region:
            region_rows = output[(output['region'] == region) & (output['period_start'] == period)]
            region_lag1_outbreak_rate = float(region_rows['lag1_outbreak'].mean()) if len(region_rows) else 0.0
        else:
            region_lag1_outbreak_rate = 0.0

        national_rows = output[output['period_start'] == period]
        national_lag1_outbreak_count = float(national_rows['lag1_outbreak'].sum()) if len(national_rows) else 0.0

        spillover_rows.append({
            'neighbor_lag1_outbreak_count': neighbor_outbreaks,
            'neighbor_lag1_cases_log1p': float(np.log1p(neighbor_cases)),
            'region_lag1_outbreak_rate': region_lag1_outbreak_rate,
            'national_lag1_outbreak_count': national_lag1_outbreak_count,
        })

    spillover_df = pd.DataFrame(spillover_rows, index=output.index)
    return pd.concat([output, spillover_df], axis=1)


def add_epidemiological_features(output: pd.DataFrame, state_group) -> pd.DataFrame:
    """PLOS/Kogi-style epidemiological dynamics: time since last event and baseline-relative burden."""

    def months_since_last_outbreak(series: pd.Series) -> pd.Series:
        values = []
        gap = 99
        for flag in series.astype(int):
            if flag >= 1:
                gap = 0
            else:
                gap = min(gap + 1, 99)
            values.append(gap)
        return pd.Series(values, index=series.index).shift(1).fillna(99)

    output['months_since_last_outbreak'] = (
        state_group['outbreak_binary'].transform(months_since_last_outbreak).fillna(99)
    )
    output['months_since_last_outbreak_log1p'] = np.log1p(output['months_since_last_outbreak'])
    output['weeks_since_last_outbreak_proxy'] = output['months_since_last_outbreak'] * 4.0

    if 'case_baseline_mean' not in output.columns:
        baseline = (
            output.groupby(['state', 'month'])['cholera_cases']
            .agg(['mean', 'std'])
            .rename(columns={'mean': 'case_baseline_mean', 'std': 'case_baseline_std'})
            .reset_index()
        )
        output = output.merge(baseline, on=['state', 'month'], how='left')
        output['case_baseline_std'] = output['case_baseline_std'].fillna(0.0)

    output['cases_vs_state_baseline_ratio'] = output['cholera_cases'] / (output['case_baseline_mean'] + 1.0)
    output['state_case_rank_in_month'] = (
        output.groupby(['year', 'month'])['cholera_cases']
        .rank(method='average', pct=True)
        .fillna(0.0)
    )
    month_totals = output.groupby(['year', 'month'])['cholera_cases'].transform('sum').replace(0, np.nan)
    output['region_cases_share'] = (
        output.groupby(['region', 'year', 'month'])['cholera_cases'].transform('sum') / month_totals
    ).fillna(0.0)
    return output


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

    output['lag1_cases_per_100k'] = (output['lag1_cases'] / output['population_total']) * 100000.0
    output['lag1_cases_per_100k_log1p'] = np.log1p(output['lag1_cases_per_100k'])

    m = output['outbreak_binary'].astype(int)
    blocks = m.groupby((m != m.shift()).cumsum())
    current_streak = (blocks.cumcount() + 1) * m
    output['lag1_consecutive_outbreak_months'] = current_streak.groupby(output['state']).shift(1).fillna(0)

    state_to_region = {state: region for region, states in REGIONAL_MAP.items() for state in states}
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

    output = add_climate_lag_features(output, state_group)
    output = add_spatial_spillover_features(output)
    output = add_epidemiological_features(output, state_group)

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
    output_path = args.output_dir / args.output_name
    qa_path = args.output_dir / args.output_name.replace('.csv', '_qa.json')
    enriched.to_csv(output_path, index=False)

    temporal_columns = [
        column for column in enriched.columns
        if column not in df.columns
    ]
    qa = {
        'source_dataset': str(args.input),
        'output_dataset': str(output_path),
        'row_count': int(len(enriched)),
        'temporal_feature_count': len(temporal_columns),
        'temporal_columns': temporal_columns,
        'temporal_missing_counts': {column: int(enriched[column].isna().sum()) for column in temporal_columns},
        'year_range': [int(enriched['year'].min()), int(enriched['year'].max())],
        'period_count': int(enriched['period_label'].nunique()),
    }
    qa_path.write_text(json.dumps(qa, indent=2), encoding='utf-8')

    print(f'Wrote {len(enriched)} rows to {output_path}')
    print(f'Wrote QA summary to {qa_path}')


if __name__ == '__main__':
    main()
