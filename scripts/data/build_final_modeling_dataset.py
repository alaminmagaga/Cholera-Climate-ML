from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'processed_data' / 'final'
DEFAULT_NCDC = PROJECT_ROOT / 'data' / 'processed_data' / 'ncdc' / 'ncdc_cholera_state_month_outcomes.csv'
DEFAULT_CHIRPS = PROJECT_ROOT / 'data' / 'processed_data' / 'chirps' / 'chirps_state_month_features.csv'
DEFAULT_ERA5 = PROJECT_ROOT / 'data' / 'processed_data' / 'era5' / 'era5_state_month_features.csv'
DEFAULT_JMP = PROJECT_ROOT / 'data' / 'processed_data' / 'jmp' / 'nigeria_state_jmp_wash_features.csv'
DEFAULT_WORLDPOP = PROJECT_ROOT / 'data' / 'processed_data' / 'worldpop' / 'worldpop_population_2025_adm1.csv'
DEFAULT_POVERTY = PROJECT_ROOT / 'data' / 'processed_data' / 'poverty' / 'nigeria_state_poverty_indicators.csv'
DEFAULT_JRC = PROJECT_ROOT / 'data' / 'processed_data' / 'jrc_gsw' / 'jrc_surface_water_state_features.csv'
FINAL_COLUMNS = [
    'state',
    'year',
    'month',
    'outbreak_binary',
    'cholera_cases',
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
    'poverty_rate',
    'surface_water_occurrence_mean',
    'seasonal_water_fraction',
    'maximum_water_extent_fraction',
]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_worldpop(worldpop: pd.DataFrame) -> pd.DataFrame:
    adm1 = worldpop.loc[worldpop['boundary_level'] == 'ADM1'].copy()
    adm1 = adm1.rename(columns={
        'boundary_name': 'state',
        'boundary_code': 'state_code',
        'boundary_id': 'state_id',
    })
    return adm1[['state', 'state_code', 'state_id', 'population_year','population_total', 'population_density']]


def ensure_unique(df: pd.DataFrame, keys: list[str], label: str) -> None:
    dupes = df[df.duplicated(keys, keep=False)]
    if not dupes.empty:
        raise RuntimeError(f'{label} has duplicate rows for keys {keys}')


def build_dataset(
    ncdc_path: Path,
    chirps_path: Path,
    era5_path: Path,
    jmp_path: Path,
    worldpop_path: Path,
    poverty_path: Path,
    jrc_path: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    ncdc = read_csv(ncdc_path)
    chirps = read_csv(chirps_path)
    era5 = read_csv(era5_path)
    jmp = read_csv(jmp_path)
    worldpop = prepare_worldpop(read_csv(worldpop_path))
    poverty = read_csv(poverty_path)
    jrc = read_csv(jrc_path)

    ensure_unique(ncdc, ['state', 'year', 'month'], 'NCDC')
    ensure_unique(chirps, ['state', 'year', 'month'], 'CHIRPS')
    ensure_unique(era5, ['state', 'year', 'month'], 'ERA5')
    ensure_unique(jmp, ['state'], 'JMP')
    ensure_unique(worldpop, ['state', 'population_year'], 'WorldPop')
    ensure_unique(poverty, ['state'], 'Poverty')
    ensure_unique(jrc, ['state'], 'JRC')

    merged = ncdc.merge(
        chirps[['state', 'year', 'month', 'rainfall_total', 'rainfall_anomaly', 'rainfall_lag1']],
        on=['state', 'year', 'month'],
        how='left',
        validate='one_to_one',
    )
    merged = merged.merge(
        era5[['state', 'year', 'month', 'temp_mean', 'temp_max', 'humidity_proxy']],
        on=['state', 'year', 'month'],
        how='left',
        validate='one_to_one',
    )
    merged = merged.merge(
        jmp[['state', 'improved_water_access', 'improved_sanitation_access']],
        on='state',
        how='left',
        validate='many_to_one',
    )
    merged = merged.merge(
        worldpop[['state','population_year', 'population_total', 'population_density']],
        left_on=['state', 'year'],                        
        right_on=['state', 'population_year'],
        how='left',
        validate='many_to_one',
    ).drop(columns=['population_year'])
    merged = merged.merge(
        poverty[['state', 'poverty_rate']],
        on='state',
        how='left',
        validate='many_to_one',
    )
    merged = merged.merge(
        jrc[['state', 'surface_water_occurrence_mean', 'seasonal_water_fraction', 'maximum_water_extent_fraction']],
        on='state',
        how='left',
        validate='many_to_one',
    )

    ensure_unique(merged, ['state', 'year', 'month'], 'Final merged dataset')
    merged = merged[FINAL_COLUMNS].sort_values(['year', 'month', 'state']).reset_index(drop=True)

    missing_counts = {column: int(merged[column].isna().sum()) for column in FINAL_COLUMNS}
    qa = {
        'row_count': int(len(merged)),
        'state_month_rows_expected': int(ncdc.shape[0]),
        'duplicate_state_year_month_rows': int(merged.duplicated(['state', 'year', 'month']).sum()),
        'invalid_month_rows': int((~merged['month'].between(1, 12)).sum()),
        'missing_counts': missing_counts,
        'states_with_missing_poverty_rate': sorted(merged.loc[merged['poverty_rate'].isna(), 'state'].drop_duplicates().tolist()),
        'year_range': [int(merged['year'].min()), int(merged['year'].max())],
        'month_period_count': int(merged[['year', 'month']].drop_duplicates().shape[0]),
    }
    return merged, qa


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Merge processed cholera predictors into the final state-month modeling dataset.')
    parser.add_argument('--ncdc', type=Path, default=DEFAULT_NCDC)
    parser.add_argument('--chirps', type=Path, default=DEFAULT_CHIRPS)
    parser.add_argument('--era5', type=Path, default=DEFAULT_ERA5)
    parser.add_argument('--jmp', type=Path, default=DEFAULT_JMP)
    parser.add_argument('--worldpop', type=Path, default=DEFAULT_WORLDPOP)
    parser.add_argument('--poverty', type=Path, default=DEFAULT_POVERTY)
    parser.add_argument('--jrc', type=Path, default=DEFAULT_JRC)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset, qa = build_dataset(
        ncdc_path=args.ncdc,
        chirps_path=args.chirps,
        era5_path=args.era5,
        jmp_path=args.jmp,
        worldpop_path=args.worldpop,
        poverty_path=args.poverty,
        jrc_path=args.jrc,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / 'cholera_modeling_dataset.csv'
    qa_path = args.output_dir / 'cholera_modeling_dataset_qa.json'
    dataset.to_csv(csv_path, index=False)
    qa_path.write_text(json.dumps(qa, indent=2), encoding='utf-8')

    print(f'Wrote {len(dataset)} rows to {csv_path}')
    print(f'Wrote QA summary to {qa_path}')


if __name__ == '__main__':
    main()
