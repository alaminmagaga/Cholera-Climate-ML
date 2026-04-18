from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GINA_RAW = PROJECT_ROOT / 'data' / 'external' / 'cholera_data_drc_nga' / 'Cholera data, DRC & NGA' / 'NGA-Table 1.csv'
DEFAULT_GINA_BACKFILL = PROJECT_ROOT / 'data' / 'processed_data' / 'alternate_cholera' / 'charnley_nigeria_candidate_state_month_backfill.csv'
DEFAULT_NCDC_RELIABLE = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_reliable_2021_2025.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'processed_data' / 'alternate_cholera'
MONTH_MAP = {'Jan':1,'Feb':2,'Mar':3,'Apr':4,'May':5,'Jun':6,'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}
STATE_ALIASES = {
    'Akwa': 'Akwa Ibom',
    'Federal Capital Territory': 'Abuja Federal Capital Territory',
    'FCT': 'Abuja Federal Capital Territory',
    'Kebi': 'Kebbi',
    'Jugawa': 'Jigawa',
    'Osum': 'Osun',
}


def clean_state(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    return STATE_ALIASES.get(text, text)


def export_gina_raw_slice(raw_path: Path, output_dir: Path) -> dict[str, object]:
    df = pd.read_csv(raw_path)
    df['Year_num'] = pd.to_numeric(df['Year'].astype(str).str.replace(',', '', regex=False), errors='coerce')
    df['month'] = df['Date'].astype(str).str.extract(r'([A-Za-z]{3})')[0].map(MONTH_MAP)
    df['state_clean'] = df['State'].map(clean_state)
    slice_df = df[df['Year_num'].between(2015, 2025, inclusive='both')].copy()
    out_path = output_dir / 'gina_nigeria_cholera_raw_2015_2021.csv'
    slice_df.to_csv(out_path, index=False)
    return {
        'output_path': str(out_path),
        'row_count': int(len(slice_df)),
        'year_range': [int(slice_df['Year_num'].min()), int(slice_df['Year_num'].max())],
        'note': 'The Gina/Charnley Nigeria source available in the repository ends in 2021; there are no Gina rows for 2022-2025 in this source.'
    }


def build_extended_target(gina_backfill_path: Path, ncdc_reliable_path: Path, output_dir: Path) -> dict[str, object]:
    gina = pd.read_csv(gina_backfill_path)
    ncdc = pd.read_csv(ncdc_reliable_path)

    gina = gina[gina['year'].between(2015, 2020, inclusive='both')].copy()
    gina['year'] = gina['year'].astype(int)
    gina['month'] = gina['month'].astype(int)
    gina['outbreak_binary'] = (gina['cholera_cases_alt_sum'] > 0).astype(int)
    gina['cholera_cases'] = gina['cholera_cases_alt_sum'].astype(float)
    gina['cholera_deaths'] = gina['cholera_deaths_alt_sum'].fillna(0).astype(float)
    gina['source_dataset'] = 'gina_charnley_candidate_backfill'
    gina['source_detail'] = 'Aggregated from cleaned Gina/Charnley Nigeria rows with ADM1 state matches only'
    gina = gina[[
        'state', 'year', 'month', 'outbreak_binary', 'cholera_cases', 'cholera_deaths',
        'source_dataset', 'source_detail', 'alt_source_row_count', 'references'
    ]].rename(columns={'alt_source_row_count': 'source_row_count'})

    ncdc_target = ncdc[ncdc['year'].between(2021, 2025, inclusive='both')].copy()
    ncdc_target['cholera_deaths'] = pd.NA
    ncdc_target['source_dataset'] = 'ncdc_audited_reliable'
    ncdc_target['source_detail'] = 'Audited NCDC-derived target restricted to 2021-2025'
    ncdc_target['source_row_count'] = 1
    ncdc_target['references'] = pd.NA
    ncdc_target = ncdc_target[[
        'state', 'year', 'month', 'outbreak_binary', 'cholera_cases', 'cholera_deaths',
        'source_dataset', 'source_detail', 'source_row_count', 'references'
    ]]

    combined = pd.concat([gina, ncdc_target], ignore_index=True)
    combined = combined.sort_values(['year', 'month', 'state']).reset_index(drop=True)

    overlap = combined[combined.duplicated(['state', 'year', 'month'], keep=False)]
    if not overlap.empty:
        raise RuntimeError('Extended target has duplicate state-year-month rows')

    out_path = output_dir / 'extended_cholera_state_month_target_2015_2025.csv'
    qa_path = output_dir / 'extended_cholera_state_month_target_2015_2025_summary.json'
    combined.to_csv(out_path, index=False)
    summary = {
        'output_path': str(out_path),
        'row_count': int(len(combined)),
        'year_range': [int(combined['year'].min()), int(combined['year'].max())],
        'month_period_count': int(combined[['year', 'month']].drop_duplicates().shape[0]),
        'gina_rows': int(len(gina)),
        'ncdc_rows': int(len(ncdc_target)),
        'gina_periods': int(gina[['year', 'month']].drop_duplicates().shape[0]),
        'ncdc_periods': int(ncdc_target[['year', 'month']].drop_duplicates().shape[0]),
        'notes': [
            'This is a hybrid target table, not a single-source surveillance dataset.',
            'Pre-2021 rows come from the cleaned Gina/Charnley candidate backfill.',
            '2021-2025 rows come from the audited NCDC-derived reliable target table.',
            'The Gina source available locally ends in 2021, so 2022-2025 cannot be Gina-only.',
        ],
    }
    qa_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Export Gina 2015-2021 raw slice and a hybrid 2015-2025 cholera target table.')
    parser.add_argument('--gina-raw', type=Path, default=DEFAULT_GINA_RAW)
    parser.add_argument('--gina-backfill', type=Path, default=DEFAULT_GINA_BACKFILL)
    parser.add_argument('--ncdc-reliable', type=Path, default=DEFAULT_NCDC_RELIABLE)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_summary = export_gina_raw_slice(args.gina_raw, args.output_dir)
    extended_summary = build_extended_target(args.gina_backfill, args.ncdc_reliable, args.output_dir)
    bundle = {
        'gina_raw_slice': raw_summary,
        'extended_target': extended_summary,
    }
    bundle_path = args.output_dir / 'gina_2015_2025_bundle_summary.json'
    bundle_path.write_text(json.dumps(bundle, indent=2), encoding='utf-8')
    print(f"Wrote Gina raw slice to {raw_summary['output_path']}")
    print(f"Wrote extended target to {extended_summary['output_path']}")
    print(f"Wrote bundle summary to {bundle_path}")


if __name__ == '__main__':
    main()
