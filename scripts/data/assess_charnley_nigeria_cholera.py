from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALT = PROJECT_ROOT / 'data' / 'external' / 'cholera_data_drc_nga' / 'Cholera data, DRC & NGA' / 'NGA-Table 1.csv'
DEFAULT_BOUNDARIES = PROJECT_ROOT / 'data' / 'boundaries' / 'geoBoundaries-NGA-ADM1' / 'geoBoundaries-NGA-ADM1.geojson'
DEFAULT_CURRENT = PROJECT_ROOT / 'data' / 'processed_data' / 'ncdc' / 'ncdc_cholera_state_month_outcomes.csv'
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


def load_boundary_states(path: Path) -> set[str]:
    obj = json.loads(path.read_text(encoding='utf-8'))
    return {feature['properties']['shapeName'] for feature in obj['features']}


def clean_state(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    return STATE_ALIASES.get(text, text)


def build_outputs(alt_path: Path, boundaries_path: Path, current_path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    boundary_states = load_boundary_states(boundaries_path)
    df = pd.read_csv(alt_path)
    for col in ['Cases', 'Deaths', 'Year']:
        df[f'{col}_num'] = pd.to_numeric(df[col].astype(str).str.replace(',', '', regex=False), errors='coerce')
    df['month'] = df['Date'].astype(str).str.extract(r'([A-Za-z]{3})')[0].map(MONTH_MAP)
    df['year'] = df['Year_num'].astype('Int64')
    df['state_clean'] = df['State'].map(clean_state)
    df['state_is_boundary_match'] = df['state_clean'].isin(boundary_states)

    usable = df[
        df['state_clean'].notna()
        & df['state_is_boundary_match']
        & df['Cases_num'].notna()
        & df['year'].notna()
        & df['month'].notna()
    ].copy()

    aggregated = usable.groupby(['state_clean', 'year', 'month'], as_index=False).agg(
        alt_source_row_count=('Entry ID', 'size'),
        cholera_cases_alt_sum=('Cases_num', 'sum'),
        cholera_deaths_alt_sum=('Deaths_num', 'sum'),
        references=('Reference', lambda s: ' | '.join(sorted({str(v) for v in s.dropna() if str(v).strip()}))),
    )
    aggregated = aggregated.rename(columns={'state_clean': 'state'})
    aggregated = aggregated.sort_values(['year', 'month', 'state']).reset_index(drop=True)

    current = pd.read_csv(current_path)
    current_periods = set(map(tuple, current[['year', 'month']].drop_duplicates().itertuples(index=False, name=None)))
    alt_periods = set(map(tuple, aggregated[['year', 'month']].drop_duplicates().itertuples(index=False, name=None)))
    unmatched_state_labels = sorted({str(v).strip() for v in df.loc[df['state_clean'].notna() & ~df['state_is_boundary_match'], 'State'] if str(v).strip()})

    summary = {
        'alternate_source_path': str(alt_path),
        'total_rows_raw': int(len(df)),
        'rows_with_state_and_cases_and_month': int(len(usable)),
        'aggregated_state_month_rows': int(len(aggregated)),
        'aggregated_year_range': [int(aggregated['year'].min()), int(aggregated['year'].max())],
        'aggregated_distinct_states': int(aggregated['state'].nunique()),
        'aggregated_distinct_periods': int(aggregated[['year', 'month']].drop_duplicates().shape[0]),
        'periods_only_in_alternate_source_count': int(len(alt_periods - current_periods)),
        'periods_only_in_alternate_source': sorted([{'year': int(y), 'month': int(m)} for y, m in alt_periods - current_periods], key=lambda x: (x['year'], x['month'])),
        'periods_overlapping_current_count': int(len(alt_periods & current_periods)),
        'periods_overlapping_current': sorted([{'year': int(y), 'month': int(m)} for y, m in alt_periods & current_periods], key=lambda x: (x['year'], x['month'])),
        'unmatched_state_labels': unmatched_state_labels,
        'notes': [
            'The Charnley Nigeria table is heterogeneous and mixes national, state, and some LGA-level rows.',
            'This cleaned candidate backfill keeps only rows whose normalized state label matches the ADM1 boundary list and has numeric cases plus parsable year-month.',
            'Aggregated counts should be treated as candidate backfill or validation inputs, not automatically equivalent to the NCDC state-month target without additional manual review.',
        ],
    }
    return aggregated, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Assess the Charnley Nigeria cholera dataset as an alternate backfill source.')
    parser.add_argument('--alternate', type=Path, default=DEFAULT_ALT)
    parser.add_argument('--boundaries', type=Path, default=DEFAULT_BOUNDARIES)
    parser.add_argument('--current', type=Path, default=DEFAULT_CURRENT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    aggregated, summary = build_outputs(args.alternate, args.boundaries, args.current)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / 'charnley_nigeria_candidate_state_month_backfill.csv'
    summary_path = args.output_dir / 'charnley_nigeria_candidate_state_month_backfill_summary.json'
    aggregated.to_csv(csv_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Wrote {len(aggregated)} candidate state-month rows to {csv_path}')
    print(f'Wrote summary to {summary_path}')


if __name__ == '__main__':
    main()
