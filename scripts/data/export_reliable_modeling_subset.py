from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'processed_data' / 'final'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Export a year-filtered modeling dataset subset.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--min-year', dest='min_year', type=int, required=True)
    parser.add_argument('--max-year', dest='max_year', type=int, required=True)
    parser.add_argument('--tag', type=str, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    df = pd.read_csv(args.input)
    subset = df[(df['year'] >= args.min_year) & (df['year'] <= args.max_year)].copy()
    subset = subset.sort_values(['year', 'month', 'state']).reset_index(drop=True)
    qa = {
        'source_dataset': str(args.input),
        'min_year': args.min_year,
        'max_year': args.max_year,
        'row_count': int(len(subset)),
        'month_period_count': int(subset[['year', 'month']].drop_duplicates().shape[0]),
        'year_range': [int(subset['year'].min()), int(subset['year'].max())],
        'duplicate_state_year_month_rows': int(subset.duplicated(['state', 'year', 'month']).sum()),
        'missing_counts': {column: int(subset[column].isna().sum()) for column in subset.columns},
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f'cholera_modeling_dataset_{args.tag}.csv'
    qa_path = args.output_dir / f'cholera_modeling_dataset_{args.tag}_qa.json'
    subset.to_csv(csv_path, index=False)
    qa_path.write_text(json.dumps(qa, indent=2), encoding='utf-8')

    print(f'Wrote {len(subset)} rows to {csv_path}')
    print(f'Wrote QA summary to {qa_path}')


if __name__ == '__main__':
    main()