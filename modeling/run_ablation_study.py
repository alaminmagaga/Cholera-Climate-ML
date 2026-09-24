"""Run feature-set ablation studies for cholera outbreak prediction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'modeling') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'modeling'))

from cholera_model_config import ABLATION_FEATURE_SETS, RANDOM_STATE, TARGET_COLUMN
from enhanced_model_utils import (
    CandidateSpec,
    add_time_columns,
    available_feature_columns,
    build_cv_splits,
    build_pipeline,
    classification_metrics,
    time_partition,
)

DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'modeling' / 'primary_2021_2025_enhanced'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run ablation studies across feature groups.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--test-periods', type=int, default=8)
    parser.add_argument('--calibration-periods', type=int, default=4)
    parser.add_argument('--cv-folds', type=int, default=4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = add_time_columns(pd.read_csv(args.input))
    search_df, calibration_df, test_df, search_periods, _, _ = time_partition(
        df, args.test_periods, args.calibration_periods
    )
    cv_splits = build_cv_splits(search_periods, args.cv_folds)

    rows = []
    for feature_set_name, requested_columns in ABLATION_FEATURE_SETS.items():
        feature_columns = available_feature_columns(df, requested_columns)
        spec = CandidateSpec(
            f'ablation_{feature_set_name}',
            'tree',
            ExtraTreesClassifier(
                n_estimators=500,
                max_depth=8,
                min_samples_leaf=2,
                class_weight='balanced_subsample',
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        )

        cv_scores = []
        for train_periods, validation_periods in cv_splits:
            fold_train = search_df[search_df['period_start'].isin(train_periods)]
            fold_valid = search_df[search_df['period_start'].isin(validation_periods)]
            pipeline = build_pipeline(spec, feature_columns)
            pipeline.fit(fold_train[feature_columns], fold_train[TARGET_COLUMN].astype(int))
            valid_probs = pipeline.predict_proba(fold_valid[feature_columns])[:, 1]
            threshold = 0.5
            fold_metrics = classification_metrics(fold_valid[TARGET_COLUMN].astype(int), valid_probs, threshold)
            cv_scores.append(fold_metrics['average_precision'])

        pipeline = build_pipeline(spec, feature_columns)
        pipeline.fit(search_df[feature_columns], search_df[TARGET_COLUMN].astype(int))
        calibration_probs = pipeline.predict_proba(calibration_df[feature_columns])[:, 1]
        cal_threshold = 0.5
        cal_metrics = classification_metrics(calibration_df[TARGET_COLUMN].astype(int), calibration_probs, cal_threshold)
        test_probs = pipeline.predict_proba(test_df[feature_columns])[:, 1]
        test_metrics = classification_metrics(test_df[TARGET_COLUMN].astype(int), test_probs, cal_threshold)

        rows.append({
            'feature_set': feature_set_name,
            'feature_count': len(feature_columns),
            'mean_cv_average_precision': float(pd.Series(cv_scores).mean()),
            'calibration_f1': cal_metrics['f1'],
            'test_f1': test_metrics['f1'],
            'test_recall': test_metrics['recall'],
            'test_precision': test_metrics['precision'],
            'test_roc_auc': test_metrics['roc_auc'],
            'test_average_precision': test_metrics['average_precision'],
        })

    ablation_df = pd.DataFrame(rows).sort_values('test_f1', ascending=False).reset_index(drop=True)
    ablation_path = args.output_dir / 'ablation_study_results.csv'
    ablation_df.to_csv(ablation_path, index=False)

    summary = {
        'source_dataset': str(args.input),
        'results_path': str(ablation_path),
        'best_feature_set_by_test_f1': ablation_df.iloc[0]['feature_set'],
        'results': ablation_df.to_dict(orient='records'),
    }
    (args.output_dir / 'ablation_study_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(ablation_df.to_string(index=False))
    print(f'Wrote ablation results to {ablation_path}')


if __name__ == '__main__':
    main()
