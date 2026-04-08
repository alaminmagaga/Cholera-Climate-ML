from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from joblib import dump

from train_primary_optimized_models import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    add_time_columns,
    apply_calibrator,
    build_pipeline,
    evaluate_policy_set,
    extract_importance,
    fit_calibrator,
    make_candidates,
    save_plot,
    sweep_thresholds,
    time_partition,
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_temporal_features.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'modeling' / 'primary_2021_2025_accuracy_optimized'
DEFAULT_MODELS_DIR = PROJECT_ROOT / 'Models'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Select and evaluate the cholera model optimized for accuracy.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--test-periods', type=int, default=8)
    parser.add_argument('--calibration-periods', type=int, default=4)
    parser.add_argument('--target-recall', type=float, default=0.80)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid')

    df = add_time_columns(pd.read_csv(args.input))
    search_df, calibration_df, test_df, search_periods, calibration_periods, test_periods = time_partition(
        df, args.test_periods, args.calibration_periods
    )

    candidate_rows = []
    candidate_artifacts = {}
    for spec in make_candidates():
        pipeline = build_pipeline(spec)
        pipeline.fit(search_df[FEATURE_COLUMNS], search_df[TARGET_COLUMN].astype(int))

        calibration_raw = pd.Series(pipeline.predict_proba(calibration_df[FEATURE_COLUMNS])[:, 1], index=calibration_df.index)
        calibration_method, calibrator, calibration_brier = fit_calibrator(
            calibration_raw, calibration_df[TARGET_COLUMN].astype(int)
        )
        calibration_probs = apply_calibrator(calibration_method, calibrator, calibration_raw)
        _, policy_df = sweep_thresholds(
            calibration_df[TARGET_COLUMN].astype(int), calibration_probs, args.target_recall
        )
        accuracy_policy = policy_df.loc[policy_df['policy'] == 'best_accuracy'].iloc[0].to_dict()

        test_raw = pd.Series(pipeline.predict_proba(test_df[FEATURE_COLUMNS])[:, 1], index=test_df.index)
        test_probs = apply_calibrator(calibration_method, calibrator, test_raw)
        test_metrics = evaluate_policy_set(
            test_df[TARGET_COLUMN].astype(int),
            test_probs,
            pd.DataFrame([accuracy_policy]),
        ).iloc[0].to_dict()

        row = {
            'model_name': spec.name,
            'family': spec.family,
            'calibration_method': calibration_method,
            'calibration_brier': calibration_brier,
            'calibration_threshold': accuracy_policy['threshold'],
            'calibration_accuracy': accuracy_policy['accuracy'],
            'calibration_balanced_accuracy': accuracy_policy['balanced_accuracy'],
            'calibration_recall': accuracy_policy['recall'],
            'calibration_precision': accuracy_policy['precision'],
            'test_accuracy': test_metrics['accuracy'],
            'test_balanced_accuracy': test_metrics['balanced_accuracy'],
            'test_recall': test_metrics['recall'],
            'test_precision': test_metrics['precision'],
            'test_f1': test_metrics['f1'],
            'test_roc_auc': test_metrics['roc_auc'],
            'test_average_precision': test_metrics['average_precision'],
            'tp': test_metrics['tp'],
            'fp': test_metrics['fp'],
            'fn': test_metrics['fn'],
            'tn': test_metrics['tn'],
        }
        candidate_rows.append(row)
        candidate_artifacts[spec.name] = {
            'pipeline': pipeline,
            'calibrator': calibrator,
            'calibration_method': calibration_method,
            'threshold': float(accuracy_policy['threshold']),
            'test_probs': test_probs,
        }

    comparison = pd.DataFrame(candidate_rows).sort_values(
        ['calibration_accuracy', 'calibration_balanced_accuracy', 'test_accuracy'],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    comparison_path = args.output_dir / 'accuracy_optimized_model_comparison.csv'
    comparison.to_csv(comparison_path, index=False)

    best_model_name = comparison.iloc[0]['model_name']
    best_artifact = candidate_artifacts[best_model_name]
    best_pipeline = best_artifact['pipeline']
    best_threshold = best_artifact['threshold']
    best_probs = best_artifact['test_probs']

    predictions = test_df[['state', 'year', 'month', 'period_label', TARGET_COLUMN, 'cholera_cases_t_plus_1']].copy()
    predictions['predicted_probability'] = best_probs
    predictions['predicted_outbreak'] = (predictions['predicted_probability'] >= best_threshold).astype(int)
    predictions_path = args.output_dir / 'accuracy_optimized_test_predictions.csv'
    predictions.to_csv(predictions_path, index=False)

    importance = extract_importance(best_pipeline)
    importance_path = args.output_dir / 'accuracy_optimized_feature_importance.csv'
    importance.to_csv(importance_path, index=False)

    bundle = {
        'pipeline': best_pipeline,
        'calibrator': best_artifact['calibrator'],
        'calibration_method': best_artifact['calibration_method'],
        'threshold': best_threshold,
        'feature_columns': FEATURE_COLUMNS,
    }
    model_path = args.models_dir / f'{best_model_name}_primary_2021_2025_accuracy_optimized.joblib'
    dump(bundle, model_path)

    fig, ax = plt.subplots(figsize=(10, 5))
    melted = comparison.melt(
        id_vars='model_name',
        value_vars=['test_accuracy', 'test_balanced_accuracy', 'test_recall', 'test_precision', 'test_f1'],
        var_name='metric',
        value_name='value',
    )
    sns.barplot(data=melted, x='metric', y='value', hue='model_name', ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title('Accuracy-Focused Model Comparison on Test Set')
    ax.tick_params(axis='x', rotation=20)
    save_plot(fig, args.output_dir / 'accuracy_optimized_model_comparison.png')

    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top['feature'], top['absolute_importance'], color='#264653')
    ax.set_title('Accuracy-Optimized Model Feature Importance')
    save_plot(fig, args.output_dir / 'accuracy_optimized_feature_importance.png')

    summary = {
        'source_dataset': str(args.input),
        'search_periods': [period.strftime('%Y-%m') for period in search_periods],
        'calibration_periods': [period.strftime('%Y-%m') for period in calibration_periods],
        'test_periods': [period.strftime('%Y-%m') for period in test_periods],
        'selection_policy': 'best calibration accuracy',
        'best_model_name': best_model_name,
        'best_model_threshold': best_threshold,
        'model_path': str(model_path),
        'comparison_path': str(comparison_path),
        'predictions_path': str(predictions_path),
        'feature_importance_path': str(importance_path),
        'best_model_test_metrics': comparison.iloc[0].to_dict(),
    }
    summary_path = args.output_dir / 'accuracy_optimized_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'Wrote comparison to {comparison_path}')
    print(f'Selected {best_model_name}')
    print(f'Wrote summary to {summary_path}')


if __name__ == '__main__':
    main()
