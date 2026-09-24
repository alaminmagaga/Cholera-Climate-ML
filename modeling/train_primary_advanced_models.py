from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import dump
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2018_2025_temporal_features.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'modeling' / 'primary_2018_2025_advanced'
DEFAULT_MODELS_DIR = PROJECT_ROOT / 'Models'
TARGET_COLUMN = 'outbreak_binary_t_plus_1'
RANDOM_STATE = 42
N_JOBS = 1 if os.environ.get('NOTEBOOK_SINGLE_THREAD') == '1' else -1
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
    'poverty_rate_missing_flag',
    'surface_water_occurrence_mean',
    'seasonal_water_fraction',
    'maximum_water_extent_fraction',
    'month_sin',
    'month_cos',
    'current_cases_log1p',
    'current_outbreak_flag',
    'lag1_outbreak',
    'lag2_outbreak',
    'lag3_outbreak',
    'lag1_cases_log1p',
    'lag2_cases_log1p',
    'lag3_cases_log1p',
    'rolling_3m_cases_log1p',
    'rolling_6m_cases_log1p',
    'rolling_3m_outbreak_sum',
    'rolling_6m_outbreak_sum',
    'state_prior_outbreak_rate',
    'state_prior_cases_log1p',
    'rainfall_x_poverty',
    'humidity_x_surface_water',
    'temp_x_rainfall',
    'poor_wash_index',
    'lag1_cases_per_100k_log1p',
    'lag1_consecutive_outbreak_months',
]
CATEGORICAL_FEATURES = ['region']
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class CandidateSpec:
    name: str
    estimator: object


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Train advanced primary cholera forecasting models with temporal features and rolling validation.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--test-periods', type=int, default=8)
    parser.add_argument('--cv-folds', type=int, default=5)
    parser.add_argument('--target-recall', type=float, default=0.80)
    return parser


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ('numeric', numeric_pipeline, NUMERIC_FEATURES),
            ('categorical', categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder='drop',
    )


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output['period_start'] = pd.to_datetime(output['period_start'])
    output['period_label'] = output['period_start'].dt.strftime('%Y-%m')
    return output.sort_values(['state', 'period_start']).reset_index(drop=True)


def time_split(df: pd.DataFrame, test_periods: int) -> tuple[pd.DataFrame, pd.DataFrame, list[pd.Timestamp], list[str], list[str]]:
    ordered_periods = sorted(df['period_start'].drop_duplicates().tolist())
    if len(ordered_periods) <= test_periods + 4:
        raise RuntimeError('Not enough periods available for a robust train/test split.')
    train_periods = ordered_periods[:-test_periods]
    test_period_values = ordered_periods[-test_periods:]
    train = df[df['period_start'].isin(train_periods)].copy()
    test = df[df['period_start'].isin(test_period_values)].copy()
    return train, test, train_periods, [period.strftime('%Y-%m') for period in train_periods], [period.strftime('%Y-%m') for period in test_period_values]


def build_cv_splits(train_periods: list[pd.Timestamp], cv_folds: int) -> list[tuple[list[pd.Timestamp], list[pd.Timestamp]]]:
    usable_periods = train_periods.copy()
    if len(usable_periods) < cv_folds + 6:
        raise RuntimeError('Not enough train periods to build rolling validation folds.')
    validation_periods = usable_periods[-cv_folds:]
    splits: list[tuple[list[pd.Timestamp], list[pd.Timestamp]]] = []
    for validation_period in validation_periods:
        train_subset = [period for period in usable_periods if period < validation_period]
        validation_subset = [validation_period]
        if len(train_subset) < 6:
            continue
        splits.append((train_subset, validation_subset))
    if not splits:
        raise RuntimeError('No valid rolling validation splits were created.')
    return splits


def safe_metric(metric_name: str, y_true: pd.Series, y_score: pd.Series) -> float | None:
    if pd.Series(y_true).nunique() < 2:
        return None
    if metric_name == 'roc_auc':
        return float(roc_auc_score(y_true, y_score))
    if metric_name == 'average_precision':
        return float(average_precision_score(y_true, y_score))
    raise ValueError(metric_name)


def choose_threshold(y_true: pd.Series, y_score: pd.Series, target_recall: float) -> tuple[float, str]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5, 'default_0.5'

    precision = precision[:-1]
    recall = recall[:-1]
    candidate_indexes = np.where(recall >= target_recall)[0]
    if len(candidate_indexes) > 0:
        precision_subset = precision[candidate_indexes]
        threshold_subset = thresholds[candidate_indexes]
        best_local = int(np.argmax(precision_subset))
        return float(threshold_subset[best_local]), f'target_recall_{target_recall:.2f}'

    beta = 3.0
    beta_sq = beta ** 2
    denominator = np.where(((beta_sq * precision) + recall) == 0, 1e-9, (beta_sq * precision) + recall)
    fbeta = ((1 + beta_sq) * precision * recall) / denominator
    best_index = int(np.argmax(fbeta))
    return float(thresholds[best_index]), 'fallback_fbeta_beta_3'


def compute_metrics(y_true: pd.Series, y_score: pd.Series, threshold: float) -> dict[str, object]:
    y_pred = (y_score >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        'threshold': float(threshold),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'roc_auc': safe_metric('roc_auc', y_true, y_score),
        'average_precision': safe_metric('average_precision', y_true, y_score),
        'confusion_matrix': {
            'tn': int(matrix[0, 0]),
            'fp': int(matrix[0, 1]),
            'fn': int(matrix[1, 0]),
            'tp': int(matrix[1, 1]),
        },
        'predicted_positive_count': int(y_pred.sum()),
        'actual_positive_count': int(y_true.sum()),
    }


def make_candidates() -> list[CandidateSpec]:
    return [
        CandidateSpec(
            name='logistic_regression_elasticnet',
            estimator=LogisticRegression(
                max_iter=8000,
                class_weight='balanced',
                solver='saga',
                penalty='elasticnet',
                l1_ratio=0.35,
                C=0.8,
                random_state=RANDOM_STATE,
            ),
        ),
        CandidateSpec(
            name='random_forest_balanced',
            estimator=RandomForestClassifier(
                n_estimators=700,
                max_depth=8,
                min_samples_leaf=2,
                class_weight='balanced_subsample',
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
            ),
        ),
        CandidateSpec(
            name='extra_trees_balanced',
            estimator=ExtraTreesClassifier(
                n_estimators=700,
                max_depth=10,
                min_samples_leaf=2,
                class_weight='balanced_subsample',
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
            ),
        ),
        CandidateSpec(
            name='hist_gradient_boosting',
            estimator=HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_depth=6,
                max_iter=350,
                min_samples_leaf=15,
                l2_regularization=0.2,
                random_state=RANDOM_STATE,
            ),
        ),
    ]


def build_pipeline(estimator: object) -> Pipeline:
    return Pipeline(
        steps=[
            ('preprocess', build_preprocessor()),
            ('model', estimator),
        ]
    )


def evaluate_candidate(spec: CandidateSpec, train_df: pd.DataFrame, splits: list[tuple[list[pd.Timestamp], list[pd.Timestamp]]], target_recall: float) -> tuple[dict[str, object], pd.Series]:
    fold_rows = []
    oof_scores = pd.Series(index=train_df.index, dtype=float)

    for fold_number, (train_periods, validation_periods) in enumerate(splits, start=1):
        fold_train = train_df[train_df['period_start'].isin(train_periods)].copy()
        fold_valid = train_df[train_df['period_start'].isin(validation_periods)].copy()
        pipeline = build_pipeline(clone(spec.estimator))
        pipeline.fit(fold_train[FEATURE_COLUMNS], fold_train[TARGET_COLUMN].astype(int))

        valid_scores = pd.Series(pipeline.predict_proba(fold_valid[FEATURE_COLUMNS])[:, 1], index=fold_valid.index)
        oof_scores.loc[fold_valid.index] = valid_scores
        threshold, threshold_strategy = choose_threshold(fold_valid[TARGET_COLUMN].astype(int), valid_scores, target_recall)
        metrics = compute_metrics(fold_valid[TARGET_COLUMN].astype(int), valid_scores, threshold)
        fold_rows.append(
            {
                'model_name': spec.name,
                'fold': fold_number,
                'validation_period': validation_periods[0].strftime('%Y-%m'),
                'row_count': int(len(fold_valid)),
                'positive_count': int(fold_valid[TARGET_COLUMN].sum()),
                'threshold': threshold,
                'threshold_strategy': threshold_strategy,
                'recall': metrics['recall'],
                'precision': metrics['precision'],
                'f1': metrics['f1'],
                'roc_auc': metrics['roc_auc'],
                'average_precision': metrics['average_precision'],
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    threshold, threshold_strategy = choose_threshold(
        train_df.loc[oof_scores.dropna().index, TARGET_COLUMN].astype(int),
        oof_scores.dropna(),
        target_recall,
    )
    oof_metrics = compute_metrics(train_df.loc[oof_scores.dropna().index, TARGET_COLUMN].astype(int), oof_scores.dropna(), threshold)
    summary = {
        'model_name': spec.name,
        'mean_recall': float(fold_df['recall'].mean()),
        'mean_precision': float(fold_df['precision'].mean()),
        'mean_f1': float(fold_df['f1'].mean()),
        'mean_roc_auc': float(fold_df['roc_auc'].dropna().mean()) if fold_df['roc_auc'].notna().any() else None,
        'mean_average_precision': float(fold_df['average_precision'].dropna().mean()) if fold_df['average_precision'].notna().any() else None,
        'oof_threshold': threshold,
        'oof_threshold_strategy': threshold_strategy,
        'oof_metrics': oof_metrics,
        'fold_results': fold_rows,
    }
    return summary, oof_scores


def extract_feature_importance(model_name: str, pipeline: Pipeline, X_reference: pd.DataFrame, y_reference: pd.Series) -> pd.DataFrame:
    preprocessor = pipeline.named_steps['preprocess']
    estimator = pipeline.named_steps['model']
    feature_names = preprocessor.get_feature_names_out().tolist()

    if hasattr(estimator, 'coef_'):
        values = estimator.coef_[0]
        table = pd.DataFrame({'feature': feature_names, 'importance': values, 'absolute_importance': np.abs(values)})
        return table.sort_values('absolute_importance', ascending=False).reset_index(drop=True)

    if hasattr(estimator, 'feature_importances_'):
        values = estimator.feature_importances_
        table = pd.DataFrame({'feature': feature_names, 'importance': values, 'absolute_importance': np.abs(values)})
        return table.sort_values('absolute_importance', ascending=False).reset_index(drop=True)

    transformed = preprocessor.transform(X_reference)
    result = permutation_importance(estimator, transformed, y_reference, n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
    table = pd.DataFrame({'feature': feature_names, 'importance': result.importances_mean, 'absolute_importance': np.abs(result.importances_mean)})
    return table.sort_values('absolute_importance', ascending=False).reset_index(drop=True)


def save_importance_plot(table: pd.DataFrame, title: str, path: Path, color: str) -> None:
    top = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top['feature'], top['absolute_importance'], color=color)
    ax.set_title(title)
    ax.set_xlabel('Absolute Importance')
    ax.set_ylabel('Feature')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def train_final_model(spec: CandidateSpec, train_df: pd.DataFrame, test_df: pd.DataFrame, threshold: float, output_dir: Path, models_dir: Path) -> dict[str, object]:
    pipeline = build_pipeline(clone(spec.estimator))
    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].astype(int)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].astype(int)

    pipeline.fit(X_train, y_train)
    train_scores = pd.Series(pipeline.predict_proba(X_train)[:, 1], index=train_df.index)
    test_scores = pd.Series(pipeline.predict_proba(X_test)[:, 1], index=test_df.index)

    train_metrics = compute_metrics(y_train, train_scores, threshold)
    test_metrics = compute_metrics(y_test, test_scores, threshold)

    predictions = test_df[['state', 'year', 'month', 'period_label', TARGET_COLUMN, 'cholera_cases_t_plus_1']].copy()
    predictions['predicted_probability'] = test_scores.values
    predictions['predicted_outbreak'] = (predictions['predicted_probability'] >= threshold).astype(int)
    predictions_path = output_dir / f'{spec.name}_test_predictions.csv'
    predictions.to_csv(predictions_path, index=False)

    importance_table = extract_feature_importance(spec.name, pipeline, X_test, y_test)
    importance_path = output_dir / f'{spec.name}_feature_importance.csv'
    importance_table.to_csv(importance_path, index=False)
    plot_path = output_dir / f'{spec.name}_feature_importance.png'
    save_importance_plot(importance_table, f'{spec.name} Feature Importance', plot_path, '#1d3557')

    model_path = models_dir / f'{spec.name}_primary_2021_2025_advanced.joblib'
    dump(pipeline, model_path)

    return {
        'model_name': spec.name,
        'model_path': str(model_path),
        'threshold': float(threshold),
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'predictions_path': str(predictions_path),
        'feature_importance_path': str(importance_path),
        'feature_importance_plot_path': str(plot_path),
    }


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    df = add_time_columns(pd.read_csv(args.input))
    df = df.loc[df['target_t_plus_1_available'] == 1].copy()
    train_df, test_df, train_periods, train_period_labels, test_period_labels = time_split(df, args.test_periods)
    cv_splits = build_cv_splits(train_periods, args.cv_folds)

    candidate_summaries = []
    for spec in make_candidates():
        summary, _ = evaluate_candidate(spec, train_df, cv_splits, args.target_recall)
        candidate_summaries.append(summary)

    cv_table = pd.DataFrame(
        [
            {
                'model_name': summary['model_name'],
                'mean_recall': summary['mean_recall'],
                'mean_precision': summary['mean_precision'],
                'mean_f1': summary['mean_f1'],
                'mean_roc_auc': summary['mean_roc_auc'],
                'mean_average_precision': summary['mean_average_precision'],
                'oof_threshold': summary['oof_threshold'],
                'oof_threshold_strategy': summary['oof_threshold_strategy'],
                'oof_recall': summary['oof_metrics']['recall'],
                'oof_precision': summary['oof_metrics']['precision'],
                'oof_f1': summary['oof_metrics']['f1'],
                'oof_roc_auc': summary['oof_metrics']['roc_auc'],
                'oof_average_precision': summary['oof_metrics']['average_precision'],
            }
            for summary in candidate_summaries
        ]
    ).sort_values(['oof_recall', 'oof_f1', 'oof_roc_auc'], ascending=[False, False, False]).reset_index(drop=True)
    cv_table_path = args.output_dir / 'advanced_model_cv_summary.csv'
    cv_table.to_csv(cv_table_path, index=False)

    best_name = cv_table.iloc[0]['model_name']
    best_summary = next(summary for summary in candidate_summaries if summary['model_name'] == best_name)
    best_spec = next(spec for spec in make_candidates() if spec.name == best_name)
    final_result = train_final_model(best_spec, train_df, test_df, float(best_summary['oof_threshold']), args.output_dir, args.models_dir)

    all_results = [final_result]
    for spec in make_candidates():
        if spec.name == best_name:
            continue
        model_summary = next(summary for summary in candidate_summaries if summary['model_name'] == spec.name)
        all_results.append(train_final_model(spec, train_df, test_df, float(model_summary['oof_threshold']), args.output_dir, args.models_dir))

    comparison = pd.DataFrame(
        [
            {
                'model_name': result['model_name'],
                'threshold': result['threshold'],
                'recall': result['test_metrics']['recall'],
                'precision': result['test_metrics']['precision'],
                'f1': result['test_metrics']['f1'],
                'roc_auc': result['test_metrics']['roc_auc'],
                'average_precision': result['test_metrics']['average_precision'],
                'tp': result['test_metrics']['confusion_matrix']['tp'],
                'fp': result['test_metrics']['confusion_matrix']['fp'],
                'fn': result['test_metrics']['confusion_matrix']['fn'],
                'tn': result['test_metrics']['confusion_matrix']['tn'],
            }
            for result in all_results
        ]
    ).sort_values(['recall', 'f1', 'roc_auc'], ascending=[False, False, False]).reset_index(drop=True)
    comparison_path = args.output_dir / 'advanced_model_comparison.csv'
    comparison.to_csv(comparison_path, index=False)

    summary = {
        'source_dataset': str(args.input),
        'target_column': TARGET_COLUMN,
        'feature_columns': FEATURE_COLUMNS,
        'train_row_count': int(len(train_df)),
        'test_row_count': int(len(test_df)),
        'train_positive_count': int(train_df[TARGET_COLUMN].sum()),
        'test_positive_count': int(test_df[TARGET_COLUMN].sum()),
        'train_periods': train_period_labels,
        'test_periods': test_period_labels,
        'cv_fold_count': len(cv_splits),
        'target_recall': args.target_recall,
        'cv_summary_path': str(cv_table_path),
        'comparison_table': str(comparison_path),
        'candidate_summaries': candidate_summaries,
        'final_results': all_results,
        'best_model_by_recall': comparison.iloc[0]['model_name'],
    }
    summary_path = args.output_dir / 'advanced_model_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'Wrote CV summary to {cv_table_path}')
    print(f'Wrote test comparison to {comparison_path}')
    print(f'Wrote full summary to {summary_path}')
    for result in all_results:
        print(f"Saved {result['model_name']} model to {result['model_path']}")


if __name__ == '__main__':
    main()

