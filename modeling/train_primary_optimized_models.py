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
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2018_2025_temporal_features.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'modeling' / 'primary_2018_2025_optimized'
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


class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.lower_bounds_ = frame.quantile(self.lower_quantile)
        self.upper_bounds_ = frame.quantile(self.upper_quantile)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        return frame.clip(self.lower_bounds_, self.upper_bounds_, axis=1).to_numpy()

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f'x{i}' for i in range(len(self.lower_bounds_))], dtype=object)
        return np.asarray(input_features, dtype=object)


@dataclass
class CandidateSpec:
    name: str
    family: str
    estimator: object


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run optimized cholera model search with outlier treatment, calibration, and threshold sweeps.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--test-periods', type=int, default=8)
    parser.add_argument('--calibration-periods', type=int, default=4)
    parser.add_argument('--cv-folds', type=int, default=4)
    parser.add_argument('--target-recall', type=float, default=0.80)
    return parser


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output['period_start'] = pd.to_datetime(output['period_start'])
    output['period_label'] = output['period_start'].dt.strftime('%Y-%m')
    output = output.loc[output['target_t_plus_1_available'] == 1].copy()
    return output.sort_values(['state', 'period_start']).reset_index(drop=True)


def time_partition(df: pd.DataFrame, test_periods: int, calibration_periods: int):
    ordered_periods = sorted(df['period_start'].drop_duplicates().tolist())
    if len(ordered_periods) <= test_periods + calibration_periods + 8:
        raise RuntimeError('Not enough periods for search, calibration, and test partitions.')
    test_period_values = ordered_periods[-test_periods:]
    train_period_values = ordered_periods[:-test_periods]
    calibration_period_values = train_period_values[-calibration_periods:]
    search_period_values = train_period_values[:-calibration_periods]

    search_df = df[df['period_start'].isin(search_period_values)].copy()
    calibration_df = df[df['period_start'].isin(calibration_period_values)].copy()
    test_df = df[df['period_start'].isin(test_period_values)].copy()
    return search_df, calibration_df, test_df, search_period_values, calibration_period_values, test_period_values


def build_cv_splits(search_periods: list[pd.Timestamp], cv_folds: int):
    if len(search_periods) < cv_folds + 6:
        raise RuntimeError('Not enough search periods for rolling CV.')
    validation_periods = search_periods[-cv_folds:]
    splits = []
    for validation_period in validation_periods:
        train_periods = [period for period in search_periods if period < validation_period]
        if len(train_periods) < 6:
            continue
        splits.append((train_periods, [validation_period]))
    if not splits:
        raise RuntimeError('No rolling CV splits created.')
    return splits


def build_preprocessor(family: str) -> ColumnTransformer:
    numeric_steps = [
        ('clipper', QuantileClipper(0.01, 0.99)),
        ('imputer', SimpleImputer(strategy='median')),
    ]
    if family == 'linear':
        numeric_steps.append(('scaler', RobustScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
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


def build_pipeline(spec: CandidateSpec) -> Pipeline:
    return Pipeline(
        steps=[
            ('preprocess', build_preprocessor(spec.family)),
            ('model', clone(spec.estimator)),
        ]
    )


def make_candidates() -> list[CandidateSpec]:
    return [
        CandidateSpec('logistic_c0_5_l10_2', 'linear', LogisticRegression(max_iter=8000, solver='saga', penalty='elasticnet', l1_ratio=0.2, C=0.5, class_weight='balanced', random_state=RANDOM_STATE)),
        CandidateSpec('logistic_c1_0_l10_4', 'linear', LogisticRegression(max_iter=8000, solver='saga', penalty='elasticnet', l1_ratio=0.4, C=1.0, class_weight='balanced', random_state=RANDOM_STATE)),
        CandidateSpec('logistic_c2_0_l10_6', 'linear', LogisticRegression(max_iter=8000, solver='saga', penalty='elasticnet', l1_ratio=0.6, C=2.0, class_weight='balanced', random_state=RANDOM_STATE)),
        CandidateSpec('rf_depth8_leaf2', 'tree', RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=2, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=N_JOBS)),
        CandidateSpec('rf_depth12_leaf1', 'tree', RandomForestClassifier(n_estimators=700, max_depth=12, min_samples_leaf=1, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=N_JOBS)),
        CandidateSpec('rf_depthNone_leaf2', 'tree', RandomForestClassifier(n_estimators=700, max_depth=None, min_samples_leaf=2, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=N_JOBS)),
        CandidateSpec('extra_depth8_leaf2', 'tree', ExtraTreesClassifier(n_estimators=500, max_depth=8, min_samples_leaf=2, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=N_JOBS)),
        CandidateSpec('extra_depth12_leaf1', 'tree', ExtraTreesClassifier(n_estimators=700, max_depth=12, min_samples_leaf=1, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=N_JOBS)),
        CandidateSpec('extra_depthNone_leaf2', 'tree', ExtraTreesClassifier(n_estimators=700, max_depth=None, min_samples_leaf=2, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=N_JOBS)),
        CandidateSpec('hgb_lr0_03_depth4', 'tree', HistGradientBoostingClassifier(learning_rate=0.03, max_depth=4, max_iter=500, min_samples_leaf=20, l2_regularization=0.1, random_state=RANDOM_STATE)),
        CandidateSpec('hgb_lr0_05_depth6', 'tree', HistGradientBoostingClassifier(learning_rate=0.05, max_depth=6, max_iter=350, min_samples_leaf=15, l2_regularization=0.2, random_state=RANDOM_STATE)),
        CandidateSpec('hgb_lr0_08_depth8', 'tree', HistGradientBoostingClassifier(learning_rate=0.08, max_depth=8, max_iter=250, min_samples_leaf=10, l2_regularization=0.3, random_state=RANDOM_STATE)),
    ]


def threshold_free_metrics(y_true: pd.Series, y_score: pd.Series) -> dict[str, float | None]:
    if pd.Series(y_true).nunique() < 2:
        return {'roc_auc': None, 'average_precision': None, 'brier': None}
    return {
        'roc_auc': float(roc_auc_score(y_true, y_score)),
        'average_precision': float(average_precision_score(y_true, y_score)),
        'brier': float(brier_score_loss(y_true, y_score)),
    }


def evaluate_candidates(search_df: pd.DataFrame, cv_splits, output_dir: Path):
    rows = []
    for spec in make_candidates():
        fold_metrics = []
        for fold_number, (train_periods, validation_periods) in enumerate(cv_splits, start=1):
            fold_train = search_df[search_df['period_start'].isin(train_periods)].copy()
            fold_valid = search_df[search_df['period_start'].isin(validation_periods)].copy()
            pipeline = build_pipeline(spec)
            pipeline.fit(fold_train[FEATURE_COLUMNS], fold_train[TARGET_COLUMN].astype(int))
            valid_scores = pd.Series(pipeline.predict_proba(fold_valid[FEATURE_COLUMNS])[:, 1], index=fold_valid.index)
            metrics = threshold_free_metrics(fold_valid[TARGET_COLUMN].astype(int), valid_scores)
            fold_row = {
                'model_name': spec.name,
                'family': spec.family,
                'fold': fold_number,
                'validation_period': validation_periods[0].strftime('%Y-%m'),
                'row_count': int(len(fold_valid)),
                'positive_count': int(fold_valid[TARGET_COLUMN].sum()),
                **metrics,
            }
            rows.append(fold_row)
            fold_metrics.append(fold_row)

    fold_df = pd.DataFrame(rows)
    summary_df = fold_df.groupby(['model_name', 'family'], as_index=False).agg(
        mean_roc_auc=('roc_auc', 'mean'),
        mean_average_precision=('average_precision', 'mean'),
        mean_brier=('brier', 'mean'),
        min_fold_average_precision=('average_precision', 'min'),
    )
    summary_df = summary_df.sort_values(['mean_average_precision', 'mean_roc_auc', 'mean_brier'], ascending=[False, False, True]).reset_index(drop=True)
    fold_df.to_csv(output_dir / 'optimized_candidate_fold_scores.csv', index=False)
    summary_df.to_csv(output_dir / 'optimized_candidate_summary.csv', index=False)
    return fold_df, summary_df


def fit_calibrator(raw_probs: pd.Series, y_true: pd.Series):
    clipped = np.clip(raw_probs.to_numpy(), 1e-6, 1 - 1e-6)
    sigmoid = LogisticRegression(max_iter=5000, solver='lbfgs')
    sigmoid.fit(clipped.reshape(-1, 1), y_true.astype(int))
    sigmoid_probs = sigmoid.predict_proba(clipped.reshape(-1, 1))[:, 1]
    sigmoid_brier = brier_score_loss(y_true, sigmoid_probs)

    isotonic = IsotonicRegression(out_of_bounds='clip')
    isotonic.fit(clipped, y_true.astype(int))
    isotonic_probs = isotonic.predict(clipped)
    isotonic_brier = brier_score_loss(y_true, isotonic_probs)

    if isotonic_brier < sigmoid_brier:
        return 'isotonic', isotonic, float(isotonic_brier)
    return 'sigmoid', sigmoid, float(sigmoid_brier)


def apply_calibrator(method: str, calibrator, raw_probs: pd.Series) -> np.ndarray:
    clipped = np.clip(raw_probs.to_numpy(), 1e-6, 1 - 1e-6)
    if method == 'isotonic':
        return calibrator.predict(clipped)
    return calibrator.predict_proba(clipped.reshape(-1, 1))[:, 1]


def sweep_thresholds(y_true: pd.Series, probs: np.ndarray, target_recall: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    thresholds = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), probs]))
    rows = []
    for threshold in thresholds:
        pred = (probs >= threshold).astype(int)
        matrix = confusion_matrix(y_true, pred, labels=[0, 1])
        rows.append({
            'threshold': float(threshold),
            'accuracy': float(accuracy_score(y_true, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y_true, pred)),
            'recall': float(recall_score(y_true, pred, zero_division=0)),
            'precision': float(precision_score(y_true, pred, zero_division=0)),
            'f1': float(f1_score(y_true, pred, zero_division=0)),
            'tn': int(matrix[0, 0]),
            'fp': int(matrix[0, 1]),
            'fn': int(matrix[1, 0]),
            'tp': int(matrix[1, 1]),
        })
    threshold_df = pd.DataFrame(rows).sort_values('threshold').reset_index(drop=True)

    def choose_best(metric: str):
        ordered = threshold_df.sort_values([metric, 'precision', 'threshold'], ascending=[False, False, True]).reset_index(drop=True)
        return ordered.iloc[0].to_dict()

    recall_candidates = threshold_df[threshold_df['recall'] >= target_recall].copy()
    if recall_candidates.empty:
        recall_choice = choose_best('recall')
        recall_choice['policy'] = f'best_available_recall_below_{target_recall:.2f}'
    else:
        recall_choice = recall_candidates.sort_values(['precision', 'accuracy', 'threshold'], ascending=[False, False, True]).iloc[0].to_dict()
        recall_choice['policy'] = f'target_recall_{target_recall:.2f}_best_precision'

    policy_rows = [
        {'policy': 'best_accuracy', **choose_best('accuracy')},
        {'policy': 'best_balanced_accuracy', **choose_best('balanced_accuracy')},
        {'policy': 'best_f1', **choose_best('f1')},
        recall_choice,
    ]
    policy_df = pd.DataFrame(policy_rows)
    return threshold_df, policy_df


def evaluate_policy_set(y_true: pd.Series, probs: np.ndarray, policy_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in policy_df.iterrows():
        threshold = float(row['threshold'])
        pred = (probs >= threshold).astype(int)
        matrix = confusion_matrix(y_true, pred, labels=[0, 1])
        rows.append({
            'policy': row['policy'],
            'threshold': threshold,
            'accuracy': float(accuracy_score(y_true, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y_true, pred)),
            'recall': float(recall_score(y_true, pred, zero_division=0)),
            'precision': float(precision_score(y_true, pred, zero_division=0)),
            'f1': float(f1_score(y_true, pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_true, probs)) if pd.Series(y_true).nunique() > 1 else None,
            'average_precision': float(average_precision_score(y_true, probs)) if pd.Series(y_true).nunique() > 1 else None,
            'tn': int(matrix[0, 0]),
            'fp': int(matrix[0, 1]),
            'fn': int(matrix[1, 0]),
            'tp': int(matrix[1, 1]),
        })
    return pd.DataFrame(rows)


def extract_importance(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps['preprocess']
    estimator = pipeline.named_steps['model']
    feature_names = preprocessor.get_feature_names_out().tolist()
    if hasattr(estimator, 'coef_'):
        values = estimator.coef_[0]
    else:
        if hasattr(estimator, 'feature_importances_'):
            values = estimator.feature_importances_
            # Safely handles Logistic Regression if it wins
        elif hasattr(estimator, 'coef_'):
            values = np.abs(estimator.coef_[0])
             # Safely handles HistGradientBoosting if it wins
        else:
            print(f"\n[WARNING] {type(estimator).__name__} lacks native feature importances. Outputting zeros for the chart.")
            values = np.zeros(estimator.n_features_in_)
    return pd.DataFrame({'feature': feature_names, 'importance': values, 'absolute_importance': np.abs(values)}).sort_values('absolute_importance', ascending=False).reset_index(drop=True)


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    df = add_time_columns(pd.read_csv(args.input))
    search_df, calibration_df, test_df, search_periods, calibration_periods, test_periods = time_partition(df, args.test_periods, args.calibration_periods)
    cv_splits = build_cv_splits(search_periods, args.cv_folds)

    _, candidate_summary = evaluate_candidates(search_df, cv_splits, args.output_dir)
    best_model_name = candidate_summary.iloc[0]['model_name']
    best_spec = next(spec for spec in make_candidates() if spec.name == best_model_name)

    final_pipeline = build_pipeline(best_spec)
    final_pipeline.fit(search_df[FEATURE_COLUMNS], search_df[TARGET_COLUMN].astype(int))

    calibration_raw = pd.Series(final_pipeline.predict_proba(calibration_df[FEATURE_COLUMNS])[:, 1], index=calibration_df.index)
    calibration_method, calibrator, calibration_brier = fit_calibrator(calibration_raw, calibration_df[TARGET_COLUMN].astype(int))
    calibration_probs = apply_calibrator(calibration_method, calibrator, calibration_raw)

    threshold_sweep, policy_df = sweep_thresholds(calibration_df[TARGET_COLUMN].astype(int), calibration_probs, args.target_recall)
    threshold_sweep.to_csv(args.output_dir / 'optimized_calibration_threshold_sweep.csv', index=False)
    policy_df.to_csv(args.output_dir / 'optimized_threshold_policies_calibration.csv', index=False)

    test_raw = pd.Series(final_pipeline.predict_proba(test_df[FEATURE_COLUMNS])[:, 1], index=test_df.index)
    test_probs = apply_calibrator(calibration_method, calibrator, test_raw)
    test_policy_metrics = evaluate_policy_set(test_df[TARGET_COLUMN].astype(int), test_probs, policy_df)
    test_policy_metrics.to_csv(args.output_dir / 'optimized_threshold_policy_test_metrics.csv', index=False)

    calibration_policy_metrics = evaluate_policy_set(calibration_df[TARGET_COLUMN].astype(int), calibration_probs, policy_df)
    calibration_policy_metrics.to_csv(args.output_dir / 'optimized_threshold_policy_calibration_metrics.csv', index=False)

    predictions = test_df[['state', 'year', 'month', 'period_label', TARGET_COLUMN, 'cholera_cases_t_plus_1']].copy()
    predictions['raw_probability'] = test_raw.values
    predictions['calibrated_probability'] = test_probs
    for _, row in policy_df.iterrows():
        predictions[f"pred_{row['policy']}"] = (predictions['calibrated_probability'] >= float(row['threshold'])).astype(int)
    predictions.to_csv(args.output_dir / 'optimized_best_model_test_predictions.csv', index=False)

    importance = extract_importance(final_pipeline)
    importance.to_csv(args.output_dir / 'optimized_best_model_feature_importance.csv', index=False)
    model_path = args.models_dir / f'{best_model_name}_primary_2021_2025_optimized.joblib'
    dump(final_pipeline, model_path)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=threshold_sweep, x='threshold', y='accuracy', ax=ax, label='Accuracy', color='#1d3557')
    sns.lineplot(data=threshold_sweep, x='threshold', y='balanced_accuracy', ax=ax, label='Balanced accuracy', color='#2a9d8f')
    sns.lineplot(data=threshold_sweep, x='threshold', y='recall', ax=ax, label='Recall', color='#d62828')
    sns.lineplot(data=threshold_sweep, x='threshold', y='precision', ax=ax, label='Precision', color='#f4a261')
    ax.set_title('Calibration Threshold Sweep')
    save_plot(fig, args.output_dir / 'optimized_threshold_sweep.png')

    top_importance = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top_importance['feature'], top_importance['absolute_importance'], color='#264653')
    ax.set_title('Optimized Best Model Feature Importance')
    save_plot(fig, args.output_dir / 'optimized_best_model_feature_importance.png')

    summary = {
        'source_dataset': str(args.input),
        'search_periods': [period.strftime('%Y-%m') for period in search_periods],
        'calibration_periods': [period.strftime('%Y-%m') for period in calibration_periods],
        'test_periods': [period.strftime('%Y-%m') for period in test_periods],
        'cv_fold_count': len(cv_splits),
        'best_candidate_by_cv_average_precision': best_model_name,
        'calibration_method': calibration_method,
        'calibration_brier': calibration_brier,
        'candidate_summary_path': str(args.output_dir / 'optimized_candidate_summary.csv'),
        'threshold_policy_test_metrics_path': str(args.output_dir / 'optimized_threshold_policy_test_metrics.csv'),
        'model_path': str(model_path),
    }
    (args.output_dir / 'optimized_model_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'Wrote optimized outputs to {args.output_dir}')
    print(f'Best candidate: {best_model_name}')
    print(f'Calibration method: {calibration_method}')


if __name__ == '__main__':
    main()


