from __future__ import annotations

import argparse
import json
import os
import site
import sys
from dataclasses import dataclass
from pathlib import Path

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import dump
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2018_2025_temporal_features.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'modeling' / 'primary_2018_2025_ensemble'
DEFAULT_MODELS_DIR = PROJECT_ROOT / 'Models'
TARGET_COLUMN = 'outbreak_binary_t_plus_1'
RANDOM_STATE = 42
N_JOBS = 1 if os.environ.get('NOTEBOOK_SINGLE_THREAD') == '1' else -1
CATBOOST_THREAD_COUNT = 1 if os.environ.get('NOTEBOOK_SINGLE_THREAD') == '1' else None
BASE_NUMERIC = [
    'rainfall_total', 'rainfall_anomaly', 'rainfall_lag1', 'temp_mean', 'temp_max', 'humidity_proxy',
    'improved_water_access', 'improved_sanitation_access', 'population_total', 'population_density',
    'poverty_rate_model', 'poverty_rate_missing_flag', 'surface_water_occurrence_mean',
    'seasonal_water_fraction', 'maximum_water_extent_fraction', 'month_sin', 'month_cos',
    'current_cases_log1p', 'current_outbreak_flag', 'lag1_outbreak', 'lag2_outbreak', 'lag3_outbreak',
    'lag1_cases_log1p', 'lag2_cases_log1p', 'lag3_cases_log1p', 'rolling_3m_cases_log1p',
    'rolling_6m_cases_log1p', 'rolling_3m_outbreak_sum', 'rolling_6m_outbreak_sum',
    'state_prior_outbreak_rate', 'state_prior_cases_log1p', 'rainfall_x_poverty',
    'humidity_x_surface_water', 'temp_x_rainfall', 'poor_wash_index', 'lag1_cases_per_100k_log1p',
    'lag1_consecutive_outbreak_months',
]
BASE_CATEGORICAL = ['region', 'state']


@dataclass(frozen=True)
class CandidateSpec:
    family: str
    name: str
    estimator: object
    use_undersampling: bool = False


class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        array = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(array, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(array, self.upper_quantile, axis=0)
        return self

    def transform(self, X):
        array = np.asarray(X, dtype=float)
        return np.clip(array, self.lower_bounds_, self.upper_bounds_)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Train tuned ensemble cholera models with stacking and blending.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--test-periods', type=int, default=8)
    parser.add_argument('--calibration-periods', type=int, default=4)
    parser.add_argument('--cv-folds', type=int, default=4)
    parser.add_argument('--threshold-beta', type=float, default=1.5)
    return parser


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output['period_start'] = pd.to_datetime(output['period_start'])
    output['period_label'] = output['period_start'].dt.strftime('%Y-%m')
    output = output.loc[output['target_t_plus_1_available'] == 1].copy()
    return output.sort_values(['state', 'period_start']).reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    population_safe = output['population_total'].replace(0, np.nan)
    output['current_cases_per_100k'] = (output['cholera_cases'] / population_safe) * 100000.0
    output['current_cases_per_100k'] = output['current_cases_per_100k'].fillna(0.0)
    output['current_cases_per_100k_log1p'] = np.log1p(output['current_cases_per_100k'])
    output['temp_range'] = output['temp_max'] - output['temp_mean']
    output['rainfall_anomaly_abs'] = output['rainfall_anomaly'].abs()
    output['wash_poverty_interaction'] = output['poor_wash_index'] * output['poverty_rate_model']
    output['rainfall_surface_interaction'] = output['rainfall_total'] * output['surface_water_occurrence_mean']
    output['heat_humidity_interaction'] = output['temp_mean'] * output['humidity_proxy']
    output['recent_outbreak_pressure'] = output[['current_outbreak_flag', 'lag1_outbreak', 'lag2_outbreak', 'lag3_outbreak']].sum(axis=1)
    output['recent_case_pressure'] = output['rolling_3m_cases_log1p'] + output['rolling_6m_cases_log1p']
    output['lag_case_momentum'] = output['lag1_cases_log1p'] - output['lag3_cases_log1p']
    output['seasonal_surface_interaction'] = output['seasonal_water_fraction'] * output['humidity_proxy']
    return output


def get_feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    extra_numeric = [
        'current_cases_per_100k', 'current_cases_per_100k_log1p', 'temp_range', 'rainfall_anomaly_abs',
        'wash_poverty_interaction', 'rainfall_surface_interaction', 'heat_humidity_interaction',
        'recent_outbreak_pressure', 'recent_case_pressure', 'lag_case_momentum', 'seasonal_surface_interaction',
    ]
    numeric = [column for column in BASE_NUMERIC + extra_numeric if column in df.columns]
    categorical = [column for column in BASE_CATEGORICAL if column in df.columns]
    return numeric, categorical


def time_partition(df: pd.DataFrame, test_periods: int, calibration_periods: int):
    ordered = sorted(df['period_start'].drop_duplicates().tolist())
    if len(ordered) <= test_periods + calibration_periods + 8:
        raise RuntimeError('Not enough periods for search, calibration, and test partitions.')
    test_period_values = ordered[-test_periods:]
    pretest_values = ordered[:-test_periods]
    calibration_values = pretest_values[-calibration_periods:]
    search_values = pretest_values[:-calibration_periods]
    search_df = df[df['period_start'].isin(search_values)].copy()
    calibration_df = df[df['period_start'].isin(calibration_values)].copy()
    test_df = df[df['period_start'].isin(test_period_values)].copy()
    return search_df, calibration_df, test_df, search_values, calibration_values, test_period_values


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


def build_preprocessor(numeric_features: list[str], categorical_features: list[str], scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, object]] = [
        ('imputer', SimpleImputer(strategy='median')),
        ('clipper', QuantileClipper(lower_quantile=0.01, upper_quantile=0.99)),
    ]
    if scale_numeric:
        numeric_steps.append(('scaler', RobustScaler()))
    categorical_pipeline = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]
    )
    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_features:
        transformers.append(('numeric', Pipeline(steps=numeric_steps), numeric_features))
    if categorical_features:
        transformers.append(('categorical', categorical_pipeline, categorical_features))
    return ColumnTransformer(transformers=transformers, remainder='drop')


def build_pipeline(spec: CandidateSpec, numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    scale_numeric = spec.family == 'logistic_regression'
    return Pipeline(
        steps=[
            ('preprocess', build_preprocessor(numeric_features, categorical_features, scale_numeric)),
            ('model', spec.estimator),
        ]
    )


def undersample_training_frame(df: pd.DataFrame, target_column: str, negative_to_positive_ratio: float = 2.5) -> pd.DataFrame:
    positives = df[df[target_column] == 1]
    negatives = df[df[target_column] == 0]
    if positives.empty or negatives.empty:
        return df.copy()
    max_negative_count = int(np.ceil(len(positives) * negative_to_positive_ratio))
    if len(negatives) <= max_negative_count:
        return df.copy()
    sampled_negatives = negatives.sample(n=max_negative_count, random_state=RANDOM_STATE)
    sampled = pd.concat([positives, sampled_negatives], ignore_index=False)
    return sampled.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def threshold_metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predicted = (probabilities >= threshold).astype(int)
    return {
        'accuracy': float((predicted == y_true.to_numpy()).mean()),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, predicted)),
        'recall': float(recall_score(y_true, predicted, zero_division=0)),
        'precision': float(precision_score(y_true, predicted, zero_division=0)),
        'f1': float(f1_score(y_true, predicted, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_true, probabilities)),
        'average_precision': float(average_precision_score(y_true, probabilities)),
    }


def select_threshold(y_true: pd.Series, probabilities: np.ndarray, beta: float) -> tuple[float, dict[str, float]]:
    thresholds = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), probabilities]))
    best_threshold = 0.5
    best_score = -1.0
    best_metrics: dict[str, float] | None = None
    beta_sq = beta ** 2
    for threshold in thresholds:
        predicted = (probabilities >= threshold).astype(int)
        precision = float(precision_score(y_true, predicted, zero_division=0))
        recall = float(recall_score(y_true, predicted, zero_division=0))
        denominator = (beta_sq * precision) + recall
        f_beta = 0.0 if denominator == 0 else ((1 + beta_sq) * precision * recall) / denominator
        if f_beta > best_score:
            best_score = f_beta
            best_threshold = float(threshold)
            best_metrics = threshold_metrics(y_true, probabilities, best_threshold)
    assert best_metrics is not None
    best_metrics['f_beta'] = float(best_score)
    return best_threshold, best_metrics


def candidate_specs() -> list[CandidateSpec]:
    return [
        CandidateSpec('logistic_regression', 'logit_c0_6_l1_0_2', LogisticRegression(max_iter=6000, solver='saga', penalty='elasticnet', l1_ratio=0.2, C=0.6, class_weight='balanced', random_state=RANDOM_STATE)),
        CandidateSpec('logistic_regression', 'logit_c1_0_l1_0_5', LogisticRegression(max_iter=6000, solver='saga', penalty='elasticnet', l1_ratio=0.5, C=1.0, class_weight='balanced', random_state=RANDOM_STATE)),
        CandidateSpec('logistic_regression', 'logit_c1_5_l1_0_7', LogisticRegression(max_iter=6000, solver='saga', penalty='elasticnet', l1_ratio=0.7, C=1.5, class_weight='balanced', random_state=RANDOM_STATE)),
        CandidateSpec('random_forest', 'rf_depth8_leaf2', RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=2, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=N_JOBS)),
        CandidateSpec('random_forest', 'rf_depth8_leaf2_us', RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=2, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=N_JOBS), use_undersampling=True),
        CandidateSpec('random_forest', 'rf_depth12_leaf1', RandomForestClassifier(n_estimators=700, max_depth=12, min_samples_leaf=1, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=N_JOBS)),
        CandidateSpec('random_forest', 'rf_depthNone_leaf2', RandomForestClassifier(n_estimators=700, max_depth=None, min_samples_leaf=2, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=N_JOBS)),
        CandidateSpec('xgboost', 'xgb_depth4_lr0_05', XGBClassifier(n_estimators=450, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, min_child_weight=1, objective='binary:logistic', eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=N_JOBS, tree_method='hist')),
        CandidateSpec('xgboost', 'xgb_depth4_lr0_05_us', XGBClassifier(n_estimators=450, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, min_child_weight=1, objective='binary:logistic', eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=N_JOBS, tree_method='hist'), use_undersampling=True),
        CandidateSpec('xgboost', 'xgb_depth6_lr0_05', XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.5, min_child_weight=2, objective='binary:logistic', eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=N_JOBS, tree_method='hist')),
        CandidateSpec('xgboost', 'xgb_depth5_lr0_08', XGBClassifier(n_estimators=350, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.8, reg_lambda=2.0, min_child_weight=1, objective='binary:logistic', eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=N_JOBS, tree_method='hist')),
        CandidateSpec('lightgbm', 'lgbm_depth4_lr0_05', LGBMClassifier(n_estimators=450, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, min_child_samples=15, reg_lambda=1.0, objective='binary', random_state=RANDOM_STATE, verbosity=-1, n_jobs=N_JOBS)),
        CandidateSpec('lightgbm', 'lgbm_depth6_lr0_05', LGBMClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, min_child_samples=20, reg_lambda=1.0, objective='binary', random_state=RANDOM_STATE, verbosity=-1, n_jobs=N_JOBS)),
        CandidateSpec('lightgbm', 'lgbm_depth6_lr0_05_us', LGBMClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, min_child_samples=20, reg_lambda=1.0, objective='binary', random_state=RANDOM_STATE, verbosity=-1, n_jobs=N_JOBS), use_undersampling=True),
        CandidateSpec('lightgbm', 'lgbm_depth8_lr0_03', LGBMClassifier(n_estimators=650, max_depth=8, learning_rate=0.03, subsample=0.9, colsample_bytree=0.8, min_child_samples=25, reg_lambda=2.0, objective='binary', random_state=RANDOM_STATE, verbosity=-1, n_jobs=N_JOBS)),
        CandidateSpec('catboost', 'cat_depth4_lr0_05', CatBoostClassifier(iterations=450, depth=4, learning_rate=0.05, l2_leaf_reg=3.0, loss_function='Logloss', eval_metric='Logloss', random_seed=RANDOM_STATE, verbose=False, allow_writing_files=False, thread_count=CATBOOST_THREAD_COUNT)),
        CandidateSpec('catboost', 'cat_depth6_lr0_05', CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=4.0, loss_function='Logloss', eval_metric='Logloss', random_seed=RANDOM_STATE, verbose=False, allow_writing_files=False, thread_count=CATBOOST_THREAD_COUNT)),
        CandidateSpec('catboost', 'cat_depth8_lr0_03', CatBoostClassifier(iterations=700, depth=8, learning_rate=0.03, l2_leaf_reg=5.0, loss_function='Logloss', eval_metric='Logloss', random_seed=RANDOM_STATE, verbose=False, allow_writing_files=False, thread_count=CATBOOST_THREAD_COUNT)),
        CandidateSpec('catboost', 'cat_depth8_lr0_03_us', CatBoostClassifier(iterations=700, depth=8, learning_rate=0.03, l2_leaf_reg=5.0, loss_function='Logloss', eval_metric='Logloss', random_seed=RANDOM_STATE, verbose=False, allow_writing_files=False, thread_count=CATBOOST_THREAD_COUNT), use_undersampling=True),
    ]


def evaluate_candidate(spec: CandidateSpec, search_df: pd.DataFrame, splits, numeric_features: list[str], categorical_features: list[str], beta: float) -> tuple[pd.DataFrame, dict[str, object]]:
    rows = []
    for fold_number, (train_periods, validation_periods) in enumerate(splits, start=1):
        fold_train = search_df[search_df['period_start'].isin(train_periods)].copy()
        fold_valid = search_df[search_df['period_start'].isin(validation_periods)].copy()
        if spec.use_undersampling:
            fold_train = undersample_training_frame(fold_train, TARGET_COLUMN)
        pipeline = build_pipeline(spec, numeric_features, categorical_features)
        pipeline.fit(fold_train[numeric_features + categorical_features], fold_train[TARGET_COLUMN].astype(int))
        valid_probs = pipeline.predict_proba(fold_valid[numeric_features + categorical_features])[:, 1]
        threshold, threshold_result = select_threshold(fold_valid[TARGET_COLUMN].astype(int), valid_probs, beta)
        rows.append({
            'family': spec.family,
            'model_name': spec.name,
            'use_undersampling': spec.use_undersampling,
            'fold': fold_number,
            'validation_period': validation_periods[0].strftime('%Y-%m'),
            'threshold': threshold,
            **threshold_result,
        })
    fold_df = pd.DataFrame(rows)
    summary = {
        'family': spec.family,
        'model_name': spec.name,
        'use_undersampling': spec.use_undersampling,
        'mean_average_precision': float(fold_df['average_precision'].mean()),
        'mean_roc_auc': float(fold_df['roc_auc'].mean()),
        'mean_f1': float(fold_df['f1'].mean()),
        'mean_recall': float(fold_df['recall'].mean()),
        'mean_precision': float(fold_df['precision'].mean()),
        'mean_balanced_accuracy': float(fold_df['balanced_accuracy'].mean()),
    }
    return fold_df, summary


def fit_family_best(spec: CandidateSpec, search_df: pd.DataFrame, calibration_df: pd.DataFrame, test_df: pd.DataFrame, numeric_features: list[str], categorical_features: list[str], beta: float, output_dir: Path, models_dir: Path) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    pipeline = build_pipeline(spec, numeric_features, categorical_features)
    final_train_df = search_df.copy()
    if spec.use_undersampling:
        final_train_df = undersample_training_frame(final_train_df, TARGET_COLUMN)
    X_search = final_train_df[numeric_features + categorical_features]
    y_search = final_train_df[TARGET_COLUMN].astype(int)
    X_cal = calibration_df[numeric_features + categorical_features]
    y_cal = calibration_df[TARGET_COLUMN].astype(int)
    X_test = test_df[numeric_features + categorical_features]
    y_test = test_df[TARGET_COLUMN].astype(int)

    pipeline.fit(X_search, y_search)
    cal_probs = pipeline.predict_proba(X_cal)[:, 1]
    threshold, calibration_metrics = select_threshold(y_cal, cal_probs, beta)
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = threshold_metrics(y_test, test_probs, threshold)

    predictions = test_df[['state', 'year', 'month', 'period_label', TARGET_COLUMN, 'cholera_cases_t_plus_1']].copy()
    predictions['predicted_probability'] = test_probs
    predictions['predicted_outbreak'] = (predictions['predicted_probability'] >= threshold).astype(int)
    predictions_path = output_dir / f'{spec.name}_test_predictions.csv'
    predictions.to_csv(predictions_path, index=False)

    model_path = models_dir / f'{spec.name}_primary_2018_2025_ensemble.joblib'
    dump(pipeline, model_path)

    summary = {
        'family': spec.family,
        'model_name': spec.name,
        'use_undersampling': spec.use_undersampling,
        'threshold': float(threshold),
        'calibration_metrics': calibration_metrics,
        'test_metrics': test_metrics,
        'model_path': str(model_path),
        'predictions_path': str(predictions_path),
    }
    cal_pred_frame = calibration_df[['state', 'period_label', TARGET_COLUMN]].copy()
    cal_pred_frame['predicted_probability'] = cal_probs
    test_pred_frame = predictions[['state', 'period_label', TARGET_COLUMN, 'predicted_probability']].copy()
    return summary, cal_pred_frame, test_pred_frame


def fit_stack_and_blend(family_results: list[dict[str, object]], calibration_pred_frames: dict[str, pd.DataFrame], test_pred_frames: dict[str, pd.DataFrame], beta: float) -> list[dict[str, object]]:
    family_names = [result['family'] for result in family_results]
    calibration_meta = pd.DataFrame({family: frame['predicted_probability'].to_numpy() for family, frame in calibration_pred_frames.items()})
    calibration_meta['target'] = next(iter(calibration_pred_frames.values()))[TARGET_COLUMN].to_numpy()
    test_meta = pd.DataFrame({family: frame['predicted_probability'].to_numpy() for family, frame in test_pred_frames.items()})
    test_target = next(iter(test_pred_frames.values()))[TARGET_COLUMN].to_numpy()

    weight_values = np.array([max(result['calibration_metrics']['average_precision'], 1e-6) for result in family_results], dtype=float)
    weights = weight_values / weight_values.sum()
    calibration_blend = np.average(calibration_meta[family_names].to_numpy(), axis=1, weights=weights)
    blend_threshold, blend_cal_metrics = select_threshold(calibration_meta['target'], calibration_blend, beta)
    test_blend = np.average(test_meta[family_names].to_numpy(), axis=1, weights=weights)
    blend_test_metrics = threshold_metrics(pd.Series(test_target), test_blend, blend_threshold)

    meta_model = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE)
    meta_model.fit(calibration_meta[family_names], calibration_meta['target'])
    calibration_stack = meta_model.predict_proba(calibration_meta[family_names])[:, 1]
    stack_threshold, stack_cal_metrics = select_threshold(calibration_meta['target'], calibration_stack, beta)
    test_stack = meta_model.predict_proba(test_meta[family_names])[:, 1]
    stack_test_metrics = threshold_metrics(pd.Series(test_target), test_stack, stack_threshold)

    return [
        {
            'family': 'blend',
            'model_name': 'weighted_probability_blend',
            'threshold': float(blend_threshold),
            'calibration_metrics': blend_cal_metrics,
            'test_metrics': blend_test_metrics,
            'weights': {family: float(weight) for family, weight in zip(family_names, weights)},
        },
        {
            'family': 'stacking',
            'model_name': 'logistic_meta_stack',
            'threshold': float(stack_threshold),
            'calibration_metrics': stack_cal_metrics,
            'test_metrics': stack_test_metrics,
            'meta_features': family_names,
        },
    ]


def save_comparison_plot(comparison: pd.DataFrame, path: Path) -> None:
    melted = comparison.melt(id_vars=['family', 'model_name'], value_vars=['recall', 'precision', 'f1', 'roc_auc', 'average_precision'], var_name='metric', value_name='value')
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melted, x='metric', y='value', hue='model_name', ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title('Tuned Base Models and Ensemble Performance on Time-Based Test Set')
    ax.tick_params(axis='x', rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid')

    df = engineer_features(add_time_columns(pd.read_csv(args.input)))
    numeric_features, categorical_features = get_feature_lists(df)
    search_df, calibration_df, test_df, search_periods, calibration_periods, test_periods = time_partition(df, args.test_periods, args.calibration_periods)
    cv_splits = build_cv_splits(search_periods, args.cv_folds)

    specs = candidate_specs()
    fold_tables = []
    candidate_summaries = []
    for spec in specs:
        fold_df, summary = evaluate_candidate(spec, search_df, cv_splits, numeric_features, categorical_features, args.threshold_beta)
        fold_tables.append(fold_df)
        candidate_summaries.append(summary)

    fold_table = pd.concat(fold_tables, ignore_index=True)
    fold_table_path = args.output_dir / 'ensemble_candidate_cv_scores.csv'
    fold_table.to_csv(fold_table_path, index=False)

    summary_table = pd.DataFrame(candidate_summaries).sort_values(['mean_average_precision', 'mean_f1', 'mean_roc_auc'], ascending=[False, False, False]).reset_index(drop=True)
    summary_table_path = args.output_dir / 'ensemble_best_config_summary.csv'
    summary_table.to_csv(summary_table_path, index=False)

    best_specs = []
    for family, family_df in summary_table.groupby('family', sort=False):
        best_name = family_df.iloc[0]['model_name']
        best_specs.append(next(spec for spec in specs if spec.name == best_name))

    family_results = []
    calibration_pred_frames: dict[str, pd.DataFrame] = {}
    test_pred_frames: dict[str, pd.DataFrame] = {}
    for spec in best_specs:
        summary, calibration_preds, test_preds = fit_family_best(spec, search_df, calibration_df, test_df, numeric_features, categorical_features, args.threshold_beta, args.output_dir, args.models_dir)
        family_results.append(summary)
        calibration_pred_frames[spec.family] = calibration_preds
        test_pred_frames[spec.family] = test_preds

    ensemble_results = fit_stack_and_blend(family_results, calibration_pred_frames, test_pred_frames, args.threshold_beta)
    all_results = family_results + ensemble_results

    comparison_rows = []
    for result in all_results:
        test_metrics = result['test_metrics']
        comparison_rows.append({
            'family': result['family'],
            'model_name': result['model_name'],
            'threshold': result['threshold'],
            'use_undersampling': result.get('use_undersampling', False),
            'accuracy': test_metrics['accuracy'],
            'balanced_accuracy': test_metrics['balanced_accuracy'],
            'recall': test_metrics['recall'],
            'precision': test_metrics['precision'],
            'f1': test_metrics['f1'],
            'roc_auc': test_metrics['roc_auc'],
            'average_precision': test_metrics['average_precision'],
        })
    comparison = pd.DataFrame(comparison_rows).sort_values(['f1', 'average_precision', 'roc_auc'], ascending=[False, False, False]).reset_index(drop=True)
    comparison_path = args.output_dir / 'ensemble_model_comparison.csv'
    comparison.to_csv(comparison_path, index=False)
    save_comparison_plot(comparison, args.output_dir / 'ensemble_model_comparison.png')

    summary = {
        'source_dataset': str(args.input),
        'engineered_numeric_features': numeric_features,
        'categorical_features': categorical_features,
        'search_periods': [period.strftime('%Y-%m') for period in search_periods],
        'calibration_periods': [period.strftime('%Y-%m') for period in calibration_periods],
        'test_periods': [period.strftime('%Y-%m') for period in test_periods],
        'cv_fold_count': len(cv_splits),
        'threshold_beta': args.threshold_beta,
        'candidate_cv_scores_path': str(fold_table_path),
        'best_config_summary_path': str(summary_table_path),
        'comparison_path': str(comparison_path),
        'family_best_models': family_results,
        'ensemble_results': ensemble_results,
        'best_overall_model': comparison.iloc[0]['model_name'],
    }
    summary_path = args.output_dir / 'ensemble_model_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'Wrote candidate CV scores to {fold_table_path}')
    print(f'Wrote best config summary to {summary_table_path}')
    print(f'Wrote model comparison to {comparison_path}')
    print(f'Wrote full ensemble summary to {summary_path}')
    print(f"Best overall model: {comparison.iloc[0]['model_name']}")


if __name__ == '__main__':
    main()
