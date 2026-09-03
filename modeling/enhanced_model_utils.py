"""Shared utilities for enhanced cholera model training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from cholera_model_config import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, RANDOM_STATE, TARGET_COLUMN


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


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output['period_start'] = pd.to_datetime(output['period_start'])
    if 'target_period_start' in output.columns:
        output['target_period_start'] = pd.to_datetime(output['target_period_start'])
    output['period_label'] = output['period_start'].dt.strftime('%Y-%m')
    if 'target_t_plus_1_available' in output.columns:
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


def build_preprocessor(family: str, numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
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
            ('numeric', numeric_pipeline, numeric_features),
            ('categorical', categorical_pipeline, categorical_features),
        ],
        remainder='drop',
    )


def build_pipeline(spec: CandidateSpec, feature_columns: list[str]) -> Pipeline:
    numeric_features = [column for column in feature_columns if column not in CATEGORICAL_FEATURES]
    categorical_features = [column for column in feature_columns if column in CATEGORICAL_FEATURES]
    return Pipeline(
        steps=[
            ('preprocess', build_preprocessor(spec.family, numeric_features, categorical_features)),
            ('model', clone(spec.estimator)),
        ]
    )


def maybe_resample_train(X: pd.DataFrame, y: pd.Series, feature_columns: list[str], use_smote: bool):
    if not use_smote:
        return X, y
    try:
        from imblearn.over_sampling import BorderlineSMOTE
    except ImportError:
        return X, y

    numeric_cols = [column for column in feature_columns if column not in CATEGORICAL_FEATURES]
    if len(pd.Series(y).value_counts()) < 2 or pd.Series(y).sum() < 5:
        return X, y

    X_numeric = X[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0)
    cat_cols = [column for column in CATEGORICAL_FEATURES if column in feature_columns]
    X_cat = pd.get_dummies(X[cat_cols], drop_first=False) if cat_cols else pd.DataFrame(index=X.index)
    X_resample = pd.concat([X_numeric, X_cat], axis=1)
    sampler = BorderlineSMOTE(random_state=RANDOM_STATE)
    try:
        X_resampled, y_resampled = sampler.fit_resample(X_resample, y.astype(int))
    except ValueError:
        return X, y

    resampled = pd.DataFrame(X_resampled, columns=X_resample.columns)
    for column in cat_cols:
        dummy_cols = [col for col in resampled.columns if col.startswith(f'{column}_')]
        if dummy_cols:
            resampled[column] = resampled[dummy_cols].idxmax(axis=1).str.replace(f'{column}_', '', regex=False)
            resampled = resampled.drop(columns=dummy_cols)
    for column in numeric_cols:
        if column not in resampled.columns:
            resampled[column] = 0.0
    return resampled[feature_columns], pd.Series(y_resampled, name=y.name)


def threshold_free_metrics(y_true: pd.Series, y_score: pd.Series) -> dict[str, float | None]:
    if pd.Series(y_true).nunique() < 2:
        return {'roc_auc': None, 'average_precision': None, 'brier': None}
    return {
        'roc_auc': float(roc_auc_score(y_true, y_score)),
        'average_precision': float(average_precision_score(y_true, y_score)),
        'brier': float(brier_score_loss(y_true, y_score)),
    }


def fit_calibrator(raw_probs: pd.Series, y_true: pd.Series):
    clipped = np.clip(raw_probs.to_numpy(), 1e-6, 1 - 1e-6)
    y = y_true.astype(int)
    if y.nunique() < 2:
        return 'identity', None, float(brier_score_loss(y, clipped))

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
    if method == 'identity' or calibrator is None:
        return clipped
    if method == 'isotonic':
        return calibrator.predict(clipped)
    return calibrator.predict_proba(clipped.reshape(-1, 1))[:, 1]


def fit_region_calibrators(
    calibration_df: pd.DataFrame,
    raw_probs: pd.Series,
    target_column: str = TARGET_COLUMN,
) -> dict[str, tuple[str, object]]:
    calibrators: dict[str, tuple[str, object]] = {}
    for region, region_df in calibration_df.groupby('region'):
        if region_df[target_column].nunique() < 2 or len(region_df) < 20:
            continue
        region_probs = raw_probs.loc[region_df.index]
        calibrators[str(region)] = fit_calibrator(region_probs, region_df[target_column].astype(int))[:2]
    return calibrators


def apply_region_calibrators(
    df: pd.DataFrame,
    raw_probs: pd.Series,
    global_method: str,
    global_calibrator,
    region_calibrators: dict[str, tuple[str, object]],
) -> np.ndarray:
    calibrated = apply_calibrator(global_method, global_calibrator, raw_probs)
    if not region_calibrators or 'region' not in df.columns:
        return calibrated

    output = calibrated.copy()
    for region, (method, calibrator) in region_calibrators.items():
        mask = df['region'] == region
        if mask.any():
            output[mask.to_numpy()] = apply_calibrator(method, calibrator, raw_probs.loc[mask])
    return output


def sweep_thresholds(y_true: pd.Series, probs: np.ndarray, target_recall: float = 0.80) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    return threshold_df, pd.DataFrame(policy_rows)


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


def classification_metrics(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict[str, float | int | None]:
    pred = (probs >= threshold).astype(int)
    matrix = confusion_matrix(y_true, pred, labels=[0, 1])
    return {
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
    }


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    y = y_true.astype(float).to_numpy()
    p = np.clip(y_pred, 0, None)
    return {
        'mae': float(mean_absolute_error(y, p)),
        'rmse': float(np.sqrt(mean_squared_error(y, p))),
    }


def extract_importance(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps['preprocess']
    estimator = pipeline.named_steps['model']
    feature_names = preprocessor.get_feature_names_out().tolist()
    if hasattr(estimator, 'coef_'):
        values = estimator.coef_[0]
    elif hasattr(estimator, 'feature_importances_'):
        values = estimator.feature_importances_
    else:
        values = np.zeros(len(feature_names))
    return pd.DataFrame({'feature': feature_names, 'importance': values, 'absolute_importance': np.abs(values)}).sort_values('absolute_importance', ascending=False).reset_index(drop=True)


def available_feature_columns(df: pd.DataFrame, requested: list[str] | None = None) -> list[str]:
    requested = requested or FEATURE_COLUMNS
    return [column for column in requested if column in df.columns]
