from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import dump
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_forecast_ready.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'modeling' / 'primary_2021_2025'
DEFAULT_MODELS_DIR = PROJECT_ROOT / 'Models'
TARGET_COLUMN = 'outbreak_binary_t_plus_1'
BASE_NUMERIC_FEATURES = [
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
]
CATEGORICAL_FEATURES = ['state']
RANDOM_STATE = 42


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Train primary cholera forecasting baseline models with a strict time split.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--test-periods', type=int, default=8)
    return parser


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output['period_start'] = pd.to_datetime(dict(year=output['year'], month=output['month'], day=1))
    output['period_label'] = output['period_start'].dt.strftime('%Y-%m')
    output['month_sin'] = pd.Series(output['month']).map(lambda month: __import__('math').sin((2.0 * __import__('math').pi * month) / 12.0))
    output['month_cos'] = pd.Series(output['month']).map(lambda month: __import__('math').cos((2.0 * __import__('math').pi * month) / 12.0))
    return output


def time_split(df: pd.DataFrame, test_periods: int) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    ordered_periods = sorted(df['period_start'].drop_duplicates().tolist())
    if len(ordered_periods) <= test_periods:
        raise RuntimeError('Not enough periods available for the requested time split.')
    train_periods = ordered_periods[:-test_periods]
    test_period_values = ordered_periods[-test_periods:]
    train = df[df['period_start'].isin(train_periods)].copy()
    test = df[df['period_start'].isin(test_period_values)].copy()
    return train, test, [period.strftime('%Y-%m') for period in train_periods], [period.strftime('%Y-%m') for period in test_period_values]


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
            ('encoder', OneHotEncoder(handle_unknown='ignore')),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ('numeric', numeric_pipeline, BASE_NUMERIC_FEATURES),
            ('categorical', categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def choose_threshold(y_true: pd.Series, y_score: pd.Series, beta: float = 2.0) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5
    precision = precision[:-1]
    recall = recall[:-1]
    beta_sq = beta ** 2
    denominator = np.where(((beta_sq * precision) + recall) == 0, 1e-9, (beta_sq * precision) + recall)
    fbeta = ((1 + beta_sq) * precision * recall) / denominator
    best_index = int(np.argmax(fbeta))
    return float(thresholds[best_index])


def safe_roc_auc(y_true: pd.Series, y_score: pd.Series) -> float | None:
    if pd.Series(y_true).nunique() < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def safe_average_precision(y_true: pd.Series, y_score: pd.Series) -> float | None:
    if pd.Series(y_true).nunique() < 2:
        return None
    return float(average_precision_score(y_true, y_score))


def compute_metrics(y_true: pd.Series, y_score: pd.Series, threshold: float) -> dict[str, object]:
    y_pred = (y_score >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        'threshold': threshold,
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'roc_auc': safe_roc_auc(y_true, y_score),
        'average_precision': safe_average_precision(y_true, y_score),
        'confusion_matrix': {
            'tn': int(matrix[0, 0]),
            'fp': int(matrix[0, 1]),
            'fn': int(matrix[1, 0]),
            'tp': int(matrix[1, 1]),
        },
        'predicted_positive_count': int(y_pred.sum()),
        'actual_positive_count': int(y_true.sum()),
    }


def get_feature_importance_table(model_name: str, pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps['preprocess']
    estimator = pipeline.named_steps['model']
    feature_names = preprocessor.get_feature_names_out().tolist()

    if model_name == 'logistic_regression':
        values = estimator.coef_[0]
        table = pd.DataFrame({'feature': feature_names, 'importance': values, 'absolute_importance': abs(values)})
    else:
        values = estimator.feature_importances_
        table = pd.DataFrame({'feature': feature_names, 'importance': values, 'absolute_importance': abs(values)})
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


def train_model(model_name: str, pipeline: Pipeline, train: pd.DataFrame, test: pd.DataFrame, output_dir: Path, models_dir: Path) -> dict[str, object]:
    feature_columns = BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train = train[feature_columns]
    y_train = train[TARGET_COLUMN].astype(int)
    X_test = test[feature_columns]
    y_test = test[TARGET_COLUMN].astype(int)

    pipeline.fit(X_train, y_train)
    train_scores = pd.Series(pipeline.predict_proba(X_train)[:, 1], index=train.index)
    test_scores = pd.Series(pipeline.predict_proba(X_test)[:, 1], index=test.index)
    threshold = choose_threshold(y_train, train_scores)

    train_metrics = compute_metrics(y_train, train_scores, threshold)
    test_metrics = compute_metrics(y_test, test_scores, threshold)

    predictions = test[['state', 'year', 'month', 'period_label', TARGET_COLUMN, 'cholera_cases_t_plus_1']].copy()
    predictions['predicted_probability'] = test_scores.values
    predictions['predicted_outbreak'] = (predictions['predicted_probability'] >= threshold).astype(int)
    predictions_path = output_dir / f'{model_name}_test_predictions.csv'
    predictions.to_csv(predictions_path, index=False)

    importance_table = get_feature_importance_table(model_name, pipeline)
    importance_path = output_dir / f'{model_name}_feature_importance.csv'
    importance_table.to_csv(importance_path, index=False)
    plot_color = '#1d3557' if model_name == 'logistic_regression' else '#0b6e4f'
    plot_path = output_dir / f'{model_name}_feature_importance.png'
    save_importance_plot(importance_table, f'{model_name} Feature Importance', plot_path, plot_color)

    model_path = models_dir / f'{model_name}_primary_2021_2025.joblib'
    dump(pipeline, model_path)

    return {
        'model_name': model_name,
        'model_path': str(model_path),
        'threshold_selection': 'train_set_f2_maximization',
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

    df = pd.read_csv(args.input)
    df = add_time_features(df)
    train, test, train_period_labels, test_period_labels = time_split(df, args.test_periods)

    base_preprocessor = build_preprocessor()
    models = {
        'logistic_regression': Pipeline(
            steps=[
                ('preprocess', base_preprocessor),
                ('model', LogisticRegression(max_iter=5000, class_weight='balanced', solver='liblinear', random_state=RANDOM_STATE)),
            ]
        ),
        'random_forest': Pipeline(
            steps=[
                ('preprocess', build_preprocessor()),
                ('model', RandomForestClassifier(
                    n_estimators=500,
                    min_samples_leaf=2,
                    class_weight='balanced_subsample',
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )),
            ]
        ),
    }

    results = []
    for model_name, pipeline in models.items():
        results.append(train_model(model_name, pipeline, train, test, args.output_dir, args.models_dir))

    comparison = pd.DataFrame(
        [
            {
                'model_name': result['model_name'],
                'threshold': result['test_metrics']['threshold'],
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
            for result in results
        ]
    ).sort_values(['recall', 'f1', 'roc_auc'], ascending=[False, False, False])
    comparison_path = args.output_dir / 'baseline_model_comparison.csv'
    comparison.to_csv(comparison_path, index=False)

    summary = {
        'source_dataset': str(args.input),
        'target_column': TARGET_COLUMN,
        'feature_columns': BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        'train_row_count': int(len(train)),
        'test_row_count': int(len(test)),
        'train_positive_count': int(train[TARGET_COLUMN].sum()),
        'test_positive_count': int(test[TARGET_COLUMN].sum()),
        'train_periods': train_period_labels,
        'test_periods': test_period_labels,
        'test_period_count': args.test_periods,
        'results': results,
        'comparison_table': str(comparison_path),
        'best_model_by_recall': comparison.iloc[0]['model_name'],
    }
    summary_path = args.output_dir / 'baseline_model_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'Wrote model comparison to {comparison_path}')
    print(f'Wrote summary to {summary_path}')
    for result in results:
        print(f"Saved {result['model_name']} model to {result['model_path']}")


if __name__ == '__main__':
    main()

