from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from joblib import load
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIMARY = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025.csv'
DEFAULT_FORECAST_READY = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_forecast_ready.csv'
DEFAULT_EDA_SUMMARY = PROJECT_ROOT / 'exploration' / 'primary_2021_2025' / 'eda_summary.json'
DEFAULT_MODEL_SUMMARY = PROJECT_ROOT / 'modeling' / 'primary_2021_2025' / 'baseline_model_summary.json'
DEFAULT_LOGISTIC_PREDICTIONS = PROJECT_ROOT / 'modeling' / 'primary_2021_2025' / 'logistic_regression_test_predictions.csv'
DEFAULT_RF_PREDICTIONS = PROJECT_ROOT / 'modeling' / 'primary_2021_2025' / 'random_forest_test_predictions.csv'
DEFAULT_LOGISTIC_IMPORTANCE = PROJECT_ROOT / 'modeling' / 'primary_2021_2025' / 'logistic_regression_feature_importance.csv'
DEFAULT_RF_IMPORTANCE = PROJECT_ROOT / 'modeling' / 'primary_2021_2025' / 'random_forest_feature_importance.csv'
DEFAULT_CORRELATIONS = PROJECT_ROOT / 'exploration' / 'primary_2021_2025' / 'eda_feature_correlations.csv'
DEFAULT_MODEL = PROJECT_ROOT / 'Models' / 'logistic_regression_primary_2021_2025.joblib'
DEFAULT_DOCS_OUTPUT = PROJECT_ROOT / 'docs' / 'research_outputs' / 'primary_2021_2025'
DEFAULT_VIZ_OUTPUT = PROJECT_ROOT / 'visualizations' / 'primary_2021_2025'
FEATURE_COLUMNS = [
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
    'state',
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Build a research evidence pack for the primary cholera forecasting study.')
    parser.add_argument('--primary', type=Path, default=DEFAULT_PRIMARY)
    parser.add_argument('--forecast-ready', type=Path, default=DEFAULT_FORECAST_READY)
    parser.add_argument('--eda-summary', type=Path, default=DEFAULT_EDA_SUMMARY)
    parser.add_argument('--model-summary', type=Path, default=DEFAULT_MODEL_SUMMARY)
    parser.add_argument('--logistic-predictions', type=Path, default=DEFAULT_LOGISTIC_PREDICTIONS)
    parser.add_argument('--rf-predictions', type=Path, default=DEFAULT_RF_PREDICTIONS)
    parser.add_argument('--logistic-importance', type=Path, default=DEFAULT_LOGISTIC_IMPORTANCE)
    parser.add_argument('--rf-importance', type=Path, default=DEFAULT_RF_IMPORTANCE)
    parser.add_argument('--correlations', type=Path, default=DEFAULT_CORRELATIONS)
    parser.add_argument('--model-path', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--docs-output-dir', type=Path, default=DEFAULT_DOCS_OUTPUT)
    parser.add_argument('--viz-output-dir', type=Path, default=DEFAULT_VIZ_OUTPUT)
    return parser


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding='utf-8'))


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output['period_start'] = pd.to_datetime(output['period_start'])
    output['target_period_start'] = pd.to_datetime(output['target_period_start'])
    output['period_label'] = output['period_start'].dt.strftime('%Y-%m')
    output['target_period_label'] = output['target_period_start'].dt.strftime('%Y-%m')
    output['month_sin'] = output['month'].map(lambda month: math.sin((2.0 * math.pi * month) / 12.0))
    output['month_cos'] = output['month'].map(lambda month: math.cos((2.0 * math.pi * month) / 12.0))
    return output


def clean_feature_name(name: str) -> str:
    cleaned = name.replace('numeric__', '').replace('categorical__state_', 'state: ')
    return cleaned


def add_alert_class(df: pd.DataFrame, watch_threshold: float, warning_threshold: float) -> pd.DataFrame:
    output = df.copy()
    output['alert_class'] = 'No Alert'
    output.loc[output['predicted_probability'] >= watch_threshold, 'alert_class'] = 'Watch'
    output.loc[output['predicted_probability'] >= warning_threshold, 'alert_class'] = 'Warning'
    return output


def build_dataset_profile(primary: pd.DataFrame, forecast_ready: pd.DataFrame, eda_summary: dict[str, object], model_summary: dict[str, object]) -> pd.DataFrame:
    rows = [
        {'metric': 'Primary dataset rows', 'value': int(len(primary))},
        {'metric': 'Forecast-ready rows', 'value': int(len(forecast_ready))},
        {'metric': 'States covered', 'value': int(forecast_ready['state'].nunique())},
        {'metric': 'Forecast-ready periods', 'value': int(forecast_ready['period_label'].nunique())},
        {'metric': 'Primary period start', 'value': str(primary['period_label'].min())},
        {'metric': 'Primary period end', 'value': str(primary['period_label'].max())},
        {'metric': 'Forecast target start', 'value': str(forecast_ready['target_period_label'].min())},
        {'metric': 'Forecast target end', 'value': str(forecast_ready['target_period_label'].max())},
        {'metric': 'Next-month outbreak positive count', 'value': int(eda_summary['target_positive_count'])},
        {'metric': 'Next-month outbreak positive rate', 'value': round(float(eda_summary['target_positive_rate']), 4)},
        {'metric': 'Train rows', 'value': int(model_summary['train_row_count'])},
        {'metric': 'Test rows', 'value': int(model_summary['test_row_count'])},
        {'metric': 'Train positive count', 'value': int(model_summary['train_positive_count'])},
        {'metric': 'Test positive count', 'value': int(model_summary['test_positive_count'])},
    ]
    return pd.DataFrame(rows)


def build_predictor_evidence(correlations: pd.DataFrame, logistic_importance: pd.DataFrame, rf_importance: pd.DataFrame) -> pd.DataFrame:
    corr = correlations.copy()
    corr['feature'] = corr['feature'].astype(str)

    logistic_numeric = logistic_importance.loc[logistic_importance['feature'].str.startswith('numeric__')].copy()
    logistic_numeric['feature'] = logistic_numeric['feature'].str.replace('numeric__', '', regex=False)
    logistic_numeric = logistic_numeric[['feature', 'importance']].rename(columns={'importance': 'logistic_coefficient'})

    rf_numeric = rf_importance.loc[rf_importance['feature'].str.startswith('numeric__')].copy()
    rf_numeric['feature'] = rf_numeric['feature'].str.replace('numeric__', '', regex=False)
    rf_numeric = rf_numeric[['feature', 'importance']].rename(columns={'importance': 'random_forest_importance'})

    merged = corr.merge(logistic_numeric, on='feature', how='left').merge(rf_numeric, on='feature', how='left')
    merged['absolute_logistic_coefficient'] = merged['logistic_coefficient'].abs()
    merged['feature_label'] = merged['feature'].str.replace('_', ' ')
    merged = merged.sort_values(['random_forest_importance', 'absolute_logistic_coefficient'], ascending=[False, False]).reset_index(drop=True)
    return merged[['feature', 'feature_label', 'correlation_with_target', 'logistic_coefficient', 'random_forest_importance']]


def build_objective_matrix() -> pd.DataFrame:
    rows = [
        {
            'objective_id': 'OBJ1',
            'objective': 'Compile a clean state-month cholera dataset for Nigeria from public outbreak reports.',
            'status': 'Completed for primary 2021-2025 analysis window',
            'evidence_files': 'data/processed_data/ncdc/ncdc_cholera_state_month_outcomes.csv; docs/ncdc_manual_qa_audit_2026-04-05.md',
        },
        {
            'objective_id': 'OBJ2',
            'objective': 'Collect and harmonize core predictor datasets for cholera transmission.',
            'status': 'Completed for climate, WASH, population, poverty, and surface water predictors',
            'evidence_files': 'data/processed_data/chirps; data/processed_data/era5; data/processed_data/jmp; data/processed_data/worldpop; data/processed_data/poverty; data/processed_data/jrc_gsw',
        },
        {
            'objective_id': 'OBJ3',
            'objective': 'Construct a state-month research panel dataset covering all 36 states and the FCT.',
            'status': 'Completed for the primary 2021-2025 dataset and forecast-ready subset',
            'evidence_files': 'data/processed_data/final/cholera_modeling_dataset_primary_2021_2025.csv; data/processed_data/final/cholera_modeling_dataset_primary_2021_2025_forecast_ready.csv',
        },
        {
            'objective_id': 'OBJ4',
            'objective': 'Train and compare baseline and tree-based machine learning models for cholera outbreak prediction.',
            'status': 'Completed for Logistic Regression and Random Forest baselines',
            'evidence_files': 'modeling/primary_2021_2025/baseline_model_comparison.csv; modeling/primary_2021_2025/baseline_model_summary.json',
        },
        {
            'objective_id': 'OBJ5',
            'objective': 'Generate interpretable outbreak probabilities and alert classes for early warning use.',
            'status': 'Completed with a first alert prototype based on the best-recall model',
            'evidence_files': 'docs/research_outputs/primary_2021_2025/latest_forecast_alert_table.csv; visualizations/primary_2021_2025/latest_forecast_alerts.png',
        },
    ]
    return pd.DataFrame(rows)


def build_research_question_matrix(best_model_name: str, model_summary: dict[str, object], predictor_evidence: pd.DataFrame) -> pd.DataFrame:
    results = {result['model_name']: result for result in model_summary['results']}
    best_result = results[best_model_name]
    rf_result = results['random_forest']
    top_predictors = predictor_evidence.head(5)['feature_label'].tolist()

    rows = [
        {
            'research_question_id': 'RQ1',
            'research_question': 'Can monthly cholera outbreak risk in Nigeria be predicted at the state level using open climate and vulnerability datasets?',
            'evidence_summary': f"Yes, at a moderate baseline level. {best_model_name} achieved recall {best_result['test_metrics']['recall']:.3f}, precision {best_result['test_metrics']['precision']:.3f}, and ROC-AUC {best_result['test_metrics']['roc_auc']:.3f} on a strict time-based test split.",
        },
        {
            'research_question_id': 'RQ2',
            'research_question': 'Which environmental and socioeconomic variables are the strongest predictors of cholera outbreak occurrence?',
            'evidence_summary': 'Across the correlation and model-based evidence, the strongest recurring signals come from ' + ', '.join(top_predictors) + '.',
        },
        {
            'research_question_id': 'RQ3',
            'research_question': 'How well do simple baseline models compare with tree-based machine learning approaches in predicting cholera outbreak risk?',
            'evidence_summary': f"The recall-oriented logistic baseline outperformed Random Forest on recall ({best_result['test_metrics']['recall']:.3f} vs {rf_result['test_metrics']['recall']:.3f}), while Random Forest had higher precision ({rf_result['test_metrics']['precision']:.3f}) and slightly higher ROC-AUC ({rf_result['test_metrics']['roc_auc']:.3f}).",
        },
        {
            'research_question_id': 'RQ4',
            'research_question': 'Can probabilistic predictions be translated into interpretable alert levels for practical early warning use?',
            'evidence_summary': 'Yes. The best-recall model probabilities were converted into No Alert, Watch, and Warning classes and used to generate a latest-period state alert table for operational interpretation.',
        },
    ]
    return pd.DataFrame(rows)


def plot_model_comparison(comparison: pd.DataFrame, path: Path) -> None:
    melted = comparison.melt(id_vars='model_name', value_vars=['recall', 'precision', 'f1', 'roc_auc'], var_name='metric', value_name='value')
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=melted, x='metric', y='value', hue='model_name', ax=ax, palette=['#1d3557', '#0b6e4f'])
    ax.set_title('Baseline Model Comparison on Time-Based Test Set')
    ax.set_xlabel('Metric')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1)
    save_plot(fig, path)


def plot_confusion_matrix(test_predictions: pd.DataFrame, threshold: float, path: Path) -> None:
    matrix = confusion_matrix(test_predictions['outbreak_binary_t_plus_1'], test_predictions['predicted_outbreak'], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
    ax.set_title(f'Best Model Confusion Matrix (threshold={threshold:.3f})')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_xticklabels(['No outbreak', 'Outbreak'])
    ax.set_yticklabels(['No outbreak', 'Outbreak'], rotation=0)
    save_plot(fig, path)


def plot_probability_distribution(test_predictions: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=test_predictions, x='outbreak_binary_t_plus_1', y='predicted_probability', hue='outbreak_binary_t_plus_1', dodge=False, ax=ax, palette=['#457b9d', '#e63946'])
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    ax.set_title('Predicted Probability by Actual Next-Month Outbreak Status')
    ax.set_xlabel('Actual next-month outbreak')
    ax.set_ylabel('Predicted probability')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['0', '1'])
    save_plot(fig, path)


def plot_alert_rates(alert_summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=alert_summary, x='alert_class', y='actual_outbreak_rate', hue='alert_class', dodge=False, ax=ax, palette=['#a8dadc', '#f4a261', '#e63946'])
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    ax.set_title('Observed Outbreak Rate by Alert Class on Test Set')
    ax.set_xlabel('Alert class')
    ax.set_ylabel('Observed outbreak rate')
    ax.set_ylim(0, 1)
    save_plot(fig, path)


def plot_latest_alerts(latest_alerts: pd.DataFrame, path: Path) -> None:
    top = latest_alerts.head(15).iloc[::-1]
    palette = {'Warning': '#d00000', 'Watch': '#f4a261', 'No Alert': '#457b9d'}
    colors = top['alert_class'].map(palette)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top['state'], top['predicted_probability'], color=colors)
    ax.set_title('Top 15 Forecast States by Predicted Next-Month Outbreak Probability')
    ax.set_xlabel('Predicted outbreak probability')
    ax.set_ylabel('State')
    save_plot(fig, path)


def plot_period_performance(period_summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=period_summary, x='period_label', y='actual_outbreak_rate', marker='o', ax=ax, label='Actual outbreak rate', color='#e63946')
    sns.lineplot(data=period_summary, x='period_label', y='predicted_outbreak_rate', marker='o', ax=ax, label='Predicted outbreak rate', color='#1d3557')
    ax.set_title('Best Model Test-Period Outbreak Rate: Actual vs Predicted')
    ax.set_xlabel('Source period')
    ax.set_ylabel('Outbreak rate')
    ax.tick_params(axis='x', rotation=45)
    save_plot(fig, path)


def build_markdown_report(
    docs_output_dir: Path,
    profile_path: Path,
    question_path: Path,
    objective_path: Path,
    predictor_path: Path,
    alert_path: Path,
    best_model_name: str,
    best_metrics: dict[str, object],
    rf_metrics: dict[str, object],
    latest_forecast_period: str,
) -> str:
    return f"""# Primary Research Evidence Pack

## Scope

- Analysis window: `2021-2025`
- Geography: Nigeria `36 states + FCT`
- Unit of analysis: `state-month`
- Primary target: `one-month-ahead outbreak_binary`
- Best recall model: `{best_model_name}`

## Core Evidence Files

- Dataset profile: `{profile_path.name}`
- Objective matrix: `{objective_path.name}`
- Research question matrix: `{question_path.name}`
- Predictor evidence table: `{predictor_path.name}`
- Latest alert table: `{alert_path.name}`

## Main Findings

- The primary forecast-ready dataset supports a real `one-month-ahead` cholera prediction exercise rather than only same-month classification.
- On the held-out time-based test set, `{best_model_name}` achieved recall `{best_metrics['recall']:.3f}`, precision `{best_metrics['precision']:.3f}`, F1 `{best_metrics['f1']:.3f}`, and ROC-AUC `{best_metrics['roc_auc']:.3f}`.
- Random Forest traded recall for precision, with recall `{rf_metrics['recall']:.3f}` and precision `{rf_metrics['precision']:.3f}`.
- Predictor evidence points most consistently toward rainfall, humidity, water and sanitation access, poverty, and population-related structure as relevant outbreak signals.
- A first operational alert prototype is now available for `{latest_forecast_period}`.

## Interpretation Against Research Questions

The evidence indicates that monthly state-level cholera risk can be predicted from open climate and vulnerability data, but current baseline performance is moderate rather than strong. This is enough to support a defensible first-phase early warning framework, not a mature production forecasting system.

The current results also show that model choice depends on the policy goal. If the priority is to miss fewer outbreaks, the recall-oriented logistic model is preferable. If the priority is fewer false alarms, the random forest is more conservative.

## Next Research Step

The most important next improvement is to add temporal outbreak-history features such as prior-month outbreak, prior-month cases, and short rolling windows. That is the clearest path to stronger predictive evidence in the next model iteration.
"""


def main() -> None:
    args = build_parser().parse_args()
    args.docs_output_dir.mkdir(parents=True, exist_ok=True)
    args.viz_output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid')

    primary = add_time_features(pd.read_csv(args.primary))
    forecast_ready = add_time_features(pd.read_csv(args.forecast_ready))
    eda_summary = load_json(args.eda_summary)
    model_summary = load_json(args.model_summary)
    logistic_predictions = pd.read_csv(args.logistic_predictions)
    logistic_importance = pd.read_csv(args.logistic_importance)
    rf_importance = pd.read_csv(args.rf_importance)
    correlations = pd.read_csv(args.correlations)
    comparison = pd.read_csv(PROJECT_ROOT / 'modeling' / 'primary_2021_2025' / 'baseline_model_comparison.csv')

    best_model_name = str(model_summary['best_model_by_recall'])
    results = {result['model_name']: result for result in model_summary['results']}
    best_metrics = results[best_model_name]['test_metrics']
    rf_metrics = results['random_forest']['test_metrics']
    warning_threshold = float(best_metrics['threshold'])
    watch_threshold = warning_threshold / 2.0

    profile = build_dataset_profile(primary, forecast_ready, eda_summary, model_summary)
    predictor_evidence = build_predictor_evidence(correlations, logistic_importance, rf_importance)
    objective_matrix = build_objective_matrix()
    question_matrix = build_research_question_matrix(best_model_name, model_summary, predictor_evidence)

    test_predictions = add_alert_class(logistic_predictions.copy(), watch_threshold, warning_threshold)
    alert_summary = (
        test_predictions.groupby('alert_class', as_index=False)
        .agg(
            row_count=('state', 'size'),
            predicted_positive_count=('predicted_outbreak', 'sum'),
            actual_positive_count=('outbreak_binary_t_plus_1', 'sum'),
            mean_predicted_probability=('predicted_probability', 'mean'),
        )
    )
    alert_summary['actual_outbreak_rate'] = alert_summary['actual_positive_count'] / alert_summary['row_count']
    alert_summary = alert_summary.sort_values('mean_predicted_probability').reset_index(drop=True)

    period_summary = (
        test_predictions.groupby('period_label', as_index=False)
        .agg(
            actual_outbreak_rate=('outbreak_binary_t_plus_1', 'mean'),
            predicted_outbreak_rate=('predicted_outbreak', 'mean'),
            mean_predicted_probability=('predicted_probability', 'mean'),
            actual_positive_count=('outbreak_binary_t_plus_1', 'sum'),
        )
        .sort_values('period_label')
    )

    primary_model = load(args.model_path)
    latest_forecast = primary.loc[primary['target_t_plus_1_available'] == 0].copy()
    latest_source_period = latest_forecast['period_label'].max()
    latest_forecast = latest_forecast.loc[latest_forecast['period_label'] == latest_source_period].copy()
    latest_forecast['predicted_probability'] = primary_model.predict_proba(latest_forecast[FEATURE_COLUMNS])[:, 1]
    latest_forecast = add_alert_class(latest_forecast, watch_threshold, warning_threshold)
    latest_forecast = latest_forecast.sort_values(['predicted_probability', 'state'], ascending=[False, True]).reset_index(drop=True)
    latest_forecast['risk_rank'] = range(1, len(latest_forecast) + 1)
    latest_forecast_table = latest_forecast[[
        'risk_rank',
        'state',
        'period_label',
        'target_period_label',
        'predicted_probability',
        'alert_class',
    ]].rename(columns={
        'period_label': 'source_period',
        'target_period_label': 'forecast_period',
    })

    profile_path = args.docs_output_dir / 'dataset_profile.csv'
    objective_path = args.docs_output_dir / 'objective_evidence_matrix.csv'
    question_path = args.docs_output_dir / 'research_question_evidence_matrix.csv'
    predictor_path = args.docs_output_dir / 'predictor_evidence_table.csv'
    alert_summary_path = args.docs_output_dir / 'test_alert_class_performance.csv'
    period_summary_path = args.docs_output_dir / 'best_model_test_period_summary.csv'
    latest_alert_path = args.docs_output_dir / 'latest_forecast_alert_table.csv'

    profile.to_csv(profile_path, index=False)
    objective_matrix.to_csv(objective_path, index=False)
    question_matrix.to_csv(question_path, index=False)
    predictor_evidence.to_csv(predictor_path, index=False)
    alert_summary.to_csv(alert_summary_path, index=False)
    period_summary.to_csv(period_summary_path, index=False)
    latest_forecast_table.to_csv(latest_alert_path, index=False)

    model_comparison_plot = args.viz_output_dir / 'baseline_model_comparison.png'
    confusion_plot = args.viz_output_dir / 'best_model_confusion_matrix.png'
    probability_plot = args.viz_output_dir / 'best_model_probability_distribution.png'
    alert_plot = args.viz_output_dir / 'alert_class_observed_rate.png'
    latest_alerts_plot = args.viz_output_dir / 'latest_forecast_alerts.png'
    period_plot = args.viz_output_dir / 'best_model_period_performance.png'

    plot_model_comparison(comparison, model_comparison_plot)
    plot_confusion_matrix(test_predictions, warning_threshold, confusion_plot)
    plot_probability_distribution(test_predictions, probability_plot)
    plot_alert_rates(alert_summary, alert_plot)
    plot_latest_alerts(latest_forecast_table, latest_alerts_plot)
    plot_period_performance(period_summary, period_plot)

    report = build_markdown_report(
        args.docs_output_dir,
        profile_path,
        question_path,
        objective_path,
        predictor_path,
        latest_alert_path,
        best_model_name,
        best_metrics,
        rf_metrics,
        latest_forecast_table['forecast_period'].iloc[0],
    )
    report_path = args.docs_output_dir / 'primary_research_evidence_pack.md'
    report_path.write_text(report, encoding='utf-8')

    summary = {
        'best_model_by_recall': best_model_name,
        'warning_threshold': warning_threshold,
        'watch_threshold': watch_threshold,
        'latest_source_period': latest_source_period,
        'latest_forecast_period': str(latest_forecast_table['forecast_period'].iloc[0]),
        'latest_warning_count': int((latest_forecast_table['alert_class'] == 'Warning').sum()),
        'latest_watch_count': int((latest_forecast_table['alert_class'] == 'Watch').sum()),
        'latest_no_alert_count': int((latest_forecast_table['alert_class'] == 'No Alert').sum()),
        'docs_output_dir': str(args.docs_output_dir),
        'viz_output_dir': str(args.viz_output_dir),
    }
    summary_path = args.docs_output_dir / 'research_evidence_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'Wrote research report to {report_path}')
    print(f'Wrote dataset profile to {profile_path}')
    print(f'Wrote latest alert table to {latest_alert_path}')
    print(f'Wrote summary to {summary_path}')
    print(f'Wrote visualizations to {args.viz_output_dir}')


if __name__ == '__main__':
    main()

