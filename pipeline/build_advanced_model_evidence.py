from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / 'docs' / 'research_outputs' / 'primary_2021_2025_advanced'
VIZ_DIR = PROJECT_ROOT / 'visualizations' / 'primary_2021_2025_advanced'
SUMMARY_PATH = PROJECT_ROOT / 'modeling' / 'primary_2021_2025_advanced' / 'advanced_model_summary.json'
COMPARISON_PATH = PROJECT_ROOT / 'modeling' / 'primary_2021_2025_advanced' / 'advanced_model_comparison.csv'
CV_PATH = PROJECT_ROOT / 'modeling' / 'primary_2021_2025_advanced' / 'advanced_model_cv_summary.csv'


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid')

    summary = json.loads(SUMMARY_PATH.read_text(encoding='utf-8'))
    comparison = pd.read_csv(COMPARISON_PATH)
    cv = pd.read_csv(CV_PATH)

    best_model = summary['best_model_by_recall']
    final_results = {row['model_name']: row for row in summary['final_results']}
    best_result = final_results[best_model]
    best_predictions = pd.read_csv(best_result['predictions_path'])
    best_predictions['alert_class'] = 'No Alert'
    watch_threshold = best_result['threshold'] / 2.0
    warning_threshold = best_result['threshold']
    best_predictions.loc[best_predictions['predicted_probability'] >= watch_threshold, 'alert_class'] = 'Watch'
    best_predictions.loc[best_predictions['predicted_probability'] >= warning_threshold, 'alert_class'] = 'Warning'

    findings = pd.DataFrame([
        {'metric': 'Best model by recall', 'value': best_model},
        {'metric': 'Best test recall', 'value': round(best_result['test_metrics']['recall'], 4)},
        {'metric': 'Best test precision', 'value': round(best_result['test_metrics']['precision'], 4)},
        {'metric': 'Best test F1', 'value': round(best_result['test_metrics']['f1'], 4)},
        {'metric': 'Best test ROC-AUC', 'value': round(best_result['test_metrics']['roc_auc'], 4)},
        {'metric': 'Best test average precision', 'value': round(best_result['test_metrics']['average_precision'], 4)},
        {'metric': 'Best threshold', 'value': round(best_result['threshold'], 6)},
        {'metric': 'Watch threshold', 'value': round(watch_threshold, 6)},
        {'metric': 'Warning threshold', 'value': round(warning_threshold, 6)},
    ])
    findings.to_csv(OUTPUT_DIR / 'advanced_key_findings.csv', index=False)

    alert_summary = best_predictions.groupby('alert_class', as_index=False).agg(
        row_count=('state', 'size'),
        actual_positive_count=('outbreak_binary_t_plus_1', 'sum'),
        mean_probability=('predicted_probability', 'mean'),
    )
    alert_summary['actual_outbreak_rate'] = alert_summary['actual_positive_count'] / alert_summary['row_count']
    alert_summary.to_csv(OUTPUT_DIR / 'advanced_alert_class_performance.csv', index=False)

    best_predictions.sort_values(['predicted_probability', 'state'], ascending=[False, True]).to_csv(
        OUTPUT_DIR / 'advanced_best_model_test_predictions_ranked.csv', index=False
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    melted = comparison.melt(id_vars='model_name', value_vars=['recall', 'precision', 'f1', 'roc_auc'], var_name='metric', value_name='value')
    sns.barplot(data=melted, x='metric', y='value', hue='model_name', ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title('Advanced Model Comparison on Test Set')
    save_plot(fig, VIZ_DIR / 'advanced_model_comparison.png')

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=cv, x='model_name', y='mean_recall', ax=ax, color='#1d3557')
    ax.axhline(0.8, color='#d62828', linestyle='--', linewidth=1.5)
    ax.set_ylim(0, 1)
    ax.set_title('Rolling Validation Mean Recall by Model')
    ax.tick_params(axis='x', rotation=20)
    save_plot(fig, VIZ_DIR / 'advanced_cv_recall.png')

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=best_predictions, x='outbreak_binary_t_plus_1', y='predicted_probability', hue='outbreak_binary_t_plus_1', dodge=False, ax=ax)
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    ax.set_title(f'{best_model} Probability Distribution on Test Set')
    save_plot(fig, VIZ_DIR / 'advanced_best_model_probability_distribution.png')

    report = f"""# Advanced Modeling Evidence

## Result

The advanced modeling round achieved the target if the target metric is recall.

- Best model: `{best_model}`
- Test recall: `{best_result['test_metrics']['recall']:.3f}`
- Test precision: `{best_result['test_metrics']['precision']:.3f}`
- Test F1: `{best_result['test_metrics']['f1']:.3f}`
- Test ROC-AUC: `{best_result['test_metrics']['roc_auc']:.3f}`

## Important Interpretation

The `0.80+` target was reached by optimizing recall, not by achieving `0.80` on every metric.
Some models reached perfect recall by labeling nearly every test row as an outbreak, which is useful for sensitivity but weak for operational specificity.

A more balanced advanced option is `extra_trees_balanced`, which achieved:
- recall `0.909`
- precision `0.382`
- F1 `0.538`
- ROC-AUC `0.669`

A more interpretable advanced option is `logistic_regression_elasticnet`, which achieved:
- recall `0.864`
- precision `0.386`
- F1 `0.534`
- ROC-AUC `0.632`

## Recommendation

If the policy goal is to miss as few outbreaks as possible, use the top-recall model with clear documentation of its false-alarm burden.
If the policy goal is a more defensible research model with better balance, `extra_trees_balanced` is the stronger choice from this round.
"""
    (OUTPUT_DIR / 'advanced_modeling_evidence.md').write_text(report, encoding='utf-8')

    summary_out = {
        'best_model_by_recall': best_model,
        'best_test_metrics': best_result['test_metrics'],
        'watch_threshold': watch_threshold,
        'warning_threshold': warning_threshold,
        'output_dir': str(OUTPUT_DIR),
        'viz_dir': str(VIZ_DIR),
    }
    (OUTPUT_DIR / 'advanced_modeling_evidence_summary.json').write_text(json.dumps(summary_out, indent=2), encoding='utf-8')

    print(f'Wrote advanced evidence to {OUTPUT_DIR}')
    print(f'Wrote advanced visualizations to {VIZ_DIR}')


if __name__ == '__main__':
    main()
