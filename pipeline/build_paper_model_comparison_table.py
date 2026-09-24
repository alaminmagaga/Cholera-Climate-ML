from __future__ import annotations

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / 'modeling' / 'primary_2018_2025_ensemble' / 'ensemble_model_comparison.csv'
OUTPUT_DIR = PROJECT_ROOT / 'docs' / 'research_outputs' / 'paper_2018_2025'
OUTPUT_CSV = OUTPUT_DIR / 'model_performance_comparison_table.csv'
OUTPUT_MD = OUTPUT_DIR / 'model_performance_comparison_table.md'


MODEL_LABELS = {
    'catboost': 'CatBoost',
    'xgboost': 'XGBoost',
    'lightgbm': 'LightGBM',
    'random_forest': 'Random Forest',
    'logistic_regression': 'Logistic Regression',
    'stacking': 'Stacked Ensemble',
    'blend': 'Weighted Blend',
}


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f'No rows found in {path}')
    return rows


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def prettify_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    ranked = sorted(
        rows,
        key=lambda row: (
            as_float(row, 'f1'),
            as_float(row, 'average_precision'),
            as_float(row, 'roc_auc'),
        ),
        reverse=True,
    )
    pretty_rows: list[dict[str, str]] = []
    for rank, row in enumerate(ranked, start=1):
        family = row['family']
        model_name = row['model_name']
        use_undersampling = row.get('use_undersampling', 'False').lower() == 'true'
        pretty_rows.append(
            {
                'Rank': str(rank),
                'Model': MODEL_LABELS.get(family, family.replace('_', ' ').title()),
                'Variant': model_name,
                'Undersampling': 'Yes' if use_undersampling else 'No',
                'Accuracy': f"{as_float(row, 'accuracy'):.3f}",
                'Balanced Accuracy': f"{as_float(row, 'balanced_accuracy'):.3f}",
                'Recall': f"{as_float(row, 'recall'):.3f}",
                'Precision': f"{as_float(row, 'precision'):.3f}",
                'F1': f"{as_float(row, 'f1'):.3f}",
                'ROC-AUC': f"{as_float(row, 'roc_auc'):.3f}",
                'Average Precision': f"{as_float(row, 'average_precision'):.3f}",
            }
        )
    return pretty_rows


def compute_summary(rows: list[dict[str, str]]) -> dict[str, str]:
    metrics = [
        'accuracy',
        'balanced_accuracy',
        'recall',
        'precision',
        'f1',
        'roc_auc',
        'average_precision',
    ]
    metric_means = {
        metric: sum(as_float(row, metric) for row in rows) / len(rows) for metric in metrics
    }
    best_f1 = max(rows, key=lambda row: as_float(row, 'f1'))
    best_roc_auc = max(rows, key=lambda row: as_float(row, 'roc_auc'))
    best_average_precision = max(rows, key=lambda row: as_float(row, 'average_precision'))
    return {
        'mean_accuracy': f"{metric_means['accuracy']:.3f}",
        'mean_balanced_accuracy': f"{metric_means['balanced_accuracy']:.3f}",
        'mean_recall': f"{metric_means['recall']:.3f}",
        'mean_precision': f"{metric_means['precision']:.3f}",
        'mean_f1': f"{metric_means['f1']:.3f}",
        'mean_roc_auc': f"{metric_means['roc_auc']:.3f}",
        'mean_average_precision': f"{metric_means['average_precision']:.3f}",
        'best_f1_model': MODEL_LABELS.get(best_f1['family'], best_f1['family']),
        'best_f1_variant': best_f1['model_name'],
        'best_f1': f"{as_float(best_f1, 'f1'):.3f}",
        'best_roc_auc_model': MODEL_LABELS.get(best_roc_auc['family'], best_roc_auc['family']),
        'best_roc_auc_variant': best_roc_auc['model_name'],
        'best_roc_auc': f"{as_float(best_roc_auc, 'roc_auc'):.3f}",
        'best_average_precision_model': MODEL_LABELS.get(best_average_precision['family'], best_average_precision['family']),
        'best_average_precision_variant': best_average_precision['model_name'],
        'best_average_precision': f"{as_float(best_average_precision, 'average_precision'):.3f}",
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, str]], summary: dict[str, str]) -> None:
    headers = list(rows[0].keys())
    lines = [
        '# Model Performance Comparison Table',
        '',
        'Table prepared from the final `2018-2025` ensemble evaluation on the held-out time-based test set.',
        '',
        '## Summary',
        '',
        f"- Mean accuracy across models: `{summary['mean_accuracy']}`",
        f"- Mean balanced accuracy across models: `{summary['mean_balanced_accuracy']}`",
        f"- Mean recall across models: `{summary['mean_recall']}`",
        f"- Mean precision across models: `{summary['mean_precision']}`",
        f"- Mean F1 across models: `{summary['mean_f1']}`",
        f"- Mean ROC-AUC across models: `{summary['mean_roc_auc']}`",
        f"- Mean average precision across models: `{summary['mean_average_precision']}`",
        f"- Best F1: `{summary['best_f1']}` from `{summary['best_f1_model']} ({summary['best_f1_variant']})`",
        f"- Best ROC-AUC: `{summary['best_roc_auc']}` from `{summary['best_roc_auc_model']} ({summary['best_roc_auc_variant']})`",
        f"- Best average precision: `{summary['best_average_precision']}` from `{summary['best_average_precision_model']} ({summary['best_average_precision_variant']})`",
        '',
        '## Table',
        '',
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(row[header] for header in headers) + ' |')
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_rows = load_rows(INPUT_PATH)
    pretty_rows = prettify_rows(raw_rows)
    summary = compute_summary(raw_rows)
    write_csv(OUTPUT_CSV, pretty_rows)
    write_markdown(OUTPUT_MD, pretty_rows, summary)
    print(f'Wrote {OUTPUT_CSV}')
    print(f'Wrote {OUTPUT_MD}')


if __name__ == '__main__':
    main()
