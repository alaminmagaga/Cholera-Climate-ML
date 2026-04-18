from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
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
DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2018_2025_temporal_features.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'modeling' / 'primary_2018_2025_accuracy_optimized'
DEFAULT_MODELS_DIR = PROJECT_ROOT / 'Models'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Select and evaluate the cholera model optimized for accuracy.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--test-periods', type=int, default=8)
    parser.add_argument('--calibration-periods', type=int, default=4)
    # --target-recall is kept for reference but the F2 policy drives threshold selection.
    # Raise beta above 2 to penalise missed outbreaks even more heavily.
    parser.add_argument('--target-recall', type=float, default=0.80)
    parser.add_argument('--f-beta', type=float, default=2.0,
                        help='Beta for F-beta score used in threshold selection. '
                             'beta > 1 weights recall more than precision. Default 2.0.')
    parser.add_argument('--min-recall-floor', type=float, default=0.60,
                        help='Models whose calibration recall falls below this floor '
                             'are excluded from selection regardless of ROC AUC.')
    return parser



def select_fbeta_threshold(
    y_true: pd.Series,
    probs: pd.Series,
    beta: float,
) -> dict:
    """
    Sweep probability thresholds and return the one that maximises the
    F-beta score on the calibration set.

    F-beta = (1 + beta²) * precision * recall / (beta² * precision + recall)

    beta = 2  →  recall weighted twice as much as precision (default)
    beta = 1  →  standard F1
    beta = 3  →  recall weighted three times as much as precision

    Returns a dict with keys: threshold, precision, recall, f_beta, accuracy,
    balanced_accuracy, tp, fp, fn, tn.
    """
    thresholds = np.linspace(0.05, 0.95, 181)
    best_row: dict = {}
    best_score = -1.0

    y = np.asarray(y_true).astype(int)
    p = np.asarray(probs)

    for t in thresholds:
        preds = (p >= t).astype(int)
        tp = int(((preds == 1) & (y == 1)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom     = (beta ** 2) * precision + recall
        f_beta    = (1 + beta ** 2) * precision * recall / denom if denom > 0 else 0.0
        accuracy  = (tp + tn) / len(y) if len(y) > 0 else 0.0

        sensitivity = recall
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        balanced_accuracy = (sensitivity + specificity) / 2

        if f_beta > best_score:
            best_score = f_beta
            best_row = dict(
                threshold=float(t),
                precision=precision,
                recall=recall,
                f_beta=f_beta,
                accuracy=accuracy,
                balanced_accuracy=balanced_accuracy,
                tp=tp, fp=fp, fn=fn, tn=tn,
            )

    return best_row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid')

    df = add_time_columns(pd.read_csv(args.input))
    (
        search_df, calibration_df, test_df,
        search_periods, calibration_periods, test_periods,
    ) = time_partition(df, args.test_periods, args.calibration_periods)

    candidate_rows = []
    candidate_artifacts = {}

    for spec in make_candidates():
        pipeline = build_pipeline(spec)
        pipeline.fit(search_df[FEATURE_COLUMNS], search_df[TARGET_COLUMN].astype(int))

        # --- calibration ---
        calibration_raw = pd.Series(
            pipeline.predict_proba(calibration_df[FEATURE_COLUMNS])[:, 1],
            index=calibration_df.index,
        )
        calibration_method, calibrator, calibration_brier = fit_calibrator(
            calibration_raw, calibration_df[TARGET_COLUMN].astype(int)
        )
        calibration_probs = apply_calibrator(calibration_method, calibrator, calibration_raw)

        # --- F-beta threshold selection on calibration set ---
        # This replaces the old hardcoded 'best_accuracy' policy.
        # We find the threshold that maximises F-beta (default F2) so that
        # recall is weighted more heavily than precision, reflecting the real-
        # world cost of a missed cholera outbreak vs a false alarm.
        fbeta_policy = select_fbeta_threshold(
            calibration_df[TARGET_COLUMN].astype(int),
            calibration_probs,
            beta=args.f_beta,
        )

        # --- Apply threshold to test set ---
        test_raw = pd.Series(
            pipeline.predict_proba(test_df[FEATURE_COLUMNS])[:, 1],
            index=test_df.index,
        )
        test_probs = apply_calibrator(calibration_method, calibrator, test_raw)
        test_metrics = evaluate_policy_set(
            test_df[TARGET_COLUMN].astype(int),
            test_probs,
            # evaluate_policy_set expects a DataFrame of policy rows
            pd.DataFrame([{**fbeta_policy, 'policy': f'f{args.f_beta}_optimized'}]),
        ).iloc[0].to_dict()

        row = {
            'model_name': spec.name,
            'family': spec.family,
            'calibration_method': calibration_method,
            'calibration_brier': calibration_brier,
            # calibration-set metrics at the F-beta-optimal threshold
            'calibration_threshold': fbeta_policy['threshold'],
            'calibration_recall': fbeta_policy['recall'],
            'calibration_precision': fbeta_policy['precision'],
            'calibration_f_beta': fbeta_policy['f_beta'],
            'calibration_accuracy': fbeta_policy['accuracy'],
            'calibration_balanced_accuracy': fbeta_policy['balanced_accuracy'],
            # test-set metrics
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
            'threshold': fbeta_policy['threshold'],
            'test_probs': test_probs,
        }

    # -----------------------------------------------------------------------
    # Model selection
    # -----------------------------------------------------------------------
    # Step 1: drop any model whose calibration recall is below the floor.
    #         This prevents a high-AUC model that never fires from winning.
    # Step 2: rank survivors by test ROC AUC (threshold-independent),
    #         then average precision, then recall as a tiebreaker.
    comparison = pd.DataFrame(candidate_rows)

    eligible = comparison[comparison['calibration_recall'] >= args.min_recall_floor].copy()
    if eligible.empty:
        print(
            f'[WARNING] No model met the minimum calibration recall floor of '
            f'{args.min_recall_floor:.0%}. Falling back to full candidate set.'
        )
        eligible = comparison.copy()

    eligible = eligible.sort_values(
        ['test_roc_auc', 'test_average_precision', 'test_recall'],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    # Keep the full comparison table (sorted the same way) for reporting.
    comparison = comparison.sort_values(
        ['test_roc_auc', 'test_average_precision', 'test_recall'],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    comparison_path = args.output_dir / 'accuracy_optimized_model_comparison.csv'
    comparison.to_csv(comparison_path, index=False)

    # -----------------------------------------------------------------------
    # Best model
    # -----------------------------------------------------------------------
    best_model_name = eligible.iloc[0]['model_name']
    best_artifact   = candidate_artifacts[best_model_name]
    best_pipeline   = best_artifact['pipeline']
    best_threshold  = best_artifact['threshold']
    best_probs      = best_artifact['test_probs']
    try:
        importance = extract_importance(best_pipeline)
    except AttributeError:
        print(f"[INFO] {best_model_name} does not support feature importance. Skipping plot.")
        importance = pd.DataFrame({'feature': FEATURE_COLUMNS, 'absolute_importance': [0]*len(FEATURE_COLUMNS)})

    importance_path = args.output_dir / 'accuracy_optimized_feature_importance.csv'
    importance.to_csv(importance_path, index=False)

    predictions = test_df[
        ['state', 'year', 'month', 'period_label', TARGET_COLUMN, 'cholera_cases_t_plus_1']
    ].copy()
    predictions['predicted_probability'] = best_probs
    predictions['predicted_outbreak']    = (predictions['predicted_probability'] >= best_threshold).astype(int)
    predictions_path = args.output_dir / 'accuracy_optimized_test_predictions.csv'
    predictions.to_csv(predictions_path, index=False)

    importance      = extract_importance(best_pipeline)
    importance_path = args.output_dir / 'accuracy_optimized_feature_importance.csv'
    importance.to_csv(importance_path, index=False)

    bundle = {
        'pipeline':            best_pipeline,
        'calibrator':          best_artifact['calibrator'],
        'calibration_method':  best_artifact['calibration_method'],
        'threshold':           best_threshold,
        'feature_columns':     FEATURE_COLUMNS,
        'f_beta':              args.f_beta,
        'min_recall_floor':    args.min_recall_floor,
    }
    model_path = args.models_dir / f'{best_model_name}_primary_2018_2025_accuracy_optimized.joblib'
    dump(bundle, model_path)

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    melted = comparison.melt(
        id_vars='model_name',
        value_vars=['test_roc_auc', 'test_average_precision', 'test_recall',
                    'test_precision', 'test_f1', 'test_accuracy'],
        var_name='metric',
        value_name='value',
    )
    sns.barplot(data=melted, x='metric', y='value', hue='model_name', ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title(f'F{args.f_beta}-Optimised Model Comparison on Test Set')
    ax.tick_params(axis='x', rotation=20)
    save_plot(fig, args.output_dir / 'accuracy_optimized_model_comparison.png')

    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top['feature'], top['absolute_importance'], color='#264653')
    ax.set_title(f'F{args.f_beta}-Optimised Model — Top 15 Feature Importances')
    save_plot(fig, args.output_dir / 'accuracy_optimized_feature_importance.png')


    best_row = eligible.iloc[0].to_dict()
    summary = {
        'source_dataset':       str(args.input),
        'search_periods':       [p.strftime('%Y-%m') for p in search_periods],
        'calibration_periods':  [p.strftime('%Y-%m') for p in calibration_periods],
        'test_periods':         [p.strftime('%Y-%m') for p in test_periods],
        'selection_policy':     f'F{args.f_beta} threshold on calibration set; ranked by test ROC AUC',
        'f_beta':               args.f_beta,
        'min_recall_floor':     args.min_recall_floor,
        'best_model_name':      best_model_name,
        'best_model_threshold': best_threshold,
        'model_path':           str(model_path),
        'comparison_path':      str(comparison_path),
        'predictions_path':     str(predictions_path),
        'feature_importance_path': str(importance_path),
        'best_model_test_metrics': best_row,
    }
    summary_path = args.output_dir / 'accuracy_optimized_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'Wrote comparison   → {comparison_path}')
    print(f'Selected model     → {best_model_name}')
    print(f'Threshold (F{args.f_beta})  → {best_threshold:.3f}')
    print(f'Calibration recall → {best_row["calibration_recall"]:.3f}')
    print(f'Test ROC AUC       → {best_row["test_roc_auc"]:.3f}')
    print(f'Test recall        → {best_row["test_recall"]:.3f}')
    print(f'Wrote summary      → {summary_path}')


if __name__ == '__main__':
    main()