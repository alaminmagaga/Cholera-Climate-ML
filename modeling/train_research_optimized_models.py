"""Research-backed cholera model training based on published Nigeria panel studies.

References applied:
- PLOS ONE 2026 (Nigeria LGA): XGBoost + balanced class weights + temporal hold-out + Youden/F-beta thresholds
- Nest Africa state-month framework: CatBoost/XGBoost/LightGBM + weighted probability blending
- Kogi early-warning study: dynamic surge thresholds relative to state baseline
- Panel XGBoost (Uppsala): single well-tuned panel model beats complex per-unit ensembles
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import dump
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'modeling') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'modeling'))

from cholera_model_config import ABLATION_FEATURE_SETS, FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN
from enhanced_model_utils import (
    CandidateSpec,
    add_time_columns,
    apply_calibrator,
    apply_region_calibrators,
    available_feature_columns,
    build_cv_splits,
    build_pipeline,
    classification_metrics,
    extract_importance,
    fit_calibrator,
    fit_region_calibrators,
    maybe_resample_train,
    threshold_free_metrics,
    time_partition,
)

DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'modeling' / 'primary_2021_2025_research'
DEFAULT_MODELS_DIR = PROJECT_ROOT / 'Models'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Train research-optimized cholera models.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--test-periods', type=int, default=8)
    parser.add_argument('--calibration-periods', type=int, default=4)
    parser.add_argument('--cv-folds', type=int, default=4)
    parser.add_argument('--f-beta', type=float, default=1.5)
    parser.add_argument('--min-recall-floor', type=float, default=0.60)
    parser.add_argument('--optuna-trials', type=int, default=25)
    parser.add_argument('--use-smote', action='store_true')
    parser.add_argument('--use-surge-target', action='store_true', help='Use dynamic 2-SD surge target (PLOS ONE style).')
    parser.add_argument('--region-calibration', action='store_true', help='Apply per-region isotonic calibration on top of global calibrator.')
    parser.add_argument('--feature-set', type=str, default='full', choices=list(ABLATION_FEATURE_SETS.keys()))
    return parser


def add_surge_target(df: pd.DataFrame) -> pd.DataFrame:
    """Define surge events as cases exceeding state-month baseline + 2 SD (Kogi/PLOS approach)."""
    output = df.copy()
    output['period_start'] = pd.to_datetime(output['period_start'])
    output['target_period_start'] = pd.to_datetime(output['target_period_start'])
    for col in ['case_baseline_mean', 'case_baseline_std']:
        if col in output.columns:
            output = output.drop(columns=[col])
    baseline = (
        output.groupby(['state', 'month'])['cholera_cases']
        .agg(['mean', 'std'])
        .rename(columns={'mean': 'case_baseline_mean', 'std': 'case_baseline_std'})
        .reset_index()
    )
    baseline['case_baseline_std'] = baseline['case_baseline_std'].fillna(0.0)
    output = output.merge(baseline, on=['state', 'month'], how='left')
    threshold = output['case_baseline_mean'] + 2.0 * output['case_baseline_std']
    output['surge_binary'] = ((output['cholera_cases'] > 0) & (output['cholera_cases'] >= threshold)).astype(int)

    future = output[['state', 'period_start', 'surge_binary']].copy()
    future = future.rename(columns={'period_start': 'target_period_start', 'surge_binary': 'surge_binary_t_plus_1'})
    future['target_period_start'] = pd.to_datetime(future['target_period_start'])
    output = output.merge(future, on=['state', 'target_period_start'], how='left')
    return output


def select_fbeta_threshold(y_true: pd.Series, probs: np.ndarray, beta: float) -> dict:
    thresholds = np.linspace(0.05, 0.95, 181)
    best_row: dict = {}
    best_score = -1.0
    y = np.asarray(y_true).astype(int)
    for threshold in thresholds:
        pred = (probs >= threshold).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        denom = (beta ** 2) * precision + recall
        f_beta = (1 + beta ** 2) * precision * recall / denom if denom else 0.0
        if f_beta > best_score:
            best_score = f_beta
            best_row = {
                'threshold': float(threshold),
                'precision': precision,
                'recall': recall,
                'f_beta': f_beta,
                'f1': (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0,
                'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            }
    return best_row


def youden_threshold(y_true: pd.Series, probs: np.ndarray) -> dict:
    thresholds = np.linspace(0.05, 0.95, 181)
    best_row: dict = {}
    best_j = -1.0
    y = np.asarray(y_true).astype(int)
    for threshold in thresholds:
        pred = (probs >= threshold).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        j = sensitivity + specificity - 1.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        if j > best_j:
            best_j = j
            best_row = {
                'threshold': float(threshold),
                'precision': precision,
                'recall': sensitivity,
                'f1': (2 * precision * sensitivity / (precision + sensitivity)) if (precision + sensitivity) else 0.0,
                'youden_j': j,
                'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            }
    return best_row


def make_research_candidates(pos_weight: float) -> list[CandidateSpec]:
    candidates = [
        CandidateSpec('extra_depth8_leaf2', 'tree', ExtraTreesClassifier(n_estimators=500, max_depth=8, min_samples_leaf=2, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=-1)),
    ]
    try:
        from xgboost import XGBClassifier
        candidates.append(CandidateSpec('xgboost_panel', 'tree', XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
            scale_pos_weight=pos_weight, eval_metric='aucpr', random_state=RANDOM_STATE, n_jobs=-1,
        )))
    except ImportError:
        pass
    try:
        from catboost import CatBoostClassifier
        candidates.append(CandidateSpec('catboost_panel', 'tree', CatBoostClassifier(
            iterations=500, depth=6, learning_rate=0.05, auto_class_weights='Balanced',
            random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False,
        )))
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        candidates.append(CandidateSpec('lightgbm_panel', 'tree', LGBMClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
            class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )))
    except ImportError:
        pass
    return candidates


def tune_candidate(spec_name: str, family: str, search_df: pd.DataFrame, feature_columns: list[str], target_column: str, pos_weight: float, trials: int) -> CandidateSpec | None:
    try:
        import optuna
    except ImportError:
        return None

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        if spec_name == 'xgboost_panel':
            from xgboost import XGBClassifier
            estimator = XGBClassifier(
                n_estimators=trial.suggest_int('n_estimators', 300, 800),
                max_depth=trial.suggest_int('max_depth', 3, 8),
                learning_rate=trial.suggest_float('learning_rate', 0.02, 0.12, log=True),
                subsample=trial.suggest_float('subsample', 0.7, 1.0),
                colsample_bytree=trial.suggest_float('colsample_bytree', 0.7, 1.0),
                min_child_weight=trial.suggest_int('min_child_weight', 1, 8),
                scale_pos_weight=pos_weight,
                eval_metric='aucpr',
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        elif spec_name == 'catboost_panel':
            from catboost import CatBoostClassifier
            estimator = CatBoostClassifier(
                iterations=trial.suggest_int('iterations', 300, 800),
                depth=trial.suggest_int('depth', 4, 8),
                learning_rate=trial.suggest_float('learning_rate', 0.02, 0.12, log=True),
                l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 1.0, 10.0),
                auto_class_weights='Balanced',
                random_seed=RANDOM_STATE,
                verbose=0,
                allow_writing_files=False,
            )
        elif spec_name == 'lightgbm_panel':
            from lightgbm import LGBMClassifier
            estimator = LGBMClassifier(
                n_estimators=trial.suggest_int('n_estimators', 300, 800),
                max_depth=trial.suggest_int('max_depth', 3, 8),
                learning_rate=trial.suggest_float('learning_rate', 0.02, 0.12, log=True),
                num_leaves=trial.suggest_int('num_leaves', 16, 64),
                subsample=trial.suggest_float('subsample', 0.7, 1.0),
                colsample_bytree=trial.suggest_float('colsample_bytree', 0.7, 1.0),
                class_weight='balanced',
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            )
        else:
            return 0.0

        pipeline = build_pipeline(CandidateSpec('tmp', family, estimator), feature_columns)
        pipeline.fit(search_df[feature_columns], search_df[target_column].astype(int))
        scores = pipeline.predict_proba(search_df[feature_columns])[:, 1]
        return average_precision_score(search_df[target_column].astype(int), scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    if not study.best_params:
        return None

    best = study.best_params
    if spec_name == 'xgboost_panel':
        from xgboost import XGBClassifier
        estimator = XGBClassifier(**best, scale_pos_weight=pos_weight, eval_metric='aucpr', random_state=RANDOM_STATE, n_jobs=-1)
    elif spec_name == 'catboost_panel':
        from catboost import CatBoostClassifier
        estimator = CatBoostClassifier(**best, auto_class_weights='Balanced', random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False)
    elif spec_name == 'lightgbm_panel':
        from lightgbm import LGBMClassifier
        estimator = LGBMClassifier(**best, class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    else:
        return None
    return CandidateSpec(f'{spec_name}_tuned', 'tree', estimator)


def collect_oof_predictions(search_df: pd.DataFrame, cv_splits, candidates: list[CandidateSpec], feature_columns: list[str], target_column: str, use_smote: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    oof = pd.DataFrame(index=search_df.index)
    summary_rows = []
    for spec in candidates:
        fold_scores = []
        fold_aucs = []
        oof[spec.name] = np.nan
        for train_periods, validation_periods in cv_splits:
            fold_train = search_df[search_df['period_start'].isin(train_periods)].copy()
            fold_valid = search_df[search_df['period_start'].isin(validation_periods)].copy()
            X_train, y_train = maybe_resample_train(fold_train[feature_columns], fold_train[target_column], feature_columns, use_smote)
            pipeline = build_pipeline(spec, feature_columns)
            pipeline.fit(X_train, y_train.astype(int))
            valid_probs = pd.Series(pipeline.predict_proba(fold_valid[feature_columns])[:, 1], index=fold_valid.index)
            oof.loc[valid_probs.index, spec.name] = valid_probs
            metrics = threshold_free_metrics(fold_valid[target_column].astype(int), valid_probs)
            if metrics['average_precision'] is not None:
                fold_scores.append(metrics['average_precision'])
            if metrics['roc_auc'] is not None:
                fold_aucs.append(metrics['roc_auc'])
        summary_rows.append({
            'model_name': spec.name,
            'mean_average_precision': float(np.nanmean(fold_scores)) if fold_scores else 0.0,
            'mean_roc_auc': float(np.nanmean(fold_aucs)) if fold_aucs else 0.0,
        })
    return oof, pd.DataFrame(summary_rows).sort_values('mean_average_precision', ascending=False).reset_index(drop=True)


def weighted_blend(oof: pd.DataFrame, summary: pd.DataFrame) -> tuple[np.ndarray, dict[str, float]]:
    usable = summary[summary['model_name'].isin(oof.columns)].copy()
    weights = usable['mean_average_precision'].to_numpy()
    weights = weights / weights.sum() if weights.sum() > 0 else np.ones(len(weights)) / len(weights)
    weight_map = dict(zip(usable['model_name'], weights))
    blend = np.zeros(len(oof))
    for name, weight in weight_map.items():
        blend += weight * oof[name].fillna(0.0).to_numpy()
    return blend, weight_map


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    df = add_time_columns(pd.read_csv(args.input))
    if args.use_surge_target:
        df = add_surge_target(df)
        target_column = 'surge_binary_t_plus_1'
        df = df.loc[df[target_column].notna()].copy()
    else:
        target_column = TARGET_COLUMN

    feature_columns = available_feature_columns(df, ABLATION_FEATURE_SETS.get(args.feature_set, FEATURE_COLUMNS))
    search_df, calibration_df, test_df, search_periods, calibration_periods, test_periods = time_partition(
        df, args.test_periods, args.calibration_periods
    )
    cv_splits = build_cv_splits(search_periods, args.cv_folds)
    pos_weight = float((search_df[target_column] == 0).sum() / max((search_df[target_column] == 1).sum(), 1))

    candidates = make_research_candidates(pos_weight)
    tuned = []
    for spec in list(candidates):
        if spec.name in {'xgboost_panel', 'catboost_panel', 'lightgbm_panel'}:
            tuned_spec = tune_candidate(spec.name, spec.family, search_df, feature_columns, target_column, pos_weight, args.optuna_trials)
            if tuned_spec is not None:
                tuned.append(tuned_spec)
    candidates = candidates + tuned

    oof, cv_summary = collect_oof_predictions(search_df, cv_splits, candidates, feature_columns, target_column, args.use_smote)
    cv_summary.to_csv(args.output_dir / 'research_candidate_cv_summary.csv', index=False)
    oof.to_csv(args.output_dir / 'research_oof_predictions.csv')

    blend_oof, blend_weights = weighted_blend(oof, cv_summary)
    blend_ap = average_precision_score(search_df[target_column].astype(int), blend_oof)
    blend_auc = roc_auc_score(search_df[target_column].astype(int), blend_oof)

    fitted_models = {}
    calibration_probs_map = {}
    test_probs_map = {}

    for spec in candidates:
        X_train, y_train = maybe_resample_train(search_df[feature_columns], search_df[target_column], feature_columns, args.use_smote)
        pipeline = build_pipeline(spec, feature_columns)
        pipeline.fit(X_train, y_train.astype(int))
        fitted_models[spec.name] = pipeline
        cal_raw = pipeline.predict_proba(calibration_df[feature_columns])[:, 1]
        cal_raw_series = pd.Series(cal_raw, index=calibration_df.index)
        method, calibrator, _ = fit_calibrator(cal_raw_series, calibration_df[target_column].astype(int))
        region_calibrators = fit_region_calibrators(calibration_df, cal_raw_series, target_column) if args.region_calibration else {}
        if args.region_calibration and region_calibrators:
            calibration_probs_map[spec.name] = apply_region_calibrators(
                calibration_df, cal_raw_series, method, calibrator, region_calibrators,
            )
            test_raw_series = pd.Series(pipeline.predict_proba(test_df[feature_columns])[:, 1], index=test_df.index)
            test_probs_map[spec.name] = apply_region_calibrators(
                test_df, test_raw_series, method, calibrator, region_calibrators,
            )
        else:
            calibration_probs_map[spec.name] = apply_calibrator(method, calibrator, cal_raw_series)
            test_probs_map[spec.name] = apply_calibrator(
                method, calibrator, pd.Series(pipeline.predict_proba(test_df[feature_columns])[:, 1], index=test_df.index),
            )

    blend_cal = np.zeros(len(calibration_df))
    blend_test = np.zeros(len(test_df))
    for name, weight in blend_weights.items():
        blend_cal += weight * calibration_probs_map[name]
        blend_test += weight * test_probs_map[name]

    comparison_rows = []
    eval_items = dict(test_probs_map)
    eval_items['weighted_blend'] = blend_test
    cal_items = dict(calibration_probs_map)
    cal_items['weighted_blend'] = blend_cal

    for label, probs in eval_items.items():
        cal_probs = cal_items[label]
        fbeta = select_fbeta_threshold(calibration_df[target_column].astype(int), cal_probs, args.f_beta)
        youden = youden_threshold(calibration_df[target_column].astype(int), cal_probs)
        for policy_name, policy in [('fbeta', fbeta), ('youden', youden)]:
            metrics = classification_metrics(test_df[target_column].astype(int), probs, policy['threshold'])
            comparison_rows.append({'model_name': label, 'threshold_policy': policy_name, **metrics})

    comparison = pd.DataFrame(comparison_rows)
    comparison = comparison.sort_values(['roc_auc', 'f1', 'recall'], ascending=False)
    comparison.to_csv(args.output_dir / 'research_model_comparison.csv', index=False)

    eligible = comparison[(comparison['threshold_policy'] == 'fbeta') & (comparison['recall'] >= args.min_recall_floor)]
    if eligible.empty:
        eligible = comparison[comparison['threshold_policy'] == 'fbeta']
    best_row = eligible.sort_values(['roc_auc', 'f1', 'recall'], ascending=False).iloc[0]
    best_name = best_row['model_name']

    if best_name == 'weighted_blend':
        best_probs = blend_test
        bundle = {'type': 'weighted_blend', 'weights': blend_weights, 'models': fitted_models, 'feature_columns': feature_columns, 'target_column': target_column}
    else:
        best_probs = test_probs_map[best_name]
        bundle = {'type': 'single', 'pipeline': fitted_models[best_name], 'feature_columns': feature_columns, 'target_column': target_column}

    predictions = test_df[['state', 'year', 'month', 'period_label', target_column, 'cholera_cases_t_plus_1']].copy()
    predictions['predicted_probability'] = best_probs
    predictions['predicted_outbreak'] = (predictions['predicted_probability'] >= float(best_row['threshold'])).astype(int)
    predictions.to_csv(args.output_dir / 'research_best_test_predictions.csv', index=False)

    model_path = args.models_dir / 'research_best_primary_2021_2025.joblib'
    dump(bundle, model_path)

    if best_name != 'weighted_blend' and best_name in fitted_models:
        importance = extract_importance(fitted_models[best_name])
        importance.to_csv(args.output_dir / 'research_feature_importance.csv', index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df = comparison[comparison['threshold_policy'] == 'fbeta'].copy()
    melted = plot_df.melt(id_vars='model_name', value_vars=['f1', 'roc_auc', 'recall', 'precision'], var_name='metric', value_name='value')
    sns.barplot(data=melted, x='metric', y='value', hue='model_name', ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title('Research-Optimized Model Comparison (F-beta threshold)')
    save_plot(fig, args.output_dir / 'research_model_comparison.png')

    summary = {
        'research_basis': [
            'PLOS ONE 2026 Nigeria LGA XGBoost-TDA: temporal hold-out, balanced weights, surge thresholds',
            'Nest Africa state-month: CatBoost/XGBoost/LightGBM + weighted blending',
            'Panel XGBoost: single tuned panel model',
        ],
        'source_dataset': str(args.input),
        'target_column': target_column,
        'best_model': best_name,
        'blend_weights': blend_weights,
        'blend_cv_average_precision': float(blend_ap),
        'blend_cv_roc_auc': float(blend_auc),
        'best_test_metrics': best_row.to_dict(),
        'previous_baseline_reference': {'f1': 0.555, 'roc_auc': 0.668, 'model': 'extra_depth8_leaf2'},
        'improved_over_baseline': {
            'f1': float(best_row['f1']) > 0.555,
            'roc_auc': float(best_row['roc_auc']) > 0.668 if best_row['roc_auc'] is not None else False,
        },
        'feature_set': args.feature_set,
        'region_calibration': args.region_calibration,
        'model_path': str(model_path),
    }
    (args.output_dir / 'research_model_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')

    print(json.dumps(summary, indent=2, default=str))


if __name__ == '__main__':
    main()
