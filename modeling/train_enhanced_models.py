"""Enhanced cholera modeling with gradient boosting, Optuna, SMOTE, stacking, and region calibration."""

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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'modeling') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'modeling'))

from cholera_model_config import FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN
from enhanced_model_utils import (
    CandidateSpec,
    add_time_columns,
    apply_calibrator,
    apply_region_calibrators,
    available_feature_columns,
    build_cv_splits,
    build_pipeline,
    classification_metrics,
    evaluate_policy_set,
    extract_importance,
    fit_calibrator,
    fit_region_calibrators,
    maybe_resample_train,
    threshold_free_metrics,
    time_partition,
    sweep_thresholds,
)

DEFAULT_INPUT = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'modeling' / 'primary_2021_2025_enhanced'
DEFAULT_MODELS_DIR = PROJECT_ROOT / 'Models'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Train enhanced cholera models with boosting, stacking, and calibration.')
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--models-dir', type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument('--test-periods', type=int, default=8)
    parser.add_argument('--calibration-periods', type=int, default=4)
    parser.add_argument('--cv-folds', type=int, default=4)
    parser.add_argument('--target-recall', type=float, default=0.80)
    parser.add_argument('--use-smote', action='store_true')
    parser.add_argument('--optuna-trials', type=int, default=20)
    parser.add_argument('--skip-optuna', action='store_true')
    return parser


def _pos_weight(y: pd.Series) -> float:
    positives = float(y.sum())
    negatives = float(len(y) - positives)
    return max(negatives / max(positives, 1.0), 1.0)


def make_base_candidates(pos_weight: float) -> list[CandidateSpec]:
    candidates = [
        CandidateSpec('logistic_c2_0_l10_6', 'linear', LogisticRegression(max_iter=8000, solver='saga', penalty='elasticnet', l1_ratio=0.6, C=2.0, class_weight='balanced', random_state=RANDOM_STATE)),
        CandidateSpec('extra_depth8_leaf2', 'tree', ExtraTreesClassifier(n_estimators=500, max_depth=8, min_samples_leaf=2, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=-1)),
        CandidateSpec('rf_depth8_leaf2', 'tree', RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=2, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=-1)),
        CandidateSpec('hgb_lr0_05_depth6', 'tree', HistGradientBoostingClassifier(learning_rate=0.05, max_depth=6, max_iter=350, min_samples_leaf=15, l2_regularization=0.2, random_state=RANDOM_STATE)),
    ]

    try:
        from catboost import CatBoostClassifier
        candidates.append(CandidateSpec(
            'catboost_default',
            'tree',
            CatBoostClassifier(
                iterations=400,
                depth=6,
                learning_rate=0.05,
                auto_class_weights='Balanced',
                random_seed=RANDOM_STATE,
                verbose=0,
                allow_writing_files=False,
            ),
        ))
    except ImportError:
        pass

    try:
        from xgboost import XGBClassifier
        candidates.append(CandidateSpec(
            'xgboost_default',
            'tree',
            XGBClassifier(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                scale_pos_weight=pos_weight,
                eval_metric='logloss',
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ))
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier
        candidates.append(CandidateSpec(
            'lightgbm_default',
            'tree',
            LGBMClassifier(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                class_weight='balanced',
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            ),
        ))
    except ImportError:
        pass

    return candidates


def tune_with_optuna(spec_name: str, family: str, X_train: pd.DataFrame, y_train: pd.Series, pos_weight: float, trials: int) -> CandidateSpec | None:
    try:
        import optuna
    except ImportError:
        return None

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        if spec_name == 'catboost_default':
            from catboost import CatBoostClassifier
            estimator = CatBoostClassifier(
                iterations=trial.suggest_int('iterations', 200, 700),
                depth=trial.suggest_int('depth', 4, 8),
                learning_rate=trial.suggest_float('learning_rate', 0.02, 0.15, log=True),
                l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 1.0, 10.0),
                auto_class_weights='Balanced',
                random_seed=RANDOM_STATE,
                verbose=0,
                allow_writing_files=False,
            )
        elif spec_name == 'xgboost_default':
            from xgboost import XGBClassifier
            estimator = XGBClassifier(
                n_estimators=trial.suggest_int('n_estimators', 200, 700),
                max_depth=trial.suggest_int('max_depth', 3, 8),
                learning_rate=trial.suggest_float('learning_rate', 0.02, 0.15, log=True),
                subsample=trial.suggest_float('subsample', 0.7, 1.0),
                colsample_bytree=trial.suggest_float('colsample_bytree', 0.7, 1.0),
                scale_pos_weight=pos_weight,
                eval_metric='logloss',
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        elif spec_name == 'lightgbm_default':
            from lightgbm import LGBMClassifier
            estimator = LGBMClassifier(
                n_estimators=trial.suggest_int('n_estimators', 200, 700),
                max_depth=trial.suggest_int('max_depth', 3, 8),
                learning_rate=trial.suggest_float('learning_rate', 0.02, 0.15, log=True),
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

        pipeline = build_pipeline(CandidateSpec('tmp', family, estimator), list(X_train.columns))
        pipeline.fit(X_train, y_train.astype(int))
        scores = pipeline.predict_proba(X_train)[:, 1]
        return average_precision_score(y_train.astype(int), scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    if not study.best_params:
        return None

    best = study.best_params
    if spec_name == 'catboost_default':
        from catboost import CatBoostClassifier
        estimator = CatBoostClassifier(
            iterations=best['iterations'],
            depth=best['depth'],
            learning_rate=best['learning_rate'],
            l2_leaf_reg=best['l2_leaf_reg'],
            auto_class_weights='Balanced',
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
        )
    elif spec_name == 'xgboost_default':
        from xgboost import XGBClassifier
        estimator = XGBClassifier(
            n_estimators=best['n_estimators'],
            max_depth=best['max_depth'],
            learning_rate=best['learning_rate'],
            subsample=best['subsample'],
            colsample_bytree=best['colsample_bytree'],
            scale_pos_weight=pos_weight,
            eval_metric='logloss',
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif spec_name == 'lightgbm_default':
        from lightgbm import LGBMClassifier
        estimator = LGBMClassifier(
            n_estimators=best['n_estimators'],
            max_depth=best['max_depth'],
            learning_rate=best['learning_rate'],
            num_leaves=best['num_leaves'],
            subsample=best['subsample'],
            colsample_bytree=best['colsample_bytree'],
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        return None

    return CandidateSpec(f'{spec_name}_tuned', family, estimator)


def evaluate_candidates(search_df: pd.DataFrame, cv_splits, feature_columns: list[str], use_smote: bool, output_dir: Path):
    pos_weight = _pos_weight(search_df[TARGET_COLUMN])
    candidates = make_base_candidates(pos_weight)
    rows = []
    oof_predictions = pd.DataFrame(index=search_df.index)

    for spec in candidates:
        fold_metrics = []
        oof = pd.Series(index=search_df.index, dtype=float)
        for fold_number, (train_periods, validation_periods) in enumerate(cv_splits, start=1):
            fold_train = search_df[search_df['period_start'].isin(train_periods)].copy()
            fold_valid = search_df[search_df['period_start'].isin(validation_periods)].copy()
            X_train, y_train = maybe_resample_train(fold_train[feature_columns], fold_train[TARGET_COLUMN], feature_columns, use_smote)
            pipeline = build_pipeline(spec, feature_columns)
            pipeline.fit(X_train, y_train.astype(int))
            valid_scores = pd.Series(pipeline.predict_proba(fold_valid[feature_columns])[:, 1], index=fold_valid.index)
            oof.loc[valid_scores.index] = valid_scores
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

        oof_predictions[spec.name] = oof

    fold_df = pd.DataFrame(rows)
    summary_df = fold_df.groupby(['model_name', 'family'], as_index=False).agg(
        mean_roc_auc=('roc_auc', 'mean'),
        mean_average_precision=('average_precision', 'mean'),
        mean_brier=('brier', 'mean'),
        min_fold_average_precision=('average_precision', 'min'),
    ).sort_values(['mean_average_precision', 'mean_roc_auc', 'mean_brier'], ascending=[False, False, True]).reset_index(drop=True)

    fold_df.to_csv(output_dir / 'enhanced_candidate_fold_scores.csv', index=False)
    summary_df.to_csv(output_dir / 'enhanced_candidate_summary.csv', index=False)
    oof_predictions.to_csv(output_dir / 'enhanced_oof_predictions.csv')
    return summary_df, oof_predictions, candidates


def train_stacking_ensemble(
    search_df: pd.DataFrame,
    oof_predictions: pd.DataFrame,
    feature_columns: list[str],
    use_smote: bool,
) -> tuple[Pipeline, pd.Series]:
    meta_features = oof_predictions.dropna(how='all')
    meta_y = search_df.loc[meta_features.index, TARGET_COLUMN].astype(int)
    meta_model = LogisticRegression(max_iter=5000, class_weight='balanced', random_state=RANDOM_STATE)
    meta_model.fit(meta_features.fillna(0.0), meta_y)

    base_specs = []
    for column in meta_features.columns:
        family = 'linear' if 'logistic' in column else 'tree'
        base_specs.append((column, family))

    # Refit base models on full search set for deployment scoring.
    fitted_bases = {}
    pos_weight = _pos_weight(search_df[TARGET_COLUMN])
    for spec in make_base_candidates(pos_weight):
        if spec.name not in meta_features.columns:
            continue
        X_train, y_train = maybe_resample_train(search_df[feature_columns], search_df[TARGET_COLUMN], feature_columns, use_smote)
        pipeline = build_pipeline(spec, feature_columns)
        pipeline.fit(X_train, y_train.astype(int))
        fitted_bases[spec.name] = pipeline

    def predict_proba_stack(X: pd.DataFrame) -> np.ndarray:
        base_scores = []
        for name in meta_features.columns:
            pipeline = fitted_bases[name]
            base_scores.append(pipeline.predict_proba(X)[:, 1])
        meta_X = np.column_stack(base_scores)
        return meta_model.predict_proba(meta_X)[:, 1]

    stack_scores = pd.Series(predict_proba_stack(search_df[feature_columns]), index=search_df.index)
    bundle = {
        'meta_model': meta_model,
        'base_models': fitted_bases,
        'base_model_order': list(meta_features.columns),
        'feature_columns': feature_columns,
    }
    return bundle, stack_scores


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    df = add_time_columns(pd.read_csv(args.input))
    feature_columns = available_feature_columns(df, FEATURE_COLUMNS)
    search_df, calibration_df, test_df, search_periods, calibration_periods, test_periods = time_partition(
        df, args.test_periods, args.calibration_periods
    )
    cv_splits = build_cv_splits(search_periods, args.cv_folds)

    candidate_summary, oof_predictions, candidates = evaluate_candidates(
        search_df, cv_splits, feature_columns, args.use_smote, args.output_dir
    )

    pos_weight = _pos_weight(search_df[TARGET_COLUMN])
    tuned_candidates: list[CandidateSpec] = []
    if not args.skip_optuna:
        for spec in candidates:
            if spec.name in {'catboost_default', 'xgboost_default', 'lightgbm_default'}:
                X_train, y_train = maybe_resample_train(search_df[feature_columns], search_df[TARGET_COLUMN], feature_columns, args.use_smote)
                tuned = tune_with_optuna(spec.name, spec.family, X_train, y_train, pos_weight, args.optuna_trials)
                if tuned is not None:
                    tuned_candidates.append(tuned)

    all_candidates = candidates + tuned_candidates
    if tuned_candidates:
        tuned_summary, _, _ = evaluate_candidates(search_df, cv_splits, feature_columns, args.use_smote, args.output_dir)
        candidate_summary = pd.concat([candidate_summary, tuned_summary], ignore_index=True)
        candidate_summary = candidate_summary.sort_values(['mean_average_precision', 'mean_roc_auc'], ascending=[False, False]).drop_duplicates('model_name')
        candidate_summary.to_csv(args.output_dir / 'enhanced_candidate_summary.csv', index=False)

    best_model_name = candidate_summary.iloc[0]['model_name']
    best_spec = next(spec for spec in all_candidates if spec.name == best_model_name)

    X_search, y_search = maybe_resample_train(search_df[feature_columns], search_df[TARGET_COLUMN], feature_columns, args.use_smote)
    final_pipeline = build_pipeline(best_spec, feature_columns)
    final_pipeline.fit(X_search, y_search.astype(int))

    calibration_raw = pd.Series(final_pipeline.predict_proba(calibration_df[feature_columns])[:, 1], index=calibration_df.index)
    calibration_method, calibrator, calibration_brier = fit_calibrator(calibration_raw, calibration_df[TARGET_COLUMN].astype(int))
    region_calibrators = fit_region_calibrators(calibration_df, calibration_raw)
    calibration_probs = apply_region_calibrators(calibration_df, calibration_raw, calibration_method, calibrator, region_calibrators)

    threshold_sweep, policy_df = sweep_thresholds(calibration_df[TARGET_COLUMN].astype(int), calibration_probs, args.target_recall)
    threshold_sweep.to_csv(args.output_dir / 'enhanced_calibration_threshold_sweep.csv', index=False)
    policy_df.to_csv(args.output_dir / 'enhanced_threshold_policies_calibration.csv', index=False)

    test_raw = pd.Series(final_pipeline.predict_proba(test_df[feature_columns])[:, 1], index=test_df.index)
    test_probs = apply_region_calibrators(test_df, test_raw, calibration_method, calibrator, region_calibrators)
    test_policy_metrics = evaluate_policy_set(test_df[TARGET_COLUMN].astype(int), test_probs, policy_df)
    test_policy_metrics.to_csv(args.output_dir / 'enhanced_threshold_policy_test_metrics.csv', index=False)

    stack_bundle, stack_search_scores = train_stacking_ensemble(search_df, oof_predictions, feature_columns, args.use_smote)
    stack_calibration_raw = pd.Series(
        stack_bundle['meta_model'].predict_proba(
            np.column_stack([
                stack_bundle['base_models'][name].predict_proba(calibration_df[feature_columns])[:, 1]
                for name in stack_bundle['base_model_order']
            ])
        )[:, 1],
        index=calibration_df.index,
    )
    stack_method, stack_calibrator, stack_brier = fit_calibrator(stack_calibration_raw, calibration_df[TARGET_COLUMN].astype(int))
    stack_calibration_probs = apply_calibrator(stack_method, stack_calibrator, stack_calibration_raw)
    stack_threshold_sweep, stack_policy_df = sweep_thresholds(calibration_df[TARGET_COLUMN].astype(int), stack_calibration_probs, args.target_recall)
    stack_test_raw = pd.Series(
        stack_bundle['meta_model'].predict_proba(
            np.column_stack([
                stack_bundle['base_models'][name].predict_proba(test_df[feature_columns])[:, 1]
                for name in stack_bundle['base_model_order']
            ])
        )[:, 1],
        index=test_df.index,
    )
    stack_test_probs = apply_calibrator(stack_method, stack_calibrator, stack_test_raw)
    stack_test_metrics = evaluate_policy_set(test_df[TARGET_COLUMN].astype(int), stack_test_probs, stack_policy_df)
    stack_test_metrics.to_csv(args.output_dir / 'enhanced_stack_test_metrics.csv', index=False)

    best_f1_row = test_policy_metrics.sort_values('f1', ascending=False).iloc[0]
    stack_best_f1_row = stack_test_metrics.sort_values('f1', ascending=False).iloc[0]

    predictions = test_df[['state', 'year', 'month', 'period_label', 'region', TARGET_COLUMN, 'cholera_cases_t_plus_1']].copy()
    predictions['raw_probability'] = test_raw.values
    predictions['calibrated_probability'] = test_probs
    predictions['stack_probability'] = stack_test_probs
    for _, row in policy_df.iterrows():
        predictions[f"pred_{row['policy']}"] = (predictions['calibrated_probability'] >= float(row['threshold'])).astype(int)
    predictions.to_csv(args.output_dir / 'enhanced_best_model_test_predictions.csv', index=False)

    importance = extract_importance(final_pipeline)
    importance.to_csv(args.output_dir / 'enhanced_best_model_feature_importance.csv', index=False)

    model_path = args.models_dir / f'{best_model_name}_primary_2021_2025_enhanced.joblib'
    stack_path = args.models_dir / 'stacked_ensemble_primary_2021_2025_enhanced.joblib'
    dump(
        {
            'pipeline': final_pipeline,
            'calibrator': calibrator,
            'calibration_method': calibration_method,
            'region_calibrators': region_calibrators,
            'policy_df': policy_df,
            'feature_columns': feature_columns,
        },
        model_path,
    )
    dump(stack_bundle | {'calibrator': stack_calibrator, 'calibration_method': stack_method, 'policy_df': stack_policy_df}, stack_path)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=threshold_sweep, x='threshold', y='recall', ax=ax, label='Recall')
    sns.lineplot(data=threshold_sweep, x='threshold', y='precision', ax=ax, label='Precision')
    sns.lineplot(data=threshold_sweep, x='threshold', y='f1', ax=ax, label='F1')
    ax.set_title('Enhanced Model Calibration Threshold Sweep')
    save_plot(fig, args.output_dir / 'enhanced_threshold_sweep.png')

    summary = {
        'source_dataset': str(args.input),
        'feature_count': len(feature_columns),
        'search_periods': [period.strftime('%Y-%m') for period in search_periods],
        'calibration_periods': [period.strftime('%Y-%m') for period in calibration_periods],
        'test_periods': [period.strftime('%Y-%m') for period in test_periods],
        'best_candidate_by_cv_average_precision': best_model_name,
        'best_model_test_metrics_best_f1_policy': best_f1_row.to_dict(),
        'stack_test_metrics_best_f1_policy': stack_best_f1_row.to_dict(),
        'calibration_brier': calibration_brier,
        'stack_calibration_brier': stack_brier,
        'use_smote': args.use_smote,
        'model_path': str(model_path),
        'stack_model_path': str(stack_path),
    }
    (args.output_dir / 'enhanced_model_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')

    print(f'Best candidate: {best_model_name}')
    print(f'Test F1 (best policy): {best_f1_row["f1"]:.3f}')
    print(f'Stack test F1 (best policy): {stack_best_f1_row["f1"]:.3f}')
    print(f'Wrote enhanced outputs to {args.output_dir}')


if __name__ == '__main__':
    main()
