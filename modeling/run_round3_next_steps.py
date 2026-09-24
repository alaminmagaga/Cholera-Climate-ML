"""Run all round-3 next-step experiments: failed reruns, hybrid, two-stage, count regression."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
OUT_ROOT = PROJECT_ROOT / 'modeling' / 'performance_experiments' / 'round3'
INPUT_2021 = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2021_2025_enhanced_temporal_features.csv'
BASELINE = {'f1': 0.555, 'roc_auc': 0.668}
CURRENT_BEST = {'f1': 0.583, 'roc_auc': 0.686}


def run_cmd(label: str, cmd: list[str]) -> int:
    print(f'\n>>> {label}')
    return subprocess.run(cmd, cwd=PROJECT_ROOT).returncode


def load_metrics(path: Path, key: str = 'best_test_metrics') -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    if key == 'best_test_metrics':
        return data.get('best_test_metrics', {})
    return data.get('test_classification_metrics', data)


def main() -> None:
    parser = argparse.ArgumentParser(description='Run round-3 next-step pipeline.')
    parser.add_argument('--optuna-trials', type=int, default=12)
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    trials = str(args.optuna_trials)

    rows = []

    # 1. Re-run failed round-2 experiments (fixed bugs)
    for name, out_dir, extra in [
        (
            'region_calibration',
            OUT_ROOT / 'exp01_region_calibration',
            ['--feature-set', 'history_spatial', '--region-calibration', '--optuna-trials', trials],
        ),
        (
            'surge_target',
            OUT_ROOT / 'exp02_surge_target',
            ['--use-surge-target', '--feature-set', 'history_spatial', '--optuna-trials', trials],
        ),
    ]:
        code = run_cmd(
            name,
            [PYTHON, str(PROJECT_ROOT / 'modeling' / 'train_research_optimized_models.py'),
             '--input', str(INPUT_2021), '--output-dir', str(out_dir), *extra],
        )
        if code == 0 and (out_dir / 'research_model_summary.json').exists():
            m = load_metrics(out_dir / 'research_model_summary.json')
            rows.append({'step': name, 'status': 'ok', 'f1': m.get('f1'), 'roc_auc': m.get('roc_auc'),
                         'recall': m.get('recall'), 'precision': m.get('precision')})
        else:
            rows.append({'step': name, 'status': 'failed'})

    # 2. Count regression with history_spatial_climate
    code = run_cmd(
        'count_regression',
        [PYTHON, str(PROJECT_ROOT / 'modeling' / 'train_count_regression.py'),
         '--feature-set', 'history_spatial_climate'],
    )
    count_summary = OUT_ROOT / 'count_regression' / 'count_regression_summary.json'
    if code == 0 and count_summary.exists():
        m = load_metrics(count_summary, key='test_classification_metrics')
        rows.append({'step': 'count_regression', 'status': 'ok', 'f1': m.get('f1'), 'roc_auc': m.get('roc_auc'),
                     'recall': m.get('recall'), 'precision': m.get('precision')})
    else:
        rows.append({'step': 'count_regression', 'status': 'failed'})

    # 3. Hybrid deployment (precision + ROC models)
    code = run_cmd(
        'hybrid_deployment',
        [PYTHON, str(PROJECT_ROOT / 'modeling' / 'build_hybrid_deployment.py'), '--output-dir', str(OUT_ROOT)],
    )
    hybrid_summary = OUT_ROOT / 'hybrid_deployment_summary.json'
    if code == 0 and hybrid_summary.exists():
        m = json.loads(hybrid_summary.read_text(encoding='utf-8')).get('best_test_metrics', {})
        rows.append({'step': 'hybrid_deployment', 'status': 'ok', 'f1': m.get('f1'), 'roc_auc': m.get('roc_auc'),
                     'recall': m.get('recall'), 'precision': m.get('precision'), 'strategy': m.get('strategy')})
    else:
        rows.append({'step': 'hybrid_deployment', 'status': 'failed'})

    # 4. Two-stage alerts
    code = run_cmd(
        'two_stage_alerts',
        [PYTHON, str(PROJECT_ROOT / 'modeling' / 'evaluate_two_stage_alerts.py'), '--output-dir', str(OUT_ROOT)],
    )
    two_stage_summary = OUT_ROOT / 'two_stage_alert_summary.json'
    if code == 0 and two_stage_summary.exists():
        data = json.loads(two_stage_summary.read_text(encoding='utf-8'))
        warning = data.get('warning_stage_metrics', {})
        rows.append({'step': 'two_stage_warning', 'status': 'ok', 'f1': warning.get('f1'), 'roc_auc': warning.get('roc_auc'),
                     'recall': warning.get('recall'), 'precision': warning.get('precision')})
        watch = data.get('watch_stage_metrics', {})
        rows.append({'step': 'two_stage_watch', 'status': 'ok', 'f1': watch.get('f1'), 'roc_auc': watch.get('roc_auc'),
                     'recall': watch.get('recall'), 'precision': watch.get('precision')})
    else:
        rows.append({'step': 'two_stage_alerts', 'status': 'failed'})

    leaderboard = pd.DataFrame(rows)
    ok = leaderboard[leaderboard['status'] == 'ok'].copy()
    if not ok.empty and 'f1' in ok.columns:
        ok = ok.sort_values(['f1'], ascending=False, na_position='last')

    leaderboard_path = OUT_ROOT / 'round3_leaderboard.csv'
    leaderboard.to_csv(leaderboard_path, index=False)

    summary = {
        'baseline_reference': BASELINE,
        'current_best_reference': CURRENT_BEST,
        'leaderboard_path': str(leaderboard_path),
        'best_step': ok.iloc[0].to_dict() if not ok.empty else None,
        'results': rows,
    }
    (OUT_ROOT / 'round3_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')

    print('\n=== ROUND-3 LEADERBOARD ===')
    print(ok.to_string(index=False) if not ok.empty else leaderboard.to_string(index=False))
    print(f'\nSaved to {leaderboard_path}')


if __name__ == '__main__':
    main()
