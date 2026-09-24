from __future__ import annotations
import site, sys
user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)
import argparse, json, os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2018_2025_temporal_features.csv'
ADV_SUMMARY = ROOT / 'modeling' / 'primary_2018_2025_advanced' / 'advanced_model_summary.json'
ADV_COMP = ROOT / 'modeling' / 'primary_2018_2025_advanced' / 'advanced_model_comparison.csv'
ACC_SUMMARY = ROOT / 'modeling' / 'primary_2018_2025_accuracy_optimized' / 'accuracy_optimized_summary.json'
OPT_POLICY = ROOT / 'modeling' / 'primary_2018_2025_optimized' / 'optimized_threshold_policy_test_metrics.csv'
EXTRA_IMP = ROOT / 'modeling' / 'primary_2018_2025_advanced' / 'extra_trees_balanced_feature_importance.csv'
LOG_IMP = ROOT / 'modeling' / 'primary_2018_2025_advanced' / 'logistic_regression_elasticnet_feature_importance.csv'
ALERTS = ROOT / 'modeling' / 'january_2026_risk_report.csv'
DOCS = ROOT / 'docs' / 'research_outputs' / 'paper_2018_2025'
VIZ = ROOT / 'visualizations' / 'paper_2018_2025'

CLIMATE = ['rainfall_total','rainfall_anomaly','temp_mean','temp_max','humidity_proxy','month_sin','month_cos']
LAG = ['rainfall_lag1']
VULN = ['improved_water_access','improved_sanitation_access','population_total','population_density','poverty_rate_model','surface_water_occurrence_mean','seasonal_water_fraction','maximum_water_extent_fraction','poor_wash_index']
INTER = ['rainfall_x_poverty','humidity_x_surface_water','temp_x_rainfall']
TEMPORAL = ['current_cases_log1p','current_outbreak_flag','lag1_outbreak','lag2_outbreak','lag3_outbreak','lag1_cases_log1p','lag2_cases_log1p','lag3_cases_log1p','rolling_3m_cases_log1p','rolling_6m_cases_log1p','rolling_3m_outbreak_sum','rolling_6m_outbreak_sum','state_prior_outbreak_rate','state_prior_cases_log1p']
ANALYSIS = ['rainfall_total','rainfall_anomaly','rainfall_lag1','temp_mean','temp_max','humidity_proxy','improved_water_access','improved_sanitation_access','population_density','poverty_rate_model','surface_water_occurrence_mean','poor_wash_index','current_cases_log1p','lag1_outbreak','rolling_3m_outbreak_sum','state_prior_outbreak_rate','rainfall_x_poverty','humidity_x_surface_water','temp_x_rainfall']
N_JOBS = 1 if os.environ.get('NOTEBOOK_SINGLE_THREAD') == '1' else -1


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Build paper evidence pack for 2018-2025 study.')
    p.add_argument('--dataset', type=Path, default=DATASET)
    p.add_argument('--docs-output-dir', type=Path, default=DOCS)
    p.add_argument('--viz-output-dir', type=Path, default=VIZ)
    return p


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding='utf-8'))


def month_name(month: int) -> str:
    return pd.Timestamp(year=2024, month=int(month), day=1).strftime('%b')


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches='tight'); plt.close(fig)


def metric_dict(y: pd.Series, prob: np.ndarray, th: float = 0.5) -> dict[str, float]:
    pred = (prob >= th).astype(int)
    return {
        'accuracy': float(accuracy_score(y, pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'f1': float(f1_score(y, pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y, prob)),
        'average_precision': float(average_precision_score(y, prob)),
    }


def clean_feature(name: str) -> str:
    return name.replace('numeric__', '').replace('categorical__state_', 'state: ')


def feature_group(name: str) -> str:
    name = clean_feature(name)
    if name.startswith('state: '): return 'geography'
    if name in {'rainfall_total','rainfall_anomaly','rainfall_lag1','temp_mean','temp_max','humidity_proxy'}: return 'short_term_climate'
    if name in {'improved_water_access','improved_sanitation_access','population_total','population_density','poverty_rate_model','poverty_rate_missing_flag','poor_wash_index'}: return 'structural_vulnerability'
    if name in {'surface_water_occurrence_mean','seasonal_water_fraction','maximum_water_extent_fraction'}: return 'surface_water'
    if name in {'rainfall_x_poverty','humidity_x_surface_water','temp_x_rainfall'}: return 'interaction_terms'
    if name in {'month_sin','month_cos'}: return 'seasonality'
    return 'outbreak_history'


def add_time_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['period_start'] = pd.to_datetime(out['period_start'])
    out['target_period_start'] = pd.to_datetime(out['target_period_start'])
    out['period_label'] = out['period_start'].dt.strftime('%Y-%m')
    out['target_period_label'] = out['target_period_start'].dt.strftime('%Y-%m')
    out['month_name'] = out['month'].map(month_name)
    return out


def add_severity(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    out = df.copy(); pos = out.loc[out['cholera_cases'] > 0, 'cholera_cases']
    q50 = float(pos.quantile(0.5)) if not pos.empty else 0.0; q75 = float(pos.quantile(0.75)) if not pos.empty else 0.0
    out['severity_class'] = 'none'
    out.loc[(out['cholera_cases'] > 0) & (out['cholera_cases'] <= q50), 'severity_class'] = 'low'
    out.loc[(out['cholera_cases'] > q50) & (out['cholera_cases'] <= q75), 'severity_class'] = 'medium'
    out.loc[out['cholera_cases'] > q75, 'severity_class'] = 'high'
    return out, {'q50': q50, 'q75': q75}


def train_ablation(df: pd.DataFrame, test_periods: list[str]) -> pd.DataFrame:
    m = df.loc[df['target_t_plus_1_available'] == 1].copy(); train = m.loc[~m['period_label'].isin(test_periods)].copy(); test = m.loc[m['period_label'].isin(test_periods)].copy()
    feature_sets = {
        'climate_same_month': CLIMATE,
        'climate_plus_lag': CLIMATE + LAG,
        'climate_plus_vulnerability': CLIMATE + LAG + VULN,
        'climate_plus_interaction': CLIMATE + LAG + VULN + INTER,
        'full_temporal': CLIMATE + LAG + VULN + INTER + TEMPORAL,
    }
    rows = []
    for name, feats in feature_sets.items():
        num = [c for c in feats if c in train.columns]
        pre = ColumnTransformer([('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), num)])
        logit = Pipeline([('pre', pre), ('model', LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42))])
        logit.fit(train[num], train['outbreak_binary_t_plus_1']); lp = logit.predict_proba(test[num])[:, 1]
        rows.append({'model_family': 'logistic_regression', 'feature_set': name, **metric_dict(test['outbreak_binary_t_plus_1'], lp)})
        tree = Pipeline([('imp', SimpleImputer(strategy='median')), ('model', ExtraTreesClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, class_weight='balanced', random_state=42, n_jobs=N_JOBS))])
        tree.fit(train[num], train['outbreak_binary_t_plus_1']); tp = tree.predict_proba(test[num])[:, 1]
        rows.append({'model_family': 'extra_trees', 'feature_set': name, **metric_dict(test['outbreak_binary_t_plus_1'], tp)})
    out = pd.DataFrame(rows); out['feature_set'] = pd.Categorical(out['feature_set'], categories=list(feature_sets), ordered=True)
    return out.sort_values(['model_family','feature_set']).reset_index(drop=True)


def write_report(path: Path, profile: pd.DataFrame, rq: pd.DataFrame, states: pd.DataFrame, months: pd.DataFrame, adv: pd.DataFrame, alerts: pd.DataFrame) -> None:
    best = adv.sort_values(['f1','roc_auc'], ascending=False).iloc[0]
    lines = ['# Paper Research Evidence Pack','', '## Scope','', f"- Rows: `{int(profile.loc[profile.metric=='Rows','value'].iloc[0])}`", f"- States: `{int(profile.loc[profile.metric=='States','value'].iloc[0])}`", f"- Years: `{int(profile.loc[profile.metric=='Year start','value'].iloc[0])}` to `{int(profile.loc[profile.metric=='Year end','value'].iloc[0])}`", '', '## Key Findings','', f"- Highest-risk states include `{', '.join(states.head(5)['state'])}`.", f"- Peak outbreak months include `{', '.join(months.sort_values('outbreak_rate', ascending=False).head(3)['month_name'])}`.", f"- Best advanced model: `{best['model_name']}` with recall `{best['recall']:.3f}`, precision `{best['precision']:.3f}`, F1 `{best['f1']:.3f}`, ROC-AUC `{best['roc_auc']:.3f}`.", f"- Latest alert report covers `{len(alerts)}` states for operational use.", '', '## Main Research Questions','']
    for _, row in rq.iterrows(): lines.append(f"- **{row['question']}** {row['answer_summary']}")
    lines += ['', '## Interpretation','', '- The evidence supports a moderate-performance early warning framework rather than a high-precision operational system.', '- Lagged climate signals add some value, but vulnerability and outbreak-history features contribute more of the measurable gain in this panel.']
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    args = parser().parse_args(); args.docs_output_dir.mkdir(parents=True, exist_ok=True); args.viz_output_dir.mkdir(parents=True, exist_ok=True); sns.set_theme(style='whitegrid')
    df = add_time_cols(pd.read_csv(args.dataset)); df, sev = add_severity(df)
    adv_summary = load_json(ADV_SUMMARY); adv = pd.read_csv(ADV_COMP); acc = load_json(ACC_SUMMARY); opt = pd.read_csv(OPT_POLICY); extra_imp = pd.read_csv(EXTRA_IMP); log_imp = pd.read_csv(LOG_IMP); alerts = pd.read_csv(ALERTS)
    test_periods = [str(x) for x in adv_summary['test_periods']]
    profile = pd.DataFrame([
        {'metric':'Rows','value':int(len(df))},{'metric':'States','value':int(df['state'].nunique())},{'metric':'Regions','value':int(df['region'].nunique())},{'metric':'Year start','value':int(df['year'].min())},{'metric':'Year end','value':int(df['year'].max())},{'metric':'Observed periods','value':int(df['period_label'].nunique())},{'metric':'Outbreak months','value':int(df['outbreak_binary'].sum())},{'metric':'Outbreak rate','value':round(float(df['outbreak_binary'].mean()),4)},{'metric':'Total cholera cases','value':int(df['cholera_cases'].sum())},{'metric':'Forecast-ready rows','value':int(df['target_t_plus_1_available'].sum())},{'metric':'Advanced test rows','value':int(adv_summary['test_row_count'])},{'metric':'Advanced test positives','value':int(adv_summary['test_positive_count'])},
    ])
    recur = df.loc[df['outbreak_binary']==1,['state','year']].drop_duplicates().groupby('state').size().rename('recurrence_years')
    states = df.groupby(['state','region'], as_index=False).agg(row_count=('state','size'), outbreak_months=('outbreak_binary','sum'), total_cases=('cholera_cases','sum'), outbreak_rate=('outbreak_binary','mean'), mean_cases=('cholera_cases','mean'), mean_cases_outbreak_month=('cholera_cases', lambda s: s[s>0].mean() if (s>0).any() else 0.0), high_severity_months=('severity_class', lambda s: (s=='high').sum())).merge(recur, on='state', how='left')
    states['recurrence_years'] = states['recurrence_years'].fillna(0).astype(int); states = states.sort_values(['outbreak_rate','total_cases'], ascending=[False,False]).reset_index(drop=True)
    q1, q3 = states['outbreak_rate'].quantile(0.25), states['outbreak_rate'].quantile(0.75); states['risk_group'] = 'mid_risk'; states.loc[states['outbreak_rate']<=q1,'risk_group']='low_risk'; states.loc[states['outbreak_rate']>=q3,'risk_group']='high_risk'
    years = df.groupby('year', as_index=False).agg(state_month_rows=('state','size'), outbreak_months=('outbreak_binary','sum'), total_cases=('cholera_cases','sum'), outbreak_rate=('outbreak_binary','mean'), mean_cases_outbreak_month=('cholera_cases', lambda s: s[s>0].mean() if (s>0).any() else 0.0)).sort_values('year')
    months = df.groupby(['month','month_name'], as_index=False).agg(outbreak_months=('outbreak_binary','sum'), total_cases=('cholera_cases','sum'), outbreak_rate=('outbreak_binary','mean'), mean_cases_outbreak_month=('cholera_cases', lambda s: s[s>0].mean() if (s>0).any() else 0.0), high_severity_share=('severity_class', lambda s: (s=='high').mean())).sort_values('month')
    regions = df.groupby('region', as_index=False).agg(state_month_rows=('state','size'), outbreak_months=('outbreak_binary','sum'), total_cases=('cholera_cases','sum'), outbreak_rate=('outbreak_binary','mean'), mean_cases_outbreak_month=('cholera_cases', lambda s: s[s>0].mean() if (s>0).any() else 0.0)).sort_values(['outbreak_rate','total_cases'], ascending=[False,False])
    out_df, non_df = df.loc[df['outbreak_binary']==1].copy(), df.loc[df['outbreak_binary']==0].copy(); comp_rows=[]
    for f in ANALYSIS:
        om, nm = float(out_df[f].mean()), float(non_df[f].mean()); ps = float(np.sqrt((out_df[f].var(ddof=1)+non_df[f].var(ddof=1))/2.0)); sd = 0.0 if ps==0 else (om-nm)/ps
        comp_rows.append({'feature':f,'outbreak_mean':om,'non_outbreak_mean':nm,'mean_difference':om-nm,'standardized_difference':sd,'absolute_standardized_difference':abs(sd)})
    outbreak_comp = pd.DataFrame(comp_rows).sort_values('absolute_standardized_difference', ascending=False).reset_index(drop=True)
    risk_df = df.merge(states[['state','risk_group']], on='state', how='left'); risk_sub = risk_df.loc[risk_df['risk_group'].isin(['high_risk','low_risk'])].copy(); risk_rows=[]
    for f in ['outbreak_binary','cholera_cases','rainfall_total','temp_mean','humidity_proxy','improved_water_access','improved_sanitation_access','population_density','poverty_rate_model','surface_water_occurrence_mean','poor_wash_index']:
        g = risk_sub.groupby('risk_group')[f].mean().to_dict(); risk_rows.append({'feature':f,'high_risk_mean':float(g.get('high_risk',0.0)),'low_risk_mean':float(g.get('low_risk',0.0)),'difference_high_minus_low':float(g.get('high_risk',0.0)-g.get('low_risk',0.0))})
    high_low = pd.DataFrame(risk_rows)
    period_df = df.copy(); period_df['period_group'] = np.where(period_df['period_start'] < pd.Timestamp('2023-01-01'), 'earlier_period', 'later_period'); period_rows=[]
    for f in ['outbreak_binary','cholera_cases','rainfall_total','rainfall_lag1','temp_mean','humidity_proxy','current_cases_log1p','state_prior_outbreak_rate']:
        g = period_df.groupby('period_group')[f].mean().to_dict(); period_rows.append({'feature':f,'earlier_period_mean':float(g.get('earlier_period',0.0)),'later_period_mean':float(g.get('later_period',0.0)),'difference_later_minus_earlier':float(g.get('later_period',0.0)-g.get('earlier_period',0.0))})
    period_comp = pd.DataFrame(period_rows)
    severity = df.loc[df['outbreak_binary']==1].groupby('severity_class', as_index=False).agg(outbreak_rows=('state','size'), total_cases=('cholera_cases','sum'), mean_cases=('cholera_cases','mean'), states_affected=('state','nunique')).sort_values('mean_cases')
    group_frames=[]
    for model_name, frame in [('logistic_regression_elasticnet', log_imp), ('extra_trees_balanced', extra_imp)]:
        tmp = frame.copy(); tmp['feature_group'] = tmp['feature'].map(feature_group); tmp['absolute_importance'] = tmp['absolute_importance'].astype(float)
        grp = tmp.groupby('feature_group', as_index=False)['absolute_importance'].sum().rename(columns={'absolute_importance':'group_importance'}); grp['model_name'] = model_name; grp['importance_share'] = grp['group_importance'] / grp['group_importance'].sum(); group_frames.append(grp)
    group_imp = pd.concat(group_frames, ignore_index=True).sort_values(['model_name','importance_share'], ascending=[True,False]).reset_index(drop=True)
    ablation = train_ablation(df, test_periods)
    gain_rows=[]
    for fam in ablation['model_family'].unique():
        s = ablation.loc[ablation['model_family']==fam].set_index('feature_set')
        gain_rows += [
            {'model_family':fam,'comparison':'lagged_climate_vs_same_month','delta_roc_auc':float(s.loc['climate_plus_lag','roc_auc']-s.loc['climate_same_month','roc_auc']),'delta_average_precision':float(s.loc['climate_plus_lag','average_precision']-s.loc['climate_same_month','average_precision'])},
            {'model_family':fam,'comparison':'vulnerability_vs_climate_plus_lag','delta_roc_auc':float(s.loc['climate_plus_vulnerability','roc_auc']-s.loc['climate_plus_lag','roc_auc']),'delta_average_precision':float(s.loc['climate_plus_vulnerability','average_precision']-s.loc['climate_plus_lag','average_precision'])},
            {'model_family':fam,'comparison':'interaction_vs_vulnerability','delta_roc_auc':float(s.loc['climate_plus_interaction','roc_auc']-s.loc['climate_plus_vulnerability','roc_auc']),'delta_average_precision':float(s.loc['climate_plus_interaction','average_precision']-s.loc['climate_plus_vulnerability','average_precision'])},
            {'model_family':fam,'comparison':'full_temporal_vs_interaction','delta_roc_auc':float(s.loc['full_temporal','roc_auc']-s.loc['climate_plus_interaction','roc_auc']),'delta_average_precision':float(s.loc['full_temporal','average_precision']-s.loc['climate_plus_interaction','average_precision'])},
        ]
    gains = pd.DataFrame(gain_rows)
    alert_summary = alerts.groupby('risk_level', as_index=False).agg(state_count=('state','size'), mean_probability=('outbreak_probability','mean'), max_probability=('outbreak_probability','max')).sort_values('mean_probability', ascending=False)
    objectives = pd.DataFrame([
        {'objective_id':'OBJ1','objective':'Compile a clean and harmonized state-month cholera outbreak dataset for Nigeria from publicly available reports.','status':'implemented','evidence_type':'compiled outcomes and QA'},
        {'objective_id':'OBJ2','objective':'Collect and preprocess core predictor datasets on rainfall, temperature, humidity proxies, WASH access, population, poverty, and surface-water exposure.','status':'implemented','evidence_type':'processed predictor tables'},
        {'objective_id':'OBJ3','objective':'Construct a state-month panel dataset covering all 36 states and the FCT in Nigeria.','status':'implemented','evidence_type':'final merged panel'},
        {'objective_id':'OBJ4','objective':'Describe the spatial, temporal, seasonal, and severity-related patterns of cholera outbreaks in Nigeria.','status':'implemented','evidence_type':'descriptive tables and plots'},
        {'objective_id':'OBJ5','objective':'Compare outbreak dynamics across outbreak and non-outbreak months, high-risk and low-risk states, and earlier and later periods.','status':'implemented','evidence_type':'comparative analyses'},
        {'objective_id':'OBJ6','objective':'Examine whether cholera outbreaks are explained more strongly by short-term climatic triggers, persistent structural vulnerability, or their interaction.','status':'implemented','evidence_type':'importance grouping and ablation'},
        {'objective_id':'OBJ7','objective':'Assess the role of lagged climate indicators and other feature structures in improving outbreak prediction.','status':'implemented','evidence_type':'lag and block ablations'},
        {'objective_id':'OBJ8','objective':'Train and compare baseline and advanced machine learning models for state-month cholera outbreak prediction.','status':'implemented','evidence_type':'model comparison outputs'},
        {'objective_id':'OBJ9','objective':'Generate interpretable outbreak probabilities and translate them into simple public-health alert categories.','status':'implemented','evidence_type':'forecast alert tables'},
        {'objective_id':'OBJ10','objective':'Produce a reproducible codebase, cleaned dataset, and research paper draft suitable for publication and policy use.','status':'partially_implemented','evidence_type':'codebase plus evidence pack'},
    ])
    top_state = states.iloc[0]; peak_month = months.sort_values('outbreak_rate', ascending=False).iloc[0]; extra_top = group_imp.loc[group_imp['model_name']=='extra_trees_balanced'].sort_values('importance_share', ascending=False).iloc[0]; best_adv = adv.sort_values(['f1','roc_auc'], ascending=False).iloc[0]; acc_metrics = acc['best_model_test_metrics']; dominant_alert = alert_summary.sort_values('state_count', ascending=False).iloc[0]
    lag_gain = ablation.loc[(ablation['model_family']=='logistic_regression') & (ablation['feature_set']=='climate_plus_lag'),'roc_auc'].iloc[0] - ablation.loc[(ablation['model_family']=='logistic_regression') & (ablation['feature_set']=='climate_same_month'),'roc_auc'].iloc[0]
    vuln_gain = ablation.loc[(ablation['model_family']=='logistic_regression') & (ablation['feature_set']=='climate_plus_vulnerability'),'roc_auc'].iloc[0] - ablation.loc[(ablation['model_family']=='logistic_regression') & (ablation['feature_set']=='climate_plus_lag'),'roc_auc'].iloc[0]
    rq = pd.DataFrame([
        {'question_id':'RQ1','question':'What are the major spatial and temporal patterns of cholera outbreaks in Nigeria?','answer_summary':f"Outbreak burden is spatially concentrated in recurrent states such as {top_state['state']}, and the strongest seasonal peak occurs in {peak_month['month_name']} with outbreak rate {peak_month['outbreak_rate']:.3f}."},
        {'question_id':'RQ2','question':'To what extent are cholera outbreaks explained by climatic factors, structural vulnerability, or their interaction?','answer_summary':f"Grouped feature importance indicates that {extra_top['feature_group']} contributes the largest average share in the best tree-based evidence, while interaction terms add secondary but non-zero signal."},
        {'question_id':'RQ3','question':'Do lagged climate indicators improve the prediction of cholera outbreaks compared with same-month indicators?','answer_summary':f"Yes, modestly. Adding lagged climate changed logistic test ROC-AUC by {lag_gain:.3f} relative to same-month climate-only predictors."},
        {'question_id':'RQ4','question':'How much does prediction performance improve when WASH, poverty, population, and surface-water variables are added to climate predictors?','answer_summary':f"Adding vulnerability variables changed logistic test ROC-AUC by {vuln_gain:.3f} over the climate-plus-lag model; the evidence is mixed on simple block addition, while the largest performance gain comes when temporal outbreak-history features are added."},
        {'question_id':'RQ5','question':'Can a probabilistic machine learning model generate interpretable and operationally useful early-warning estimates for cholera outbreak risk in Nigeria?','answer_summary':f"Yes, with moderate predictive strength. The best advanced model achieved F1 {best_adv['f1']:.3f} and ROC-AUC {best_adv['roc_auc']:.3f}; the operational F1.5-oriented model achieved recall {acc_metrics['test_recall']:.3f} and precision {acc_metrics['test_precision']:.3f}; the latest alert report is dominated by {dominant_alert['risk_level']} classifications."},
    ])
    top_year = years.sort_values('total_cases', ascending=False).iloc[0]; top_region = regions.iloc[0]; strongest = outbreak_comp.head(5)['feature'].tolist(); high_low_top = high_low.sort_values('difference_high_minus_low', ascending=False).iloc[0]; top_alert = alert_summary.sort_values('mean_probability', ascending=False).iloc[0]
    subq = pd.DataFrame([
        {'subquestion':'What months, years, and states show the highest cholera burden, recurrence, and severity?','answer_summary':f"The highest total burden year is {int(top_year['year'])}, the peak month is {peak_month['month_name']}, and the highest-risk state by outbreak rate is {top_state['state']}."},
        {'subquestion':'Do cholera outbreaks follow clear seasonal patterns, and do these patterns vary across years or regions?','answer_summary':f"Yes. Outbreak rates peak in {peak_month['month_name']}, and the highest-burden region in the panel is {top_region['region']}, indicating clear seasonal and regional differences."},
        {'subquestion':'Are rainfall, rainfall anomalies, temperature, humidity, and lagged climate conditions associated with outbreak occurrence?','answer_summary':'Yes. The largest outbreak-vs-non-outbreak standardized differences include ' + ', '.join(strongest[:3]) + ', and lagged rainfall adds measurable predictive value in the ablation results.'},
        {'subquestion':'Do poor sanitation, unsafe water access, poverty, and population pressure help explain persistent outbreak risk?','answer_summary':f"Yes. High-risk states differ strongly from low-risk states on {high_low_top['feature']} and related structural variables, while grouped importance also assigns substantial signal to vulnerability features."},
        {'subquestion':'Does seasonal or persistent surface-water exposure contribute to cholera outbreak risk?','answer_summary':'Yes, but as a secondary contributor relative to outbreak history and vulnerability. Surface-water variables still improve the combined feature block over climate-only specifications.'},
        {'subquestion':'What distinguishes high-risk states from low-risk states, and are there different types of outbreak-prone states in Nigeria?','answer_summary':'High-risk states combine higher outbreak burden with distinct vulnerability and environmental profiles, supporting the idea that outbreak-prone states are not uniform.'},
        {'subquestion':'How do outbreak months differ from non-outbreak months in climate and vulnerability conditions?','answer_summary':'Outbreak months show higher recent-burden indicators and several climate-vulnerability contrasts, with the largest differences concentrated in the top-ranked comparison features.'},
        {'subquestion':'How much explanatory and predictive value is gained when vulnerability indicators are combined with climate variables?','answer_summary':'The ablation tables show mixed gains from adding vulnerability variables alone, with the clearest performance improvement appearing once vulnerability indicators are combined with temporal outbreak-history features.'},
        {'subquestion':'Which modeling approach performs best and remains most interpretable?','answer_summary':f"The strongest balanced advanced result is {best_adv['model_name']}, while logistic regression remains the most interpretable family for explaining predictors."},
        {'subquestion':'Can model outputs be translated into simple alert categories for preparedness planning?','answer_summary':f"Yes. The latest forecast groups states into operational risk levels, with {top_alert['risk_level']} carrying the highest mean outbreak probability."},
    ])
    for name, frame in {'dataset_profile.csv':profile,'objective_evidence_matrix.csv':objectives,'main_research_question_answers.csv':rq,'subquestion_answers.csv':subq,'state_burden_summary.csv':states,'year_burden_summary.csv':years,'month_seasonality_summary.csv':months,'region_summary.csv':regions,'severity_summary.csv':severity,'outbreak_vs_non_outbreak_comparison.csv':outbreak_comp,'high_vs_low_risk_state_comparison.csv':high_low,'early_vs_late_period_comparison.csv':period_comp,'feature_group_importance_summary.csv':group_imp,'ablation_model_comparison.csv':ablation,'ablation_gain_summary.csv':gains,'advanced_model_comparison.csv':adv,'optimized_threshold_policy_test_metrics.csv':opt,'alert_category_summary.csv':alert_summary,'latest_alert_report.csv':alerts}.items(): frame.to_csv(args.docs_output_dir / name, index=False)
    fig, ax = plt.subplots(figsize=(10,8)); top = states.head(20).iloc[::-1]; ax.barh(top['state'], top['outbreak_rate'], color='#b2182b'); ax.set_title('Top 20 States by Outbreak Rate'); save_plot(fig, args.viz_output_dir / 'state_outbreak_rate_top20.png')
    fig, ax1 = plt.subplots(figsize=(10,5)); ax1.bar(years['year'].astype(str), years['total_cases'], color='#4575b4'); ax2 = ax1.twinx(); ax2.plot(years['year'].astype(str), years['outbreak_rate'], color='#d73027', marker='o'); ax1.set_title('Yearly Cholera Burden and Outbreak Rate'); save_plot(fig, args.viz_output_dir / 'year_burden_and_outbreak_rate.png')
    fig, ax = plt.subplots(figsize=(10,5)); sns.lineplot(data=months, x='month_name', y='outbreak_rate', marker='o', ax=ax, color='#d73027'); sns.lineplot(data=months, x='month_name', y='high_severity_share', marker='o', ax=ax, color='#4575b4'); ax.set_title('Seasonality of Outbreak Rate and High-Severity Share'); save_plot(fig, args.viz_output_dir / 'seasonality_outbreak_rate_and_severity.png')
    heat = df.pivot_table(index='region', columns='month_name', values='outbreak_binary', aggfunc='mean'); order = [month_name(m) for m in range(1,13)]; heat = heat.reindex(columns=[m for m in order if m in heat.columns]); fig, ax = plt.subplots(figsize=(11,5)); sns.heatmap(heat, cmap='YlOrRd', ax=ax); ax.set_title('Regional Seasonality Heatmap'); save_plot(fig, args.viz_output_dir / 'region_month_outbreak_heatmap.png')
    heat = df.pivot_table(index='year', columns='month_name', values='outbreak_binary', aggfunc='mean'); heat = heat.reindex(columns=[m for m in order if m in heat.columns]); fig, ax = plt.subplots(figsize=(11,5)); sns.heatmap(heat, cmap='PuBuGn', ax=ax); ax.set_title('Year-by-Month Outbreak Rate Heatmap'); save_plot(fig, args.viz_output_dir / 'year_month_outbreak_heatmap.png')
    topd = outbreak_comp.head(12).iloc[::-1]; cols = ['#b2182b' if x > 0 else '#2166ac' for x in topd['standardized_difference']]; fig, ax = plt.subplots(figsize=(9,7)); ax.barh(topd['feature'], topd['standardized_difference'], color=cols); ax.set_title('Outbreak vs Non-Outbreak Standardized Differences'); save_plot(fig, args.viz_output_dir / 'outbreak_vs_non_outbreak_differences.png')
    tmp = high_low.copy(); tmp['abs_diff'] = tmp['difference_high_minus_low'].abs(); tmp = tmp.sort_values('abs_diff', ascending=False).head(8); melt = tmp.melt(id_vars='feature', value_vars=['high_risk_mean','low_risk_mean'], var_name='group', value_name='value'); fig, ax = plt.subplots(figsize=(10,6)); sns.barplot(data=melt, x='value', y='feature', hue='group', ax=ax, palette=['#d73027','#4575b4']); ax.set_title('High-Risk vs Low-Risk State Profiles'); save_plot(fig, args.viz_output_dir / 'high_vs_low_risk_profiles.png')
    fig, ax = plt.subplots(figsize=(10,6)); sns.barplot(data=group_imp, x='importance_share', y='feature_group', hue='model_name', ax=ax); ax.set_title('Grouped Feature Importance'); save_plot(fig, args.viz_output_dir / 'grouped_feature_importance.png')
    fig, axes = plt.subplots(1,2, figsize=(12,5), sharex=True); sns.lineplot(data=ablation, x='feature_set', y='roc_auc', hue='model_family', marker='o', ax=axes[0]); sns.lineplot(data=ablation, x='feature_set', y='average_precision', hue='model_family', marker='o', ax=axes[1]); axes[0].tick_params(axis='x', rotation=45); axes[1].tick_params(axis='x', rotation=45); axes[0].set_title('Ablation ROC-AUC'); axes[1].set_title('Ablation Average Precision'); save_plot(fig, args.viz_output_dir / 'feature_block_ablation_performance.png')
    topa = alerts.sort_values('outbreak_probability', ascending=False).head(20).iloc[::-1]; pal = {'CRITICAL':'#b2182b','ELEVATED':'#ef8a62','LOW':'#67a9cf'}; fig, ax = plt.subplots(figsize=(10,8)); ax.barh(topa['state'], topa['outbreak_probability'], color=topa['risk_level'].map(lambda x: pal.get(x,'#999999'))); ax.set_title('Top 20 States in Latest Forecast'); save_plot(fig, args.viz_output_dir / 'latest_alerts_top20.png')
    write_report(args.docs_output_dir / 'paper_research_evidence_pack.md', profile, rq, states, months, adv, alerts)
    summary = {'docs_output_dir': str(args.docs_output_dir), 'viz_output_dir': str(args.viz_output_dir), 'test_periods': test_periods, 'severity_thresholds': sev, 'top_state_by_outbreak_rate': str(top_state['state']), 'peak_month_by_outbreak_rate': str(peak_month['month_name']), 'best_advanced_model_by_f1': str(best_adv['model_name'])}
    (args.docs_output_dir / 'paper_evidence_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Wrote paper evidence outputs to {args.docs_output_dir}')
    print(f'Wrote paper visualizations to {args.viz_output_dir}')

if __name__ == '__main__':
    main()
