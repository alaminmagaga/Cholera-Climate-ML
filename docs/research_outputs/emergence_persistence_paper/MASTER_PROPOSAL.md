# Master Proposal

## Active Paper

**Spatiotemporal Forecasting of Cholera Emergence and Persistence Across Nigerian States Using Climate, Spatial Spillover, and Structural Vulnerability Indicators**

This is now the **single active second cholera paper direction**. Work on alternative second-paper targets should be treated as superseded unless they materially support this paper.

## Positioning

This study is designed as a distinct follow-on to the first cholera paper, but it is **not** a minor extension or relabelled version of that manuscript.

### First cholera paper

- focus: classifying or characterizing reported cholera activity at the state-month level
- outcome structure: activity-centered and broad
- main contribution: descriptive epidemiology plus predictive activity classification
- central outputs: burden patterns, activity comparisons, model performance, grouped feature importance, and prototype alert translation

### This paper

- focus: **forecasting state transitions**
- target structure: transition-specific and prospective
- main contribution: separate forecasting of **emergence** and **persistence**
- central outputs: transition dataset, spillover-aware predictors, emergence model, persistence model, transition-specific calibration and error structure

### Core non-overlap claim

The first paper asks:

> Where is reported cholera activity occurring, and how well can it be classified?

This paper asks:

> Can we forecast whether activity will newly emerge in currently inactive states, and whether it will persist in currently active states, using climate, spatial spillover, and structural vulnerability signals?

That is a different scientific question, a different target design, and a different operational use case.

## Why This Is The Right Paper To Pursue

This is the strongest second cholera paper direction because it is:

- more original than generic next-month high-activity prediction
- more epidemiologically interpretable than a single broad activity classifier
- better aligned with spatial spillover ideas
- better suited to transition-aware early warning
- more defensible as a separate paper from the first manuscript

It also creates a clearer opportunity for a reusable forecasting framework:

- emergence among inactive states
- persistence among active states
- explicit use of neighboring-state signals
- comparison of non-spatial, spatial-lag, and graph-informed approaches

## Main Aim

To develop and evaluate a spatiotemporal machine-learning framework for forecasting the **emergence** and **persistence** of reported cholera activity across Nigerian states.

## Main Research Questions

1. Can reported cholera activity emergence be predicted among states that are currently inactive?
2. Can persistence of reported cholera activity be predicted among states that are currently active?
3. Do climate and spatial spillover indicators improve forecasting beyond local epidemiological signals alone?
4. Do emergence and persistence depend on different predictor structures?
5. How well do the resulting models generalize across time and across geopolitical zones?

## Exact Task Definition

The study will be based on **exact consecutive month transitions** only.

Each eligible record is a state observed at month `t` and linked to month `t+1`.

### Transition categories

- inactive -> inactive
- inactive -> active
- active -> active
- active -> inactive

### Primary task: emergence

Restrict to states inactive at month `t`.

- `1` = inactive at `t`, active at `t+1`
- `0` = inactive at `t`, inactive at `t+1`

### Secondary task: persistence

Restrict to states active at month `t`.

- `1` = active at `t`, active at `t+1`
- `0` = active at `t`, inactive at `t+1`

These two tasks must be modeled and evaluated separately.

## Activity Definition

To prevent ambiguity, `active` must be defined explicitly and consistently.

Recommended default:

- `active = 1` if a state records at least one reported suspected or confirmed cholera case in that month
- `inactive = 0` otherwise

If surveillance quality supports a stronger thresholded definition, it may be considered in sensitivity analysis, but the primary transition framework should remain simple and stable enough to preserve event counts.

## Why The Consecutive-Month Audit Comes First

This paper is only feasible if the project data contain enough **exact consecutive month pairs**.

Before any modeling, run a transition audit with the following outputs:

1. number of valid consecutive month pairs
2. number of inactive -> active transitions
3. number of active -> active transitions
4. number of inactive -> inactive transitions
5. number of active -> inactive transitions
6. distribution of transitions by year
7. distribution of transitions by geopolitical zone
8. transition counts per state

This audit is non-negotiable. If transition counts are too sparse, the paper should be reframed before model development.

## Predictor Families

### Local epidemiological predictors

- current activity at month `t`
- recent cases or incidence
- months since previous activity
- duration of current inactive spell
- duration of current active spell
- historical state activity frequency up to time `t`

### Climate and environmental predictors

- rainfall
- rainfall anomaly
- cumulative recent rainfall
- temperature
- humidity proxy
- flood exposure
- surface-water exposure
- seasonal timing

### Structural vulnerability predictors

- water access
- sanitation access
- poverty proxy
- population density
- urbanization proxy
- historical vulnerability indicators

### Spatial spillover predictors

- number of neighboring active states
- proportion of neighboring active states
- neighboring-state mean incidence
- neighboring-state maximum burden
- recent growth in neighboring-state cases
- distance-weighted neighboring activity
- recent emergence in bordering states

## Model Families

### Baselines

- historical state emergence rate
- historical state persistence rate
- seasonal emergence rate
- seasonal persistence rate
- neighboring-state warning rule
- Logistic Regression

### Tree-based machine-learning models

- Random Forest
- XGBoost
- LightGBM
- CatBoost

### Spatial models

- spatial-lag Logistic Regression
- graph-informed gradient boosting
- compact graph neural network, only if the data volume is sufficient

The graph model should be treated as optional. It should not be included just for prestige. If the transition sample is too small, simpler spatial models are preferable and more defensible.

## Validation Design

### Primary validation

Use chronological validation only:

- earlier periods for model development
- later unseen periods for final testing

### Secondary robustness checks

- rolling time-aware validation
- leave-one-zone-out evaluation
- performance by year
- performance by geopolitical zone
- sensitivity to different state-neighbor connection definitions

### What not to do

- do not use random train-test splitting as the main result
- do not mix emergence and persistence tasks into one binary classifier
- do not report only national aggregate performance

## Main Evaluation Metrics

For both emergence and persistence, report:

- PR-AUC
- recall
- precision
- F1
- ROC-AUC
- balanced accuracy
- false-negative rate
- number of false alerts
- event detection percentage
- subgroup performance by zone and year

Calibration should also be included where feasible, especially if the paper claims early-warning usefulness.

## Expected Paper Contribution

The central contribution should be framed as:

> a transition-specific spatiotemporal forecasting framework that separates cholera emergence from persistence and evaluates whether neighboring-state spillover and climate signals provide additional predictive value beyond local epidemiological history.

This is a stronger contribution than generic next-month activity forecasting because it distinguishes two different epidemiological processes.

## Current Venue Reality

As of **Sunday, July 26, 2026**:

- **NeurIPS 2026 main-track abstract deadline: May 4, 2026**
- **NeurIPS 2026 full paper deadline: May 6, 2026**

Those deadlines are already past. So this paper cannot be prepared for a new NeurIPS 2026 main-track submission.

That does **not** mean the paper is a bad idea. It means venue strategy must be realistic:

- a later ML venue cycle
- a domain ML/health venue
- a workshop contribution if an appropriate call remains open elsewhere

## Recommended Immediate Work Sequence

1. run the consecutive-month transition audit
2. confirm emergence and persistence event counts are viable
3. build the transition dataset
4. implement baseline and non-spatial models
5. add spatial spillover features
6. compare spatial vs non-spatial performance
7. only then decide whether graph-informed modeling is justified

## Bottom Line

This is the right paper to focus on if you want one strong, clearly differentiated second cholera manuscript.

Its success depends on discipline:

- keep it transition-specific
- keep emergence and persistence separate
- keep the temporal validation strict
- keep spatial spillover as a real empirical test, not just a title phrase
