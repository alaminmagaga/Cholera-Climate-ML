# Forecasting Paper Protocol

## Working Title

**One-Month-Ahead Forecasting of High Reported Cholera Activity Across Nigerian States Using Epidemiological, Climate, and Structural Vulnerability Data**

## Why This Paper Is Different From The First Cholera Paper

This paper must be framed as a **distinct second study**, not a relabelled version of the first manuscript.

### First paper

- primary task: classify `reported cholera activity` at the state-month level
- outcome timing: mostly month `t` or immediate next-month activity with broad activity framing
- main contribution: descriptive epidemiology plus predictive classification of reported activity
- dominant outputs: burden patterns, model comparison, grouped feature importance, prototype alert translation
- main weakness: limited operational specificity, weak threshold discrimination, and manuscript overstatement risk

### Second paper

- primary task: forecast **high reported cholera activity** in month `t+1`
- outcome timing: explicitly prospective and one month ahead
- main contribution: operational forecasting under strict temporal validation
- dominant outputs: forecasting baselines, future-year evaluation, calibration, alert burden, false-negative control, and geographic robustness
- scientific claim: not “where cholera is active now,” but “whether next month will likely be unusually high-activity”

### Non-duplication rule

To remain distinct from the first paper, this study should:

- use a **different primary target**
- use **forecasting baselines** that were not central to the first paper
- make **temporal validation** the main evaluation, not a side analysis
- center the paper on **operational early-warning performance**
- avoid reusing the first paper’s main title, abstract logic, main tables, and primary research questions

If these conditions are not met, reviewers may see the study as salami slicing.

## Core Research Framing

### Background

Cholera remains a recurrent climate-sensitive public-health threat in Nigeria, but practical preparedness is often reactive. A more operationally useful question than concurrent activity recognition is whether a state is likely to experience **high reported cholera activity in the next month**, using information already available in the current month and recent history.

This study therefore focuses on **one-month-ahead forecasting** rather than concurrent classification. The objective is to test whether lagged epidemiological, climatic, seasonal, spatial, and structural-vulnerability indicators can provide useful advance warning under strict temporal validation.

### Aim

To develop and evaluate a machine-learning framework for forecasting **high reported cholera activity** across Nigerian states one month in advance.

## Locked Primary Outcome

### Primary target

`High reported cholera activity at month t+1`

For each state `s` and forecast month `t+1`:

- `1` = high reported cholera activity
- `0` = not high reported cholera activity

### Recommended operational definition

To keep the target epidemiologically meaningful and different from the first paper, define high activity using **next-month suspected cholera incidence per 100,000 population**, with a minimum absolute-count safeguard.

Recommended rule:

`high_activity_{s,t+1} = 1` if both conditions are true:

1. next-month incidence per 100,000 is greater than or equal to the **training-period 75th percentile for that calendar month across all states**
2. next-month suspected case count is at least `10`

Otherwise:

- `high_activity_{s,t+1} = 0`

### Why this definition is better

- It is **not** the same as any reported activity.
- It adjusts for broad seasonal differences by month.
- It avoids trivial positive labels caused by very low-population states with a few cases.
- It uses a threshold derived from the **training data only**, which reduces leakage.

### Sensitivity analysis for outcome definition

The paper should include at least two alternative target definitions:

- threshold based on the training-period 80th percentile by calendar month
- threshold based on incidence plus a higher minimum count such as `20` cases

The main definition must be fixed before the final model comparison and must not be chosen solely because it gives the best score.

## Secondary Outcomes

### Secondary outcome

`Next-month suspected cholera incidence per 100,000 population`

This should remain secondary and may be reported as exploratory if performance is weak.

### Exploratory outcome

`New high-activity onset`

Among states not currently in a high-activity state at month `t`, predict whether month `t+1` enters high activity.

This is distinct and useful, but should remain exploratory because of expected rarity.

## Study Period And Coverage

If this paper uses the current project data backbone, it must not imply continuous 2018 to 2025 monthly coverage.

Use wording like:

> The analysis covers Nigeria’s 36 states and the Federal Capital Territory using the non-contiguous state-month periods available after data harmonisation and quality screening.

If future data collection fills the gaps, update this. Otherwise do not write the period as if every month is observed.

## Research Questions

1. Can information available in month `t` forecast high reported cholera activity in month `t+1`?
2. Do combined epidemiological, climate, spatial, and structural-vulnerability features outperform simpler baselines and reduced feature sets?
3. How much does performance decline under strict future-period testing compared with weaker random validation?
4. How well calibrated are predicted probabilities of next-month high activity?
5. How stable is model performance across geopolitical zones and historically high-burden states?
6. Which indicators provide the most useful warning signal for next-month high activity?

## Specific Objectives

1. Build a harmonised state-month forecasting dataset with lagged epidemiological, climate, spatial, and structural-vulnerability predictors.
2. Construct a binary one-month-ahead target for **high reported cholera activity** using a fixed epidemiological thresholding rule.
3. Compare machine-learning models against operationally meaningful forecasting baselines.
4. Evaluate forecasting performance using strict temporal validation on unseen future periods.
5. Assess probability calibration, recall, precision, false-negative burden, and alert burden.
6. Test whether adding climate and structural-vulnerability predictors improves forecasting beyond epidemiological history alone.
7. Examine geographic robustness across zones and selected high-burden states.
8. Explore next-month incidence forecasting as a secondary analysis.

## Predictor Design

Only use information available at or before month `t`.

### Epidemiological predictors

- suspected cases at `t`, `t-1`, `t-2`, `t-3`
- incidence per 100,000 at recent lags
- rolling 3-month and 6-month case averages
- rolling 3-month and 6-month active-month counts
- recent case growth rate
- months since previous high-activity month
- state historical burden up to time `t`

### Climate predictors

- rainfall total at `t`, `t-1`, `t-2`, `t-3`
- rainfall anomaly
- cumulative recent rainfall
- mean temperature at `t` and recent lags
- humidity proxy
- flood or surface-water indicators at recent lags

### Seasonal predictors

- calendar month
- quarter
- wet/dry season
- cyclical month encoding

### Structural-vulnerability predictors

- improved water access
- improved sanitation access
- poverty proxy
- population size
- population density
- surface-water exposure

### Spatial predictors

- neighboring-state recent incidence
- neighboring-state current activity count
- bordering-state high-activity count
- geopolitical zone

## Validation Strategy

This is the main place where the paper must differ from the first one.

### Primary validation

Use **strict temporal validation**:

- train on earlier periods
- validate on later development periods
- test on completely unseen later periods

The final headline result must come from this temporal test, not from random splitting.

### Secondary robustness checks

- leave-one-zone-out evaluation
- performance by zone
- performance in high-burden versus low-burden states

### Random split analysis

You may include random split only as a diagnostic to demonstrate optimism bias. It should not be the main reported result.

## Baseline Models

These are essential for making the study distinct and credible.

1. majority-class baseline
2. persistence baseline
3. seasonal-history baseline
4. historical state-risk baseline
5. logistic regression baseline

The paper should explicitly report whether advanced models beat these baselines by meaningful margins.

## Candidate Models

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost

If ensembling is attempted, treat it as secondary. Do not let the paper depend on a complicated ensemble unless it clearly improves forecasting over the simpler models.

## Metrics

The first paper leaned too much on generic classification framing. This paper should emphasize forecasting-relevant evaluation.

### Primary metrics

- PR-AUC
- recall for high-activity months
- precision
- F1

### Secondary metrics

- ROC-AUC
- balanced accuracy
- Brier score
- calibration slope and intercept if feasible

### Operational metrics

- false negatives
- false-negative rate
- alert burden
- number and proportion of states flagged each month
- capture rate of truly high-activity months in the top-risk group

## Calibration And Thresholding

Calibration must be explicit in this paper.

Recommended approach:

- fit model probabilities on the development set
- calibrate using Platt scaling or isotonic regression on a separate calibration subset
- choose alert threshold using a pre-specified policy rule, not by directly maximizing test performance

Example threshold rule:

- choose the lowest calibration-set threshold that achieves recall of at least `0.75`
- then report the resulting precision and alert burden

This makes the public-health tradeoff explicit.

## Suggested Main Comparisons

The results section should be built around these comparisons:

1. epidemiology-only vs climate-only vs combined models
2. ML models vs persistence and seasonal-history baselines
3. temporal validation vs random split performance
4. calibrated vs uncalibrated probabilities
5. national performance vs zone-level performance

## Suggested Tables And Figures

### Core tables

- exact target definition and class balance
- train, validation, calibration, and test sample accounting
- baseline and ML model performance under temporal testing
- calibration summary
- subgroup performance by zone

### Core figures

- timeline diagram showing predictor month and forecast month
- class-balance chart for the high-activity target
- precision-recall curves
- calibration plot
- future-period risk map or ranked state forecast panel
- feature importance or SHAP summary for the final model

## Recommended Paper Claim

This paper should claim:

> one-month-ahead forecasting of high reported cholera activity is feasible with modest but operationally relevant discrimination, and performance should be judged against simple baselines, calibration quality, and alert burden rather than ROC-AUC alone.

It should **not** claim:

- operational deployment readiness by default
- outbreak prediction in the formal surveillance sense unless that definition is explicitly available
- strong generalisation everywhere if zone-level performance is uneven

## Short Distinction Paragraph For The Manuscript

Use this in the introduction or methods:

> This study is distinct from our earlier state-month cholera activity classification work. The earlier analysis focused primarily on identifying reported cholera activity within the observed period and describing its spatial and seasonal patterns. In contrast, the present study addresses a different and more operational forecasting task: predicting whether a state will experience **high reported cholera activity in the following month** using only information available up to the current month. The study also introduces forecasting baselines, strict temporal validation, calibration assessment, and alert-burden evaluation, which were not the central focus of the earlier paper.

## Bottom-Line Recommendation

This second paper is worth pursuing **if and only if** you keep the following locked:

- different target: `high reported cholera activity`, not any activity
- different validation priority: temporal forecasting, not concurrent classification
- different baselines: persistence and seasonal-history included
- different contribution: operational forecasting and calibration

Without those changes, it will look too close to the first paper.
