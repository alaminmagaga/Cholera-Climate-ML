# New Research Proposal

## Title

**One-Month-Ahead Forecasting of High Reported Cholera Activity Across Nigerian States Using Epidemiological, Climate, and Structural Vulnerability Data**

## Overview

This study proposes a distinct second cholera paper focused on **forecasting** rather than concurrent activity classification. The aim is to estimate whether a Nigerian state is likely to experience **high reported cholera activity in the following month** using information already available up to the current month. The study will combine lagged epidemiological indicators, climate variables, seasonal features, spatial context, and structural-vulnerability indicators within a temporally validated machine-learning framework.

Unlike the first cholera paper, which centered on classifying reported cholera activity and describing its spatial and seasonal patterns, this study is designed as a more operational forecasting analysis. Its contribution lies in one-month-ahead prediction, comparison against simple forecasting baselines, explicit calibration assessment, and evaluation of alert burden and false-negative risk under strict temporal validation.

## Background and Justification

Cholera remains a major climate-sensitive public-health threat in Nigeria. Its distribution is uneven across states and seasons, and transmission is shaped by the interaction of previous cholera activity, rainfall variability, flooding, temperature, water and sanitation conditions, poverty, population pressure, and broader structural vulnerability. Although surveillance systems can identify places where cholera activity is already occurring, that information often arrives too late to fully support anticipatory preparedness.

A more operationally useful question is whether information available in the current month can provide warning that a state is likely to experience **high reported cholera activity in the next month**. If such forecasting is feasible, it may support earlier targeting of surveillance teams, treatment supplies, WASH interventions, public communication, and local preparedness planning. This makes forecasting a substantively different and more policy-relevant research problem than concurrent activity classification.

This proposal is therefore intentionally framed as a second, methodologically distinct cholera study. It does not simply rename the previous outcome. Instead, it changes the target, the validation logic, the baseline comparisons, and the interpretation of the model outputs.

## Problem Statement

Cholera response in Nigeria is often reactive. Health authorities may intensify action after case counts have already risen, by which point pressure on treatment systems and exposed communities may already be substantial. Historical cholera and climate data may contain warning signals, but several challenges limit their practical use for forecasting:

- cholera activity is seasonal and geographically uneven
- surveillance quality varies across states and time periods
- high-activity months may be much less frequent than normal-activity months
- random train-test splitting may produce optimistic estimates by mixing related states, seasons, or outbreak episodes across training and test data
- models that identify current activity do not necessarily provide useful advance warning
- national-level performance may hide poor reliability in particular regions or vulnerable states
- predicted probabilities may be poorly calibrated even when ranking performance looks acceptable

There is therefore a need for a forecasting framework that predicts **future high reported cholera activity** under strict temporal validation, compares machine learning against meaningful baselines, and reports operational metrics beyond generic classification scores.

## Aim of the Study

The main aim of this study is to develop and evaluate a machine-learning framework for forecasting **high reported cholera activity** across Nigerian states one month in advance.

## Specific Objectives

The study will:

1. Develop a harmonized state-month forecasting dataset combining cholera surveillance, climatic, environmental, demographic, spatial, and socioeconomic indicators.
2. Construct a binary one-month-ahead target representing whether a state will experience **high reported cholera activity** in the following month.
3. Develop machine-learning models for one-month-ahead forecasting of high reported cholera activity.
4. Compare machine-learning models with simple forecasting baselines including majority, persistence, seasonal-history, and historical state-risk baselines.
5. Evaluate whether combined epidemiological, climate, spatial, and structural-vulnerability predictors improve performance relative to reduced feature sets.
6. Assess temporal generalization by training on earlier periods and testing on later unseen periods.
7. Assess geographic robustness across geopolitical zones and selected high-burden states.
8. Evaluate calibration, recall, precision, false-negative burden, and alert burden.
9. Explore next-month incidence per 100,000 population as a secondary outcome.
10. Identify the most influential forecasting indicators and translate model outputs into practical public-health risk information.

## Research Questions

The study will answer the following questions:

1. Can information available in month `t` forecast high reported cholera activity in month `t+1`?
2. Which epidemiological, climatic, spatial, environmental, and structural-vulnerability indicators contribute most strongly to one-month-ahead forecasts?
3. Do combined models outperform climate-only, epidemiology-only, and simple baseline forecasting approaches?
4. How much does performance decline under strict future-period evaluation compared with weaker random holdout validation?
5. How well calibrated are the predicted probabilities of next-month high activity?
6. Do forecasting models generalize consistently across geopolitical zones and historically high-burden states?
7. How accurately can next-month suspected cholera incidence per 100,000 population be estimated as a secondary task?

## Research Hypotheses

The study will test the following hypotheses:

1. Models combining lagged epidemiological indicators, climate variables, spatial context, and structural-vulnerability characteristics will outperform reduced models and simple baselines.
2. Forecasting performance under strict temporal validation will be lower than performance under random train-test splitting.
3. Recent cholera incidence, recent activity persistence, seasonality, and rainfall-related variables will be among the most influential predictors.
4. Calibration and operational performance will vary across geopolitical zones and burden profiles.
5. One-month-ahead classification of high activity will be more stable than direct incidence forecasting.

## Distinction From the First Cholera Paper

This paper is intentionally distinct from the first cholera manuscript.

### First cholera paper

- focused on classifying reported cholera activity at the state-month level
- emphasized descriptive epidemiology, broad predictive classification, and feature-importance interpretation
- centered on burden patterns, activity classification, and prototype alert translation

### Proposed second paper

- focuses on **forecasting high reported cholera activity at month `t+1`**
- uses only information available up to month `t`
- compares machine learning against forecasting baselines
- makes strict temporal validation the primary evaluation design
- emphasizes calibration, alert burden, false negatives, and operational forecasting value

The second paper should explicitly cite the first paper and state that it extends the problem from concurrent activity recognition to prospective, one-month-ahead forecasting of unusually high activity.

## Study Design

The study will use a retrospective longitudinal panel design. The primary unit of analysis will be the **state-month**, where each row represents one Nigerian state or the Federal Capital Territory in one predictor month `t`, linked to an outcome in month `t+1`.

For example:

| State | Predictor month | Forecast month |
| --- | --- | --- |
| Kaduna | January 2022 | February 2022 |
| Kano | July 2023 | August 2023 |
| Borno | May 2024 | June 2024 |

The predictor record for month `t` will contain only information available during or before month `t`. The target will describe whether high reported cholera activity occurs in month `t+1`.

## Study Period and Geographic Coverage

The analysis will cover Nigeria’s 36 states and the Federal Capital Territory, subject to data availability and quality screening. If the current project backbone is used, the proposal must not imply continuous month-by-month surveillance coverage across the full 2018 to 2025 window. Instead, the study period should be described as the set of **non-contiguous state-month periods retained after data harmonization and quality review**.

If future data assembly resolves these gaps, the final manuscript can update the wording accordingly. Until then, continuous date-range language should be avoided.

## Data Sources

The study will integrate several categories of data.

### Cholera surveillance data

Potential variables include:

- suspected cholera cases
- confirmed cholera cases where available
- cholera-related deaths
- case-fatality ratio
- weekly or monthly case counts
- reporting period
- historical cholera activity indicators

Weekly records will be aggregated to the state-month level where necessary.

### Climate and environmental data

Potential indicators include:

- monthly rainfall
- rainfall anomalies
- cumulative recent rainfall
- number of unusually wet days where derivable
- temperature
- temperature anomalies
- humidity proxies where available
- flood exposure
- surface-water or hydrological indicators
- vegetation or related environmental conditions

Climate indicators may be obtained from products such as CHIRPS and ERA5.

### Demographic and socioeconomic data

Potential indicators include:

- state population
- population density
- poverty proxies
- improved water access
- sanitation access
- rural population share
- displacement or humanitarian-context variables where reliable

Static or slowly changing variables will be clearly documented.

### Spatial indicators

Potential spatial features include:

- neighboring-state current activity
- neighboring-state recent incidence
- number of bordering states with high activity
- geopolitical zone
- historical state burden up to time `t`

## Target Variable

### Primary target

The primary target will be:

**Binary one-month-ahead high reported cholera activity at state level**

For state `s` and month `t+1`:

- `1` = high reported cholera activity
- `0` = not high reported cholera activity

### Recommended high-activity definition

To keep the target different from the first paper and epidemiologically meaningful, high activity will be defined using **next-month suspected incidence per 100,000 population** with a minimum absolute-count safeguard.

Recommended rule:

`high_activity_(s,t+1) = 1` if:

1. next-month incidence per 100,000 is greater than or equal to the **training-period 75th percentile for that calendar month across all states**
2. next-month suspected case count is at least `10`

Otherwise:

- `high_activity_(s,t+1) = 0`

This definition should be fixed before the final model comparison and should not be chosen merely because it produces the highest score.

### Sensitivity analysis

Alternative definitions should be tested, for example:

- training-period 80th percentile by calendar month
- incidence threshold plus minimum case count of `20`

### Secondary target

The secondary outcome will be:

**Next-month suspected cholera incidence per 100,000 population**

This should remain secondary and may be reported as exploratory if predictive performance is unstable.

### Exploratory target

An exploratory extension may predict:

**New high-activity onset among currently inactive states**

This is useful but expected to be rarer and more difficult to predict.

## Predictor Engineering

The forecasting dataset will include only information available at or before month `t`.

### Epidemiological lag variables

- suspected cases at `t`, `t-1`, `t-2`, `t-3`
- recent incidence per 100,000
- rolling 3-month and 6-month case averages
- rolling 3-month and 6-month active-month counts
- recent percentage change in incidence
- months since previous high-activity month
- historical state burden up to time `t`

### Climate lag variables

- rainfall at `t`, `t-1`, `t-2`, `t-3`
- rainfall anomaly
- cumulative recent rainfall
- temperature at current and recent lags
- humidity proxy
- recent flood or surface-water exposure

### Seasonal variables

- calendar month
- quarter
- wet or dry season
- cyclical month encoding

### Structural-vulnerability variables

- improved water access
- improved sanitation access
- poverty proxy
- population size
- population density
- surface-water exposure

### Spatial variables

- neighboring-state recent incidence
- neighboring-state activity count
- bordering-state high-activity count
- geopolitical zone

## Data Preparation

Data preparation will include:

- harmonizing state names and geographic identifiers
- converting weekly surveillance records to monthly records
- calculating population-adjusted incidence
- detecting duplicate records
- assessing missingness
- handling missing climate and contextual variables
- creating lagged and rolling features
- shifting the target one month forward
- verifying that no future information enters the predictors
- ensuring that preprocessing steps are fitted on training data only

A formal data-leakage audit should be completed before modeling.

## Model Development

### Forecasting baselines

The following baselines will be included:

1. majority-class baseline
2. persistence baseline
3. seasonal-history baseline
4. historical state-risk baseline
5. logistic regression baseline

These are essential because the new paper must show value relative to simple forecasting rules, not only relative to other machine-learning models.

### Candidate machine-learning models

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost

If ensembling is attempted, it should remain secondary and should not become the only basis for the paper’s contribution.

## Validation Framework

The primary evaluation design will be **strict temporal validation**.

### Primary validation

- train on earlier periods
- validate on later development periods
- calibrate on a separate calibration subset if used
- test on completely unseen later periods

The main headline result must come from this future-period test, not from a random holdout.

### Secondary robustness checks

- leave-one-zone-out evaluation
- performance by geopolitical zone
- performance in high-burden versus low-burden states

### Random split analysis

Random splitting may be included only as a diagnostic to demonstrate optimism bias. It should not be presented as the primary estimate of forecasting performance.

## Model Evaluation

### Primary metrics

- PR-AUC
- recall
- precision
- F1 score

### Secondary metrics

- ROC-AUC
- balanced accuracy
- Brier score
- calibration slope and intercept where feasible

### Operational metrics

- false negatives
- false-negative rate
- alert burden
- number and proportion of states flagged each month
- capture rate of true high-activity months within the highest-risk group

## Calibration and Thresholding

Calibration will be explicit in this paper.

Recommended approach:

- fit model probabilities on the development set
- calibrate using Platt scaling or isotonic regression on a separate calibration subset
- choose alert thresholds using a pre-specified policy rule rather than maximizing test performance

Recommended policy rule:

- choose the lowest calibration-set threshold that achieves recall of at least `0.75`
- then report the corresponding precision and alert burden

This makes the public-health tradeoff clear and distinguishes the study from generic classification exercises.

## Expected Outputs

The study is expected to produce:

- a harmonized state-month forecasting dataset
- a documented high-activity target definition and sensitivity analysis
- baseline and machine-learning forecasting comparison tables
- temporal-test performance outputs
- calibration plots and alert-burden summaries
- zone-level robustness results
- a final forecasting manuscript distinct from the first cholera paper

## Significance of the Study

This study is important because it addresses a more operational question than the first cholera paper. Instead of asking where reported cholera activity is already present, it asks whether next month is likely to bring **unusually high reported activity**. That distinction is important for preparedness planning, resource targeting, and public-health decision support.

The study also contributes methodologically by emphasizing temporal validation, forecasting baselines, calibration, and alert burden. These elements raise the technical standard and make the resulting paper more defensible as a separate publication.

## Feasibility

The study is feasible if it reuses the cleaned surveillance, climate, and contextual data infrastructure already assembled in the project. The main additional work lies in:

- constructing the new high-activity target
- implementing the forecasting baselines
- restructuring validation around strict temporal testing
- adding calibration and operational evaluation outputs

The secondary incidence-forecasting task should remain exploratory unless its performance proves stable.

## Risks and Mitigation

Potential risks include:

- unstable class balance under the high-activity definition
- sensitivity of results to the threshold rule
- sparse and non-contiguous surveillance periods
- weak geographic robustness in some zones
- unstable incidence forecasting because of zero inflation and bursty case counts

Mitigation strategies include:

- fixing the main target definition before the final comparison
- reporting sensitivity analyses for alternative thresholds
- making temporal validation the primary design
- keeping incidence forecasting secondary
- reporting baselines and calibration rather than relying on one metric

## Conclusion

In summary, this proposal outlines a second, clearly distinct cholera study focused on **one-month-ahead forecasting of high reported cholera activity** across Nigerian states. The study differs from the first paper in its target variable, forecasting orientation, validation strategy, baseline comparisons, and operational emphasis. If implemented carefully, it can produce a defensible and policy-relevant second manuscript rather than a renamed extension of the first one.
