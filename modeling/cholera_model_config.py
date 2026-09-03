"""Shared feature definitions and ablation feature sets for cholera modeling."""

from __future__ import annotations

TARGET_COLUMN = 'outbreak_binary_t_plus_1'
COUNT_TARGET_COLUMN = 'cholera_cases_t_plus_1'
RANDOM_STATE = 42

BASE_CLIMATE_FEATURES = [
    'rainfall_total',
    'rainfall_anomaly',
    'rainfall_lag1',
    'temp_mean',
    'temp_max',
    'humidity_proxy',
]

EXTENDED_CLIMATE_FEATURES = [
    'rainfall_lag2',
    'rainfall_lag3',
    'rainfall_lag6',
    'temp_lag1',
    'temp_lag2',
    'temp_lag3',
    'humidity_lag1',
    'humidity_lag2',
    'humidity_lag3',
    'rainfall_cumsum_3m',
    'rainfall_cumsum_6m',
    'rainfall_zscore',
    'rainfall_spi_proxy',
    'monsoon_season_flag',
]

STRUCTURAL_FEATURES = [
    'improved_water_access',
    'improved_sanitation_access',
    'population_total',
    'population_density',
    'poverty_rate_model',
    'poverty_rate_missing_flag',
    'surface_water_occurrence_mean',
    'seasonal_water_fraction',
    'maximum_water_extent_fraction',
    'poor_wash_index',
]

SEASONAL_FEATURES = ['month_sin', 'month_cos']

HISTORY_FEATURES = [
    'current_cases_log1p',
    'current_outbreak_flag',
    'lag1_outbreak',
    'lag2_outbreak',
    'lag3_outbreak',
    'lag1_cases_log1p',
    'lag2_cases_log1p',
    'lag3_cases_log1p',
    'rolling_3m_cases_log1p',
    'rolling_6m_cases_log1p',
    'rolling_3m_outbreak_sum',
    'rolling_6m_outbreak_sum',
    'state_prior_outbreak_rate',
    'state_prior_cases_log1p',
    'lag1_cases_per_100k_log1p',
    'lag1_consecutive_outbreak_months',
]

INTERACTION_FEATURES = [
    'rainfall_x_poverty',
    'humidity_x_surface_water',
    'temp_x_rainfall',
]

SPATIAL_FEATURES = [
    'neighbor_lag1_outbreak_count',
    'neighbor_lag1_cases_log1p',
    'region_lag1_outbreak_rate',
    'national_lag1_outbreak_count',
]

SELECTIVE_CLIMATE_FEATURES = [
    'rainfall_spi_proxy',
    'rainfall_zscore',
    'monsoon_season_flag',
    'rainfall_cumsum_3m',
    'humidity_proxy',
    'temp_mean',
]

EPIDEMIOLOGICAL_FEATURES = [
    'months_since_last_outbreak',
    'months_since_last_outbreak_log1p',
    'cases_vs_state_baseline_ratio',
    'state_case_rank_in_month',
    'region_cases_share',
    'weeks_since_last_outbreak_proxy',
]

CATEGORICAL_FEATURES = ['region']

NUMERIC_FEATURES = (
    BASE_CLIMATE_FEATURES
    + EXTENDED_CLIMATE_FEATURES
    + STRUCTURAL_FEATURES
    + SEASONAL_FEATURES
    + HISTORY_FEATURES
    + EPIDEMIOLOGICAL_FEATURES
    + INTERACTION_FEATURES
    + SPATIAL_FEATURES
)

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ABLATION_FEATURE_SETS = {
    'full': FEATURE_COLUMNS,
    'history_only': HISTORY_FEATURES + EPIDEMIOLOGICAL_FEATURES + SEASONAL_FEATURES + CATEGORICAL_FEATURES,
    'history_spatial': HISTORY_FEATURES + EPIDEMIOLOGICAL_FEATURES + SPATIAL_FEATURES + SEASONAL_FEATURES + CATEGORICAL_FEATURES,
    'history_spatial_climate': (
        HISTORY_FEATURES + EPIDEMIOLOGICAL_FEATURES + SPATIAL_FEATURES
        + SELECTIVE_CLIMATE_FEATURES + SEASONAL_FEATURES + CATEGORICAL_FEATURES
    ),
    'climate_only': (
        BASE_CLIMATE_FEATURES
        + EXTENDED_CLIMATE_FEATURES
        + STRUCTURAL_FEATURES
        + SEASONAL_FEATURES
        + INTERACTION_FEATURES
        + SPATIAL_FEATURES
        + CATEGORICAL_FEATURES
    ),
    'climate_structural': (
        BASE_CLIMATE_FEATURES
        + EXTENDED_CLIMATE_FEATURES
        + STRUCTURAL_FEATURES
        + SEASONAL_FEATURES
        + INTERACTION_FEATURES
        + CATEGORICAL_FEATURES
    ),
}
