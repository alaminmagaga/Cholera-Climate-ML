# Nigeria Cholera Outbreak Prediction

A machine learning project to predict cholera outbreaks at the **state-month level** across Nigeria, integrating climate, WASH, demographic, and surface water data into a binary classification pipeline.

---

## Overview

Cholera outbreaks in Nigeria follow complex, multi-factorial patterns influenced by rainfall, temperature, water and sanitation access, population density, and poverty. This project builds a predictive model that answers:

> **Will a cholera outbreak occur in a given Nigerian state during a given month?**

The target variable is `outbreak_binary` (1 = outbreak, 0 = no outbreak), derived from NCDC cholera case reports.

---

## Project Structure

```
Cholera Climate ML/
├── data/
│   ├── Raw data/                  # Downloaded source files and manually extracted tables
│   └── processed_data/            # Cleaned intermediate tables and final modeling dataset
├── docs/
│   ├── implementation_plan.md     # 11-step workflow
│   ├── master_tracking_sheet.csv  # Dataset inventory and acquisition status
│   ├── qa_checklist.md            # Data quality requirements
│   ├── notes/                     # Implementation notes
│   └── templates/                 # CSV schemas for expected data structures
├── exploration/                   # Exploratory data analysis
├── preprocessing/                 # Data cleaning and standardization scripts
├── feature_engineering/           # Feature creation and transformation
├── modeling/                      # Model training and evaluation
├── pipeline/                      # End-to-end workflow orchestration
├── visualizations/                # Output charts and maps
└── Models/                        # Saved trained models
```

---

## Data Sources

| Dataset | Source | Role |
|---|---|---|
| NCDC cholera reports | Nigeria Centre for Disease Control | Target variable (cases, deaths, outbreaks) |
| Nigeria state boundaries | Public boundary shapefile | Geographic unit of analysis |
| CHIRPS monthly rainfall | CHIRPS v2.0 | Climate feature: precipitation metrics |
| ERA5 climate reanalysis | Copernicus / ECMWF | Climate features: temperature, humidity |
| JMP WASH indicators | WHO/UNICEF Joint Monitoring Programme | WASH features: water and sanitation access |
| WorldPop population | WorldPop Nigeria 100m grid | Population total and density |
| Nigeria poverty layer | Subnational poverty estimates | Vulnerability indicator |
| JRC Global Surface Water | EC Joint Research Centre | Water environment: occurrence and extent |

---

## Feature Set

| Category | Features |
|---|---|
| **Target** | `outbreak_binary` |
| **Climate** | `rainfall_total`, `rainfall_anomaly`, `rainfall_lag1`, `temp_mean`, `temp_max`, `humidity_proxy` |
| **WASH** | `improved_water_access`, `improved_sanitation_access` |
| **Demography** | `population_total`, `population_density`, `poverty_rate` |
| **Water environment** | `surface_water_occurrence_mean`, `seasonal_water_fraction`, `maximum_water_extent_fraction` |

---

## Modeling Approach

**Task:** Binary classification (outbreak vs. no outbreak) at state-month granularity

**Models:**
- Logistic Regression — interpretable baseline
- Random Forest — ensemble model for improved predictive power

**Evaluation:**
- Time-aware train/test split (chronological ordering preserved)
- Primary metric: **Recall** (minimize missed outbreaks)
- Secondary metrics: Precision, F1, ROC-AUC

**Outputs:**
- Trained model file
- Feature importance chart
- State-level risk map
- Summary report

---

## Implementation Workflow

The project follows an 11-step pipeline documented in [docs/implementation_plan.md](docs/implementation_plan.md):

1. Compile NCDC cholera outcomes into a state-month table
2. Standardize Nigeria state boundaries (36 states + FCT)
3. Aggregate CHIRPS rainfall features by state-month (zonal statistics)
4. Aggregate ERA5 temperature and humidity features by state-month
5. Prepare static vulnerability indicators (JMP, WorldPop, poverty)
6. Summarize JRC Global Surface Water layers by state
7. Merge all predictor tables into the final modeling dataset
8. Run QA checks (duplicates, missingness, invalid values, CRS consistency)
9. Train Logistic Regression and Random Forest classifiers
10. Evaluate with time-aware split; prioritize recall
11. Export final dataset, trained model, importance chart, risk map, and report

---

## Data Quality

All data passes through a QA checklist ([docs/qa_checklist.md](docs/qa_checklist.md)) that validates:

- No duplicate state-year-month rows
- No missing values in required columns
- All month values in range 1–12
- Consistent state names across sources
- No suspicious zero values for climate or population fields
- CRS consistency before zonal aggregation
- At least 10% manual review of compiled NCDC rows

---

## Requirements

- Python 3.9+
- `geopandas`, `rasterio`, `rasterstats` — geospatial processing
- `pandas`, `numpy` — data manipulation
- `scikit-learn` — machine learning
- `matplotlib`, `seaborn` — visualization

---

## Status

> **Current phase: Planning / Template stage**
> Directory structure and documentation are established. Data acquisition and implementation are in progress — see [docs/master_tracking_sheet.csv](docs/master_tracking_sheet.csv) for dataset status.
