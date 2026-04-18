import pandas as pd
import numpy as np
from joblib import load
from pathlib import Path
import json

# Paths - Update these if your folders differ
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / 'Models' / 'extra_depth8_leaf2_primary_2018_2025_accuracy_optimized.joblib'
DATA_PATH = PROJECT_ROOT / 'data' / 'processed_data' / 'final' / 'cholera_modeling_dataset_primary_2018_2025_temporal_features.csv'
OUTPUT_REPORT = PROJECT_ROOT / 'modeling' / 'january_2026_risk_report.csv'

def generate_forecast():
    # Load the Champion Bundle
    print(f"Loading champion model from {MODEL_PATH}...")
    bundle = load(MODEL_PATH)
    pipeline = bundle['pipeline']
    calibrator = bundle['calibrator']
    method = bundle['calibration_method']
    threshold = bundle['threshold']
    features = bundle['feature_columns']

    # Load the Dataset
    df = pd.read_csv(DATA_PATH)
    
    #Identify the "Latest" State for every region
    # To forecast Jan 2026, we need the data from Dec 2025 (the last known state)
    df = df.sort_values(['state', 'year', 'month'])
    latest_data = df.groupby('state').tail(1).copy()
    
    print(f"Generating forecasts for {len(latest_data)} states based on latest available data...")

    # 4. Generate Raw Probabilities
    raw_probs = pipeline.predict_proba(latest_data[features])[:, 1]
    
    # 5. Apply Calibration (Ensuring the % is realistic)
    if method == 'isotonic':
        # Isotonic calibrators often require a Series or 2D array depending on version
        calibrated_probs = calibrator.predict(raw_probs)
    else:
        calibrated_probs = raw_probs

    # 6. Build the Report
    report = latest_data[['state', 'year', 'month']].copy()
    report['forecast_month'] = "January 2026"
    report['outbreak_probability'] = calibrated_probs
    report['risk_level'] = report['outbreak_probability'].apply(
        lambda x: 'CRITICAL' if x >= threshold else ('ELEVATED' if x >= threshold/2 else 'LOW')
    )
    
    # Sort by risk
    report = report.sort_values('outbreak_probability', ascending=False)

    # Save and Print Summary
    report.to_csv(OUTPUT_REPORT, index=False)
    
    critical_count = len(report[report['risk_level'] == 'CRITICAL'])
    print(f"\n--- FORECAST COMPLETE ---")
    print(f"Report saved to: {OUTPUT_REPORT}")
    print(f"States in CRITICAL risk: {critical_count}")
    print("\nTop 5 High-Risk States for January 2026:")
    print(report[['state', 'outbreak_probability', 'risk_level']].head(5))

if __name__ == "__main__":
    generate_forecast()