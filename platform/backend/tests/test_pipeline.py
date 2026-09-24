from pathlib import Path

import pandas as pd

from app.config import ROOT
from app.pipeline import predict, validate_input


FEATURES = ROOT / "data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_temporal_features.csv"
MODEL = ROOT / "Models/cat_depth8_lr0_03_primary_2018_2025_ensemble.joblib"
STORED = ROOT / "modeling/primary_2018_2025_ensemble/cat_depth8_lr0_03_test_predictions.csv"


def test_pipeline_reproduces_versioned_predictions():
    frame, manifest = validate_input(FEATURES, "2025-02")
    scored, model_info = predict(frame, MODEL)
    expected = pd.read_csv(STORED)
    expected = expected.loc[expected["period_label"] == "2025-02", ["state", "predicted_probability"]]
    comparison = scored[["state", "predicted_probability"]].merge(expected, on="state", suffixes=("_new", "_stored"))

    assert manifest["valid"] is True
    assert manifest["state_count"] == 37
    assert len(model_info["sha256"]) == 64
    assert len(comparison) == 37
    assert (comparison["predicted_probability_new"] - comparison["predicted_probability_stored"]).abs().max() < 1e-12
