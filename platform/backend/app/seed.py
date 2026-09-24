from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import ROOT
from .models import Alert, AuditEvent, Forecast, ModelRun, PreparednessAction, Report, State


PREDICTIONS = ROOT / "modeling/primary_2018_2025_ensemble/cat_depth8_lr0_03_test_predictions.csv"
FEATURES = ROOT / "data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_temporal_features.csv"
MODEL = ROOT / "Models/cat_depth8_lr0_03_primary_2018_2025_ensemble.joblib"
SOURCE_PERIOD = "2025-02"
TARGET_MONTH = "2025-03"
RUN_ID = "catboost-2025-03-retrospective-v1"


ZONES = {
    "North West": {"Sokoto", "Kebbi", "Zamfara", "Katsina", "Kano", "Kaduna", "Jigawa"},
    "North East": {"Borno", "Yobe", "Bauchi", "Gombe", "Adamawa", "Taraba"},
    "North Central": {"Niger", "Kwara", "Kogi", "Benue", "Plateau", "Nasarawa", "Abuja Federal Capital Territory"},
    "South West": {"Lagos", "Ogun", "Oyo", "Osun", "Ondo", "Ekiti"},
    "South East": {"Enugu", "Anambra", "Imo", "Abia", "Ebonyi"},
    "South South": {"Edo", "Delta", "Bayelsa", "Rivers", "Akwa Ibom", "Cross River"},
}

CENTROIDS = {
    "Abuja Federal Capital Territory": (9.0765, 7.3986), "Borno": (11.83, 13.15), "Kano": (12.00, 8.59),
    "Lagos": (6.52, 3.38), "Rivers": (4.86, 6.92), "Sokoto": (13.06, 5.24), "Bayelsa": (4.92, 6.26),
}


def code_for(name: str) -> str:
    if name == "Abuja Federal Capital Territory":
        return "FCT"
    return "".join(part[:3] for part in name.upper().split())[:12]


def zone_for(name: str) -> str:
    return next((zone for zone, members in ZONES.items() if name in members), "Unknown")


def risk_level(probability: float) -> str:
    if probability >= 0.70:
        return "critical"
    if probability >= 0.50:
        return "elevated"
    if probability >= 0.25:
        return "watch"
    return "low"


def priority_for(level: str) -> str:
    return {"critical": "High", "elevated": "High", "watch": "Medium", "low": "Low"}[level]


def intervention_for(alert_type: str) -> tuple[str, str]:
    if alert_type == "Persistence Warning":
        return "Maintain treatment readiness and intensify case finding", "State Epidemiology Team"
    return "Verify surveillance signals and activate preparedness review", "State Surveillance Unit"


def seed_database(db: Session) -> None:
    if db.scalar(select(ModelRun).where(ModelRun.id == RUN_ID)):
        return

    pred = pd.read_csv(PREDICTIONS)
    pred = pred[pred["period_label"] == SOURCE_PERIOD].copy()
    features = pd.read_csv(FEATURES)
    features["period_label"] = features["year"].astype(str) + "-" + features["month"].astype(str).str.zfill(2)
    features = features[features["period_label"] == SOURCE_PERIOD].copy()
    merged = pred.merge(features, on=["state", "year", "month", "period_label"], how="left", suffixes=("", "_feature"))
    if len(merged) != 37:
        raise RuntimeError(f"Expected 37 forecast rows for {SOURCE_PERIOD}, found {len(merged)}")

    checksum = hashlib.sha256(MODEL.read_bytes()).hexdigest()[:12]
    run = ModelRun(
        id=RUN_ID,
        model_name="CatBoost",
        model_version=f"cat_depth8_lr0_03:{checksum}",
        preprocessing_version="primary-temporal-features-v1",
        threshold_policy_version="research-risk-bands-v1",
        issue_date=datetime(2025, 2, 28, 18, 0),
        data_cutoff=datetime(2025, 2, 28, 23, 59),
        target_month=TARGET_MONTH,
        forecast_horizon=1,
        research_mode=True,
        notes="Retrospective demonstration generated from stored out-of-sample predictions. Not a current public alert.",
    )
    db.add(run)

    for _, row in merged.iterrows():
        name = str(row["state"])
        code = code_for(name)
        lat, lon = CENTROIDS.get(name, (None, None))
        state = State(code=code, name=name, zone=zone_for(name), latitude=lat, longitude=lon)
        db.merge(state)
        probability = float(row["predicted_probability"])
        level = risk_level(probability)
        current_active = bool(int(row.get("outbreak_binary", 0)))
        alert_type = "Persistence Warning" if current_active else "Emergence Warning"
        forecast_id = f"FC-{TARGET_MONTH}-{code}"
        forecast = Forecast(
            id=forecast_id, model_run_id=RUN_ID, state_code=code, probability=probability,
            risk_level=level, alert_type=alert_type, current_activity=current_active,
            observed_outcome=bool(int(row["outbreak_binary_t_plus_1"])) if pd.notna(row["outbreak_binary_t_plus_1"]) else None,
            rainfall_anomaly=float(row["rainfall_anomaly"]) if pd.notna(row.get("rainfall_anomaly")) else None,
            temp_mean=float(row["temp_mean"]) if pd.notna(row.get("temp_mean")) else None,
            humidity_proxy=float(row["humidity_proxy"]) if pd.notna(row.get("humidity_proxy")) else None,
            improved_water_access=float(row["improved_water_access"]) if pd.notna(row.get("improved_water_access")) else None,
            improved_sanitation_access=float(row["improved_sanitation_access"]) if pd.notna(row.get("improved_sanitation_access")) else None,
            population_density=float(row["population_density"]) if pd.notna(row.get("population_density")) else None,
            poverty_rate=float(row["poverty_rate_model"]) if pd.notna(row.get("poverty_rate_model")) else None,
            data_quality_status="validated-retrospective",
        )
        db.add(forecast)
        if level in {"critical", "elevated", "watch"}:
            alert_id = f"ALT-{TARGET_MONTH}-{code}"
            alert = Alert(
                id=alert_id, forecast_id=forecast_id, priority=priority_for(level), status="New",
                reviewer="Unassigned", review_deadline=run.issue_date + timedelta(days=3),
                justification=f"{alert_type} generated from a {probability:.1%} retrospective probability.",
                created_at=run.issue_date,
            )
            db.add(alert)
            intervention, stakeholder = intervention_for(alert_type)
            db.add(PreparednessAction(
                id=f"ACT-{TARGET_MONTH}-{code}", alert_id=alert_id, intervention=intervention,
                responsible_stakeholder=stakeholder, priority=priority_for(level),
                status="Awaiting Approval", due_date=run.issue_date + timedelta(days=5),
                notes="Recommendation requires authorized public-health review before action.",
            ))

    db.add(Report(
        id="RPT-2025-03-NATIONAL", template="National monthly forecast bulletin", scope="National",
        target_month=TARGET_MONTH, model_run_id=RUN_ID, status="Draft", created_by="Platform Seed",
        created_at=run.issue_date, updated_at=run.issue_date,
    ))
    db.add(AuditEvent(entity_type="model_run", entity_id=RUN_ID, actor="System", action="seeded", detail=run.notes))
    db.commit()
