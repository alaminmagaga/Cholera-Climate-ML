from __future__ import annotations

import argparse
import hashlib
import json
import calendar
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sqlalchemy import select

from .config import ROOT
from .database import Base, SessionLocal, engine
from .models import Alert, AuditEvent, Forecast, ModelRun, PreparednessAction, Report, State
from .seed import CENTROIDS, code_for, intervention_for, priority_for, risk_level, zone_for


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Compatibility class required by the versioned sklearn pipeline artifact."""

    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        array = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(array, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(array, self.upper_quantile, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_bounds_, self.upper_bounds_)


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    population = result["population_total"].replace(0, np.nan)
    result["current_cases_per_100k"] = ((result["cholera_cases"] / population) * 100000).fillna(0)
    result["current_cases_per_100k_log1p"] = np.log1p(result["current_cases_per_100k"])
    result["temp_range"] = result["temp_max"] - result["temp_mean"]
    result["rainfall_anomaly_abs"] = result["rainfall_anomaly"].abs()
    result["wash_poverty_interaction"] = result["poor_wash_index"] * result["poverty_rate_model"]
    result["rainfall_surface_interaction"] = result["rainfall_total"] * result["surface_water_occurrence_mean"]
    result["heat_humidity_interaction"] = result["temp_mean"] * result["humidity_proxy"]
    result["recent_outbreak_pressure"] = result[["current_outbreak_flag", "lag1_outbreak", "lag2_outbreak", "lag3_outbreak"]].sum(axis=1)
    result["recent_case_pressure"] = result["rolling_3m_cases_log1p"] + result["rolling_6m_cases_log1p"]
    result["lag_case_momentum"] = result["lag1_cases_log1p"] - result["lag3_cases_log1p"]
    result["seasonal_surface_interaction"] = result["seasonal_water_fraction"] * result["humidity_proxy"]
    return result


def validate_input(path: Path, source_period: str) -> tuple[pd.DataFrame, dict]:
    if not path.is_file():
        raise ValueError(f"Input dataset does not exist: {path}")
    frame = pd.read_csv(path)
    if "period_label" not in frame:
        if not {"year", "month"}.issubset(frame.columns):
            raise ValueError("Dataset requires period_label or year/month columns")
        frame["period_label"] = frame["year"].astype(str) + "-" + frame["month"].astype(str).str.zfill(2)
    frame = frame.loc[frame["period_label"] == source_period].copy()
    problems = []
    if len(frame) != 37:
        problems.append(f"expected 37 rows, found {len(frame)}")
    if "state" not in frame:
        problems.append("missing state column")
    elif frame["state"].nunique() != 37:
        problems.append(f"expected 37 unique states, found {frame['state'].nunique()}")
    duplicates = frame["state"].duplicated().sum() if "state" in frame else 0
    if duplicates:
        problems.append(f"found {duplicates} duplicate state rows")
    manifest = {
        "input": str(path.resolve()), "sha256": checksum(path), "source_period": source_period,
        "row_count": len(frame), "state_count": int(frame["state"].nunique()) if "state" in frame else 0,
        "validated_at": datetime.now(timezone.utc).isoformat(), "valid": not problems, "problems": problems,
    }
    if problems:
        raise ValueError("; ".join(problems))
    return frame.sort_values("state").reset_index(drop=True), manifest


def predict(frame: pd.DataFrame, model_path: Path) -> tuple[pd.DataFrame, dict]:
    if not model_path.is_file():
        raise ValueError(f"Model artifact does not exist: {model_path}")
    sys.modules["__main__"].QuantileClipper = QuantileClipper
    model = joblib.load(model_path)
    engineered = engineer_features(frame)
    required = list(model.feature_names_in_)
    missing = [column for column in required if column not in engineered]
    if missing:
        raise ValueError(f"Missing {len(missing)} model features: {', '.join(missing[:10])}")
    probabilities = model.predict_proba(engineered[required])[:, 1]
    output = engineered.copy()
    output["predicted_probability"] = probabilities
    model_info = {"path": str(model_path.resolve()), "sha256": checksum(model_path), "required_features": required}
    return output, model_info


def publish(frame: pd.DataFrame, manifest: dict, model_info: dict, run_id: str, source_period: str, target_month: str) -> None:
    Base.metadata.create_all(engine)
    issue_date = datetime.now().replace(microsecond=0)
    with SessionLocal.begin() as db:
        if db.scalar(select(ModelRun).where(ModelRun.id == run_id)):
            raise ValueError(f"Model run already exists: {run_id}")
        cutoff_day = calendar.monthrange(int(source_period[:4]), int(source_period[5:7]))[1]
        run = ModelRun(
            id=run_id, model_name="CatBoost", model_version=f"cat_depth8_lr0_03:{model_info['sha256'][:12]}",
            preprocessing_version="primary-temporal-features-v1", threshold_policy_version="research-risk-bands-v1",
            issue_date=issue_date, data_cutoff=datetime.fromisoformat(f"{source_period}-{cutoff_day:02d}T23:59:59"),
            target_month=target_month, forecast_horizon=1, status="published", research_mode=True,
            notes="Prospective research forecast. Requires analyst review and shadow validation; not a public alert.",
        )
        db.add(run)
        for _, row in frame.iterrows():
            name = str(row["state"]); code = code_for(name); probability = float(row["predicted_probability"]); level = risk_level(probability)
            lat, lon = CENTROIDS.get(name, (None, None))
            db.merge(State(code=code, name=name, zone=zone_for(name), latitude=lat, longitude=lon))
            current_active = bool(int(row.get("current_outbreak_flag", row.get("outbreak_binary", 0))))
            alert_type = "Persistence Warning" if current_active else "Emergence Warning"
            forecast_id = f"FC-{target_month}-{code}"
            db.add(Forecast(
                id=forecast_id, model_run_id=run_id, state_code=code, probability=probability, risk_level=level,
                alert_type=alert_type, current_activity=current_active, observed_outcome=None,
                rainfall_anomaly=float(row["rainfall_anomaly"]) if pd.notna(row.get("rainfall_anomaly")) else None,
                temp_mean=float(row["temp_mean"]) if pd.notna(row.get("temp_mean")) else None,
                humidity_proxy=float(row["humidity_proxy"]) if pd.notna(row.get("humidity_proxy")) else None,
                improved_water_access=float(row["improved_water_access"]) if pd.notna(row.get("improved_water_access")) else None,
                improved_sanitation_access=float(row["improved_sanitation_access"]) if pd.notna(row.get("improved_sanitation_access")) else None,
                population_density=float(row["population_density"]) if pd.notna(row.get("population_density")) else None,
                poverty_rate=float(row["poverty_rate_model"]) if pd.notna(row.get("poverty_rate_model")) else None,
                data_quality_status="validated-prospective-research",
            ))
            if level in {"critical", "elevated", "watch"}:
                alert_id = f"ALT-{target_month}-{code}"
                db.add(Alert(id=alert_id, forecast_id=forecast_id, priority=priority_for(level), status="New", reviewer="Unassigned", review_deadline=issue_date + timedelta(days=3), justification=f"{alert_type} from a {probability:.1%} research probability.", created_at=issue_date))
                intervention, stakeholder = intervention_for(alert_type)
                db.add(PreparednessAction(id=f"ACT-{target_month}-{code}", alert_id=alert_id, intervention=intervention, responsible_stakeholder=stakeholder, priority=priority_for(level), status="Awaiting Approval", due_date=issue_date + timedelta(days=5), notes="Requires authorized public-health review."))
        db.add(Report(id=f"RPT-{target_month}-NATIONAL", template="National monthly forecast bulletin", scope="National", target_month=target_month, model_run_id=run_id, status="Draft", created_by="Forecast Pipeline", created_at=issue_date, updated_at=issue_date))
        db.add(AuditEvent(entity_type="model_run", entity_id=run_id, actor="Forecast Pipeline", action="published", detail=json.dumps({"input_sha256": manifest["sha256"], "model_sha256": model_info["sha256"], "source_period": source_period})))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate, score, and optionally publish a monthly cholera research forecast.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "Models/cat_depth8_lr0_03_primary_2018_2025_ensemble.joblib")
    parser.add_argument("--source-period", required=True, help="Predictor month in YYYY-MM format")
    parser.add_argument("--target-month", required=True, help="Forecast month in YYYY-MM format")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination CSV for immutable forecast output")
    parser.add_argument("--manifest", type=Path, required=True, help="Destination JSON validation/provenance manifest")
    parser.add_argument("--publish", action="store_true", help="Persist the run after validation and scoring")
    args = parser.parse_args()
    frame, manifest = validate_input(args.input, args.source_period)
    scored, model_info = predict(frame, args.model)
    manifest.update({"target_month": args.target_month, "run_id": args.run_id, "model": model_info, "risk_counts": scored["predicted_probability"].map(risk_level).value_counts().to_dict()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    scored[["state", "period_label", "predicted_probability"]].to_csv(args.output, index=False)
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.publish:
        publish(scored, manifest, model_info, args.run_id, args.source_period, args.target_month)
    print(json.dumps({"status": "published" if args.publish else "validated", "forecast_rows": len(scored), "output": str(args.output), "manifest": str(args.manifest)}, indent=2))


if __name__ == "__main__":
    main()
