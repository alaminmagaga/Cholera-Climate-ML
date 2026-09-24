from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
import json

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from .config import ROOT, settings
from .database import Base, SessionLocal, engine, get_db
from .models import Alert, AuditEvent, Forecast, ModelRun, PreparednessAction, Report, State
from .seed import RUN_ID, risk_level, seed_database


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed_database(db)
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", description="Research-mode cholera forecasting and early-warning API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH"],
    allow_headers=["Content-Type"],
)


class ReviewRequest(BaseModel):
    decision: str
    justification: str = Field(min_length=3, max_length=1000)
    reviewer: str = "Platform Analyst"


class ActionUpdate(BaseModel):
    status: str
    actor: str = "Platform Analyst"
    note: str = ""


class ReportUpdate(BaseModel):
    status: str
    actor: str = "Platform Analyst"


def latest_run(db: Session) -> ModelRun:
    run = db.scalar(select(ModelRun).where(ModelRun.status == "published").order_by(ModelRun.issue_date.desc()))
    if not run:
        raise HTTPException(503, "No published forecast run is available")
    return run


def metadata(run: ModelRun) -> dict:
    return {
        "model_run_id": run.id, "model_name": run.model_name, "model_version": run.model_version,
        "preprocessing_version": run.preprocessing_version, "threshold_policy_version": run.threshold_policy_version,
        "issue_date": run.issue_date.isoformat(), "data_cutoff": run.data_cutoff.isoformat(),
        "target_month": run.target_month, "forecast_horizon": run.forecast_horizon,
        "research_mode": run.research_mode, "status": run.status, "notes": run.notes,
    }


def forecast_dict(item: Forecast) -> dict:
    return {
        "forecast_id": item.id, "state_code": item.state_code,
        "state_name": "FCT" if item.state.name == "Abuja Federal Capital Territory" else item.state.name,
        "canonical_state_name": item.state.name, "zone": item.state.zone,
        "latitude": item.state.latitude, "longitude": item.state.longitude,
        "probability": round(item.probability, 6), "risk_level": item.risk_level,
        "alert_type": item.alert_type, "current_activity": item.current_activity,
        "observed_outcome": item.observed_outcome, "data_quality_status": item.data_quality_status,
        "indicators": {
            "rainfall_anomaly": item.rainfall_anomaly, "temp_mean": item.temp_mean,
            "humidity_proxy": item.humidity_proxy, "improved_water_access": item.improved_water_access,
            "improved_sanitation_access": item.improved_sanitation_access,
            "population_density": item.population_density, "poverty_rate": item.poverty_rate,
        },
    }


@app.get("/api/v1/health")
def health() -> dict:
    return {"status": "ok", "service": settings.app_name, "environment": settings.environment}


@app.get("/api/v1/readiness")
def readiness(db: Session = Depends(get_db)) -> dict:
    run = latest_run(db)
    count = len(db.scalars(select(Forecast).where(Forecast.model_run_id == run.id)).all())
    return {"status": "ready" if count == 37 else "degraded", "forecast_count": count, "expected_count": 37, "metadata": metadata(run)}


@app.get("/api/v1/forecast-periods")
def forecast_periods(db: Session = Depends(get_db)) -> list[dict]:
    return [metadata(run) for run in db.scalars(select(ModelRun).order_by(ModelRun.issue_date.desc())).all()]


@app.get("/api/v1/monitoring")
def monitoring(db: Session = Depends(get_db)) -> dict:
    run = latest_run(db)
    rows = db.scalars(select(Forecast).where(Forecast.model_run_id == run.id)).all()
    evaluated = [row for row in rows if row.observed_outcome is not None]
    threshold = 0.5
    tp = sum(row.probability >= threshold and row.observed_outcome for row in evaluated)
    fp = sum(row.probability >= threshold and not row.observed_outcome for row in evaluated)
    tn = sum(row.probability < threshold and not row.observed_outcome for row in evaluated)
    fn = sum(row.probability < threshold and row.observed_outcome for row in evaluated)
    safe = lambda numerator, denominator: round(numerator / denominator, 4) if denominator else None
    precision = safe(tp, tp + fp)
    recall = safe(tp, tp + fn)
    study_path = ROOT / "modeling/early_warning_policy_study/study_summary.json"
    study = json.loads(study_path.read_text(encoding="utf-8")) if study_path.is_file() else None
    transition_path = ROOT / "modeling/transition_challengers/training_summary.json"
    transition_study = json.loads(transition_path.read_text(encoding="utf-8")) if transition_path.is_file() else None
    return {
        "metadata": metadata(run),
        "evaluation": {
            "sample_size": len(evaluated), "classification_threshold": threshold,
            "accuracy": safe(tp + tn, len(evaluated)), "precision": precision, "recall": recall,
            "f1": safe(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None,
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        },
        "validation": {"expected_states": 37, "forecast_rows": len(rows), "coverage_complete": len(rows) == 37},
        "limitations": ["Retrospective out-of-sample evaluation only", "Prospective drift monitoring requires new post-cutoff observations"],
        "policy_study": study,
        "transition_challengers": transition_study,
    }


@app.get("/api/v1/dashboard")
def dashboard(month: str | None = None, db: Session = Depends(get_db)) -> dict:
    run = latest_run(db) if not month else db.scalar(select(ModelRun).where(ModelRun.target_month == month).order_by(ModelRun.issue_date.desc()))
    if not run:
        raise HTTPException(404, f"No forecast is available for {month}")
    forecasts = db.scalars(select(Forecast).options(joinedload(Forecast.state)).where(Forecast.model_run_id == run.id)).all()
    counts = Counter(item.risk_level for item in forecasts)
    ranking = sorted((forecast_dict(item) for item in forecasts), key=lambda x: x["probability"], reverse=True)
    alerts = db.scalars(select(Alert).options(joinedload(Alert.forecast).joinedload(Forecast.state)).join(Forecast).where(Forecast.model_run_id == run.id).order_by(Forecast.probability.desc())).all()
    zone_values = defaultdict(list)
    zone_counts = defaultdict(Counter)
    for item in forecasts:
        zone_values[item.state.zone].append(item.probability)
        zone_counts[item.state.zone][item.risk_level] += 1
    return {
        "metadata": metadata(run), "summary": {"total": len(forecasts), **{level: counts.get(level, 0) for level in ["critical", "elevated", "watch", "low"]}},
        "states": ranking, "top_states": ranking[:5],
        "alerts": [{"alert_id": a.id, "state": "FCT" if a.forecast.state.name.startswith("Abuja") else a.forecast.state.name, "alert_type": a.forecast.alert_type, "probability": a.forecast.probability, "risk_level": a.forecast.risk_level, "priority": a.priority, "status": a.status, "issued_at": a.created_at.isoformat()} for a in alerts],
        "zones": [{
            "zone": zone, "average_probability": sum(values) / len(values), "state_count": len(values),
            "risk_level": risk_level(sum(values) / len(values)),
            **{level: zone_counts[zone].get(level, 0) for level in ["critical", "elevated", "watch", "low"]},
        } for zone, values in sorted(zone_values.items())],
        "trend": [{"target_month": run.target_month, "critical": counts.get("critical", 0), "elevated": counts.get("elevated", 0), "watch": counts.get("watch", 0), "low": counts.get("low", 0)}],
    }


@app.get("/api/v1/risk-map")
def risk_map(month: str | None = None, zone: str | None = None, risk_level: str | None = None, db: Session = Depends(get_db)) -> dict:
    payload = dashboard(month, db)
    states = payload["states"]
    if zone:
        states = [state for state in states if state["zone"] == zone]
    if risk_level:
        states = [state for state in states if state["risk_level"] == risk_level]
    return {"metadata": payload["metadata"], "states": states, "count": len(states)}


@app.get("/api/v1/states")
def states(db: Session = Depends(get_db)) -> list[dict]:
    return [{"state_code": s.code, "state_name": s.name, "display_name": "FCT" if s.code == "FCT" else s.name, "zone": s.zone} for s in db.scalars(select(State).order_by(State.name)).all()]


@app.get("/api/v1/states/{state_code}/profile")
def state_profile(state_code: str, month: str | None = None, db: Session = Depends(get_db)) -> dict:
    run = latest_run(db) if not month else db.scalar(select(ModelRun).where(ModelRun.target_month == month))
    state = db.scalar(select(State).where(State.code == state_code.upper()))
    if not state:
        raise HTTPException(404, "State not found")
    forecast = db.scalar(select(Forecast).options(joinedload(Forecast.state)).where(Forecast.model_run_id == run.id, Forecast.state_code == state.code))
    if not forecast:
        raise HTTPException(404, "Forecast not found")
    alerts = db.scalars(select(Alert).join(Forecast).where(Forecast.state_code == state.code).order_by(Alert.created_at.desc())).all()
    dynamic = [
        {"name": "Current reported activity", "value": forecast.current_activity, "kind": "dynamic"},
        {"name": "Rainfall anomaly", "value": forecast.rainfall_anomaly, "kind": "dynamic"},
        {"name": "Temperature", "value": forecast.temp_mean, "kind": "dynamic"},
    ]
    structural = [
        {"name": "Improved water access", "value": forecast.improved_water_access, "kind": "structural"},
        {"name": "Improved sanitation access", "value": forecast.improved_sanitation_access, "kind": "structural"},
        {"name": "Population density", "value": forecast.population_density, "kind": "structural"},
        {"name": "Poverty rate", "value": forecast.poverty_rate, "kind": "structural"},
    ]
    return {"metadata": metadata(run), "state": forecast_dict(forecast), "dynamic_signals": dynamic, "structural_indicators": structural, "alerts": [a.id for a in alerts]}


@app.get("/api/v1/alerts")
def list_alerts(status: str | None = None, risk_level: str | None = None, q: str | None = Query(None), db: Session = Depends(get_db)) -> list[dict]:
    alerts = db.scalars(select(Alert).options(joinedload(Alert.forecast).joinedload(Forecast.state)).order_by(Alert.created_at.desc())).all()
    result = []
    for alert in alerts:
        state_name = "FCT" if alert.forecast.state.code == "FCT" else alert.forecast.state.name
        if status and alert.status != status:
            continue
        if risk_level and alert.forecast.risk_level != risk_level:
            continue
        if q and q.lower() not in f"{alert.id} {state_name} {alert.forecast.alert_type}".lower():
            continue
        result.append({"alert_id": alert.id, "forecast_id": alert.forecast_id, "state_code": alert.forecast.state_code, "state_name": state_name, "alert_type": alert.forecast.alert_type, "risk_probability": alert.forecast.probability, "risk_level": alert.forecast.risk_level, "priority": alert.priority, "status": alert.status, "reviewer": alert.reviewer, "review_deadline": alert.review_deadline.isoformat() if alert.review_deadline else None, "issued_at": alert.created_at.isoformat(), "justification": alert.justification})
    return result


@app.post("/api/v1/alerts/{alert_id}/reviews")
def review_alert(alert_id: str, request: ReviewRequest, db: Session = Depends(get_db)) -> dict:
    alert = db.get(Alert, alert_id)
    if not alert:
        raise HTTPException(404, "Alert not found")
    mapping = {"confirm": "Confirmed", "downgrade": "Under Review", "escalate": "Confirmed", "request_data_verification": "Data Verification Required", "dismiss": "Dismissed"}
    if request.decision not in mapping:
        raise HTTPException(422, "Unsupported review decision")
    previous = alert.status
    alert.status = mapping[request.decision]
    alert.reviewer = request.reviewer
    alert.justification = request.justification
    db.add(AuditEvent(entity_type="alert", entity_id=alert.id, actor=request.reviewer, action=request.decision, detail=f"{previous} -> {alert.status}: {request.justification}"))
    db.commit()
    return {"alert_id": alert.id, "status": alert.status, "reviewer": alert.reviewer}


@app.get("/api/v1/alerts/{alert_id}/audit-log")
def alert_audit(alert_id: str, db: Session = Depends(get_db)) -> list[dict]:
    events = db.scalars(select(AuditEvent).where(AuditEvent.entity_type == "alert", AuditEvent.entity_id == alert_id).order_by(AuditEvent.created_at.desc())).all()
    return [{"actor": e.actor, "action": e.action, "detail": e.detail, "created_at": e.created_at.isoformat()} for e in events]


@app.get("/api/v1/preparedness/actions")
def actions(db: Session = Depends(get_db)) -> list[dict]:
    items = db.scalars(select(PreparednessAction).options(joinedload(PreparednessAction.alert).joinedload(Alert.forecast).joinedload(Forecast.state))).all()
    return [{"action_id": item.id, "alert_id": item.alert_id, "state_name": "FCT" if item.alert.forecast.state.code == "FCT" else item.alert.forecast.state.name, "alert_type": item.alert.forecast.alert_type, "intervention": item.intervention, "priority": item.priority, "status": item.status, "responsible_stakeholder": item.responsible_stakeholder, "due_date": item.due_date.isoformat() if item.due_date else None, "notes": item.notes} for item in items]


@app.patch("/api/v1/preparedness/actions/{action_id}")
def update_action(action_id: str, request: ActionUpdate, db: Session = Depends(get_db)) -> dict:
    item = db.get(PreparednessAction, action_id)
    if not item:
        raise HTTPException(404, "Action not found")
    allowed = {"Awaiting Approval", "Approved", "In Progress", "Completed", "Revision Requested"}
    if request.status not in allowed:
        raise HTTPException(422, "Unsupported action status")
    previous = item.status
    item.status = request.status
    db.add(AuditEvent(entity_type="action", entity_id=item.id, actor=request.actor, action="status_changed", detail=f"{previous} -> {item.status}. {request.note}"))
    db.commit()
    return {"action_id": item.id, "status": item.status}


@app.get("/api/v1/reports")
def reports(db: Session = Depends(get_db)) -> list[dict]:
    return [{"report_id": r.id, "template": r.template, "scope": r.scope, "target_month": r.target_month, "model_run_id": r.model_run_id, "status": r.status, "created_by": r.created_by, "updated_at": r.updated_at.isoformat()} for r in db.scalars(select(Report).order_by(Report.updated_at.desc())).all()]


@app.patch("/api/v1/reports/{report_id}")
def update_report(report_id: str, request: ReportUpdate, db: Session = Depends(get_db)) -> dict:
    report = db.get(Report, report_id)
    if not report:
        raise HTTPException(404, "Report not found")
    allowed = {"Draft", "Reviewed", "Approved"}
    if request.status not in allowed:
        raise HTTPException(422, "Unsupported report status")
    previous = report.status
    report.status = request.status
    report.updated_at = datetime.utcnow()
    db.add(AuditEvent(entity_type="report", entity_id=report.id, actor=request.actor, action="status_changed", detail=f"{previous} -> {report.status}"))
    db.commit()
    return {"report_id": report.id, "status": report.status}


frontend = ROOT / "platform/frontend"
app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
