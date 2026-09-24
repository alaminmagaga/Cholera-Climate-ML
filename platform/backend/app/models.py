from datetime import datetime

from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


class State(Base):
    __tablename__ = "states"
    code: Mapped[str] = mapped_column(String(12), primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    zone: Mapped[str] = mapped_column(String(40), index=True)
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)


class ModelRun(Base):
    __tablename__ = "model_runs"
    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(80))
    model_version: Mapped[str] = mapped_column(String(80))
    preprocessing_version: Mapped[str] = mapped_column(String(80))
    threshold_policy_version: Mapped[str] = mapped_column(String(80))
    issue_date: Mapped[datetime] = mapped_column(DateTime)
    data_cutoff: Mapped[datetime] = mapped_column(DateTime)
    target_month: Mapped[str] = mapped_column(String(7), index=True)
    forecast_horizon: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(30), default="published")
    research_mode: Mapped[bool] = mapped_column(Boolean, default=True)
    notes: Mapped[str] = mapped_column(Text, default="")


class Forecast(Base):
    __tablename__ = "forecasts"
    __table_args__ = (UniqueConstraint("model_run_id", "state_code", name="uq_forecast_run_state"),)
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    model_run_id: Mapped[str] = mapped_column(ForeignKey("model_runs.id"), index=True)
    state_code: Mapped[str] = mapped_column(ForeignKey("states.code"), index=True)
    probability: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(20), index=True)
    alert_type: Mapped[str] = mapped_column(String(40), index=True)
    current_activity: Mapped[bool] = mapped_column(Boolean, default=False)
    observed_outcome: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    rainfall_anomaly: Mapped[float | None] = mapped_column(Float)
    temp_mean: Mapped[float | None] = mapped_column(Float)
    humidity_proxy: Mapped[float | None] = mapped_column(Float)
    improved_water_access: Mapped[float | None] = mapped_column(Float)
    improved_sanitation_access: Mapped[float | None] = mapped_column(Float)
    population_density: Mapped[float | None] = mapped_column(Float)
    poverty_rate: Mapped[float | None] = mapped_column(Float)
    data_quality_status: Mapped[str] = mapped_column(String(30), default="validated")
    state: Mapped[State] = relationship()
    model_run: Mapped[ModelRun] = relationship()


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    forecast_id: Mapped[str] = mapped_column(ForeignKey("forecasts.id"), unique=True)
    priority: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(30), default="New", index=True)
    reviewer: Mapped[str] = mapped_column(String(80), default="Unassigned")
    review_deadline: Mapped[datetime | None] = mapped_column(DateTime)
    justification: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    forecast: Mapped[Forecast] = relationship()


class PreparednessAction(Base):
    __tablename__ = "preparedness_actions"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    alert_id: Mapped[str] = mapped_column(ForeignKey("alerts.id"), index=True)
    intervention: Mapped[str] = mapped_column(String(180))
    responsible_stakeholder: Mapped[str] = mapped_column(String(120))
    priority: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(30), default="Awaiting Approval")
    due_date: Mapped[datetime | None] = mapped_column(DateTime)
    notes: Mapped[str] = mapped_column(Text, default="")
    alert: Mapped[Alert] = relationship()


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    template: Mapped[str] = mapped_column(String(120))
    scope: Mapped[str] = mapped_column(String(80))
    target_month: Mapped[str] = mapped_column(String(7))
    model_run_id: Mapped[str] = mapped_column(ForeignKey("model_runs.id"))
    status: Mapped[str] = mapped_column(String(20), default="Draft")
    created_by: Mapped[str] = mapped_column(String(80), default="Platform Analyst")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity_type: Mapped[str] = mapped_column(String(40), index=True)
    entity_id: Mapped[str] = mapped_column(String(100), index=True)
    actor: Mapped[str] = mapped_column(String(80), default="Platform Analyst")
    action: Mapped[str] = mapped_column(String(80))
    detail: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
