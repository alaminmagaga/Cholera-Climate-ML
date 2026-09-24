# Frontend API Contract — Working Draft

The frontend must consume stored canonical forecast records. It should not compute outbreak risk or thresholds independently.

## Dashboard

`GET /api/v1/dashboard?month=2025-05`

Returns national summary, state risk records, ranking, alert summary, zone summary, trend data and risk drivers.

## State profile

`GET /api/v1/states/KANO/profile?month=2025-05`

Recommended response sections:

- state identity / geopolitical zone
- forecast month and horizon
- current activity status
- risk probability and alert level
- previous forecast probability
- data completeness / quality
- risk history
- observed activity history
- rainfall / temperature signals
- state snapshot indicators
- neighbouring-state activity
- dynamic drivers
- structural vulnerability
- recent alerts
- preparedness recommendations
- model metadata

## Alerts

`GET /api/v1/alerts?month=2025-05&horizon=1m&type=&risk_level=&status=&q=`

Each row should expose at minimum:

- `alert_id`
- `state_code`
- `state_name`
- `alert_type`
- `risk_probability`
- `risk_level`
- `status`
- `review_deadline`
- `issued_at`

`GET /api/v1/alerts/{alert_id}` should additionally include:

- forecast month / horizon
- alert trigger
- data-quality status
- model version
- threshold policy version
- model run ID
- assigned reviewer
- previous probability where applicable

`POST /api/v1/alerts/{alert_id}/reviews`

```json
{
  "decision": "confirm|downgrade|escalate|request_data_verification|dismiss",
  "justification": "string",
  "review_deadline": "2025-05-24"
}
```

`GET /api/v1/alerts/{alert_id}/audit-log`

Audit records should be immutable and include timestamp, actor, action and detail.

## Canonical forecast metadata

Preserve these fields across pages so all screens describe the same model run:

- `forecast_id`
- `model_run_id`
- `issue_date`
- `data_cutoff`
- `target_month`
- `forecast_horizon`
- `model_version`
- `preprocessing_version`
- `threshold_policy_version`
- `data_quality_status`

## Risk map

`GET /api/v1/risk-map?month=2025-05&horizon=1&zone=&risk_level=&alert_type=&primary_layer=risk_probability&overlay=rainfall_anomaly`

Recommended response sections:

- forecast metadata
- state geometry identifier / state code
- state name and geopolitical zone
- selected primary-layer value
- canonical risk probability and alert level
- alert classification
- active reported activity status
- contextual overlay value
- data-quality status

The frontend should receive state values from the API and join them to a versioned Nigeria state-boundary dataset. It must not derive production alert levels from client-side thresholds.

## Preparedness actions

`GET /api/v1/preparedness/actions?month=2025-05&state=&priority=&status=&q=`

Each action should preserve:

- `action_id`
- `state_code`
- `related_alert_id`
- `recommended_intervention`
- `justification`
- `priority`
- `status`
- `responsible_stakeholder`
- `due_date`
- `completion_evidence`
- `created_from_forecast_id`
- `created_at`

Suggested write actions:

- `POST /api/v1/preparedness/actions/{action_id}/approve`
- `POST /api/v1/preparedness/actions/{action_id}/revision-request`
- `POST /api/v1/preparedness/actions/{action_id}/assign`
- `POST /api/v1/preparedness/actions/{action_id}/evidence`

All writes should append immutable audit records containing actor, timestamp, before/after status and rationale.

## Reports

`GET /api/v1/reports/templates`

`POST /api/v1/reports`

A generated report should preserve:

- `report_id`
- `template_id`
- `geographic_scope`
- `forecast_issue_date`
- `target_month`
- `data_cutoff`
- `model_version`
- `model_run_id`
- `report_version`
- `approval_status`
- `created_by`
- `reviewed_by`
- `approved_by`
- `created_at`
- `updated_at`

Suggested workflow actions:

- `POST /api/v1/reports/{report_id}/save-draft`
- `POST /api/v1/reports/{report_id}/submit-review`
- `POST /api/v1/reports/{report_id}/approve`
- `POST /api/v1/reports/{report_id}/distribute`
- `GET /api/v1/reports/{report_id}/audit-log`

Distribution should be blocked server-side until the report is approved, and exported files should preserve the exact report version, forecast metadata and approval record.
