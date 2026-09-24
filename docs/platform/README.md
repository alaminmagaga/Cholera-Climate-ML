# Nigeria Cholera Forecasting and Early-Warning Platform

## Overview

The Nigeria Cholera Forecasting and Early-Warning Platform is an internal public-health decision-support application for presenting state-level cholera forecasts, reviewing alerts, and coordinating preparedness actions.

The first release will focus on the smallest complete user workflow:

1. **Dashboard** — understand the national forecast.
2. **Risk Map** — locate and filter elevated risk.
3. **State Profile** — understand a state's forecast and risk drivers.
4. **Alerts & Actions** — review warnings and track the response.

Reports, data management, model monitoring, and administration will be implemented after the core workflow is stable. Forecast history must be stored from the first release even if it does not initially have a dedicated page.

The platform must initially be labelled as a **research and internal decision-support system**. It must not describe forecasts as confirmed outbreaks or automatically publish public warnings without authorized review.

## Product Goal

At the end of each forecasting cycle, an authorized user should be able to answer:

- Which states have elevated risk for the target month?
- Is the warning for new emergence or continuing activity?
- How confident is the system, and how fresh are its inputs?
- What factors contributed to the forecast?
- Which warnings require review?
- What preparedness actions have been assigned and completed?

## Terminology

- **Issue date:** date the forecast was generated.
- **Data cutoff:** latest date represented in the input data.
- **Target month:** month being forecast.
- **Forecast horizon:** distance between data cutoff and target period.
- **Emergence:** predicted activity in a state that is currently inactive.
- **Persistence:** predicted continuation in a state that is currently active.
- **Risk probability:** model-estimated probability, not certainty.
- **Alert level:** operational category derived from an approved threshold policy.

Every forecast screen and export must display the issue date, data cutoff, target month, model version, and data-quality status.

## Initial Pages

### 1. Dashboard

The Dashboard is the application landing page and national summary.

Required content:

- target month and forecast issue date
- data cutoff and freshness status
- model version and forecast-run status
- counts of critical, high, moderate, and low-risk states
- emergence and persistence alert counts
- compact national risk map
- ranked top-risk states
- latest alerts requiring review
- national forecast-risk trend
- clear link to the full Risk Map

The page should prioritize actionable information above the fold. It must not use a large grid of small, equally weighted cards.

### 2. Risk Map

The Risk Map is the main exploration interface.

Required capabilities:

- interactive Nigeria state map based on GeoJSON
- state-level forecast colouring
- risk legend with exact threshold definitions
- forecast-month selector
- state search
- risk-level filter
- emergence/persistence filter
- geopolitical-zone filter
- top-risk states panel
- state tooltip and click detail
- link from selected state to State Profile
- print or map export
- missing/stale-data representation distinct from low risk

For the first release, only one primary forecast layer and one optional contextual overlay may be active at a time. Additional rainfall, WASH, population, and surface-water overlays are later enhancements.

### 3. State Profile

The State Profile explains a single state's forecast.

Required content:

- state and geopolitical zone
- target month, issue date, and data cutoff
- current reported-activity status
- emergence or persistence forecast
- probability and alert level
- change from the previous issued forecast
- recent observed activity and historical forecast trend
- dynamic risk drivers
- structural vulnerability indicators
- neighbouring-state activity summary
- recent alerts
- recommended preparedness actions
- data completeness and freshness indicator

Dynamic signals such as recent activity, rainfall anomaly, and active neighbours must be visually separated from structural indicators such as WASH access, poverty, and population density. Model drivers must be labelled as associations or contributions, not proven causes.

### 4. Alerts & Actions

This page combines alert review and preparedness action tracking for the first release.

Required summary counts:

- new
- high priority
- under review
- action initiated
- resolved

Required alert table fields:

- alert ID
- target month
- state
- alert type
- risk probability
- risk level
- previous probability
- issue date
- priority
- status
- assigned reviewer

Selecting an alert opens a drawer on wide screens and a full-screen panel on small screens. The detail view must contain the alert trigger, input freshness, model version, recommended actions, notes, and audit history.

Initial workflow:

```text
New -> Under Review -> Confirmed -> Action Initiated -> Monitoring -> Resolved
                     -> Dismissed
                     -> Data Verification Required
```

Every status change must record the user, timestamp, previous value, new value, and reason.

## Deferred Pages

These pages are planned but are not required for the first usable release:

- Reports
- Forecast History
- Data Management
- Model Monitoring
- Settings and Administration
- User and role management
- System integrations

Basic CSV export and print-to-PDF may be offered from core pages before a dedicated Reports page exists.

## Technology Stack

### Frontend

- semantic HTML5
- Tailwind CSS compiled for production
- vanilla JavaScript with ES modules
- Flowbite for selected accessible Tailwind components
- Lucide for interface icons
- Leaflet for the first interactive map implementation
- Apache ECharts for interactive charts
- Tabulator for operational data tables when native tables are insufficient

`shadcn/ui` is not used because it is a React component system. Its visual principles may inform the design, but React must not be introduced solely to imitate it.

### Backend

- Python and FastAPI
- Pydantic request and response schemas
- SQLAlchemy or SQLModel for persistence
- SQLite for local demonstration only
- PostgreSQL/PostGIS for production
- existing trained model artifacts loaded through a dedicated prediction service

### Deployment

The frontend may be served by the same FastAPI deployment or by an existing static web server. The backend must expose versioned JSON endpoints under `/api/v1`.

Production deployment must include:

- HTTPS
- environment-based secrets
- restricted CORS
- request and error logging
- database backups
- health checks
- model and data version logging
- a documented rollback procedure

## Proposed Repository Structure

```text
platform/
|-- frontend/
|   |-- index.html
|   |-- risk-map.html
|   |-- state-profile.html
|   |-- alerts-actions.html
|   |-- assets/
|   |   |-- logos/
|   |   |-- images/
|   |   `-- maps/nigeria-states.geojson
|   |-- css/input.css
|   |-- css/app.css
|   `-- js/
|       |-- app.js
|       |-- api.js
|       |-- components.js
|       |-- dashboard.js
|       |-- risk-map.js
|       |-- state-profile.js
|       `-- alerts-actions.js
|-- backend/
|   |-- app/main.py
|   |-- app/api/
|   |-- app/schemas/
|   |-- app/services/
|   |-- app/repositories/
|   |-- app/models/
|   `-- tests/
|-- scripts/
|-- tests/
|-- .env.example
|-- package.json
`-- README.md
```

## Initial API Contract

```text
GET   /api/v1/health
GET   /api/v1/dashboard/summary
GET   /api/v1/forecasts
GET   /api/v1/forecasts/history
GET   /api/v1/states
GET   /api/v1/states/{state_code}
GET   /api/v1/states/{state_code}/forecast
GET   /api/v1/alerts
GET   /api/v1/alerts/{alert_id}
PATCH /api/v1/alerts/{alert_id}
GET   /api/v1/alerts/{alert_id}/actions
POST  /api/v1/alerts/{alert_id}/actions
PATCH /api/v1/actions/{action_id}
```

The API must return explicit missing-data fields and must not silently substitute unavailable values with zero.

## Visual System

### Layout

- desktop content container: `max-width: 1440px`
- readable text regions: normally `max-width: 70-80ch`
- page gutter: 16px mobile, 24px tablet, 32px desktop
- maximum of two major content cards per row
- maps, large tables, and primary time-series charts may use the full content width
- supporting information continues vertically rather than being compressed into narrow columns

If a supplied UI image is too wide, misaligned, or visually crowded, implementation accuracy does not require reproducing the defect. The implementation should preserve its hierarchy and visual identity while correcting dimensions, spacing, wrapping, alignment, and responsive behaviour.

### Responsive behaviour

- below 768px, the sidebar becomes a drawer
- two-column content becomes one column
- filters move into a collapsible filter panel
- alert drawers become full-screen panels
- tables may scroll horizontally, but primary identifying fields remain visible
- maps receive a practical minimum height rather than preserving a desktop aspect ratio
- no page should create horizontal body scrolling at 320px width

### Risk communication

- risk must never be communicated by colour alone
- every risk colour is paired with text and, where appropriate, an icon
- grey or hatching indicates missing/stale data and must not mean low risk
- thresholds must be visible from the legend or an adjacent explanation
- predicted risk and observed activity must use visibly different treatments

### Icons, maps, diagrams, and images

- Lucide is the only general interface icon family
- Leaflet plus GeoJSON is used for the interactive risk map
- ECharts is used for analytical charts
- workflow diagrams are implemented in HTML/CSS where possible
- SVG is preferred for logos and technical diagrams
- WebP or AVIF is preferred for photographic imagery
- decorative stock imagery should be minimal
- generated UI screenshots are references, not page backgrounds

## Accessibility Standard

The target is WCAG 2.1 AA for the core workflows.

Minimum requirements:

- semantic headings and landmarks
- keyboard-accessible controls
- visible focus styles
- form labels and accessible names
- sufficient text and status contrast
- alternative text for meaningful images
- screen-reader-friendly chart summaries
- reduced-motion support
- no meaning conveyed only through colour, position, or iconography

## Security and Governance

- forecasts require analyst review before external distribution
- sensitive administrative functions require authorization
- uploads are validated before ingestion
- model files are loaded from an approved path and never from user input
- all alert and action changes are auditable
- generated reports identify draft/reviewed/approved status
- logs must not expose secrets or sensitive personal information
- the first release should avoid storing person-level surveillance data

## Running the Platform

The exact commands will be added when the frontend and backend scaffolds are implemented. The expected local workflow will be:

```text
1. Install frontend dependencies and compile Tailwind CSS.
2. Create the backend environment and install Python dependencies.
3. Configure environment variables from .env.example.
4. Initialize the local database.
5. Import approved forecast outputs.
6. Start FastAPI and the frontend development server.
```

## Current Status

This document defines the platform scope and technical direction. The research repository already contains datasets, trained models, predictions, figures, and evidence packs. The web application itself has not yet been scaffolded in this repository.

See [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md) for the phased delivery plan and acceptance criteria.
