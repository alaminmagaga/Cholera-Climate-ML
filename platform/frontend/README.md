# Nigeria Cholera Risk Forecast — Frontend Prototype v5

Production-oriented frontend prototype using **plain HTML + Bootstrap 5 + Tailwind CSS utilities + shadcn-inspired design tokens + Leaflet + ECharts + vanilla JavaScript**. No React is used.

## Implemented pages

- `index.html` — Main Dashboard
- `risk-map.html` — Risk Map Explorer
- `state-profile.html` — State Profile (Kano demo)
- `alerts.html` — Alert Review workspace
- `preparedness.html` — Forecast-linked Preparedness Actions
- `reports.html` — Report Center and approval workflow

## Key design decisions

- Maximum desktop content width: 1440px
- Responsive 12-column layouts with progressive stacking on tablet/mobile
- Nigeria-only Leaflet maps: no neighbouring-country basemap is displayed
- Risk Map Explorer uses a large state-level choropleth, state selection, filter controls, primary/contextual layers and a selected-state summary
- Preparedness uses a split operational workspace on large screens: action queue on the left and selected-action review/authorization on the right
- Reports uses a report-template selector, selected-report builder, controlled Draft → Reviewed → Approved workflow and audit log
- State Profile uses a compact Nigeria silhouette with the selected state highlighted
- ECharts is used for analytical charts and operational progress visualizations
- Sidebar can be switched between **light** and **blue** from the top bar; the choice is saved in `localStorage` and shared across pages
- Semantic risk colours are never changed by the sidebar theme toggle
- Sidebar collapse state and forecast-month preference are persisted locally
- Tables use internal responsive scrolling rather than widening the whole page

## Run locally

From this folder:

```bash
python -m http.server 8000
```

Then open:

- `http://localhost:8000/index.html`
- `http://localhost:8000/risk-map.html`
- `http://localhost:8000/state-profile.html`
- `http://localhost:8000/alerts.html`
- `http://localhost:8000/preparedness.html`
- `http://localhost:8000/reports.html`

Internet access is currently needed for CDN-loaded Bootstrap, Bootstrap Icons, Tailwind, Leaflet, ECharts and the demo Nigeria GeoJSON. For production deployment, pin/vendor these dependencies and serve the Nigeria state boundary file from the application or approved data store.

## API integration direction

The current values are demo frontend data. Production pages should consume canonical FastAPI records rather than calculate forecast risk independently in the browser.

Recommended endpoints include:

- `GET /api/v1/dashboard?month=YYYY-MM`
- `GET /api/v1/risk-map?month=YYYY-MM&horizon=1&zone=&risk_level=&layer=&overlay=`
- `GET /api/v1/states/{state_code}/profile?month=YYYY-MM`
- `GET /api/v1/alerts?month=YYYY-MM&status=&risk_level=&type=`
- `GET /api/v1/alerts/{alert_id}`
- `POST /api/v1/alerts/{alert_id}/reviews`
- `GET /api/v1/alerts/{alert_id}/audit-log`
- `GET /api/v1/preparedness/actions?month=YYYY-MM&state=&priority=&status=`
- `POST /api/v1/preparedness/actions/{action_id}/approve`
- `POST /api/v1/preparedness/actions/{action_id}/revision-request`
- `POST /api/v1/preparedness/actions/{action_id}/assign`
- `GET /api/v1/reports/templates`
- `POST /api/v1/reports`
- `POST /api/v1/reports/{report_id}/submit-review`
- `POST /api/v1/reports/{report_id}/approve`
- `GET /api/v1/reports/{report_id}/audit-log`

## Folder structure

```text
cholera-dashboard-frontend/
├── index.html
├── risk-map.html
├── state-profile.html
├── alerts.html
├── preparedness.html
├── reports.html
├── API_CONTRACT.md
├── README.md
└── assets/
    ├── css/
    │   ├── dashboard.css
    │   └── pages.css
    └── js/
        ├── common.js
        ├── data.js
        ├── dashboard.js
        ├── risk-map.js
        ├── profile.js
        ├── alerts.js
        ├── preparedness.js
        └── reports.js
```
