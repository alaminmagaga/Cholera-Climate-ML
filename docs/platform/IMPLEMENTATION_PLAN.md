# Platform Implementation Plan

## Objective

Implement and deploy a polished HTML, Tailwind CSS, and vanilla JavaScript interface connected to a FastAPI backend and the existing Nigeria cholera forecasting assets.

The first milestone is a complete user journey across four pages:

```text
Dashboard -> Risk Map -> State Profile -> Alerts & Actions
```

The implementation will follow the supplied UI images as design references while correcting excessive width, weak alignment, cramped grids, inconsistent spacing, and unsuitable mobile behaviour.

## Delivery Principles

1. Implement user decisions before administrative convenience.
2. Use real repository outputs as early as possible.
3. Make forecast timing and uncertainty explicit.
4. Do not treat missing data as low risk.
5. Store immutable forecast history from the first forecast run.
6. Keep alert decisions and action changes auditable.
7. Prefer reusable HTML/JavaScript components over copied page markup.
8. Optimize for clarity on common laptop screens before adding visual density.
9. Validate responsive behaviour at every phase, not at the end.
10. Keep the initial system an internal decision-support tool pending prospective validation.

## Phase 0 — Discovery and UI Audit

### Tasks

- collect and inspect all generated UI reference images
- identify the existing website entry points and deployment environment
- inventory reusable brand assets, fonts, colours, and logos
- inventory model files, prediction outputs, datasets, and GeoJSON boundaries
- identify the authoritative forecast table and state identifiers
- confirm forecast definitions: emergence, persistence, and optional high burden
- document threshold policy and current validation limitations
- record supported browsers and target screen sizes
- determine whether the frontend and API share a host or deploy separately

### UI correction checklist

For each supplied design, review:

- page width and maximum content width
- sidebar width
- grid column count
- card minimum width
- heading alignment
- filter wrapping
- table overflow
- map aspect ratio
- chart label density
- repeated or redundant content
- mobile reading order

The approved image is a design reference, not a requirement to preserve layout defects.

### Exit criteria

- source-of-truth assets and data are identified
- page inventory and component inventory are approved
- initial data contract is documented
- deployment constraints are known

## Phase 1 — Application Foundation

### Frontend tasks

- create `platform/frontend`
- configure npm scripts and production Tailwind compilation
- configure Tailwind design tokens for colour, spacing, typography, radius, and shadow
- add Flowbite, Lucide, Leaflet, ECharts, and table dependencies
- build the application shell
- implement desktop sidebar and mobile drawer
- implement top bar, breadcrumb, page header, and global forecast-period display
- create reusable cards, badges, buttons, filters, dropdowns, dialogs, drawers, tables, skeletons, toasts, and empty/error states
- add a small mock-data adapter so pages can be developed before API completion

### Backend tasks

- create `platform/backend`
- scaffold FastAPI with `/api/v1`
- add configuration management and `.env.example`
- create health and readiness endpoints
- define error-response format
- add structured request logging
- add database session and migration support
- define forecast, alert, action, state, model-run, and audit-event entities

### Quality tasks

- configure formatting and linting
- create initial frontend and backend test commands
- add basic CI checks if the repository uses CI
- document local startup

### Exit criteria

- responsive shell works at 320px, 768px, 1024px, and 1440px
- frontend can switch between mock data and API data
- backend health endpoint and database connection work
- no page-level horizontal overflow exists

## Phase 2 — Dashboard

### User outcome

The user can understand the current national forecast and identify the states requiring attention.

### Components

- forecast context banner
- risk summary cards
- compact Nigeria risk map
- ranked top-risk states list
- emergence/persistence summary
- latest alerts list
- national risk trend chart
- data freshness and model-status indicator

### Backend work

- implement `GET /api/v1/dashboard/summary`
- aggregate state counts by alert level and type
- return current and previous forecast comparisons
- return data freshness and model-run metadata

### Layout rules

- forecast context occupies a single clear row
- summary metrics wrap instead of shrinking below usable width
- map and top-risk panel may form a two-column row on large screens
- map becomes full width above the list on smaller screens
- the primary risk message remains visible without scrolling on a typical laptop

### Acceptance criteria

- all displayed counts reconcile with the returned forecast records
- the target month and data cutoff are prominent
- clicking a state opens its profile or the relevant map selection
- loading, empty, stale-data, and API-error states are present
- status is communicated by text as well as colour

## Phase 3 — Risk Map

### User outcome

The user can locate, compare, and filter state-level forecast risk.

### Components

- large Leaflet map
- Nigeria state GeoJSON layer
- forecast-month selector
- state search
- risk and transition filters
- zone filter
- map legend
- selected-state summary panel
- top-risk states panel
- reset and export controls

### Data work

- standardize state codes and names between GeoJSON and forecasts
- validate all 36 states plus the FCT
- distinguish missing geometry, missing forecast, stale forecast, and valid low risk

### Backend work

- implement forecast-list filters
- implement state list and state summary endpoints
- return geometry separately or serve a versioned static GeoJSON asset

### Layout rules

- the map is the dominant page element
- filters use a wrapping toolbar on desktop and collapsible panel on mobile
- selected-state details use a side panel only when enough width exists
- the map must not be squeezed beside multiple narrow cards
- contextual overlays are progressive enhancements, not initial blockers

### Acceptance criteria

- every administrative unit renders and matches a forecast record or explicit missing-data state
- filter changes update the map and ranked list consistently
- keyboard and screen-reader users can access a tabular equivalent
- selected-state details link to State Profile
- map remains usable on mobile and common laptop dimensions

## Phase 4 — State Profile

### User outcome

The user can understand the state's current status, next-month forecast, contributing signals, and recommended response.

### Components

- state selector
- forecast summary header
- probability and alert-level display
- current versus forecast status
- historical forecast and observed-activity chart
- dynamic driver chart
- environmental indicator cards
- structural vulnerability section
- neighbouring-state activity summary
- recent alerts
- recommended actions
- data-quality notice

### Backend work

- implement state detail and forecast-history queries
- return current and previous issued forecasts
- return driver values with descriptions and direction
- return observations separately from predictions
- return approved action recommendations based on alert type and level

### Interpretation rules

- do not label drivers as causes
- explain probability in plain language
- visibly distinguish observation dates from forecast target dates
- do not show false numerical precision
- do not fabricate unavailable local indicators

### Acceptance criteria

- state selection updates all page sections without stale remnants
- forecast history preserves values as originally issued
- observed activity and predicted risk are visually distinct
- driver explanations and data provenance are available
- recommended actions link to the corresponding alert where one exists

## Phase 5 — Alerts & Actions

### User outcome

The user can review an alert, document a decision, assign an action, and track resolution.

### Components

- workflow summary cards
- filterable and sortable alerts table
- alert detail drawer/full-screen mobile panel
- review-decision form
- recommended action checklist
- responsible stakeholder, due date, priority, and status fields
- notes and audit timeline

### Backend work

- implement alert list and detail endpoints
- implement optimistic-concurrency or version checks for updates
- implement action create/update endpoints
- implement immutable audit events
- validate permitted status transitions
- create alerts idempotently from forecast runs

### Acceptance criteria

- duplicate alerts are not created when a forecast run is reprocessed
- invalid workflow transitions are rejected
- all updates create audit records
- table filtering works without losing current query state
- review and action forms provide validation and failure feedback
- drawers do not exceed the viewport or hide required actions

## Phase 6 — Model and Data Integration

### Tasks

- create an adapter for existing model artifacts and forecast CSV outputs
- define a canonical forecast schema
- enforce feature order, preprocessing version, and model version
- prohibit current or future target information from forecast inputs
- store issue date, data cutoff, target month, and model run ID
- preserve raw probabilities before alert categorization
- implement approved threshold policy as versioned configuration
- import or generate state-level driver summaries
- implement data-completeness checks
- create a safe failure mode when inputs are incomplete

### Canonical forecast fields

```text
forecast_id
model_run_id
state_code
state_name
issue_date
data_cutoff
target_month
forecast_horizon
current_activity_status
forecast_type
risk_probability
alert_level
threshold_policy_version
model_version
data_quality_status
created_at
```

### Acceptance criteria

- API results reconcile with source prediction artifacts
- repeated imports are idempotent
- model failures do not overwrite the latest valid forecast
- forecast history is immutable
- threshold changes create a new version rather than rewriting past alerts

## Phase 7 — Testing and Presentation Quality

### Functional testing

- API unit and integration tests
- forecast import tests
- alert-transition tests
- state/GeoJSON reconciliation tests
- frontend component and interaction tests
- end-to-end tests for the four-page workflow

### Visual testing

Test at minimum:

- 320 x 568
- 375 x 812
- 768 x 1024
- 1024 x 768
- 1366 x 768
- 1440 x 900
- 1920 x 1080

Check:

- horizontal overflow
- clipped menus and drawers
- card alignment
- excessive unused width
- table readability
- map controls
- chart labels
- focus visibility
- loading layout shift
- print output

### Accessibility testing

- keyboard-only navigation
- automated WCAG checks
- colour-contrast checks
- screen-reader landmarks and names
- form-error announcements
- reduced-motion behaviour

### Performance targets

- production CSS is compiled and purged
- images use appropriate dimensions and compression
- GeoJSON is simplified without breaking state boundaries
- noncritical libraries load only on pages that need them
- initial dashboard remains usable on a moderate mobile connection

### Exit criteria

- no critical functional or accessibility defects
- no unexplained discrepancy between UI and API values
- all four pages satisfy acceptance criteria
- presentation review approves desktop and mobile layouts

## Phase 8 — Deployment

### Tasks

- confirm hosting topology and domain
- create production environment configuration
- provision database and migrations
- configure HTTPS and CORS
- deploy frontend and backend
- configure health checks and logs
- configure backups
- import an approved initial forecast snapshot
- perform production smoke tests
- document deployment and rollback
- provide administrator and user handover notes

### Deployment acceptance criteria

- HTTPS is enforced
- health checks pass
- secrets are not committed or exposed to the browser
- production uses compiled assets
- API errors are logged without exposing sensitive information
- a rollback has been tested or documented precisely
- displayed model/data versions match the deployed artifacts

## Phase 9 — Post-MVP Enhancements

Implement only after the core workflow is stable:

1. Reports and approval workflow
2. Dedicated Forecast History
3. Data Management
4. Model Monitoring
5. Settings and Administration
6. Authentication and role-based permissions, if not required earlier by deployment policy
7. Notifications and external integrations
8. Rainfall, WASH, population, and surface-water map overlays
9. Multi-horizon forecasts
10. More advanced spatial and transition models

## Milestones

| Milestone | Deliverable |
|---|---|
| M1 | Discovery record, data contract, and approved component inventory |
| M2 | Responsive application shell and FastAPI foundation |
| M3 | Dashboard connected to validated data |
| M4 | Interactive Risk Map and state reconciliation |
| M5 | State Profile and forecast explanation |
| M6 | Auditable Alerts & Actions workflow |
| M7 | Integrated models, tests, accessibility, and visual QA |
| M8 | Deployed MVP and handover documentation |

## Definition of Done

The MVP is complete when an authorized user can:

1. open the Dashboard and identify the active forecast period;
2. inspect elevated-risk states on the Risk Map;
3. open a State Profile and understand the forecast context;
4. review an alert and document a decision;
5. assign and update a preparedness action;
6. trace the forecast, model version, threshold version, and audit history;
7. use the complete workflow on desktop, tablet, and mobile without broken alignment;
8. distinguish forecasts from confirmed surveillance observations;
9. encounter clear handling for loading, empty, stale, missing, and error states; and
10. access a deployed HTTPS application with documented operational procedures.

## Immediate Next Step

Collect the generated UI reference images and inspect the existing website code and hosting configuration. Then complete Phase 0 before scaffolding the application so the visual implementation, data contract, and deployment topology are aligned from the start.
