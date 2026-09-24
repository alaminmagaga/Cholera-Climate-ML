# NCDC State-Week Surveillance Dataset

This directory contains an auditable, preliminary state-week reconstruction from
the locally archived Nigeria Centre for Disease Control and Prevention (NCDC)
cholera situation reports.

## Files

- `ncdc_cholera_state_week_surveillance.csv`: canonical state-week panel for
  reports whose state-level reporting-week narrative was parsed successfully.
- `ncdc_weekly_report_audit.csv`: one row per source report, including parse
  status, report date, epidemiological week, calendar offset, duplicate-week
  status, and extracted totals.
- `ncdc_weekly_surveillance_metadata.json`: provenance, counts, recovery details,
  and known limitations.

## Interpretation

`cholera_cases_reported` represents cases identified in the report's
reporting-week narrative. It is not a model prediction. A state with no extracted
case count in a successfully parsed report is assigned zero, but that assumption
is exposed through `unmentioned_state_assumed_zero=1`. Contributors should test
the sensitivity of results to excluding or down-weighting those rows.

An unparseable report is treated as missing surveillance data. It is never
converted into 37 zero-case state observations.

Reports explicitly stating that no cholera case was reported are represented as
verified zero-case weeks and labelled `weekly_parse_type=explicit_zero`.
Occasional NCDC narratives contain a small inconsistency between the declared
national total and the sum of listed state values. A week is retained as
`minor_source_discrepancy` only when the difference is at most five cases and at
most 1% of the declared total. This field should be used in sensitivity analyses.

Source-specific manual corrections are never silent. They are declared in
`MANUAL_WEEKLY_STATE_OVERRIDES`, copied into the generated metadata, and flagged
in the report audit. The current override resolves the 2018 week-36 Borno value
using Table 1 because the table reconciles to the report's national weekly total.

`report_to_iso_week_end_days` is the report date minus the Sunday of the
corresponding ISO week. It is retained only as a calendar diagnostic and may be
negative. It must not be interpreted as reporting delay until the NCDC week and
publication-date conventions have been manually verified.

## Rebuild

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\data\build_ncdc_weekly_surveillance.py
```

## Publication status

This dataset is suitable for extraction development and sensitivity analyses.
Before it is used as the primary publication target, a second reviewer should
manually verify every parsed week against its source PDF, resolve assumed-zero
semantics, and document adjudication decisions. Deaths and affected-LGA counts
have not yet been extracted.

The current automated pass processes 93 reports representing 91 distinct
epidemiological weeks. The exact accepted and pending counts are recorded in the
generated metadata and audit files; contributors should use those generated
values rather than copying potentially stale counts from this README.
Eleven document-header week values differed from their filename suffix and were
corrected using the value printed inside the report.
