from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd

import extract_ncdc_state_month_outcomes as ncdc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "ncdc" / "cholera_sitreps"
DEFAULT_BOUNDARIES = (
    PROJECT_ROOT
    / "data"
    / "boundaries"
    / "geoBoundaries-NGA-ADM1"
    / "geoBoundaries-NGA-ADM1.geojson"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_data" / "ncdc_weekly"


def assess_total_check(
    parsed_total: int, declared_total: int | None, explicit_zero: bool
) -> tuple[str, bool]:
    if explicit_zero and parsed_total == 0:
        return "explicit_zero", True
    if declared_total is None:
        return "declared_total_unavailable", True
    discrepancy = abs(parsed_total - declared_total)
    if discrepancy == 0:
        return "exact_match", True
    if declared_total > 0 and discrepancy <= 5 and discrepancy / declared_total <= 0.01:
        return "minor_source_discrepancy", True
    return "material_mismatch", False


def iso_week_dates(year: int, week: int) -> tuple[date | None, date | None]:
    """Return ISO Monday/Sunday dates, or missing dates for invalid week labels."""
    try:
        return date.fromisocalendar(year, week, 1), date.fromisocalendar(year, week, 7)
    except ValueError:
        return None, None


def build_weekly_tables(
    reports: list[ncdc.ReportRecord],
    boundaries: pd.DataFrame,
    skipped_files: list[dict[str, str]],
    recovered_files: list[dict[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    recovered_names = {Path(item["file"]).name for item in recovered_files}
    effective_weeks = {report.path: ncdc.extract_document_epi_week(report) for report in reports}
    key_counts = Counter((report.year, effective_weeks[report.path]) for report in reports)

    # When more than one report represents the same epidemiological week, use the
    # latest publication. Earlier versions remain visible in the report audit.
    selected: dict[tuple[int, int], ncdc.ReportRecord] = {}
    for report in reports:
        key = (report.year, effective_weeks[report.path])
        if key not in selected or report.report_date > selected[key].report_date:
            selected[key] = report

    audit_rows: list[dict[str, object]] = []
    parsed_by_path: dict[Path, dict[str, int]] = {}
    for report in reports:
        counts = ncdc.extract_weekly_counts(report)
        explicit_zero = ncdc.has_explicit_zero_week(report)
        if explicit_zero:
            # Other sections of the same PDF may contain monthly or cumulative
            # state counts; they must not override an explicit current-week zero.
            counts = {}
        parsed_by_path[report.path] = counts
        effective_week = effective_weeks[report.path]
        week_start, week_end = iso_week_dates(report.year, effective_week)
        declared_total = ncdc.extract_declared_weekly_total(report)
        total_status, total_accepted = assess_total_check(
            sum(counts.values()), declared_total, explicit_zero
        )
        parse_success = bool(counts) or explicit_zero
        audit_rows.append(
            {
                "source_file": report.path.name,
                "report_date": report.report_date.isoformat(),
                "epi_year": report.year,
                "epi_week": effective_week,
                "filename_epi_week": report.epi_week,
                "document_week_differs_from_filename": int(effective_week != report.epi_week),
                "week_start": week_start.isoformat() if week_start else None,
                "week_end": week_end.isoformat() if week_end else None,
                "report_to_iso_week_end_days": (
                    (report.report_date - week_end).days if week_end else None
                ),
                "weekly_parse_success": int(parse_success),
                "weekly_parse_type": "explicit_zero" if explicit_zero else ("state_counts" if counts else "unparsed"),
                "parsed_state_count": len(counts),
                "parsed_total_cases": int(sum(counts.values())),
                "declared_national_weekly_cases": declared_total,
                "parsed_total_matches_declared": int(
                    declared_total is None or declared_total == sum(counts.values())
                ),
                "national_total_discrepancy_cases": (
                    abs(sum(counts.values()) - declared_total)
                    if declared_total is not None
                    else None
                ),
                "total_check_status": total_status,
                "canonical_total_check_pass": int(total_accepted),
                "has_monthly_segment": int(report.has_monthly_segment),
                "recovered_from_web_summary": int(report.path.name in recovered_names),
                "manual_state_count_override": int(
                    report.path.name in ncdc.MANUAL_WEEKLY_STATE_OVERRIDES
                ),
                "duplicate_epi_week_report_count": key_counts[(report.year, effective_week)],
                "selected_for_canonical_week": int(
                    selected[(report.year, effective_week)].path == report.path
                ),
            }
        )

    rows: list[dict[str, object]] = []
    for (year, week), report in sorted(selected.items()):
        counts = parsed_by_path[report.path]
        declared_total = ncdc.extract_declared_weekly_total(report)
        explicit_zero = ncdc.has_explicit_zero_week(report)
        _, total_accepted = assess_total_check(
            sum(counts.values()), declared_total, explicit_zero
        )
        if (not counts and not explicit_zero) or not total_accepted:
            # An unparsed report is unknown, not a zero-incidence week.
            continue
        week_start, week_end = iso_week_dates(year, week)
        for boundary in boundaries.itertuples(index=False):
            mentioned = boundary.state in counts
            cases = int(counts.get(boundary.state, 0))
            rows.append(
                {
                    "state": boundary.state,
                    "state_code": boundary.state_code,
                    "state_id": boundary.state_id,
                    "epi_year": year,
                    "epi_week": week,
                    "week_start": week_start.isoformat() if week_start else None,
                    "week_end": week_end.isoformat() if week_end else None,
                    "report_date": report.report_date.isoformat(),
                    "report_to_iso_week_end_days": (
                        (report.report_date - week_end).days if week_end else None
                    ),
                    "cholera_cases_reported": cases,
                    "outbreak_binary": int(cases > 0),
                    "state_explicitly_mentioned": int(mentioned),
                    "unmentioned_state_assumed_zero": int(not mentioned),
                    "parsed_state_count_in_report": len(counts),
                    "parsed_total_cases_in_report": int(sum(counts.values())),
                    "source_file": report.path.name,
                    "source_recovered_from_web_summary": int(
                        report.path.name in recovered_names
                    ),
                    "weekly_parse_type": "explicit_zero" if explicit_zero else "state_counts",
                    "national_total_check_status": assess_total_check(
                        sum(counts.values()), declared_total, explicit_zero
                    )[0],
                }
            )

    weekly = pd.DataFrame(rows).sort_values(
        ["epi_year", "epi_week", "state"]
    ).reset_index(drop=True)
    audit = pd.DataFrame(audit_rows).sort_values(
        ["epi_year", "epi_week", "report_date", "source_file"]
    ).reset_index(drop=True)

    usable = audit[
        (audit["selected_for_canonical_week"] == 1)
        & (audit["weekly_parse_success"] == 1)
        & (audit["canonical_total_check_pass"] == 1)
    ]
    metadata = {
        "input_directory": str(DEFAULT_INPUT_DIR),
        "boundary_file": str(DEFAULT_BOUNDARIES),
        "report_file_count": len(reports),
        "unique_epi_week_count": len(selected),
        "usable_parsed_week_count": int(len(usable)),
        "canonical_state_week_row_count": int(len(weekly)),
        "state_count": int(boundaries["state"].nunique()),
        "year_range": [int(audit["epi_year"].min()), int(audit["epi_year"].max())],
        "skipped_files": skipped_files,
        "recovered_files": recovered_files,
        "manual_weekly_state_overrides": ncdc.MANUAL_WEEKLY_STATE_OVERRIDES,
        "important_limitations": [
            "The narrative parser extracts incident state counts from the reporting-week bullet; all values require spot-checking before publication use.",
            "A state absent from a successfully parsed state list is retained as an assumed zero and is explicitly flagged, because absence may reflect reporting or narrative-selection practices.",
            "Reports with no parsable weekly state counts are excluded from the canonical state-week target rather than converted to zero-incidence weeks.",
            "Reports whose parsed state counts disagree with an explicitly declared national weekly total are excluded from the canonical table pending adjudication.",
            "A discrepancy is classified as minor and retained only when it is no more than five cases and no more than one percent of the declared national total; the status remains exposed for sensitivity analysis.",
            "A report that explicitly states that no cholera case was reported is retained as an explicit-zero week even though its state-count dictionary is empty.",
            "The epidemiological week printed in the PDF header takes precedence over the filename suffix; disagreements are recorded in the audit.",
            "When multiple files represent the same epidemiological week, the latest report date is selected and every version remains documented in the report audit.",
            "The report-to-ISO-week-end offset is a calendar diagnostic, not a reporting-delay measure; NCDC week definitions and event/report dates require manual verification.",
            "Deaths and affected-LGA counts are not yet extracted and must not be inferred from the case table.",
        ],
    }
    return weekly, audit, metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build an auditable NCDC state-week cholera surveillance table."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--boundaries", type=Path, default=DEFAULT_BOUNDARIES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    boundaries = ncdc.load_boundary_lookup(args.boundaries)
    reports, skipped, recovered = ncdc.collect_reports(args.input_dir)
    weekly, audit, metadata = build_weekly_tables(
        reports, boundaries, skipped, recovered
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    weekly_path = args.output_dir / "ncdc_cholera_state_week_surveillance.csv"
    audit_path = args.output_dir / "ncdc_weekly_report_audit.csv"
    metadata_path = args.output_dir / "ncdc_weekly_surveillance_metadata.json"
    weekly.to_csv(weekly_path, index=False)
    audit.to_csv(audit_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Wrote {len(weekly)} state-week rows to {weekly_path}")
    print(f"Wrote {len(audit)} report audit rows to {audit_path}")
    print(f"Wrote metadata to {metadata_path}")


if __name__ == "__main__":
    main()
