from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import pdfplumber

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "ncdc" / "cholera_sitreps"
DEFAULT_BOUNDARIES = PROJECT_ROOT / "data" / "boundaries" / "geoBoundaries-NGA-ADM1" / "geoBoundaries-NGA-ADM1.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_data" / "ncdc"
FILENAME_PATTERN = re.compile(r"_(\d{2})(\d{2})(\d{2})_(\d+)\.pdf$", re.IGNORECASE)
SPECIAL_REPORT_METADATA = {
    "Cholera Situation Report_2022_EpiWeeks18-21.pdf": {
        "report_date": date(2022, 5, 29),
        "year": 2022,
        "month": 5,
        "epi_week": 21,
    },
}
SUPPLEMENTAL_WEEKLY_REPORTS = {
    "An update of Cholera outbreak in Nigeria_250621_26.pdf": {
        "source_url": "https://ncdc.gov.ng/reports/weekly/2021/6/23",
        "state_alias_counts": {"kano": 175, "kwara": 7, "plateau": 188, "yobe": 6},
    },
    "An update of Cholera outbreak in Nigeria_090721_28.pdf": {
        "source_url": "https://ncdc.gov.ng/reports/weekly/2021/7/28",
        "state_alias_counts": {"bauchi": 165, "borno": 22, "enugu": 90, "fct": 55, "kaduna": 57, "kebbi": 91, "kogi": 12, "kwara": 1, "plateau": 41},
    },
    "An update of Cholera outbreak in Nigeria_300721_31.pdf": {
        "source_url": "https://ncdc.gov.ng/reports/weekly/2021/7/29",
        "state_alias_counts": {"bauchi": 924, "fct": 76, "kaduna": 117, "kano": 49, "kebbi": 253, "plateau": 135},
    },
}
MANUAL_WEEKLY_STATE_OVERRIDES = {
    "An update of Cholera outbreak in Nigeria_100918_37.pdf": {
        "state_counts": {
            "Zamfara": 588,
            "Katsina": 377,
            "Borno": 280,
            "Adamawa": 55,
            "Kano": 6,
        },
        "reason": (
            "The week-36 narrative lists Borno as 388, which makes the state "
            "sum 1,414, while Table 1 lists Borno as 280 and totals 1,306. "
            "The table value is used because it reconciles exactly to the "
            "declared national weekly total of 1,306."
        ),
    },
}

STATE_ALIASES = {
    "abia": "Abia",
    "abujafederalcapitalterritory": "Abuja Federal Capital Territory",
    "adamawa": "Adamawa",
    "akwaibom": "Akwa Ibom",
    "akwa-ibom": "Akwa Ibom",
    "anambra": "Anambra",
    "bauchi": "Bauchi",
    "bayelsa": "Bayelsa",
    "benue": "Benue",
    "borno": "Borno",
    "crossriver": "Cross River",
    "delta": "Delta",
    "ebonyi": "Ebonyi",
    "edo": "Edo",
    "ekiti": "Ekiti",
    "enugu": "Enugu",
    "fct": "Abuja Federal Capital Territory",
    "gombe": "Gombe",
    "imo": "Imo",
    "jigawa": "Jigawa",
    "kaduna": "Kaduna",
    "kano": "Kano",
    "katsina": "Katsina",
    "kebbi": "Kebbi",
    "kogi": "Kogi",
    "kwara": "Kwara",
    "lagos": "Lagos",
    "nasarawa": "Nasarawa",
    "niger": "Niger",
    "ogun": "Ogun",
    "ondo": "Ondo",
    "osun": "Osun",
    "oyo": "Oyo",
    "plateau": "Plateau",
    "rivers": "Rivers",
    "sokoto": "Sokoto",
    "taraba": "Taraba",
    "yobe": "Yobe",
    "zamfara": "Zamfara",
}
STOP_MARKERS_MONTHLY = [
    "inthereportingweek",
    "deathswererecorded",
    "therewas",
    "rapiddiagnostictests",
    "stoolculture",
    "nationalmulti-sectoral",
    "cumulativeepisummary",
    "cumulativeepi-summary",
    "figure1",
]
STOP_MARKERS_WEEKLY = [
    "therewas",
    "duringthereportingweek",
    "ofthecasesreported",
    "nonewstate",
    "nationalmulti-sectoral",
    "cumulativeepisummary",
    "cumulativeepi-summary",
    "figure1",
]


@dataclass(frozen=True)
class ReportRecord:
    path: Path
    report_date: date
    year: int
    month: int
    epi_week: int
    compact_text: str
    has_monthly_segment: bool


def load_boundary_lookup(path: Path) -> pd.DataFrame:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for feature in obj["features"]:
        props = feature["properties"]
        rows.append({
            "state": props["shapeName"],
            "state_code": props.get("shapeISO", ""),
            "state_id": props["shapeID"],
        })
    return pd.DataFrame(rows).sort_values("state").reset_index(drop=True)


def compact_page_text(path: Path, max_pages: int = 2) -> str:
    segments: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages[:max_pages]:
            text = page.extract_text() or ""
            if not text.strip():
                words = page.extract_words(use_text_flow=True, keep_blank_chars=False)
                text = " ".join(word["text"] for word in words)
            segments.append(text)
    merged = "\n".join(segments).lower()
    merged = re.sub(r"\s+", "", merged)
    return merged


def parse_filename(path: Path) -> tuple[date, int, int, int]:
    special = SPECIAL_REPORT_METADATA.get(path.name)
    if special:
        return special["report_date"], special["year"], special["month"], special["epi_week"]
    match = FILENAME_PATTERN.search(path.name)
    if not match:
        raise RuntimeError(f"Could not parse date and epi week from filename: {path.name}")
    day, month, year_short, epi_week = match.groups()
    year = 2000 + int(year_short)
    report_date = date(year, int(month), int(day))
    return report_date, year, int(month), int(epi_week)


def build_supplemental_weekly_text(path: Path) -> str:
    report = SUPPLEMENTAL_WEEKLY_REPORTS[path.name]
    entries = ",".join(f"{alias}({count})" for alias, count in report["state_alias_counts"].items())
    return f"inthereportingweek,{entries},therewas"


def collect_reports(input_dir: Path) -> tuple[list[ReportRecord], list[dict[str, str]], list[dict[str, str]]]:
    reports: list[ReportRecord] = []
    skipped_files: list[dict[str, str]] = []
    recovered_files: list[dict[str, str]] = []
    for path in sorted(input_dir.glob("*.pdf")):
        try:
            report_date, year, month, epi_week = parse_filename(path)
            compact_text = compact_page_text(path)
        except Exception as exc:
            if path.name in SUPPLEMENTAL_WEEKLY_REPORTS:
                report_date, year, month, epi_week = parse_filename(path)
                compact_text = build_supplemental_weekly_text(path)
                recovered_files.append({
                    "file": str(path),
                    "recovery_type": "weekly_report_summary",
                    "source_url": SUPPLEMENTAL_WEEKLY_REPORTS[path.name]["source_url"],
                    "original_error_type": type(exc).__name__,
                    "original_message": str(exc),
                })
            else:
                skipped_files.append({
                    "file": str(path),
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                })
                continue
        reports.append(ReportRecord(
            path=path,
            report_date=report_date,
            year=year,
            month=month,
            epi_week=epi_week,
            compact_text=compact_text,
            has_monthly_segment="inthereportingmonth" in compact_text,
        ))
    return reports, skipped_files, recovered_files


def extract_segment(compact_text: str, anchor: str, stop_markers: list[str], window: int = 1200) -> str:
    start = compact_text.find(anchor)
    if start == -1:
        return ""
    segment = compact_text[start:start + window]
    stop_positions = [segment.find(marker) for marker in stop_markers if marker in segment]
    stop_positions = [pos for pos in stop_positions if pos > 0]
    if stop_positions:
        segment = segment[:min(stop_positions)]
    return segment


def split_state_blob(blob: str) -> list[str]:
    cleaned = re.sub(r"^(with|states|state)+", "", blob)
    cleaned = cleaned.strip(",-")
    parts = [part for part in re.split(r",|and", cleaned) if part]
    return parts


def canonical_state(token: str) -> str | None:
    token = token.strip(",-")
    return STATE_ALIASES.get(token)


def parse_grouped_each_reporting(segment: str) -> dict[str, int]:
    results: dict[str, int] = {}
    pattern = re.compile(r"([a-z,-]+?)eachreporting[^()]{0,50}\((\d[\d,]*)\)")
    for match in pattern.finditer(segment):
        count = int(match.group(2).replace(",", ""))
        for token in split_state_blob(match.group(1)):
            state = canonical_state(token)
            if state:
                results[state] = count
    return results


def parse_direct_state_counts(segment: str) -> dict[str, int]:
    results: dict[str, int] = {}
    for alias, state in sorted(STATE_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        # Some NCDC narratives contain a missing closing parenthesis before the
        # next comma (for example, "Lagos (355, Katsina ...").
        pattern = re.compile(
            rf"{re.escape(alias)}\((\d{{1,3}}(?:,\d{{3}})*)(?:\)|,)"
        )
        for match in pattern.finditer(segment):
            start = match.start()
            prefix = segment[max(0, start - 12):start]
            accepted_prefixes = ("and", "with", "state", "states", "-")
            if start == 0 or not segment[start - 1].isalpha() or prefix.endswith(accepted_prefixes):
                results[state] = int(match.group(1).replace(",", ""))
    return results


def parse_state_counts(segment: str) -> dict[str, int]:
    counts = parse_direct_state_counts(segment)
    for state, value in parse_grouped_each_reporting(segment).items():
        counts[state] = value
    # Some reports use prose such as "Taraba state reported 79 suspected
    # cases" rather than parenthesized state totals.
    for alias, state in sorted(STATE_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        match = re.search(
            rf"{re.escape(alias)}(?:state)?reported(\d{{1,3}}(?:,\d{{3}})*)"
            rf"(?:new)?suspectedcases",
            segment,
        )
        if match:
            counts[state] = int(match.group(1).replace(",", ""))
    return counts


def extract_monthly_counts(report: ReportRecord) -> dict[str, int]:
    segment = extract_segment(report.compact_text, "inthereportingmonth", STOP_MARKERS_MONTHLY)
    if not segment:
        return {}
    return parse_state_counts(segment)


def extract_weekly_counts(report: ReportRecord) -> dict[str, int]:
    override = MANUAL_WEEKLY_STATE_OVERRIDES.get(report.path.name)
    if override:
        return dict(override["state_counts"])
    document_week = extract_document_epi_week(report)
    candidates = [
        extract_segment(report.compact_text, "inthereportingweek", STOP_MARKERS_WEEKLY),
        extract_segment(report.compact_text, f"inweek{document_week}", STOP_MARKERS_WEEKLY),
        # Newer monthly-format sitreps place state counts in a "Week X
        # Highlight" block and end that block at "In the reporting month".
        extract_segment(
            report.compact_text,
            "highlight",
            ["inthereportingmonth", "cumulativeepi-summary", "cumulativeepisummary"],
            window=1800,
        ),
    ]
    for segment in candidates:
        # Older reports continue into laboratory, cumulative, and table text.
        # Restrict parsing to the incident-case state list so later values do
        # not overwrite the current-week values for the same state.
        old_style = re.search(
            r"new(?:suspected)?caseswerereportedfrom[^;§]{0,80}?states[-;:]?"
            r"(.+?)(?:including|with(?:\d+|one|two|three|four|five)[a-z]*new?deaths?|§)",
            segment,
        )
        if old_style:
            counts = parse_state_counts(old_style.group(1))
            if counts:
                return counts
        if "sampleswerecollected" in segment or "samplesweretested" in segment:
            # This is a laboratory-testing bullet, not the incident-case list.
            continue
        counts = parse_state_counts(segment) if segment else {}
        if counts:
            return counts
    return {}


def extract_document_epi_week(report: ReportRecord) -> int:
    """Prefer the epidemiological week printed in the document header."""
    match = re.search(r"epi-?week:?(\d{1,2})", report.compact_text[:1200])
    if not match:
        match = re.search(r"epidemiologicalweek(\d{1,2})", report.compact_text[:1600])
    return int(match.group(1)) if match else report.epi_week


def extract_declared_weekly_total(report: ReportRecord) -> int | None:
    """Extract the national incident-case total from the weekly highlight."""
    segment = extract_segment(
        report.compact_text,
        "highlight",
        ["inthereportingmonth", "cumulativeepi-summary", "cumulativeepisummary"],
        window=1800,
    )
    if not segment:
        segment = extract_segment(report.compact_text, "epi-summary", ["cumulativeepi"], window=1500)
    patterns = [
        r"(\d[\d,]*)new(?:suspected)?caseswerereported",
        r"inweek\d+[^;]{0,100}?(\d[\d,]*)new(?:suspected)?cases",
    ]
    for pattern in patterns:
        match = re.search(pattern, segment)
        if match:
            return int(match.group(1).replace(",", ""))
    return None


def has_explicit_zero_week(report: ReportRecord) -> bool:
    """Detect an explicit statement that the current week had no cases."""
    segment = extract_segment(
        report.compact_text,
        "highlight",
        ["inthereportingmonth", "cumulativeepi-summary", "cumulativeepisummary"],
        window=1200,
    )
    zero_phrases = (
        "noreportedcaseofcholera",
        "nonewcaseofcholera",
        "nonewcasesofcholera",
        "0newcaseswerereported",
        "0newsuspectedcaseswerereported",
    )
    return any(phrase in segment for phrase in zero_phrases)


def build_monthly_state_table(reports: list[ReportRecord], boundaries: pd.DataFrame, skipped_files: list[dict[str, str]], recovered_files: list[dict[str, str]]) -> tuple[pd.DataFrame, dict[str, object]]:
    boundary_states = boundaries["state"].tolist()
    grouped: dict[tuple[int, int], list[ReportRecord]] = defaultdict(list)
    for report in reports:
        grouped[(report.year, report.month)].append(report)

    rows: list[dict[str, object]] = []
    qa_rows: list[dict[str, object]] = []
    missing_groups: list[str] = []

    for (year, month), month_reports in sorted(grouped.items()):
        monthly_reports = [report for report in month_reports if report.has_monthly_segment]
        source_type = "weekly_aggregation"
        source_paths: list[str] = []
        case_counts: dict[str, int] = {}

        if monthly_reports:
            source_type = "monthly_report"
            selected = max(monthly_reports, key=lambda report: report.report_date)
            source_paths = [str(selected.path)]
            case_counts = extract_monthly_counts(selected)
            qa_rows.append({
                "year": year,
                "month": month,
                "source_type": source_type,
                "source_file_count": 1,
                "parsed_state_count": len(case_counts),
                "parsed_total_cases": int(sum(case_counts.values())),
                "source_files": source_paths,
            })
        else:
            source_paths = [str(report.path) for report in sorted(month_reports, key=lambda item: item.report_date)]
            aggregate: dict[str, int] = defaultdict(int)
            for report in sorted(month_reports, key=lambda item: item.report_date):
                weekly_counts = extract_weekly_counts(report)
                for state, value in weekly_counts.items():
                    aggregate[state] += value
            case_counts = dict(aggregate)
            qa_rows.append({
                "year": year,
                "month": month,
                "source_type": source_type,
                "source_file_count": len(source_paths),
                "parsed_state_count": len(case_counts),
                "parsed_total_cases": int(sum(case_counts.values())),
                "source_files": source_paths,
            })

        if not case_counts:
            missing_groups.append(f"{year}-{month:02d}")
            continue

        for state in boundary_states:
            cases = int(case_counts.get(state, 0))
            rows.append({
                "state": state,
                "year": year,
                "month": month,
                "outbreak_binary": int(cases > 0),
                "cholera_cases": cases,
                "ncdc_source_type": source_type,
                "ncdc_source_file_count": len(source_paths),
            })

    output = boundaries.merge(pd.DataFrame(rows), on="state", how="right")
    output = output[[
        "state",
        "state_code",
        "state_id",
        "year",
        "month",
        "outbreak_binary",
        "cholera_cases",
        "ncdc_source_type",
        "ncdc_source_file_count",
    ]].sort_values(["year", "month", "state"]).reset_index(drop=True)

    metadata = {
        "input_dir": str(DEFAULT_INPUT_DIR),
        "boundaries_path": str(DEFAULT_BOUNDARIES),
        "report_count": len(reports),
        "recovered_files": recovered_files,
        "skipped_files": skipped_files,
        "month_count": int(output[["year", "month"]].drop_duplicates().shape[0]),
        "row_count": int(len(output)),
        "source_types": sorted(output["ncdc_source_type"].dropna().unique().tolist()),
        "missing_month_groups": missing_groups,
        "notes": [
            "For months with monthly sitreps, the latest report in the calendar month is parsed from the 'In the reporting month' narrative bullet.",
            "For older weekly sitreps without a monthly narrative bullet, state cases are aggregated from all available 'In the reporting week' bullets within the calendar month.",
            "States not mentioned in the extracted state list for a given month are assigned zero cases for that month.",
            "Three corrupted 2021 PDFs were recovered from equivalent NCDC weekly report web summaries when the original PDF files could not be parsed.",
            "Automated narrative parsing should still be spot-checked manually against source PDFs before final modeling use.",
        ],
        "qa_summary": qa_rows,
    }
    return output, metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compile NCDC cholera sitreps into a Nigeria state-month outcome table.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--boundaries", type=Path, default=DEFAULT_BOUNDARIES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    boundaries = load_boundary_lookup(args.boundaries)
    reports, skipped_files, recovered_files = collect_reports(args.input_dir)
    output, metadata = build_monthly_state_table(reports, boundaries, skipped_files, recovered_files)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "ncdc_cholera_state_month_outcomes.csv"
    metadata_path = args.output_dir / "ncdc_cholera_state_month_outcomes_metadata.json"
    output.to_csv(csv_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Wrote {len(output)} state-month rows to {csv_path}")
    print(f"Wrote metadata to {metadata_path}")


if __name__ == "__main__":
    main()
