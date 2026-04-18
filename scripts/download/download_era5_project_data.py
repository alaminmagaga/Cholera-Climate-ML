from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

CDS_URL = "https://cds.climate.copernicus.eu/api"
DEFAULT_AREA = [14.0, 2.7, 4.0, 14.7]
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "Raw data" / "era5"
MONTHLY_DATASET = "reanalysis-era5-single-levels-monthly-means"
DAILY_DATASET = "derived-era5-single-levels-daily-statistics"
MONTHLY_VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
]
DAILY_MAX_VARIABLE = "2m_temperature"


def ensure_cdsapi():
    try:
        import cdsapi  # type: ignore
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "cdsapi"])
        import cdsapi  # type: ignore
    return cdsapi


def build_client(cdsapi_module):
    token = os.getenv("CDS_TOKEN", "").strip()
    uid = os.getenv("CDS_UID", "").strip()
    apikey = os.getenv("CDS_APIKEY", "").strip()

    if token and ":" not in token:
        key = token
    elif uid and apikey:
        key = f"{uid}:{apikey}"
    else:
        raise RuntimeError("Set CDS_TOKEN, or CDS_UID and CDS_APIKEY.")

    return cdsapi_module.Client(url=CDS_URL, key=key, quiet=False)


def year_list(start_year: int, end_year: int) -> list[str]:
    return [str(year) for year in range(start_year, end_year + 1)]


def month_list() -> list[str]:
    return [f"{month:02d}" for month in range(1, 13)]


def day_list() -> list[str]:
    return [f"{day:02d}" for day in range(1, 32)]


def retrieve_if_missing(client, dataset: str, request: dict, output_path: pathlib.Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        print(f"Skipping existing file: {output_path}")
        return

    print(f"Downloading to {output_path} ...")
    client.retrieve(dataset, request, str(output_path))


def build_monthly_request(variable: str, years: list[str], area: list[float], test_mode: bool) -> dict:
    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": [variable],
        "year": years,
        "month": month_list(),
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": area,
    }
    if test_mode:
        request["year"] = [years[-1]]
        request["month"] = ["01"]
    return request


def build_daily_max_request(year: str, area: list[float], test_mode: bool) -> dict:
    request = {
        "product_type": "reanalysis",
        "variable": [DAILY_MAX_VARIABLE],
        "year": [year],
        "month": month_list(),
        "day": day_list(),
        "daily_statistic": "daily_maximum",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "data_format": "netcdf",
        "area": area,
    }
    if test_mode:
        request["month"] = ["01"]
        request["day"] = ["01", "02", "03"]
    return request


def main() -> None:
    parser = argparse.ArgumentParser(description="Download project-specific ERA5 data for Nigeria.")
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--monthly-only", action="store_true")
    parser.add_argument("--daily-only", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if args.monthly_only and args.daily_only:
        raise RuntimeError("Choose only one of --monthly-only or --daily-only.")

    cdsapi_module = ensure_cdsapi()
    client = build_client(cdsapi_module)
    years = year_list(args.start_year, args.end_year)

    monthly_dir = args.output_dir / "monthly_means"
    daily_dir = args.output_dir / "daily_max"
    suffix = "test" if args.test else f"{args.start_year}_{args.end_year}"

    if not args.daily_only:
        for variable in MONTHLY_VARIABLES:
            output_file = monthly_dir / f"era5_monthly_nigeria_{variable}_{suffix}.nc"
            request = build_monthly_request(variable, years, DEFAULT_AREA, args.test)
            retrieve_if_missing(client, MONTHLY_DATASET, request, output_file)

    if not args.monthly_only:
        for year in years:
            year_suffix = "test" if args.test else year
            daily_output = daily_dir / f"era5_dailymax_nigeria_{DAILY_MAX_VARIABLE}_{year_suffix}.nc"
            daily_request = build_daily_max_request(year, DEFAULT_AREA, args.test)
            retrieve_if_missing(client, DAILY_DATASET, daily_request, daily_output)
            if args.test:
                break

    print("ERA5 download workflow completed.")


if __name__ == "__main__":
    main()

