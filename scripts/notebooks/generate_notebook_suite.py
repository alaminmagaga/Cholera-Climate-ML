from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


BOOTSTRAP = """from pathlib import Path
import json
import os
import subprocess
import sys


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "README.md").exists() and (candidate / "docs").exists():
            return candidate
    raise RuntimeError("Could not locate project root.")


PROJECT_ROOT = find_project_root()


def run_python_script(relative_path: str, *args: str) -> None:
    script = PROJECT_ROOT / relative_path
    command = [sys.executable, str(script), *args]
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def show_path(relative_path: str) -> Path:
    path = PROJECT_ROOT / relative_path
    print(path)
    return path


def safe_display(obj) -> None:
    try:
        from IPython.display import display
    except Exception:
        print(obj)
        return
    display(obj)


def safe_display_image(relative_path: str) -> None:
    path = PROJECT_ROOT / relative_path
    try:
        from IPython.display import Image, display
    except Exception:
        print(path)
        return
    display(Image(filename=str(path)))
"""


def load_script_text(relative_path: str) -> str:
    text = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
    text = text.replace("\ufeff", "")
    if text.startswith("from __future__ import annotations\n\n"):
        text = text.replace("from __future__ import annotations\n\n", "", 1)
    elif text.startswith("from __future__ import annotations\n"):
        text = text.replace("from __future__ import annotations\n", "", 1)
    return text


def inline_script_cell(relative_path: str) -> dict:
    script_text = load_script_text(relative_path)
    wrapped = f"""__file__ = str(PROJECT_ROOT / r\"{relative_path}\")
sys.argv = [__file__]

{script_text}
"""
    return code_cell(wrapped)


def inline_script_cell_with_args(relative_path: str, args: list[str]) -> dict:
    script_text = load_script_text(relative_path)
    wrapped = f"""__file__ = str(PROJECT_ROOT / r\"{relative_path}\")
sys.argv = [__file__, {", ".join(repr(arg) for arg in args)}]

{script_text}
"""
    return code_cell(wrapped)


def conditional_inline_script_cell(relative_path: str, required_relative_paths: list[str], skip_message: str) -> dict:
    script_text = load_script_text(relative_path)
    required_checks = " and ".join([f'(PROJECT_ROOT / r\"{p}\").exists()' for p in required_relative_paths])
    indented_script = "\n".join(f"    {line}" if line else "" for line in script_text.splitlines())
    wrapped = f"""if {required_checks}:
    __file__ = str(PROJECT_ROOT / r\"{relative_path}\")
    sys.argv = [__file__]

{indented_script}
else:
    print({skip_message!r})
"""
    return code_cell(wrapped)


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.x",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def common_intro(title: str, purpose: str) -> list[dict]:
    return [
        md_cell(f"# {title}\n\n{purpose}"),
        code_cell(BOOTSTRAP),
        code_cell("PROJECT_ROOT"),
    ]


def build_notebooks() -> dict[str, dict]:
    notebooks: dict[str, dict] = {}

    notebooks["00_project_setup.ipynb"] = notebook(
        common_intro(
            "00 Project Setup",
            "This notebook initializes the project context, checks the environment, and defines reusable helpers for the rest of the notebook suite.",
        )
        + [
            md_cell("## Environment Check"),
            code_cell(
                """import platform
print("Python:", sys.version)
print("Platform:", platform.platform())
print("Project root:", PROJECT_ROOT)
print("Notebooks dir:", PROJECT_ROOT / "notebooks")"""
            ),
            md_cell("## Key Project Paths"),
            code_cell(
                """paths = {
    "raw_data": PROJECT_ROOT / "data",
    "docs_outputs": PROJECT_ROOT / "docs" / "research_outputs",
    "visualizations": PROJECT_ROOT / "visualizations",
    "models": PROJECT_ROOT / "Models",
}
for name, path in paths.items():
    print(f"{name}: {path}")"""
            ),
            md_cell("## Suggested Run Order"),
            code_cell(
                """run_order = [
    "00_project_setup.ipynb",
    "01_data_collection_and_inventory.ipynb",
    "02_outcome_data_construction.ipynb",
    "03_predictor_preprocessing.ipynb",
    "04_panel_construction.ipynb",
    "05_eda_and_descriptive_results.ipynb",
    "06_feature_engineering.ipynb",
    "07_model_training_and_tuning.ipynb",
    "08_model_evaluation_and_alerts.ipynb",
    "09_paper_outputs.ipynb",
]
for item in run_order:
    print(item)"""
            ),
        ]
    )

    notebooks["01_data_collection_and_inventory.ipynb"] = notebook(
        common_intro(
            "01 Data Collection and Inventory",
            "This notebook inventories available project data, checks important source and processed files, and documents dataset availability before reconstruction or modeling.",
        )
        + [
            md_cell("## Inventory Core Data Directories"),
            code_cell(
                """inventory_dirs = [
    PROJECT_ROOT / "data",
    PROJECT_ROOT / "docs" / "research_outputs",
    PROJECT_ROOT / "visualizations",
    PROJECT_ROOT / "Models",
]
for directory in inventory_dirs:
    print(f"\\n{directory}")
    if directory.exists():
        for child in sorted(directory.iterdir()):
            print(" -", child.name)
    else:
        print(" - missing")"""
            ),
            md_cell("## Check Key Processed Datasets"),
            code_cell(
                """key_files = [
    "data/processed_data/ncdc/ncdc_cholera_state_month_outcomes.csv",
    "data/processed_data/chirps/chirps_state_month_features.csv",
    "data/processed_data/era5/era5_state_month_features.csv",
    "data/processed_data/jmp/nigeria_state_jmp_wash_features.csv",
    "data/processed_data/poverty/nigeria_state_poverty_indicators.csv",
    "data/processed_data/jrc_gsw/jrc_surface_water_state_features.csv",
    "data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_temporal_features.csv",
]
for relative in key_files:
    path = PROJECT_ROOT / relative
    print(relative, "->", "exists" if path.exists() else "missing")"""
            ),
            md_cell("## Load Dataset Profile"),
            code_cell(
                """import pandas as pd
profile = pd.read_csv(PROJECT_ROOT / "docs/research_outputs/paper_2018_2025/dataset_profile.csv")
profile"""
            ),
        ]
    )

    notebooks["02_outcome_data_construction.ipynb"] = notebook(
        common_intro(
            "02 Outcome Data Construction",
            "This notebook rebuilds the cholera outcome tables from the available scripts and inspects the resulting outcome datasets used in the research.",
        )
        + [
            md_cell("## Rebuild NCDC State-Month Outcomes"),
            inline_script_cell("scripts/data/extract_ncdc_state_month_outcomes.py"),
            md_cell("## Rebuild Extended Historical Cholera Target"),
            conditional_inline_script_cell(
                "scripts/data/build_extended_cholera_target.py",
                ["data/external/cholera_data_drc_nga/Cholera data, DRC & NGA/NGA-Table 1.csv"],
                "Skipping Gina/Charnley extended target rebuild because the external source file is not present in this workspace.",
            ),
            md_cell("## Load Outcome Tables"),
            code_cell(
                """import pandas as pd
ncdc = pd.read_csv(PROJECT_ROOT / "data/processed_data/ncdc/ncdc_cholera_state_month_outcomes.csv")
extended = pd.read_csv(PROJECT_ROOT / "data/processed_data/alternate_cholera/extended_cholera_state_month_target_2015_2025.csv")
print("NCDC rows:", len(ncdc))
print("Extended rows:", len(extended))
ncdc.head()"""
            ),
        ]
    )

    notebooks["03_predictor_preprocessing.ipynb"] = notebook(
        common_intro(
            "03 Predictor Preprocessing",
            "This notebook rebuilds the core predictor tables used in the study, including climate, WASH, poverty, population, and surface-water datasets.",
        )
        + [
            md_cell("## Aggregate CHIRPS Rainfall Features"),
            inline_script_cell("scripts/data/aggregate_chirps_state_month.py"),
            md_cell("## Aggregate ERA5 Climate Features"),
            inline_script_cell("scripts/data/aggregate_era5_state_month.py"),
            md_cell("## Aggregate WorldPop Population Features"),
            inline_script_cell("scripts/data/aggregate_worldpop_population.py"),
            md_cell("## Extract JMP WASH Features"),
            inline_script_cell("scripts/data/extract_jmp_state_features.py"),
            md_cell("## Extract Poverty Features"),
            inline_script_cell("scripts/data/extract_nigeria_state_poverty.py"),
            md_cell("## Summarize Surface Water Features"),
            inline_script_cell("scripts/data/summarize_jrc_surface_water.py"),
            md_cell("## Preview Rebuilt Predictor Outputs"),
            code_cell(
                """import pandas as pd
preview_files = {
    "chirps": "data/processed_data/chirps/chirps_state_month_features.csv",
    "era5": "data/processed_data/era5/era5_state_month_features.csv",
    "jmp": "data/processed_data/jmp/nigeria_state_jmp_wash_features.csv",
    "poverty": "data/processed_data/poverty/nigeria_state_poverty_indicators.csv",
    "worldpop": "data/processed_data/worldpop/worldpop_population_2025_adm1.csv",
    "jrc": "data/processed_data/jrc_gsw/jrc_surface_water_state_features.csv",
}
for name, relative in preview_files.items():
    df = pd.read_csv(PROJECT_ROOT / relative)
    print(f"\\n{name}: {df.shape}")
    safe_display(df.head())"""
            ),
        ]
    )

    notebooks["04_panel_construction.ipynb"] = notebook(
        common_intro(
            "04 Panel Construction",
            "This notebook rebuilds the merged panel datasets and forecast-ready modeling tables used in the paper.",
        )
        + [
            md_cell("## Build Final Modeling Dataset"),
            inline_script_cell("scripts/data/build_final_modeling_dataset.py"),
            md_cell("## Prepare Primary Modeling Dataset"),
            inline_script_cell("scripts/data/prepare_primary_modeling_dataset.py"),
            md_cell("## Export Reliable Modeling Subset"),
            inline_script_cell_with_args(
                "scripts/data/export_reliable_modeling_subset.py",
                ["--min-year", "2021", "--max-year", "2025", "--tag", "reliable_2021_2025"],
            ),
            md_cell("## Inspect Final Panel"),
            code_cell(
                """import pandas as pd
panel = pd.read_csv(PROJECT_ROOT / "data/processed_data/final/cholera_modeling_dataset_primary_2018_2025.csv")
forecast_ready = pd.read_csv(PROJECT_ROOT / "data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_forecast_ready.csv")
print("Primary panel:", panel.shape)
print("Forecast-ready:", forecast_ready.shape)
panel.head()"""
            ),
        ]
    )

    notebooks["05_eda_and_descriptive_results.ipynb"] = notebook(
        common_intro(
            "05 EDA and Descriptive Results",
            "This notebook regenerates the paper EDA and descriptive evidence directly from the implementation code, then inspects the resulting outputs and figures.",
        )
        + [
            md_cell("## Rebuild Paper EDA and Evidence Pack"),
            inline_script_cell("pipeline/build_paper_research_evidence.py"),
            md_cell("## Load Core Descriptive Tables"),
            code_cell(
                """import pandas as pd
tables = {
    "dataset_profile": "docs/research_outputs/paper_2018_2025/dataset_profile.csv",
    "state_burden": "docs/research_outputs/paper_2018_2025/state_burden_summary.csv",
    "year_burden": "docs/research_outputs/paper_2018_2025/year_burden_summary.csv",
    "month_seasonality": "docs/research_outputs/paper_2018_2025/month_seasonality_summary.csv",
    "region_summary": "docs/research_outputs/paper_2018_2025/region_summary.csv",
    "severity_summary": "docs/research_outputs/paper_2018_2025/severity_summary.csv",
}
loaded = {name: pd.read_csv(PROJECT_ROOT / relative) for name, relative in tables.items()}
for name, df in loaded.items():
    print(f"\\n{name}: {df.shape}")
    safe_display(df.head(10))"""
            ),
            md_cell("## Load Comparative Tables"),
            code_cell(
                """comparisons = {
    "outbreak_vs_non_outbreak": "docs/research_outputs/paper_2018_2025/outbreak_vs_non_outbreak_comparison.csv",
    "high_vs_low_risk": "docs/research_outputs/paper_2018_2025/high_vs_low_risk_state_comparison.csv",
    "early_vs_late": "docs/research_outputs/paper_2018_2025/early_vs_late_period_comparison.csv",
}
comparison_frames = {name: pd.read_csv(PROJECT_ROOT / relative) for name, relative in comparisons.items()}
for name, df in comparison_frames.items():
    print(f"\\n{name}: {df.shape}")
    safe_display(df.head(15))"""
            ),
            md_cell("## Display Core Paper Figures"),
            code_cell(
                """figure_paths = [
    "visualizations/paper_2018_2025/state_outbreak_rate_top20.png",
    "visualizations/paper_2018_2025/year_burden_and_outbreak_rate.png",
    "visualizations/paper_2018_2025/seasonality_outbreak_rate_and_severity.png",
    "visualizations/paper_2018_2025/region_month_outbreak_heatmap.png",
    "visualizations/paper_2018_2025/outbreak_vs_non_outbreak_differences.png",
    "visualizations/paper_2018_2025/high_vs_low_risk_profiles.png",
]
for relative in figure_paths:
    safe_display_image(relative)"""
            ),
        ]
    )

    notebooks["06_feature_engineering.ipynb"] = notebook(
        common_intro(
            "06 Feature Engineering",
            "This notebook runs the temporal feature-engineering implementation directly in notebook cells and inspects the generated lagged, rolling, and interaction features.",
        )
        + [
            md_cell("## Run Temporal Feature Engineering"),
            inline_script_cell("feature_engineering/build_primary_temporal_features.py"),
            md_cell("## Inspect Temporal Feature Dataset"),
            code_cell(
                """import pandas as pd
features = pd.read_csv(PROJECT_ROOT / "data/processed_data/final/cholera_modeling_dataset_primary_2018_2025_temporal_features.csv")
print(features.shape)
selected = [
    "state", "year", "month", "outbreak_binary", "outbreak_binary_t_plus_1",
    "lag1_outbreak", "lag2_outbreak", "rolling_3m_outbreak_sum",
    "lag1_cases_log1p", "rolling_3m_cases_log1p",
    "rainfall_x_poverty", "humidity_x_surface_water", "poor_wash_index"
]
features[selected].head(15)"""
            ),
        ]
    )

    notebooks["07_model_training_and_tuning.ipynb"] = notebook(
        common_intro(
            "07 Model Training and Tuning",
            "This notebook embeds the advanced, optimized, and ensemble training implementations directly in notebook cells, including hyperparameter tuning, CV, class-balance handling, stacking, and blending.",
        )
        + [
            md_cell("## Run Advanced Modeling"),
            inline_script_cell("modeling/train_primary_advanced_models.py"),
            md_cell("## Run Optimized Modeling"),
            inline_script_cell("modeling/train_primary_optimized_models.py"),
            md_cell("## Run Ensemble Modeling"),
            inline_script_cell("modeling/train_primary_ensemble_models.py"),
            md_cell("## Load Final Ensemble Comparison"),
            code_cell(
                """import pandas as pd
ensemble = pd.read_csv(PROJECT_ROOT / "modeling/primary_2018_2025_ensemble/ensemble_model_comparison.csv")
ensemble"""
            ),
            md_cell("## Load Best Config Summary"),
            code_cell(
                """best_configs = pd.read_csv(PROJECT_ROOT / "modeling/primary_2018_2025_ensemble/ensemble_best_config_summary.csv")
best_configs.head(15)"""
            ),
        ]
    )

    notebooks["08_model_evaluation_and_alerts.ipynb"] = notebook(
        common_intro(
            "08 Model Evaluation and Alerts",
            "This notebook rebuilds the paper-ready model comparison table in notebook cells and then inspects the final evaluation and alert outputs.",
        )
        + [
            md_cell("## Build Paper Model Comparison Table"),
            inline_script_cell("pipeline/build_paper_model_comparison_table.py"),
            md_cell("## Load Final Model Comparison Table"),
            code_cell(
                """import pandas as pd
paper_table = pd.read_csv(PROJECT_ROOT / "docs/research_outputs/paper_2018_2025/model_performance_comparison_table.csv")
paper_table"""
            ),
            md_cell("## Load Alert Outputs"),
            code_cell(
                """alerts = pd.read_csv(PROJECT_ROOT / "docs/research_outputs/paper_2018_2025/latest_alert_report.csv")
alert_summary = pd.read_csv(PROJECT_ROOT / "docs/research_outputs/paper_2018_2025/alert_category_summary.csv")
safe_display(alert_summary)
safe_display(alerts.head(20))"""
            ),
            md_cell("## Display Alert Figure"),
            code_cell(
                """safe_display_image("visualizations/paper_2018_2025/latest_alerts_top20.png")"""
            ),
        ]
    )

    notebooks["09_paper_outputs.ipynb"] = notebook(
        common_intro(
            "09 Paper Outputs",
            "This notebook regenerates the paper evidence outputs and loads the main markdown files used for manuscript drafting and AI-assisted writing.",
        )
        + [
            md_cell("## Rebuild Paper Evidence Outputs"),
            inline_script_cell("pipeline/build_paper_research_evidence.py"),
            inline_script_cell("pipeline/build_paper_model_comparison_table.py"),
            md_cell("## Load Main Paper Writing Files"),
            code_cell(
                """paper_files = [
    "docs/research_outputs/paper_2018_2025/comprehensive_paper_report_input.md",
    "docs/research_outputs/paper_2018_2025/paper_generator_input.md",
    "docs/research_outputs/paper_2018_2025/prompt_for_ai_paper_generator.md",
]
for relative in paper_files:
    path = PROJECT_ROOT / relative
    print(f"\\n--- {path.name} ---\\n")
    print(path.read_text(encoding="utf-8")[:4000])"""
            ),
            md_cell("## Question and Objective Folder Overview"),
            code_cell(
                """for relative in [
    "docs/research_outputs/paper_2018_2025/research_questions",
    "docs/research_outputs/paper_2018_2025/sub_questions",
    "docs/research_outputs/paper_2018_2025/objectives",
]:
    path = PROJECT_ROOT / relative
    print(f"\\n{path}")
    for child in sorted(path.iterdir()):
        print(" -", child.name)"""
            ),
        ]
    )

    return notebooks


def write_readme() -> None:
    readme = """# Notebook Suite

This folder contains a notebook-first version of the research workflow.

## Recommended Run Order

1. `00_project_setup.ipynb`
2. `01_data_collection_and_inventory.ipynb`
3. `02_outcome_data_construction.ipynb`
4. `03_predictor_preprocessing.ipynb`
5. `04_panel_construction.ipynb`
6. `05_eda_and_descriptive_results.ipynb`
7. `06_feature_engineering.ipynb`
8. `07_model_training_and_tuning.ipynb`
9. `08_model_evaluation_and_alerts.ipynb`
10. `09_paper_outputs.ipynb`

## Design Choice

The notebooks are a notebook-first interface over the existing research pipeline. They are intentionally split by stage so the work stays reproducible and easier to debug than a single giant notebook.
"""
    (NOTEBOOKS_DIR / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, payload in build_notebooks().items():
        (NOTEBOOKS_DIR / filename).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_readme()
    print(f"Wrote notebook suite to {NOTEBOOKS_DIR}")


if __name__ == "__main__":
    main()
