from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import types
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
DEFAULT_NOTEBOOKS = [
    "05_eda_and_descriptive_results.ipynb",
    "06_feature_engineering.ipynb",
    "07_model_training_and_tuning.ipynb",
    "08_model_evaluation_and_alerts.ipynb",
]
os.environ.setdefault("NOTEBOOK_SINGLE_THREAD", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def execute_notebook(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    original_main = sys.modules.get("__main__")
    module = types.ModuleType("__main__")
    module.__file__ = str(path)
    namespace = module.__dict__
    namespace["__name__"] = "__main__"
    sys.modules["__main__"] = module

    try:
        for index, cell in enumerate(notebook.get("cells", []), start=1):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            if not source.strip():
                continue
            source = source.replace("\ufeff", "")

            print(f"[{path.name}] cell {index}")
            try:
                exec(compile(source, f"{path.name}::cell_{index}", "exec"), namespace)
            except Exception:
                print(f"Execution failed in {path.name} cell {index}")
                traceback.print_exc()
                raise
    finally:
        if original_main is not None:
            sys.modules["__main__"] = original_main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute project notebooks directly without a Jupyter runtime."
    )
    parser.add_argument(
        "notebooks",
        nargs="*",
        help="Notebook file names under notebooks/. Defaults to 05-08.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    notebook_names = args.notebooks or DEFAULT_NOTEBOOKS

    for name in notebook_names:
        path = NOTEBOOKS_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"Notebook not found: {path}")
        print(f"=== Executing {path.name} ===")
        execute_notebook(path)
        print(f"=== Finished {path.name} ===")


if __name__ == "__main__":
    main()
