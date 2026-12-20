"""Compare the saved monthly (2018-2025) held-out test predictions against the
naive "last month's status" rule on exactly the same 296 test rows."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed_data" / "final" / "cholera_modeling_dataset_primary_2018_2025_forecast_ready.csv"
PRED_DIR = ROOT / "modeling" / "primary_2018_2025_ensemble"
OUTPUT = ROOT / "modeling" / "weekly_baselines_ablation" / "monthly_last_month_baseline.csv"


def metrics(y, score, decision) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y, decision, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, score),
        "average_precision": average_precision_score(y, score),
        "precision": precision_score(y, decision, zero_division=0),
        "recall": recall_score(y, decision),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y, decision),
        "balanced_accuracy": balanced_accuracy_score(y, decision),
        "brier_score": brier_score_loss(y, score),
        "alert_rate": float(pd.Series(decision).mean()),
    }


def main() -> None:
    panel = pd.read_csv(DATA)[["state", "year", "month", "outbreak_binary"]]
    rows = []
    reference = None
    for path in sorted(PRED_DIR.glob("*_test_predictions.csv")):
        pred = pd.read_csv(path).merge(panel, on=["state", "year", "month"], how="left", validate="one_to_one")
        if pred["outbreak_binary"].isna().any():
            raise RuntimeError(f"{path.name}: missing current-month status")
        y = pred["outbreak_binary_t_plus_1"].astype(int)
        rows.append({"method": path.stem.replace("_test_predictions", ""), "n": len(y), "positives": int(y.sum()),
                     **metrics(y, pred["predicted_probability"], pred["predicted_outbreak"].astype(int))})
        if reference is None:
            reference = pred
    y = reference["outbreak_binary_t_plus_1"].astype(int)
    last = reference["outbreak_binary"].astype(int)
    rows.append({"method": "baseline:last_month_status", "n": len(y), "positives": int(y.sum()),
                 **metrics(y, last, last)})
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
