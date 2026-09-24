# Early Warning V2

This experiment evaluates separate emergence and persistence models using exact consecutive state-month pairs and retrospective rolling origins. At each origin, the model is trained on earlier periods only. Classification thresholds use only predictions and outcomes from earlier origins.

Run:

```powershell
$env:LOKY_MAX_CPU_COUNT='4'
.venv\Scripts\python.exe modeling\train_early_warning_v2.py
```

Outputs include monthly metrics, row-level rolling predictions, aggregate metrics, and a JSON manifest. Results are development evidence because historical outcomes are already known; they are not prospective operational validation.

## First rolling-origin result

The first run used 1,369 exact consecutive pairs across 37 observed predictor periods. Thresholds for each evaluated origin were determined only from earlier rolling predictions.

| Task | Best model | Rows | Events | Recall | Precision | F1 | ROC-AUC | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Emergence | Random forest | 249 | 63 | 0.524 | 0.347 | 0.418 | 0.613 | 0.370 |
| Persistence | Random forest | 121 | 63 | 0.889 | 0.533 | 0.667 | 0.654 | 0.674 |

The persistence result reaches the proposed recall/precision range, but emergence does not. This supports data enrichment—reporting completeness/delay, true adjacency, flooding, conflict, displacement, mobility, cross-border activity, and preferably weekly LGA surveillance—before further algorithm search. These results must not be replaced by test-tuned thresholds.
