# Early Warning V3

V3 extends the leakage-aware V2 rolling-origin experiment with true ADM1 shared-border features and NCDC source-file coverage. It remains retrospective development evidence.

```powershell
python scripts\data\build_adm1_adjacency.py
C:\Users\USER\anaconda3\python.exe modeling\train_early_warning_v3.py
```

V3 must be compared against the V2 row-level rolling predictions. A gain is accepted only if emergence ranking and thresholded performance improve without using evaluation-period outcomes for feature, model, or threshold selection.

## Result

| Task | Best model | Recall | Precision | F1 | ROC-AUC | Average precision |
|---|---|---:|---:|---:|---:|---:|
| Emergence | Random forest | 0.524 | 0.347 | 0.418 | 0.595 | 0.370 |
| Persistence | Logistic regression | 0.952 | 0.522 | 0.674 | 0.676 | 0.727 |

Adjacency did not improve emergence relative to V2 and reduced its ranking ROC-AUC. Persistence F1 increased slightly from 0.667 to 0.674. The negative emergence result is retained to prevent repeated testing of the same feature block.
