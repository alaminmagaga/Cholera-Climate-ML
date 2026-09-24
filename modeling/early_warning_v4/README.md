# Early Warning V4

V4 adds leakage-safe rainfall, temperature, humidity, prior-seasonality, and national-wave-change features to V3. It uses the identical retrospective rolling-origin evaluation for a direct ablation comparison.

```powershell
C:\Users\USER\anaconda3\python.exe modeling\train_early_warning_v4.py
```

## Result

| Task | Best useful model | Accuracy | Balanced accuracy | Recall | Precision | F1 | ROC-AUC | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Emergence | Random forest | 0.647 | 0.611 | 0.540 | 0.366 | 0.436 | 0.610 | 0.373 |
| Persistence | Histogram gradient boosting | 0.562 | 0.549 | 0.873 | 0.550 | 0.675 | 0.643 | 0.675 |

Relative to V2, the expanded climate/seasonality block improved emergence F1 from 0.418 to 0.436, precision from 0.347 to 0.366, recall from 0.524 to 0.540, and balanced accuracy from 0.595 to 0.611. The gain is modest and remains below the acceptance target.

Extra Trees classified every persistence row as positive (recall 1.0, balanced accuracy 0.5); although its raw F1 was 0.685, it is not considered a useful warning model. Histogram gradient boosting is reported as the best non-degenerate persistence result.
