# High-Burden Threshold Search

This search compares different severe-burden case thresholds with weighted, oversampled, and blended models under the same temporal split.

- Best threshold by held-out future average precision: `75` cases
- Best validation model under that threshold: `xgb_oversampled`
- Test average precision: `0.39486`
- Test balanced accuracy: `0.620469`
- Test precision: `0.4`
- Test recall: `0.285714`
- Test F1: `0.333333`

Use this output to decide which severity definition should anchor the paper.