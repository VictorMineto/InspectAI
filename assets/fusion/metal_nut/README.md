# metal_nut: target-normal recalibration

Development selection: **patchcore**. Calibration: 11 normal development images; order statistic 11.

| Candidate | Development recall | Holdout AUROC | Holdout defects caught | Holdout false alerts |
|---|---:|---:|---:|---:|
| texture | 6.7% | 0.248 | 1/48 | 3/11 |
| patchcore | 97.8% | 0.998 | 48/48 | 2/11 |
| fusion_25_texture | 93.3% | 0.983 | 46/48 | 3/11 |
| fusion_50_texture | 71.1% | 0.744 | 35/48 | 3/11 |
| fusion_75_texture | 11.1% | 0.492 | 4/48 | 3/11 |
| fusion_max | 97.8% | 0.985 | 48/48 | 3/11 |

[Metrics](metrics.json) · [Per-image predictions](predictions.csv). All results are retrospective; the scoring functions and weights were compared on previously examined data.
