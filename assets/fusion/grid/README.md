# grid: target-normal recalibration

Development selection: **fusion_25_texture**. Calibration: 10 normal development images; order statistic 10.

| Candidate | Development recall | Holdout AUROC | Holdout defects caught | Holdout false alerts |
|---|---:|---:|---:|---:|
| texture | 29.6% | 0.830 | 6/30 | 0/11 |
| patchcore | 88.9% | 0.955 | 24/30 | 0/11 |
| fusion_25_texture | 92.6% | 0.952 | 26/30 | 0/11 |
| fusion_50_texture | 92.6% | 0.948 | 26/30 | 0/11 |
| fusion_75_texture | 77.8% | 0.936 | 22/30 | 0/11 |
| fusion_max | 88.9% | 0.955 | 24/30 | 0/11 |

[Metrics](metrics.json) · [Per-image predictions](predictions.csv). All results are retrospective; the scoring functions and weights were compared on previously examined data.
