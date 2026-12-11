# screw: target-normal recalibration

Development selection: **fusion_75_texture**. Calibration: 20 normal development images; order statistic 19.

| Candidate | Development recall | Holdout AUROC | Holdout defects caught | Holdout false alerts |
|---|---:|---:|---:|---:|
| texture | 84.5% | 0.980 | 53/61 | 1/21 |
| patchcore | 27.6% | 0.764 | 16/61 | 0/21 |
| fusion_25_texture | 36.2% | 0.846 | 24/61 | 0/21 |
| fusion_50_texture | 69.0% | 0.927 | 42/61 | 1/21 |
| fusion_75_texture | 89.7% | 0.976 | 54/61 | 1/21 |
| fusion_max | 27.6% | 0.766 | 16/61 | 0/21 |

[Metrics](metrics.json) · [Per-image predictions](predictions.csv). All results are retrospective; the scoring functions and weights were compared on previously examined data.
