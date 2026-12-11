# metal_nut: architecture comparison

Exploratory results on the previously examined official test split. Thresholds fixed on normal calibration images.

| Method | Image AUROC | Recall | FPR | Pixel AP | Median CPU ms |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 0.982 | 94.6% | 9.1% | 0.746 | 21.8 |
| Multiscale texture | 0.282 | 2.2% | 9.1% | 0.265 | 28.9 |
| PatchCore CPU | 0.997 | 98.9% | 4.5% | 0.890 | 114.8 |

![ROC](roc.png)

![Recall by defect](defects.png)

![Anomaly maps](maps.jpg)

Photos and masks: MVTec Software GmbH, CC BY-NC-SA 4.0. Maps use each model's normal calibration pixel Q99 scale.

[Metrics](metrics.json) · [Predictions](predictions.csv) · [Splits](splits.json)
