# grid: architecture comparison

Exploratory results on the previously examined official test split. Thresholds fixed on normal calibration images.

| Method | Image AUROC | Recall | FPR | Pixel AP | Median CPU ms |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 0.437 | 10.5% | 4.8% | 0.023 | 18.7 |
| Multiscale texture | 0.844 | 1.8% | 0.0% | 0.055 | 27.3 |
| PatchCore CPU | 0.970 | 89.5% | 9.5% | 0.359 | 113.3 |

![ROC](roc.png)

![Recall by defect](defects.png)

![Anomaly maps](maps.jpg)

Photos and masks: MVTec Software GmbH, CC BY-NC-SA 4.0. Maps use each model's normal calibration pixel Q99 scale.

[Metrics](metrics.json) · [Predictions](predictions.csv) · [Splits](splits.json)
