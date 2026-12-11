# screw: architecture comparison

Exploratory results on the previously examined official test split. Thresholds fixed on normal calibration images.

| Method | Image AUROC | Recall | FPR | Pixel AP | Median CPU ms |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 0.631 | 16.0% | 9.8% | 0.053 | 18.6 |
| Multiscale texture | 0.971 | 2.5% | 0.0% | 0.086 | 28.1 |
| PatchCore CPU | 0.723 | 40.3% | 9.8% | 0.284 | 120.5 |

![ROC](roc.png)

![Recall by defect](defects.png)

![Anomaly maps](maps.jpg)

Photos and masks: MVTec Software GmbH, CC BY-NC-SA 4.0. Maps use each model's normal calibration pixel Q99 scale.

[Metrics](metrics.json) · [Predictions](predictions.csv) · [Splits](splits.json)
