# screw: ablation

Selected on development: **quantile_0.9**.

Retrospective holdout (not an independent external test).

| Model | AUROC | Recall | FPR | Pixel AP (256) | CPU median (ms) |
|---|---:|---:|---:|---:|---:|
| baseline | 0.586 | 14.8% | 14.3% | 0.044 | 31.9 |
| selected | 0.586 | 18.0% | 14.3% | 0.044 | 32.0 |

![Development trade-off](validation_tradeoff.png)

![Holdout ROC](holdout_roc.png)

![Recall by defect](holdout_defects.png)

![Score versus defect area](holdout_defect_area.png)

[All development results](development.csv) · [Per-image holdout predictions](holdout_predictions.csv) · [Split manifest](splits.json)
