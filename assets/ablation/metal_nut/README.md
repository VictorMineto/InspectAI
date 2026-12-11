# metal_nut: ablation

Selected on development: **quantile_0.9**.

Retrospective holdout (not an independent external test).

| Model | AUROC | Recall | FPR | Pixel AP (256) | CPU median (ms) |
|---|---:|---:|---:|---:|---:|
| baseline | 0.983 | 95.8% | 18.2% | 0.736 | 24.6 |
| selected | 0.983 | 97.9% | 36.4% | 0.736 | 24.4 |

![Development trade-off](validation_tradeoff.png)

![Holdout ROC](holdout_roc.png)

![Recall by defect](holdout_defects.png)

![Score versus defect area](holdout_defect_area.png)

[All development results](development.csv) · [Per-image holdout predictions](holdout_predictions.csv) · [Split manifest](splits.json)
