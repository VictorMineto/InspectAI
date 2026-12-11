# Full benchmark, CPU optimization and robustness

This experiment extends the previous three-product study to all 15 MVTec AD categories (3,629 original normal training images and 1,725 official test images). It compares the following fixed configurations with the original 80/20 normal fit/calibration split and 95th-percentile score thresholds.

| Model | Input | Backbone | Embedding | Reference patches |
|---|---:|---|---:|---:|
| ResNet-18 | 192 | ResNet-18 | 384 | 1,024 |
| Multiscale texture | 224 | None | 18 | 2,048 |
| PatchCore reference | 224 | Wide ResNet-50-2 | 1,024 | 2,048 |
| PatchCore compact | 192 | Wide ResNet-50-2 | 512 | 1,024 |
| PatchCore light | 192 | ResNet-18 | 384 | 1,024 |

The compact/light variants jointly reduce resolution, embedding size and reference size; light additionally replaces the backbone. They are experiments, not guaranteed improvements. Their float32 bank budgets are 2 MiB and 1.5 MiB vs 8 MiB for the reference, excluding network weights and working memory. CPU timings include feature extraction, nearest-neighbor search and anomaly-map generation; exclude image loading and perturbation. Report median and p95 with two threads, and actual bank bytes. The fast candidate is chosen on the previously examined development split, requiring AUROC within 2 percentage points, recall within 5 points and FPR at most 5 points above reference; among feasible variants choose lowest median development latency. Report all candidates on the full test, with no claim of fresh blind generalization. These are engineering acceptance heuristics, not industrial specifications.

## Fusion

Compare the six prior score rules (individual branches, 25/50/75% texture mixtures and maximum). Each score is normalized by its original normal threshold, then the fusion threshold is fitted to the same clean normal source calibration images. The 95th percentile is fixed before scoring the official test. These are image-level fusions, not pixel-map fusion. Mixture latency is the sum of separately timed component predictions, not a directly timed deployed hybrid. Single branches retain their own measured times.

Separately, repeat the target-normal experiment from stage 2.1 using only normal development images for the target threshold. If fewer than nine are available, report unavailable rather than an invalid finite 10% order statistic. Select the weight by clean development recall then AUROC, and report the retrospective holdout separately. The normal development set is also used for threshold fitting, so development FPR is not independent. There is no conformal guarantee after selection or under unverified exchangeability. The two calibration protocols must not be conflated.

## Robustness

For every category, apply the following deterministic transformations to each retrospective holdout image. Evaluate every standalone model and every source fusion, plus the development-selected target fusion when feasible, with the original clean thresholds unchanged. The clean holdout is the paired baseline. No retraining or stress-specific recalibration.

| Condition | Levels |
|---|---|
| Brightness | 0.7x, 1.3x |
| Gaussian blur | radius 2, 4 pixels at a 224-pixel short side |
| Gaussian RGB noise | standard deviation 5, 15 on the 0–255 scale |
| Rotation | +5°, +15°, expanded canvas and median border fill, resized back |
| Resolution | downsample to 50% or 25% of original width and height, then upsample |

All transformations retain the original photograph and label; they are simulated acquisition degradations, not newly generated defects or real factory recaptures. Rotation also changes padding and object scale. Image-level robustness uses AUROC, recall and FPR; pixel localization is measured only on clean images (256x256 common evaluation grid). Severe corruption can obscure a real defect; a quality gate should eventually reject unusable acquisitions. The test data have already been examined in earlier stages. Independent lots, camera validation and representative normal samples remain essential.

## Reproduce

```bash
python -m pip install -r requirements-deep.txt
python -m scripts.industrial_benchmark --root data/mvtec --category screw --output runs/industrial/screw
```

The GitHub workflow runs one job per category on CPU and publishes reports only after all jobs succeed. Run manifests and dataset fingerprints permit verification against historical results. Clean predictions, calibration scores, per-condition stress predictions, per-category metrics, latency and robustness figures and clean real-image anomaly maps are exported. Photos and masks: MVTec Software GmbH, CC BY-NC-SA 4.0. No commercial validation is claimed. The deployed API remains unchanged.

[Results and status](../assets/industrial/README.md).
