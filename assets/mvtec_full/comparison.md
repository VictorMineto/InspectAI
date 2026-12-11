**1,725 official test images across all 15 categories.** 2,908 normal fitting images and 721 independent normal calibration images.

| Feature extractor | Image AUROC | Pixel AUROC | Pixel AP | Precision | Recall | F1 | CPU latency* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical texture | 73.07% | 86.69% | 30.39% | 88.00% | 41.30% | 50.54% | 10.38 ms |
| Frozen ResNet-18 | 86.44% | 94.45% | 39.62% | 92.98% | 69.80% | 76.33% | 26.10 ms |

ResNet-18 vs texture: **+13.37 pp** image AUROC and **+9.23 pp** pixel AP.

*Unweighted mean across categories of each category's median CPU inference time. Other metrics are unweighted category means; timings come from separate runners and exclude I/O and overlays.*

### Category-level comparison

| Category | Test n | Image AUROC (texture / deep) | Pixel AUROC (texture / deep) | Pixel AP (texture / deep) | F1 (texture / deep) |
|---|---:|---:|---:|---:|---:|
| bottle | 83 | 71.59% / 98.73% | 81.54% / 96.87% | 28.84% / 53.63% | 60.00% / 97.60% |
| cable | 150 | 54.74% / 88.19% | 65.10% / 96.57% | 6.59% / 48.64% | 30.51% / 80.98% |
| capsule | 132 | 64.94% / 79.58% | 93.27% / 97.55% | 13.17% / 28.46% | 38.85% / 54.55% |
| carpet | 117 | 57.06% / 91.77% | 81.85% / 97.88% | 30.61% / 51.17% | 58.16% / 89.94% |
| grid | 78 | 78.36% / 43.69% | 70.02% / 75.19% | 8.15% / 2.33% | 19.05% / 18.75% |
| hazelnut | 110 | 93.32% / 99.07% | 97.33% / 98.49% | 52.52% / 56.76% | 76.11% / 94.74% |
| leather | 124 | 89.33% / 99.80% | 98.53% / 97.33% | 45.62% / 17.72% | 85.71% / 97.35% |
| metal_nut | 115 | 30.89% / 98.19% | 87.64% / 97.36% | 37.23% / 74.60% | 9.90% / 96.17% |
| pill | 167 | 67.38% / 83.69% | 92.33% / 97.77% | 47.78% / 71.96% | 36.05% / 77.45% |
| screw | 160 | 78.73% / 63.07% | 94.76% / 95.80% | 3.67% / 5.32% | 4.92% / 26.76% |
| tile | 117 | 98.20% / 92.71% | 92.71% / 91.56% | 59.75% / 38.03% | 91.61% / 92.02% |
| toothbrush | 42 | 86.39% / 88.89% | 96.47% / 98.24% | 32.41% / 50.74% | 76.00% / 86.21% |
| transistor | 100 | 42.29% / 86.38% | 64.75% / 95.47% | 11.93% / 52.18% | 20.00% / 67.65% |
| wood | 79 | 99.56% / 97.19% | 92.59% / 88.59% | 54.48% / 25.47% | 89.91% / 94.92% |
| zipper | 151 | 83.30% / 85.61% | 91.42% / 92.14% | 23.09% / 17.30% | 61.27% / 69.84% |

[Raw metrics, dataset hashes and runtime versions](assets/mvtec_full/metrics.json) · [CSV](assets/mvtec_full/per_category.csv)

### Defect localization on real images

One fixed test example per category: first anomalous image in sorted path order, selected independently of model performance. Left to right: original input, reference mask, classical overlay, ResNet-18 overlay. Heat intensity is scaled by each model's 99th percentile of normal calibration pixels (0–2×); this is not a segmentation threshold. PASS/REVIEW uses the separately calibrated image threshold.

<img src="assets/mvtec_full/gallery_1.jpg" width="100%" alt="Bottle, cable, capsule, carpet and grid comparison">

<details><summary>Show remaining 10 categories</summary>

<img src="assets/mvtec_full/gallery_2.jpg" width="100%" alt="Hazelnut, leather, metal nut, pill and screw comparison">

<img src="assets/mvtec_full/gallery_3.jpg" width="100%" alt="Tile, toothbrush, transistor, wood and zipper comparison">

</details>

Images and masks: **MVTec Software GmbH**, [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), Bergmann et al. (CVPR 2019). Resized, annotated and combined with computed overlays by InspectAI. Gallery images are licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for non-commercial research/education only; no endorsement implied. [Gallery attribution](assets/mvtec_full/ATTRIBUTION.md).
